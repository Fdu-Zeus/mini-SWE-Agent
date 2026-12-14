"""Prepare whitelisted public task inputs. Never write gold/test patches into agent inputs."""

import argparse
import hashlib
import json
from pathlib import Path

import yaml
from datasets import load_dataset


def public_task(row: dict, *, dataset: str, revision: str, split: str) -> dict:
    required = ("instance_id", "repo", "base_commit", "problem_statement", "version")
    task = {name: row[name] for name in required}
    task["dataset"] = dataset
    task["dataset_revision"] = revision
    task["split"] = split
    docker_id = task["instance_id"].replace("__", "_1776_").lower()
    task["image"] = f"docker.io/swebench/sweb.eval.x86_64.{docker_id}:latest"
    return task


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset", default="princeton-nlp/SWE-bench_Lite")
    parser.add_argument("--revision", required=True, help="Pinned dataset commit SHA, never main")
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--count", type=int, default=3)
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/evidence/cfff.yaml"))
    args = parser.parse_args()
    if len(args.revision) != 40 or any(c not in "0123456789abcdef" for c in args.revision.lower()):
        parser.error("revision must be a full commit SHA")
    if not 1 <= args.count <= 5:
        parser.error("This pilot preparer accepts 1-5 tasks; no automatic large benchmark")
    if args.output.exists():
        raise ValueError("Output exists; choose a fresh task directory")
    rows = load_dataset(args.dataset, revision=args.revision, split=args.split)
    allowed = set(args.ids or [])
    tasks = [public_task(dict(row), dataset=args.dataset, revision=args.revision, split=args.split)
             for row in rows if not allowed or row["instance_id"] in allowed]
    tasks.sort(key=lambda row: row["instance_id"])
    if allowed and allowed != {t["instance_id"] for t in tasks}:
        raise ValueError("Some requested task IDs are absent from the selected split")
    tasks = tasks[:args.count]
    args.output.mkdir(parents=True)
    config = yaml.safe_load(args.config.read_text())
    for task in tasks:
        folder = args.output / task["instance_id"]
        folder.mkdir()
        issue = task["problem_statement"]
        task["issue_sha256"] = hashlib.sha256(issue.encode()).hexdigest()
        (folder / "issue.txt").write_text(issue, encoding="utf-8")
        (folder / "task.json").write_text(json.dumps(task, indent=2), encoding="utf-8")
        for mode in ["original", "truncate", "evidence"]:
            cfg = json.loads(json.dumps(config))
            cfg["environment"]["image"] = "evidence-aware-task:" + task["instance_id"].replace("__", "_").lower()
            cfg["environment"]["env"] = {"BASH_ENV": "/home/agent/.bashrc", "PAGER": "cat", "PIP_PROGRESS_BAR": "off"}
            cfg["selection"]["mode"] = mode
            (folder / f"{mode}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    (args.output / "split_manifest.json").write_text(json.dumps({
        "dataset": args.dataset, "revision": args.revision, "split": args.split,
        "instance_ids": [t["instance_id"] for t in tasks], "selection": "lexicographic or explicitly supplied IDs",
        "status": "task inputs prepared; non-root task images must be prepared; no inference or evaluation performed",
    }, indent=2), encoding="utf-8")
    print(json.dumps({"prepared": len(tasks), "split": args.split, "output": str(args.output)}))


if __name__ == "__main__":
    main()
