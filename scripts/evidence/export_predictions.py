"""Export submission artifacts to the public SWE-bench harness; never infer resolved from submission."""

import argparse
import json
from pathlib import Path


def export(runs: Path) -> list[dict]:
    rows = []
    seen = set()
    for path in sorted(runs.rglob("trajectory.traj.json")):
        manifest = json.loads((path.parent / "manifest.json").read_text())
        task = manifest["task_id"]
        if task in seen:
            raise ValueError("Duplicate task ID: export one mode/run group at a time")
        seen.add(task)
        patch = path.parent / "submission.patch"
        trajectory = json.loads(path.read_text())
        rows.append({"instance_id": task, "model_name_or_path": manifest["config"]["model"]["model_name"],
                     "model_patch": patch.read_text() if patch.exists() else trajectory["info"].get("submission", "")})
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = export(args.runs)
    if not rows:
        raise SystemExit("No runs found")
    if args.output.exists():
        raise SystemExit("Output exists; preserve existing predictions")
    args.output.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
