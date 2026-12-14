"""Descriptive paired analysis. Keeps infrastructure-invalid attempts separate and visible."""

import argparse
import itertools
import json
import math
import random
from pathlib import Path


def wilson(success: int, n: int) -> list[float] | None:
    if n == 0:
        return None
    z, p = 1.95996398454, success / n
    center = (p + z * z / (2 * n)) / (1 + z * z / n)
    radius = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return [max(0.0, center - radius), min(1.0, center + radius)]


def paired(left: dict, right: dict) -> dict:
    common = sorted(left.keys() & right.keys())
    differences = [int(right[t]) - int(left[t]) for t in common]
    if not common:
        return {"n": 0, "difference": None, "bootstrap95": None}
    rng = random.Random(20261109)
    values = sorted(sum(rng.choices(differences, k=len(common))) / len(common) for _ in range(10000))
    return {"n": len(common), "difference": sum(differences) / len(common),
            "bootstrap95": [values[249], values[9749]],
            "discordant_right_wins": differences.count(1), "discordant_left_wins": differences.count(-1),
            "warning": "Task-paired percentile bootstrap; tiny/degenerate samples may give misleadingly narrow intervals. No superiority claim from CI alone."}


def collect(output: Path) -> dict:
    manifest = json.loads((output / "manifest.json").read_text())
    records, by_method = [], {}
    for key, state in manifest["jobs"].items():
        result = state.get("result")
        task_id, method, setting = key.split("/")
        row = {"job": key, "state": state["status"], "task_id": task_id, "method": method, "setting": setting,
               "total_tokens": 0, "resolved": False, "submitted": False, "valid_patch": False,
               "reason": state.get("reason"), **(result or {})}
        records.append(row)
        by_method.setdefault(method + ":" + setting, []).append(row)
    methods = {}
    valid = {}
    for method, rows in by_method.items():
        completed = [r for r in rows if r["state"] in {"Completed", "Failed"}]
        solved = sum(r["resolved"] for r in completed)
        tokens = sum(a.get("total_tokens", 0) for state in manifest["jobs"].values()
                     for a in state["attempts"] if a.get("method", "") + ":" + a.get("setting", "") == method)
        valid[method] = {r["task_id"]: r["resolved"] for r in completed if r.get("setting") == "main"}
        methods[method] = {"valid_trajectories": len(completed), "resolved": solved,
            "planned_trajectories": len(rows), "pending_or_running": sum(r["state"] in {"Pending", "Running"} for r in rows),
            "planned_success_fraction_not_model_rate": solved / len(rows) if rows else None,
            "resolved_rate": solved / len(completed) if completed else None,
            "wilson95": wilson(solved, len(completed)), "submissions": sum(r["submitted"] for r in completed),
            "valid_nonempty_patches": sum(r["valid_patch"] for r in completed), "actual_total_tokens_all_attempts": tokens,
            "tokens_per_resolved": tokens / solved if solved else None,
            "invalid_or_interrupted": sum(r["state"] in {"Invalid", "Interrupted"} for r in rows), "api_money_charged": 0,
            "money_basis": "User-attested school free quota, no paid fallback; no commercial-equivalent price invented"}
    repo_by_task = {t["instance_id"]: t["repo"] for t in json.loads((output / "cohort.json").read_text())["ordered_tasks"]}
    per_repository = {}
    for row in records:
        if row["state"] not in {"Completed", "Failed"}:
            continue
        key = repo_by_task[row["task_id"]] + "/" + row["method"] + "/" + row["setting"]
        group = per_repository.setdefault(key, {"n": 0, "resolved": 0, "tokens": 0})
        group["n"] += 1
        group["resolved"] += row["resolved"]
        group["tokens"] += row["total_tokens"]
    failure_causes = {}
    for row in records:
        if row["state"] in {"Failed", "Invalid", "Interrupted"}:
            cause = row.get("reason") or row.get("error_type") or row.get("exit_status") or "unclassified"
            if cause == "Submitted" and not row["resolved"]:
                cause = "submitted_incorrect_patch"
            failure_causes[cause] = failure_causes.get(cause, 0) + 1
    result = {"methods": methods, "per_repository": per_repository, "failure_causes": failure_causes,
              "pairwise_main": {a + "__vs__" + b: paired(valid[a], valid[b])
              for a, b in itertools.combinations(sorted(m for m in valid if m.endswith(":main")), 2)}, "rows": records,
              "status_counts": {s: sum(j["status"] == s for j in manifest["jobs"].values())
                                for s in ("Pending", "Running", "Completed", "Failed", "Invalid", "Interrupted")},
              "overall_task_complete": False,
              "statistical_fallacy_review": {"coverage": "11/11 assessed", "assessments": {
                  "Simpson": "Aggregate and per-repository counts exposed; inspect direction differences at final analysis",
                  "Ecological": "Task is the pairing unit; no claims about individual developers",
                  "Berkson": "CAUTION: restricted repository/environment domain, not population-random sample",
                  "Collider": "No selection on model success; environment controls are applied identically before inference",
                  "Base_rate": "Numerators, planned/valid denominators and paired counts reported",
                  "Regression_to_mean": "Historical three failure cases excluded from novel cohort; not a pre/post-only claim",
                  "Survivorship": "All Pending/Running/Invalid/Interrupted retained; rates explicitly name denominators",
                  "Look_elsewhere": "CAUTION: exploratory multiple contrasts, no uncorrected significance claim",
                  "Forking_paths": "Frozen cohorts/configs/source hashes; development remains exploratory",
                  "Causation": "Controlled algorithm contrasts with provider drift/time confounding disclosed",
                  "Reverse_causality": "Configs frozen before task outcomes; no outcome-based algorithm assignment"}},
              "limitations": ["QEMU-adapted protocol, not the official Docker leaderboard", "GLM alias/fingerprint recorded; weight revision not under client control", "Development cohort excludes three tuned tasks; held-out results must remain separate"]}
    (output / "report.json").write_text(json.dumps(result, indent=2))
    lines = ["## Material Passport", "- Verification Status: ANALYZED", "- Material: bounded development research execution", "",
             "# Live research report", "", "| Method | Valid | Resolved | Tokens |", "|---|---:|---:|---:|"]
    lines.extend(f"| {m} | {v['valid_trajectories']} | {v['resolved']} | {v['actual_total_tokens_all_attempts']} |" for m, v in sorted(methods.items()))
    lines += ["", "Progress: " + json.dumps(result["status_counts"]), "", "Not a project completion report. All invalid and interrupted attempts remain in manifest and raw artifacts."]
    (output / "report.md").write_text("\n".join(lines) + "\n")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    collect(args.output)


if __name__ == "__main__":
    main()
