import argparse
import csv
import json
from pathlib import Path


def summarize(path: Path) -> dict:
    trajectory = json.loads(path.read_text(encoding="utf-8"))
    selection = trajectory.get("context_selection", {})
    messages = trajectory["messages"]
    commands = [a["command"] for m in messages for a in m.get("extra", {}).get("actions", [])]
    records = selection.get("records", [])
    manifest_path = path.parent / "manifest.json"
    manifest = json.loads(manifest_path.read_text()) if manifest_path.exists() else {}
    evaluation_path = path.parent / "evaluation.json"
    evaluation = json.loads(evaluation_path.read_text()) if evaluation_path.exists() else {}
    return {"run_id": manifest.get("run_id", ""), "task_id": manifest.get("task_id", ""),
            "mode": selection.get("config", {}).get("mode", "original"),
            "exit_status": trajectory["info"].get("exit_status", ""),
            "resolved": evaluation.get("resolved", "NOT_EVALUATED"),
            "patch_applicable": evaluation.get("patch_applicable", "NOT_EVALUATED"),
            "prompt_tokens": selection.get("prompt_tokens", 0),
            "completion_tokens": selection.get("completion_tokens", 0),
            "usage_complete": bool(records) and all("prompt_tokens" in r.get("usage", {}) and
                                                      "completion_tokens" in r.get("usage", {}) for r in records),
            "recorded_request_attempts": len(records),
            "model_calls": trajectory["info"]["model_stats"]["api_calls"],
            "tool_calls": len(commands), "exact_repeat_commands": len(commands) - len(set(commands)),
            "wall_seconds": manifest.get("finished_at", 0) - manifest.get("started_at", 0),
            "selected_evidence": sum(len(r.get("selected", [])) for r in records),
            "repository_scan_calls": max((r.get("repository_scan_calls_total", 0) for r in records), default=0),
            "repository_scan_seconds": max((r.get("repository_scan_seconds_total", 0) for r in records), default=0),
            "selected_runtime_evidence": sum(r.get("selected_runtime_evidence", 0) for r in records),
            "stale_rejected": sum(list(r.get("rejected", {}).values()).count("stale") for r in records),
            "duplicate_rejected": sum(list(r.get("rejected", {}).values()).count("duplicate") for r in records),
            "selection_seconds": sum(r.get("selection_seconds", 0) for r in records)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows = [summarize(p) for p in sorted(args.runs.rglob("trajectory.traj.json"))]
    if not rows:
        raise SystemExit("No trajectories found")
    with args.output.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
