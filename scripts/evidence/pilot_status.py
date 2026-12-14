"""Read-only pilot status; never print credentials or private patches."""

import argparse
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--state", type=Path, default=ROOT / "artifacts/preparation/real_pilot/active_pilot.json")
args = parser.parse_args()
state = json.loads(args.state.read_text())
out = Path(state["output"])
cmdline = Path(f"/proc/{state['pid']}/cmdline")
alive = cmdline.exists() and Path(state["command"][2]).name.encode() in cmdline.read_bytes() and str(out).encode() in cmdline.read_bytes()
log = (out / "driver.log").read_text()
markers = [line for line in log.splitlines() if line.startswith(("PREPARE ", "BASELINE_CONTROL ", "GOLD_CONTROL ",
    "ENVIRONMENT_VALIDATED ", "START_AGENT ", "AGENT_EXIT ", "EVALUATED ", "DEV_PILOT_COMPLETE",
    "WAITING_FOR_PREVIOUS_RUN", "DEV_TOKEN_PILOT_COMPLETE"))]
result = {"driver_alive": alive, "output": str(out), "phases": markers, "trajectories": [], "controls": []}
for p in sorted((out / "runs").rglob("trajectory.traj.json")):
    data = json.loads(p.read_text())
    context = data.get("context_selection", {})
    records = context.get("records", [])
    row = {"task": p.parent.parent.name, "mode": p.parent.name, "exit_status": data["info"].get("exit_status", ""),
        "recorded_requests": len(records), "successful_usage_records": sum(bool(r.get("usage")) for r in records),
        "prompt_tokens": context.get("prompt_tokens", 0), "completion_tokens": context.get("completion_tokens", 0)}
    evaluation = p.parent / "evaluation.json"
    if evaluation.exists():
        row["resolved"] = json.loads(evaluation.read_text())["resolved"]
    result["trajectories"].append(row)
for p in sorted((out / "controls").rglob("evaluation.json")):
    data = json.loads(p.read_text())
    result["controls"].append({"task": p.parent.parent.name, "kind": p.parent.name, "resolved": data["resolved"],
        "expected_counts": data.get("expected_counts"), "failures": {k:len(v) for k,v in data.get("failure", {}).items()},
        "missing": {k:len(v) for k,v in data.get("missing", {}).items()}})
if not alive and not (out / "completed.json").exists():
    result["error_tail"] = log[-3500:]
print(json.dumps(result, indent=2))
