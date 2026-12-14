"""Separate token-counted pilot, queued after the unchanged byte-budget development run."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import yaml

from linux_vm import ROOT, load_state, stop
from run_dev_pilot import MODES, TASKS, evaluate, fresh, save


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--previous-run", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=MODES)
    args = parser.parse_args()
    if len(args.modes) != len(set(args.modes)):
        parser.error("Duplicate modes would reuse an output directory")
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / "plan.json").exists():
        raise ValueError("Use a new run directory")
    config = yaml.safe_load(args.config.read_text())
    (out / "frozen_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    assets = Path(config["counter"]["path"]) / "asset_manifest.json"
    save(out / "tokenizer_assets.json", json.loads(assets.read_text()))
    previous = json.loads((args.previous_run / "driver.json").read_text())
    save(out / "plan.json", {"kind": "GLM-token-counted development pilot", "previous_preparation_run": str(args.previous_run),
        "counter": config["counter"], "tasks": json.loads((TASKS / "split_manifest.json").read_text())["instance_ids"],
        "context_policy": config.get("context_policy", "legacy"), "modes": args.modes,
        "max_requests": 3 * len(args.modes) * config["agent"]["step_limit"],
        "max_reserved_tokens_per_trajectory": config["selection"]["max_total_tokens"],
        "max_run_reserved_tokens": 3 * len(args.modes) * config["selection"]["max_total_tokens"],
        "context_window_tokens": config["selection"]["context_window"],
        "output_reserve_tokens": config["selection"]["output_reserve"],
        "safety_margin_tokens": config["selection"]["safety_margin"],
        "evidence_budget_tokens": config["selection"]["evidence_budget"],
        "controls_reused_from": str(args.previous_run / "controls"),
        "comparison": "Independent frozen-config development run; historical results are references, not concurrent paired controls"})
    paths = [*ROOT.glob("src/minisweagent/evidence/*.py"), ROOT / "src/minisweagent/run/evidence_vm_tokens.py",
             ROOT / "src/minisweagent/environments/qemu.py", Path(__file__), ROOT / "scripts/evidence/run_dev_pilot.py"]
    save(out / "source_sha256.json", {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
    print("WAITING_FOR_PREVIOUS_RUN", flush=True)
    while (path := Path(f"/proc/{previous['pid']}/cmdline")).exists() and str(args.previous_run).encode() in path.read_bytes():
        time.sleep(5)
    if not (args.previous_run / "completed.json").exists():
        raise RuntimeError("Previous pilot stopped with an unexpected error; review it before token-counted inference")
    prepared = json.loads((args.previous_run / "prepared_bases.json").read_text())
    for task_path in sorted(TASKS.glob("*/task.json")):
        task = json.loads(task_path.read_text())
        task_id = task["instance_id"]
        base = Path(prepared[task_id])
        if load_state(base).get("task_executed"):
            raise ValueError("Prepared parent was used by an actor")
        control_vm = json.loads((args.previous_run / "controls" / task_id / "baseline/vm.json").read_text())
        expected_base = load_state(Path(control_vm["run_dir"]))["prepared_parent_sha256"]
        if hashlib.sha256(Path(load_state(base)["overlay"]).read_bytes()).hexdigest() != expected_base:
            raise ValueError("Prepared task disk differs from its validated environment control")
        for mode in args.modes:
            control = json.loads((args.previous_run / "controls" / task_id / "gold/evaluation.json").read_text())
            if not control["resolved"]:
                raise ValueError("Missing validated environment control")
            print("START_AGENT " + task_id + " " + mode, flush=True)
            run = fresh(base, out)
            actor_out = out / "runs" / task_id / mode
            actor_out.parent.mkdir(parents=True, exist_ok=True)
            try:
                cmd = [sys.executable, "-m", "minisweagent.run.evidence_vm_tokens", "--config", str(out / "frozen_config.yaml"),
                    "--issue", str(TASKS / task_id / "issue.txt"), "--output", str(actor_out), "--vm-run", str(run),
                    "--mode", mode, "--task-id", task_id]
                with (actor_out.parent / (mode + ".log")).open("w") as log:
                    result = subprocess.run(cmd, cwd=ROOT, env=os.environ | {"MSWEA_SILENT_STARTUP": "1",
                        "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT": "1", "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                        "MSWEA_GLOBAL_CONFIG_DIR": str(ROOT / ".runtime/mini-config")}, stdout=log,
                        stderr=subprocess.STDOUT, timeout=1980)
                print("AGENT_EXIT " + task_id + " " + mode + " " + str(result.returncode), flush=True)
            finally:
                stop(run)
            trajectory_path = actor_out / "trajectory.traj.json"
            trajectory = json.loads(trajectory_path.read_text()) if trajectory_path.exists() else {}
            if trajectory.get("info", {}).get("exit_status") not in {"Submitted", "ContextBudgetError", "LimitsExceeded", "TimeExceeded"}:
                raise RuntimeError("API/format/environment/tokenizer mismatch error; inspect before more calls")
            patch_path = actor_out / "submission.patch"
            evaluation = evaluate(base, task, out / "evaluations" / task_id / mode,
                                  patch_path.read_text() if patch_path.exists() else "")
            save(actor_out / "evaluation.json", evaluation)
            subprocess.run([sys.executable, str(ROOT / "scripts/evidence/summarize.py"), str(out / "runs"),
                            "--output", str(out / "summary.csv")], check=True)
            print("EVALUATED " + task_id + " " + mode + " " + str(evaluation["resolved"]), flush=True)
    save(out / "completed.json", {"finished_at": time.time(),
         "status": str(3 * len(args.modes)) + " token-counted trajectories evaluated"})
    print("DEV_TOKEN_PILOT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
