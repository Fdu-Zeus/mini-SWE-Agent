"""Bounded, restart-visible supervision for a frozen development pilot."""

import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

from linux_vm import ROOT, alive, load_state, stop


def atomic(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2))
    temporary.replace(path)


def update_ledger(changes, event):
    path = ROOT / "research/active_run.json"
    with (path.parent / "active_run.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        ledger = json.loads(path.read_text())
        ledger.update(changes)
        ledger["events"].append({"time": time.time(), **event})
        atomic(path, ledger)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--previous-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--hard-timeout", type=int, default=10800)
    args = parser.parse_args()
    if not 60 <= args.hard_timeout <= 10800:
        parser.error("Pilot supervision requires a bounded timeout of at most three hours")
    out = args.output.resolve()
    if not out.is_relative_to((ROOT / "artifacts/research_v2").resolve()):
        parser.error("Research pilot outputs must remain inside artifacts/research_v2")
    out.mkdir(parents=True, exist_ok=True)
    if (out / "driver.json").exists():
        raise ValueError("Existing attempts are preserved; choose a fresh output")
    command = [sys.executable, "-u", str(ROOT / "scripts/evidence/run_dev_token_pilot.py"),
               "--previous-run", str(args.previous_run), "--config", str(args.config),
               "--output", str(out), "--modes", "evidence"]
    began = time.monotonic()
    with (out / "driver.log").open("w") as log:
        process = subprocess.Popen(command, cwd=ROOT, stdin=subprocess.DEVNULL, stdout=log,
                                   stderr=subprocess.STDOUT, start_new_session=True)
    state = {"pid": process.pid, "output": str(out), "command": command, "started_at": time.time(),
             "supervisor_pid": os.getpid(), "hard_timeout_seconds": args.hard_timeout}
    atomic(out / "driver.json", state)
    atomic(ROOT / "research/active_research_pilot.json", state)
    update_ledger({"phase": "fit_first_real_pilot_running", "active_pilot": state},
                  {"event": "fit_first_real_pilot_started", "output": str(out)})
    timed_out = False
    try:
        while process.poll() is None:
            elapsed = time.monotonic() - began
            atomic(out / "heartbeat.json", {"checked_at": time.time(), "driver_alive": True,
                "elapsed_seconds": elapsed, "evaluated": len(list(out.glob("runs/*/*/evaluation.json"))),
                "driver_log_bytes": (out / "driver.log").stat().st_size})
            if elapsed >= args.hard_timeout:
                timed_out = True
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                    process.wait()
                break
            time.sleep(10)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait()
        registry = out / "active_vm.json"
        if registry.exists():
            vm = Path(json.loads(registry.read_text())["run_dir"])
            if alive(load_state(vm)):
                stop(vm)
    finished = {"finished_at": time.time(), "exit_code": process.returncode, "hard_timeout": timed_out,
                "completed": (out / "completed.json").exists(),
                "evaluated": len(list(out.glob("runs/*/*/evaluation.json")))}
    atomic(out / "supervision_result.json", finished)
    update_ledger({"phase": "fit_first_pilot_collected_next_stage_pending_requirements" if finished["completed"]
                  else "diagnose_research_pilot_failure", "latest_pilot_result": finished},
                  {"event": "fit_first_real_pilot_finished", "output": str(out), **finished})
    print(json.dumps(finished), flush=True)


if __name__ == "__main__":
    main()
