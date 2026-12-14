"""Persistent research chain: service recovery, development, freeze, held-out, final analysis."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import signal
import shutil
import subprocess
import sys
import time

import httpx
from openai import OpenAI
import yaml

from linux_vm import ROOT
from research_cohort import write_json
from research_report import collect
from research_time_policy import remaining_hours, wall_expired
from run_research_campaign import project_allocated_bytes, disk_guard_reason
from minisweagent.evidence.glm_tokens import GlmTokenCounter
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


def recovery_deadline(state: dict, now: float, window_hours: float | None = None) -> float:
    if window_hours is not None and not 0 < window_hours <= 6:
        raise ValueError("Recovery window must be positive and at most six hours")
    deadline = (now + window_hours * 3600 if window_hours is not None else
                state.get("service_recovery_deadline", state["started_at"] + 6 * 3600))
    left = remaining_hours(state["started_at"], state["wall_hours"], now)
    return deadline if left is None else min(deadline, now + left * 3600)


def validate_supervisor_revision(root: Path, output: Path, old: str, new: str) -> dict:
    changed = set(subprocess.check_output(["git", "diff", "--name-only", old, new], cwd=root, text=True).splitlines())
    if not changed <= {"scripts/evidence/supervise_full_research.py", "tests/evidence/test_service_recovery.py"}:
        raise ValueError("Frozen development cannot resume with algorithm or evaluator source revisions")
    for directory, index in [(root, output / "development/source_sha256.json"),
                             (output / "development/configs", output / "development/config_sha256.json")]:
        for name, expected in json.loads(index.read_text()).items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
                raise ValueError("Frozen source/config mismatch during supervisor-only revision: " + name)
    return {"old": old, "new": new, "time": time.time(), "changed_paths": sorted(changed),
            "reason": "Supervisor-only recovery; frozen algorithm, evaluator and configs verified unchanged"}


def service_probe(config: dict) -> dict:
    settings = config["model"]
    key = Path(settings["api_key_file"]).read_text().strip()
    kwargs = settings["model_kwargs"]
    counter = GlmTokenCounter(config["counter"]["path"])
    messages = [{"role": "user", "content": "Infrastructure check. Call bash with command printf OK."}]
    with httpx.Client(trust_env=False, timeout=30) as http:
        client = OpenAI(api_key=key, base_url=kwargs["api_base"], default_headers=kwargs["extra_headers"],
                        http_client=http, max_retries=0)
        response = client.chat.completions.create(model="glm-5.3-flash", messages=messages, tools=[BASH_TOOL],
            temperature=0, max_tokens=128, parallel_tool_calls=False)
        actual = response.usage.prompt_tokens
        estimated = counter.request(messages, [BASH_TOOL])
        if actual != estimated:
            raise ValueError("TokenizerMismatchError at service recovery gate")
        if not response.choices[0].message.tool_calls:
            raise ValueError("Probe did not return the required action schema")
        return {"status": 200, "model": response.model, "fingerprint": response.system_fingerprint,
                "usage": response.usage.model_dump(), "tokenizer_exact": True, "time": time.time(),
                "commands_executed": False}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--dev-cohort", type=Path, required=True)
    parser.add_argument("--heldout-cohort", type=Path, required=True)
    parser.add_argument("--prepared-control", type=Path)
    parser.add_argument("--base-run", type=Path, help="Fresh infrastructure VM; task controls remain mandatory")
    parser.add_argument("--prior-reserved-tokens", type=int, default=0,
                        help="Conservative charge for setup requests outside this chain")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--no-wall-limit", action="store_true",
                        help="No overall deadline; existing campaigns require a recorded policy amendment")
    parser.add_argument("--recovery-window-hours", type=float,
                        help="Explicit new bounded service window on resume; never resets total wall/token limits")
    args = parser.parse_args()
    if args.prior_reserved_tokens < 0:
        parser.error("Prior token reservation cannot be negative")
    if args.recovery_window_hours is not None and (not args.resume or not 0 < args.recovery_window_hours <= 6):
        parser.error("A new recovery window requires --resume and must be at most six hours")
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / "artifacts/research_v2").resolve()):
        parser.error("Research output must remain inside the project")
    output.mkdir(parents=True, exist_ok=True)
    import fcntl

    lock = (ROOT / "research/full_chain.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    path = output / "chain.json"
    if path.exists() and not args.resume:
        raise ValueError("Existing chain requires resume")
    state = json.loads(path.read_text()) if path.exists() else {"started_at": time.time(), "probes": [], "overall_task_complete": False,
        "token_cap": 50000000, "wall_hours": None if args.no_wall_limit else 72, "additional_disk_gib": 80, "api_money": 0,
        "prior_reserved_tokens": args.prior_reserved_tokens,
        "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
        "initial_free_bytes": shutil.disk_usage(ROOT).free}
    if args.no_wall_limit and state["wall_hours"] is not None:
        raise ValueError("Existing finite chain requires a recorded time-policy amendment")
    current_commit = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    if current_commit != state["source_commit"]:
        if (output / "development/manifest.json").exists():
            revision = validate_supervisor_revision(ROOT, output, state["source_commit"], current_commit)
            if not any(r["new"] == current_commit for r in state.get("supervisor_revisions", [])):
                state.setdefault("supervisor_revisions", []).append(revision)
            state["supervisor_source_commit"] = current_commit
        else:
            state.setdefault("pre_inference_revisions", []).append({"old": state["source_commit"], "new": current_commit,
                "time": time.time(), "reason": "Instrumentation/report refinement before any valid campaign inference"})
            state["source_commit"] = current_commit
    deadline = recovery_deadline(state, time.time(), args.recovery_window_hours)
    if args.recovery_window_hours is not None:
        state.setdefault("recovery_windows", []).append({"requested_at": time.time(), "deadline": deadline,
            "window_hours": args.recovery_window_hours, "reason": "Explicit operator resume after service outage"})
        state["service_recovery_deadline"] = deadline
    state.update(pid=os.getpid(), phase="SERVICE_RECOVERY_GATE")
    write_json(path, state)
    config = yaml.safe_load(args.config.read_text())
    available = False
    while time.time() < deadline:
        try:
            probe = service_probe(config)
            available = True
        except Exception as error:
            probe = {"time": time.time(), "status": getattr(error, "status_code", None),
                     "error_type": type(error).__name__, "error": str(error)[:800], "commands_executed": False}
        state["probes"].append(probe)
        write_json(path, state)
        if available:
            break
        if probe["status"] in {401, 403, 429} or "TokenizerMismatchError" in probe.get("error", ""):
            state.update(phase="STOP_QUOTA_AUTH_OR_COUNTER", overall_task_complete=False)
            write_json(path, state)
            return
        state["next_probe_at"] = time.time() + 1800
        write_json(path, state)
        # Bounded 30-minute backoff; no busy retries or attempts to evade quotas.
        for _ in range(1800):
            write_json(output / "heartbeat.json", {"pid": os.getpid(), "checked_at": time.time(), "phase": state["phase"]}) if _ % 30 == 0 else None
            time.sleep(1)
            if time.time() >= deadline:
                break
    if not available:
        state.update(phase="STOP_SERVICE_UNAVAILABLE_AFTER_6H", overall_task_complete=False)
        write_json(path, state)
        return
    dev, heldout = output / "development", output / "heldout"
    for phase, cohort, target in [("DEVELOPMENT", args.dev_cohort, dev), ("FINAL_HELDOUT", args.heldout_cohort, heldout)]:
        marker = target / ("development_complete.json" if phase == "DEVELOPMENT" else "heldout_complete.json")
        if marker.exists():
            continue
        remaining_tokens = state["token_cap"] - state.get("prior_reserved_tokens", 0) - sum(p.get("usage", {}).get("total_tokens", 2000) for p in state["probes"])
        disk = shutil.disk_usage(ROOT)
        allocated = project_allocated_bytes(ROOT)
        disk_cap_gib = state["additional_disk_gib"]
        disk_reason = disk_guard_reason(allocated, disk.free, disk_cap_gib)
        state["disk_accounting"] = "project_total_allocated_v1"
        if dev.exists() and (dev / "manifest.json").exists() and phase == "FINAL_HELDOUT":
            collect(dev)
            dm = json.loads((dev / "manifest.json").read_text())
            remaining_tokens -= sum(a.get("total_tokens", 0) + a.get("uncertain_reserved_tokens", 0)
                                    for j in dm["jobs"].values() for a in j["attempts"])
            freeze = {"created_at": time.time(), "source_commit": state["source_commit"],
                "source_sha256": json.loads((dev / "source_sha256.json").read_text()),
                "configs": {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in (dev / "configs").glob("*.yaml")},
                "selection": "Four preregistered main methods; no winner selected from test data",
                "heldout_cohort_sha256": hashlib.sha256(cohort.read_bytes()).hexdigest()}
            write_json(output / "final_freeze.json", freeze)
        hours = remaining_hours(state["started_at"], state["wall_hours"], time.time())
        if (hours is not None and hours <= 0) or remaining_tokens < 200000 or disk_reason:
            state.update(phase="STOP_RESOURCE_BEFORE_" + phase, resource_stop={
                "remaining_hours": hours, "remaining_tokens": remaining_tokens, "disk_reason": disk_reason,
                "project_allocated_bytes": allocated, "shared_free_bytes": disk.free})
            write_json(path, state)
            return
        command = [sys.executable, "-u", str(ROOT / "scripts/evidence/run_research_campaign.py"),
            "--output", str(target), "--cohort", str(cohort), "--config", str(args.config),
            "--token-cap", str(remaining_tokens), "--disk-gib", str(disk_cap_gib)]
        command += ["--no-wall-limit"] if hours is None else ["--hours", str(hours)]
        if (target / "manifest.json").exists():
            with (ROOT / "research/campaign.lock").open("a") as resumed_lock:
                fcntl.flock(resumed_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                child_state = json.loads((target / "manifest.json").read_text())
                if hours is None and child_state["limits"]["hours"] is not None:
                    raise ValueError("Existing controller has an unmigrated finite time policy")
                child_state["limits"]["tokens"] = min(child_state["limits"]["tokens"], remaining_tokens)
                write_json(target / "manifest.json", child_state)
            command.append("--resume")
        elif phase == "DEVELOPMENT" and args.prepared_control:
            command += ["--prepared-control", str(args.prepared_control)]
        if args.base_run:
            command += ["--base-run", str(args.base_run)]
        state.update(phase=phase, active_campaign=str(target))
        write_json(path, state)
        with (output / (phase.lower() + ".log")).open("a") as log:
            child = subprocess.Popen(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT,
                                     stdin=subprocess.DEVNULL, start_new_session=True)
        state["child_pid"] = child.pid
        write_json(path, state)
        while child.poll() is None:
            write_json(output / "heartbeat.json", {"pid": os.getpid(), "child_pid": child.pid, "checked_at": time.time(), "phase": phase})
            if wall_expired(state["started_at"], state["wall_hours"], time.time()):
                os.killpg(child.pid, signal.SIGTERM)
                child.wait(timeout=20)
                state.update(phase="STOP_HARD_WALL_TIMEOUT", overall_task_complete=False)
                write_json(path, state)
                return
            time.sleep(10)
        if child.returncode or not marker.exists():
            state.update(phase="STOP_INSPECT_" + phase, child_returncode=child.returncode, overall_task_complete=False)
            write_json(path, state)
            return
    # Raw automatic statistics are a handoff for final mechanism/failure review, not fabricated research conclusions.
    state.update(phase="RESULTS_COLLECTED_FINAL_FAILURE_REVIEW", overall_task_complete=False, finished_at=time.time())
    write_json(path, state)


if __name__ == "__main__":
    main()
