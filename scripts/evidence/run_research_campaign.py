"""Persistent, bounded, sequential real-model research with fresh actor/evaluator guests."""

import argparse
import fcntl
import hashlib
import json
import os
import shutil
import signal
import stat
import subprocess
import sys
import time
import traceback
from pathlib import Path

import yaml

import run_dev_pilot as legacy
from linux_vm import ROOT, alive, load_state, stop
from research_cohort import ASSETS, cohort_paths, materialize, prepare_task, write_json
from research_report import collect
from research_time_policy import remaining_hours, wall_expired

METHODS = ("original", "truncate", "evidence_v0", "evidence_v1", "fit_first_only", "fit_first_plus_ledger")
MAIN = METHODS[:4]
EXPECTED = {"Submitted", "ContextBudgetError", "LimitsExceeded", "TimeExceeded", "RepeatedFormatError"}


def project_allocated_bytes(root: Path) -> int:
    total, seen, pending = 0, set(), [root]
    while pending:
        path = pending.pop()
        try:
            metadata = path.lstat()
        except FileNotFoundError:
            continue
        identity = (metadata.st_dev, metadata.st_ino)
        if identity in seen:
            continue
        seen.add(identity)
        total += metadata.st_blocks * 512
        if stat.S_ISDIR(metadata.st_mode):
            pending.extend(path.iterdir())
    return total


def disk_guard_reason(allocated: int, free: int, limit_gib: int) -> str | None:
    if free < 50 * 1024**3:
        return "shared_disk_low_free_space"
    if allocated >= limit_gib * 1024**3:
        return "project_total_allocation_cap"
    return None


def configure(base: dict, method: str, pressure: bool = False) -> dict:
    if method not in METHODS + ("without_coverage", "without_state", "without_recovery"):
        raise ValueError("Unknown or retired method; replay historical variants with their original frozen source")
    cfg = json.loads(json.dumps(base))
    cfg.update(context_policy="legacy", observe_progress=True)
    cfg["environment"]["strict_shell"] = True
    cfg["selection"].update(mode=method if method in {"original", "truncate"} else "evidence", budget_accounting="actual_v2",
                            max_requests=cfg["agent"]["step_limit"], request_attempts=2, retry_backoff_seconds=10)
    cfg["experiment_protocol"] = "actual_v2_explicit_retry_v1"
    if pressure:
        cfg["selection"].update(context_window=8192, evidence_budget=2048)
    if method not in {"original", "truncate", "evidence_v0"}:
        rc = {"history_policy": "fit_first_with_evidence", "ledger": True, "coverage": True,
              "state": True, "recovery": True, "max_calls": cfg["agent"]["step_limit"],
              "max_seconds": cfg["agent"]["wall_time_limit_seconds"]}
        if method == "fit_first_only":
            rc.update(history_policy="fit_first", ledger=False, coverage=False, state=False, recovery=False)
        elif method == "fit_first_plus_ledger":
            rc.update(history_policy="fit_first", coverage=False, state=False, recovery=False)
        elif method.startswith("without_"):
            rc[method.removeprefix("without_")] = False
        cfg.update(context_policy="research_v1", research=rc)
    return cfg


def process_run(command: list[str], log: Path, timeout: int, output: Path, state: dict):
    with log.open("w") as stream:
        process = subprocess.Popen(command, cwd=ROOT, stdout=stream, stderr=subprocess.STDOUT,
            stdin=subprocess.DEVNULL, start_new_session=True,
            env=os.environ | {"MSWEA_SILENT_STARTUP": "1", "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                              "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT": "1",
                              "MSWEA_GLOBAL_CONFIG_DIR": str(ROOT / ".runtime/mini-config")})
    began = time.monotonic()
    write_json(output / "child.json", {"pid": process.pid, "command": command, "started_at": time.time()})
    try:
        while process.poll() is None:
            write_json(output / "heartbeat.json", {"pid": os.getpid(), "child_pid": process.pid,
                "child_alive": True, "checked_at": time.time(), "elapsed_seconds": time.monotonic() - began,
                "stage": state["stage"], "current_job": state.get("current_job")})
            if time.monotonic() - began > timeout:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
                process.wait()
                raise TimeoutError("Actor hard timeout")
            time.sleep(10)
    finally:
        if process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            process.wait(timeout=15)
    return process.returncode


def usage(trajectory: dict) -> dict:
    records = trajectory.get("context_selection", {}).get("records", [])
    incoming = sum(r.get("usage", {}).get("prompt_tokens", 0) for r in records)
    outgoing = sum(r.get("usage", {}).get("completion_tokens", 0) for r in records)
    unknown = sum(r.get("request_reservation", 0) for r in records if r.get("usage_missing"))
    if trajectory.get("artifact_invalid"):
        unknown += 200000
    counted = [r for r in records if r.get("usage")]
    return {"input_tokens": incoming, "output_tokens": outgoing, "total_tokens": incoming + outgoing,
            "agent_queries": trajectory.get("context_selection", {}).get("agent_queries"),
            "uncertain_reserved_tokens": unknown, "http_requests": len(records),
            "usage_bearing_requests": len(counted),
            "all_token_counts_match": bool(counted) and all(r.get("tokenizer_exact_match") for r in counted),
            "context_pressure_requests": sum(r.get("selection_trigger") == "overflow" for r in records),
            "selection_seconds": sum(r.get("selection_seconds", 0) for r in records),
            "selection_host_cpu_seconds": sum(r.get("selection_host_cpu_seconds", 0) for r in records),
            "model_seconds": sum(r.get("model_seconds", 0) for r in records),
            "repository_scan_seconds": max((r.get("repository_scan_seconds_total", 0) for r in records), default=0),
            "observer_overhead": trajectory.get("observer_overhead", {}),
            "repeated_operations": trajectory.get("observed_progress", {}).get("repeated_operations", 0),
            "invalid_tests": len(trajectory.get("observed_progress", {}).get("invalid_tests", [])),
            "reserved_tokens": trajectory.get("context_selection", {}).get("reserved_tokens", 0)}


def fatal_api_failure(trajectory: dict) -> dict | None:
    records = trajectory.get("context_selection", {}).get("records", [])
    if trajectory.get("info", {}).get("exit_status") == "TokenizerMismatchError" or any(
        r.get("request_error_type") == "TokenizerMismatchError" or r.get("counter_underestimated")
        or r.get("tokenizer_exact_match") is False for r in records
    ):
        return {"category": "tokenizer_mismatch"}
    for record in records:
        if record.get("request_error_status") in {401, 403, 429}:
            return {"category": "quota_or_auth", "status": record["request_error_status"], "step": record.get("step")}
    return None


def read_trajectory(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as error:
        issue = {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "error": str(error)}
        write_json(path.parent / "trajectory_read_error.json", issue)
        return {"artifact_invalid": issue}


def interrupted_usage(attempt: Path) -> dict:
    result = usage(read_trajectory(attempt / "actor/trajectory.traj.json"))
    if (attempt / "actor/manifest.json").exists():
        result["uncertain_reserved_tokens"] = max(result["uncertain_reserved_tokens"], 200000 - result["total_tokens"])
    return result


def cleanup_vm(output: Path):
    for registry in output.glob("**/active_vm.json"):
        vm = Path(json.loads(registry.read_text())["run_dir"])
        if not vm.resolve().is_relative_to((ROOT / ".runtime/isolation/linux_vm/runs").resolve()):
            raise ValueError("Refuse cleanup outside project VM runs")
        if alive(load_state(vm)):
            stop(vm)


def main():
    def terminate(*_):
        raise KeyboardInterrupt("Controller received termination; preserve and clean owned guests")

    signal.signal(signal.SIGTERM, terminate)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cohort", type=Path, required=True)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--token-cap", type=int, default=50000000)
    time_limit = parser.add_mutually_exclusive_group()
    time_limit.add_argument("--hours", type=float, default=72)
    time_limit.add_argument("--no-wall-limit", action="store_true",
                            help="No overall campaign deadline; trajectory/resource limits remain")
    parser.add_argument("--disk-gib", type=int, default=80)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--prepared-control", type=Path)
    parser.add_argument("--base-run", type=Path, help="Clean operator-prepared infrastructure VM on this instance")
    args = parser.parse_args()
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / "artifacts/research_v2").resolve()):
        parser.error("Output must be a research artifacts directory")
    output.mkdir(parents=True, exist_ok=True)
    lock = (ROOT / "research/campaign.lock").open("a")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    cohort = json.loads(args.cohort.read_text())
    public, private, _ = cohort_paths(cohort["split"])
    state_path = output / "manifest.json"
    initial_disk = shutil.disk_usage(ROOT)
    if state_path.exists():
        if not args.resume:
            raise ValueError("Existing campaign requires explicit resume")
        state = json.loads(state_path.read_text())
        if state["cohort_sha256"] != hashlib.sha256(args.cohort.read_bytes()).hexdigest():
            raise ValueError("Cohort changed after freeze")
        for jkey, job in state["jobs"].items():
            if job["status"] == "Running":
                child = output / "child.json"
                if child.exists():
                    registered = json.loads(child.read_text())
                    cmdline = Path(f"/proc/{registered['pid']}/cmdline")
                    if cmdline.exists() and str(output).encode() in cmdline.read_bytes():
                        raise ValueError("Prior actor/evaluator still running; inspect before resuming")
                job["status"] = "Interrupted"
                attempt = Path(job["active_attempt"])
                trajectory_path = attempt / "actor/trajectory.traj.json"
                task_id, method, setting = jkey.split("/")
                job["attempts"].append(interrupted_usage(attempt) | {"task_id": task_id, "method": method, "setting": setting,
                                                                  "attempt": str(attempt), "interrupted": True})
                cleanup_vm(attempt / "evaluation")
        cleanup_vm(output)
    else:
        materialize(cohort)
        state = {"created_at": time.time(), "started_at": time.time(), "stage": "PILOT", "jobs": {},
                 "prepared": {}, "controls": {}, "cohort_sha256": hashlib.sha256(args.cohort.read_bytes()).hexdigest(),
                 "limits": {"tokens": args.token_cap, "hours": None if args.no_wall_limit else args.hours, "disk_gib": args.disk_gib,
                            "api_money": 0, "gpu_hours": 0, "max_attempts_per_job": 2},
                 "initial_free_disk": initial_disk.free, "disk_accounting": "project_total_allocated_v1",
                 "api_authorization": "User: school free quota until exhausted; never paid fallback",
                 "overall_task_complete": False, "source_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()}
        (output / "cohort.json").write_bytes(args.cohort.read_bytes())
        frozen = output / "configs"
        frozen.mkdir()
        base = yaml.safe_load(args.config.read_text())
        for method in METHODS + ("without_coverage", "without_state", "without_recovery"):
            (frozen / (method + ".yaml")).write_text(yaml.safe_dump(configure(base, method), sort_keys=False))
        for method in MAIN:
            (frozen / (method + "_pressure.yaml")).write_text(yaml.safe_dump(configure(base, method, True), sort_keys=False))
        write_json(output / "config_sha256.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in frozen.glob("*.yaml")})
        paths = [*ROOT.glob("src/minisweagent/evidence/*.py"), ROOT / "src/minisweagent/environments/qemu.py",
                 ROOT / "src/minisweagent/run/evidence_vm_tokens.py", Path(__file__), ROOT / "scripts/evidence/research_cohort.py",
                 ROOT / "scripts/evidence/research_report.py", ROOT / "scripts/evidence/run_dev_pilot.py",
                 ROOT / "scripts/evidence/research_time_policy.py"]
        write_json(output / "source_sha256.json", {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths})
        write_json(state_path, state)
        if args.prepared_control:
            control = json.loads(args.prepared_control.read_text())
            task_id = control["baseline"]["instance_id"]
            if task_id not in {t["instance_id"] for t in cohort["ordered_tasks"]}:
                raise ValueError("Prevalidated environment is outside frozen cohort")
            if control["baseline"]["resolved"] or any(control["baseline"]["missing"].values()) or control["baseline"]["failure"]["PASS_TO_PASS"] or not control["gold"]["resolved"]:
                raise ValueError("Prevalidated controls did not pass")
            parent = Path(control["base"])
            state["prepared"][task_id] = str(parent)
            state["controls"][task_id] = {"baseline_fails": True, "gold_passes": True,
                "path": str(args.prepared_control), "parent_sha256": hashlib.sha256(Path(load_state(parent)["overlay"]).read_bytes()).hexdigest()}
            write_json(state_path, state)
    if args.no_wall_limit and state["limits"]["hours"] is not None:
        raise ValueError("Existing finite campaign requires a recorded time-policy amendment")
    remaining_hours(state["started_at"], state["limits"]["hours"], time.time())
    # Refuse to execute a changed algorithm under a previously frozen campaign name.
    for name, expected in json.loads((output / "source_sha256.json").read_text()).items():
        if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
            raise ValueError("Frozen campaign source changed: " + name)
    frozen_sources = json.loads((output / "source_sha256.json").read_text())
    frozen_configs = json.loads((output / "config_sha256.json").read_text())
    state.update(controller_pid=os.getpid(), gpu_state="Reserved_for_research", gpu_pending=False)
    write_json(state_path, state)
    legacy.PRIVATE = private
    if args.base_run:
        base_run = args.base_run.resolve()
    elif state.get("base_run"):
        base_run = Path(state["base_run"])
    else:
        base_run = Path(json.loads((ROOT / "artifacts/experiments/glm_dev_pilot_20261108T141051Z/prepared_bases.json").read_text())["marshmallow-code__marshmallow-1343"])
    if state.get("base_run") and str(base_run) != state["base_run"]:
        raise ValueError("Infrastructure base changed after campaign freeze")
    base_state = load_state(base_run)
    if base_state.get("task_executed") or alive(base_state):
        raise ValueError("Infrastructure base must be stopped and not used by an actor/evaluator")
    base_digest = hashlib.sha256(Path(base_state["overlay"]).read_bytes()).hexdigest()
    if state.get("base_sha256", base_digest) != base_digest:
        raise ValueError("Infrastructure base bytes changed after campaign freeze")
    state.update(base_run=str(base_run), base_sha256=base_digest)
    write_json(state_path, state)
    tasks = {t["instance_id"]: json.loads((public / t["instance_id"] / "task.json").read_text()) for t in cohort["ordered_tasks"]}
    stages = [("PILOT", cohort["pilot_ids"], METHODS, "main"),
              ("MEDIUM", cohort["medium_ids"], MAIN, "main"),
              ("LARGE_AVAILABLE_DEV", cohort["large_ids"], METHODS, "main"),
              ("ABLATION", cohort["pilot_ids"], ("without_coverage", "without_state", "without_recovery"), "main"),
              ("CONTEXT_PRESSURE", cohort["pilot_ids"], MAIN, "pressure")]
    if cohort["split"] == "test":
        stages = [("FINAL_HELDOUT", cohort["large_ids"], MAIN, "main")]
    state["stage_plan"] = [{"stage": s, "task_ids": ids, "methods": list(methods), "setting": setting}
                           for s, ids, methods, setting in stages]
    for _, task_ids, methods, setting in stages:
        for task_id in task_ids:
            for method in methods:
                state["jobs"].setdefault(task_id + "/" + method + "/" + setting, {"status": "Pending", "attempts": []})
    write_json(state_path, state)
    try:
        for stage, task_ids, methods, setting in stages:
            state["stage"] = stage
            write_json(state_path, state)
            for task_id in task_ids:
                task = tasks[task_id]
                for method in sorted(methods, key=lambda m: hashlib.sha256((task_id + setting + m).encode()).hexdigest()):
                    key = task_id + "/" + method + "/" + setting
                    job = state["jobs"].setdefault(key, {"status": "Pending", "attempts": []})
                    if job["status"] in {"Completed", "Failed", "Invalid"}:
                        continue
                    accounted = sum(a.get("total_tokens", 0) + a.get("uncertain_reserved_tokens", 0)
                                    for j in state["jobs"].values() for a in j["attempts"])
                    if accounted + 200000 > state["limits"]["tokens"]:
                        raise RuntimeError("STOP_RESOURCE: cumulative token cap")
                    if wall_expired(state["started_at"], state["limits"]["hours"], time.time()):
                        raise RuntimeError("STOP_RESOURCE: campaign wall-clock cap")
                    disk = shutil.disk_usage(ROOT)
                    disk_reason = disk_guard_reason(project_allocated_bytes(ROOT), disk.free, state["limits"]["disk_gib"])
                    if disk_reason:
                        raise RuntimeError("STOP_RESOURCE: " + disk_reason)
                    if task_id not in state["prepared"]:
                        attempt = output / "preparation" / task_id
                        if attempt.exists():
                            attempt = attempt.with_name(attempt.name + "_retry_" + str(int(time.time())))
                        try:
                            parent = prepare_task(task, base_run, attempt)
                            baseline = legacy.evaluate(parent, task, attempt / "controls/baseline", "")
                            row = json.loads((private / (task_id + ".json")).read_text())
                            gold = legacy.evaluate(parent, task, attempt / "controls/gold", row["patch"])
                            if baseline["resolved"] or any(baseline["missing"].values()) or baseline["failure"]["PASS_TO_PASS"] or not gold["resolved"]:
                                raise ValueError("Environment control invalid; no actor model score is produced")
                            state["prepared"][task_id] = str(parent)
                            state["controls"][task_id] = {"baseline_fails": True, "gold_passes": True,
                                "path": str(attempt / "controls"),
                                "parent_sha256": hashlib.sha256(Path(load_state(parent)["overlay"]).read_bytes()).hexdigest()}
                        except Exception as error:
                            write_json(attempt / "preparation_error.json", {"type": type(error).__name__, "message": str(error), "traceback": traceback.format_exc()})
                            for jkey, jstate in state["jobs"].items():
                                if jkey.startswith(task_id + "/"):
                                    jstate.update(status="Invalid", reason="environment_control_or_preparation", attempts=[])
                            write_json(state_path, state)
                            collect(output)
                            continue
                        write_json(state_path, state)
                    parent = Path(state["prepared"][task_id])
                    if load_state(parent).get("task_executed") or hashlib.sha256(Path(load_state(parent)["overlay"]).read_bytes()).hexdigest() != state["controls"][task_id]["parent_sha256"]:
                        raise ValueError("Trusted base modified; stop campaign")
                    while len(job["attempts"]) < state["limits"]["max_attempts_per_job"]:
                        accounted = sum(a.get("total_tokens", 0) + a.get("uncertain_reserved_tokens", 0)
                                        for j in state["jobs"].values() for a in j["attempts"])
                        if accounted + 200000 > state["limits"]["tokens"]:
                            raise RuntimeError("STOP_RESOURCE: token admission cap before retry")
                        attempt = output / "attempts" / task_id / method / setting / str(len(job["attempts"]) + 1)
                        attempt.mkdir(parents=True)
                        job.update(status="Running", active_attempt=str(attempt))
                        state["current_job"] = key
                        write_json(state_path, state)
                        run = legacy.fresh(parent, output)
                        cfg = output / "configs" / (method + ("_pressure" if setting == "pressure" else "") + ".yaml")
                        trajectory, result = {}, {}
                        try:
                            if hashlib.sha256(cfg.read_bytes()).hexdigest() != frozen_configs[cfg.name]:
                                raise ValueError("Frozen experiment config changed")
                            for name, expected in frozen_sources.items():
                                if hashlib.sha256((ROOT / name).read_bytes()).hexdigest() != expected:
                                    raise ValueError("Frozen experiment source changed: " + name)
                            command = [sys.executable, "-m", "minisweagent.run.evidence_vm_tokens", "--config", str(cfg),
                                "--issue", str(public / task_id / "issue.txt"), "--output", str(attempt / "actor"),
                                "--vm-run", str(run), "--task-id", task_id]
                            process_run(command, attempt / "actor.log", 1980, output, state)
                            trajectory = read_trajectory(attempt / "actor/trajectory.traj.json")
                            if trajectory.get("artifact_invalid"):
                                raise ValueError("Interrupted/corrupt trajectory; raw bytes preserved")
                            exit_status = trajectory["info"]["exit_status"]
                            if exit_status not in EXPECTED:
                                raise RuntimeError("Invalid actor exit: " + exit_status)
                            stop(run)
                            patch_path = attempt / "actor/submission.patch"
                            patch = patch_path.read_text() if patch_path.exists() else ""
                            evaluation = legacy.evaluate(parent, task, attempt / "evaluation", patch)
                            result = usage(trajectory) | {"task_id": task_id, "method": method, "setting": setting,
                                "exit_status": exit_status, "resolved": evaluation["resolved"],
                                "submitted": exit_status == "Submitted", "valid_patch": bool(patch.strip()) and evaluation["patch_applicable"] and not evaluation.get("rejected_test_modification", False),
                                "attempt": str(attempt), "wall_seconds": time.time() - json.loads((attempt / "actor/manifest.json").read_text())["started_at"]}
                            job.update(status="Completed" if result["resolved"] else "Failed", result=result)
                        except Exception as error:
                            if (attempt / "actor/trajectory.traj.json").exists():
                                trajectory = read_trajectory(attempt / "actor/trajectory.traj.json")
                            result = usage(trajectory) | {"task_id": task_id, "method": method, "setting": setting,
                                "attempt": str(attempt), "error_type": type(error).__name__, "error": str(error),
                                "resolved": False, "submitted": False, "valid_patch": False}
                            write_json(attempt / "error.json", result | {"traceback": traceback.format_exc()})
                            job.update(status="Invalid", result=result)
                            # Finite recovery only for transport/server failures; quota/auth/drift do not spin.
                            if "Frozen experiment" in str(error):
                                raise RuntimeError("STOP_INTEGRITY: frozen config/source changed") from error
                            fatal = fatal_api_failure(trajectory)
                            if fatal:
                                write_json(attempt / "fatal_api_failure.json", fatal)
                                raise RuntimeError("STOP_API: quota/auth/tokenizer mismatch; all attempts preserved") from error
                        finally:
                            cleanup_vm(output)
                            if not result:
                                result = interrupted_usage(attempt) | {"task_id": task_id, "method": method, "setting": setting,
                                    "attempt": str(attempt), "interrupted": True, "resolved": False,
                                    "submitted": False, "valid_patch": False}
                                job.update(status="Interrupted", result=result)
                            job["attempts"].append(result)
                            write_json(state_path, state)
                            collect(output)
                        if job["status"] in {"Completed", "Failed"}:
                            break
                        if len(job["attempts"]) < state["limits"]["max_attempts_per_job"]:
                            job["status"] = "Interrupted"
                            time.sleep(30)
                    if job["status"] == "Invalid":
                        raise RuntimeError("STOP_INFRA: repeated invalid actor/evaluator; inspect before scaling")
            report = collect(output)
            valid_main = [report["methods"].get(m + ":main", {}).get("valid_trajectories", 0) for m in MAIN]
            minimum = 8 if stage == "PILOT" else (int(0.8 * len(task_ids)) if stage == "FINAL_HELDOUT" else min(16, len(cohort["medium_ids"])))
            if min(valid_main) < minimum:
                raise RuntimeError("STOP_INFRA: insufficient independently validated tasks; review recorded environment failures")
            observed = {}
            for jstate in state["jobs"].values():
                if jstate["status"] in {"Completed", "Failed"}:
                    result = jstate["result"]
                    observed.setdefault((result["method"], result["setting"]), []).append(result["total_tokens"])
            projected_tokens = 0.0
            for jkey, jstate in state["jobs"].items():
                if jstate["status"] not in {"Pending", "Interrupted"}:
                    continue
                _, m, setting = jkey.split("/")
                samples = observed.get((m, setting)) or observed.get(("evidence_v1", "main")) or [200000]
                projected_tokens += sum(samples) / len(samples)
            write_json(output / (stage + "_gate.json"), {"finished_at": time.time(), "valid_chain": True,
                "report": report["status_counts"], "algorithm_superiority_required": False,
                "cost_projection": {"actual_tokens": sum(a.get("total_tokens", 0) for j in state["jobs"].values() for a in j["attempts"]),
                                    "estimated_remaining_tokens": round(projected_tokens),
                                    "projection_basis": "Observed valid trajectories by method/setting; unseen ablations use Evidence-v1 mean; bounds still enforced per admission",
                                    "api_money": 0, "basis": "school free quota"}})
        state.update(stage="HELDOUT_COLLECTED" if cohort["split"] == "test" else "DEVELOPMENT_ANALYZED_FINAL_FREEZE_REQUIRED", overall_task_complete=False)
        write_json(output / ("heldout_complete.json" if cohort["split"] == "test" else "development_complete.json"), {"finished_at": time.time(), "independent_tasks": len(tasks),
            "next": "Analyze development, freeze configuration, then held-out evaluation; do not tune using test outcomes"})
    except Exception as error:
        state.update(stop_reason=str(error), stopped_at=time.time(), overall_task_complete=False)
        write_json(output / "stop.json", {"reason": str(error), "traceback": traceback.format_exc()})
        raise
    finally:
        cleanup_vm(output)
        for jkey, job in state["jobs"].items():
            if job["status"] == "Running":
                task_id, method, setting = jkey.split("/")
                attempt = Path(job["active_attempt"])
                result = interrupted_usage(attempt) | {"task_id": task_id, "method": method, "setting": setting,
                    "attempt": str(attempt), "interrupted": True, "resolved": False, "submitted": False, "valid_patch": False}
                job.update(status="Interrupted", result=result)
                job["attempts"].append(result)
        state["controller_pid"] = None
        write_json(state_path, state)
        collect(output)


if __name__ == "__main__":
    main()
