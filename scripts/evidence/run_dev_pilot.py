"""Three-task development pilot with offline QEMU guests and private evaluation."""

import argparse
import ast
import hashlib
import json
import os
import re
import shlex
import subprocess
import sys
import tarfile
import time
from pathlib import Path

import yaml

from linux_vm import ROOT, clone, load_state, ssh_arguments, start, stop
from run_vm_smoke import ready
from minisweagent.environments.qemu import QemuEnvironment

TASKS = ROOT / "artifacts/tasks/dev_pilot_20261108"
PREPARATION = ROOT / "artifacts/preparation/real_pilot"
PRIVATE = ROOT / ".runtime/evaluator/real_pilot"
HARNESS = ROOT / ".runtime/evaluator/harness/SWE-bench-726c5461e2ef52d83cf1ea2107870a8bb3328d57"
MODES = ["original", "truncate", "evidence"]


def save(path, value):
    path.write_text(json.dumps(value, indent=2))


def guest(run, command, timeout=300, cwd="/work"):
    value = QemuEnvironment(run_dir=str(run), cwd=cwd, timeout=timeout).execute({"command": command})
    if value["returncode"]:
        raise RuntimeError(value["output"][-6000:])
    return value["output"]


def heldout_evaluator_command(run: Path, command: str, timeout: int = 1800) -> dict:
    if not 0 < timeout <= 1800:
        raise ValueError("Independent heldout evaluation requires a bounded timeout")
    directory = "/work/.independent_evaluation_" + str(time.time_ns())
    output, status = directory + "/output.txt", directory + "/exit_code"
    guest(run, "command -v timeout nohup && mkdir -m 700 " + shlex.quote(directory))
    wrapped = shlex.join(["timeout", "--signal=TERM", "--kill-after=5s", str(timeout), "bash", "-c", command])
    wrapped += " > " + shlex.quote(output) + " 2>&1; result=$?; printf '%s\\n' \"$result\" > " + shlex.quote(status + ".tmp")
    wrapped += " && mv " + shlex.quote(status + ".tmp") + " " + shlex.quote(status)
    guest(run, "nohup bash -c " + shlex.quote(wrapped) + " </dev/null >/dev/null 2>&1 &", cwd="/work/testbed", timeout=30)
    deadline = time.monotonic() + timeout + 60
    while time.monotonic() < deadline:
        state = guest(run, "if test -f " + shlex.quote(status) + "; then cat " + shlex.quote(status)
                      + "; else printf WAIT; fi", timeout=30).strip()
        if state != "WAIT":
            if not state.isdigit():
                raise ValueError("Independent evaluator returned an invalid exit-code record")
            value = QemuEnvironment(run_dir=str(run), cwd="/work/testbed", timeout=30).execute(
                {"command": "cat " + shlex.quote(output)})
            if value["returncode"]:
                raise RuntimeError("Independent evaluator output could not be retrieved")
            value["returncode"] = int(state)
            value["extra"].update(timed_out=int(state) == 124, independent_evaluator_timeout_seconds=timeout)
            value["exception_info"] = "Independent evaluator timed out" if int(state) == 124 else ""
            return value
        time.sleep(3)
    raise TimeoutError("Independent evaluator supervision exceeded its bounded deadline")


def transfer(run, source, target):
    with source.open("rb") as stream:
        subprocess.run(ssh_arguments(run, load_state(run)) + ["cat > " + shlex.quote(target)],
                       stdin=stream, capture_output=True, check=True, timeout=180)


def fresh(source, out):
    run = clone(source)
    save(out / "active_vm.json", {"run_dir": str(run), "stage": "boot"})
    start(run)
    ready(run)
    return run


def test_files(row):
    names = re.findall(r"^diff --git a/(.+?) b/(.+)$", row["test_patch"], re.M)
    files = sorted({b for a, b in names})
    if not files or any(Path(p).is_absolute() or ".." in Path(p).parts for p in files):
        raise ValueError("Invalid private test patch paths")
    return files


def prepare(task, base, out):
    task_id = task["instance_id"]
    run = fresh(base, out)
    try:
        guest(run, "python3 -c " + shlex.quote("import pathlib,shutil; r=pathlib.Path('/work'); "
            "[(shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()) for p in r.iterdir()]"))
        transfer(run, PREPARATION / "cpython39_standalone.tar.gz", "/work/python39.tar.gz")
        transfer(run, PREPARATION / (task_id + ".bundle"), "/work/source.bundle")
        transfer(run, PREPARATION / "cp39_wheels.tar", "/work/wheels.tar")
        command = " && ".join([
            "tar -xzf /work/python39.tar.gz -C /work",
            "mkdir /work/wheels /work/bin",
            "tar -xf /work/wheels.tar -C /work/wheels",
            "git init -q /work/testbed",
            "git -C /work/testbed bundle unbundle /work/source.bundle",
            "printf '%s\\n' " + task["base_commit"] + " > /work/testbed/.git/shallow",
            "git -C /work/testbed checkout -q --detach " + task["base_commit"],
            "/work/python/bin/python3.9 -m pip install --no-index --find-links=/work/wheels "
                "pytest==7.4.4 setuptools==65.5.0 wheel==0.41.3 pytz==2023.3.post1 simplejson==3.19.2 "
                "python-dateutil==2.8.2 lazy-object-proxy==1.9.0 wrapt==1.14.1 typing-extensions==4.8.0 nose==1.3.7",
            "/work/python/bin/python3.9 -m pip install --no-index --no-deps --no-build-isolation -e /work/testbed",
            "ln -s /work/python/bin/python3.9 /work/bin/python",
            "ln -s /work/python/bin/python3.9 /work/bin/python3",
            "ln -s /work/python/bin/pytest /work/bin/pytest",
            "rm /work/source.bundle /work/python39.tar.gz /work/wheels.tar",
            "rm -r /work/wheels",
            "git -C /work/testbed status --porcelain",
            "/work/bin/python -m pip freeze",
        ])
        (out / (task_id + "_environment.txt")).write_text(guest(run, command))
        if guest(run, "git status --porcelain", cwd="/work/testbed").strip():
            raise ValueError("Dependency installation changed tracked/unignored repository files")
        save(run / "task_preparation.json", {"instance_id": task_id, "base_commit": task["base_commit"],
             "python": "3.9.20", "contains_gold_or_private_tests": False})
    finally:
        stop(run)
    return run


def parse_official(log):
    source = (HARNESS / "swebench/harness/log_parsers/python.py").read_text()
    node = next(n for n in ast.parse(source).body if isinstance(n, ast.FunctionDef) and n.name == "parse_log_pytest")
    # Execute the exact standalone official parser function; avoid importing Docker or collection modules.
    from enum import Enum
    class TestStatus(Enum):
        PASSED = "PASSED"
        FAILED = "FAILED"
        ERROR = "ERROR"
        SKIPPED = "SKIPPED"
        XFAIL = "XFAIL"
    namespace = {"TestStatus": TestStatus, "TestSpec": object}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "official_parse_log_pytest", "exec"), namespace)
    return namespace["parse_log_pytest"](log, None)


def evaluate(base, task, out, patch):
    out.mkdir(parents=True)
    row = json.loads((PRIVATE / (task["instance_id"] + ".json")).read_text())
    run = fresh(base, out)
    state = load_state(run)
    state["task_executed"] = True
    save(run / "state.json", state)
    save(out / "vm.json", {"run_dir": str(run), "independent_of_actor": True})
    try:
        patch_path = out / "candidate.patch"
        patch_path.write_text(patch)
        transfer(run, patch_path, "/work/candidate.patch")
        test_path = out / "private_test.patch"
        test_path.write_text(row["test_patch"])
        test_path.chmod(0o600)
        transfer(run, test_path, "/work/private_test.patch")
        changed = guest(run, "git apply --numstat /work/candidate.patch", cwd="/work/testbed") if patch.strip() else ""
        test_names = test_files(row)
        result = {"kind": "SWE-bench Lite " + task.get("split", "dev") + "; QEMU-adapted evaluation, not official Docker score",
                  "instance_id": task["instance_id"], "patch_sha256": hashlib.sha256(patch.encode()).hexdigest(),
                  "resolved": False, "patch_applicable": True, "test_files": test_names}
        if patch.strip():
            check = QemuEnvironment(run_dir=str(run), cwd="/work/testbed", timeout=60).execute(
                {"command": "git apply --check /work/candidate.patch"})
            result["patch_applicable"] = check["returncode"] == 0
            result["apply_output"] = check["output"]
            if not result["patch_applicable"]:
                save(out / "evaluation.json", result)
                return result
            touched = {line.split("\t", 2)[-1] for line in changed.splitlines()}
            result["changed_files"] = sorted(touched)
            if touched.intersection(test_names) or any("test" in Path(p).parts or "tests" in Path(p).parts for p in touched):
                result["rejected_test_modification"] = True
                save(out / "evaluation.json", result)
                return result
            guest(run, "git apply /work/candidate.patch", cwd="/work/testbed")
        guest(run, "git apply /work/private_test.patch", cwd="/work/testbed")
        pytest_files = [name for name in test_names if Path(name).suffix == ".py"]
        if not pytest_files:
            raise ValueError("Private test patch contains no Python pytest target")
        command = "pytest -rA " + " ".join(shlex.quote(p) for p in pytest_files)
        value = (heldout_evaluator_command(run, command) if task.get("split") == "test" else
                 QemuEnvironment(run_dir=str(run), cwd="/work/testbed", timeout=300).execute({"command": command}))
        (out / "test_output.txt").write_text(value["output"])
        statuses = parse_official(value["output"])
        expected = {k: json.loads(row[k]) if isinstance(row[k], str) else row[k] for k in ["FAIL_TO_PASS", "PASS_TO_PASS"]}
        missing = {k: [t for t in tests if t not in statuses] for k, tests in expected.items()}
        failed = {k: [t for t in tests if statuses.get(t) not in ["PASSED", "XFAIL"]] for k, tests in expected.items()}
        result.update(command=command, test_exit=value["returncode"], parsed_tests=len(statuses),
                      expected_counts={k: len(v) for k, v in expected.items()}, missing=missing, failure=failed,
                      status_map=statuses, resolved=not any(failed.values()))
        if task.get("split") == "test":
            result["independent_evaluator_timeout_seconds"] = 1800
        save(out / "evaluation.json", result)
        return result
    finally:
        stop(run)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base-run", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    out = args.output
    out.mkdir(parents=True, exist_ok=True)
    if (out / "plan.json").exists():
        raise ValueError("Choose a new pilot output; existing results are preserved")
    tasks = [json.loads(p.read_text()) for p in sorted(TASKS.glob("*/task.json"))]
    if len(tasks) != 3:
        raise ValueError("Pilot requires the three predeclared development tasks")
    config = yaml.safe_load((ROOT / "configs/evidence/cfff_glm_vm.yaml").read_text())
    config["agent"]["instance_template"] = config["agent"]["instance_template"].replace("git diff -- '*.py'", "git diff --binary")
    config["agent"]["system_template"] += "\nUse short command output (for example head/sed); tool output is included in the context budget.\n"
    (out / "frozen_config.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    save(out / "plan.json", {"started_at": time.time(), "tasks": [t["instance_id"] for t in tasks],
        "modes": MODES, "model": "glm-5.3-flash", "dataset_revision": "6ec7bb89b9342f664a54a6e0a6ea6501d3437cc2",
        "harness_commit": "726c5461e2ef52d83cf1ea2107870a8bb3328d57", "max_requests": 270,
        "budget": "200000 estimated units per trajectory; 1800000 total; actual usage saved separately",
        "counter": "UTF-8 byte estimate, not GLM tokenizer; not exact 16K-token experiment",
        "environment": "QEMU TCG 2vCPU 4GiB, Ubuntu 22.04, standalone CPython 3.9.20, pinned test dependencies",
        "differences": ["No official Docker/conda image; test dependencies pinned separately; dev extras lint/tox omitted",
            "Exact official pytest log parser; all dataset FAIL_TO_PASS/PASS_TO_PASS cases must be observed and pass",
            "Evidence mode proactively scans repository; scan cost recorded; not a pure selector-only ablation",
            "30 steps/1800 seconds per trajectory; no HTTP retries; tracked-file binary diff submissions",
            "All modes receive identical short-output guidance; no benchmark-specific recovery policy"]})
    prepared = {}
    for task in tasks:
        task_id = task["instance_id"]
        print("PREPARE " + task_id, flush=True)
        base = prepare(task, args.base_run, out)
        prepared[task_id] = str(base)
        save(out / "prepared_bases.json", prepared)
        print("BASELINE_CONTROL " + task_id, flush=True)
        baseline = evaluate(base, task, out / "controls" / task_id / "baseline", "")
        if baseline["resolved"] or any(baseline["missing"].values()) or not baseline["failure"]["FAIL_TO_PASS"]:
            raise ValueError("Baseline did not demonstrate the expected observed failing tests: " + task_id)
        if baseline["failure"]["PASS_TO_PASS"]:
            raise ValueError("Baseline environment broke regression tests: " + task_id)
        print("GOLD_CONTROL " + task_id, flush=True)
        row = json.loads((PRIVATE / (task_id + ".json")).read_text())
        gold = evaluate(base, task, out / "controls" / task_id / "gold", row["patch"])
        if not gold["resolved"]:
            raise ValueError("Gold environment control failed: " + task_id)
        print("ENVIRONMENT_VALIDATED " + task_id, flush=True)
    for task in tasks:
        task_id = task["instance_id"]
        base = Path(prepared[task_id])
        for mode in MODES:
            print("START_AGENT " + task_id + " " + mode, flush=True)
            run = fresh(base, out)
            actor_out = out / "runs" / task_id / mode
            actor_out.parent.mkdir(parents=True, exist_ok=True)
            try:
                cmd = [sys.executable, "-m", "minisweagent.run.evidence_vm", "--config", str(out / "frozen_config.yaml"),
                       "--issue", str(TASKS / task_id / "issue.txt"), "--output", str(actor_out),
                       "--vm-run", str(run), "--mode", mode, "--task-id", task_id]
                with (actor_out.parent / (mode + ".log")).open("w") as log:
                    result = subprocess.run(cmd, cwd=ROOT, env=os.environ | {"MSWEA_SILENT_STARTUP": "1",
                        "MSWEA_MODEL_RETRY_STOP_AFTER_ATTEMPT": "1", "LITELLM_LOCAL_MODEL_COST_MAP": "True",
                        "MSWEA_GLOBAL_CONFIG_DIR": str(ROOT / ".runtime/mini-config")},
                        stdout=log, stderr=subprocess.STDOUT, timeout=1980)
                print("AGENT_EXIT " + task_id + " " + mode + " " + str(result.returncode), flush=True)
            finally:
                stop(run)
            trajectory_path = actor_out / "trajectory.traj.json"
            trajectory = json.loads(trajectory_path.read_text()) if trajectory_path.exists() else {}
            status = trajectory.get("info", {}).get("exit_status", "")
            expected_exits = {"Submitted", "ContextBudgetError", "LimitsExceeded", "TimeExceeded"}
            if status not in expected_exits:
                raise RuntimeError("Pilot infrastructure/API/format error; inspect saved trajectory before more usage")
            patch = (actor_out / "submission.patch").read_text() if (actor_out / "submission.patch").exists() else ""
            evaluation = evaluate(base, task, out / "evaluations" / task_id / mode, patch)
            save(actor_out / "evaluation.json", evaluation)
            subprocess.run([sys.executable, str(ROOT / "scripts/evidence/summarize.py"), str(out / "runs"),
                            "--output", str(out / "summary.csv")], check=True)
            print("EVALUATED " + task_id + " " + mode + " " + str(evaluation["resolved"]), flush=True)
    save(out / "completed.json", {"finished_at": time.time(), "status": "nine trajectories evaluated"})
    print("DEV_PILOT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
