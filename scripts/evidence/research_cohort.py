"""Frozen public inputs, private evaluator rows and bounded offline VM preparation."""

import argparse
import hashlib
import json
import shlex
import tarfile
import time
from pathlib import Path

import pyarrow.parquet as pq

from linux_vm import ROOT, stop
from run_dev_pilot import fresh, guest, transfer

ASSETS = ROOT / "artifacts/preparation/research_v1"
PUBLIC = ROOT / "artifacts/tasks/research_dev_v1"
PRIVATE = ROOT / ".runtime/evaluator/research_dev_v1"


def write_json(path: Path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, indent=2))
    temp.replace(path)


def cohort_paths(split: str) -> tuple[Path, Path, Path]:
    if split == "dev":
        return PUBLIC, PRIVATE, ROOT / ".runtime/evaluator/real_pilot/swebench_lite_dev.parquet"
    if split == "test":
        return (ROOT / "artifacts/tasks/research_heldout_v1", ROOT / ".runtime/evaluator/research_heldout_v1",
                ROOT / ".runtime/evaluator/research_data/swebench_lite_test.parquet")
    raise ValueError("Only frozen dev/test splits are supported")


def materialize(cohort: dict):
    public, private_directory, dataset = cohort_paths(cohort["split"])
    rows = pq.read_table(dataset).to_pylist()
    by_id = {r["instance_id"]: r for r in rows}
    private_directory.mkdir(mode=0o700, parents=True, exist_ok=True)
    for metadata in cohort["ordered_tasks"]:
        row = by_id[metadata["instance_id"]]
        assert row["base_commit"] == metadata["base_commit"]
        directory = public / row["instance_id"]
        directory.mkdir(parents=True, exist_ok=True)
        issue = row["problem_statement"]
        task = metadata | {"dataset": cohort["dataset"], "dataset_revision": cohort["revision"], "split": cohort["split"],
                           "issue_sha256": hashlib.sha256(issue.encode()).hexdigest()}
        if (directory / "task.json").exists():
            assert json.loads((directory / "task.json").read_text()) == task
        else:
            (directory / "issue.txt").write_text(issue)
            write_json(directory / "task.json", task)
        private = private_directory / (row["instance_id"] + ".json")
        if private.exists():
            assert json.loads(private.read_text()) == row
        else:
            private.write_text(json.dumps(row))
            private.chmod(0o600)
    write_json(public / "split_manifest.json", cohort)


def wheel_archive():
    target = ASSETS / "wheels.tar"
    if target.exists():
        return target
    wheels = sorted((ASSETS / "wheels").glob("*.whl"))
    if not wheels or sum(p.stat().st_size for p in wheels) > 3 * 1024**3:
        raise ValueError("Missing wheels or dependency resource cap exceeded")
    with tarfile.open(target, "w") as archive:
        for p in wheels:
            archive.add(p, arcname=p.name)
    write_json(ASSETS / "wheel_sha256.json", {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in wheels})
    return target


def install_pyvista_environment(run: Path, out: Path):
    archive = ASSETS / "pyvista_environment_v3_20261110.tar"
    expected = "105e2930c95f765a4e1c4674e38ca8c2b2f83d54ea697514d0833d087d3cd410"
    if hashlib.sha256(archive.read_bytes()).hexdigest() != expected:
        raise ValueError("Frozen PyVista environment archive changed")
    transfer(run, archive, "/work/pyvista_environment.tar")
    python = '#!/bin/sh\nexport LD_LIBRARY_PATH=/work/syslibs/usr/lib/x86_64-linux-gnu\nexec /work/python/bin/python3.9 "$@"\n'
    pytest = '#!/bin/sh\nexec /work/bin/python -m pytest "$@"\n'
    wrappers = "from pathlib import Path\nfor name,text in " + repr([
        ("python", python), ("python3", python), ("pytest", pytest)
    ]) + ':\n p=Path("/work/bin")/name; p.unlink(); p.write_text(text); p.chmod(0o755)\n'
    commands = ["mkdir /work/pyvista_environment /work/syslibs",
        "tar -xf /work/pyvista_environment.tar -C /work/pyvista_environment",
        "tar -xf /work/pyvista_environment/native_libs.tar -C /work/syslibs",
        "/work/python/bin/python3.9 -m pip install --no-index --no-deps /work/pyvista_environment/wheels/*.whl",
        "/work/python/bin/python3.9 -c " + shlex.quote(wrappers),
        '/work/bin/python -c "import pyvista, ipykernel.ipkernel; print(pyvista.__version__)"',
        "rm /work/pyvista_environment.tar", "rm -r /work/pyvista_environment", "/work/bin/python -m pip freeze"]
    (out / "pyvista_environment_v2.txt").write_text(guest(run, " && ".join(commands), timeout=300, cwd="/work/testbed"))
    write_json(out / "pyvista_environment_assets.json", {"archive": str(archive), "sha256": expected,
        "guest_privileges_unchanged": True, "all_methods_same_dependencies": True})


def prepare_task(task: dict, base: Path, out: Path) -> Path:
    out.mkdir(parents=True)
    run = fresh(base, out)
    try:
        guest(run, "python3 -c " + shlex.quote("import pathlib,shutil; r=pathlib.Path('/work'); "
            "[(shutil.rmtree(p) if p.is_dir() and not p.is_symlink() else p.unlink()) for p in r.iterdir()]"))
        transfer(run, ROOT / "artifacts/preparation/real_pilot/cpython39_standalone.tar.gz", "/work/python39.tar.gz")
        transfer(run, ASSETS / (task["instance_id"] + ".bundle"), "/work/source.bundle")
        transfer(run, wheel_archive(), "/work/wheels.tar")
        if task.get("split") == "test":
            transfer(run, ASSETS / "heldout_wheels_v2_20261110.tar", "/work/heldout_wheels.tar")
        data_commands = []
        if task["repo"] == "mwaskom/seaborn":
            transfer(run, ASSETS / "seaborn-data.tar.gz", "/work/seaborn-data.tar.gz")
            data_commands = ["mkdir -p /home/agent/seaborn-data /home/agent/.cache/seaborn",
                "tar -xzf /work/seaborn-data.tar.gz -C /home/agent/seaborn-data",
                "tar -xzf /work/seaborn-data.tar.gz -C /home/agent/.cache/seaborn", "rm /work/seaborn-data.tar.gz"]
        commands = ["tar -xzf /work/python39.tar.gz -C /work", "mkdir /work/wheels /work/bin",
            "tar -xf /work/wheels.tar -C /work/wheels", "git init -q /work/testbed",
            "git -C /work/testbed bundle unbundle /work/source.bundle",
            "printf '%s\\n' " + task["base_commit"] + " > /work/testbed/.git/shallow",
            "git -C /work/testbed checkout -q --detach " + task["base_commit"],
            "/work/python/bin/python3.9 -m pip install --no-index --no-deps /work/wheels/*.whl",
            *( ["mkdir /work/heldout_wheels", "tar -xf /work/heldout_wheels.tar -C /work/heldout_wheels",
                "/work/python/bin/python3.9 -m pip install --no-index --no-deps /work/heldout_wheels/common/*.whl",
                *( ["/work/python/bin/python3.9 -m pip install --no-index --no-deps --force-reinstall /work/heldout_wheels/flask20/*.whl"]
                    if task["repo"] == "pallets/flask" and task["version"] == "2.0" else [] ),
                "rm /work/heldout_wheels.tar", "rm -r /work/heldout_wheels"] if task.get("split") == "test" else [] ),
            *data_commands,
            ("SETUPTOOLS_SCM_PRETEND_VERSION=0.0+git." + task["base_commit"][:7] + " " if task["repo"] == "pydata/xarray" else "")
                + "/work/python/bin/python3.9 -m pip install --no-index --no-deps --no-build-isolation -e /work/testbed",
            "ln -s /work/python/bin/python3.9 /work/bin/python",
            "ln -s /work/python/bin/python3.9 /work/bin/python3",
            "ln -s /work/python/bin/pytest /work/bin/pytest",
            "rm /work/source.bundle /work/python39.tar.gz /work/wheels.tar", "rm -r /work/wheels",
            "git -C /work/testbed status --porcelain", "/work/bin/python -m pip freeze"]
        if task.get("split") == "test":
            for number, command in enumerate(commands, 1):
                with (out / "environment.txt").open("a") as log:
                    log.write(f"\n[{number}/{len(commands)}] $ {command}\n")
                    log.flush()
                    started = time.monotonic()
                    log.write(guest(run, command, timeout=300))
                    log.write(f"\n[elapsed_seconds={time.monotonic() - started:.3f}]\n")
        else:
            (out / "environment.txt").write_text(guest(run, " && ".join(commands), timeout=300))
        if task["repo"] == "pyvista/pyvista":
            install_pyvista_environment(run, out)
        if task["instance_id"] == "pallets__flask-5063":
            wheel = ROOT / "artifacts/preparation/heldout_controls_recovery_20261113/wheels/python_dotenv-1.0.0-py3-none-any.whl"
            expected = "f5971a9226b701070a4bf2c38c89e5a3f0d64de8debda981d1db98583009122a"
            if hashlib.sha256(wheel.read_bytes()).hexdigest() != expected:
                raise ValueError("Frozen python-dotenv wheel changed")
            transfer(run, wheel, "/work/" + wheel.name)
            command = "/work/bin/python -m pip install --no-index --no-deps /work/" + wheel.name
            command += " && rm /work/" + wheel.name + " && /work/bin/python -m pip freeze"
            (out / "python_dotenv_environment.txt").write_text(guest(run, command))
        if guest(run, "git status --porcelain", cwd="/work/testbed").strip():
            raise ValueError("Task preparation left modified source")
        write_json(run / "task_preparation.json", task | {"contains_gold_or_private_tests": False,
                                                         "created_at": time.time()})
    finally:
        stop(run)
    return run


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cohort", type=Path, required=True)
    args = parser.parse_args()
    materialize(json.loads(args.cohort.read_text()))


if __name__ == "__main__":
    main()
