import importlib.util
import json
from pathlib import Path

import pytest

from minisweagent.run.evidence import assert_safe_environment


def load_script(name):
    path = Path(__file__).resolve().parents[2] / "scripts" / "evidence" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_public_task_whitelist_cannot_expose_gold_or_test_patch():
    row = {"instance_id": "psf__requests-1", "repo": "psf/requests", "base_commit": "abc", "version": "1",
           "problem_statement": "Fix timeout.", "patch": "GOLD_SECRET", "test_patch": "HIDDEN_SECRET",
           "FAIL_TO_PASS": ["hidden-test"], "PASS_TO_PASS": ["another-hidden-test"]}
    task = load_script("prepare_swebench").public_task(row, dataset="official", revision="a" * 40, split="dev")
    assert not {"patch", "test_patch", "FAIL_TO_PASS", "PASS_TO_PASS"} & set(task)
    assert "SECRET" not in json.dumps(task) and "hidden-test" not in json.dumps(task)
    assert task["image"].endswith("psf_1776_requests-1:latest")


@pytest.mark.parametrize(("bad",), [
    ({"forward_env": ["CFFF_API_KEY"]},),
    ({"run_args": ["--privileged"]},),
    ({"env": {"CFFF_API_KEY": "secret"}},),
    ({"executable": "arbitrary-shell"},),
    ({"interpreter": ["sh", "-c"]},),
    ({"env": {"BASH_ENV": "/root/.bashrc"}},),
])
def test_runner_rejects_credentials_and_host_access_overrides(bad):
    with pytest.raises(ValueError):
        assert_safe_environment(bad)


def test_task_env_allows_activation_without_credential_forwarding():
    assert_safe_environment({"env": {"BASH_ENV": "/home/agent/.bashrc", "PAGER": "cat"}})


def test_submitted_patch_is_not_automatically_marked_resolved(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    (run / "manifest.json").write_text(json.dumps({"run_id": "r", "task_id": "task", "config": {
        "model": {"model_name": "glm"}}}))
    (run / "trajectory.traj.json").write_text(json.dumps({"info": {"exit_status": "Submitted", "submission": "patch",
        "model_stats": {"api_calls": 1}}, "messages": [], "context_selection": {}}))
    row = load_script("summarize").summarize(run / "trajectory.traj.json")
    assert row["resolved"] == "NOT_EVALUATED" and row["patch_applicable"] == "NOT_EVALUATED"
    assert load_script("export_predictions").export(tmp_path)[0]["model_patch"] == "patch"
