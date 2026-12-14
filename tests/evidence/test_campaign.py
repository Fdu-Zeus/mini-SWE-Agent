import importlib.util
import sys
from pathlib import Path


ROOT = Path(__file__).parents[2]
sys.path.insert(0, str(ROOT / "scripts/evidence"))

from research_report import paired, wilson
from run_research_campaign import METHODS, configure, usage, read_trajectory, interrupted_usage, fatal_api_failure
from research_report import collect
from research_cohort import cohort_paths


def test_common_protocol_and_isolated_ablations():
    import yaml

    base = yaml.safe_load((ROOT / "configs/evidence/cfff_glm_vm_tokens.yaml").read_text())
    configs = {method: configure(base, method) for method in METHODS}
    for cfg in configs.values():
        assert cfg["selection"]["budget_accounting"] == "actual_v2"
        assert cfg["selection"]["max_requests"] == 30 and cfg["selection"]["request_attempts"] == 2
        assert cfg["environment"]["strict_shell"] and cfg["observe_progress"]
        assert cfg["model"] == base["model"] and cfg["agent"] == base["agent"]
    assert not any(configs["fit_first_only"]["research"][k] for k in ("ledger", "coverage", "state", "recovery"))
    assert configs["fit_first_plus_ledger"]["research"]["ledger"] and not configs["fit_first_plus_ledger"]["research"]["recovery"]
    assert configure(base, "without_coverage")["research"]["coverage"] is False
    assert configure(base, "evidence_v1", True)["selection"]["context_window"] == 8192


def test_usage_keeps_unsettled_requests_and_overhead_visible():
    trajectory = {"context_selection": {"records": [
        {"usage": {"prompt_tokens": 100, "completion_tokens": 10}, "tokenizer_exact_match": True, "model_seconds": 2},
        {"usage_missing": True, "request_reservation": 2000}], "reserved_tokens": 4110},
        "observer_overhead": {"calls": 2, "seconds": 0.7}}
    result = usage(trajectory)
    assert result["total_tokens"] == 110 and result["uncertain_reserved_tokens"] == 2000
    assert result["http_requests"] == 2 and result["observer_overhead"]["seconds"] == 0.7


def test_small_sample_intervals_and_task_pairing_do_not_invent_independent_samples():
    assert wilson(0, 0) is None and wilson(0, 3)[1] > 0.5
    result = paired({"a": False, "b": True, "c": False}, {"a": True, "b": True, "d": False})
    assert result["n"] == 2 and result["difference"] == 0.5
    assert result["discordant_right_wins"] == 1 and result["discordant_left_wins"] == 0


def test_public_and_private_splits_are_separate_and_report_retains_invalid_tasks(tmp_path):
    assert cohort_paths("dev")[0] != cohort_paths("test")[0] and cohort_paths("dev")[1] != cohort_paths("test")[1]
    import json

    (tmp_path / "cohort.json").write_text(json.dumps({"ordered_tasks": [{"instance_id": "a", "repo": "r/a"}, {"instance_id": "b", "repo": "r/b"}]}))
    (tmp_path / "manifest.json").write_text(json.dumps({"jobs": {
        "a/original/main": {"status": "Failed", "attempts": [{"method": "original", "setting": "main", "total_tokens": 200}],
            "result": {"task_id": "a", "method": "original", "setting": "main", "total_tokens": 200, "resolved": False, "submitted": True, "valid_patch": True}},
        "b/original/main": {"status": "Invalid", "reason": "environment", "attempts": []},
        "a/original/pressure": {"status": "Pending", "attempts": []}}}))
    report = collect(tmp_path)
    assert report["methods"]["original:main"]["planned_trajectories"] == 2
    assert report["methods"]["original:main"]["valid_trajectories"] == 1
    assert report["methods"]["original:main"]["tokens_per_resolved"] is None
    assert report["methods"]["original:pressure"]["pending_or_running"] == 1
    assert report["status_counts"]["Invalid"] == 1 and len(report["rows"]) == 3


def test_interrupted_partial_trajectory_is_preserved_and_budget_is_conservative(tmp_path):
    partial = tmp_path / "trajectory.traj.json"
    original = b'{"context_selection": {"records": ['
    partial.write_bytes(original)
    data = read_trajectory(partial)
    assert data["artifact_invalid"] and partial.read_bytes() == original
    assert (tmp_path / "trajectory_read_error.json").exists()
    assert usage(data)["uncertain_reserved_tokens"] == 200000


def test_interruption_with_an_old_valid_checkpoint_reserves_inflight_unknown_spend(tmp_path):
    import json

    actor = tmp_path / "actor"
    actor.mkdir()
    (actor / "manifest.json").write_text('{}')
    (actor / "trajectory.traj.json").write_text(json.dumps({"context_selection": {"records": [
        {"usage": {"prompt_tokens": 100, "completion_tokens": 2}, "tokenizer_exact_match": True}]}}))
    result = interrupted_usage(tmp_path)
    assert result["total_tokens"] == 102 and result["uncertain_reserved_tokens"] == 199898
    assert interrupted_usage(tmp_path / "not_started")["uncertain_reserved_tokens"] == 0


def test_timeout_stack_line_numbers_are_not_quota_or_auth_evidence():
    trajectory = {"info": {"exit_status": "Timeout", "submission":
        "_base_client.py:401; _base.py:403; response.status_code != 401; retry 429ms"},
        "context_selection": {"records": [
            {"step": 0, "usage": {"prompt_tokens": 401, "completion_tokens": 403}, "tokenizer_exact_match": True},
            {"step": 1, "request_error_type": "Timeout", "request_error_status": 408,
             "usage_missing": True, "request_reservation": 8890}]}}
    assert fatal_api_failure(trajectory) is None
    assert usage(trajectory)["uncertain_reserved_tokens"] == 8890
    assert fatal_api_failure({"info": {"exit_status": "InternalServerError"}, "context_selection": {
        "records": [{"request_error_type": "InternalServerError", "request_error_status": 500}]}}) is None


def test_fatal_api_stop_uses_structured_status_and_counter_evidence():
    for status in (401, 403, 429):
        assert fatal_api_failure({"context_selection": {"records": [
            {"step": 3, "request_error_status": status}]}}) == {"category": "quota_or_auth", "status": status, "step": 3}
    assert fatal_api_failure({"info": {"exit_status": "TokenizerMismatchError"}}) == {"category": "tokenizer_mismatch"}
    assert fatal_api_failure({"context_selection": {"records": [{"tokenizer_exact_match": False}]}}) == {"category": "tokenizer_mismatch"}
    assert fatal_api_failure({"context_selection": {"records": [{"counter_underestimated": True}]}}) == {"category": "tokenizer_mismatch"}
