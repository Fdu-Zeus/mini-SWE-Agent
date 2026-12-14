import json
import os
import shlex
import uuid
from pathlib import Path

import pytest

from minisweagent.evidence.core import ContextBudgetError, SelectionConfig, TokenCounter, validate_pairs
from minisweagent.evidence.coverage import COVERAGE_SCRIPT
from minisweagent.evidence.model import ContextModel
from minisweagent.evidence.observed import ObservedQemuEnvironment
from minisweagent.evidence.progress import ProgressLedger, feedback, operation
from minisweagent.evidence.research import ResearchConfig, ResearchContextModel, state_candidates
from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output


@pytest.mark.parametrize(("command", "output", "code", "expected"), [
    ("pytest wrong.py | tail -5", "ERROR: file or directory not found: wrong.py\nno tests ran in 0.01s", 0, "invalid_test_selection"),
    ("cat module.py", "    :raises AstroidIndexError: documented condition", 0, "observation_only"),
    ("cat docs.py", "Traceback (most recent call last):\nTypeError: documented failure", 0, "observation_only"),
    ("grep missing module.py", "", 1, "read_no_match"),
    ("python -c 'print(node.infer())'", "<generator object infer at 0x01>", 0, "observation_only"),
    ("python -c 'assert list(node.infer()) == [1]'", "", 0, "assertion_pass"),
    ("pytest tests/test_a.py", "================ 25 passed in 1.3s ================", 0, "verified_pass"),
    ("python repro.py", "Traceback (most recent call last):\nFile x.py\nTypeError: x", 0, "failure"),
])
def test_feedback_does_not_promote_documentation_empty_tests_or_prints(command, output, code, expected):
    assert feedback(command, output, code)["status"] == expected


def test_operation_identity_retains_test_inputs_but_ignores_output_formatting():
    assert operation("python -m pytest -q tests/test_a.py")["normalized"] == operation("pytest -rA tests/test_a.py")["normalized"]
    assert operation("grep -n 'foo' a.py | tail -5")["normalized"] == operation("rg --line-number 'foo' a.py")["normalized"]
    assert operation("python -c 'assert f(1) == 1'")["normalized"] != operation("python -c 'assert f(2) == 1'")["normalized"]
    assert operation("python -c 'seed(1)' && pytest -q tests/test_a.py")["normalized"] != operation("python -c 'seed(2)' && pytest -q tests/test_a.py")["normalized"]


def test_pytest_duration_noise_is_not_progress_but_new_failure_is():
    ledger = ProgressLedger()
    version = {"revision": "v1", "modified": {}}
    ledger.observe("pytest -q tests/test_a.py", {"output": "25 passed in 0.11s", "returncode": 0}, version, version)
    ledger.observe("python -m pytest -rA tests/test_a.py", {"output": "25 passed in 0.27s", "returncode": 0}, version, version)
    assert ledger.no_progress_rounds == 1 and ledger.repeated_operations == 1
    assert ledger.events[0]["output_sha256"] != ledger.events[1]["output_sha256"]
    assert ledger.events[0]["information_sha256"] == ledger.events[1]["information_sha256"]
    ledger.observe("pytest tests/test_a.py", {"output": "FAILED test_a - AssertionError: expected 2, got 1\n1 failed in 0.11s", "returncode": 1}, version, version)
    assert ledger.no_progress_rounds == 0 and ledger.events[-1]["new_output"]


def test_revalidation_after_edit_and_new_counterexample_are_progress():
    ledger = ProgressLedger()
    v1, v2 = {"revision": "v1", "modified": {}}, {"revision": "v2", "modified": {"a.py": "new"}}
    for _ in range(4):
        ledger.observe("pytest -q tests/test_a.py", {"output": "25 passed", "returncode": 0}, v1, v1)
    assert ledger.no_progress_rounds == 3 and ledger.repeated_operations == 3
    ledger.observe("edit", {"output": "", "returncode": 0}, v1, v2)
    ledger.observe("pytest -rA tests/test_a.py", {"output": "25 passed", "returncode": 0}, v2, v2)
    assert ledger.no_progress_rounds == 0 and not ledger.events[-1]["repeat_same_version"]
    ledger.observe("pytest tests/test_a.py", {"output": "1 failed", "returncode": 1}, v2, v2)
    assert ledger.no_progress_rounds == 0 and ledger.unresolved
    text = ledger.render(token_remaining=1000, calls_remaining=2, seconds_remaining=40, recovery=True)
    assert "unresolved_current_failures" in text and "original submission command" in text and "v2" in text


def test_state_candidates_deduplicate_whole_observations_and_exclude_old_versions():
    ledger = ProgressLedger()
    v = {"revision": "v1", "modified": {}}
    msgs = []
    for output, code in [("Traceback (most recent call last):\nTypeError: bad", 1), ("25 passed", 0)]:
        result = {"output": output, "returncode": code}
        ledger.observe("pytest tests/test_a.py", result, v, v)
        msgs.append({"role": "tool", "extra": result["extra"]})
    selected = state_candidates(msgs, "v1")
    assert len(selected) == 1 and "verified_pass" in selected[0].content and not selected[0].stale
    assert state_candidates(msgs, "v2")[0].stale


def test_printed_semantic_counterexample_stays_visible_without_becoming_a_pass():
    ledger = ProgressLedger()
    version = {"revision": "v1", "modified": {"fields.py": "hash"}}
    ledger.observe("python -c 'print(Schema().fields[\"x\"].inner.format)'",
                   {"output": "iso\n", "returncode": 0}, version, version)
    for i in range(12):
        ledger.observe("grep -n guard fields.py", {"output": "guard", "returncode": 0}, version, version)
    rendered = ledger.render(token_remaining=10000, calls_remaining=5, seconds_remaining=200, recovery=False)
    assert "inner.format" in rendered and "iso" in rendered and "Unverified reproduction" in rendered
    assert not ledger.resolved and not ledger.unresolved


def test_actual_usage_refund_and_admission_preserve_legacy_budget():
    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    counter = TokenCounter()
    from minisweagent.models.utils.actions_toolcall import BASH_TOOL

    prompt = counter.request(messages, [BASH_TOOL])
    response = make_toolcall_output(None, [], [])
    response["extra"]["response"] = {"usage": {"prompt_tokens": prompt, "completion_tokens": 2}}
    for protocol, expected in [("actual_v2", 2), ("reserved_v1", 1)]:
        model = ContextModel(DeterministicToolcallModel(outputs=[response, response], cost_per_call=0), counter=counter,
            selection=SelectionConfig(mode="original", output_reserve=1000, max_total_tokens=2 * prompt + 1003,
                                      budget_accounting=protocol))
        model.query(messages)
        if expected == 2:
            model.query(messages)
            assert model.charged_tokens == 2 * (prompt + 2) and model.records[0]["refunded_tokens"] == 998
        else:
            with pytest.raises(ContextBudgetError):
                model.query(messages)
        assert len(model.records) == expected


@pytest.mark.parametrize(("policy",), [("latest_only",), ("recent_k",), ("fit_first",), ("fit_first_with_evidence",)])
def test_research_policy_keeps_pairs_and_progress_separate_from_actions(policy):
    # Real deterministic model fixture; no provider or sandbox is mocked.
    class Observations:
        ledger = ProgressLedger(revision="v1")
        observer_seconds = 0
        observer_calls = 0

    messages = [{"role": "system", "content": "system"}, {"role": "user", "content": "task"}]
    for i in range(4):
        messages.extend([{"role": "assistant", "content": "", "tool_calls": [{"id": str(i), "type": "function",
            "function": {"name": "bash", "arguments": json.dumps({"command": "echo " + str(i)})}}]},
            {"role": "tool", "tool_call_id": str(i), "content": "output"}])
    model = ResearchContextModel(None, selection=SelectionConfig(), counter=TokenCounter(), environment=Observations(),
        research=ResearchConfig(history_policy=policy, coverage=False, state=True, recent_k=2))
    _, selected, record = model._select_context(messages, "task")
    validate_pairs(selected)
    assert "Observed progress ledger" in json.dumps(selected) and record["ledger_tokens"] > 0
    if policy.startswith("fit_first"):
        assert len([m for m in selected if m.get("role") == "tool"]) == 4 and record["selection_trigger"] == "history_fits"
    elif policy == "latest_only":
        assert len([m for m in selected if m.get("role") == "tool"]) == 1


def test_live_strict_shell_revision_and_large_source_coverage():
    vm = os.getenv("EVIDENCE_VM_TEST_RUN")
    if not vm:
        pytest.skip("A trusted live QEMU guest is required")
    raw = __import__("minisweagent.environments.qemu", fromlist=["QemuEnvironment"]).QemuEnvironment(run_dir=vm, cwd="/work")
    directory = "/work/research_" + uuid.uuid4().hex
    script = f"""from pathlib import Path
import subprocess
r=Path({directory!r});r.mkdir()
(r/'large.py').write_text('# padding\\n'*18000+'def target_symbol():\\n    return 1\\n')
for cmd in [['git','init','-q'],['git','add','.'],['git','-c','user.name=Control','-c','user.email=control@invalid','commit','-qm','base']]:subprocess.run(cmd,cwd=r,check=True,capture_output=True)
"""
    assert raw.execute({"command": "python3 -c " + shlex.quote(script)})["returncode"] == 0
    env = ObservedQemuEnvironment(run_dir=vm, cwd=directory, strict_shell=True)
    v1 = env.version["revision"]
    masked = env.execute({"command": "false | tail -1; echo incorrectly_passed"})
    assert masked["returncode"] != 0 and "incorrectly_passed" not in masked["output"]
    from minisweagent.evidence.coverage import CoverageRepository

    repo = CoverageRepository(env)
    first = repo.collect("Fix target_symbol in large.py", [])
    assert first["metadata"]["large.py"]["size"] > 65536
    assert first["metadata"]["large.py"]["sha256"] and any("target_symbol" in c["content"] for c in first["chunks"])
    repo.collect("Fix target_symbol in large.py", [])
    assert repo.calls == 1
    edited = env.execute({"command": "python3 -c " + shlex.quote("from pathlib import Path; p=Path('large.py'); p.write_text(p.read_text().replace('return 1','return 2'))")})
    assert edited["returncode"] == 0 and env.version["revision"] != v1 and env.ledger.modified["large.py"]
    second = repo.collect("Fix target_symbol in large.py", [])
    assert repo.calls == 2 and first["metadata"]["large.py"]["sha256"] != second["metadata"]["large.py"]["sha256"]
    assert all(c["version"] == second["metadata"]["large.py"]["sha256"] for c in second["chunks"])
