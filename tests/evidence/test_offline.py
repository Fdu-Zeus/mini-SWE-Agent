import copy
import importlib.util
import json
from pathlib import Path

import httpx
import pytest
from openai import InternalServerError

from minisweagent.evidence.core import ContextSelector, EvidenceExtractor, SelectionConfig, TokenCounter
from minisweagent.evidence.model import ContextModel
from minisweagent.evidence.provider import EnvironmentKeyModel
from minisweagent.evidence.replay import replay_trajectory
from minisweagent.models.litellm_model import LitellmModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


def script(name):
    path = Path(__file__).resolve().parents[2] / "scripts" / "evidence" / f"{name}.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def exchange(command="cat calc.py", output="source", call_id="a"):
    return [{"role": "assistant", "content": None, "tool_calls": [{"id": call_id, "type": "function", "function": {
        "name": "bash", "arguments": json.dumps({"command": command})}}]},
        {"role": "tool", "tool_call_id": call_id, "content": output, "extra": {"raw_output": output, "returncode": 0}}]


def pinned():
    return [{"role": "system", "content": "Use bash."}, {"role": "user", "content": "Repair divide in calc.py."}]


@pytest.mark.parametrize(("text",), [("\x00" * 50000,), ('"\\\n' * 20000,), ("测试🧪" * 10000,)])
def test_truncation_budgets_full_serialized_request_not_raw_text(text):
    counter = TokenCounter()
    output, _ = ContextSelector(SelectionConfig(mode="truncate", context_window=4096, output_reserve=512,
                                              safety_margin=256), counter).select(pinned() + exchange(output=text), [], [BASH_TOOL])
    assert counter.request(output, [BASH_TOOL]) <= 3328
    assert output[-1]["tool_call_id"] == "a" and "omitted" in output[-1]["content"]


def test_multi_result_history_matches_call_id_not_previous_message():
    first = exchange("cat one.py", "first", "a")
    second = exchange("cat two.py", "second", "b")
    first[0]["tool_calls"].extend(second[0]["tool_calls"])
    raw = pinned() + first + [second[1]]
    extractor = EvidenceExtractor()
    extractor.extract("one.py two.py", raw, {"one.py": "value = 1", "two.py": "value = 2"})
    items = extractor.extract("one.py two.py", raw, {"one.py": "value = 1", "two.py": "value = 3"})
    assert any(e.stale for e in items if e.source_reference.startswith("messages:4:chars"))
    assert not any(e.stale for e in items if e.source_reference.startswith("messages:3:chars"))


def test_huge_latest_output_leaves_room_for_critical_tail_evidence():
    raw = pinned() + exchange(output="irrelevant log\n" * 10000 + "AssertionError: divide by zero")
    evidence = EvidenceExtractor()._make("runtime", "messages:3:line:10001", "AssertionError: divide by zero")
    output, record = ContextSelector(SelectionConfig(context_window=4096, output_reserve=512, safety_margin=256),
                                     TokenCounter()).select(raw, [evidence], [BASH_TOOL])
    assert any(e["evidence_id"] == evidence.evidence_id for e in record["selected"])
    assert record["history_limit"] < record["request_limit"]
    assert "AssertionError" in "\n".join(m.get("content") or "" for m in output)


def test_zero_evidence_budget_preserves_truncation_history():
    raw = pinned() + exchange(call_id="a") + exchange(call_id="b")
    cfg = SelectionConfig(evidence_budget=0)
    selector = ContextSelector(cfg, TokenCounter())
    candidate = EvidenceExtractor()._make("runtime", "messages:3", "failure")
    output, _ = selector.select(raw, [candidate], [BASH_TOOL])
    assert [m["tool_call_id"] for m in output if m["role"] == "tool"] == ["a", "b"]


@pytest.mark.parametrize(("weights",), [({"unknown": 1},), ({"issue": float("nan")},), ({"error": -1},)])
def test_invalid_scoring_configuration_fails_early(weights):
    with pytest.raises(ValueError):
        SelectionConfig(weights=weights)


def test_repository_spans_already_covered_are_not_selected_twice():
    extractor = EvidenceExtractor()
    broad = extractor._make("repository", "repo:calc.py:1-10", "divide " * 20, path="calc.py", symbol="divide",
                             line_range=(1, 10), version="v1")
    narrow = extractor._make("repository", "repo:calc.py:2-3", "divide", path="calc.py", line_range=(2, 3), version="v1")
    _, record = ContextSelector(SelectionConfig(), TokenCounter()).select(pinned(), [broad, narrow], [BASH_TOOL])
    assert record["rejected"][narrow.evidence_id] == "covered_by_selected_span"
    assert broad.evidence_id in {e["evidence_id"] for e in record["selected"]}


def test_gateway_error_is_not_retried_by_upstream_adapter(monkeypatch):
    monkeypatch.setenv("CFFF_API_KEY", "DUMMY")
    attempts = []

    def fail(self, messages, **kwargs):
        attempts.append(1)
        raise InternalServerError("fixture 500", response=httpx.Response(500, request=httpx.Request("POST", "http://invalid")), body=None)

    monkeypatch.setattr(LitellmModel, "_query", fail)
    model = EnvironmentKeyModel(model_name="openai/glm-5.3-flash")
    with pytest.raises(InternalServerError):
        model.query(pinned())
    assert len(attempts) == 1
    with pytest.raises(ValueError):
        EnvironmentKeyModel(model_name="openai/glm-5.3-flash", model_kwargs={"num_retries": 2})


def test_failed_request_is_recorded_with_missing_usage(monkeypatch):
    monkeypatch.setenv("CFFF_API_KEY", "DUMMY")

    def fail(self, messages, **kwargs):
        raise InternalServerError("fixture 500", response=httpx.Response(500, request=httpx.Request("POST", "http://invalid")), body=None)

    monkeypatch.setattr(LitellmModel, "_query", fail)
    model = ContextModel(EnvironmentKeyModel(model_name="openai/glm-5.3-flash"), selection=SelectionConfig())
    with pytest.raises(InternalServerError):
        model.query(pinned())
    assert model.records[0]["usage_missing"] and model.records[0]["request_error_type"] == "InternalServerError"


def test_raw_task_is_used_for_evidence_not_rendered_template():
    class Repository:
        def snapshot(self, issue):
            assert issue == "divide"
            return {"calc.py": "def divide(a, b): return a / b"}

    class Model:
        def query(self, messages):
            return {"role": "assistant", "content": "fixture", "extra": {}}

    model = ContextModel(Model(), selection=SelectionConfig(), repository=Repository(), task="divide")
    model.query(pinned())
    assert model.records[0]["issue_features"]["terms"] == ["divide"]


def test_replay_is_read_only_and_ignores_answer_metadata():
    data = script("make_replay_fixture").fixture()
    data["patch"] = "DO_NOT_USE_GOLD"
    before = copy.deepcopy(data)
    report = replay_trajectory(data, [4096, 16384], config=SelectionConfig(output_reserve=512, safety_margin=256), write_contexts=True)
    assert data == before and report["kind"] == "offline_fixed_trace_analysis"
    assert report["input_kind"] == "synthetic_fixture" and "DO_NOT_USE_GOLD" not in json.dumps(report)
    assert len(report["summaries"]) == 6
    assert any(row["status"] == "would_stop_at_budget" for row in report["rows"])
    assert all(row.get("input_estimate", 0) <= row["context_window"] - 768 for row in report["rows"])


def test_replay_cannot_use_future_repository_snapshot():
    data = {"messages": pinned() + exchange(call_id="a") + exchange(call_id="b"),
            "repository_snapshots": [{"message_count": 4, "files": {"calc.py": "future_divide = 100"}}]}
    report = replay_trajectory(data, [8192], config=SelectionConfig(output_reserve=512, safety_margin=256))
    early = next(row for row in report["rows"] if row["mode"] == "evidence" and row["source_message_count"] == 2)
    assert not early["repository_snapshot_available"]
    assert not any(e["source_type"] == "repository" for e in early["selected"])


def test_replay_rejects_ambiguous_snapshot_and_unknown_usage():
    data = {"messages": pinned(), "repository_snapshots": [{"message_count": 3, "files": {}}]}
    with pytest.raises(ValueError):
        replay_trajectory(data, [8192])
    calibrator = script("calibrate_counter")
    assert calibrator.calibrate({})["status"] == "NO_OBSERVED_USAGE"
    report = calibrator.calibrate({"context_selection": {"records": [
        {"input_estimate": 100, "usage": {"prompt_tokens": 80}},
        {"input_estimate": 100, "usage": {"prompt_tokens": 120}}]}})
    assert report["samples"] == 2 and report["underestimated_requests"] == 1


def test_template_options_reach_exact_token_counter():
    class Tokenizer:
        def apply_chat_template(self, messages, **kwargs):
            assert kwargs["enable_thinking"] is False and kwargs["tools"] == [BASH_TOOL]
            return [1, 2, 3]

    counter = TokenCounter(template_kwargs={"enable_thinking": False})
    counter.tokenizer = Tokenizer()
    assert counter.request(pinned(), [BASH_TOOL]) == 3
