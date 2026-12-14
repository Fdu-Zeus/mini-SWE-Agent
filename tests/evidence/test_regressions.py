import copy
import json

import pytest

from minisweagent.evidence.core import ContextBudgetError, ContextSelector, EvidenceExtractor, SelectionConfig, TokenCounter, issue_features
from minisweagent.evidence.model import ContextModel
from minisweagent.exceptions import FormatError
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


def pinned():
    return [{"role": "system", "content": "Use bash."}, {"role": "user", "content": "Repair divide in calc.py."}]


def exchange(call_id, output):
    return [{"role": "assistant", "content": None, "tool_calls": [
        {"id": call_id, "type": "function", "function": {"name": "bash", "arguments": '{"command":"cat calc.py"}'}}]},
        {"role": "tool", "tool_call_id": call_id, "content": output}]


def test_explicit_issue_references_and_sparse_issue():
    features = issue_features("`Parser.parse` fails in src/parser.py with ValueError; preserve `parse`.")
    assert features["paths"] == ["src/parser.py"]
    assert features["symbols"] == ["Parser.parse", "parse"]
    assert features["errors"] == ["ValueError"]
    assert issue_features("")["paths"] == []


def test_all_results_of_parallel_calls_retained_together():
    group = exchange("a", "first")
    group[0]["tool_calls"].append({"id": "b", "type": "function", "function": {
        "name": "bash", "arguments": '{"command":"pytest"}'}})
    group.append({"role": "tool", "tool_call_id": "b", "content": "second"})
    result, _ = ContextSelector(SelectionConfig(mode="truncate"), TokenCounter()).select(pinned() + group, [], [BASH_TOOL])
    assert [m["tool_call_id"] for m in result if m["role"] == "tool"] == ["a", "b"]


def test_no_partial_old_group_when_history_is_dropped():
    raw = pinned() + exchange("old", "x" * 50000) + exchange("new", "latest")
    output, _ = ContextSelector(SelectionConfig(mode="truncate", context_window=4096, output_reserve=512,
                                              safety_margin=256), TokenCounter()).select(raw, [], [BASH_TOOL])
    assert [m["tool_call_id"] for m in output if m["role"] == "tool"] == ["new"]


def test_stale_observation_is_marked_without_mutating_audit_history():
    raw = pinned() + exchange("a", "old source contents")
    before = copy.deepcopy(raw)
    evidence = EvidenceExtractor()._make("history", "messages:3:chars:0-10", "old source contents")
    evidence.stale = True
    output, record = ContextSelector(SelectionConfig(), TokenCounter()).select(raw, [evidence], [BASH_TOOL])
    assert "Historical output" in output[-1]["content"]
    assert record["rejected"][evidence.evidence_id] == "stale"
    assert raw == before


def test_stale_error_does_not_reinforce_new_candidate():
    extractor = EvidenceExtractor()
    stale = extractor._make("runtime", "messages:3", "irrelevant_error")
    stale.stale = True
    candidate = extractor._make("repository", "repo:calc.py", "irrelevant_error")
    _, record = ContextSelector(SelectionConfig(), TokenCounter()).select(pinned(), [stale, candidate], [BASH_TOOL])
    assert record["selected"][0]["selection_reason"]["error"] == 0
    assert record["selected"][0]["estimated_tokens"] > 0


@pytest.mark.parametrize(("raw",), [
    ([],),
    ([{"role": "user", "content": "no system"}],),
    (pinned() + [{"role": "system", "content": "must not drop me"}],),
    ([{"role": "system", "content": "sys"}, {"role": "user", "content": [{"type": "image_url"}]}],),
])
def test_unsupported_input_fails_explicitly(raw):
    with pytest.raises(ValueError):
        ContextSelector(SelectionConfig(), TokenCounter()).select(raw, [], [BASH_TOOL])


def test_conflicting_errors_keep_distinct_provenance():
    extractor = EvidenceExtractor()
    candidates = [extractor._make("runtime", f"messages:{i}", content, i)
                  for i, content in [(3, "AssertionError: expected zero"), (5, "ValueError: invalid divisor")]]
    _, record = ContextSelector(SelectionConfig(), TokenCounter()).select(pinned(), candidates, [BASH_TOOL])
    assert {e["source_reference"] for e in record["selected"]} == {"messages:3", "messages:5"}


def test_deleted_and_invalid_python_are_handled_without_reading_external_files():
    extractor = EvidenceExtractor()
    extractor.extract("calc.py divide", pinned(), {"calc.py": "def divide(): return 1"})
    items = extractor.extract("missing.py", pinned(), {"invalid.py": "def invalid(:"})
    assert any(e.file_path == "calc.py" and e.stale for e in items)
    assert not any(e.file_path == "missing.py" for e in items)


class ErrorModel:
    def query(self, messages):
        raise FormatError({"role": "user", "content": "format error", "extra": {
            "response": {"usage": {"prompt_tokens": 10, "completion_tokens": 12}}, "cost": 0.01}})

    def serialize(self):
        return {}


def test_billed_format_error_usage_and_raw_response_are_preserved():
    model = ContextModel(ErrorModel(), selection=SelectionConfig())
    with pytest.raises(FormatError):
        model.query(pinned())
    assert model.prompt_tokens == 10 and model.completion_tokens == 12
    assert model.records[0]["format_error_messages"][0]["content"] == "format error"
    json.dumps(model.serialize())


class UnderestimatedModel:
    def query(self, messages):
        return {"role": "assistant", "content": "billed response", "extra": {
            "response": {"usage": {"prompt_tokens": 100000, "completion_tokens": 20}}}}

    def serialize(self):
        return {}


def test_underestimated_counter_aborts_with_raw_response_retained():
    model = ContextModel(UnderestimatedModel(), selection=SelectionConfig())
    with pytest.raises(ContextBudgetError):
        model.query(pinned())
    assert model.records[0]["raw_model_message"]["content"] == "billed response"
    assert model.records[0]["counter_underestimated"]
