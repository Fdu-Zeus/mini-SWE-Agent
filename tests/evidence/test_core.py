import copy

import pytest

from minisweagent.evidence.core import (
    ContextBudgetError,
    ContextSelector,
    EvidenceExtractor,
    SelectionConfig,
    TokenCounter,
    validate_pairs,
)
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


def conversation(output="ok"):
    return [
        {"role": "system", "content": "Repair Python code using bash."},
        {"role": "user", "content": "Fix divide in calc.py. Preserve zero handling."},
        {"role": "assistant", "content": "Inspect source", "tool_calls": [
            {"id": "call_1", "type": "function", "function": {"name": "bash", "arguments": '{"command":"cat calc.py"}'}}
        ], "extra": {"actions": [{"command": "cat calc.py", "tool_call_id": "call_1"}]}},
        {"role": "tool", "tool_call_id": "call_1", "content": output,
         "extra": {"raw_output": output, "returncode": 0}},
    ]


@pytest.mark.parametrize(("mode",), [("original",), ("truncate",), ("evidence",)])
def test_valid_exchanges_and_raw_history_preserved(mode):
    raw = conversation()
    before = copy.deepcopy(raw)
    counter = TokenCounter()
    output, record = ContextSelector(SelectionConfig(mode=mode), counter).select(raw, [], [BASH_TOOL])
    validate_pairs(output)
    assert raw == before and output[-1]["tool_call_id"] == "call_1"
    assert all("extra" not in m for m in output)
    assert record["input_estimate"] + 2048 + 1024 <= 16384


@pytest.mark.parametrize(("mutation",), [("missing",), ("wrong_id",), ("duplicate",)])
def test_pair_corruption_fails_before_request(mutation):
    raw = conversation()
    if mutation == "missing":
        raw.pop()
    elif mutation == "wrong_id":
        raw[-1]["tool_call_id"] = "unrelated"
    else:
        raw.append(copy.deepcopy(raw[-1]))
    with pytest.raises(ValueError):
        validate_pairs(raw)


@pytest.mark.parametrize(("raw",), [
    ('Traceback (most recent call last):\n  File "/testbed/calc.py", line 2, in divide\nZeroDivisionError: division by zero',),
    ('Traceback (most recent call last):\n  File "/work/testbed/calc.py", line 2, in divide\nZeroDivisionError: division by zero',),
    ('  File "main.py", line 8, in run\n  File "calc.py", line 3, in divide\nAssertionError: bad result\nFAILED tests/test_calc.py::test_zero',),
    ('AssertionError: expected 0\nFAILED tests/test_calc.py::test_zero',),
    ('RuntimeError: missing information',),
])
def test_runtime_evidence_has_observation_provenance(raw):
    items = EvidenceExtractor().extract("divide", conversation(raw), {"calc.py": "def divide(a, b):\n    return a / b\n"})
    runtime = [e for e in items if e.source_type == "runtime"]
    assert runtime and all(e.source_reference.startswith("messages:3:") for e in runtime)
    assert any("Error" in e.content or "FAILED" in e.content for e in runtime)
    if 'File "/' in raw:
        assert any(e.source_type == "repository" and e.file_path == "calc.py" and e.symbol == "divide" for e in items)


def test_changed_source_invalidates_repository_and_observed_code():
    extractor = EvidenceExtractor()
    raw = conversation("def divide(a, b): return a / b")
    extractor.extract("divide calc.py", raw, {"calc.py": "def divide(a, b): return a / b"})
    items = extractor.extract("divide calc.py", raw, {"calc.py": "def divide(a, b): return 0 if b == 0 else a / b"})
    assert any(e.stale and e.source_type == "repository" for e in items)
    assert any(e.stale and e.source_type == "history" for e in items)
    output, record = ContextSelector(SelectionConfig(), TokenCounter()).select(raw, items, [BASH_TOOL])
    assert "stale" in record["rejected"].values()
    assert not any(e["stale"] for e in record["selected"])
    validate_pairs(output)


def test_duplicate_relevant_evidence_and_empty_inputs():
    extractor = EvidenceExtractor()
    items = extractor.extract("divide", conversation(), {"calc.py": "def divide(a, b):\n    return a / b"})
    runtime = extractor._make("runtime", "messages:3:line:1", "AssertionError: divide failed")
    duplicate = extractor._make("runtime", "messages:3:line:2", runtime.content)
    _, record = ContextSelector(SelectionConfig(), TokenCounter()).select(conversation(), items + [runtime, duplicate], [BASH_TOOL])
    assert "duplicate" in record["rejected"].values()
    assert any(e["source_type"] == "repository" and e["symbol"] == "divide" for e in record["selected"])
    assert EvidenceExtractor().extract("", [], {}) == []


def test_long_multilingual_tool_output_fits_and_keeps_pair():
    counter = TokenCounter()
    raw = conversation("测试输出 very long\n" * 10000)
    output, record = ContextSelector(SelectionConfig(mode="truncate", context_window=4096, output_reserve=512,
                                                   safety_margin=256), counter).select(raw, [], [BASH_TOOL])
    assert counter.request(output, [BASH_TOOL]) <= 4096 - 512 - 256
    assert "omitted" in output[-1]["content"] and raw[-1]["content"].startswith("测试")
    validate_pairs(output)


def test_tiny_budget_and_original_overflow_fail_explicitly():
    for cfg in [SelectionConfig(context_window=128, output_reserve=64, safety_margin=16),
                SelectionConfig(mode="original", context_window=4096, output_reserve=512, safety_margin=256)]:
        with pytest.raises(ContextBudgetError):
            ContextSelector(cfg, TokenCounter()).select(conversation("x" * 20000), [], [BASH_TOOL])


def test_selection_score_and_budget_are_auditable():
    extractor = EvidenceExtractor()
    relevant = extractor._make("repository", "repo:calc.py:1", "divide zero calc.py", path="calc.py", symbol="divide")
    unrelated = extractor._make("repository", "repo:other.py:1", "unrelated bananas")
    _, record = ContextSelector(SelectionConfig(evidence_budget=512), TokenCounter()).select(
        conversation(), [unrelated, relevant], [BASH_TOOL])
    assert record["selected"][0]["symbol"] == "divide"
    assert set(record["selected"][0]["selection_reason"]) == {"issue", "error", "symbol", "recency"}
    assert record["evidence_tokens"] <= 512
