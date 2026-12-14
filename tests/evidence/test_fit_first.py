import copy
import json
import os
from pathlib import Path

import pytest

from minisweagent.evidence.core import ContextSelector, EvidenceExtractor, SelectionConfig, TokenCounter, validate_pairs
from minisweagent.evidence.fit_first import CalibratedFitFirstContextModel, FitFirstContextModel
from minisweagent.evidence.glm_tokens import GlmTokenCounter, TokenizerMismatchError
from minisweagent.evidence.model import EnvironmentRepository
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


def conversation():
    messages = [{"role": "system", "content": "Repair code using bash."},
                {"role": "user", "content": "Fix divide calc.py."}]
    for i, output in enumerate(["def divide(a,b): return a/b", "changed calc.py", "12 passed"]):
        messages.extend([{"role": "assistant", "content": None, "tool_calls": [{"id": str(i), "type": "function",
            "function": {"name": "bash", "arguments": json.dumps({"command": "cat calc.py" if i == 0 else "pytest"})}}]},
            {"role": "tool", "tool_call_id": str(i), "content": output, "extra": {"returncode": 0}}])
    return messages


def test_preserves_progress_when_full_history_fits_without_scanning():
    raw = conversation()
    before = copy.deepcopy(raw)
    repository = EnvironmentRepository(None)
    model = FitFirstContextModel(None, selection=SelectionConfig(), counter=TokenCounter(), repository=repository)
    files, selected, record = model._select_context(raw, "Fix divide calc.py.")
    assert selected == [{k:v for k,v in m.items() if k != "extra"} for m in raw]
    assert len([m for m in selected if m["role"] == "tool"]) == 3
    assert repository.calls == 0 and files == {} and record["selection_trigger"] == "history_fits"
    assert raw == before
    candidates = EvidenceExtractor().extract("Fix divide calc.py.", raw, {"calc.py": "def divide(a,b): return a/b"})
    legacy, _ = ContextSelector(SelectionConfig(), TokenCounter()).select(raw, candidates, [BASH_TOOL])
    assert len([m for m in legacy if m["role"] == "tool"]) == 1


def test_overflow_keeps_valid_latest_exchange_and_respects_limit():
    raw = conversation()
    raw[3]["content"] = "old traceback\n" * 10000
    before = copy.deepcopy(raw)
    model = FitFirstContextModel(None, selection=SelectionConfig(context_window=4096, output_reserve=512,
                                 safety_margin=256), counter=TokenCounter())
    _, selected, record = model._select_context(raw, "Fix divide calc.py.")
    validate_pairs(selected)
    assert record["selection_trigger"] == "overflow"
    assert record["input_estimate"] <= 4096 - 512 - 256
    assert selected[-1]["tool_call_id"] == "2" and raw == before


@pytest.mark.parametrize(("mode",), [("original",), ("truncate",)])
def test_other_modes_keep_their_baseline_semantics(mode):
    raw = conversation()
    config = SelectionConfig(mode=mode)
    _, selected, _ = FitFirstContextModel(None, selection=config, counter=TokenCounter())._select_context(raw, "issue")
    expected, _ = ContextSelector(config, TokenCounter()).select(raw, [], [BASH_TOOL])
    assert selected == expected


def test_unsupported_system_message_is_not_silently_dropped():
    raw = conversation() + [{"role":"system", "content":"unexpected extra instructions"}]
    model = FitFirstContextModel(None, selection=SelectionConfig(), counter=TokenCounter())
    with pytest.raises(ValueError, match="Additional system"):
        model._select_context(raw, "issue")


def test_replays_all_82_failure_contexts_without_losing_legal_history():
    run = os.environ.get("EVIDENCE_GLM_CALIBRATION_RUN")
    assets = os.environ.get("EVIDENCE_GLM_TOKENIZER_PATH")
    if not run or not assets:
        pytest.skip("Requires real saved trajectories and the pinned GLM tokenizer")
    counter = GlmTokenCounter(assets)
    seen = 0
    repository = EnvironmentRepository(None)
    model = FitFirstContextModel(None, selection=SelectionConfig(), counter=counter, repository=repository)
    for path in sorted(Path(run).glob("runs/*/evidence/trajectory.traj.json")):
        trajectory = json.loads(path.read_text())
        for record in trajectory["context_selection"]["records"]:
            raw = trajectory["messages"][:record["history_message_count"]]
            before = copy.deepcopy(raw)
            _, selected, new_record = model._select_context(raw, trajectory["context_selection"]["task_text"])
            validate_pairs(selected)
            assert selected == [{k:v for k,v in m.items() if k != "extra"} for m in raw]
            assert new_record["selection_trigger"] == "history_fits"
            assert new_record["input_estimate"] == record["original_input_estimate"]
            assert raw == before
            seen += 1
    assert seen == 82 and repository.calls == 0


def test_calibrated_fit_first_still_checks_real_provider_usage():
    run = os.environ.get("EVIDENCE_GLM_CALIBRATION_RUN")
    assets = os.environ.get("EVIDENCE_GLM_TOKENIZER_PATH")
    if not run or not assets:
        pytest.skip("Requires real provider request/response records")
    path = next(Path(run).glob("runs/*/original/trajectory.traj.json"))
    trajectory = json.loads(path.read_text())
    old = trajectory["context_selection"]["records"][0]
    model = CalibratedFitFirstContextModel(None, selection=SelectionConfig(), counter=GlmTokenCounter(assets))
    _, _, record = model._select_context(trajectory["messages"][:old["history_message_count"]],
                                       trajectory["context_selection"]["task_text"])
    model._usage(old["raw_model_message"], record)
    assert record["tokenizer_exact_match"] and model.prompt_tokens == old["usage"]["prompt_tokens"]
    record["input_estimate"] += 1
    with pytest.raises(TokenizerMismatchError):
        model._usage(old["raw_model_message"], record)
