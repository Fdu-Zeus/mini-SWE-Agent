import copy
import json
import os
from pathlib import Path

import pytest

from minisweagent.evidence.glm_tokens import GlmTokenCounter
from minisweagent.evidence.glm_tokens import CalibratedContextModel, TokenizerMismatchError
from minisweagent.evidence.core import SelectionConfig
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


@pytest.fixture(scope="module")
def counter():
    path = os.environ.get("EVIDENCE_GLM_TOKENIZER_PATH")
    if not path:
        pytest.skip("Pinned GLM tokenizer assets are required")
    return GlmTokenCounter(path)


def test_matches_all_recorded_real_provider_requests(counter):
    path = os.environ.get("EVIDENCE_GLM_CALIBRATION_RUN")
    if not path:
        pytest.skip("Real provider trajectories are required for calibration")
    seen = 0
    for file in sorted(Path(path).glob("runs/*/*/trajectory.traj.json")):
        data = json.loads(file.read_text())
        for record in data["context_selection"]["records"]:
            if "prompt_tokens" not in record.get("usage", {}):
                continue
            messages = record["messages"]
            before = copy.deepcopy(messages)
            assert counter.request(messages, [BASH_TOOL]) == record["usage"]["prompt_tokens"]
            assert messages == before
            seen += 1
    assert seen >= 51


@pytest.mark.parametrize(("text",), [("English Python traceback\n" * 100,), ("中文问题与代码 print('你好')\n" * 100,)])
def test_clipping_respects_actual_token_budget(counter, text):
    clipped = counter.clip(text, 73)
    assert text.startswith(clipped) and 0 < counter.text(clipped) <= 73
    assert counter.text(text) > 73


@pytest.mark.parametrize(("offset",), [(-1,), (1,)])
def test_usage_drift_stops_as_tokenizer_error(counter, offset):
    path = os.environ.get("EVIDENCE_GLM_CALIBRATION_RUN")
    if not path:
        pytest.skip("Real provider trajectories are required")
    trajectory = json.loads(next(Path(path).glob("runs/*/*/trajectory.traj.json")).read_text())
    original = trajectory["context_selection"]["records"][0]
    response = original["raw_model_message"]
    model = CalibratedContextModel(None, selection=SelectionConfig(), counter=counter)
    record = {"input_estimate": original["usage"]["prompt_tokens"] + offset}
    with pytest.raises(TokenizerMismatchError):
        model._usage(response, record)
    assert record["tokenizer_exact_match"] is False
    assert model.prompt_tokens == original["usage"]["prompt_tokens"]
