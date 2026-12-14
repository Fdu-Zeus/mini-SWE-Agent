import copy
import json

import pytest

from minisweagent.agents.default import DefaultAgent
from minisweagent.evidence.core import ContextBudgetError, SelectionConfig, validate_pairs
from minisweagent.evidence.model import ContextModel
from minisweagent.exceptions import Submitted
from minisweagent.models.test_models import DeterministicToolcallModel, make_toolcall_output


class FixtureEnvironment:
    """Fixed observations only; never execute generated shell commands on the test host."""

    def __init__(self):
        self.commands = []

    def execute(self, action):
        self.commands.append(action["command"])
        if action["command"] == "submit":
            raise Submitted({"role": "exit", "content": "fixture-patch", "extra": {
                "exit_status": "Submitted", "submission": "fixture-patch"}})
        return {"output": "AssertionError: divide failed", "returncode": 1, "exception_info": ""}

    def get_template_vars(self):
        return {}

    def serialize(self):
        return {"fixture_environment": True}


class FixtureRepository:
    def snapshot(self, issue):
        return {"calc.py": "def divide(a, b):\n    return a / b\n"}


class RecordingModel(DeterministicToolcallModel):
    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        self.inputs = []

    def query(self, messages, **kwargs):
        validate_pairs(messages)
        self.inputs.append(copy.deepcopy(messages))
        result = super().query(messages, **kwargs)
        result["extra"]["response"] = {"usage": {"prompt_tokens": 100, "completion_tokens": 20}}
        return result


def fixture_call(command: str, call_id: str):
    return make_toolcall_output(command, [{"id": call_id, "type": "function", "function": {
        "name": "bash", "arguments": json.dumps({"command": command})}}],
        [{"command": command, "tool_call_id": call_id}])


@pytest.mark.parametrize(("mode",), [("original",), ("truncate",), ("evidence",)])
def test_upstream_agent_round_trip_and_saved_raw_trajectory(mode, tmp_path):
    base = RecordingModel(outputs=[fixture_call("cat calc.py", "a"), fixture_call("submit", "b")],
                          cost_per_call=0)
    model = ContextModel(base, selection=SelectionConfig(mode=mode), repository=FixtureRepository())
    env = FixtureEnvironment()
    path = tmp_path / "trajectory.json"
    agent = DefaultAgent(model, env, system_template="Use bash.", instance_template="{{task}}",
                         cost_limit=0, step_limit=3, output_path=path)
    assert agent.run("Fix divide in calc.py")["exit_status"] == "Submitted"
    saved = json.loads(path.read_text())
    assert saved["messages"][3]["extra"]["raw_output"] == "AssertionError: divide failed"
    assert saved["context_selection"]["prompt_tokens"] == 200
    assert env.commands == ["cat calc.py", "submit"]
    assert all("extra" not in m for request in base.inputs for m in request)
    if mode == "evidence":
        assert any("Selected evidence" in m.get("content", "") for m in base.inputs[0])


def test_cumulative_reservation_stops_before_underlying_call():
    base = RecordingModel(outputs=[], cost_per_call=0)
    model = ContextModel(base, selection=SelectionConfig(max_total_tokens=10))
    with pytest.raises(ContextBudgetError):
        model.query([{"role": "system", "content": "system"}, {"role": "user", "content": "issue"}])
    assert not base.inputs
