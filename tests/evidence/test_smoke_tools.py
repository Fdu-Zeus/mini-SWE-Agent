import json
import runpy
from pathlib import Path

import pytest


parse = runpy.run_path(str(Path(__file__).parents[2]/"scripts/evidence/serve_smoke_model.py"))["parse_generation"]


def test_preserves_native_calls_without_inventing_actions():
    text = 'Inspect first. <tool_call>{"name":"bash","arguments":{"command":"cat slug.py"}}</tool_call>'
    content, calls = parse(text)
    assert content == "Inspect first."
    assert len(calls) == 1 and calls[0]["function"]["name"] == "bash"
    assert json.loads(calls[0]["function"]["arguments"]) == {"command":"cat slug.py"}
    assert parse("I would run cat slug.py")[1] == []
    with pytest.raises(ValueError):
        parse('<tool_call>{"name":"bash","arguments":"cat slug.py"}</tool_call>')


def test_multiple_native_calls_keep_order_and_distinct_ids():
    _, calls = parse('<tool_call>{"name":"bash","arguments":{"command":"ls"}}</tool_call>'
                     '<tool_call>{"name":"bash","arguments":{"command":"pwd"}}</tool_call>')
    assert [json.loads(c["function"]["arguments"])["command"] for c in calls] == ["ls","pwd"]
    assert len({c["id"] for c in calls}) == 2


def test_template_arguments_are_objects_without_mutating_wire_history():
    prepare = runpy.run_path(str(Path(__file__).parents[2]/"scripts/evidence/serve_smoke_model.py"))["template_messages"]
    wire = [{"role":"assistant","content":None,"tool_calls":[{"function":{"name":"bash","arguments":'{"command":"ls"}'}}]}]
    assert prepare(wire)[0]["tool_calls"][0]["function"]["arguments"] == {"command":"ls"}
    assert isinstance(wire[0]["tool_calls"][0]["function"]["arguments"],str)


def test_explicit_fenced_call_is_distinguished_from_text_and_arbitrary_json():
    content,calls = parse('```json\n{"name":"bash","arguments":{"command":"pwd"}}\n```')
    assert content is None and json.loads(calls[0]["function"]["arguments"]) == {"command":"pwd"}
    assert parse('Here is an example: ```json\n{"name":"bash","arguments":{"command":"pwd"}}\n```')[1] == []
    assert parse('{"name":"bash","arguments":{"command":"pwd"}}')[1] == []
    with pytest.raises(ValueError):
        parse('```json\n{"result":3}\n```')
