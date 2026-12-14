"""Real loopback HTTP controls; no real model and no generated command execution."""

import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import pytest
from openai import OpenAI, RateLimitError

from minisweagent.evidence.core import ContextBudgetError, SelectionConfig, TokenCounter
from minisweagent.evidence.model import ContextModel
from minisweagent.models.utils.actions_toolcall import BASH_TOOL


class LoopbackModel:
    def __init__(self, address):
        self.client = OpenAI(api_key="scripted-local-control-not-a-real-key", base_url=address,
                             max_retries=0, http_client=httpx.Client(trust_env=False))

    def query(self, messages, **kwargs):
        response = self.client.chat.completions.create(model="scripted-control", messages=messages, tools=[BASH_TOOL], max_tokens=100)
        return {"role": "assistant", "content": "scripted-control", "extra": {"response": {"usage": response.usage.model_dump()}}}

    def close(self):
        self.client.close()


@pytest.mark.parametrize(("failure_code", "request_cap", "expected_calls"), [(500, 2, 2), (429, 2, 1), (500, 1, 1)])
def test_retry_is_visible_bounded_and_never_refunds_unknown_usage(failure_code, request_cap, expected_calls):
    requests = []
    counter = TokenCounter()

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            requests.append(body)
            status = failure_code if len(requests) == 1 else 200
            if status != 200:
                data = {"error": {"message": "Scripted transport failure", "type": "control"}}
            else:
                prompt = counter.request(body["messages"], body["tools"])
                data = {"id": "scripted", "created": 0, "object": "chat.completion", "model": "scripted-control",
                        "choices": [{"index": 0, "finish_reason": "stop", "message": {"role": "assistant", "content": "OK"}}],
                        "usage": {"prompt_tokens": prompt, "completion_tokens": 2, "total_tokens": prompt + 2}}
            payload = json.dumps(data).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    base = LoopbackModel(f"http://127.0.0.1:{server.server_port}/v1")
    model = ContextModel(base, counter=counter, selection=SelectionConfig(mode="original", output_reserve=100,
        budget_accounting="actual_v2", request_attempts=2, max_requests=request_cap, retry_backoff_seconds=0))
    messages = [{"role": "system", "content": "Scripted HTTP control, not a model experiment"}, {"role": "user", "content": "task"}]
    try:
        if failure_code == 429:
            with pytest.raises(RateLimitError):
                model.query(messages)
        elif request_cap == 1:
            with pytest.raises(ContextBudgetError):
                model.query(messages)
        else:
            assert model.query(messages)["content"] == "scripted-control"
            assert model.records[1]["refunded_tokens"] == 98
            assert model.charged_tokens == model.records[0]["request_reservation"] + model.records[1]["usage"]["prompt_tokens"] + 2
        assert len(requests) == expected_calls == len(model.records)
        assert model.records[0]["usage_missing"] and "refunded_tokens" not in model.records[0]
        assert model.agent_queries == 1 and all(r["agent_query_index"] == 1 for r in model.records)
        if len(requests) == 2:
            assert requests[0]["messages"] == requests[1]["messages"] and model.records[0]["retry_same_agent_step"]
    finally:
        base.close()
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)
