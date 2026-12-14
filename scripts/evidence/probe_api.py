"""Small opt-in native-tool round-trip probe. Does not execute model-provided commands."""

import argparse
import json
import os
from pathlib import Path

import httpx
from openai import APIError, OpenAI


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", default="glm-5.3-flash")
    parser.add_argument("--key-env", default="CFFF_API_KEY")
    parser.add_argument("--key-file", default="")
    parser.add_argument("--host-header", default="")
    args = parser.parse_args()
    key = os.getenv(args.key_env, "")
    if not key and args.key_file:
        path = Path(args.key_file).expanduser()
        if path.stat().st_mode & 0o077:
            raise PermissionError("Key file permissions must be 0600 or stricter")
        key = path.read_text().strip()
    if not key:
        raise ValueError("No API key configured")
    client = OpenAI(base_url=args.base_url, api_key=key, max_retries=0, timeout=90,
                    default_headers={"Host": args.host_header} if args.host_header else None,
                    http_client=httpx.Client(trust_env=False))

    def request(**kwargs):
        try:
            return client.chat.completions.create(**kwargs)
        except APIError as error:
            raise RuntimeError(str(error).replace(key, "[REDACTED]")) from None
    tool = {"type": "function", "function": {"name": "probe_echo", "description": "Return the supplied text",
            "parameters": {"type": "object", "properties": {"text": {"type": "string"}}, "required": ["text"]}}}
    messages = [{"role": "user", "content": "Call probe_echo with text evidence-probe-ok."}]
    usages = []
    first = request(model=args.model, messages=messages, tools=[tool],
                                           tool_choice={"type": "function", "function": {"name": "probe_echo"}},
                                           max_tokens=512, temperature=0)
    usages.append(first.usage.model_dump())
    response = first.choices[0].message
    if not response.tool_calls:
        raise ValueError("Native tool calls absent; text-only probe success is insufficient")
    messages.append({"role": "assistant", "content": response.content,
                     "tool_calls": [call.model_dump() for call in response.tool_calls]})
    for call in response.tool_calls:
        if call.function.name != "probe_echo":
            raise ValueError("Unexpected probe tool")
        text = json.loads(call.function.arguments)["text"]
        messages.append({"role": "tool", "tool_call_id": call.id, "content": text})
    messages.append({"role": "user", "content": "State the exact value returned by the tool. Do not call another tool."})
    final = request(model=args.model, messages=messages, max_tokens=512, temperature=0)
    usages.append(final.usage.model_dump())
    if "evidence-probe-ok" not in (final.choices[0].message.content or ""):
        raise ValueError("Model did not use the tool result")
    print(json.dumps({"model": first.model, "native_tool_round_trip": True, "usage": usages}, indent=2))


if __name__ == "__main__":
    main()
