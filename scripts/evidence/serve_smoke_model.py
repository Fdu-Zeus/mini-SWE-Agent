"""Small real Transformer model, loopback-only Chat Completions smoke server; not vLLM."""

import argparse
import json
import re
import threading
import time
import uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


def template_messages(messages: list[dict]) -> list[dict]:
    clean = json.loads(json.dumps(messages))
    for message in clean:
        for call in message.get("tool_calls") or []:
            arguments = call["function"].get("arguments")
            if isinstance(arguments, str):
                call["function"]["arguments"] = json.loads(arguments)
    return clean

def parse_generation(text: str) -> tuple[str | None, list[dict]]:
    calls = []
    blocks = [m[1] for m in re.finditer(r"<tool_call>\s*(.*?)\s*</tool_call>", text, flags=re.S)]
    fenced = re.fullmatch(r"\s*```json\s*\n(.*?)\n```\s*",text,flags=re.S)
    if not blocks and fenced:
        blocks = [fenced[1]]
    for block in blocks:
        value = json.loads(block)
        if not isinstance(value, dict) or set(value) != {"name","arguments"} or not isinstance(value["name"], str) or not isinstance(value["arguments"], dict):
            raise ValueError("Invalid generated tool call")
        calls.append({"id": "call_" + uuid.uuid4().hex[:16], "type": "function",
            "function": {"name": value["name"], "arguments": json.dumps(value["arguments"], ensure_ascii=False)}})
    content = "" if fenced and calls else re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
    return content or None, calls


def main() -> None:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-path", type=Path, required=True)
    parser.add_argument("--port", type=int, default=18080)
    parser.add_argument("--served-model-name", default="qwen-coder-1.5b-smoke")
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--context-window", type=int, default=8192)
    parser.add_argument("--log-dir", type=Path, required=True)
    args = parser.parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=False)
    torch.set_num_threads(4)
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, local_files_only=True, trust_remote_code=False)
    model = AutoModelForCausalLM.from_pretrained(args.model_path, torch_dtype=torch.bfloat16,
        local_files_only=True, trust_remote_code=False, attn_implementation="sdpa").to("cuda").eval()
    lock = threading.Lock()
    name = args.served_model_name

    class Handler(BaseHTTPRequestHandler):
        def respond(self, status: int, body: dict) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode()
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def do_GET(self):
            if self.path == "/health":
                self.respond(200, {"status": "ready", "model": name, "engine": "transformers", "context_window": args.context_window})
            elif self.path == "/v1/models":
                self.respond(200, {"object": "list", "data": [{"id": name, "object": "model", "owned_by": "local-smoke"}]})
            else:
                self.respond(404, {"error": "Unknown route"})

        def do_POST(self):
            if self.path != "/v1/chat/completions":
                self.respond(404, {"error": "Unknown route"})
                return
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2 * 1024**2:
                self.respond(400, {"error": "Invalid request size"})
                return
            request = json.loads(self.rfile.read(length))
            temperature = request.get("temperature",0)
            if request.get("stream") or request.get("model") != name or not isinstance(temperature,(int,float)) or not 0 <= temperature <= 1:
                self.respond(400, {"error": "Smoke server requires its exact model ID, non-streaming, bounded temperature"})
                return
            limit = request.get("max_tokens", 512)
            thinking = request.get("chat_template_kwargs",{}).get("enable_thinking",args.thinking)
            with lock:
                inputs = tokenizer.apply_chat_template(template_messages(request["messages"]), tools=request.get("tools"),
                    add_generation_prompt=True, enable_thinking=thinking, tokenize=True, return_tensors="pt").to("cuda")
                n_input = inputs.shape[1]
                if not 0 < limit <= 4096 or n_input + limit > args.context_window:
                    self.respond(400, {"error": "Smoke context/output budget exceeded"})
                    return
                started = time.monotonic()
                torch.manual_seed(request.get("seed",42))
                sampling = {"temperature":temperature,"top_p":request.get("top_p",0.8),"top_k":20} if temperature else {}
                with torch.inference_mode():
                    generated = model.generate(inputs, attention_mask=torch.ones_like(inputs), max_new_tokens=limit,
                        do_sample=bool(temperature), pad_token_id=tokenizer.eos_token_id, **sampling)
                tokens = generated[0, n_input:]
                raw = tokenizer.decode(tokens, skip_special_tokens=False)
                text = tokenizer.decode(tokens, skip_special_tokens=True)
                reasoning = ""
                if thinking:
                    reasoning,separator,final = text.rpartition("</think>")
                    text = final.strip() if separator else ""
                try:
                    content, calls = parse_generation(text)
                except (ValueError, TypeError, KeyError):
                    content, calls = text, []
                response = {"id": "chatcmpl-" + uuid.uuid4().hex, "object": "chat.completion", "created": int(time.time()),
                    "model": name, "choices": [{"index": 0, "finish_reason": "tool_calls" if calls else "length" if len(tokens) == limit else "stop",
                        "message": {"role": "assistant", "content": content, **({"tool_calls": calls} if calls else {})}}],
                    "usage": {"prompt_tokens": n_input, "completion_tokens": len(tokens), "total_tokens": n_input + len(tokens)}}
                record = {"request": request, "response": response, "raw_generation": raw,
                    "thinking_enabled":thinking,"reasoning_text":reasoning,
                    "parsed_tool_encoding": "qwen_xml" if "<tool_call>" in text and calls else "strict_json_fence" if calls else "none",
                    "seconds": time.monotonic()-started, "cuda_allocated_bytes": torch.cuda.memory_allocated(),
                    "cuda_peak_allocated_bytes": torch.cuda.max_memory_allocated()}
                (args.log_dir / (response["id"] + ".json")).write_text(json.dumps(record, indent=2))
                self.respond(200, response)

    metadata = {"model": name, "path": str(args.model_path), "engine": "transformers", "torch": torch.__version__,
                "dtype": "bfloat16", "context_window": args.context_window, "bind": f"127.0.0.1:{args.port}",
                "thinking": args.thinking,
                "purpose": "real small-model workflow smoke; not formal benchmark"}
    metadata["verified_files"] = json.loads((args.model_path/"verified_files.json").read_text())
    metadata["parameter_count"] = sum(p.numel() for p in model.parameters())
    metadata["parameter_bytes"] = sum(p.numel()*p.element_size() for p in model.parameters())
    metadata["tool_parser"] = "Qwen XML or whole-message JSON code fence with exactly name+arguments; no natural-language action inference"
    (args.log_dir / "service.json").write_text(json.dumps(metadata, indent=2))
    print(json.dumps(metadata), flush=True)
    ThreadingHTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
