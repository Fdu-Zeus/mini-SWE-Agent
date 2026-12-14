"""Pinned official GLM vocabulary and chat template, calibrated against provider usage."""

import hashlib
import json
from pathlib import Path

from jinja2.sandbox import ImmutableSandboxedEnvironment
from tokenizers import Tokenizer

from minisweagent.evidence.core import TokenCounter
from minisweagent.evidence.model import ContextModel


class TokenizerMismatchError(ValueError):
    pass


class GlmTokenCounter(TokenCounter):
    def __init__(self, path: str):
        directory = Path(path)
        manifest = json.loads((directory / "asset_manifest.json").read_text())
        for name, expected in manifest["sha256"].items():
            if hashlib.sha256((directory / name).read_bytes()).hexdigest() != expected:
                raise ValueError("Tokenizer asset hash mismatch: " + name)
        self.backend = Tokenizer.from_file(str(directory / "tokenizer.json"))
        environment = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True,
                                                    extensions=["jinja2.ext.loopcontrols"])
        environment.filters["tojson"] = self._to_json
        self.template = environment.from_string((directory / "chat_template.jinja").read_text())
        self.method = "official_glm_chat_template:" + manifest["revision"]

    @staticmethod
    def _to_json(value, ensure_ascii=False, indent=None, separators=None, sort_keys=False):
        return json.dumps(value, ensure_ascii=ensure_ascii, indent=indent, separators=separators, sort_keys=sort_keys)

    def text(self, text: str) -> int:
        return len(self.backend.encode(text, add_special_tokens=False).ids)

    def request(self, messages: list[dict], tools: list[dict]) -> int:
        clean = json.loads(json.dumps([{k: v for k, v in m.items() if k != "extra"} for m in messages]))
        for message in clean:
            for call in message.get("tool_calls") or []:
                arguments = call["function"].get("arguments")
                if isinstance(arguments, str):
                    call["function"]["arguments"] = json.loads(arguments)
        return self.text(self.template.render(messages=clean, tools=tools, add_generation_prompt=True))


class CalibratedContextModel(ContextModel):
    def _usage(self, response: dict, record: dict):
        usage = response.get("extra", {}).get("response", {}).get("usage") or {}
        actual = usage.get("prompt_tokens")
        record["tokenizer_exact_match"] = actual == record["input_estimate"]
        if not record["tokenizer_exact_match"]:
            record.update(raw_model_message=response, usage=usage)
            self.prompt_tokens += usage.get("prompt_tokens", 0)
            self.completion_tokens += usage.get("completion_tokens", 0)
            raise TokenizerMismatchError("Provider prompt_tokens differ from pinned GLM token count; stop and recalibrate")
        super()._usage(response, record)
