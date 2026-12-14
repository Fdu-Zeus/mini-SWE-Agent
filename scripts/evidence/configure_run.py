"""Render a local configuration without serializing credentials or calling a model."""

import argparse
from copy import deepcopy
import hashlib
import json
from pathlib import Path
from urllib.parse import urlsplit

import yaml


def configure(template: dict, tokenizer: Path, base_url: str, host_header: str = "", key_file: Path | None = None) -> dict:
    url = urlsplit(base_url)
    if url.scheme not in {"http", "https"} or not url.hostname or url.hostname.upper() in {"MODEL_GATEWAY", "YOUR_GATEWAY"}:
        raise ValueError("Provide an actual authorized Chat Completions base URL")
    if url.username or url.password or url.query or url.fragment:
        raise ValueError("Credentials, query parameters and fragments do not belong in the base URL")
    tokenizer = tokenizer.resolve()
    manifest_path = tokenizer / "asset_manifest.json"
    if hashlib.sha256(manifest_path.read_bytes()).hexdigest() != template["counter"]["asset_manifest_sha256"]:
        raise ValueError("Tokenizer manifest differs from the selected protocol")
    for name, expected in json.loads(manifest_path.read_text())["sha256"].items():
        asset = (tokenizer / name).resolve()
        if not asset.is_relative_to(tokenizer) or hashlib.sha256(asset.read_bytes()).hexdigest() != expected:
            raise ValueError("Tokenizer asset hash mismatch")
    result = deepcopy(template)
    result["counter"]["path"] = str(tokenizer)
    result["model"].pop("api_key_file", None)
    if key_file is not None:
        key_file = key_file.resolve()
        if key_file.stat().st_mode & 0o077:
            raise PermissionError("Key file must be readable only by its owner")
        result["model"]["api_key_file"] = str(key_file)
    settings = result["model"]["model_kwargs"]
    if "api_key" in settings:
        raise ValueError("Never serialize an API Key")
    settings["api_base"] = base_url.rstrip("/")
    settings.pop("extra_headers", None)
    if host_header:
        settings["extra_headers"] = {"Host": host_header}
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--tokenizer-dir", type=Path, required=True)
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--host-header", default="")
    parser.add_argument("--key-file", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    config = configure(yaml.safe_load(args.template.read_text()), args.tokenizer_dir, args.base_url, args.host_header, args.key_file)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as stream:
        stream.write(yaml.safe_dump(config, sort_keys=False, allow_unicode=True))
    print("Configuration written; no model request or experiment was started")


if __name__ == "__main__":
    main()
