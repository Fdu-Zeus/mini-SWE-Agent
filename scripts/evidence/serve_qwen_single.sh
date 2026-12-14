#!/usr/bin/env bash
# Candidate command from verified official metadata. Run only after environment and weight verification.
set -euo pipefail
: "${MODEL_PATH:?Set the verified local Qwen3.8-27B directory}"
: "${LOCAL_MODEL_API_KEY:?Set an inference-only API key}"
test -f "$MODEL_PATH/config.json"
python - "$MODEL_PATH" <<'PY'
import json
import sys
from pathlib import Path
from importlib.metadata import version
from packaging.version import Version
config = json.loads((Path(sys.argv[1]) / "config.json").read_text())
assert config.get("model_type") == "qwen3_5", "Unexpected model architecture"
assert config.get("text_config", {}).get("hidden_size") == 5120, "Unexpected model size"
assert Version(version("vllm")) >= Version("0.17.0"), "Version not covered by the official recipe"
PY
exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" --served-model-name evidence-local \
  --host 127.0.0.1 --port 8000 --api-key "$LOCAL_MODEL_API_KEY" \
  --dtype bfloat16 --tensor-parallel-size 1 \
  --max-model-len "${MAX_MODEL_LEN:-16384}" \
  --max-num-seqs 1 --gpu-memory-utilization 0.85 --enforce-eager \
  --enable-auto-tool-choice --tool-call-parser qwen3_coder --reasoning-parser qwen3 \
  --language-model-only --default-chat-template-kwargs '{"enable_thinking":false}'
