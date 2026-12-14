#!/usr/bin/env bash
set -euo pipefail
: "${MODEL_PATH:?Set a verified local model directory; no automatic weight download}"
: "${TOOL_CALL_PARSER:?Set the parser verified for this exact model and vLLM version}"
: "${LOCAL_MODEL_API_KEY:?Set a task-specific inference API key}"
test -d "$MODEL_PATH"
exec python -m vllm.entrypoints.openai.api_server \
  --model "$MODEL_PATH" --served-model-name evidence-local \
  --host 127.0.0.1 --port 8000 --api-key "$LOCAL_MODEL_API_KEY" \
  --dtype bfloat16 --tensor-parallel-size "${TP_SIZE:-2}" \
  --max-model-len "${MAX_MODEL_LEN:-65536}" \
  --gpu-memory-utilization 0.85 --max-num-seqs 1 \
  --enable-auto-tool-choice --tool-call-parser "$TOOL_CALL_PARSER"
