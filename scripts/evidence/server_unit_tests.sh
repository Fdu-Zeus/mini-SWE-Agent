#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
mkdir -p artifacts/tests .runtime/mini-config
export MSWEA_GLOBAL_CONFIG_DIR="$PWD/.runtime/mini-config"
export MSWEA_SILENT_STARTUP=1
.venv/bin/python -m pytest tests/evidence tests/models/test_actions_toolcall.py \
  --junitxml=artifacts/tests/unit-tests.xml -q "$@"
