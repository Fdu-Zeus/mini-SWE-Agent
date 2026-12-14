#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
umask 077
python3 -c 'import sys; assert sys.version_info >= (3, 10), "Python 3.10+ is required"'
if [ ! -x .venv/bin/python ]; then
  python3 -m venv --without-pip .venv
fi
mkdir -p artifacts/setup .runtime/mini-config
.venv/bin/python -c 'import sys; assert sys.prefix != sys.base_prefix, "Refusing installation outside a virtual environment"'
if ! .venv/bin/python -m pip --version >/dev/null 2>&1; then
  if ! .venv/bin/python -m ensurepip --upgrade; then
    mkdir -p artifacts/setup/pip-bootstrap
    python3 -m pip --isolated download --index-url https://pypi.org/simple \
      --only-binary=:all: --no-deps pip -d artifacts/setup/pip-bootstrap
    .venv/bin/python - <<'PY'
import runpy
import sys
from pathlib import Path
assert sys.prefix != sys.base_prefix, "Refusing installation outside a virtual environment"
wheel = max(Path("artifacts/setup/pip-bootstrap").glob("pip-*.whl"), key=lambda p: p.stat().st_mtime).resolve()
sys.path.insert(0, str(wheel))
sys.argv = ["pip", "--isolated", "install", "--no-index", "--no-deps", "--no-user", str(wheel)]
runpy.run_module("pip", run_name="__main__")
PY
  fi
fi
export MSWEA_GLOBAL_CONFIG_DIR="$PWD/.runtime/mini-config"
export MSWEA_SILENT_STARTUP=1
.venv/bin/python -m pip install --require-virtualenv -r requirements-evidence-server.txt -e .
.venv/bin/python -m pip freeze --exclude-editable > artifacts/setup/requirements-linux.freeze.txt
.venv/bin/python -m pip check | tee artifacts/setup/pip-check.txt
printf '\nEnvironment installed. Activate: source .venv/bin/activate\n'
printf 'No tests, model calls or image builds were started.\n'
