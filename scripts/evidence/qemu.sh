#!/usr/bin/env bash
# Operator launcher only. Never accept model-generated VM configuration arguments.
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
PREFIX="$ROOT/.runtime/isolation/qemu/prefix"
export LD_LIBRARY_PATH="$PREFIX/lib/x86_64-linux-gnu:$PREFIX/usr/lib/x86_64-linux-gnu:$PREFIX/usr/lib/qemu"
export QEMU_MODULE_DIR="$PREFIX/usr/lib/x86_64-linux-gnu/qemu"
TOOL="${1:-system}"
if [ "$#" -gt 0 ]; then shift; fi
case "$TOOL" in
  system) exec "$PREFIX/usr/bin/qemu-system-x86_64" -L "$PREFIX/usr/share/qemu" "$@" ;;
  image) exec "$PREFIX/usr/bin/qemu-img" "$@" ;;
  *) printf 'Use: qemu.sh system <operator arguments> | qemu.sh image <arguments>\n' >&2; exit 2 ;;
esac
