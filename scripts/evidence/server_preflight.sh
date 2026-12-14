#!/usr/bin/env bash
# Read-only environment inspection. No model calls, image pulls or host configuration changes.
set -uo pipefail
printf '\n== Platform ==\n'
uname -a
id
printf '\n== Resources ==\n'
getconf _NPROCESSORS_ONLN
free -h
df -h .
printf '\n== Container resource limits (host totals above are not allocation) ==\n'
for file in /sys/fs/cgroup/cpu.max /sys/fs/cgroup/memory.max \
  /sys/fs/cgroup/cpu/cpu.cfs_quota_us /sys/fs/cgroup/cpu/cpu.cfs_period_us \
  /sys/fs/cgroup/memory/memory.limit_in_bytes; do
  if [ -r "$file" ]; then printf '%s: ' "$file"; cat "$file"; fi
done
printf '\n== Python and tools ==\n'
for exe in python3 git bash curl docker podman apptainer singularity tmux; do
  command -v "$exe" || true
done
python3 --version 2>&1 || true
printf '\n== GPU (informational; API path does not require it) ==\n'
if command -v nvidia-smi >/dev/null; then
  nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
fi
printf '\n== Shared project path ==\n'
project_root="$(cd "$(dirname "$0")/../.." && pwd)"
ls -ld "$project_root" "$(dirname "$project_root")" 2>&1 || true
printf '\n== Docker daemon access ==\n'
if command -v docker >/dev/null && command -v timeout >/dev/null; then
  timeout 10 docker version --format 'client={{.Client.Version}} server={{if .Server}}{{.Server.Version}}{{end}}' 2>&1 || true
else
  printf 'Docker or timeout unavailable. A working sandbox is required before model-generated commands run.\n'
fi
printf '\nPreflight finished. Run probe_api.py separately if model access is required.\n'
