#!/usr/bin/env bash
set -euo pipefail

echo "=== WallDelivery Worker Container Startup ==="
echo "OS:        $(uname -srmo)"
if [ -r /etc/os-release ]; then
  PRETTY="$(. /etc/os-release && echo "${PRETTY_NAME:-unknown}")"
  echo "Distro:    $PRETTY"
fi
if [ -d /dev/dri ]; then
  echo "/dev/dri:  $(ls -1 /dev/dri | tr '\n' ' ')"
else
  echo "/dev/dri:  none"
fi
if command -v nvidia-smi >/dev/null 2>&1; then
  echo "nvidia-smi: present ($(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -n 1 || echo 'unavailable'))"
else
  echo "nvidia-smi: not found"
fi
echo "MUJOCO_GL: ${MUJOCO_GL:-<unset/auto>}"
echo "Args:      $*"
echo "============================================="

exec python3 scripts/production/worker_daemon.py "$@"
