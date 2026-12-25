#!/usr/bin/env bash
# Trace one offline, local session with synthetic screens. No external listener.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here/../.."
source "$here/options.sh"
name=$1
[[ "$name" =~ ^[A-Za-z0-9_-]{1,48}$ ]]
shift
exec "$here/device.sh" nsys profile --sample=none --cpuctxsw=none \
  --trace=cuda,nvtx --cuda-graph-trace=node --capture-range=cudaProfilerApi \
  --capture-range-end=stop -o "$PWD/artifacts/$name" \
  python -s sm120/tests/smoke.py weights --trace "$@"
