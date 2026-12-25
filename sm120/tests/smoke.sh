#!/usr/bin/env bash
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")/.." && pwd)"
cd "$here/../.."
source "$here/options.sh"
exec "$here/device.sh" python -s sm120/tests/smoke.py "$@"
