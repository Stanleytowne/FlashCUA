#!/usr/bin/env bash
# Dedicated single-board Live entrypoint. No HTTP listener or model download.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
cd "$root"
[[ $# == 5 && "$1" == live && "$2" == native && "$3" =~ ^fc-[0-9a-f]{16}$ && "$4" =~ ^(1280x736|1024x576)$ && "$5" =~ ^[1-9]$ ]] || exit 2
[[ -s serving-new/.ready && -x env/bin/python && -s bin/libfcssh.so ]] || { echo "Private runtime not installed" >&2; exit 1; }
source "$here/options.sh"
exec "$here/device.sh" python -s sm120/live_sm120.py --name "$3" --size "$4" --sessions "$5" --mtp "$FC_MTP"
