#!/usr/bin/env bash
# Compare a quiet reverse channel and heartbeats with the same 120-frame schedule.
set -euo pipefail
d="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$2"
for v in 0-0 20-0 10-0 20-512 0-0 10-0 20-512 20-0 0-0; do
  echo "$v"
  python3.12 "$d/probe_link.py" --frames "$1" --window 3 --pulse "${v%-*}" --pad "${v#*-}" --out "$2/p-$v-$(date +%s).json"
done
