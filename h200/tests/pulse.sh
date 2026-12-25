#!/usr/bin/env bash
set -euo pipefail
d="$(cd "$(dirname "$0")/.." && pwd)"
mkdir -p "$2"
case "${3:-down}" in
  down) variants=(0-0 5-0 2-0 10-0 10-0 2-0 5-0 0-0 5-0 0-0 10-0 2-0 2-0 10-0 0-0 5-0) ;;
  both) variants=(0-0 0-5 5-0 5-7 2-0 2-5 2-5 2-0 5-7 5-0 0-5 0-0 5-7 5-0 0-5 0-0 2-5 2-0) ;;
  *) exit 2 ;;
esac
for v in "${variants[@]}"; do
  echo "$v"
  python3.12 "$d/probe_link.py" --frames "$1" --window 3 --pulse "${v%-*}" --up "${v#*-}" --out "$2/p-$v-$(date +%s).json"
done
