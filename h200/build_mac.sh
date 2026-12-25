#!/usr/bin/env bash
# Compile the private transport, headless fixture encoder and optional Live app.
set -euo pipefail
umask 077
[[ $(uname) = Darwin ]] || { echo "Run on macOS" >&2; exit 2; }
cd "$(dirname "$0")/.."
out="$PWD/.build/h200"
mkdir -p "$out/bin"
h200/build_link.sh "$out/bin"
swiftc -O h200/replay/main.swift live/mac/Sources/Live/Video.swift -o "$out/bin/encode"
if [[ "${1:-}" != --replay-only ]]; then
  export FC_SSH_LIB_DIR="$out/bin"
  swift build --package-path live/mac --scratch-path "$out/swift" -c release --jobs 2
  cp "$out/swift/release/Live" "$out/bin/Live"
fi
printf 'Built binaries in %s\n' "$out/bin"
