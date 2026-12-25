#!/usr/bin/env bash
set -euo pipefail
base=$(cd "$(dirname "$0")/.." && pwd)
cd "$base"
bin=${1:-"$base/.build/h200/bin"}
h200/build_link.sh "$bin"
case "$(uname)" in
  Darwin) lib="$bin/libfcssh.dylib"; py=python3.12 ;;
  Linux) lib="$bin/libfcssh.so"; py=python ;;
  *) echo 'Requires macOS or Linux' >&2; exit 2 ;;
esac
export PYTHONPATH="$base:$base/h200"
"$py" -m unittest discover -s h200/tests -p test_transport.py
"$py" h200/tests/echo.py fragments "$lib"
