#!/usr/bin/env bash
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
out="${1:-${FC_HOME:-$(cd "$here/../.." && pwd)}/bin}"
mkdir -p "$out"
flags=(-std=c++17 -O3 -Wall -Wextra -fPIC -pthread)
if [[ "$(uname)" = Darwin ]]; then
  clang++ "${flags[@]}" -c "$here/kern/ssh_link.cpp" -o "$out/ssh_link.o"
  ar rcs "$out/libfcssh.a" "$out/ssh_link.o"
  clang++ -dynamiclib "$out/ssh_link.o" -o "$out/libfcssh.dylib"
else
  g++ "${flags[@]}" -shared "$here/kern/ssh_link.cpp" -o "$out/libfcssh.so.tmp"
  mv "$out/libfcssh.so.tmp" "$out/libfcssh.so"
fi
