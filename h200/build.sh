#!/usr/bin/env bash
set -euo pipefail
umask 077
if (( $# == 0 )); then set -- moe router skinny hc hcmma timing decode predict greedy fit rerank; fi
here="$(cd "$(dirname "$0")" && pwd)"
out="${FC_HOME:-$(cd "$here/../.." && pwd)}/bin"
mkdir -p "$out"
g++ -O3 -march=native -fopenmp-simd -shared -fPIC "$here/kern/convert.cpp" -o "$out/convert_exact.so.tmp"
mv "$out/convert_exact.so.tmp" "$out/convert_exact.so"
if [[ "$1" == video ]]; then exit 0; fi
for src in "$@"; do
  [[ "$src" =~ ^[a-z_0-9]+$ ]] || { echo 'Invalid kernel name' >&2; exit 2; }
  "${NVCC:-/usr/local/cuda-13.5/bin/nvcc}" -std=c++17 -arch=sm_90a --cudart shared --shared -Xcompiler=-fPIC -Xptxas=-v -O3 --use_fast_math -lineinfo "$here/kern/$src.cu" -o "$out/$src.so.tmp"
  mv "$out/$src.so.tmp" "$out/$src.so"
done
