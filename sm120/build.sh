#!/usr/bin/env bash
# Local, SM120-specific GPU code. No changes to the system compiler or drivers.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
export FC_HOME="$(cd "$here/../.." && pwd)"
out="$FC_HOME/bin"
mkdir -p "$out"
if (( $# == 0 )); then set -- link video decode timing router unit nvmoe proposal skinny hcmma moe fit head shortlist fastmix context compact draft8 sparse shared qsa_indexer fast_verify gdn_decode; fi
for target in "$@"; do
  case "$target" in
    link) bash "$here/../h200/build_link.sh" "$out"; continue ;;
    video) bash "$here/../h200/build.sh" video; continue ;;
    decode|timing|router|skinny|hc|hcmma|moe|fit) src="$here/../h200/kern/$target.cu" ;;
    *) [[ "$target" =~ ^[a-z0-9_]+$ ]] || exit 2; src="$here/kern/$target.cu" ;;
  esac
  "${NVCC:-/usr/local/cuda/bin/nvcc}" -std=c++17 -gencode=arch=compute_120a,code=sm_120a --cudart shared --shared -Xcompiler=-fPIC -Xptxas=-v -O3 --use_fast_math -lineinfo "$src" -o "$out/$target.so.tmp"
  mv "$out/$target.so.tmp" "$out/$target.so"
done
