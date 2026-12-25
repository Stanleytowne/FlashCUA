#!/usr/bin/env bash
# Single-node development wrapper. Run under the existing allocation, never request new resources.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
root="${FC_HOME:-$(cd "$here/../.." && pwd)}"
# Provision this local, non-executable file for the current reservation.
pin="$root/run/h200-allocation"
[[ -r "$pin" ]] || { echo 'Recheck the allocation before reuse' >&2; exit 1; }
read -r node owner job uuid extra < "$pin"
[[ -z "$extra" && "$job" =~ ^[0-9]+$ && "$uuid" =~ ^GPU-[0-9a-fA-F-]{36}$ ]] || exit 1
export FC_H200_UUID="$uuid" FC_H200_JOB="$job"
export CUDA_VISIBLE_DEVICES="$uuid" NVIDIA_VISIBLE_DEVICES="$uuid" CUDA_DEVICE_ORDER=PCI_BUS_ID
[[ "$(hostname -s)" = "$node" && "$(id -un)" = "$owner" ]] || { echo 'Wrong node/user' >&2; exit 1; }
[[ "$(nvidia-smi -i 6 --query-gpu=uuid --format=csv,noheader)" = "$uuid" ]] || { echo 'GPU mapping changed' >&2; exit 1; }
[[ "${SLURM_JOB_ID:-}" = "$job" ]] || { echo 'Recheck the allocation before reuse' >&2; exit 1; }
mkdir -p "$root"/{tmp,run,logs,artifacts,cache}
exec 9>"$root/run/gpu6.lock"
flock -n 9 || { echo 'Another FlashCUA command is active' >&2; exit 1; }
owners=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z "$owners" ]] || { echo 'GPU 6 has active compute processes' >&2; exit 1; }
used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ "$used" =~ ^[0-9]+$ && "$used" -lt 32 ]] || { echo "GPU 6 busy ($used MiB)" >&2; exit 1; }
export FC_HOME="$root" FC_MODEL="$root/model" FC_SRC="$root/src"
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache/xdg" HF_HOME="$root/cache/hf" HF_HUB_OFFLINE=1
export FLASHINFER_NO_DOWNLOAD=1
export CUDA_CACHE_PATH="$root/cache/cuda" TRITON_CACHE_DIR="$root/cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/cache/inductor"
export FLASHINFER_WORKSPACE_BASE="$root/cache/flashinfer" TORCH_EXTENSIONS_DIR="$root/cache/ext"
export VLLM_CACHE_ROOT="$root/cache/vllm" VLLM_CONFIG_ROOT="$root/cache/vllm-config" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=2 MAX_JOBS=3
export TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
export CUDA_HOME=/usr/local/cuda-13.5 PATH="$root/env/bin:/usr/local/cuda-13.5/bin:$PATH"
export LD_LIBRARY_PATH="$root/env/lib/python3.12/site-packages/nvidia/cu13/lib:/usr/local/cuda-13.5/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$here:$root/src" PYTHONUNBUFFERED=1 PYTHONPYCACHEPREFIX="$root/cache/pycache"
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE MASTER_PORT MASTER_ADDR
cd "$root/src"
exec ionice -c3 nice -n 10 taskset -c 80-83 timeout -k 20s "${FC_TIMEOUT:-1200}" "$@"
