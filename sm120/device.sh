#!/usr/bin/env bash
# Pin to the one rented board recorded during installation. Never change GPU policy.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
cd "$root"
export PATH="$root/env/bin:/usr/local/cuda/bin:/root/miniconda3/bin:/usr/local/bin:/usr/bin:/bin"
mkdir -p run tmp logs artifacts cache
exec 9>run/sm120.lock
flock -n 9 || { echo 'Another FlashCUA command is active' >&2; exit 1; }
uuid=$(cat run/device)
[[ "$uuid" =~ ^GPU-[0-9a-f-]{36}$ && "$(nvidia-smi --query-gpu=uuid,compute_cap --format=csv,noheader)" == "$uuid, 12.0" ]] || { echo "GPU mapping changed" >&2; exit 1; }
export CUDA_VISIBLE_DEVICES="$uuid" NVIDIA_VISIBLE_DEVICES="$uuid" CUDA_DEVICE_ORDER=PCI_BUS_ID
if [[ "${FC_NUMA:-0}" == 1 ]]; then
  pci=$(nvidia-smi -i "$uuid" --query-gpu=pci.bus_id --format=csv,noheader | tr 'A-F' 'a-f' | sed 's/^0000//')
  if [[ "$pci" =~ ^[[:xdigit:]]{4}:[[:xdigit:]]{2}:[[:xdigit:]]{2}\.[[:digit:]]$ && -r "/sys/bus/pci/devices/$pci/local_cpulist" ]]; then
    # Restrict this worker to CPUs already in its mask on the GPU's socket.
    # Leave all system scheduling policies, clock settings and quotas alone.
    cpus=$(python -IS - "/sys/bus/pci/devices/$pci/local_cpulist" <<'PY'
import os, sys
pool = set()
with open(sys.argv[1]) as f:
    for section in f.read().strip().split(","):
        ends = [int(x) for x in section.split("-")]
        pool.update(range(ends[0], ends[-1] + 1))
print(",".join(map(str, sorted(pool.intersection(os.sched_getaffinity(0))))))
PY
)
    if [[ -n "$cpus" ]]; then taskset -pc "$cpus" "$$"; fi
  fi
fi
owners=$(nvidia-smi -i "$uuid" --query-compute-apps=pid --format=csv,noheader,nounits)
used=$(nvidia-smi -i "$uuid" --query-gpu=memory.used --format=csv,noheader,nounits)
[[ -z "$owners" && "$used" =~ ^[0-9]+$ && "$used" -lt 32 ]] || { echo "Another FlashCUA command or GPU task is active ($used MiB)" >&2; exit 1; }
export FC_HOME="$root" FC_MODEL="$root/serving-new" FC_SRC="$root/src"
export TMPDIR="$root/tmp" XDG_CACHE_HOME="$root/cache/xdg" HF_HOME="$root/cache/hf" HF_HUB_OFFLINE=1
export FLASHINFER_NO_DOWNLOAD=1 CUDA_HOME=/usr/local/cuda
export CUDA_CACHE_PATH="$root/cache/cuda" TRITON_CACHE_DIR="$root/cache/triton" TORCHINDUCTOR_CACHE_DIR="$root/cache/inductor"
export FLASHINFER_WORKSPACE_BASE="$root/cache/flashinfer" TORCH_EXTENSIONS_DIR="$root/cache/ext"
export VLLM_CACHE_ROOT="$root/cache/vllm" VLLM_CONFIG_ROOT="$root/cache/vllm-config" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export OMP_NUM_THREADS=4 MKL_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=2 MAX_JOBS=6
export TOKENIZERS_PARALLELISM=false VLLM_WORKER_MULTIPROC_METHOD=spawn
export LD_LIBRARY_PATH="$root/env/lib/python3.12/site-packages/nvidia/cu13/lib:/usr/local/cuda/lib64:/usr/local/nvidia/lib64:${LD_LIBRARY_PATH:-}"
export PYTHONPATH="$here:$root/src/h200:$root/src" PYTHONUNBUFFERED=1 PYTHONPYCACHEPREFIX="$root/cache/pycache"
unset RANK WORLD_SIZE LOCAL_RANK LOCAL_WORLD_SIZE MASTER_PORT MASTER_ADDR
cd "$root/src"
exec timeout -k 20s "${FC_TIMEOUT:-1200}" "$@"
