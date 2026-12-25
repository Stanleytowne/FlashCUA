#!/usr/bin/env bash
# Private single-device presets. No scheduler calls, Internet downloads or model writes.
set -euo pipefail
umask 077
here="$(cd "$(dirname "$0")" && pwd)"
root="$(cd "$here/../.." && pwd)"
cd "$root"
export FC_HOME="$root"
cmd=${1:-}
profile=${2:-bf16}
name=${3:-run-$(date +%s)}
arg=${4:-}
[[ "$name" =~ ^[a-zA-Z0-9_][a-zA-Z0-9_-]{0,29}$ ]] || { echo "Invalid run name" >&2; exit 2; }
[[ -d serving-new && -x env/bin/python && -s bin/libfcssh.so ]] || { echo "Private runtime not installed" >&2; exit 1; }
# Clear all optional experimental flags to make profiles reproducible.
unset FC_DRAFT_ROWS FC_PREDICT FC_STEPS FC_HC FC_PROFILE FC_TIMELINE FC_SHARED_S8 FC_DECODE_CHECK FC_GREEDY_CHECK
unset FC_MOE_MODE FC_ROUTE FC_MOE_LIMIT FC_CPU_DIAG FC_TIMEOUT FC_META_CHECK FC_DRAFT_TEMP
export FC_RERANK=0 FC_SCALE=max FC_META=0 VLLM_RT_STEADY_METADATA=1
export VLLM_Q4_FP8_DENSE=0 VLLM_Q4_MONO=0 VLLM_GREEDY_VERIFY=0 VLLM_DRAFT_VOCAB=163840
export FC_VIDEO_FAST=0 FC_UCLAMP=1024 FC_PIECE=1 FC_INLINE=1 FC_WARM_IMAGE=1
export VLLM_RT_FUSED_VIT=1 VLLM_ENABLE_V1_MULTIPROCESSING=0
export FC_W4=0 FC_S8=0 FC_DECODE=0 FC_GREEDY=0 FC_W4_PREFILL=0
mtp=0
case "$profile" in
  bf16) ;;
  mtp) mtp=3 ;;
  mtp5) mtp=5 ;;
  mtp4p|mtp5p)
    [[ "$cmd" == live ]] || { echo "Probability drafts are Live only" >&2; exit 2; }
    mtp=${profile:3:1}
    export FC_DRAFT_TEMP=0.75 FC_VIDEO_FAST=1
    ;;
  fast|balanced)
    mtp=3
    export FC_DECODE=1 FC_GREEDY=1 FC_W4=1 FC_S8=1
    if [[ "$profile" = balanced ]]; then export FC_SCALE=fit FC_RERANK=1; fi
    export FC_DRAFT_ROWS=0:49152,86016:147456 FC_PREDICT=4
    ;;
  *) echo "Expected fast, balanced, mtp4p, mtp5p, mtp5, mtp or bf16" >&2; exit 2 ;;
esac
case "$cmd" in
  bench|stream|validate)
    repeat=${arg:-1}
    [[ "$repeat" =~ ^[1-5]$ ]] || { echo "Use 1 to 5 repeats" >&2; exit 2; }
    [[ ! -e "artifacts/$name.json" && ! -e "artifacts/$name.config.json" ]] || { echo "Use a new run name" >&2; exit 1; }
    opts=(--serving serving-new --mtp "$mtp" --image --grid --wide --max-tokens 320 --ground --aim 32 --replay 120 --checks)
    if [[ "$cmd" = stream ]]; then opts+=(--stream-text); fi
    if [[ "$cmd" = validate ]]; then
      opts=(--serving serving-new --mtp "$mtp" --validation --max-len 16384 --image --aim 0 --max-tokens 0)
    fi
    if (( mtp )); then opts+=(--draft-head fp8); fi
    "$here/gpu6.sh" python h200/bench_vllm.py "${opts[@]}" --repeat "$repeat" --out "$name" --extra "$(cat "$here/prefill.json")"
    CUDA_VISIBLE_DEVICES="" env/bin/python -B src/h200/metrics.py "artifacts/$name.json" --out "artifacts/$name.summary.json"
    ;;
  live)
    size=${arg:-1280x736}
    [[ "$size" =~ ^(1280x736|1152x640|1024x576|960x544|768x448|640x384|all)$ ]] || { echo "Unsupported resolution" >&2; exit 2; }
    sessions=${5:-1}
    [[ "$sessions" =~ ^[1-9]$ ]] || { echo "Use 1 to 9 sessions" >&2; exit 2; }
    # Never use the benchmark-only sampler, reduced draft vocabulary or
    # alternate agent settings in Live, including quantization experiments.
    unset FC_DRAFT_ROWS FC_PREDICT
    export FC_GREEDY=0 FC_RERANK=0 VLLM_GREEDY_VERIFY=0 VLLM_DRAFT_VOCAB=0 FC_W4_PREFILL=1
    if [[ "$profile" == mtp* ]]; then export FC_DECODE=1; fi
    exec "$here/live.sh" --mtp "$mtp" --name "$name" --size "$size" --sessions "$sessions"
    ;;
  *) echo "Usage: profile.sh {bench|stream|validate|live} {fast|balanced|mtp4p|mtp5p|mtp5|mtp|bf16} NAME [repeat|size]" >&2; exit 2 ;;
esac
