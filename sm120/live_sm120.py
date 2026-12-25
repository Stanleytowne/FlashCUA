"""Reuse the original Live state machine and its single-client inline runner."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import live_h200 as live

original_engine_args = live.engine_args


def engine_args(root, args):
    if os.getenv("FC_KV8") == "1":
        args.kv8 = True
    argv = original_engine_args(root, args)
    # Storage layout only. vLLM still owns the token hashes and decides
    # whether a prior prefix is an exact match.
    if page := os.getenv("FC_KV_PAGE"):
        if page not in {"1088", "1536", "1600", "1664"} or args.no_prefix:
            raise ValueError("Unsupported hybrid KV page size")
        argv.extend(["--block-size", page])
    if os.getenv("FC_KV_JUNCTION") == "1":
        if args.no_prefix or os.getenv("FC_DFLASH") == "1":
            raise ValueError("Shared checkpoints need the native prefix layout")
        argv.append("--enable-mamba-shared-prefix-checkpoint")
    if os.getenv("FC_FI_VISION") == "1":
        argv.extend(["--mm-encoder-attn-backend", "FLASHINFER"])
    if os.getenv("FC_LOAD_THREADS"):
        count = int(os.environ["FC_LOAD_THREADS"])
        assert 1 <= count <= 4
        argv.extend(
            [
                "--model-loader-extra-config",
                json.dumps({"enable_multithread_load": True, "num_threads": count}),
            ]
        )
    if mode := os.getenv("FC_MOE_BACKEND"):
        argv.extend(["--moe-backend", mode])
    if args.mtp:
        p = argv.index("--speculative-config") + 1
        spec = json.loads(argv[p])
        spec["draft_lm_head_quantization"] = os.getenv("FC_PROPOSAL_HEAD", "fp8")
        parallel = os.getenv("FC_DFLASH") == "1"
        if os.getenv("FC_BLOCK") == "1":
            if spec.get("draft_sample_method") != "probabilistic" or spec.get(
                "use_local_argmax_reduction"
            ):
                raise ValueError("Block verification requires probabilistic drafts")
            spec["rejection_sample_method"] = "block"
            label = "DFlash2" if parallel else "MTP"
            print("SM120: using vLLM block verification for", label, args.mtp)
        if parallel:
            if os.getenv("FC_MEASURE") != "1":
                raise ValueError("DFlash2 is only available for offline measurements")
            # The draft's sliding-window blocks cannot satisfy Mamba's
            # 64-token partial cache hits. Let vLLM align the group layout.
            if "--prefix-match-unit" in argv:
                unit = argv.index("--prefix-match-unit")
                del argv[unit : unit + 2]
                p = argv.index("--speculative-config") + 1
            draft = root / "dflash2"
            if (
                draft / ".verified"
            ).read_text().strip() != "c5a9152602aa9af9165e518f1df3aa09688217fe":
                raise ValueError("Unexpected DFlash2 revision")
            spec = dict(
                method="dflash",
                model=str(draft),
                num_speculative_tokens=args.mtp,
                draft_sample_method="probabilistic",
                rejection_sample_method=spec.get("rejection_sample_method", "standard"),
                draft_temperature_scale=float(os.getenv("FC_DRAFT_TEMP", "1")),
            )
            print("SM120: parallel proposal model", spec)
        argv[p] = json.dumps(spec)
    return argv


async def serve(args):
    try:
        await live.run(args)
    except asyncio.CancelledError:
        # live.run registers SIGTERM to cancel the main task. By the time
        # it unwinds, the engine and socket context managers have exited.
        # Failures from a cancelled child still need to surface.
        if not asyncio.current_task().cancelling():
            raise
        print("SM120: worker stopped", flush=True)


def main(args):
    import torch
    import port
    from patches import install

    root = Path(os.environ["FC_HOME"])
    assert (root / "run/device").read_text().strip() == os.environ[
        "CUDA_VISIBLE_DEVICES"
    ]
    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        12,
        0,
    )
    assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
    install()
    port.install()
    live.engine_args = engine_args
    asyncio.run(serve(args))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", required=True)
    p.add_argument("--size", choices=["1280x736", "1024x576"], default="1280x736")
    p.add_argument("--mtp", type=int, choices=range(0, 17), default=5)
    p.add_argument("--sessions", type=int, default=1)
    p.add_argument("--no-prefix", action="store_true")
    p.add_argument("--kv8", action="store_true")
    main(p.parse_args())
