"""One opt-in Live engine using a private socket, restricted to the existing GPU 6 allocation."""

import argparse
import asyncio
import json
import os
from pathlib import Path
import re
import signal

# Spawn imports this script as __mp_main__. Register the same CUDA graph hooks
# in the engine process before vLLM constructs its model.
if __name__ in ("__main__", "__mp_main__"):
    if not (
        os.environ.get("FC_H200_UUID")
        and os.environ.get("FC_H200_JOB")
        and os.environ.get("CUDA_VISIBLE_DEVICES") == os.environ["FC_H200_UUID"]
        and os.environ.get("SLURM_JOB_ID") == os.environ["FC_H200_JOB"]
    ):
        raise RuntimeError("Recheck the allocation before reuse")
    from patches import install

    install()

SIZES = ["1280x736", "1152x640", "1024x576", "960x544", "768x448", "640x384"]


def sizes(args):
    return [
        list(map(int, s.split("x")))
        for s in (SIZES if args.size == "all" else [args.size])
    ]


def engine_args(root, args):
    budgets = sorted({(w // 32) * (h // 32) for w, h in sizes(args)})
    graphs = dict(
        mode=0,
        cudagraph_mode="FULL",
        cudagraph_mm_encoder=True,
        encoder_cudagraph_token_budgets=[112, *budgets],
        encoder_cudagraph_max_vision_items_per_batch=1,
        max_prefill_cudagraph_capture_tokens=3072,
        prefill_cudagraph_capture_token_sizes=[
            32,
            64,
            128,
            256,
            512,
            960,
            1024,
            1088,
            1152,
            1280,
            1536,
            2048,
            2560,
            2816,
            3072,
        ],
    )
    if budgets != [920]:
        graphs["prefill_cudagraph_capture_token_sizes"] = [
            32,
            64,
            128,
            256,
            512,
            576,
            640,
            704,
            768,
            832,
            896,
            960,
            1024,
            1152,
            1280,
            1536,
            2048,
            2560,
            3072,
        ]
    if min(budgets) < 500:
        key = "prefill_cudagraph_capture_token_sizes"
        graphs[key] = sorted(set(graphs[key]) | {320, 384, 448})
    if os.getenv("FC_PIECE") == "1":
        graphs.pop("mode")
        graphs["cudagraph_mode"] = "FULL_AND_PIECEWISE"

    def dump(o):
        return json.dumps(o, separators=(",", ":"))

    flags = [
        "--model",
        str(root / "serving-new"),
        "--tokenizer-mode",
        "hf",
        "--dtype",
        "bfloat16",
        "--max-model-len",
        "131072",
        "--max-num-seqs",
        "1",
        "--max-num-batched-tokens",
        "3072",
        "--tensor-parallel-size",
        "1",
        "--load-format",
        "safetensors",
        "--limit-mm-per-prompt",
        dump({"image": 1024, "video": 0}),
        "--encoder-cache-size",
        "49152",
        "--prefix-match-unit",
        "64",
        "--gpu-memory-utilization",
        "0.96",
        "--kv-cache-memory-bytes",
        str(9 * 1024**3),
        "--compilation-config",
        dump(graphs),
        "--engram-config",
        dump(dict(cpu_offload=False)),
    ]
    if args.no_prefix:
        pos = flags.index("--prefix-match-unit")
        del flags[pos : pos + 2]
        flags.append("--no-enable-prefix-caching")
    if args.kv8:
        flags.extend(
            ["--kv-cache-dtype", "fp8", "--attention-config.indexer_kv_dtype", "fp8"]
        )
    if args.mtp:
        spec = dict(
            method="mtp",
            num_speculative_tokens=args.mtp,
            index_share_for_mtp_iteration=True,
            use_local_argmax_reduction=True,
            draft_lm_head_quantization="fp8",
        )
        # Only the proposal distribution changes. vLLM must verify against the
        # full target distribution after all original sampling parameters.
        if scale := os.getenv("FC_DRAFT_TEMP"):
            incompatible = (
                "FC_W4",
                "FC_S8",
                "FC_GREEDY",
                "VLLM_GREEDY_VERIFY",
                "VLLM_DRAFT_VOCAB",
            )
            if any(os.getenv(flag, "0") != "0" for flag in incompatible) or os.getenv(
                "FC_DRAFT_ROWS"
            ):
                raise ValueError(
                    "Probability drafts require full vocabulary, BF16 target and standard verification"
                )
            spec.update(
                draft_sample_method="probabilistic",
                draft_temperature_scale=float(scale),
                use_local_argmax_reduction=False,
                rejection_sample_method="standard",
            )
            print(
                "FC: standard rejection sampling with probabilistic MTP",
                args.mtp,
                scale,
                flush=True,
            )
        flags.extend(["--speculative-config", dump(spec)])
    return flags


def session_options(args):
    # Geometry and disk logging only. All Agent defaults belong to Live.
    return dict(sizes=sizes(args), dump=False)


async def run(args):
    root = Path(os.environ["FC_HOME"])
    assert re.fullmatch("[A-Za-z0-9_-]{1,30}", args.name)
    sock = root / "run" / (args.name + ".sock")
    if sock.exists() or sock.is_symlink():
        raise FileExistsError(f"Choose another --name. Socket path in use: {sock}")
    run = root / "run" / (args.name + "-" + str(os.getpid()))
    run.mkdir(mode=0o700)
    options = session_options(args)
    desktop = os.environ.get("FC_DESKTOP") == "1"
    (run / "options.json").write_text(json.dumps(options))
    (run / "go").touch()
    os.environ.update(
        LIVENET=str(root / "bin/libfcssh.so"),
        FC_SOCKET=str(sock),
        FC_LIVE_STRICT="1",
        FC_LIVE_SESSIONS="0" if desktop else str(args.sessions),
        ASR_DIR="",
    )
    print("FC: run", run, "socket", sock, flush=True)
    from live import server

    client_factory = None
    if os.getenv("FC_INLINE") == "1":
        from inline import from_args

        client_factory = from_args
    # Let the listener release only its own inode on a timeout or SIGTERM.
    asyncio.get_running_loop().add_signal_handler(
        signal.SIGTERM, asyncio.current_task().cancel
    )
    await server.main(run, engine_args(root, args), client_factory)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="live")
    p.add_argument("--size", choices=SIZES + ["all"], default="1280x736")
    p.add_argument("--mtp", type=int, choices=range(0, 8), default=3)
    p.add_argument(
        "--sessions",
        type=int,
        default=0,
        help="exit after this many private client sessions",
    )
    p.add_argument("--no-prefix", action="store_true")
    p.add_argument("--kv8", action="store_true")
    asyncio.run(run(p.parse_args()))
