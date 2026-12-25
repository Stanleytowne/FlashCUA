"""Offline pre-flight for compilation. Never opens a socket or serves the app."""

import argparse
import asyncio
import os
from pathlib import Path
from types import SimpleNamespace
import time


async def main(args):
    root = Path(os.environ["FC_HOME"])
    os.environ.update(
        LIVENET=str(root / "bin/libfcssh.so"), ASR_DIR="", FC_LIVE_STRICT="1"
    )
    import torch
    import patches
    import port
    import live_sm120

    assert torch.cuda.device_count() == 1 and torch.cuda.get_device_capability() == (
        12,
        0,
    )
    assert (
        os.environ["CUDA_VISIBLE_DEVICES"] == (root / "run/device").read_text().strip()
    )
    patches.install()
    port.install()
    from vllm.engine.arg_utils import AsyncEngineArgs
    from vllm.utils.argparse_utils import FlexibleArgumentParser
    from inline import from_args
    from live import server
    import session
    import vllm

    print("smoke", args.mode, torch.__version__, vllm.__version__)
    model = SimpleNamespace(
        mtp=int(os.environ["FC_MTP"]), size=args.size, no_prefix=False, kv8=args.kv8
    )
    argv = live_sm120.engine_args(root, model)
    if args.mode == "dummy":
        argv[argv.index("--load-format") + 1] = "dummy"
        print("Offline only: random weights. No task scores.")
    if args.mode == "weights":
        assert (root / "serving-new/.ready").exists()
    if args.eager:
        argv.append("--enforce-eager")
    t0 = time.monotonic()
    parser = AsyncEngineArgs.add_cli_args(FlexibleArgumentParser())
    cfg = AsyncEngineArgs.from_cli_args(parser.parse_args(argv))
    if args.mode == "config":
        c = cfg.create_engine_config()
        print(
            c.model_config.model,
            c.model_config.architectures,
            c.model_config.quantization,
            c.model_config.max_model_len,
        )
        print("validated")
        return
    async with from_args(cfg) as engine:
        print("Engine initialized", round(time.monotonic() - t0, 2), "s")
        if os.getenv("FC_HEAD_CHECK") == "1":
            import head

            # Exclude graph capture on uninitialized inputs.
            head.quality(report=False)
        frames = session.Frames(engine)
        size = [tuple(map(int, args.size.split("x")))]
        await server.warm(engine, frames, session, size)
        torch.cuda.synchronize()
        if os.getenv("FC_HEAD_CHECK") == "1":
            head.quality()
        print(
            "warm, allocated/peak GiB",
            torch.cuda.memory_allocated() / 2**30,
            torch.cuda.max_memory_allocated() / 2**30,
        )
        if args.trace:
            # Trace a handful of *steady* steps only. Traces include CUDA
            # graph nodes and are used for attribution, never for throughput.
            core = engine.core
            old = core.step
            idx = 0
            started = False
            emitted = 0

            def step():
                nonlocal idx, started, emitted
                if idx == args.skip:
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStart()
                    started = True
                if started:
                    torch.cuda.nvtx.range_push(f"live-step-{idx}")
                out = old()
                if started:
                    torch.cuda.nvtx.range_pop()
                    emitted += sum(len(o.outputs[0].token_ids) for o in out)
                idx += 1
                if started and idx == args.skip + args.steps:
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()
                    started = False
                return out

            try:
                core.step = step
                await server.warm(engine, frames, session, size)
            finally:
                core.step = old
                if started:
                    torch.cuda.synchronize()
                    torch.cuda.cudart().cudaProfilerStop()
            print(
                "trace step range",
                args.skip,
                args.skip + args.steps,
                "emitted",
                emitted,
            )
    print("completed", args.mode, round(time.monotonic() - t0, 2))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=("config", "dummy", "weights"))
    p.add_argument("--size", default="1280x736")
    p.add_argument("--kv8", action="store_true")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--steps", type=int, default=5)
    p.add_argument("--skip", type=int, default=2)
    asyncio.run(main(p.parse_args()))
