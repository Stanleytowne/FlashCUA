"""Single-user FlashCUA decode baseline. No socket opened or changes to existing workers."""

import json, os, time, argparse
from pathlib import Path
from workloads import chat, PROMPTS, EXTRA_PROMPTS, aim_prompts, replay_prompts


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--mtp", type=int, default=0)
    p.add_argument("--max-tokens", type=int, default=192)
    p.add_argument("--max-len", type=int, default=4096)
    p.add_argument("--draft-head", choices=["fp8"])
    p.add_argument("--serving", default="serving")
    p.add_argument("--dummy", action="store_true")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--out", default="baseline")
    p.add_argument("--image", action="store_true")
    p.add_argument(
        "--live-gap", type=float, default=0.0, help="simulate idle time between visual requests (ms)"
    )
    p.add_argument("--stream-text", action="store_true")
    p.add_argument("--aim", type=int, default=4)
    p.add_argument("--replay", type=int, default=0)
    p.add_argument("--checks", action="store_true")
    p.add_argument(
        "--validation",
        action="store_true",
        help="Add fresh prompts and up to 12K source tokens per request",
    )
    p.add_argument("--grid", action="store_true")
    p.add_argument("--ground", action="store_true")
    p.add_argument("--wide", action="store_true")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--fp8", action="store_true")
    p.add_argument("--extra", type=json.loads, default={})
    args = p.parse_args()
    if args.validation and args.max_len < 13000:
        p.error("--validation requires --max-len 16384")
    root = Path(os.environ["FC_HOME"])
    from vllm import LLM, SamplingParams
    from vllm.sampling_params import RequestOutputKind
    import torch

    assert (
        torch.cuda.device_count() == 1
        and str(torch.cuda.get_device_properties(0).uuid) == os.environ["CUDA_VISIBLE_DEVICES"][4:]
    )
    import patches

    patches.install()
    # Record the effective experimental settings separately from the raw chunks.
    config = dict(
        vars(args),
        env={
            k: v
            for k, v in os.environ.items()
            if k.startswith(("FC_", "VLLM_"))
            and not any(x in k for x in ("KEY", "TOKENIZER", "SECRET", "AUTH", "PATH", "CACHE", "HOME"))
        },
    )
    (root / "artifacts" / (args.out + ".config.json")).write_text(json.dumps(config, indent=2))
    spec = (
        dict(
            method="mtp",
            num_speculative_tokens=args.mtp,
            index_share_for_mtp_iteration=True,
            use_local_argmax_reduction=True,
        )
        if args.mtp
        else None
    )
    if args.draft_head:
        assert spec
        spec.update(draft_lm_head_quantization=args.draft_head)
    options = dict(
        model=str(root / args.serving),
        max_model_len=args.max_len,
        tokenizer_mode="hf",
        trust_remote_code=False,
        dtype="bfloat16",
        max_num_seqs=1,
        tensor_parallel_size=1,
        gpu_memory_utilization=0.91,
        max_num_batched_tokens=2048,
        enforce_eager=args.eager,
        enable_prefix_caching=False,
        limit_mm_per_prompt={"image": 1 if args.image else 0, "video": 0},
        disable_log_stats=False,
        compilation_config={"mode": 0, "cudagraph_mode": "NONE" if args.eager else "FULL_DECODE_ONLY"},
        engram_config={"cpu_offload": False},
        speculative_config=spec,
        seed=42,
        load_format="dummy" if args.dummy else "safetensors",
    )
    if args.fp8:
        options.update(kv_cache_dtype="fp8", attention_config={"indexer_kv_dtype": "fp8"})
    options.update(args.extra)
    t0 = time.perf_counter()
    llm = LLM(**options)
    print("Loaded", time.perf_counter() - t0, flush=True)
    eng = llm.llm_engine
    from host import launch_thread

    launch_thread()

    def bench(label, prompt, n, stop=None):
        sp = SamplingParams(
            temperature=0,
            max_tokens=n,
            ignore_eos=False,
            stop_token_ids=stop or [248046],
            output_kind=RequestOutputKind.DELTA,
            detokenize=args.stream_text,
        )
        if args.live_gap and isinstance(prompt, dict):
            time.sleep(args.live_gap / 1000)
        t = time.perf_counter()
        wall = time.time()
        eng.add_request(str(time.monotonic_ns()), prompt, sp)
        parts = []
        tokens = []
        cached = None
        while eng.has_unfinished_requests():
            for out in eng.step():
                ids = out.outputs[0].token_ids
                if ids:
                    if not parts:
                        cached = getattr(out, "num_cached_tokens", None)
                    parts.append((time.perf_counter() - t, len(ids)))
                    tokens.extend(ids)
        end = time.perf_counter()
        d = parts[-1][0] - parts[0][0]
        row = dict(
            label=label,
            wall=wall,
            n=len(tokens),
            ttft=1000 * parts[0][0],
            total=1000 * (end - t),
            tps=(len(tokens) - parts[0][1]) / d if d else 0,
            steps=len(parts),
            avg=len(tokens) / len(parts),
            tokens=tokens,
            chunks=parts,
            cached=cached,
            prompt_len=len(out.prompt_token_ids or []),
            text=llm.get_tokenizer().decode(tokens),
        )
        print(
            {k: v for k, v in row.items() if k not in ("tokens", "chunks", "text")},
            repr(row["text"][:80]),
            flush=True,
        )
        return row

    bench("warm", chat("Briefly explain how a bicycle works."), 8)
    if args.dummy:
        return
    if os.getenv("FC_WARM_IMAGE") and args.image:
        for label, visual in aim_prompts(2, args.grid):
            bench("warm_visual", visual, 24, [12620, 248046])
    if os.getenv("FC_PROFILE"):
        from torch.profiler import profile, ProfilerActivity

        with profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA], record_shapes=False
        ) as pr:
            bench("profile", chat(PROMPTS["story"]), 64)
        evts = pr.events()
        names = [
            (e.name, e.time_range.start, e.time_range.elapsed_us())
            for e in evts
            if e.device_type == torch.autograd.DeviceType.CUDA
        ]
        import gzip

        with gzip.open(root / "artifacts" / (args.out + ".trace.json.gz"), "wt") as fout:
            json.dump(names, fout)
        print("profile events", len(names))
    path = root / "artifacts" / (args.out + ".json")
    rows = []

    def save(row):
        rows.append(row)
        if len(rows) <= 12 or len(rows) % 10 == 0:
            path.write_text(json.dumps(rows, indent=1, ensure_ascii=False))

    for rep in range(args.repeat):
        if args.validation:
            from validation import cases

            for sample in cases(llm.get_tokenizer()):
                save(bench(*sample))
        if args.max_tokens:
            for label, question in (PROMPTS | (EXTRA_PROMPTS if args.wide else {})).items():
                save(bench(label, chat(question), args.max_tokens))
        if args.image:
            for label, visual in aim_prompts(args.aim, args.grid):
                save(bench(label, visual, 32, [12620, 248046]))
            if args.ground:
                for label, visual in replay_prompts(root, ground=True, grid=args.grid):
                    save(bench(label, visual, 32, [12620, 248046]))
            if args.replay:
                for label, visual in replay_prompts(root, args.replay, grid=args.grid):
                    save(bench(label, visual, 64, [12620, 248046]))
    if args.checks:
        assert args.image
        from checks import checks

        for sample in checks():
            save(bench(*sample))
    path.write_text(json.dumps(rows, indent=1, ensure_ascii=False))


if __name__ == "__main__":
    main()
