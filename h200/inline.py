"""In-process serial adapter for the Live Session engine interface.

The inference requests, renderer and session run on one event loop. A separate Live
IO thread still receives frames. Cooperatively yield after every engine step.
"""

import asyncio
from contextlib import asynccontextmanager
import os
import time


class Inline:
    def __init__(self, args):
        from vllm.v1.engine.llm_engine import LLMEngine

        assert os.environ["VLLM_ENABLE_V1_MULTIPROCESSING"] == "0"
        self.core = LLMEngine.from_engine_args(args, enable_multiprocessing=False)
        self.renderer = self.core.renderer
        self._needs_drain = False
        self._drain_handle = None
        self._defer_drain = os.getenv("FC_DEFER_DRAIN", "1") == "1"
        if os.getenv("FC_HEVC_THREADS") or os.getenv("FC_NVDEC") == "1":
            from film import install as install_video

            install_video()
        # The original Live frame callback expects a sender. By default this
        # in-process engine consumes the full original tensor directly with each
        # request; opt in via VLLM_RT_PREENCODE=1 or FC_INLINE_PREENCODE=1.
        from vllm import rt_frame_hints

        if rt_frame_hints.preencode_sender is None:
            if rt_frame_hints.PREENCODE or os.getenv("FC_INLINE_PREENCODE") == "1":
                rt_frame_hints.preencode_sender = self._preencode
                print("FC: inline vision preencode enabled", flush=True)
            else:
                rt_frame_hints.preencode_sender = lambda *_: None
        from host import launch_thread

        launch_thread()
        self.profile = None
        self.decode_count = 0
        if os.getenv("FC_CPU_DIAG"):
            import cProfile

            self.profile = cProfile.Profile()
        self.trace = None
        if os.getenv("FC_TIMELINE"):
            from timing import Timeline

            self.trace = Timeline()

    def _drain(self):
        handle, self._drain_handle = self._drain_handle, None
        if handle is not None:
            handle.cancel()
        if not self._needs_drain:
            return
        self._needs_drain = False
        # Drain any outstanding asynchronous scheduler output before reuse.
        while self.core.has_unfinished_requests():
            self.core.step()

    def _schedule_drain(self):
        if self._drain_handle is not None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            self._drain()
            return
        self._drain_handle = loop.call_soon(self._drain)

    def _preencode(self, raw, size, grid, ident=""):
        if self._needs_drain:
            self._drain()
        if self.core.has_unfinished_requests():
            return
        try:
            import torch

            pixels = torch.frombuffer(raw, dtype=torch.uint8).view(
                grid[0] * grid[1], -1
            )
            args = (pixels, [1, grid[0], grid[1]], ident)
            ec = getattr(self.core.engine_core, "engine_core", None)
            executor = getattr(ec, "model_executor", None)
            if executor is not None:
                executor.collective_rpc("rt_preencode", args=args)
            elif hasattr(self.core, "collective_rpc"):
                self.core.collective_rpc("rt_preencode", args=args)
        except Exception as exc:
            print(f"FC: inline preencode skipped: {exc!r}", flush=True)

    async def generate(self, prompt, sampling_params, request_id):
        if self._needs_drain:
            self._drain()
        if self.core.has_unfinished_requests():
            raise RuntimeError("The inline endpoint accepts one in-flight turn")
        if self.trace:
            self.trace.begin()
        self.core.add_request(request_id, prompt, sampling_params)
        trace = bool(os.getenv("FC_STEPS"))
        measure = os.getenv("FC_MEASURE") == "1" and sampling_params.max_tokens > 1
        count = first_n = 0
        first_at = last_at = 0.0
        log = []
        t0 = time.perf_counter()
        emitted = False
        try:
            while self.core.has_unfinished_requests():
                if self.trace:
                    self.trace.add("step")
                if self.profile and emitted:
                    self.profile.enable()
                outputs = self.core.step()
                if self.profile and emitted:
                    self.profile.disable()
                    self.decode_count += 1
                    if self.decode_count in (32, 64, 96, 128, 256, 384):
                        self.profile.dump_stats(os.environ["FC_CPU_DIAG"])
                if outputs:
                    emitted = True
                if self.trace:
                    self.trace.add("return")
                for out in outputs:
                    if out.request_id != request_id:
                        raise RuntimeError("wrong request")
                    if trace:
                        now = time.perf_counter()
                        log.append(
                            (round((now - t0) * 1e3, 2), len(out.outputs[0].token_ids))
                        )
                        t0 = now
                    if measure:
                        last_at = time.perf_counter()
                        size = len(out.outputs[0].token_ids)
                        if not first_at and size:
                            first_at, first_n = last_at, size
                        count += size
                    yield out
                await asyncio.sleep(0)
        finally:
            if measure and first_at:
                print(
                    "FC: measurement",
                    request_id,
                    count,
                    first_n,
                    round(1000 * (last_at - first_at), 5),
                    flush=True,
                )
            if self.trace:
                self.trace.end(request_id)
            if trace:
                print("FC: step ms and tokens", request_id, log, flush=True)
            if self.core.has_unfinished_requests():
                self.core.abort_request([request_id])
                self._needs_drain = True
                if self._defer_drain:
                    self._schedule_drain()
                else:
                    self._drain()


@asynccontextmanager
async def from_args(engine_args):
    adapter = Inline(engine_args)
    try:
        yield adapter
    finally:
        adapter._drain()
        adapter.core.engine_core.shutdown()
