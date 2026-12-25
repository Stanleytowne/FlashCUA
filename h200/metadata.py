"""Replay the fixed portions of GPU metadata staging, never the values of KV slots.

Only for a verified, unpadded, uniform single-slot Qwen4 MTP step. The scheduler
continues allocating pages, handling prefix reuse/rollback and committing the
recurrent state. A changed pointer or unsupported mode takes the stock path.
"""

from contextlib import ExitStack
import dataclasses
import os
from unittest.mock import patch
import torch


class Stage:
    def __init__(self, name):
        self.name = name
        self.graph = None
        self.hits = 0
        self.warm = 0
        self.checks = int(os.getenv("FC_META_CHECK", "0"))
        self.misses = 0

    def stage(self, values, fn, check, maxlen=None):
        key = tuple((v.data_ptr(), v.shape, v.stride()) for v in values)
        if self.graph is None:
            self.warm += 1
            if self.warm <= 3:
                return fn()
            self.key = key
            self.inputs = tuple(values)  # keep every captured allocation alive
            self.graph = torch.cuda.CUDAGraph()
            side = torch.cuda.Stream()
            side.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(side), ExitStack() as stack:
                if self.name == "attention":
                    from vllm.v1.attention.backends import gdn_attn, short_conv_attn

                    # This sole host mask is always [True] in a uniform 1-row
                    # verification. Do not capture references to freed CPU arrays.
                    def one(mask, *, device):
                        assert mask.device.type == "cpu" and mask.dtype == torch.bool
                        assert mask.shape == (1,) and mask[0].item()
                        return torch.ones(1, dtype=torch.bool, device=device)

                    for mod in (gdn_attn, short_conv_attn):
                        stack.enter_context(patch.object(mod, "async_tensor_h2d", one))
                self.graph.capture_begin(capture_error_mode="thread_local")
                try:
                    self.result = fn()
                finally:
                    self.graph.capture_end()
            torch.cuda.current_stream().wait_stream(side)
            self.unique = {id(x): k for k, x in self.result.items()}
            self.lengths = [
                self.result[k] for k in self.unique.values() if hasattr(self.result[k], "max_seq_len")
            ]
            print(
                "FC: captured",
                self.name,
                "staging",
                [(k, type(self.result[k]).__name__) for k in self.unique.values()],
                flush=True,
            )
        if self.key != key:
            self.misses += 1
            if self.misses == 1:
                print("FC: changed buffer, fallback", self.name, flush=True)
            return fn()
        self.graph.replay()
        if self.lengths:
            for m in self.lengths:
                m.max_seq_len = maxlen
        self.hits += 1
        if self.checks and (self.hits <= self.checks or check):
            # Several builders share their result buffers with the reference.
            # Snapshot before the reference can overwrite any of them.
            def freeze(v):
                if torch.is_tensor(v):
                    return v.clone()
                if dataclasses.is_dataclass(v):
                    return {f.name: freeze(getattr(v, f.name)) for f in dataclasses.fields(v)}
                if isinstance(v, dict):
                    return {k: freeze(x) for k, x in v.items()}
                if isinstance(v, (list, tuple)):
                    return [freeze(x) for x in v]
                return v

            snapshot = {k: freeze(self.result[k]) for k in self.unique.values()}
            expected = fn()
            assert list(self.result) == list(expected)
            for k, v in snapshot.items():
                try:
                    torch.testing.assert_close(v, freeze(expected[k]), atol=0, rtol=0, equal_nan=True)
                except Exception as ex:
                    raise AssertionError(f"{self.name}: bad {k} on replay {self.hits}") from ex
            if self.hits in (1, self.checks):
                print("FC: checked", self.name, self.hits, "replays", flush=True)
        return self.result


def install_metadata():
    from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState as State
    from vllm.config import CUDAGraphMode
    from vllm.v1.attention.backends import steady_decode

    if steady_decode.MODE != "0":
        raise RuntimeError("Set VLLM_RT_STEADY_METADATA=0 before loading vLLM")
    attn = State.prepare_attn
    inputs = State.prepare_inputs

    def prepare_attn(
        self,
        b,
        mode,
        tables,
        slots,
        groups,
        kv,
        for_capture=False,
        ubatch_idx=0,
        model_specific_attn_metadata=None,
    ):
        def regular():
            return attn(
                self,
                b,
                mode,
                tables,
                slots,
                groups,
                kv,
                for_capture,
                ubatch_idx,
                model_specific_attn_metadata,
            )

        if (
            for_capture
            or mode != CUDAGraphMode.FULL
            or ubatch_idx
            or model_specific_attn_metadata
            or self._use_replayssm_trackers
            or self.recoverssm is not None
            or getattr(self, "fc_staged", None) is not b
            or torch.cuda.is_current_stream_capturing()
        ):
            self.fc_last = None
            return regular()
        if not hasattr(self, "fc_attn"):
            self.fc_attn = Stage("attention")
        self.fc_new = getattr(self, "fc_last", None) != b.req_ids[0]
        self.fc_last = b.req_ids[0]
        return self.fc_attn.stage(
            (b.idx_mapping, b.query_start_loc, b.seq_lens, b.positions, slots, *tables),
            regular,
            self.fc_new,
            int(b.seq_lens_cpu_upper_bound[0]),
        )

    def prepare_inputs(self, b, req):
        def regular():
            return inputs(self, b, req)

        if (
            getattr(self, "fc_staged", None) is not b
            or not self.uses_ngram_embedding
            or self.host_staged_modules
            or torch.cuda.is_current_stream_capturing()
        ):
            return regular()
        if not hasattr(self, "fc_inputs"):
            self.fc_inputs = Stage("ngram")
        return self.fc_inputs.stage(
            (
                b.idx_mapping,
                b.positions,
                b.query_start_loc,
                req.num_computed_tokens.gpu,
                req.prefill_len.gpu,
                req.all_token_ids.gpu,
            ),
            regular,
            getattr(self, "fc_new", False),
        )

    State.prepare_attn = prepare_attn
    State.prepare_inputs = prepare_inputs
