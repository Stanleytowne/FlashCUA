"""SM120 decode-only PLE metadata. Keep vLLM's original position handling."""

import ctypes as ct
import os
from pathlib import Path

import torch


def install():
    from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState as State

    old = State.prepare_inputs
    stage = ct.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/context.so")).stage_context
    stage.argtypes = [ct.c_void_p] * 6 + [ct.c_int]
    checks = int(os.getenv("FC_CONTEXT_CHECK", "0"))

    def prepare(self, input_batch, req_states):
        b, req = input_batch, req_states
        # fc_staged is attached by the single-slot input preparer only for
        # max_num_reqs=1 and idx_mapping_np[0]==0, never during prefill.
        if (
            getattr(self, "fc_staged", None) is not b
            or not self.uses_ngram_embedding
            or self.ngram_context_len != 2
            or self.host_staged_modules
            or b.num_reqs != 1
            or b.num_reqs_after_padding != 1
            or torch.cuda.is_current_stream_capturing()
        ):
            return old(self, b, req)
        values = super(State, self).prepare_inputs(b, req)
        end, ids = req.num_computed_tokens.gpu, req.all_token_ids.gpu
        context, query = self.ngram_context, self.ple_query_start_loc
        args = (end, ids, b.query_start_loc, context, query)
        if not hasattr(self, "fc_context_calls"):
            assert all(
                a.is_cuda
                and a.dtype == torch.int32
                and a.is_contiguous()
                and a.device == context.device
                for a in args
            )
            assert context.shape == (1, 2) and query.shape == (2,)
            assert b.query_start_loc.shape == (2,) and ids.shape[0] == end.numel() == 1
            self.fc_context_calls = 0
            print("SM120: single-slot PLE metadata", flush=True)
        code = stage(
            torch.cuda.current_stream().cuda_stream,
            *(a.data_ptr() for a in args),
            self.ngram_eos_token_id,
        )
        if code:
            raise RuntimeError(f"stage_context returned {code}")
        self.fc_context_calls += 1
        if self.fc_context_calls <= checks:
            got, starts = context.clone(), query.clone()
            self._prepare_ngram_context(b, req)
            torch.testing.assert_close(got, context, atol=0, rtol=0)
            torch.testing.assert_close(starts, b.query_start_loc, atol=0, rtol=0)
            if self.fc_context_calls == checks:
                print("SM120: identical PLE metadata", checks, flush=True)
        values.update(query_start_loc=query, ngram_context=context)
        return values

    State.prepare_inputs = prepare
