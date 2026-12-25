"""Fixed-width unpadded single-slot MTP staging for the pinned vLLM V2 runner.

One warp stages input tokens, positions, lengths and padding in-place. Keep all
attention metadata, allocator updates, verification and sampling in vLLM.
"""

import ctypes as ct
import dataclasses
import os
from pathlib import Path


def install_decode():
    import torch
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    original = GPUModelRunner.prepare_inputs
    lib = ct.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/decode.so"))
    lib.prepare_one.argtypes = [ct.c_void_p, ct.c_int] + [ct.c_void_p] * 8
    check = int(os.getenv("FC_DECODE_CHECK", "0"))
    stage = os.getenv("FC_META") == "1"

    def prepare(self, s, b, d, l):
        n = b.num_tokens
        if (
            b.has_prefill
            or not b.decode_graph_eligible
            or self.max_num_reqs != 1
            or self.adaptive_verification is not None
            or self.pcp_manager is not None
            or self.fast_prefill is not None
            or self.model_config.rswa_window is not None
            or self.model_state.num_new_sampled_tokens_per_step != 1
            or l
            or self.dcp_size != 1
            or self.use_pp
            or s.has_structured_output_requests
            or s.mamba_prefill_checkpoints
            or len(b.req_ids) != 1
            or b.idx_mapping_np[0] != 0
            or n != self.decode_query_len
            or d.num_tokens != n
            or d.num_reqs != 1
            or not 2 <= n <= 8
            or b.num_draft_tokens_np is None
            or b.num_draft_tokens_np[0] != n - 1
        ):
            return original(self, s, b, d, l)
        states = self.req_states
        if not hasattr(self, "fc_single"):
            x = original(self, s, b, d, l)
            assert x.num_tokens_after_padding == n and x.num_reqs_after_padding == 1
            assert x.num_draft_tokens == n - 1 and x.fast_prefill is None
            arrays = (
                states.num_computed_tokens.gpu,
                states.last_sampled_tokens,
                states.draft_tokens,
                x.input_ids,
                x.positions,
                x.seq_lens,
                x.query_start_loc,
                x.is_padding,
            )
            for a, dt, sz in zip(
                arrays,
                (
                    torch.int32,
                    torch.int64,
                    torch.int64,
                    torch.int32,
                    torch.int64,
                    torch.int32,
                    torch.int32,
                    torch.bool,
                ),
                (1, 1, n - 1, n, n, 1, 2, n),
            ):
                assert a.is_cuda and a.dtype == dt and a.numel() >= sz and a.is_contiguous()
            self.fc_single = (dataclasses.replace(x), arrays, [v.data_ptr() for v in arrays])
            self.fc_single_hit = 0
            print("FC: prepared single-slot verifier inputs", n, flush=True)
            return x
        template, arrays, ptrs = self.fc_single
        assert template.num_tokens == n
        err = lib.prepare_one(torch.cuda.current_stream().cuda_stream, n, *ptrs)
        if err:
            raise RuntimeError(f"prepare_one returned {err}")
        completed = states.num_computed_tokens_np[b.idx_mapping_np]
        x = dataclasses.replace(
            template,
            req_ids=b.req_ids,
            num_computed_tokens_np=completed,
            prefill_len_np=b.prefill_len_np,
            num_computed_prefill_tokens_np=b.num_computed_prefill_tokens_np,
            is_prefilling_np=b.is_prefilling_np,
            seq_lens_cpu_upper_bound=torch.from_numpy(completed + b.num_scheduled_tokens),
        )
        if stage:
            self.model_state.fc_staged = x
        self.fc_single_hit += 1
        if self.fc_single_hit <= check:
            import numpy as np

            saved = {
                f.name: z.clone() if torch.is_tensor(z := getattr(x, f.name)) else z
                for f in dataclasses.fields(x)
            }
            y = original(self, s, b, d, l)
            for name, z in saved.items():
                other = getattr(y, name)
                if torch.is_tensor(z):
                    torch.testing.assert_close(z, other, atol=0, rtol=0)
                elif isinstance(z, np.ndarray):
                    np.testing.assert_array_equal(z, other)
                else:
                    assert z == other, (name, z, other)
            if self.fc_single_hit == check:
                print("FC: verified all input fields for", check, "steps", flush=True)
        return x

    GPUModelRunner.prepare_inputs = prepare
