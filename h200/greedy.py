"""Fast single-request greedy verifier. No shortcuts on the target head."""

import ctypes as ct
import os
from pathlib import Path
import torch

_lib = None


def accept(logits, ids):
    global _lib
    if _lib is None:
        _lib = ct.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/greedy.so"))
        _lib.greedy.argtypes = [ct.c_void_p] + [ct.c_int] * 4 + [ct.c_void_p] * 6
    t, n = logits.shape
    assert logits.is_cuda and logits.dtype in (torch.bfloat16, torch.float32) and logits.stride(1) == 1
    assert (
        ids.dtype == torch.int32
        and ids.shape == (t,)
        and ids.is_contiguous()
        and ids.device == logits.device
    )
    tmp = logits.new_empty((t, (n + 1023) // 1024), dtype=torch.int64)
    out = ids.new_empty((1, t), dtype=torch.int64)
    num = ids.new_empty((1,))
    rejected = ids.new_empty((1,))
    err = _lib.greedy(
        torch.cuda.current_stream().cuda_stream,
        t,
        n,
        logits.stride(0),
        int(logits.dtype == torch.bfloat16),
        logits.data_ptr(),
        ids.data_ptr(),
        tmp.data_ptr(),
        out.data_ptr(),
        num.data_ptr(),
        rejected.data_ptr(),
    )
    if err:
        raise RuntimeError(f"greedy returned {err}")
    return out, num, rejected


def install_greedy():
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner
    from vllm.v1.worker.gpu.sample.output import SamplerOutput

    original = GPUModelRunner.sample
    checks = int(os.getenv("FC_GREEDY_CHECK", "0"))

    def sample(self, hidden, batch, grammar_output):
        s = self.sampler
        n = batch.num_tokens
        if (
            not batch.num_draft_tokens
            or batch.has_prefill
            or batch.num_reqs != 1
            or n != batch.num_draft_tokens + 1
            or n != batch.num_tokens_after_padding
            or not 2 <= n <= 8
            or not batch.decode_graph_eligible
            or batch.idx_mapping_np[0] != 0
            or self.rejection_sampler is None
            or self.speculator is None
            or n != self.rejection_sampler.num_speculative_steps + 1
            or self.speculator.draft_logits is not None
            or self.adaptive_verification is not None
            or self.batch_sharder is not None
            or grammar_output is not None
            or self.masked_token_ids is not None
            or s is None
            or s.compute_nans
            or s.return_sampling_mask
            or s.trace_replay_state is not None
            or s.sampling_states.temperature.np[0] != 0
            or s.needs_logits_processing[0]
            or s.get_logprobs_dims(batch.idx_mapping_np) is not None
        ):
            return original(self, hidden, batch, grammar_output)
        selected = self.model_state.select_sample_hidden_states(hidden, batch)
        logits = self.model_state.compute_sample_logits(selected)
        assert logits.shape == (n, self.vocab_size)
        ids, num, rejected = accept(logits, batch.input_ids)
        if not hasattr(self, "fc_greedy_count"):
            print("FC: verifying all logits", logits.shape, logits.dtype, flush=True)
            self.fc_greedy_count = 0
        self.fc_greedy_count += 1
        if self.fc_greedy_count <= checks:
            ref = self.rejection_sampler(logits, batch, None)
            torch.testing.assert_close(num, ref.num_sampled)
            torch.testing.assert_close(rejected, ref.num_rejected)
            t = int(num.item())
            torch.testing.assert_close(ids[:, :t], ref.sampled_token_ids[:, :t], rtol=0, atol=0)
            if self.fc_greedy_count == checks:
                print("FC: verified greedy outputs on", checks, "steps", flush=True)
        result = SamplerOutput(
            sampled_token_ids=ids,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num,
            num_rejected=rejected,
        )
        return result, num, rejected

    GPUModelRunner.sample = sample
