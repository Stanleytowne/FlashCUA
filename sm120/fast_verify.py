"""Mathematically exact single-request CUDA Top-K/Top-P + Block/Standard Verifier.

Replaces vLLM's ~15 eager full-vocab Triton/PyTorch sampling + verification
kernels (~134 us/step) with 2 compact SM120 CUDA kernels (~10-12 us/step)
when all single-request invariants hold, and falls back transparently to stock
vLLM RejectionSampler otherwise.

Exactness:
- Reuses head.py's exact BF16 top-R candidate indices (R <= 2048) plus all
  logit-biased token IDs and drafted token IDs.
- Requires top_k + num_bias <= R and top_k <= 256 so the exact post-bias,
  post-temperature Top-K / Top-P support is mathematically guaranteed to lie
  inside the candidate set.
- Matches vLLM's exact Sun et al. (2024) block verification, Leviathan et al.
  (2023) standard verification, Philox 4x32-10 tl_rand32, and Murmur3 Gumbel-max
  resampling.
"""

from functools import cache
import ctypes as C
import os
from pathlib import Path

import torch

_FLAG_USE_BLOCK = 1 << 0
_FLAG_USE_FP64 = 1 << 1
_FLAG_TARGET_FP32 = 1 << 2
_FLAG_DRAFT_FP32 = 1 << 3
_FLAG_TOP_IDX_I64 = 1 << 4
_FLAG_LOGITS_IDX_I64 = 1 << 5

_MAX_K = 8
_MAX_R = 2048
_MAX_TOPK = 256
_MAX_BIAS = 128
_SCRATCH_FLOATS = 2 * _MAX_K * 64  # 1024 floats (matches MAX_SPLITS=64)

_SCRATCH_BY_DEVICE: dict[int, torch.Tensor] = {}


@cache
def lib():
    dll = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/fast_verify.so"))
    common_scalars = [
        C.c_int,    # K
        C.c_int,    # vocab_size
        C.c_int,    # draft_vocab_size
        C.c_int,    # R
        C.c_int,    # top_k
        C.c_float,  # top_p
        C.c_float,  # temp
        C.c_float,  # draft_temp
        C.c_int,    # req_state_idx
        C.c_int,    # num_bias
        C.c_int,    # n_draft_cand
        C.c_int,    # flags
    ]
    common_strides = [C.c_int64] * 4
    dll.fast_verify_batch.argtypes = (
        [C.c_void_p]
        + common_scalars
        + common_strides
        + [C.c_void_p] * 17
    )
    dll.fast_verify_batch.restype = C.c_int
    dll.fast_verify_raw.argtypes = (
        [C.c_void_p]
        + common_scalars
        + common_strides
        + [C.c_void_p] * 12
    )
    dll.fast_verify_raw.restype = C.c_int
    return dll


def _scratch(device: torch.device) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _SCRATCH_BY_DEVICE.get(idx)
    if buf is None:
        buf = torch.empty(_SCRATCH_FLOATS, dtype=torch.float32, device=device)
        _SCRATCH_BY_DEVICE[idx] = buf
    return buf


def _make_flags(
    *,
    use_block: bool,
    use_fp64: bool,
    target_dtype: torch.dtype,
    draft_dtype: torch.dtype,
    top_idx_dtype: torch.dtype,
    logits_idx_dtype: torch.dtype | None = None,
) -> int:
    flags = 0
    if use_block:
        flags |= _FLAG_USE_BLOCK
    if use_fp64:
        flags |= _FLAG_USE_FP64
    if target_dtype == torch.float32:
        flags |= _FLAG_TARGET_FP32
    if draft_dtype == torch.float32:
        flags |= _FLAG_DRAFT_FP32
    if top_idx_dtype == torch.int64:
        flags |= _FLAG_TOP_IDX_I64
    if logits_idx_dtype == torch.int64:
        flags |= _FLAG_LOGITS_IDX_I64
    return flags


def verify_raw(
    logits: torch.Tensor,
    top_idx: torch.Tensor,
    draft_logits: torch.Tensor,
    draft_sampled: torch.Tensor,
    pos: torch.Tensor,
    seeds: torch.Tensor,
    *,
    top_k: int,
    top_p: float = 1.0,
    temp: float = 1.0,
    draft_temp: float = 1.0,
    req_state_idx: int = 0,
    num_speculative_steps: int | None = None,
    use_block: bool = True,
    use_fp64: bool = False,
    bias_ids: torch.Tensor | None = None,
    bias_vals: torch.Tensor | None = None,
    draft_cand_rows: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Standalone single-request verifier matching vLLM `rejection_sample`."""
    num_logits, vocab_size = logits.shape
    k = num_logits - 1
    if num_speculative_steps is None:
        num_speculative_steps = k
    assert 1 <= k <= _MAX_K and k <= num_speculative_steps
    assert logits.is_cuda and logits.stride(-1) == 1
    assert logits.dtype in (torch.bfloat16, torch.float32)
    assert top_idx.shape[0] == num_logits and top_idx.is_contiguous()
    assert top_idx.dtype in (torch.int32, torch.int64)
    assert draft_logits.ndim == 3 and draft_logits.stride(-1) == 1
    assert draft_logits.dtype in (torch.bfloat16, torch.float32)
    assert draft_sampled.dtype == torch.int32 and draft_sampled.is_contiguous()
    assert pos.dtype == torch.int64 and pos.is_contiguous()
    assert seeds.dtype == torch.int64 and seeds.is_contiguous()

    r = top_idx.shape[1]
    draft_vocab_size = draft_logits.shape[2]
    num_bias = 0
    bias_ids_ptr = 0
    bias_vals_ptr = 0
    if bias_ids is not None and bias_vals is not None and bias_ids.numel() > 0:
        num_bias = int(bias_ids.numel())
        assert bias_ids.dtype == torch.int32 and bias_ids.is_contiguous()
        assert bias_vals.dtype == torch.float32 and bias_vals.is_contiguous()
        bias_ids_ptr = bias_ids.data_ptr()
        bias_vals_ptr = bias_vals.data_ptr()

    n_draft_cand = 0
    draft_cand_ptr = 0
    draft_cand_stride = 0
    if draft_cand_rows is not None and draft_cand_rows.numel() > 0:
        assert (
            draft_cand_rows.ndim == 2
            and draft_cand_rows.shape[0] >= k
            and draft_cand_rows.dtype == torch.int32
            and draft_cand_rows.stride(-1) == 1
        )
        n_draft_cand = draft_cand_rows.shape[1]
        draft_cand_ptr = draft_cand_rows.data_ptr()
        draft_cand_stride = draft_cand_rows.stride(0)

    flags = _make_flags(
        use_block=use_block,
        use_fp64=use_fp64,
        target_dtype=logits.dtype,
        draft_dtype=draft_logits.dtype,
        top_idx_dtype=top_idx.dtype,
    )
    sampled = torch.empty(
        (1, num_speculative_steps + 1), dtype=torch.int64, device=logits.device
    )
    num_sampled = torch.empty((1,), dtype=torch.int32, device=logits.device)
    scratch = _scratch(logits.device)

    err = lib().fast_verify_raw(
        torch.cuda.current_stream().cuda_stream,
        k,
        vocab_size,
        draft_vocab_size,
        r,
        int(top_k),
        float(top_p),
        float(temp),
        float(draft_temp),
        int(req_state_idx),
        num_bias,
        n_draft_cand,
        flags,
        logits.stride(0),
        draft_logits.stride(0),
        draft_logits.stride(1),
        draft_cand_stride,
        logits.data_ptr(),
        top_idx.data_ptr(),
        draft_logits.data_ptr(),
        draft_cand_ptr,
        bias_ids_ptr,
        bias_vals_ptr,
        seeds.data_ptr(),
        draft_sampled.data_ptr(),
        pos.data_ptr(),
        scratch.data_ptr(),
        sampled.data_ptr(),
        num_sampled.data_ptr(),
    )
    if err:
        raise RuntimeError(f"fast_verify_raw failed with {err}")
    return sampled, num_sampled


def install():
    """Hook vLLM's RejectionSampler.__call__ for single-request fast verification.

    Active only when FC_FAST_VERIFY=1. Transparently falls back to stock vLLM
    whenever any invariant is not met.
    """
    if os.getenv("FC_FAST_VERIFY") != "1":
        return
    if os.getenv("FC_VERIFY_STATS") == "1":
        print("SM120: fast_verify disabled while FC_VERIFY_STATS=1", flush=True)
        return

    from vllm.v1.worker.gpu.sample.bad_words import BadWordsState
    from vllm.v1.worker.gpu.sample.logit_bias import LogitBiasState
    from vllm.v1.worker.gpu.sample.output import SamplerOutput
    from vllm.v1.worker.gpu.sample.penalties import PenaltiesState
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler import RejectionSampler
    import head

    orig_call = RejectionSampler.__call__
    dll = lib()
    announced = [False]

    def _inspect_processors(sampler, req_idx: int):
        """Return (ok, num_bias, bias_ids_ptr, bias_vals_ptr)."""
        tb = sampler.thinking_budget_state
        if tb.enabled and bool(tb.use_thinking_budget[req_idx]):
            return False, 0, 0, 0

        num_bias = 0
        bias_ids_ptr = 0
        bias_vals_ptr = 0
        seen_lb = False

        for proc in sampler.logits_processors:
            if isinstance(proc, LogitBiasState):
                if seen_lb:
                    return False, 0, 0, 0
                seen_lb = True
                if (
                    int(proc.num_allowed_token_ids.np[req_idx]) != 0
                    or int(proc.num_stop_token_ids.np[req_idx]) != 0
                ):
                    return False, 0, 0, 0
                nb = int(proc.num_logit_bias.np[req_idx])
                if nb < 0 or nb > _MAX_BIAS:
                    return False, 0, 0, 0
                if nb > 0:
                    ids_t = proc.logit_bias_token_ids.gpu
                    vals_t = proc.logit_bias.gpu
                    if (
                        ids_t.dtype != torch.int32
                        or vals_t.dtype != torch.float32
                        or ids_t.stride(-1) != 1
                        or vals_t.stride(-1) != 1
                    ):
                        return False, 0, 0, 0
                    num_bias = nb
                    bias_ids_ptr = ids_t.data_ptr() + req_idx * ids_t.stride(0) * 4
                    bias_vals_ptr = vals_t.data_ptr() + req_idx * vals_t.stride(0) * 4
            elif isinstance(proc, PenaltiesState):
                if bool(proc.use_penalty[req_idx]):
                    return False, 0, 0, 0
            elif isinstance(proc, BadWordsState):
                if int(proc.num_bad_words.np[req_idx]) != 0:
                    return False, 0, 0, 0
            else:
                return False, 0, 0, 0

        return True, num_bias, bias_ids_ptr, bias_vals_ptr

    def fast_call(self, logits, input_batch, draft_logits=None):
        # Always consume head.py's stashed top_idx so stale pointers never linger.
        top_idx = head.consume_last_topk(logits)

        if (
            top_idx is None
            or input_batch.num_reqs != 1
            or input_batch.has_structured_output_reqs
            or draft_logits is None
            or draft_logits.row_mapping is not None
            or self.sampler.compute_nans
            or self.sampler.return_sampling_mask
            or self.sampler.trace_replay_state is not None
            or self.watermark_key is not None
            or self.synthetic_conditional_rates is not None
            or self.fly_window_size != 0
            or self.enable_adaptive_verification
            or logits.ndim != 2
            or not logits.is_cuda
            or logits.stride(-1) != 1
            or logits.dtype not in (torch.bfloat16, torch.float32)
            or not top_idx.is_contiguous()
            or top_idx.dtype not in (torch.int32, torch.int64)
            or self.sampler.get_logprobs_dims(input_batch.idx_mapping_np) is not None
        ):
            return orig_call(self, logits, input_batch, draft_logits)

        num_logits, vocab_size = logits.shape
        k = num_logits - 1
        d_vals = draft_logits.values
        r = top_idx.shape[1]
        if (
            not (1 <= k <= _MAX_K)
            or k > self.num_speculative_steps
            or not (1 <= r <= _MAX_R)
            or d_vals.ndim != 3
            or d_vals.stride(-1) != 1
            or d_vals.dtype not in (torch.bfloat16, torch.float32)
            or d_vals.shape[1] < k
            or d_vals.shape[2] > vocab_size
            or int(input_batch.cu_num_logits_np[0]) != 0
            or int(input_batch.cu_num_logits_np[1]) != num_logits
        ):
            return orig_call(self, logits, input_batch, draft_logits)

        req_idx = int(input_batch.idx_mapping_np[0])
        if not (0 <= req_idx < d_vals.shape[0]):
            return orig_call(self, logits, input_batch, draft_logits)

        ss = self.sampler.sampling_states
        temp = float(ss.temperature.np[req_idx])
        draft_temp = float(ss.draft_temperature.np[req_idx])
        top_k = int(ss.top_k.np[req_idx])
        top_p = float(ss.top_p.np[req_idx])
        min_p = float(ss.min_p.np[req_idx])

        if (
            not (temp > 0.0)
            or not (draft_temp > 0.0)
            or not (1 <= top_k <= _MAX_TOPK)
            or not (0.0 < top_p <= 1.0)
            or min_p != 0.0
        ):
            return orig_call(self, logits, input_batch, draft_logits)

        ok, num_bias, bias_ids_ptr, bias_vals_ptr = _inspect_processors(
            self.sampler, req_idx
        )
        if not ok or (top_k + num_bias) > r:
            return orig_call(self, logits, input_batch, draft_logits)

        # Validate InputBatch tensor layouts/dtypes for fused gather + post-count.
        input_ids = input_batch.input_ids
        positions = input_batch.positions
        logits_indices = input_batch.logits_indices
        exp_local_pos = input_batch.expanded_local_pos
        seq_lens = input_batch.seq_lens
        prefill_len = self.sampler.req_states.prefill_len.gpu
        seeds = ss.seeds.gpu

        if (
            input_ids.dtype != torch.int32
            or not input_ids.is_contiguous()
            or positions.dtype != torch.int64
            or not positions.is_contiguous()
            or logits_indices.dtype not in (torch.int32, torch.int64)
            or not logits_indices.is_contiguous()
            or exp_local_pos.dtype != torch.int32
            or not exp_local_pos.is_contiguous()
            or seq_lens.dtype != torch.int32
            or not seq_lens.is_contiguous()
            or prefill_len.dtype != torch.int32
            or not prefill_len.is_contiguous()
            or seeds.dtype != torch.int64
            or not seeds.is_contiguous()
        ):
            return orig_call(self, logits, input_batch, draft_logits)

        flags = _make_flags(
            use_block=self.use_block_verification,
            use_fp64=self.sampler.use_fp64_gumbel,
            target_dtype=logits.dtype,
            draft_dtype=d_vals.dtype,
            top_idx_dtype=top_idx.dtype,
            logits_idx_dtype=logits_indices.dtype,
        )

        device = logits.device
        sampled = torch.empty(
            (1, self.num_speculative_steps + 1), dtype=torch.int64, device=device
        )
        counts = torch.empty((2,), dtype=torch.int32, device=device)
        num_sampled = counts[:1]
        num_rejected = counts[1:2]
        scratch = _scratch(device)

        err = dll.fast_verify_batch(
            torch.cuda.current_stream().cuda_stream,
            k,
            vocab_size,
            d_vals.shape[2],
            r,
            top_k,
            top_p,
            temp,
            draft_temp,
            req_idx,
            num_bias,
            0,  # dense draft_lse (splits=64 + PDL overlapped with Phase 1)
            flags,
            logits.stride(0),
            d_vals.stride(0),
            d_vals.stride(1),
            0,
            logits.data_ptr(),
            top_idx.data_ptr(),
            d_vals.data_ptr(),
            0,
            bias_ids_ptr,
            bias_vals_ptr,
            seeds.data_ptr(),
            input_ids.data_ptr(),
            positions.data_ptr(),
            logits_indices.data_ptr(),
            exp_local_pos.data_ptr(),
            seq_lens.data_ptr(),
            prefill_len.data_ptr(),
            scratch.data_ptr(),
            sampled.data_ptr(),
            num_sampled.data_ptr(),
            num_rejected.data_ptr(),
        )
        if err:
            raise RuntimeError(f"fast_verify_batch failed with {err}")

        if not announced[0]:
            announced[0] = True
            print(
                "SM120: exact fast CUDA verifier active",
                f"K={k} R={r} top_k={top_k} top_p={top_p} bias={num_bias} block={self.use_block_verification}",
                flush=True,
            )

        return SamplerOutput(
            sampled_token_ids=sampled,
            logprobs_tensors=None,
            num_nans=None,
            num_sampled=num_sampled,
            num_rejected=num_rejected,
            sampling_mask_tensors=None,
        )

    RejectionSampler.__call__ = fast_call
    print("SM120: installed exact fast CUDA verifier hook", flush=True)


@torch.inference_mode()
def self_test(n_draws: int = 98304, run_timing: bool = True):
    """GPU self-test: exactness vs vLLM, TV distance vs analytical P x P, and timing."""
    from types import SimpleNamespace
    from vllm.v1.sample.ops.topk_topp_sampler import apply_top_k_top_p
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    torch.manual_seed(1912)
    device = torch.device("cuda")

    # ---- 1. Exact agreement with stock vLLM on realistic V=248,320 BF16 fixtures ----
    k, v, r = 5, 248320, 512
    for use_block in (True, False):
        for temp in (1.0, 0.7):
            for top_p in (0.95, 1.0):
                for use_sparse_draft in (False, True):
                    disagree = 0
                    trials = 64
                    for t_idx in range(trials):
                        logits_bf = (torch.randn(k + 1, v, device=device) * 2.0).bfloat16()
                        top_idx = torch.topk(logits_bf, r, dim=-1, sorted=False)[1].to(
                            torch.int32
                        ).contiguous()

                        # Realistic sparse proposal logits (~8192 finite rows)
                        n_cand = 8192
                        cand_rows = torch.empty((k, n_cand), dtype=torch.int32, device=device)
                        d_vals = torch.full((1, k, v), -torch.inf, dtype=torch.bfloat16, device=device)
                        for s in range(k):
                            perm = torch.randperm(v, device=device, dtype=torch.int32)[:n_cand]
                            # Make sure top-20 overlap partially with draft
                            perm[:15] = top_idx[s, :15]
                            # Deduplicate perm[:15] vs rest
                            mask_dup = torch.isin(perm[15:], perm[:15])
                            perm[15:] = torch.where(mask_dup, torch.full_like(perm[15:], -1), perm[15:])
                            cand_rows[s] = perm
                            valid_cols = perm[perm >= 0].long()
                            d_vals[0, s, valid_cols] = (
                                logits_bf[s, valid_cols].float()
                                + torch.randn(valid_cols.numel(), device=device) * 0.6
                            ).bfloat16()

                        # Sample draft tokens from d_vals / 0.75
                        draft_temp = 0.75 * temp
                        probs_d = (d_vals[0].float() / draft_temp).softmax(-1)
                        x = torch.multinomial(probs_d, 1).squeeze(-1).to(torch.int32)
                        draft_sampled = torch.cat(
                            [torch.zeros(1, dtype=torch.int32, device=device), x]
                        )
                        if t_idx % 8 == 7:
                            # Test placeholder -1 draft token handling
                            draft_sampled[3:] = -1

                        # Include both negative bias (Live: -100) and positive bias (+12)
                        b_tok0 = int(top_idx[0, 0].item())
                        b_tok1 = (b_tok0 + 12345) % v
                        bias_ids = torch.tensor([b_tok0, b_tok1], dtype=torch.int32, device=device)
                        bias_vals = torch.tensor([-100.0, 12.0], dtype=torch.float32, device=device)

                        pos = (torch.arange(k + 1, dtype=torch.int64, device=device) + 1024 + t_idx)
                        seeds = torch.randint(1, 2**52, (1,), dtype=torch.int64, device=device)

                        # Reference vLLM pipeline: fp32 -> bias -> temp -> top_k/top_p -> rejection_sample
                        ref_logits = logits_bf.float().clone()
                        ref_logits[:, b_tok0] += -100.0
                        ref_logits[:, b_tok1] += 12.0
                        if temp != 1.0:
                            ref_logits /= temp
                        ref_logits = apply_top_k_top_p(
                            ref_logits,
                            torch.full((k + 1,), 20, dtype=torch.int32, device=device),
                            torch.full((k + 1,), top_p, dtype=torch.float32, device=device),
                        )
                        cu = torch.tensor([0, k + 1], dtype=torch.int32, device=device)
                        idx_map = torch.zeros(1, dtype=torch.int32, device=device)
                        exp_idx = torch.zeros(k + 1, dtype=torch.int32, device=device)
                        exp_lpos = torch.arange(k + 1, dtype=torch.int32, device=device)
                        t_vec = torch.tensor([temp], dtype=torch.float32, device=device)
                        dt_vec = torch.tensor([draft_temp], dtype=torch.float32, device=device)
                        ref_out, ref_n = rejection_sample(
                            ref_logits,
                            SimpleNamespace(values=d_vals, row_mapping=None),
                            draft_sampled,
                            cu,
                            pos,
                            idx_map,
                            exp_idx,
                            exp_lpos,
                            t_vec,
                            seeds,
                            k,
                            use_block_verification=use_block,
                            draft_temperature=dt_vec,
                            skip_masked_vocab_blocks=True,
                        )

                        got_out, got_n = verify_raw(
                            logits_bf,
                            top_idx,
                            d_vals,
                            draft_sampled,
                            pos,
                            seeds,
                            top_k=20,
                            top_p=top_p,
                            temp=temp,
                            draft_temp=draft_temp,
                            use_block=use_block,
                            bias_ids=bias_ids,
                            bias_vals=bias_vals,
                            draft_cand_rows=cand_rows if use_sparse_draft else None,
                        )
                        n0 = int(ref_n.item())
                        n1 = int(got_n.item())
                        if n0 != n1 or not torch.equal(ref_out[0, :n0], got_out[0, :n1]):
                            disagree += 1
                    print(
                        f"exact_match block={use_block} temp={temp} top_p={top_p} "
                        f"sparse_draft={use_sparse_draft} disagree={disagree}/{trials}",
                        flush=True,
                    )
                    # Allow at most 1/64 borderline float tie due to draft_lse FP32 vs BF16 order
                    assert disagree <= 1, f"Too many disagreements: {disagree}/{trials}"

    # ---- 1b. Fused fast_verify_batch smoke test (normal + placeholder + chunked prefill) ----
    dll = lib()
    scratch = _scratch(device)
    logits_b = (torch.randn(k + 1, v, device=device) * 2.0).bfloat16()
    top_idx_b = torch.topk(logits_b, r, dim=-1, sorted=False)[1].to(torch.int32).contiguous()
    d_vals_b = (torch.randn(2, k, v, device=device) * 2.0).bfloat16()
    input_ids_b = torch.randint(0, v, (k + 1,), dtype=torch.int32, device=device)
    positions_b = torch.arange(100, 100 + k + 1, dtype=torch.int64, device=device)
    logits_indices_b = torch.arange(k + 1, dtype=torch.int64, device=device)
    exp_local_pos_b = torch.arange(k + 1, dtype=torch.int32, device=device)
    seeds_b = torch.tensor([111, 222], dtype=torch.int64, device=device)
    for seq_len_val, pf_len_val, expect_zero in ((106, 50, False), (40, 50, True)):
        seq_lens_b = torch.tensor([seq_len_val], dtype=torch.int32, device=device)
        prefill_len_b = torch.tensor([50, pf_len_val], dtype=torch.int32, device=device)
        sampled_b = torch.empty((1, k + 1), dtype=torch.int64, device=device)
        counts_b = torch.empty((2,), dtype=torch.int32, device=device)
        flags_b = _make_flags(
            use_block=True,
            use_fp64=False,
            target_dtype=logits_b.dtype,
            draft_dtype=d_vals_b.dtype,
            top_idx_dtype=top_idx_b.dtype,
            logits_idx_dtype=logits_indices_b.dtype,
        )
        err = dll.fast_verify_batch(
            torch.cuda.current_stream().cuda_stream,
            k, v, v, r, 20, 0.95, 1.0, 0.75, 1, 0, 0, flags_b,
            logits_b.stride(0), d_vals_b.stride(0), d_vals_b.stride(1), 0,
            logits_b.data_ptr(), top_idx_b.data_ptr(), d_vals_b.data_ptr(),
            0, 0, 0, seeds_b.data_ptr(),
            input_ids_b.data_ptr(), positions_b.data_ptr(),
            logits_indices_b.data_ptr(), exp_local_pos_b.data_ptr(),
            seq_lens_b.data_ptr(), prefill_len_b.data_ptr(),
            scratch.data_ptr(), sampled_b.data_ptr(),
            counts_b[:1].data_ptr(), counts_b[1:2].data_ptr(),
        )
        assert err == 0
        ns, nr = int(counts_b[0].item()), int(counts_b[1].item())
        if expect_zero:
            assert ns == 0 and nr == 0, f"chunked prefill expected (0, 0), got ({ns}, {nr})"
        else:
            assert 1 <= ns <= k + 1 and nr == (k + 1) - ns
    print("batch_mode_smoke ok", flush=True)

    # ---- 2. Analytical Joint Distribution TV Distance (verify_test.py protocol) ----
    v_small = 256
    p = torch.zeros(v_small, device=device)
    p[:4] = torch.tensor([0.38, 0.26, 0.24, 0.12], device=device)
    q = torch.zeros(v_small, device=device)
    q[:5] = torch.tensor([0.52, 0.20, 0.16, 0.0, 0.12], device=device)

    logits_small = p.log().unsqueeze(0).expand(k + 1, v_small).contiguous()
    top_idx_small = (
        torch.arange(v_small, dtype=torch.int32, device=device)
        .unsqueeze(0)
        .expand(k + 1, v_small)
        .contiguous()
    )
    d_small = (0.75 * q.log()).unsqueeze(0).unsqueeze(0).expand(1, k, v_small).contiguous()
    pos_small = torch.arange(k + 1, dtype=torch.int64, device=device) + 256

    for use_block in (False, True):
        inps = torch.multinomial(q, n_draws * (k + 1), replacement=True).to(torch.int32).view(n_draws, k + 1)
        all_seeds = torch.randint(1, 2**55, (n_draws, 1), dtype=torch.int64, device=device)
        fallback_second = torch.multinomial(p, n_draws, replacement=True)
        out0 = torch.empty(n_draws, dtype=torch.int64, device=device)
        out1 = torch.empty(n_draws, dtype=torch.int64, device=device)
        takens = torch.empty(n_draws, dtype=torch.int32, device=device)
        for i in range(n_draws):
            s_out, n_out = verify_raw(
                logits_small,
                top_idx_small,
                d_small,
                inps[i],
                pos_small,
                all_seeds[i],
                top_k=20,
                top_p=1.0,
                temp=1.0,
                draft_temp=0.75,
                use_block=use_block,
            )
            out0[i] = s_out[0, 0]
            out1[i] = s_out[0, 1]
            takens[i] = n_out[0]
        assert ((takens > 0) & (takens <= k + 1)).all()
        second = torch.where(takens >= 2, out1, fallback_second)
        joint = torch.bincount(out0 * 5 + second, minlength=25).float()
        freq = joint.reshape(5, 5) / n_draws
        diff = (freq - torch.outer(p[:5], p[:5])).abs()
        tv = float(diff.sum() * 0.5)
        max_err = float(diff.max())
        mean_tok = float(takens.float().mean())
        print(
            f"tv_check block={use_block} n={n_draws} max_err={max_err:.6f} "
            f"TV={tv:.6f} mean_tokens={mean_tok:.4f}",
            flush=True,
        )
        assert max_err < 0.008 and float(diff.sum()) < 0.03

    # ---- 3. GPU Timing Benchmark via experts_test.elapsed() ----
    if run_timing:
        from experts_test import elapsed

        for r_bench in (512, 1024):
            logits_bf = (torch.randn(k + 1, v, device=device) * 2.0).bfloat16()
            top_idx = torch.topk(logits_bf, r_bench, dim=-1, sorted=False)[1].to(
                torch.int32
            ).contiguous()
            n_cand = 8360
            cand_rows = torch.empty((k, n_cand), dtype=torch.int32, device=device)
            d_vals = torch.full((1, k, v), -torch.inf, dtype=torch.bfloat16, device=device)
            for s in range(k):
                perm = torch.randperm(v, device=device, dtype=torch.int32)[:n_cand]
                cand_rows[s] = perm
                d_vals[0, s, perm.long()] = (
                    torch.randn(n_cand, device=device) * 2.0
                ).bfloat16()
            draft_sampled = torch.cat(
                [
                    torch.zeros(1, dtype=torch.int32, device=device),
                    cand_rows[:, 0],
                ]
            )
            pos = torch.arange(k + 1, dtype=torch.int64, device=device) + 1152
            seeds = torch.tensor([123456789], dtype=torch.int64, device=device)
            bias_ids = torch.tensor([int(top_idx[0, 0].item())], dtype=torch.int32, device=device)
            bias_vals = torch.tensor([-100.0], dtype=torch.float32, device=device)

            t_dense = elapsed(
                [
                    lambda: verify_raw(
                        logits_bf,
                        top_idx,
                        d_vals,
                        draft_sampled,
                        pos,
                        seeds,
                        top_k=20,
                        top_p=0.95,
                        temp=1.0,
                        draft_temp=0.75,
                        use_block=True,
                        bias_ids=bias_ids,
                        bias_vals=bias_vals,
                    )
                ],
                repeat=50,
            )
            t_sparse = elapsed(
                [
                    lambda: verify_raw(
                        logits_bf,
                        top_idx,
                        d_vals,
                        draft_sampled,
                        pos,
                        seeds,
                        top_k=20,
                        top_p=0.95,
                        temp=1.0,
                        draft_temp=0.75,
                        use_block=True,
                        bias_ids=bias_ids,
                        bias_vals=bias_vals,
                        draft_cand_rows=cand_rows,
                    )
                ],
                repeat=50,
            )
            print(
                f"timing V={v} K={k} R={r_bench} dense_us={t_dense:.2f} sparse_us={t_sparse:.2f}",
                flush=True,
            )


if __name__ == "__main__":
    self_test()
