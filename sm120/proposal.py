"""Experimental low-bandwidth proposal distribution for single-request MTP.

Search never touches the target's logits. Proposals are re-scored with BF16
(default) or optional L2-resident W8/W4 weights (FC_PROPOSAL_RERANK=w8|w4|bf16).
Standard/block verification uses the exact same proposal logits (including -inf
for unselected rows) as the draft sampler, so target distribution is unbiased.
"""

from functools import cache
import ctypes as C
from pathlib import Path
import os
import torch

_RERANK_MODES = {"bf16": 0, "w8": 1, "w4": 2}
_POOL_SLOTS = 16


@cache
def lib():
    dll = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/proposal.so"))
    dll.build.argtypes = [C.c_void_p, C.c_int, C.c_int] + 3 * [C.c_void_p]
    dll.build_bucketed.argtypes = [C.c_void_p] + [C.c_int] * 3 + [C.c_void_p] * 4
    dll.pack_rerank.argtypes = [C.c_void_p] + [C.c_int] * 3 + [C.c_void_p] * 6
    dll.project.argtypes = [C.c_void_p] + [C.c_int] * 7 + [C.c_void_p] * 8
    dll.project_fast.argtypes = [C.c_void_p] + [C.c_int] * 8 + [C.c_void_p] * 15
    return dll


class Proposal:
    def __init__(self, w, first=2048, zhcount=2048, group=64, levels=2, rerank=None):
        n, k = w.shape
        assert levels in (2, 4)
        self.levels = levels
        if rerank is None:
            rerank = os.getenv("FC_PROPOSAL_RERANK", "bf16").lower()
        if rerank not in _RERANK_MODES:
            raise ValueError(f"Unsupported FC_PROPOSAL_RERANK={rerank!r} (expected bf16|w8|w4)")
        self.rerank = rerank
        self.rerank_mode = _RERANK_MODES[rerank]
        assert (
            (n, k) == (248320, 2048)
            and w.dtype == torch.bfloat16
            and w.is_cuda
            and w.is_contiguous()
        )
        assert (
            0 <= first < 94208
            and 0 <= zhcount < 100000
            and group in (-1, 0, 32, 64, 128)
        )
        device = w.device
        self.w = w
        self._slots = _POOL_SLOTS
        self._slot = 0
        self._out_pool = torch.full(
            (self._slots, 1, n), -torch.inf, dtype=w.dtype, device=device
        )

        if group == -1:
            # Include the public RIL alphabet even with a tiny draft head.
            # Never build the vocabulary from evaluation labels or sessions.
            from tokenizers import Tokenizer

            home = Path(os.environ["FC_HOME"])
            tok = Tokenizer.from_file(str(home / "serving-new/tokenizer.json"))
            grammar = (home / "src/live/prompt.txt").read_text()
            subset = set(range(first)) | set(range(94208, 94208 + zhcount))
            subset |= set(range(n - 384, n)) | set(
                tok.encode(grammar, add_special_tokens=False).ids
            )
            for v in (
                "click",
                "right",
                "middle",
                "double",
                "triple",
                "move",
                "key",
                "type",
                "drag",
                "scroll",
                "noop",
                "done",
                "fail",
                "answer",
                "wait",
                "hold",
                "release",
            ):
                subset.update(
                    tok.encode("«" + v + "!0,0»", add_special_tokens=False).ids
                )
            assert max(subset) < n
            fixed_rows = torch.tensor(sorted(subset), device=device, dtype=torch.int32)
            self.fixed = fixed_rows.numel()
            self.spec = (n, 0, self.fixed - 384, 94208, 0, n - 384)
            self._rows_pool = fixed_rows.unsqueeze(0).expand(self._slots, -1).contiguous()
            self.rows = self._rows_pool[0]
            self.bits = self.bscale = self.scale = self.xq = self.scores = fixed_rows.new_empty(0)
            self._init_rerank(w, fixed_rows, need_all=False)
            return

        self.spec = (n, group, first, 94208, zhcount, n - 384)
        r = torch.arange(n, dtype=torch.int32, device=device)
        fixed_rows = torch.cat([r[:first], r[94208 : 94208 + zhcount], r[-384:]])
        self.fixed = fixed_rows.numel()
        dyn = n // group if group else 0
        self._rows_pool = torch.full(
            (self._slots, self.fixed + dyn), -1, dtype=torch.int32, device=device
        )
        self._rows_pool[:, : self.fixed] = fixed_rows
        self.rows = self._rows_pool[0]

        self.bits = torch.empty(
            (n if group else 0, 32 * levels), device=device, dtype=torch.int32
        )
        self.bscale = torch.empty(n if group else 0, device=device, dtype=torch.float32)
        self.scale = torch.empty(n, device=device, dtype=torch.float32)
        if group:
            err = lib().build_bucketed(
                torch.cuda.current_stream().cuda_stream,
                n,
                group,
                levels,
                w.data_ptr(),
                self.bits.data_ptr(),
                self.bscale.data_ptr(),
                self.scale.data_ptr(),
            )
            if err:
                raise RuntimeError(f"bucketed binary packing failed with {err}")
        self.xq = fixed_rows.new_empty(513)
        self.scores = torch.empty_like(self.scale)
        self._init_rerank(w, fixed_rows, need_all=bool(group))

    def _init_rerank(self, w, fixed_rows, need_all):
        n = w.shape[0]
        device = w.device
        empty = fixed_rows.new_empty(0)
        if self.rerank_mode == 0:
            self.w_fixed = self.ws_fixed = self.w_all = self.ws_all = empty
            self.xq_r = self.xs_r = self.xc_r = empty
            return
        if self.rerank_mode == 1:
            # Group-64 INT8: 2048 B/row + 32 half scales/row
            self.w_fixed = torch.empty((self.fixed, 2048), dtype=torch.int8, device=device)
            self.ws_fixed = torch.empty((self.fixed, 32), dtype=torch.float16, device=device)
            if need_all:
                self.w_all = torch.empty((n, 2048), dtype=torch.int8, device=device)
                self.ws_all = torch.empty((n, 32), dtype=torch.float16, device=device)
            else:
                self.w_all = self.ws_all = empty
            self.xq_r = torch.empty(2048, dtype=torch.int8, device=device)
            self.xs_r = torch.empty(32, dtype=torch.float32, device=device)
            self.xc_r = empty
        else:
            # Group-32 INT4: 1024 B/row + 64 half scales/row
            self.w_fixed = torch.empty((self.fixed, 1024), dtype=torch.uint8, device=device)
            self.ws_fixed = torch.empty((self.fixed, 64), dtype=torch.float16, device=device)
            if need_all:
                self.w_all = torch.empty((n, 1024), dtype=torch.uint8, device=device)
                self.ws_all = torch.empty((n, 64), dtype=torch.float16, device=device)
            else:
                self.w_all = self.ws_all = empty
            self.xq_r = torch.empty(2048, dtype=torch.int8, device=device)
            self.xs_r = torch.empty(64, dtype=torch.float32, device=device)
            self.xc_r = torch.empty(64, dtype=torch.int32, device=device)
        err = lib().pack_rerank(
            torch.cuda.current_stream().cuda_stream,
            n if need_all else 0,
            self.fixed,
            self.rerank_mode,
            w.data_ptr(),
            fixed_rows.data_ptr(),
            self.w_fixed.data_ptr(),
            self.ws_fixed.data_ptr(),
            self.w_all.data_ptr() if need_all else 0,
            self.ws_all.data_ptr() if need_all else 0,
        )
        if err:
            raise RuntimeError(f"proposal rerank packing failed with {err}")

    def run(self, x, slot=None):
        assert (
            x.shape == (1, 2048)
            and x.dtype == self.w.dtype
            and x.device == self.w.device
            and x.is_contiguous()
        )
        if slot is None:
            s = self._slot
            self._slot = (s + 1) % self._slots
        else:
            s = int(slot) % self._slots
        rows = self._rows_pool[s]
        logits = self._out_pool[s]
        self.rows = rows
        ptr = lambda t: t.data_ptr() if t.numel() else 0
        err = lib().project_fast(
            torch.cuda.current_stream().cuda_stream,
            *self.spec,
            self.levels,
            self.rerank_mode,
            x.data_ptr(),
            self.w.data_ptr(),
            ptr(self.w_fixed),
            ptr(self.ws_fixed),
            ptr(self.w_all),
            ptr(self.ws_all),
            ptr(self.bits),
            ptr(self.bscale),
            ptr(self.xq),
            ptr(self.xq_r),
            ptr(self.xs_r),
            ptr(self.xc_r),
            ptr(self.scores),
            rows.data_ptr(),
            logits.data_ptr(),
        )
        if err:
            raise RuntimeError(f"binary proposal failed with {err}")
        return logits


def install_proposal():
    from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMTP

    original = Qwen4ExpMTP.compute_logits
    group = int(os.environ["FC_PROPOSAL"])
    levels = int(os.getenv("FC_PROPOSAL_LEVELS", "2"))
    first = int(os.getenv("FC_PROPOSAL_EN", "2048"))
    zh = int(os.getenv("FC_PROPOSAL_ZH", "2048"))
    rerank = os.getenv("FC_PROPOSAL_RERANK", "bf16").lower()
    assert (
        os.getenv("VLLM_GREEDY_VERIFY", "0") == "0"
        and os.getenv("VLLM_DRAFT_VOCAB", "0") == "0"
    )

    def set_vocab(self, lm_head, quantization):
        processor = self.logits_processor
        if (
            processor.scale != 1
            or processor.soft_cap
            or processor.org_vocab_size != 248320
        ):
            raise ValueError("unexpected MTP logit transformation")
        self.pro_candidate = Proposal(
            lm_head.weight.data, first, zh, group, levels, rerank=rerank
        )
        print(
            "SM120: probability drafts",
            self.pro_candidate.spec,
            self.pro_candidate.rows.numel(),
            "candidates",
            levels,
            "levels",
            "rerank",
            rerank,
        )

    def compute(self, hidden_states, spec_step_idx=0):
        if hidden_states.shape == (1, 2048) and hasattr(self, "pro_candidate"):
            return self.pro_candidate.run(hidden_states.contiguous(), slot=spec_step_idx)
        return original(self, hidden_states, spec_step_idx)

    Qwen4ExpMTP.set_draft_vocabulary = set_vocab
    Qwen4ExpMTP.compute_logits = compute
