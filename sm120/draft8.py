"""W8A8 SM120 Tensor Core (m16n8k32) proposal-only TP=1 expert bank.

Uses grouped MMA for t>1 (MTP step 0) and fused epilogues for t=1..8.
Use standard/block verifier rejection.
"""

import ctypes as C
from types import SimpleNamespace
from pathlib import Path
import os

import torch

from moe import Bank


def pack(w, paired=False):
    """Quantize BF16 [E, N, K] weights to group-32 INT8 in m16n8k32 MMA layout."""
    assert w.is_cuda and w.dtype == torch.bfloat16
    e, n, k = w.shape
    assert n % 16 == 0 and k % 32 == 0
    vals = w.float().reshape(e, n, k // 32, 32)
    scale = vals.abs().amax(-1).clamp_min_(1e-8) / 127
    codes = (vals / scale[..., None]).round_().clamp_(-127, 127).char()
    scale_h = scale.half()
    if paired:
        # Pair gate row (tile*8 + gID) with matching up row (N/2 + tile*8 + gID)
        # into one 16-row MMA tile for fused SiLU*mul epilogue.
        data = (
            codes.view(e, 2, n // 16, 8, k // 32, 2, 4, 4)
            .permute(0, 2, 4, 3, 6, 5, 1, 7)
            .contiguous()
        )
        sc = (
            scale_h.view(e, 2, n // 16, 8, k // 32)
            .permute(0, 2, 4, 3, 1)
            .contiguous()
        )
    else:
        data = (
            codes.view(e, n // 16, 2, 8, k // 32, 2, 4, 4)
            .permute(0, 1, 4, 3, 6, 5, 2, 7)
            .contiguous()
        )
        sc = (
            scale_h.view(e, n // 16, 2, 8, k // 32)
            .permute(0, 1, 4, 3, 2)
            .contiguous()
        )
    return data, sc


class DraftBank(Bank):
    def __init__(self, gu, down):
        assert gu.shape == (256, 1024, 2048) and down.shape == (256, 2048, 512)
        self.mw1, self.ms1 = pack(gu, paired=True)
        self.mw2, self.ms2 = pack(down, paired=False)
        self.r = 8
        fn = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/draft8.so")).draft8
        fn.argtypes = [C.c_void_p] + [C.c_int] * 4 + [C.c_void_p]
        self.lib = SimpleNamespace(moe=fn)

    # Lazy un-permuted views for reference tests (draft8_test.py) without duplicating VRAM.
    @property
    def w1(self):
        return (
            self.mw1.permute(0, 6, 1, 3, 2, 5, 4, 7)
            .reshape(256, 1024, 64, 4, 2, 4)
            .transpose(-2, -3)
            .contiguous()
        )

    @property
    def s1(self):
        return self.ms1.permute(0, 4, 1, 3, 2).reshape(256, 1024, 64).contiguous()

    @property
    def w2(self):
        return (
            self.mw2.permute(0, 1, 6, 3, 2, 5, 4, 7)
            .reshape(256, 2048, 16, 4, 2, 4)
            .transpose(-2, -3)
            .contiguous()
        )

    @property
    def s2(self):
        return self.ms2.permute(0, 1, 4, 3, 2).reshape(256, 2048, 16).contiguous()

    def run(self, x, ids, p, mode=1, mask=31):
        t = x.shape[0]
        r = self.r
        tr = t * r
        assert (
            x.dtype == torch.bfloat16
            and x.shape == (t, 2048)
            and x.is_contiguous()
            and x.is_cuda
        )
        assert (
            ids.dtype == torch.int32
            and p.dtype == torch.float32
            and ids.shape == p.shape == (t, r)
        )
        assert ids.is_contiguous() and p.is_contiguous() and ids.is_cuda and p.is_cuda
        tmp = lambda sz, dt: torch.empty(sz, dtype=dt, device=x.device)
        out = torch.empty_like(x)
        in_q = tmp(2048 if t == 1 else 8 * 2048, torch.int8)
        in_s = tmp(64 if t == 1 else 64 * 8, torch.float32)
        mid_q = tmp(tr * 512, torch.int8)
        mid_s = tmp(tr * 16, torch.float32)
        # Reused as mid_f (t=1, mode=2) or Job[tr] (t>1); max size = tr * 512 floats.
        aux = tmp(tr * 512 if t == 1 else tr * 4, torch.float32)
        tmp2 = tmp(tr * 2048 if t > 1 else 0, torch.float32)
        ptrs = (
            x,
            ids,
            p,
            self.mw1,
            self.mw2,
            self.ms1,
            self.ms2,
            in_q,
            mid_q,
            in_s,
            mid_s,
            aux,
            tmp2,
            out,
        )
        args = (C.c_void_p * len(ptrs))(*(a.data_ptr() if a.numel() else 0 for a in ptrs))
        err = self.lib.moe(
            torch.cuda.current_stream().cuda_stream, t, r, mask, mode, C.byref(args)
        )
        if err:
            raise RuntimeError(f"Draft8 MoE kernel returned {err}")
        return out
