"""SM90 signed INT8 linear projections with group size 128 and FP32 scales."""

import ctypes as ct
import os
from pathlib import Path
import torch

_lib = None


def load():
    global _lib
    if _lib is None:
        _lib = ct.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/skinny.so"))
        _lib.skinny.argtypes = [ct.c_void_p] + [ct.c_int] * 4 + [ct.c_void_p]
    return _lib


def symmetric(w):
    z = w.float().unflatten(-1, (-1, 128))
    s = z.abs().amax(-1, keepdim=True).clamp_min_(1.0e-20) / 127
    return (z / s).round_().clamp_(-127, 127).to(torch.int8), s


class Weights:
    def __init__(self, w, update=False):
        n, k = w.shape
        assert n % 16 == 0 and k in (2048, 4096) and w.is_cuda
        q, s = symmetric(w)
        if update:
            w.copy_((q * s).reshape(n, k))
        # 16x32 MMA fragment, 16 bytes for each thread, register then byte.
        self.q = (
            q.view(n // 16, 2, 8, k // 128, 4, 2, 4, 4).permute(0, 3, 4, 2, 6, 5, 1, 7).contiguous()
        )
        self.s = s.squeeze(-1).view(n // 16, 16, k // 128).transpose(1, 2).contiguous()
        self.n = n
        self.k = k
        self.lib = load()

    def run(self, x, mode=1):
        t = x.shape[0]
        k = self.k
        n = self.n
        assert (
            x.is_cuda
            and x.shape == (t, k)
            and x.is_contiguous()
            and x.dtype == torch.bfloat16
            and 1 <= t <= 8
        )
        y = x.new_empty((t, n))
        ptrs = (
            x,
            self.q,
            self.s,
            x.new_empty((8 * k,), dtype=torch.int8),
            x.new_empty((8 * k // 128,), dtype=torch.float32),
            y,
            x.new_empty((4 * t * n,), dtype=torch.float32),
        )
        args = (ct.c_void_p * len(ptrs))(*(m.data_ptr() for m in ptrs))
        err = self.lib.skinny(torch.cuda.current_stream().cuda_stream, t, n, k, mode, ct.byref(args))
        if err:
            raise RuntimeError(f"Narrow GEMM error {err}")
        return y
