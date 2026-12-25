"""Single-request W4A8 expert bank. No fallback to another GPU or external extensions."""

import ctypes as ct
import os
from pathlib import Path
import torch

_lib = None


def lib():
    global _lib
    if _lib is None:
        _lib = ct.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/moe.so"))
        _lib.moe.argtypes = [ct.c_void_p, ct.c_int, ct.c_int, ct.c_int, ct.c_int, ct.c_void_p]
    return _lib


_fit = None


def fit(w, q, s, update=False):
    global _fit
    if _fit is None:
        _fit = ct.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/fit.so"))
        _fit.fit.argtypes = [ct.c_void_p] * 4 + [ct.c_longlong, ct.c_int]
    assert w.is_contiguous() and w.is_cuda and w.dtype == torch.bfloat16
    err = _fit.fit(
        torch.cuda.current_stream().cuda_stream,
        w.data_ptr(),
        q.data_ptr(),
        s.data_ptr(),
        s.numel(),
        int(update),
    )
    if err:
        raise RuntimeError(f"Weight fit returned {err}")


def pack(w, update=False, method=None):
    """Per 32, default [-7,7] or fitted [-8,7]. Bias 8 permits DP4A over nibbles."""
    e, n, k = w.shape
    assert k % 32 == 0
    q = torch.empty((e, n, k // 2), dtype=torch.uint8, device=w.device)
    s = torch.empty((e, n, k // 32), dtype=torch.float16, device=w.device)
    method = method or os.getenv("FC_SCALE", "max")
    if method == "fit":
        fit(w, q, s, update)
        return q, s
    if method != "max":
        raise ValueError("Bad FC_SCALE")
    for i in range(0, e, 8):
        z = w[i : i + 8].float().reshape(-1, n, k // 32, 32)
        scale = (z.abs().amax(-1) / 7).clamp_min_(1e-7).half()
        ints = (z / scale.unsqueeze(-1)).round_().clamp_(-7, 7)
        if update:
            w[i : i + 8].copy_((ints * scale.unsqueeze(-1)).reshape(-1, n, k))
        x = (ints + 8).byte().reshape(-1, n, k // 8, 2, 4)
        q[i : i + 8].copy_((x[:, :, :, 0] | (x[:, :, :, 1] << 4)).flatten(-2))
        s[i : i + 8].copy_(scale)
    return q, s


def unpack(q, s):
    w = torch.stack([q & 15, q >> 4], dim=-1).reshape(*q.shape[:2], -1, 4, 2)
    return ((w.transpose(-1, -2).reshape(*s.shape, 32).float() - 8) * s.unsqueeze(-1)).flatten(-2)


def fake_q(x):
    a = x.float().unflatten(-1, (-1, 32))
    m = a.abs().amax(-1, keepdim=True).clamp_min(1e-20)
    return ((a * 127 / m).round() * (m / 127)).flatten(-2)


class Bank:
    def __init__(self, gu, down, r=8, update=False):
        assert gu.shape[1:] == (1024, 2048) and down.shape[1:] == (2048, 512) and r in (8, 9)
        self.w1, self.s1 = pack(gu, update)
        self.w2, self.s2 = pack(down, update)
        self.r = r
        self.lib = lib()

    def run(self, x, ids, p, mode=1, mask=31):
        t = x.shape[0]
        r = self.r
        tr = t * r
        assert x.dtype == torch.bfloat16 and x.shape == (t, 2048) and x.is_contiguous() and x.is_cuda
        assert ids.dtype == torch.int32 and p.dtype == torch.float32 and ids.shape == p.shape == (t, r)
        assert ids.is_contiguous() and p.is_contiguous() and ids.is_cuda and p.is_cuda
        tmp = lambda sz, dt: torch.empty(sz, dtype=dt, device=x.device)
        out = torch.empty_like(x)
        ptrs = (
            x,
            ids,
            p,
            self.w1,
            self.w2,
            self.s1,
            self.s2,
            tmp(t * 2048, torch.int8),
            tmp(tr * 512, torch.int8),
            tmp(t * 64 * 2, torch.int32),
            tmp(tr * 16 * 2, torch.int32),
            tmp(tr * 1024, torch.float32),
            tmp(tr * 2048, torch.float32),
            out,
        )
        args = (ct.c_void_p * len(ptrs))(*(a.data_ptr() for a in ptrs))
        err = self.lib.moe(torch.cuda.current_stream().cuda_stream, t, r, mask, mode, ct.byref(args))
        if err:
            raise RuntimeError(f"MoE kernel returned {err}")
        return out
