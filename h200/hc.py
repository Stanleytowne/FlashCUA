"""Opt-in, cooperative Hopper kernel for the four 2048-dim residual streams."""

import ctypes as ct
import os
from pathlib import Path
import torch

_lib = None


def hyper(x, block, inj, shared, gate, norm, down, up, mode=0, eps=1e-6, xn=None):
    global _lib
    if _lib is None:
        _lib = ct.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/hc.so"))
        _lib.run_hc.argtypes = [ct.c_void_p] + [ct.c_int] * 4 + [ct.c_float, ct.c_void_p]
    t = x.shape[0]
    assert x.is_cuda and x.shape == (t, 8192) and 1 <= t <= 5
    assert norm.numel() in (2048, 8192) and down.shape[1] == 8192 and down.shape[0] >= 260
    assert up.shape == (8192, 256)
    assert block is None or block.shape == (t, 2048)
    assert shared is None or (shared.shape == (t, 2048) and gate.shape == (t, 1))
    assert inj is None or (inj.shape == (t, 4) and inj.stride(1) == 1)
    assert (xn is not None) == (mode >= 2)
    res = x.new_empty(x.shape) if block is not None and mode < 2 else x
    if xn is None:
        xn = x.new_empty(x.shape)
    out = x.new_empty((t, 2048))
    new_i = x.new_empty((t, 4))
    low = x.new_empty((t, 256))
    ptrs = (x, block, inj, shared, gate, norm, down, up, res, xn, low, out, new_i)
    for buf in ptrs:
        if buf is not None:
            assert buf.device == x.device and buf.dtype == torch.bfloat16
            assert buf is inj or (buf.is_contiguous() and buf.data_ptr() % 16 == 0)
    a = (ct.c_void_p * len(ptrs))(*(p.data_ptr() if p is not None else 0 for p in ptrs))
    rc = _lib.run_hc(
        torch.cuda.current_stream().cuda_stream,
        t,
        mode,
        norm.numel(),
        inj.stride(0) if inj is not None else 0,
        eps,
        ct.byref(a),
    )
    if rc:
        raise RuntimeError(f"cooperative HyperConnection returned {rc}")
    return res, out, new_i


def _mma_tiles(w):
    n, k = w.shape
    # Per-lane registers of A for m16n8k16, 16 bytes per lane.
    return w.reshape(n // 16, 2, 8, k // 16, 2, 4, 2).permute(0, 3, 2, 5, 4, 1, 6).contiguous()


class Cluster:
    def __init__(self, down, up):
        assert down.shape == (272, 8192) and up.shape == (8192, 256)
        assert down.dtype == up.dtype == torch.bfloat16 and down.is_cuda and up.device == down.device
        self.dw = _mma_tiles(down)
        rows = up.view(4, 256, 8, 256).transpose(0, 1).reshape(8192, 256)
        self.uw = _mma_tiles(rows)
        self.lib = ct.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/hcmma.so"))
        self.lib.hcmma.argtypes = [ct.c_void_p, ct.c_int, ct.c_int] + [ct.c_void_p] * 6

    def run(self, xn, mode=2):
        t = xn.shape[0]
        assert xn.device == self.dw.device and xn.dtype == torch.bfloat16 and xn.is_contiguous()
        assert xn.shape == (t, 8192) and 1 <= t <= 8
        low = xn.new_empty((t, 256))
        inj = xn.new_empty((t, 4))
        out = xn.new_empty((t, 2048))
        ptrs = [v.data_ptr() for v in (self.dw, self.uw, xn, low, inj, out)]
        rc = self.lib.hcmma(torch.cuda.current_stream().cuda_stream, t, mode, *ptrs)
        if rc:
            raise RuntimeError(f"Hopper cluster returned {rc}")
        return out, inj, low
