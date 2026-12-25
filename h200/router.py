"""Small-batch routing on the caller's current CUDA stream."""

import ctypes as ct
import os
from pathlib import Path
import torch

_lib = None


def route(x, w, r=8, logits=None):
    global _lib
    if _lib is None:
        _lib = ct.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/router.so"))
        _lib.route.argtypes = [ct.c_void_p, ct.c_int, ct.c_int] + [ct.c_void_p] * 6
    t = x.shape[0]
    assert x.is_cuda and x.dtype == torch.bfloat16 and x.shape == (t, 2048) and x.is_contiguous()
    if w is not None:
        assert (
            w.device == x.device and w.dtype == x.dtype and w.shape == (257, 2048) and w.is_contiguous()
        )
    else:
        assert r == 8 and logits is not None and logits.dtype == x.dtype and logits.shape == (t, 256)
        assert logits.device == x.device and logits.is_contiguous()
    if logits is None:
        logits = x.new_empty((t, 256))
    shared = x.new_empty((t, 1))
    ids = torch.empty(t, r, device=x.device, dtype=torch.int32)
    p = torch.empty(t, r, device=x.device, dtype=torch.float32)
    err = _lib.route(
        torch.cuda.current_stream().cuda_stream,
        t,
        r,
        x.data_ptr(),
        w.data_ptr() if w is not None else 0,
        logits.data_ptr(),
        shared.data_ptr(),
        ids.data_ptr(),
        p.data_ptr(),
    )
    if err:
        raise RuntimeError(f"routing kernel returned {err}")
    return ids, p, shared, logits
