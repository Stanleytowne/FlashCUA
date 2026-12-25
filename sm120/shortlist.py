"""Group-32 W4A8 and Group-16 NVFP4 vocabulary preselection. Always refine before sampling."""

import ctypes as C
from functools import cache
from pathlib import Path
import os

import torch
from moe import pack


@cache
def lib():
    dll = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/shortlist.so"))
    dll.shortlist.argtypes = [C.c_void_p] + [C.c_int] * 3 + [C.c_void_p] * 6
    dll.pack_fp4.argtypes = [C.c_void_p, C.c_int, C.c_float, C.c_void_p, C.c_void_p]
    dll.shortlist_fp4.argtypes = (
        [C.c_void_p] + [C.c_int] * 3 + [C.c_float] + [C.c_void_p] * 6
    )
    return dll


class Packed:
    def __init__(self, weight):
        n, k = weight.shape
        assert (n % 16, k) == (0, 2048)
        assert (
            weight.is_contiguous() and weight.is_cuda and weight.dtype == torch.bfloat16
        )
        self.n = n
        q, s = pack(weight[None], method="fit")
        # One warp owns a 16x32 group. Convert nibble pairs 4 apart into
        # 16-apart pairs before stacking the two 8-row fragments of each lane.
        q = q.view(n // 16, 2, 8, 64, 4, 4).permute(0, 3, 2, 4, 1, 5)
        lo = (q[:, :, :, 0] & 15) | (q[:, :, :, 2] << 4)
        hi = (q[:, :, :, 0] >> 4) | (q[:, :, :, 2] & 240)
        lo2 = (q[:, :, :, 1] & 15) | (q[:, :, :, 3] << 4)
        hi2 = (q[:, :, :, 1] >> 4) | (q[:, :, :, 3] & 240)
        self.w = torch.stack([lo, hi, lo2, hi2], dim=3).contiguous()
        self.s = s.view(n // 16, 2, 8, 64).permute(0, 3, 2, 1).contiguous()
        self.dll = lib()

    def run(self, x, mode=1):
        t = x.shape[0]
        assert x.is_contiguous() and x.device == self.w.device
        assert x.dtype == torch.bfloat16 and x.shape == (t, 2048) and 1 <= t <= 8
        xq = x.new_empty((8, 2048), dtype=torch.int8)
        xs = x.new_empty((64, 8), dtype=torch.float32)
        y = x.new_empty((t, self.n))
        args = (x, self.w, self.s, xq, xs, y)
        err = self.dll.shortlist(
            torch.cuda.current_stream().cuda_stream,
            t,
            self.n,
            mode,
            *(a.data_ptr() for a in args),
        )
        if err != 0:
            raise RuntimeError(f"Shortlist error {err}")
        return y


class PackedFP4:
    """Group-16 NVFP4 (e2m1 + ue4m3) LM head preselection using SM120 m16n8k64 MMA."""

    def __init__(self, weight):
        n, k = weight.shape
        assert (n % 16, k) == (0, 2048)
        assert (
            weight.is_contiguous() and weight.is_cuda and weight.dtype == torch.bfloat16
        )
        self.n = n
        self.dll = lib()
        w_amax = max(float(weight.abs().max().item()), 1e-8)
        self.gs_w = (256.0 * 6.0) / w_amax
        self.wtiles = torch.empty(
            (n // 16, k // 64, 576), dtype=torch.uint8, device=weight.device
        )
        err = self.dll.pack_fp4(
            torch.cuda.current_stream().cuda_stream,
            n,
            self.gs_w,
            weight.data_ptr(),
            self.wtiles.data_ptr(),
        )
        if err != 0:
            raise RuntimeError(f"NVFP4 shortlist pack error {err}")

    def run(self, x, mode=1):
        t = x.shape[0]
        assert x.is_contiguous() and x.device == self.wtiles.device
        assert x.dtype == torch.bfloat16 and x.shape == (t, 2048) and 1 <= t <= 8
        xq = x.new_empty((t, 1024), dtype=torch.uint8)
        xs = x.new_empty((t, 128), dtype=torch.uint8)
        alpha_x = x.new_empty((t,), dtype=torch.float32)
        y = x.new_empty((t, self.n))
        args = (x, self.wtiles, xq, xs, alpha_x, y)
        err = self.dll.shortlist_fp4(
            torch.cuda.current_stream().cuda_stream,
            t,
            self.n,
            mode,
            self.gs_w,
            *(a.data_ptr() for a in args),
        )
        if err != 0:
            raise RuntimeError(f"NVFP4 shortlist error {err}")
        return y
