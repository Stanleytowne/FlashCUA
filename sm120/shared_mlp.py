"""BF16 single-SM120 shared expert. The routed expert path remains NVFP4."""

import os
import ctypes as C
from pathlib import Path
from functools import cache

import torch


@cache
def load():
    fn = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/shared.so")).shared_mlp
    fn.argtypes = [C.c_void_p] + [C.c_int] * 4 + [C.c_void_p] * 5
    return fn


@cache
def load_w8():
    fn = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/shared.so")).shared_mlp_w8
    fn.argtypes = [C.c_void_p] + [C.c_int] * 4 + [C.c_void_p] * 7
    return fn


def _quantize_w8_g64(w):
    z = w.float().reshape(*w.shape[:-1], -1, 64)
    scale = z.abs().amax(-1, keepdim=True).clamp_min_(1.0e-8) / 127.0
    q = (z / scale).round_().clamp_(-127, 127).char()
    return q, scale.squeeze(-1).contiguous()


class Shared:
    def __init__(self, gate_up, down, router=None):
        assert gate_up.shape == (1024, 2048) and down.shape == (2048, 512)
        assert gate_up.dtype == down.dtype == torch.bfloat16
        assert gate_up.device == down.device and gate_up.is_cuda
        self.a = (
            gate_up.reshape(2, 64, 8, 128, 2, 4, 2)
            .permute(1, 3, 2, 5, 4, 0, 6)
            .contiguous()
        )
        self.b = (
            down.reshape(128, 2, 8, 32, 2, 4, 2)
            .permute(0, 3, 2, 5, 4, 1, 6)
            .contiguous()
        )
        self.fn = load()
        if router is not None:
            assert router.shape == (257, 2048)
            assert router.device == self.a.device and router.dtype == self.a.dtype
            pad = torch.nn.functional.pad(router, (0, 0, 0, 15))
            tail = pad.view(17, 2, 8, 128, 2, 4, 2).permute(0, 3, 2, 5, 4, 1, 6)
            self.a = torch.cat((self.a, tail), dim=0).contiguous()
            self.joint_fn = C.CDLL(
                str(Path(os.environ["FC_HOME"]) / "bin/nvmoe.so")
            ).joint_route
            self.joint_fn.argtypes = [
                C.c_void_p,
                C.c_int,
                C.c_int,
                C.c_int,
                C.c_float,
            ] + [C.c_void_p] * 11

    def joint(self, bank, x, mode=0, first=16, second=8, check=False):
        t = len(x)
        assert self.a.size(0) == 81 and 1 <= t <= 8 and x.shape == (t, 2048)
        assert x.is_contiguous() and x.device == self.a.device == bank.w13.device
        assert x.dtype == self.a.dtype
        scratch = bank.scratch(x, fused=bool(mode & 512) and not check)
        ids = x.new_empty((t, 8), dtype=torch.int32)
        prob = x.new_empty((t, 8), dtype=torch.float32)
        gate, logits = x.new_empty((t, 1)), x.new_empty((t, 256))
        mid, shared = x.new_empty((t, 512)), torch.empty_like(x)
        rc = self.joint_fn(
            torch.cuda.current_stream().cuda_stream,
            t,
            first,
            second,
            bank.gs1,
            *(
                b.data_ptr()
                for b in (
                    x,
                    self.a,
                    self.b,
                    mid,
                    shared,
                    logits,
                    gate,
                    ids,
                    prob,
                    *scratch[:2],
                )
            ),
        )
        if rc:
            raise RuntimeError(f"joint_route failed with {rc}")
        routed = bank.invoke(x, ids, prob, mode, 6, scratch, check)
        if check:
            return routed, ids, prob, gate, logits, shared
        return routed, shared, gate

    def run(self, x, first=16, second=8, stage=0, scratch=None):
        assert x.shape[1:] == (2048,) and 1 <= len(x) <= 8
        assert x.is_contiguous() and x.device == self.a.device
        assert x.dtype == self.a.dtype
        if scratch is None:
            assert not stage
            scratch = (x.new_empty(len(x), 512), torch.empty_like(x))
        rc = self.fn(
            torch.cuda.current_stream().cuda_stream,
            len(x),
            first,
            second,
            stage,
            *(a.data_ptr() for a in (x, self.a, self.b, *scratch)),
        )
        if rc:
            raise RuntimeError(f"shared FFN failed with {rc}")
        return scratch[-1]


class SharedW8:
    """Group-64 symmetric W8A8 SM120 shared expert with FP32 weight scales."""

    def __init__(self, gate_up, down):
        assert gate_up.shape == (1024, 2048) and down.shape == (2048, 512)
        assert gate_up.dtype == down.dtype == torch.bfloat16
        assert gate_up.device == down.device and gate_up.is_cuda
        q1, s1 = _quantize_w8_g64(gate_up)
        q2, s2 = _quantize_w8_g64(down)
        # Paired gate (row_hi=0) and up (row_hi=1) for m16n8k32.row.col.s32.s8.s8.s32
        self.w1 = (
            q1.reshape(2, 64, 8, 64, 2, 4, 4)
            .permute(1, 3, 2, 5, 4, 0, 6)
            .contiguous()
        )
        self.s1 = s1.reshape(2, 64, 8, 32).permute(1, 3, 2, 0).contiguous()
        self.w2 = (
            q2.reshape(128, 2, 8, 16, 2, 4, 4)
            .permute(0, 3, 2, 5, 4, 1, 6)
            .contiguous()
        )
        self.s2 = s2.reshape(128, 2, 8, 8).permute(0, 3, 2, 1).contiguous()
        self.fn = load_w8()

    def run(self, x, first=16, second=8, stage=0, scratch=None):
        assert x.shape[1:] == (2048,) and 1 <= len(x) <= 8
        assert x.is_contiguous() and x.device == self.w1.device
        assert x.dtype == torch.bfloat16
        if scratch is None:
            assert not stage
            scratch = (x.new_empty(len(x), 512), torch.empty_like(x))
        rc = self.fn(
            torch.cuda.current_stream().cuda_stream,
            len(x),
            first,
            second,
            stage,
            *(a.data_ptr() for a in (x, self.w1, self.s1, self.w2, self.s2, *scratch)),
        )
        if rc:
            raise RuntimeError(f"shared W8 FFN failed with {rc}")
        return scratch[-1]
