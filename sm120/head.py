"""Optional mixed-precision full-vocabulary projection, with BF16 refinement.

This is a target-side approximation. Keep full BF16 as the control. Never mask
rows in this layer. The sampling, temperature, penalties and rejection remain
the engine's. Diagnostic comparisons add work and must not be timed.
"""

from functools import cache
import ctypes as C
import os
from pathlib import Path

import torch
from skinny import Weights


@cache
def lib():
    dll = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/head.so"))
    dll.refine.argtypes = [C.c_void_p] + [C.c_int] * 3 + [C.c_void_p] * 4
    return dll


def metrics(y, ref, valid=None):
    a, i = torch.topk(y, 20, dim=-1)
    b, j = torch.topk(ref, 20, dim=-1)
    same = (i[..., None] == j[:, None, :]).float()
    p, q = a.float().softmax(-1), b.float().softmax(-1)
    overlap = (torch.minimum(p[..., None], q[:, None, :]) * same).sum((1, 2))
    values = torch.stack(
        (
            torch.ones_like(overlap),
            (i[:, 0] == j[:, 0]).float(),
            same.sum((1, 2)) / 20,
            (1 - overlap).clamp(min=0.0),
        ),
        1,
    )
    if valid is not None:
        values = torch.where(valid[:, None], values, 0)
    return values.sum(0)


_LAST_TOPK = None


def consume_last_topk(logits):
    """Return and clear cached top-R candidate indices if they match `logits`."""
    global _LAST_TOPK
    entry = _LAST_TOPK
    _LAST_TOPK = None
    if entry is None:
        return None
    ptr, shape, idx = entry
    if (
        logits.data_ptr() == ptr
        and logits.shape[0] == shape[0]
        and logits.shape[1] <= shape[1]
        and idx.device == logits.device
    ):
        return idx
    return None


class Refined:
    def __init__(self, w, mode=0, rows=256, flash=False, bits=8):
        assert (
            w.is_contiguous()
            and w.shape == (248320, 2048)
            and w.dtype == torch.bfloat16
        )
        if bits in ("fp4", 5):
            from shortlist import PackedFP4

            self.weights = PackedFP4(w)
        elif bits == 4:
            from shortlist import Packed

            self.weights = Packed(w)
        elif bits == 8:
            self.weights = Weights(w)
        else:
            raise ValueError(bits)
        self.w = w
        self.dll = lib()
        self.mode, self.rows, self.flash = mode, rows, flash

    def __call__(self, x):
        y = self.weights.run(x, self.mode)
        if self.rows:
            if self.flash:
                from flashinfer.topk import top_k

                idx = top_k(y, self.rows, sorted=False)[1].contiguous()
            else:
                idx = torch.topk(y, self.rows, sorted=False)[1].contiguous()
            assert idx.dtype in (torch.int64, torch.int32) and idx.shape == (
                x.size(0),
                self.rows,
            )
            err = self.dll.refine(
                torch.cuda.current_stream().cuda_stream,
                x.size(0),
                self.rows,
                idx.element_size(),
                x.data_ptr(),
                self.w.data_ptr(),
                idx.data_ptr(),
                y.data_ptr(),
            )
            if err:
                raise RuntimeError(f"Refinement failed with {err}")
            global _LAST_TOPK
            _LAST_TOPK = (y.data_ptr(), tuple(y.shape), idx)
        return y


_stats = None


@torch.inference_mode()
def quality(report=True):
    if _stats is not None:
        n, top1, recall, tv, invalid = _stats.cpu().tolist()
        if invalid and report:
            print("SM120 output quality: nonfinite rows", int(invalid), flush=True)
        if n and report:
            print(
                "SM120 output quality: rows, top1, top20 set recall, top20 TV",
                int(n),
                top1 / n,
                recall / n,
                tv / n,
                flush=True,
            )
        _stats.zero_()


def install_head():
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import _Qwen4ExpLowLatencyApply

    global _stats
    rows = int(os.getenv("FC_HEAD_ROWS", "256"))
    flash = os.getenv("FC_HEAD_TOPK") == "fi"
    check = os.getenv("FC_HEAD_CHECK") == "1"
    mode = int(os.getenv("FC_HEAD_MODE", "0"))
    head_env = os.getenv("FC_HEAD", "")
    if head_env == "fp4r" or (head_env == "s4r" and os.getenv("FC_HEAD_FP4") == "1"):
        bits = "fp4"
        label = "NVFP4"
    elif head_env == "s4r":
        bits = 4
        label = "INT4"
    else:
        bits = 8
        label = "INT8"
    if not 1 <= rows <= 4096:
        raise ValueError("Refinement must be enabled")
    old = _Qwen4ExpLowLatencyApply.apply

    def apply(self, layer, x, bias=None):
        global _stats, _LAST_TOPK
        if (
            bias is not None
            or layer.weight.shape != (248320, 2048)
            or x.ndim != 2
            or not 1 <= x.shape[0] <= 8
        ):
            _LAST_TOPK = None
            return old(self, layer, x, bias)
        if not hasattr(layer, "fc_output"):
            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError("missing eager projection warmup")
            print(
                f"SM120: {label} full output plus BF16 refinement",
                rows,
                flash,
                mode,
                check,
            )
            layer.fc_output = Refined(layer.weight.data, mode, rows, flash, bits)
            if check:
                _stats = torch.zeros(5, device=x.device)
        y = layer.fc_output(x.contiguous())
        if check:
            ref = old(self, layer, x, bias)
            ok = torch.isfinite(y).all(1) & torch.isfinite(ref).all(1)
            # CUDA graph capture executes on dummy inputs. Keep those rows
            # separate, then reset counters before real requests.
            _stats[:4].add_(metrics(y, ref, ok))
            _stats[4].add_((~ok).float().sum())
        return y

    _Qwen4ExpLowLatencyApply.apply = apply
