"""Experimental SM120 narrow projections. Full-precision weights stay in memory."""

import ctypes as C
from functools import cache
import os
from pathlib import Path

import torch


@cache
def _lib():
    lib = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/compact.so"))
    lib.compact_linear.argtypes = [C.c_void_p] + [C.c_int] * 5 + [C.c_void_p] * 6
    lib.compact_linear_ex.argtypes = [C.c_void_p] + [C.c_int] * 7 + [C.c_void_p] * 6
    return lib


@cache
def kernel():
    return _lib().compact_linear


@cache
def kernel_ex():
    return _lib().compact_linear_ex


def quantize(w, bits):
    assert bits in {4, 6, 8}
    top = (1 << (bits - 1)) - 1
    z = w.float().reshape(*w.shape[:-1], -1, 64)
    scale = z.abs().amax(-1, keepdim=True).clamp_min_(1.0e-6) / top
    q = (z / scale).round_().clamp_(-top - 1, top)
    if bits != 8:
        # Least-squares scale for the current codes then one re-assignment.
        # No calibration dataset or recorded session is used.
        scale = (z * q).sum(-1, keepdim=True) / q.square().sum(
            -1, keepdim=True
        ).clamp_min_(1)
        q = (z / scale.clamp_min_(1.0e-8)).round_().clamp_(-top - 1, top)
    return q.char(), scale


class Narrow:
    def __init__(self, w, bits, fp32_scale=None):
        n, k = w.shape
        assert w.is_cuda and w.dtype == torch.bfloat16 and w.is_contiguous()
        assert k in (2048, 4096) and n % 16 == 0 and bits in (4, 6, 8)
        if fp32_scale is None:
            fp32_scale = os.getenv("FC_LINEAR_FP32") == "1"
        self.n, self.k, self.bits = n, k, bits
        self.fp32_scale = bool(fp32_scale)
        codes, scale = quantize(w, bits)
        s = scale.float() if self.fp32_scale else scale.half()
        self.scale = s.view(n // 16, 2, 8, k // 64).permute(0, 3, 2, 1).contiguous()
        codes = codes.view(n // 16, 2, 8, k // 32, 2, 4, 4).permute(0, 3, 2, 5, 4, 1, 6)
        if bits == 8:
            self.w = codes.contiguous()
        else:
            v = codes.reshape(-1, 32, 4, 4).byte() + (1 << (bits - 1))
            low = (v[:, :, :2] & 15) | (v[:, :, 2:] << 4)
            self.w = low.contiguous()
            if bits == 6:
                hi = v >> 4
                high = (
                    hi[:, :, 0]
                    | (hi[:, :, 1] << 2)
                    | (hi[:, :, 2] << 4)
                    | (hi[:, :, 3] << 6)
                )
                self.w = torch.cat(
                    (low.reshape(-1, 256), high.reshape(-1, 128)), dim=-1
                ).contiguous()
        assert self.w.numel() * 8 == n * k * bits
        self.fn = kernel()
        self.fn_ex = kernel_ex()

    def run(self, x, warps, split_k=None, out=None, scratch=None):
        n, k = self.n, self.k
        t = len(x)
        assert 1 <= t <= 8 and x.shape == (t, k) and x.is_contiguous()
        assert (
            x.device == self.w.device
            and x.dtype == torch.bfloat16
            and warps in (4, 8, 16)
        )
        if split_k is None:
            env_sk = int(os.getenv("FC_COMPACT_SPLIT", "1"))
            if k == 4096 and env_sk in (1, 2, 4) and (k // 64) % (env_sk * warps) == 0:
                split_k = env_sk
            else:
                split_k = 1
        assert split_k in (1, 2, 4) and (k // 64) % (split_k * warps) == 0
        if out is None:
            y = x.new_empty((t, n))
        else:
            assert (
                out.shape == (t, n)
                and out.dtype == torch.bfloat16
                and out.device == self.w.device
                and out.is_contiguous()
            )
            y = out
        if scratch is None:
            q = x.new_empty((8, k), dtype=torch.int8)
            s = x.new_empty((k // 64, 8), dtype=torch.float32)
        else:
            q, s = scratch
        rc = self.fn_ex(
            torch.cuda.current_stream().cuda_stream,
            t,
            n,
            k,
            self.bits,
            warps,
            split_k,
            1 if self.fp32_scale else 0,
            *(v.data_ptr() for v in (x, self.w, self.scale, q, s, y)),
        )
        if rc:
            raise RuntimeError(f"compact_linear_ex returned {rc}")
        return y

    def run_chunked(self, x, warps=8, split_k=1, max_m=32):
        """Run on 2D (t, K) or 3D (t, S, K) inputs, splitting M > 8 into chunks of 8."""
        if x.ndim == 2 and 1 <= x.shape[0] <= 8:
            return self.run(x.contiguous(), warps, split_k=split_k)
        orig_shape = x.shape
        x2d = x.reshape(-1, self.k).contiguous()
        m = x2d.shape[0]
        assert 1 <= m <= max_m
        if m <= 8:
            return self.run(x2d, warps, split_k=split_k).reshape(
                *orig_shape[:-1], self.n
            )
        out = x2d.new_empty((m, self.n))
        q = x2d.new_empty((8, self.k), dtype=torch.int8)
        s = x2d.new_empty((self.k // 64, 8), dtype=torch.float32)
        for i in range(0, m, 8):
            j = min(i + 8, m)
            self.run(
                x2d[i:j], warps, split_k=split_k, out=out[i:j], scratch=(q, s)
            )
        return out.reshape(*orig_shape[:-1], self.n)


def _parse_bits(val):
    if val is None:
        return None
    if isinstance(val, int):
        assert val in (4, 6, 8), f"Unsupported compact bitwidth {val!r}"
        return val
    s = str(val).strip().lower()
    if not s or s in ("0", "off", "false", "none"):
        return None
    if s in ("w4", "4"):
        return 4
    if s in ("w6", "6"):
        return 6
    if s in ("w8", "8"):
        return 8
    raise ValueError(f"Unsupported compact bitwidth {val!r} (expected w4|w6|w8)")


def _is_mtp_layer(layer):
    if getattr(layer, "_fc_is_mtp", False):
        return True
    prefix = getattr(layer, "prefix", "") or ""
    return prefix.startswith("mtp.") or ".mtp." in prefix


def _is_mtp_fc_layer(layer):
    if getattr(layer, "_fc_mtp_fc", False):
        return True
    if not _is_mtp_layer(layer):
        return False
    w = getattr(layer, "weight", None)
    return isinstance(w, torch.Tensor) and tuple(w.shape) == (2048, 2048)


_mtp_tagger_state = {"installed": False, "fc_bits": None, "fp32_scale": False}
_mtp_fc_installed = False


def _install_mtp_tagger(fc_bits=None, fp32_scale=False):
    """Tag all submodules inside Qwen4ExpMTP on first eager forward."""
    if fc_bits is not None:
        _mtp_tagger_state["fc_bits"] = fc_bits
        _mtp_tagger_state["fp32_scale"] = bool(fp32_scale)
    if _mtp_tagger_state["installed"]:
        return
    try:
        from vllm.models.qwen4_exp.nvidia.mtp import Qwen4ExpMTP
    except ImportError:
        return

    orig_forward = Qwen4ExpMTP.forward
    _mtp_tagger_state["installed"] = True

    def _wrap_plain_linear(mod, bits, fp32):
        orig_lin = mod.forward
        seen = [False]

        def fwd(x):
            if (
                x.dtype == torch.bfloat16
                and x.ndim >= 2
                and x.shape[-1] == 2048
                and 1 <= (x.numel() // 2048) <= 32
            ):
                if not hasattr(mod, "fc_compact"):
                    if torch.cuda.is_current_stream_capturing():
                        raise RuntimeError("missing eager MTP fc compact warmup")
                    mod.fc_compact = Narrow(
                        mod.weight.data.contiguous(), bits, fp32_scale=fp32
                    )
                    if not seen[0]:
                        seen[0] = True
                        print(
                            "SM120: compact MTP fc",
                            bits,
                            tuple(mod.weight.shape),
                            "plain_linear",
                        )
                return mod.fc_compact.run_chunked(x, warps=8, split_k=1, max_m=32)
            return orig_lin(x)

        mod.forward = fwd
        mod._fc_wrapped_linear = True

    def forward(self, *args, **kwargs):
        if not getattr(self, "_fc_mtp_tagged", False):
            fb = _mtp_tagger_state["fc_bits"]
            fp32 = _mtp_tagger_state["fp32_scale"]
            for _, mod in self.named_modules():
                mod._fc_is_mtp = True
                w = getattr(mod, "weight", None)
                if isinstance(w, torch.Tensor) and tuple(w.shape) == (2048, 2048):
                    mod._fc_mtp_fc = True
                    if (
                        fb is not None
                        and isinstance(mod, torch.nn.Linear)
                        and not hasattr(mod, "quant_method")
                        and mod.bias is None
                        and not getattr(mod, "_fc_wrapped_linear", False)
                        and w.is_cuda
                        and w.dtype == torch.bfloat16
                    ):
                        _wrap_plain_linear(mod, fb, fp32)
            self._fc_mtp_tagged = True
        return orig_forward(self, *args, **kwargs)

    Qwen4ExpMTP.forward = forward


def _try_mtp_fc(layer, x, bias, fc_bits, fp32_scale, seen):
    if (
        bias is not None
        or x.dtype != torch.bfloat16
        or x.ndim < 2
        or x.shape[-1] != 2048
        or not _is_mtp_fc_layer(layer)
    ):
        return None
    m = x.numel() // 2048
    if not 1 <= m <= 32:
        return None
    if not hasattr(layer, "fc_compact"):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("missing eager MTP fc compact warmup")
        w = layer.weight.data
        if not w.is_cuda or w.dtype != torch.bfloat16:
            return None
        layer.fc_compact = Narrow(w.contiguous(), fc_bits, fp32_scale=fp32_scale)
        tag = getattr(layer, "prefix", "") or "mtp.fc"
        if tag not in seen:
            seen.add(tag)
            print(
                "SM120: compact MTP fc",
                fc_bits,
                tuple(w.shape),
                tag,
                "fp32_scale" if fp32_scale else "fp16_scale",
            )
    return layer.fc_compact.run_chunked(x, warps=8, split_k=1, max_m=32)


def install_mtp_fc(bits=None, fp32_scale=None):
    """Quantize MTP-only (2048, 2048) fc_embedding and fc_hidden projections."""
    global _mtp_fc_installed
    fc_bits = _parse_bits(bits) if bits is not None else _parse_bits(os.getenv("FC_MTP_FC"))
    if fc_bits is None or _mtp_fc_installed:
        return
    if fp32_scale is None:
        fp32_scale = os.getenv("FC_LINEAR_FP32") == "1"
    fp32_scale = bool(fp32_scale)
    _mtp_fc_installed = True
    _install_mtp_tagger(fc_bits=fc_bits, fp32_scale=fp32_scale)

    seen = set()
    from vllm.model_executor.layers.linear import UnquantizedLinearMethod

    old_unquant = UnquantizedLinearMethod.apply

    def apply_unquant(self, layer, x, bias=None):
        y = _try_mtp_fc(layer, x, bias, fc_bits, fp32_scale, seen)
        if y is not None:
            return y
        return old_unquant(self, layer, x, bias)

    UnquantizedLinearMethod.apply = apply_unquant

    try:
        from vllm.models.qwen4_exp.nvidia.low_latency_gemm import (
            _Qwen4ExpLowLatencyApply,
        )
    except ImportError:
        return

    old_ll = _Qwen4ExpLowLatencyApply.apply

    def apply_ll(self, layer, x, bias=None):
        y = _try_mtp_fc(layer, x, bias, fc_bits, fp32_scale, seen)
        if y is not None:
            return y
        return old_ll(self, layer, x, bias)

    _Qwen4ExpLowLatencyApply.apply = apply_ll


def install(bits):
    from vllm.models.qwen4_exp.nvidia.low_latency_gemm import _Qwen4ExpLowLatencyApply

    old = _Qwen4ExpLowLatencyApply.apply
    split_4k = int(os.getenv("FC_COMPACT_SPLIT", "1"))
    assert split_4k in (1, 2, 4)
    nw_4k = {1: 16, 2: 8, 4: 4}[split_4k]
    fp32_scale = os.getenv("FC_LINEAR_FP32") == "1"
    mtp_linear_bits = _parse_bits(os.getenv("FC_MTP_LINEAR"))
    if mtp_linear_bits is not None:
        _install_mtp_tagger()
    shapes = {
        (12288, 2048): (8, 1),
        (9856, 2048): (8, 1),
        (2048, 4096): (nw_4k, split_4k),
    }
    seen = set()

    def apply(self, layer, x, bias=None):
        key = tuple(layer.weight.shape)
        if key in shapes and bias is None and x.ndim == 2 and 1 <= len(x) <= 8:
            if not hasattr(layer, "fc_compact"):
                if torch.cuda.is_current_stream_capturing():
                    raise RuntimeError("missing eager compact projection warmup")
                is_mtp = _is_mtp_layer(layer)
                layer_bits = (
                    mtp_linear_bits
                    if (mtp_linear_bits is not None and is_mtp)
                    else bits
                )
                layer.fc_compact = Narrow(
                    layer.weight.data, layer_bits, fp32_scale=fp32_scale
                )
                seen_key = (is_mtp, layer_bits, key)
                if seen_key not in seen:
                    seen.add(seen_key)
                    print(
                        "SM120: compact decode" + (" MTP" if is_mtp else ""),
                        layer_bits,
                        key,
                        "nw/split",
                        shapes[key],
                        "fp32_scale" if fp32_scale else "fp16_scale",
                    )
            nw, sk = shapes[key]
            return layer.fc_compact.run(x.contiguous(), nw, split_k=sk)
        return old(self, layer, x, bias)

    _Qwen4ExpLowLatencyApply.apply = apply

    if os.getenv("FC_MTP_FC"):
        install_mtp_fc(fp32_scale=fp32_scale)
