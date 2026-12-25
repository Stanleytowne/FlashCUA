"""SM120 NVFP4 inference for the original RadixArk routed experts.

The prefill path retains its own weights. Only the nibble layout changes for
decode. The FP8 per-block scales and FP32 tensor scales are kept intact.
"""

import ctypes as C
from functools import cache
import os
from pathlib import Path
import torch


@cache
def lib():
    dll = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/nvmoe.so"))
    dll.pack.argtypes = [C.c_void_p] * 4 + [C.c_int] * 2
    dll.run.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_int, C.c_float, C.c_float] + [
        C.c_void_p
    ] * 14
    dll.grouped.argtypes = dll.run.argtypes + [C.c_void_p]
    dll.fused_route.argtypes = [C.c_void_p, C.c_int, C.c_int, C.c_float] + [
        C.c_void_p
    ] * 8
    return dll


def pack(w, s, up):
    n, k = (1024, 2048) if up else (2048, 512)
    e = len(w)
    assert (
        w.is_cuda and s.device == w.device and w.element_size() == s.element_size() == 1
    )
    assert w.shape == (e, n, k // 2) and s.shape == (e, n, k // 16)
    w, s = w.contiguous(), s.contiguous()
    p = torch.empty((e, n // 16, k // 64, 576), dtype=torch.uint8, device=w.device)
    err = lib().pack(
        torch.cuda.current_stream().cuda_stream,
        w.data_ptr(),
        s.data_ptr(),
        p.data_ptr(),
        int(up),
        e,
    )
    if err:
        raise RuntimeError(f"FP4 pack failed with {err}")
    return p


@torch.no_grad()
def _quantize_nvfp4(w, chunk=32):
    """Quantize BF16 [E, N, K] weights to NVFP4 (e2m1 + group-16 ue4m3 + FP32 g)."""
    assert w.is_cuda and w.dtype == torch.bfloat16 and w.ndim == 3
    e, n, k = w.shape
    assert k % 16 == 0
    q = torch.empty((e, n, k // 2), dtype=torch.uint8, device=w.device)
    s = torch.empty((e, n, k // 16), dtype=torch.uint8, device=w.device)
    g = torch.empty((e,), dtype=torch.float32, device=w.device)
    sq_sum = 0.0
    for i in range(0, e, chunk):
        j = min(i + chunk, e)
        wf = w[i:j].float()
        sq_sum += float(wf.square().sum().item())
        amax = wf.abs().amax(dim=(1, 2))
        ge = (amax / (6.0 * 448.0)).clamp_min_(1e-12)
        g[i:j] = ge
        blk = wf.reshape(j - i, n, k // 16, 16)
        s_fp8 = (
            (blk.abs().amax(dim=-1) / (6.0 * ge[:, None, None]))
            .clamp_(0.0, 448.0)
            .to(torch.float8_e4m3fn)
        )
        s[i:j] = s_fp8.view(torch.uint8)
        sv = s_fp8.float()
        denom = (sv * ge[:, None, None]).unsqueeze(-1)
        v = torch.where(sv.unsqueeze(-1) > 0, blk / denom.clamp_min(1e-38), 0.0)
        a = v.abs()
        # Exact round-to-nearest-even onto e2m1 magnitudes [0, 0.5, 1, 1.5, 2, 3, 4, 6].
        code = (
            (a > 0.25).to(torch.uint8)
            + (a >= 0.75).to(torch.uint8)
            + (a > 1.25).to(torch.uint8)
            + (a >= 1.75).to(torch.uint8)
            + (a > 2.5).to(torch.uint8)
            + (a >= 3.5).to(torch.uint8)
            + (a > 5.0).to(torch.uint8)
        )
        code |= (v < 0).to(torch.uint8) << 3
        pairs = code.reshape(j - i, n, k // 2, 2)
        q[i:j] = pairs[..., 0] | (pairs[..., 1] << 4)
    return q, s, g, sq_sum / w.numel()


class Bank:
    def __init__(self, w13, s13, g13, w2, s2, g2, gs1, gs2):
        self.w13 = pack(w13, s13, True)
        self.w2 = pack(w2, s2, False)
        self.gs1, self.gs2 = float(gs1), float(gs2)
        self.a13 = (g13.float() / self.gs1).contiguous()
        self.a2 = (g2.float() / self.gs2).contiguous()
        assert self.a13.shape == self.a2.shape == (len(w13),)
        assert self.a13.device == self.a2.device == self.w13.device == self.w2.device
        assert len(self.w13) == len(self.w2) == 256

    @classmethod
    def from_layer(cls, layer):
        # Called before vLLM permutes the checkpoint, as in q4k.stash_experts.
        return cls(
            layer.w13_weight.data,
            layer.w13_weight_scale.data,
            layer.w13_weight_scale_2.data[:, 0],
            layer.w2_weight.data,
            layer.w2_weight_scale.data,
            layer.w2_weight_scale_2.data.reshape(256, -1)[:, 0],
            1 / float(layer.w13_input_scale.data.max()),
            1 / float(layer.w2_input_scale.data.max()),
        )

    @classmethod
    def from_bf16(cls, w13, w2, gs1=32.0, gs2=None):
        """Quantize BF16 MTP draft experts on GPU to SM120 NVFP4 layout."""
        assert w13.is_cuda and w2.is_cuda and w13.device == w2.device
        assert w13.dtype == w2.dtype == torch.bfloat16
        assert w13.shape == (256, 1024, 2048) and w2.shape == (256, 2048, 512)
        q13, s13, g13, ms13 = _quantize_nvfp4(w13)
        q2, s2, g2, _ = _quantize_nvfp4(w2)
        if gs2 is None:
            # Estimate silu(gate)*up scale from w13 row energy (K=2048) so E4M3
            # block scales stay in the normal range without clipping peaks.
            mid_scale = max(ms13 * 2048.0, 1e-6)
            gs2 = 2688.0 / (150.0 * mid_scale)
        return cls(q13, s13, g13, q2, s2, g2, gs1, gs2)

    def with_router(self, x, mode=0, tile=0, check=False):
        t = len(x)
        assert x.shape == (t, 2048) and 1 <= t <= 8
        assert self.gate.shape == (257, 2048) and self.gate.is_contiguous()
        assert x.device == self.gate.device == self.w13.device and x.is_contiguous()
        assert x.dtype == self.gate.dtype == torch.bfloat16
        ids = x.new_empty((t, 8), dtype=torch.int32)
        prob = x.new_empty((t, 8), dtype=torch.float32)
        gate, logits = x.new_empty((t, 1)), x.new_empty((t, 256))
        scratch = self.scratch(x, fused=bool(mode & 512) and not check)
        rc = lib().fused_route(
            torch.cuda.current_stream().cuda_stream,
            t,
            tile,
            self.gs1,
            *(
                a.data_ptr()
                for a in (x, self.gate, logits, gate, ids, prob, *scratch[:2])
            ),
        )
        if rc:
            raise RuntimeError(f"SM120 fused route failed with {rc}")
        y = self.invoke(x, ids, prob, mode, 6, scratch, check)
        return (y, ids, prob, gate, logits) if check else (y, gate)

    @staticmethod
    def scratch(x, fused=False):
        t = len(x)

        def qb(*dims):
            return torch.empty(dims, dtype=torch.uint8, device=x.device)

        if fused:
            return (
                qb(t, 1024),
                qb(t, 128),
                qb(t, 8, 256),
                qb(t, 8, 32),
                x.new_empty((1,), dtype=torch.float32),
                x.new_empty((t, 2048), dtype=torch.float32),
                torch.empty_like(x),
            )

        return (
            qb(t, 1024),
            qb(t, 128),
            qb(t, 8, 256),
            qb(t, 8, 32),
            x.new_empty((t, 8, 512), dtype=torch.float32),
            x.new_empty((t, 8, 2048), dtype=torch.float32),
            torch.empty_like(x),
        )

    def invoke(self, x, ids, prob, mode=0, stage=0, scratch=None, check=False):
        t = x.shape[0]
        assert 1 <= t <= 8 and x.shape == (t, 2048) and x.dtype == torch.bfloat16
        assert (
            ids.shape == prob.shape == (t, 8)
            and ids.dtype == torch.int32
            and prob.dtype == torch.float32
        )
        assert x.device == ids.device == prob.device == self.w13.device
        assert x.is_contiguous() and ids.is_contiguous() and prob.is_contiguous()
        if scratch is None:
            if stage == 6:
                raise ValueError("Missing routed FP4 quantization")
            scratch = self.scratch(x, fused=bool(mode & 512) and not check)
        kernel = lib().run
        extra = ()
        if mode & 256:
            kernel = lib().grouped
            extra = (torch.empty(t, 8, 16, dtype=torch.uint8, device=x.device),)
        err = kernel(
            torch.cuda.current_stream().cuda_stream,
            t,
            mode,
            stage,
            self.gs1,
            self.gs2,
            *(
                p.data_ptr()
                for p in (
                    x,
                    ids,
                    prob,
                    self.w13,
                    self.w2,
                    self.a13,
                    self.a2,
                    *scratch,
                    *extra,
                )
            ),
        )
        if err:
            raise RuntimeError(f"SM120 FP4 forward failed with {err}")
        return scratch if check else scratch[-1]
