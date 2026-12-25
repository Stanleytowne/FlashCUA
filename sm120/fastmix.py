"""Experimental HC compression. Keep the full BF16 layers for prompt processing."""

import ctypes as C
import os
from pathlib import Path
import torch
from hc import _mma_tiles


def quantize(w):
    scale = w.float().abs().amax(1).clamp_min(1e-12) / 127
    q = ((w.float() / scale[:, None]).round().clamp_(-127, 127) + 128).byte()
    return q, scale


def _exact4_tiles(w4):
    # Pack only the 4 real injection rows [4, 8192] BF16 for m16n8k16 lanes 0..15:
    # (k_tile=512, m_lo=4, k_lo=4, k_hi=2, k_pair=2) -> 64 KB total (8 KB/CTA).
    assert w4.shape == (4, 8192) and w4.dtype == torch.bfloat16
    return w4.reshape(4, 8192 // 16, 2, 4, 2).permute(1, 0, 3, 2, 4).contiguous()


_vllm_split = None


def _unpack_block_output(prev_block_output):
    if prev_block_output is None:
        return None, None, None
    if isinstance(prev_block_output, torch.Tensor):
        return prev_block_output, None, None
    global _vllm_split
    if _vllm_split is None:
        try:
            from vllm.models.qwen4_exp.nvidia.ops.hc import _split_block_output

            _vllm_split = _split_block_output
        except ImportError:
            _vllm_split = False
    if _vllm_split:
        z, shared, gate, _ = _vllm_split(prev_block_output)
        return z, shared, gate
    if hasattr(prev_block_output, "routed_output"):
        return (
            prev_block_output.routed_output,
            prev_block_output.shared_output,
            prev_block_output.shared_gate,
        )
    if hasattr(prev_block_output, "routed"):
        return (
            prev_block_output.routed,
            prev_block_output.shared,
            prev_block_output.gate,
        )
    z, shared, gate = prev_block_output[:3]
    return z, shared, gate


class MixedCluster:
    def __init__(self, down, up, grouped=False, bf16=None):
        assert down.shape in ((256, 8192), (272, 8192)) and up.shape == (8192, 256)
        assert (
            down.dtype == up.dtype == torch.bfloat16
            and down.is_cuda
            and up.device == down.device
        )
        if bf16 is None:
            bf16 = os.getenv("FC_MIX8") == "3"
        self.bf16 = bool(bf16)
        self.one_wave = os.getenv("FC_MIX8_ONEWAVE") == "1"
        self.has_inject = down.shape[0] == 272
        self.exact = None
        if grouped:
            inj_w = down[256:260] if self.has_inject else down.new_zeros((4, 8192))
            self.exact = _exact4_tiles(inj_w)
            dw, scale = quantize(down[:256].reshape(-1, 1024))
            dw = dw.view(256, 8192)
            self.ds = scale.view(256, 8).T.contiguous()
        else:
            down_full = (
                down
                if self.has_inject
                else torch.cat((down, down.new_zeros((16, 8192))), dim=0)
            )
            dw, self.ds = quantize(down_full)
        order = up.view(4, 256, 8, 256).transpose(0, 1).reshape(8192, 256)
        uw, self.us = quantize(order)
        self.dw, self.uw = _mma_tiles(dw), _mma_tiles(uw)
        self.lib = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/fastmix.so"))
        self.lib.fastmix.argtypes = [C.c_void_p, C.c_int, C.c_int] + [C.c_void_p] * 8
        self.lib.mixgroup.argtypes = self.lib.fastmix.argtypes + [C.c_void_p]
        self.lib.combine_norm_fastmix.argtypes = (
            [C.c_void_p] + [C.c_int] * 5 + [C.c_float] + [C.c_void_p] * 16
        )

    def _effective_mode(self, mode):
        if self.one_wave and (mode % 12) < 6:
            mode += 6
        if self.bf16 and mode < 12:
            mode += 12
        return mode

    def run(self, x, mode=0):
        t = x.shape[0]
        assert (
            x.device == self.dw.device
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )
        assert x.shape == (t, 8192) and 1 <= t <= 8
        eff_mode = self._effective_mode(mode)
        low = x.new_empty((t, 256))
        inj = x.new_empty((t, 4))
        out = x.new_empty((t, 2048))
        ptrs = [
            v.data_ptr() for v in (self.dw, self.uw, self.ds, self.us, x, low, inj, out)
        ]
        fn = self.lib.fastmix
        if self.exact is not None:
            fn = self.lib.mixgroup
            ptrs.append(self.exact.data_ptr())
        rc = fn(torch.cuda.current_stream().cuda_stream, t, eff_mode, *ptrs)
        if rc:
            raise RuntimeError(f"Fast HC returned {rc}")
        return out, inj, low

    def combine_and_run(
        self,
        hidden_states,
        prev_block_output,
        prev_injection,
        norm_weight,
        eps=1e-6,
        mode=0,
    ):
        """Fused hc_combine_norm + down + up. Returns (res, mixed, inject)."""
        x = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        t = x.shape[0]
        assert (
            x.device == self.dw.device
            and x.dtype == torch.bfloat16
            and x.shape == (t, 8192)
            and 1 <= t <= 8
        )
        norm = norm_weight if norm_weight.is_contiguous() else norm_weight.contiguous()
        assert (
            norm.device == x.device
            and norm.dtype == torch.bfloat16
            and norm.numel() in (2048, 8192)
        )
        block, shared, gate = _unpack_block_output(prev_block_output)
        if block is not None:
            if not block.is_contiguous():
                block = block.contiguous()
            assert block.device == x.device and block.dtype == torch.bfloat16 and block.shape == (t, 2048)
        if shared is not None:
            if not shared.is_contiguous():
                shared = shared.contiguous()
            if not gate.is_contiguous():
                gate = gate.contiguous()
            assert (
                shared.device == x.device
                and shared.dtype == torch.bfloat16
                and shared.shape == (t, 2048)
                and gate.device == x.device
                and gate.dtype == torch.bfloat16
                and gate.numel() == t
            )
        if prev_injection is not None:
            if prev_injection.stride(1) != 1:
                prev_injection = prev_injection.contiguous()
            assert (
                prev_injection.device == x.device
                and prev_injection.dtype == torch.bfloat16
                and prev_injection.shape == (t, 4)
            )
            inj_stride = prev_injection.stride(0)
        else:
            inj_stride = 0

        eff_mode = self._effective_mode(mode)
        res = x.new_empty(x.shape) if block is not None else x
        xn = x.new_empty(x.shape)
        low = x.new_empty((t, 256))
        inj = x.new_empty((t, 4))
        out = x.new_empty((t, 2048))

        def ptr(tensor):
            return tensor.data_ptr() if tensor is not None else 0

        rc = self.lib.combine_norm_fastmix(
            torch.cuda.current_stream().cuda_stream,
            t,
            eff_mode,
            1 if self.exact is not None else 0,
            norm.numel(),
            inj_stride,
            float(eps),
            self.dw.data_ptr(),
            self.uw.data_ptr(),
            self.ds.data_ptr(),
            self.us.data_ptr(),
            ptr(self.exact),
            x.data_ptr(),
            ptr(block),
            ptr(prev_injection),
            ptr(shared),
            ptr(gate),
            norm.data_ptr(),
            res.data_ptr(),
            xn.data_ptr(),
            low.data_ptr(),
            inj.data_ptr(),
            out.data_ptr(),
        )
        if rc:
            raise RuntimeError(f"combine_norm_fastmix returned {rc}")
        return res, out, inj
