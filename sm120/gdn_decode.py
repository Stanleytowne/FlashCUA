"""SM120 single-request fused GDN decode: conv1d + recurrence + gated RMSNorm."""

import ctypes as C
from functools import cache
import os
from pathlib import Path

import torch

_MAX_T = 8


@cache
def library():
    lib = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/gdn_decode.so"))
    fn = lib.gdn_decode_fused
    fn.argtypes = (
        [C.c_void_p]         # stream
        + [C.c_int] * 10     # H, HV, num_slots, gate_is_sigmoid, dt_bias_is_fp32,
                             # norm_w_is_fp32, silu_conv, enable_pdl, evict_state,
                             # defer_last_store
        + [C.c_float] * 2    # scale, norm_eps
        + [C.c_void_p] * 15  # mixed_qkv, conv_w, conv_bias, conv_state, a, b,
                             # A_log, dt_bias, state_indices, cu_seqlens,
                             # num_accepted_tokens, ssm_state, output_gate,
                             # norm_weight, core_attn_out
        + [C.c_int64] * 9    # strides
    )
    fn.restype = C.c_int
    return fn


def compatible(
    mixed_qkv: torch.Tensor,
    conv_w: torch.Tensor,
    conv_bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    ssm_state: torch.Tensor,
    output_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    core_attn_out: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    activation: str | bool | None,
    output_gate_activation: str,
) -> bool:
    if (
        num_k_heads < 1
        or num_v_heads < 1
        or num_v_heads % num_k_heads != 0
        or (num_v_heads // num_k_heads) not in (1, 2)
    ):
        return False
    if output_gate_activation not in ("sigmoid", "silu"):
        return False
    if activation not in ("silu", "swish", True, False, None):
        return False

    if (
        state_indices.ndim != 2
        or state_indices.shape[0] != 1
        or not (1 <= state_indices.shape[1] <= _MAX_T)
        or state_indices.dtype != torch.int32
        or (state_indices.shape[1] > 1 and state_indices.stride(1) != 1)
    ):
        return False
    num_slots = state_indices.shape[1]

    num_tokens = mixed_qkv.shape[0] if mixed_qkv.ndim == 2 else 0
    conv_dim = (2 * num_k_heads + num_v_heads) * 128
    if (
        mixed_qkv.ndim != 2
        or not (1 <= num_tokens <= _MAX_T)
        or mixed_qkv.shape[1] != conv_dim
        or mixed_qkv.dtype != torch.bfloat16
        or mixed_qkv.stride(1) != 1
    ):
        return False
    if (
        conv_w.shape != (conv_dim, 4)
        or conv_w.dtype != torch.bfloat16
        or not conv_w.is_contiguous()
        or conv_w.data_ptr() % 8 != 0
    ):
        return False
    if conv_bias is not None and (
        conv_bias.shape != (conv_dim,)
        or conv_bias.dtype != torch.bfloat16
        or not conv_bias.is_contiguous()
    ):
        return False
    if (
        conv_state.ndim != 3
        or conv_state.shape[1] != conv_dim
        or conv_state.shape[2] < max(num_slots, num_tokens) + 2
        or conv_state.dtype != torch.bfloat16
    ):
        return False
    if (
        a.shape != (num_tokens, num_v_heads)
        or a.dtype != torch.bfloat16
        or a.stride(1) != 1
        or b.shape != (num_tokens, num_v_heads)
        or b.dtype != torch.bfloat16
        or b.stride(1) != 1
    ):
        return False
    if (
        A_log.shape != (num_v_heads,)
        or A_log.dtype != torch.float32
        or not A_log.is_contiguous()
        or dt_bias.shape != (num_v_heads,)
        or dt_bias.dtype not in (torch.bfloat16, torch.float32)
        or not dt_bias.is_contiguous()
    ):
        return False
    if (
        cu_seqlens.ndim != 1
        or cu_seqlens.numel() < 2
        or cu_seqlens.dtype != torch.int32
        or not cu_seqlens.is_contiguous()
        or num_accepted_tokens.ndim != 1
        or num_accepted_tokens.numel() < 1
        or num_accepted_tokens.dtype != torch.int32
        or not num_accepted_tokens.is_contiguous()
    ):
        return False
    if (
        ssm_state.ndim != 4
        or ssm_state.shape[1:] != (num_v_heads, 128, 128)
        or ssm_state.dtype != torch.float32
        or ssm_state.stride(1) != 128 * 128
        or ssm_state.stride(2) != 128
        or ssm_state.stride(3) != 1
        or ssm_state.stride(0) % 4 != 0
        or ssm_state.data_ptr() % 16 != 0
    ):
        return False
    if (
        output_gate.shape != (num_tokens, num_v_heads, 128)
        or output_gate.dtype != torch.bfloat16
        or output_gate.stride(1) != 128
        or output_gate.stride(2) != 1
        or norm_weight.shape != (128,)
        or norm_weight.dtype not in (torch.bfloat16, torch.float32)
        or not norm_weight.is_contiguous()
        or core_attn_out.shape != (num_tokens, num_v_heads, 128)
        or core_attn_out.dtype != torch.bfloat16
        or core_attn_out.stride(1) != 128
        or core_attn_out.stride(2) != 1
    ):
        return False

    dev = mixed_qkv.device
    if not mixed_qkv.is_cuda:
        return False
    tensors = (
        conv_w,
        conv_state,
        a,
        b,
        A_log,
        dt_bias,
        state_indices,
        cu_seqlens,
        num_accepted_tokens,
        ssm_state,
        output_gate,
        norm_weight,
        core_attn_out,
    )
    if any(t.device != dev for t in tensors):
        return False
    if conv_bias is not None and conv_bias.device != dev:
        return False
    return True


def launch(
    mixed_qkv: torch.Tensor,
    conv_w: torch.Tensor,
    conv_bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    ssm_state: torch.Tensor,
    output_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    core_attn_out: torch.Tensor,
    num_k_heads: int,
    num_v_heads: int,
    scale: float,
    norm_eps: float,
    activation: str | bool | None = "silu",
    output_gate_activation: str = "sigmoid",
    *,
    enable_pdl: bool = True,
    evict_state: bool = True,
    defer_last_store: bool = True,
) -> torch.Tensor:
    fn = library()
    silu_conv = 1 if activation in ("silu", "swish", True) else 0
    rc = fn(
        torch.cuda.current_stream().cuda_stream,
        num_k_heads,
        num_v_heads,
        state_indices.shape[1],
        1 if output_gate_activation == "sigmoid" else 0,
        1 if dt_bias.dtype == torch.float32 else 0,
        1 if norm_weight.dtype == torch.float32 else 0,
        silu_conv,
        1 if enable_pdl else 0,
        1 if evict_state else 0,
        1 if defer_last_store else 0,
        float(scale),
        float(norm_eps),
        mixed_qkv.data_ptr(),
        conv_w.data_ptr(),
        conv_bias.data_ptr() if conv_bias is not None else 0,
        conv_state.data_ptr(),
        a.data_ptr(),
        b.data_ptr(),
        A_log.data_ptr(),
        dt_bias.data_ptr(),
        state_indices.data_ptr(),
        cu_seqlens.data_ptr(),
        num_accepted_tokens.data_ptr(),
        ssm_state.data_ptr(),
        output_gate.data_ptr(),
        norm_weight.data_ptr(),
        core_attn_out.data_ptr(),
        mixed_qkv.stride(0),
        conv_state.stride(0),
        conv_state.stride(1),
        conv_state.stride(2),
        a.stride(0),
        b.stride(0),
        ssm_state.stride(0),
        output_gate.stride(0),
        core_attn_out.stride(0),
    )
    if rc:
        raise RuntimeError(f"gdn_decode_fused returned {rc}")
    return core_attn_out


def install():
    if os.getenv("FC_GDN_CUDA") != "1":
        return

    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )
    from vllm.model_executor.layers.mamba.mamba_utils import is_conv_state_dim_first

    original = QwenGatedDeltaNetAttention._forward_core_decode_spec_fused_norm
    use_pdl = os.getenv("FC_GDN_PDL", "1") == "1" and os.getenv("FC_NO_PDL", "0") != "1"
    evict_state = os.getenv("FC_GDN_EVICT", "1") == "1"
    defer_last = os.getenv("FC_GDN_DEFER_LAST", "1") == "1"
    checks = int(os.getenv("FC_GDN_CUDA_CHECK", "0"))
    counts = [0, 0]

    # Eagerly load the shared library outside CUDA graph capture.
    library()

    def fused_decode_spec(
        self,
        mixed_qkv: torch.Tensor,
        b: torch.Tensor,
        a: torch.Tensor,
        output_gate: torch.Tensor,
        core_attn_out: torch.Tensor,
        attn_metadata,
    ) -> None:
        num_requests = attn_metadata.num_spec_decodes
        num_actual_tokens = attn_metadata.num_actual_tokens
        state_indices = attn_metadata.spec_state_indices_tensor
        cu_seqlens = attn_metadata.spec_query_start_loc
        num_accepted_tokens = attn_metadata.num_accepted_tokens

        if (
            num_requests != 1
            or not (1 <= num_actual_tokens <= _MAX_T)
            or self.beta_scale != 1.0
            or self.head_k_dim != 128
            or self.head_v_dim != 128
            or self.conv_kernel_size != 4
            or state_indices is None
            or cu_seqlens is None
            or num_accepted_tokens is None
        ):
            return original(
                self, mixed_qkv, b, a, output_gate, core_attn_out, attn_metadata
            )

        conv_state = (
            self.kv_cache[0]
            if is_conv_state_dim_first()
            else self.kv_cache[0].transpose(-1, -2)
        )
        ssm_state = self.kv_cache[1]
        conv_w = self.conv1d.weight.view(
            self.conv1d.weight.size(0), self.conv1d.weight.size(2)
        )
        num_k_heads = self.num_k_heads // self.tp_size
        num_v_heads = self.num_v_heads // self.tp_size

        qkv_s = mixed_qkv[:num_actual_tokens]
        a_s = a[:num_actual_tokens]
        b_s = b[:num_actual_tokens]
        z_s = output_gate[:num_actual_tokens]
        out_s = core_attn_out[:num_actual_tokens]
        si_s = state_indices[:1]
        cu_s = cu_seqlens[:2]
        acc_s = num_accepted_tokens[:1]

        if not compatible(
            qkv_s,
            conv_w,
            self.conv1d.bias,
            conv_state,
            a_s,
            b_s,
            self.A_log,
            self.dt_bias,
            si_s,
            cu_s,
            acc_s,
            ssm_state,
            z_s,
            self.norm.weight,
            out_s,
            num_k_heads,
            num_v_heads,
            self.activation,
            self.norm.activation,
        ):
            if not counts[1]:
                print(
                    "SM120: GDN fused decode fallback",
                    qkv_s.shape,
                    conv_state.shape,
                    ssm_state.shape,
                    ssm_state.dtype,
                    si_s.shape,
                    flush=True,
                )
            counts[1] += 1
            return original(
                self, mixed_qkv, b, a, output_gate, core_attn_out, attn_metadata
            )

        do_check = (
            checks > 0
            and counts[0] < checks
            and not torch.cuda.is_current_stream_capturing()
        )
        if do_check:
            qkv_ref = mixed_qkv.clone()
            conv_ref = self.kv_cache[0].clone()
            ssm_ref = ssm_state.clone()
            out_ref = core_attn_out.clone()

        if not counts[0]:
            print(
                "SM120: fused GDN decode (conv1d+recurrence+gatedRMSNorm)",
                f"H={num_k_heads}",
                f"HV={num_v_heads}",
                f"t={num_actual_tokens}",
                f"slots={si_s.shape[1]}",
                f"pdl={int(use_pdl)}",
                f"evict={int(evict_state)}",
                f"defer={int(defer_last)}",
                flush=True,
            )

        launch(
            qkv_s,
            conv_w,
            self.conv1d.bias,
            conv_state,
            a_s,
            b_s,
            self.A_log,
            self.dt_bias,
            si_s,
            cu_s,
            acc_s,
            ssm_state,
            z_s,
            self.norm.weight,
            out_s,
            num_k_heads,
            num_v_heads,
            self.head_k_dim**-0.5,
            self.layer_norm_epsilon,
            self.activation,
            self.norm.activation,
            enable_pdl=use_pdl,
            evict_state=evict_state,
            defer_last_store=defer_last,
        )

        if do_check:
            orig_cache = self.kv_cache
            self.kv_cache = (conv_ref, ssm_ref, *orig_cache[2:])
            try:
                original(self, qkv_ref, b, a, output_gate, out_ref, attn_metadata)
            finally:
                self.kv_cache = orig_cache
            o_err = (out_s.float() - out_ref[:num_actual_tokens].float()).norm() / (
                out_ref[:num_actual_tokens].float().norm().clamp_min(1e-6)
            )
            c_err = (self.kv_cache[0].float() - conv_ref.float()).abs().max()
            s_err = (ssm_state - ssm_ref).norm() / ssm_ref.norm().clamp_min(1e-6)
            if o_err > 2e-3 or c_err > 0.0 or s_err > 1e-3:
                raise RuntimeError(
                    f"GDN fused decode check failed ({self.prefix}): "
                    f"out_rel={o_err.item():.3e} conv_max={c_err.item():.3e} "
                    f"ssm_rel={s_err.item():.3e}"
                )
        counts[0] += 1

    QwenGatedDeltaNetAttention._forward_core_decode_spec_fused_norm = fused_decode_spec


def _run_vllm_or_torch_ref(
    mixed_qkv: torch.Tensor,
    conv_w: torch.Tensor,
    conv_bias: torch.Tensor | None,
    conv_state: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor,
    num_accepted_tokens: torch.Tensor,
    ssm_state: torch.Tensor,
    output_gate: torch.Tensor,
    norm_weight: torch.Tensor,
    core_attn_out: torch.Tensor,
    H: int,
    HV: int,
    scale: float,
    norm_eps: float,
    output_gate_activation: str,
    use_vllm: bool = True,
):
    if use_vllm:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_update,
        )
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            fused_mtp_decode_impl,
        )

        qkv_in = mixed_qkv.clone()
        qkv_post = causal_conv1d_update(
            qkv_in,
            conv_state,
            conv_w,
            conv_bias,
            "silu",
            conv_state_indices=state_indices[:, 0],
            num_accepted_tokens=num_accepted_tokens,
            query_start_loc=cu_seqlens,
            max_query_len=state_indices.size(1),
            validate_data=False,
            enable_pdl=False,
        )
        fused_mtp_decode_impl()(
            mixed_qkv=qkv_post,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            state_indices=state_indices,
            cu_seqlens=cu_seqlens,
            num_accepted_tokens=num_accepted_tokens,
            state=ssm_state,
            output_gate=output_gate,
            norm_weight=norm_weight,
            out=core_attn_out,
            scale=scale,
            norm_eps=norm_eps,
            output_gate_activation=output_gate_activation,
        )
        return

    # Pure PyTorch fallback reference
    bos = int(cu_seqlens[0].item())
    eos = int(cu_seqlens[1].item())
    n_tok = eos - bos
    if n_tok <= 0:
        return
    conv_slot = int(state_indices[0, 0].item())
    accepted = int(num_accepted_tokens[0].item())
    num_slots = state_indices.shape[1]
    src_slot = (
        int(state_indices[0, accepted - 1].item())
        if 0 < accepted <= num_slots
        else 0
    )
    conv_off = max(0, accepted - 1)

    qkv_post = torch.zeros(
        (n_tok, mixed_qkv.shape[1]), dtype=torch.bfloat16, device=mixed_qkv.device
    )
    if conv_slot > 0:
        c0 = conv_state[conv_slot, :, conv_off + 0].clone()
        c1 = conv_state[conv_slot, :, conv_off + 1].clone()
        c2 = conv_state[conv_slot, :, conv_off + 2].clone()
        h0, h1, h2 = c0.float(), c1.float(), c2.float()
        wf = conv_w.float()
        bf = conv_bias.float() if conv_bias is not None else 0.0
        for q in range(n_tok):
            rx = mixed_qkv[bos + q]
            xf = rx.float()
            acc = bf + h0 * wf[:, 0] + h1 * wf[:, 1] + h2 * wf[:, 2] + xf * wf[:, 3]
            qkv_post[q] = torch.nn.functional.silu(acc).bfloat16()
            conv_state[conv_slot, :, 2 + q] = rx
            h0, h1, h2 = h1, h2, xf
        conv_state[conv_slot, :, 0] = c1
        conv_state[conv_slot, :, 1] = c2

    if src_slot <= 0:
        core_attn_out[bos:eos].zero_()
        return

    S = ssm_state[src_slot].float().clone()  # [HV, 128, 128]
    neg_A = -torch.exp(A_log.float())
    dtb = dt_bias.float()
    nw = norm_weight.float()
    G = HV // H
    for q in range(n_tok):
        row = bos + q
        q_raw = qkv_post[q, : H * 128].view(H, 128).float()
        k_raw = qkv_post[q, H * 128 : 2 * H * 128].view(H, 128).float()
        v_raw = qkv_post[q, 2 * H * 128 :].view(HV, 128).float()
        q_n = q_raw * torch.rsqrt(q_raw.square().sum(-1, keepdim=True) + 1e-6) * scale
        k_n = k_raw * torch.rsqrt(k_raw.square().sum(-1, keepdim=True) + 1e-6)
        q_n = q_n.repeat_interleave(G, dim=0)  # [HV, 128]
        k_n = k_n.repeat_interleave(G, dim=0)  # [HV, 128]

        x = a[row].float() + dtb
        sp = torch.where(x <= 20.0, torch.log1p(torch.exp(x.clamp(max=20.0))), x)
        decay = torch.exp(neg_A * sp)[:, None, None]
        beta = torch.sigmoid(b[row].float())[:, None]

        S = S * decay
        delta = (v_raw - (S * k_n[:, None, :]).sum(-1)) * beta
        S = S + delta[:, :, None] * k_n[:, None, :]
        o = (S * q_n[:, None, :]).sum(-1).bfloat16().float()

        rstd = torch.rsqrt(o.square().mean(-1, keepdim=True) + norm_eps)
        z = output_gate[row].float()
        gate = (
            torch.sigmoid(z)
            if output_gate_activation == "sigmoid"
            else torch.nn.functional.silu(z)
        )
        core_attn_out[row] = (o * rstd * nw[None, :] * gate).bfloat16()

        dst = int(state_indices[0, q].item())
        if dst > 0:
            ssm_state[dst].copy_(S)


def _selftest_and_bench():
    if "FC_HOME" not in os.environ:
        os.environ["FC_HOME"] = str(Path(__file__).resolve().parent.parent)
    torch.manual_seed(42)
    device = torch.device("cuda")
    H, HV, K, V = 16, 32, 128, 128
    conv_dim = (2 * H + HV) * K  # 8192
    scale = K**-0.5
    norm_eps = 1e-6

    has_vllm = True
    try:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_update,
        )
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            fused_mtp_decode_impl,
        )
        _ = (causal_conv1d_update, fused_mtp_decode_impl)
    except Exception as exc:
        print(f"vLLM ops unavailable ({exc}); falling back to PyTorch FP32 reference")
        has_vllm = False

    cases = [
        # (t, n_tok, accepted, sd_layout, gate_act, dt_dtype, nw_dtype, null_slot)
        (6, 6, 1, True, "sigmoid", torch.bfloat16, torch.bfloat16, False),
        (6, 6, 4, True, "sigmoid", torch.float32, torch.float32, False),
        (6, 6, 6, False, "silu", torch.bfloat16, torch.float32, False),
        (6, 3, 2, True, "sigmoid", torch.bfloat16, torch.bfloat16, False),
        (1, 1, 1, True, "sigmoid", torch.bfloat16, torch.bfloat16, False),
        (8, 8, 5, True, "silu", torch.float32, torch.bfloat16, False),
        (6, 6, 1, True, "sigmoid", torch.bfloat16, torch.bfloat16, True),
    ]

    print("=== GDN Fused Decode Correctness Tests ===")
    for idx, (max_t, n_tok, accepted, sd_layout, gate_act, dt_dt, nw_dt, null_slot) in enumerate(cases):
        num_blocks = 12
        state_len = max_t + 2
        qkvz = torch.randn(max_t, conv_dim + HV * V, dtype=torch.bfloat16, device=device) * 0.5
        mixed_qkv = qkvz[:, :conv_dim]
        output_gate = qkvz[:, conv_dim:].view(max_t, HV, V)
        ba = torch.randn(max_t, 2 * HV, dtype=torch.bfloat16, device=device) * 0.5
        b = ba[:, :HV]
        a = ba[:, HV:]

        conv_w = torch.randn(conv_dim, 4, dtype=torch.bfloat16, device=device) * 0.25
        A_log = torch.randn(HV, dtype=torch.float32, device=device) * 0.3 - 1.0
        dt_bias = torch.randn(HV, dtype=dt_dt, device=device) * 0.2
        norm_weight = torch.randn(V, dtype=nw_dt, device=device) * 0.5 + 1.0

        if sd_layout:
            conv_buf = torch.randn(num_blocks, state_len, conv_dim, dtype=torch.bfloat16, device=device) * 0.5
            conv_state = conv_buf.transpose(-1, -2)
        else:
            conv_buf = torch.randn(num_blocks, conv_dim, state_len, dtype=torch.bfloat16, device=device) * 0.5
            conv_state = conv_buf

        ssm_state = torch.randn(num_blocks, HV, V, K, dtype=torch.float32, device=device) * 0.2

        if null_slot:
            slots = [0] * max_t
        else:
            slots = [2 + i for i in range(max_t)]
        state_indices = torch.tensor([slots], dtype=torch.int32, device=device)
        cu_seqlens = torch.tensor([0, n_tok], dtype=torch.int32, device=device)
        num_accepted = torch.tensor([accepted], dtype=torch.int32, device=device)

        conv_buf_ref = conv_buf.clone()
        conv_state_ref = conv_buf_ref.transpose(-1, -2) if sd_layout else conv_buf_ref
        ssm_ref = ssm_state.clone()
        out_got = torch.empty(max_t, HV, V, dtype=torch.bfloat16, device=device)
        out_ref = torch.empty_like(out_got)

        _run_vllm_or_torch_ref(
            mixed_qkv, conv_w, None, conv_state_ref, a, b, A_log, dt_bias,
            state_indices, cu_seqlens, num_accepted, ssm_ref, output_gate,
            norm_weight, out_ref, H, HV, scale, norm_eps, gate_act,
            use_vllm=has_vllm,
        )
        launch(
            mixed_qkv, conv_w, None, conv_state, a, b, A_log, dt_bias,
            state_indices, cu_seqlens, num_accepted, ssm_state, output_gate,
            norm_weight, out_got, H, HV, scale, norm_eps, "silu", gate_act,
            enable_pdl=False, evict_state=True, defer_last_store=False,
        )
        torch.cuda.synchronize()

        o_got = out_got[:n_tok].float()
        o_ref = out_ref[:n_tok].float()
        out_rel = (o_got - o_ref).norm().item() / max(o_ref.norm().item(), 1e-6)
        out_max = (o_got - o_ref).abs().max().item()
        conv_max = (conv_buf.float() - conv_buf_ref.float()).abs().max().item()
        ssm_rel = (ssm_state - ssm_ref).norm().item() / max(ssm_ref.norm().item(), 1e-6)
        ssm_max = (ssm_state - ssm_ref).abs().max().item()

        print(
            f"  case {idx}: max_t={max_t} n_tok={n_tok} acc={accepted} "
            f"{'SD' if sd_layout else 'DS'} {gate_act:7s} null={int(null_slot)} | "
            f"out_rel={out_rel:.2e} (max={out_max:.2e}) "
            f"conv_max={conv_max:.1e} ssm_rel={ssm_rel:.2e} (max={ssm_max:.2e})"
        )
        tol = 5e-3 if has_vllm else 1e-4
        assert out_rel < tol, f"out_rel too high: {out_rel} (tol={tol})"
        assert conv_max == 0.0, f"conv_state mismatch: {conv_max}"
        assert ssm_rel < 1e-3, f"ssm_rel too high: {ssm_rel}"

    # Benchmark across 30 cold layers (matches Qwen4Exp 30 GDN layers at t=6!)
    print("\n=== 30-Layer Cold Benchmark (t=6, H=16, HV=32, K=V=128, FP32 state) ===")
    n_layers = 30
    t = 6
    num_blocks = 8
    layers = []
    for _ in range(n_layers):
        qkvz = torch.randn(t, conv_dim + HV * V, dtype=torch.bfloat16, device=device) * 0.5
        ba = torch.randn(t, 2 * HV, dtype=torch.bfloat16, device=device) * 0.5
        conv_buf = torch.randn(num_blocks, t + 2, conv_dim, dtype=torch.bfloat16, device=device) * 0.5
        layers.append(
            (
                qkvz,
                qkvz[:, :conv_dim],
                qkvz[:, conv_dim:].view(t, HV, V),
                ba[:, :HV],
                ba[:, HV:],
                torch.randn(conv_dim, 4, dtype=torch.bfloat16, device=device) * 0.25,
                conv_buf.transpose(-1, -2),
                torch.randn(HV, dtype=torch.float32, device=device) * 0.3 - 1.0,
                torch.randn(HV, dtype=torch.bfloat16, device=device) * 0.2,
                torch.randn(num_blocks, HV, V, K, dtype=torch.float32, device=device) * 0.2,
                torch.randn(V, dtype=torch.bfloat16, device=device) * 0.5 + 1.0,
                torch.empty(t, HV, V, dtype=torch.bfloat16, device=device),
            )
        )
    state_indices = torch.tensor([[1, 2, 3, 4, 5, 6]], dtype=torch.int32, device=device)
    cu_seqlens = torch.tensor([0, t], dtype=torch.int32, device=device)
    num_accepted = torch.tensor([4], dtype=torch.int32, device=device)

    def bench(fn, warmup=10, iters=50):
        for _ in range(warmup):
            fn()
        torch.cuda.synchronize()
        ev0 = torch.cuda.Event(enable_timing=True)
        ev1 = torch.cuda.Event(enable_timing=True)
        ev0.record()
        for _ in range(iters):
            fn()
        ev1.record()
        torch.cuda.synchronize()
        return ev0.elapsed_time(ev1) * 1000.0 / iters  # us per 30-layer pass

    def run_fused(evict=True):
        for _, mqkv, z, b, a, cw, cs, al, dtb, ss, nw, out in layers:
            launch(
                mqkv, cw, None, cs, a, b, al, dtb,
                state_indices, cu_seqlens, num_accepted, ss, z, nw, out,
                H, HV, scale, norm_eps, "silu", "sigmoid",
                enable_pdl=True, evict_state=evict, defer_last_store=True,
            )

    us_fused_ef = bench(lambda: run_fused(True))
    us_fused_noef = bench(lambda: run_fused(False))
    bytes_30 = n_layers * (1 + t) * HV * V * K * 4
    print(
        f"  SM120 fused (evict=1): {us_fused_ef:6.1f} us / 30 layers "
        f"({us_fused_ef / n_layers:.2f} us/layer, {bytes_30 / (us_fused_ef * 1e3):.0f} GB/s)"
    )
    print(
        f"  SM120 fused (evict=0): {us_fused_noef:6.1f} us / 30 layers "
        f"({us_fused_noef / n_layers:.2f} us/layer, {bytes_30 / (us_fused_noef * 1e3):.0f} GB/s)"
    )

    if has_vllm:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_update,
        )
        from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
            fused_mtp_decode_impl,
        )

        impl = fused_mtp_decode_impl()
        qkv_scratch = [torch.empty(t, conv_dim, dtype=torch.bfloat16, device=device) for _ in range(n_layers)]

        def run_stock():
            for i, (_, mqkv, z, b, a, cw, cs, al, dtb, ss, nw, out) in enumerate(layers):
                qkv_post = causal_conv1d_update(
                    mqkv, cs, cw, None, "silu",
                    conv_state_indices=state_indices[:, 0],
                    num_accepted_tokens=num_accepted,
                    query_start_loc=cu_seqlens,
                    max_query_len=t,
                    validate_data=False,
                    out=qkv_scratch[i],
                    enable_pdl=True,
                )
                impl(
                    mixed_qkv=qkv_post, a=a, b=b, A_log=al, dt_bias=dtb,
                    state_indices=state_indices, cu_seqlens=cu_seqlens,
                    num_accepted_tokens=num_accepted, state=ss,
                    output_gate=z, norm_weight=nw, out=out,
                    scale=scale, norm_eps=norm_eps,
                    output_gate_activation="sigmoid", enable_pdl=True,
                )

        us_stock = bench(run_stock)
        print(
            f"  vLLM stock (2-kern)  : {us_stock:6.1f} us / 30 layers "
            f"({us_stock / n_layers:.2f} us/layer, {bytes_30 / (us_stock * 1e3):.0f} GB/s)"
        )
        print(
            f"  Speedup vs stock     : {us_stock / us_fused_ef:.2f}x "
            f"(delta = {us_fused_ef - us_stock:+.1f} us / 30 layers)"
        )


if __name__ == "__main__":
    _selftest_and_bench()
