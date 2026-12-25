"""Qwen4 single-request paged GQA. Index selection stays entirely in vLLM."""

import ctypes as C
from functools import cache
import os
from pathlib import Path

import torch


_DECODE_WS: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


@cache
def library():
    fn = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/sparse.so")).sparse_gqa_warp
    fn.argtypes = [C.c_void_p] + [C.c_int] * 5 + [C.c_void_p] * 9 + [C.c_int] * 6
    return fn


@cache
def decode_library():
    fn = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/sparse.so")).sparse_gqa_decode
    fn.argtypes = (
        [C.c_void_p]
        + [C.c_int] * 7
        + [C.c_void_p] * 11
        + [C.c_int] * 8
    )
    fn.restype = C.c_int
    return fn


def _decode_workspace(device: torch.device, rows: int, splits: int):
    need_out = splits * rows * 16 * 256
    need_lse = splits * rows * 16
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    cached = _DECODE_WS.get(dev_idx)
    if cached is not None and cached[0].numel() >= need_out and cached[1].numel() >= need_lse:
        return cached[0][:need_out], cached[1][:need_lse]
    if torch.cuda.is_current_stream_capturing():
        return (
            torch.empty((need_out,), dtype=torch.float32, device=device),
            torch.empty((need_lse,), dtype=torch.float32, device=device),
        )
    # Pre-size for up to max(512K, need_out) floats (2 MB) so target t=6 and MTP t=1 share one buffer.
    alloc_out = max(need_out, 16 * 8 * 16 * 256)
    alloc_lse = max(need_lse, 64 * 8 * 16)
    ws = (
        torch.empty((alloc_out,), dtype=torch.float32, device=device),
        torch.empty((alloc_lse,), dtype=torch.float32, device=device),
    )
    _DECODE_WS[dev_idx] = ws
    return ws[0][:need_out], ws[1][:need_lse]


def compatible(q, k, v, idx, table, req, pos, gate, out):
    t = len(q)
    if (
        q.shape != (t, 16, 256)
        or t > 3072
        or not t
        or k.ndim != 4
        or k.shape[2:] != (2, 256)
        or k.size(1) % 4
        or v.shape != k.shape
        or k.stride() != v.stride()
        or q.stride()[1:] != (256, 1)
        or k.stride(-1) != 1
        or out.shape != q.shape
        or out.stride()[1:] != (256, 1)
        or not gate.is_contiguous()
        or gate.numel() != q.numel()
    ):
        return False
    if (
        pos is None
        or pos.shape != (t,)
        or pos.dtype != torch.int64
        or not pos.is_contiguous()
        or req.shape != (t,)
        or table.ndim != 2
        or table.size(0) != 1
        or idx.shape != (t, 512)
    ):
        return False
    if not all(a.dtype == torch.int32 and a.stride(-1) == 1 for a in (idx, req, table)):
        return False
    if not all(a.dtype == torch.bfloat16 for a in (q, k, v, gate, out)):
        return False
    if not q.is_cuda or any(
        buf.device != q.device for buf in (k, v, gate, idx, table, req, pos, out)
    ):
        return False
    return (
        all(a.data_ptr() % 16 == 0 for a in (q, k, v))
        and q.stride(0) % 8 == 0
        and all(0 < s < 2**31 and s % 8 == 0 for s in k.stride()[:3])
    )


def launch(q, k, v, idx, table, req, pos, gate, out, warps=1):
    if not compatible(q, k, v, idx, table, req, pos, gate, out):
        raise ValueError("incompatible QSA tensor geometry")
    rc = library()(
        torch.cuda.current_stream().cuda_stream,
        len(q),
        table.size(1),
        len(k),
        k.size(1),
        warps,
        *(a.data_ptr() for a in (q, k, v, idx, table, req, pos, gate, out)),
        q.stride(0),
        out.stride(0),
        idx.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(0),
    )
    if rc:
        raise RuntimeError(f"sparse_gqa_warp returned {rc}")
    return out


def compatible_decode(q, k, v, idx, table, req, pos, gate, out):
    t = len(q)
    if (
        q.shape != (t, 16, 256)
        or not (1 <= t <= 8)
        or k.ndim != 4
        or k.shape[2:] != (2, 256)
        or k.size(1) % 4
        or v.shape != k.shape
        or k.stride() != v.stride()
        or q.stride()[1:] != (256, 1)
        or k.stride(-1) != 1
        or out.shape != q.shape
        or out.stride()[1:] != (256, 1)
        or not gate.is_contiguous()
        or gate.numel() != q.numel()
    ):
        return False
    if (
        pos is None
        or pos.shape != (t,)
        or pos.dtype != torch.int64
        or not pos.is_contiguous()
        or req.shape != (t,)
        or table.ndim != 2
        or table.size(0) < 1
        or table.size(1) < 1
        or idx.shape != (t, 512)
    ):
        return False
    if not all(a.dtype == torch.int32 and a.stride(-1) == 1 for a in (idx, req, table)):
        return False
    if not all(a.dtype == torch.bfloat16 for a in (q, k, v, gate, out)):
        return False
    if not q.is_cuda or any(
        buf.device != q.device for buf in (k, v, gate, idx, table, req, pos, out)
    ):
        return False
    return (
        all(a.data_ptr() % 16 == 0 for a in (q, k, v))
        and out.data_ptr() % 8 == 0
        and gate.data_ptr() % 8 == 0
        and q.stride(0) % 8 == 0
        and out.stride(0) % 4 == 0
        and all(0 < s < 2**31 and s % 8 == 0 for s in k.stride()[:3])
    )


def launch_decode(
    q, k, v, idx, table, req, pos, gate, out, static_page=0, splits=None, warps=None
):
    if not compatible_decode(q, k, v, idx, table, req, pos, gate, out):
        raise ValueError("incompatible QSA decode tensor geometry")
    t = len(q)
    if splits is None or warps is None:
        if t == 1:
            splits, warps = 64, 2
        elif t == 2:
            splits, warps = 32, 4
        else:
            splits, warps = 16, 4
    partial_out, partial_lse = _decode_workspace(q.device, t, splits)
    rc = decode_library()(
        torch.cuda.current_stream().cuda_stream,
        t,
        table.size(0),
        table.size(1),
        len(k),
        k.size(1),
        splits,
        warps,
        *(a.data_ptr() for a in (q, k, v, idx, table, req, pos, gate, out)),
        partial_out.data_ptr(),
        partial_lse.data_ptr(),
        q.stride(0),
        out.stride(0),
        idx.stride(0),
        table.stride(0),
        k.stride(1),
        k.stride(2),
        k.stride(0),
        static_page,
    )
    if rc:
        raise RuntimeError(f"sparse_gqa_decode returned {rc}")
    return out


def install():
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    original = qsa.qsa_sparse_paged_attention
    fixed = os.getenv("FC_WARP_STATIC") == "1"
    prefill_enabled = os.getenv("FC_WARP", "1") == "1"
    decode_enabled = os.getenv("FC_WARP_DECODE") == "1"
    checks = int(os.getenv("FC_WARP_CHECK", "0"))
    if checks and os.getenv("FC_MEASURE") != "1":
        raise RuntimeError("Diagnostics require measurement mode")
    counts = [0, 0, 0, 0]  # [prefill_ok, prefill_fb, decode_ok, decode_fb]
    totals = None
    real = False
    if checks:
        from vllm.v1.engine.llm_engine import LLMEngine

        submit = LLMEngine.add_request

        def begin(self, *args, **kwargs):
            nonlocal real, totals
            if not real:
                if totals is not None:
                    print(
                        "SM120: dummy QSA checks and nonfinite flags",
                        counts[0],
                        totals.cpu().tolist(),
                        flush=True,
                    )
                # vLLM's graph builder uses uninitialized KV pages. Do not
                # merge the dummy checks into real warm-up or user inputs.
                totals = None
                counts[0] = 0
                real = True
            return submit(self, *args, **kwargs)

        LLMEngine.add_request = begin

    def attention(
        q,
        k_cache,
        v_cache,
        indices,
        block_table,
        token_to_req,
        use_prefill_config,
        out=None,
        k_scale=None,
        v_scale=None,
        *,
        output_gate,
        positions=None,
        compress_ratio=0,
        valid_counts=None,
    ):
        nonlocal totals

        def regular(output):
            return original(
                q,
                k_cache,
                v_cache,
                indices,
                block_table,
                token_to_req,
                use_prefill_config,
                output,
                k_scale,
                v_scale,
                output_gate=output_gate,
                positions=positions,
                compress_ratio=compress_ratio,
                valid_counts=valid_counts,
            )

        if (
            decode_enabled
            and not use_prefill_config
            and 2 <= len(q) <= 8
            and valid_counts is None
            and compress_ratio == 4
            and k_cache.dtype == torch.bfloat16
        ):
            if out is None:
                out = torch.empty_like(q, memory_format=torch.contiguous_format)
            args = (
                q,
                k_cache,
                v_cache,
                indices,
                block_table,
                token_to_req,
                positions,
                output_gate,
                out,
            )
            if not compatible_decode(*args):
                if not counts[3]:
                    print(
                        "SM120: standard QSA decode fallback",
                        [
                            (a.shape, a.stride(), a.dtype) if a is not None else None
                            for a in args
                        ],
                    )
                counts[3] += 1
                return regular(out)
            if not counts[2]:
                print(
                    "SM120: split-KV warp decode QSA",
                    q.shape,
                    k_cache.shape,
                    k_cache.stride(),
                    q.stride(),
                )
            static_page = (
                k_cache.size(1)
                if (
                    fixed
                    and k_cache.size(1) in (1088, 1600, 1664)
                    and k_cache.stride()[1:3] == (1024, 512)
                )
                else 0
            )
            launch_decode(*args, static_page=static_page)
            if (
                checks
                and not torch.cuda.is_current_stream_capturing()
                and counts[2] < checks
            ):
                ref = regular(
                    torch.empty_like(out, memory_format=torch.contiguous_format)
                )
                diff = out.float() - ref.float()
                rel = diff.norm() / ref.float().norm().clamp_min(1e-9)
                pair = torch.stack(
                    (
                        rel,
                        diff.abs().amax(),
                        (~torch.isfinite(out)).any(),
                        (~torch.isfinite(ref)).any(),
                        (~torch.isfinite(q)).any(),
                        (~torch.isfinite(output_gate)).any(),
                    )
                )
                totals = pair if totals is None else torch.maximum(totals, pair)
                counts[2] += 1
                if real and counts[2] in (1, 15, 75, checks):
                    errors = totals.cpu().tolist()
                    print(
                        "SM120: QSA decode checks",
                        counts[2],
                        "max relative, absolute, nonfinite",
                        errors,
                        flush=True,
                    )
                    if not errors[0] < 0.012 or any(errors[2:]):
                        raise RuntimeError("QSA decode mismatch")
            elif not checks:
                counts[2] += 1
            return out

        if (
            not prefill_enabled
            or not use_prefill_config
            or len(q) < 256
            or valid_counts is not None
            or compress_ratio != 4
            or k_cache.dtype != torch.bfloat16
        ):
            return regular(out)
        if out is None:
            out = torch.empty_like(q, memory_format=torch.contiguous_format)
        args = (
            q,
            k_cache,
            v_cache,
            indices,
            block_table,
            token_to_req,
            positions,
            output_gate,
            out,
        )
        if not compatible(*args):
            if not counts[1]:
                print(
                    "SM120: standard QSA fallback",
                    [
                        (a.shape, a.stride(), a.dtype) if a is not None else None
                        for a in args
                    ],
                )
            counts[1] += 1
            return regular(out)
        if not counts[0]:
            print(
                "SM120: warp QSA", q.shape, k_cache.shape, k_cache.stride(), q.stride()
            )
        optimized = (
            fixed
            and k_cache.size(1) in (1088, 1600, 1664)
            and k_cache.stride()[1:3] == (1024, 512)
        )
        launch(*args, warps=11 if optimized else 1)
        if (
            checks
            and not torch.cuda.is_current_stream_capturing()
            and counts[0] < checks
        ):
            ref = regular(torch.empty_like(out, memory_format=torch.contiguous_format))
            diff = out.float() - ref.float()
            rel = diff.norm() / ref.float().norm().clamp_min(1e-9)
            pair = torch.stack(
                (
                    rel,
                    diff.abs().amax(),
                    (~torch.isfinite(out)).any(),
                    (~torch.isfinite(ref)).any(),
                    (~torch.isfinite(q)).any(),
                    (~torch.isfinite(output_gate)).any(),
                )
            )
            totals = pair if totals is None else torch.maximum(totals, pair)
            counts[0] += 1
            if real and counts[0] in (1, 11, 55, 220, checks):
                errors = totals.cpu().tolist()
                print(
                    "SM120: QSA checks",
                    counts[0],
                    "max relative, absolute, nonfinite (kernel/reference/query/gate)",
                    errors,
                    flush=True,
                )
                if not errors[0] < 0.012 or any(errors[2:]):
                    raise RuntimeError("QSA mismatch")
        elif not checks:
            counts[0] += 1
        return out

    qsa.qsa_sparse_paged_attention = attention
