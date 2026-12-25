"""SM120 custom QSA decode indexer (BF16/FP8 MQA) + in-register radix Top-512."""

import ctypes as C
from functools import cache
import os
from pathlib import Path

import torch

_LOGITS_CACHE: dict[int, torch.Tensor] = {}


@cache
def library():
    lib = C.CDLL(str(Path(os.environ["FC_HOME"]) / "bin/qsa_indexer.so"))
    select = lib.qsa_select_decode
    select.argtypes = (
        [C.c_void_p]
        + [C.c_int] * 6
        + [C.c_void_p] * 6
        + [C.c_int64] * 7
    )
    select.restype = C.c_int

    top512 = lib.qsa_radix_top512
    top512.argtypes = [
        C.c_void_p,
        C.c_int,
        C.c_int,
        C.c_void_p,
        C.c_void_p,
        C.c_void_p,
        C.c_int64,
        C.c_int64,
    ]
    top512.restype = C.c_int
    return select, top512


def _logits_workspace(device: torch.device, rows: int, stride_logits: int) -> torch.Tensor:
    needed = rows * stride_logits
    dev_idx = device.index if device.index is not None else torch.cuda.current_device()
    buf = _LOGITS_CACHE.get(dev_idx)
    if buf is not None and buf.numel() >= needed:
        return buf[:needed].view(rows, stride_logits)
    if torch.cuda.is_current_stream_capturing():
        return torch.empty((rows, stride_logits), dtype=torch.float32, device=device)
    buf = torch.empty((needed,), dtype=torch.float32, device=device)
    _LOGITS_CACHE[dev_idx] = buf
    return buf.view(rows, stride_logits)


def compatible(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    decode_query_len: int,
    block_indices: torch.Tensor,
) -> bool:
    if (
        token_topk != 2048
        or compress_ratio != 4
        or not (1 <= decode_query_len <= 8)
    ):
        return False
    if (
        q.ndim != 3
        or q.shape[0] < 1
        or q.shape[0] % decode_query_len != 0
        or q.shape[1] != 4
        or q.shape[2] != 128
        or q.stride(2) != 1
    ):
        return False
    num_requests = q.shape[0] // decode_query_len
    if (
        k_cache.ndim != 4
        or k_cache.shape[0] < 1
        or k_cache.shape[1] < 1
        or k_cache.shape[2] != 1
        or k_cache.shape[3] != 128
        or k_cache.stride(3) != 1
    ):
        return False
    if q.dtype != k_cache.dtype or q.dtype not in (torch.bfloat16, torch.float8_e4m3fn):
        return False
    if (
        page_table.ndim != 2
        or page_table.shape[0] != num_requests
        or page_table.shape[1] < 1
        or page_table.dtype != torch.int32
        or page_table.stride(1) != 1
    ):
        return False
    if (
        visible_blocks.shape != (q.shape[0],)
        or visible_blocks.dtype != torch.int32
        or visible_blocks.stride(0) != 1
    ):
        return False
    if (
        block_indices.shape != (q.shape[0], 512)
        or block_indices.dtype != torch.int32
        or block_indices.stride(1) != 1
    ):
        return False
    if not q.is_cuda or any(
        t.device != q.device
        for t in (k_cache, page_table, visible_blocks, block_indices)
    ):
        return False
    eb = q.element_size()
    return (
        q.data_ptr() % 16 == 0
        and k_cache.data_ptr() % 16 == 0
        and (q.stride(0) * eb) % 16 == 0
        and (q.stride(1) * eb) % 16 == 0
        and (k_cache.stride(0) * eb) % 16 == 0
        and (k_cache.stride(1) * eb) % 16 == 0
    )


def launch(
    q: torch.Tensor,
    k_cache: torch.Tensor,
    page_table: torch.Tensor,
    visible_blocks: torch.Tensor,
    token_topk: int,
    compress_ratio: int,
    decode_query_len: int,
    block_indices: torch.Tensor,
) -> torch.Tensor:
    if not compatible(
        q,
        k_cache,
        page_table,
        visible_blocks,
        token_topk,
        compress_ratio,
        decode_query_len,
        block_indices,
    ):
        raise ValueError("incompatible QSA decode indexer tensor geometry")
    rows = q.shape[0]
    num_requests = rows // decode_query_len
    columns = page_table.shape[1] * k_cache.shape[1]
    stride_logits = ((columns + 3) // 4) * 4
    logits = _logits_workspace(q.device, rows, stride_logits)
    select_fn, _ = library()
    rc = select_fn(
        torch.cuda.current_stream().cuda_stream,
        num_requests,
        decode_query_len,
        k_cache.shape[0],
        k_cache.shape[1],
        page_table.shape[1],
        1 if q.dtype == torch.float8_e4m3fn else 0,
        q.data_ptr(),
        k_cache.data_ptr(),
        page_table.data_ptr(),
        visible_blocks.data_ptr(),
        logits.data_ptr(),
        block_indices.data_ptr(),
        q.stride(0),
        q.stride(1),
        k_cache.stride(0),
        k_cache.stride(1),
        page_table.stride(0),
        logits.stride(0),
        block_indices.stride(0),
    )
    if rc:
        raise RuntimeError(f"qsa_select_decode returned {rc}")
    return block_indices


def launch_top512(
    logits: torch.Tensor,
    visible_blocks: torch.Tensor,
    block_indices: torch.Tensor,
) -> torch.Tensor:
    if (
        logits.ndim != 2
        or logits.dtype != torch.float32
        or logits.stride(1) != 1
        or visible_blocks.shape != (logits.shape[0],)
        or visible_blocks.dtype != torch.int32
        or visible_blocks.stride(0) != 1
        or block_indices.shape != (logits.shape[0], 512)
        or block_indices.dtype != torch.int32
        or block_indices.stride(1) != 1
        or not logits.is_cuda
        or visible_blocks.device != logits.device
        or block_indices.device != logits.device
    ):
        raise ValueError("incompatible radix top-512 tensor geometry")
    _, top512_fn = library()
    rc = top512_fn(
        torch.cuda.current_stream().cuda_stream,
        logits.shape[0],
        logits.shape[1],
        logits.data_ptr(),
        visible_blocks.data_ptr(),
        block_indices.data_ptr(),
        logits.stride(0),
        block_indices.stride(0),
    )
    if rc:
        raise RuntimeError(f"qsa_radix_top512 returned {rc}")
    return block_indices


def install():
    if os.getenv("FC_QSA_INDEXER") != "1":
        return
    from vllm.models.qwen4_exp.nvidia.ops import qsa_indexer

    original = qsa_indexer.qsa_select_paged_decode
    checks = int(os.getenv("FC_QSA_INDEXER_CHECK", "0"))
    counts = [0, 0]

    def select_decode(
        q: torch.Tensor,
        k_cache: torch.Tensor,
        page_table: torch.Tensor,
        visible_blocks: torch.Tensor,
        token_topk: int,
        compress_ratio: int,
        decode_query_len: int,
        block_indices: torch.Tensor,
        topk_backend: str = "auto",
    ) -> None:
        if not compatible(
            q,
            k_cache,
            page_table,
            visible_blocks,
            token_topk,
            compress_ratio,
            decode_query_len,
            block_indices,
        ):
            if not counts[1]:
                print(
                    "SM120: QSA decode indexer fallback",
                    q.shape,
                    q.dtype,
                    k_cache.shape,
                    k_cache.dtype,
                    page_table.shape,
                    token_topk,
                    compress_ratio,
                    decode_query_len,
                    flush=True,
                )
            counts[1] += 1
            return original(
                q,
                k_cache,
                page_table,
                visible_blocks,
                token_topk,
                compress_ratio,
                decode_query_len,
                block_indices,
                topk_backend,
            )

        if not counts[0]:
            print(
                "SM120: custom QSA decode indexer + radix top-512",
                q.shape,
                q.dtype,
                k_cache.shape,
                page_table.shape,
                "dql=",
                decode_query_len,
                flush=True,
            )
        launch(
            q,
            k_cache,
            page_table,
            visible_blocks,
            token_topk,
            compress_ratio,
            decode_query_len,
            block_indices,
        )

        if (
            checks
            and not torch.cuda.is_current_stream_capturing()
            and counts[0] < checks
        ):
            ref = torch.empty_like(block_indices)
            original(
                q,
                k_cache,
                page_table,
                visible_blocks,
                token_topk,
                compress_ratio,
                decode_query_len,
                ref,
                topk_backend,
            )
            vis_cpu = visible_blocks.cpu().tolist()
            got_cpu = block_indices.cpu().tolist()
            ref_cpu = ref.cpu().tolist()
            max_cols = page_table.shape[1] * k_cache.shape[1]
            for r, v in enumerate(vis_cpu):
                v_clamped = min(max(0, v), max_cols)
                if v_clamped <= 512:
                    exp = list(range(v_clamped)) + [-1] * (512 - v_clamped)
                    if got_cpu[r] != exp:
                        raise RuntimeError(
                            f"QSA indexer short-circuit mismatch row={r} vis={v_clamped}"
                        )
                else:
                    s_got = set(got_cpu[r])
                    s_ref = set(ref_cpu[r])
                    if len(s_got) != 512 or min(s_got) < 0 or max(s_got) >= v_clamped:
                        raise RuntimeError(
                            f"QSA indexer invalid indices row={r} vis={v_clamped}"
                        )
                    overlap = len(s_got & s_ref)
                    if overlap < 508:
                        raise RuntimeError(
                            f"QSA indexer top-512 overlap too low: {overlap}/512 row={r}"
                        )
            counts[0] += 1
        elif not checks:
            counts[0] += 1

    qsa_indexer.qsa_select_paged_decode = select_decode
