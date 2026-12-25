"""Fused INT8 projections for larger SM120 prompt tiles."""

import torch
import triton
import triton.language as tl


@triton.jit
def _gemm(
    A,
    W,
    AS,
    WS,
    C,
    M,
    N: tl.constexpr,
    K: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    GM: tl.constexpr,
):
    pid = tl.program_id(0)
    tm = tl.cdiv(M, BM)
    tn = N // BN
    base = (pid // (tn * GM)) * GM
    height = tl.minimum(GM, tm - base)
    tile_m = base + pid % (tn * GM) % height
    tile_n = pid % (tn * GM) // height
    m = tile_m * BM + tl.arange(0, BM)
    n = tile_n * BN + tl.arange(0, BN)
    k = tl.arange(0, BK)
    pa = A + m[:, None] * K + k[None, :]
    pb = W + n[:, None] * K + k[None, :]
    acc = tl.full((BM, BN), 0, tl.int32)
    for i in range(K // BK):
        x = tl.load(pa, mask=m[:, None] < M, other=0)
        w = tl.load(pb)
        acc = tl.dot(x, tl.trans(w), acc, out_dtype=tl.int32)
        pa += BK
        pb += BK
    scale = tl.load(AS + m, mask=m < M, other=0.0)[:, None] * tl.load(WS + n)[None, :]
    result = (acc.to(tl.float32) * scale).to(tl.bfloat16)
    tl.store(C + m[:, None] * N + n[None, :], result, mask=m[:, None] < M)


PLANS = [
    (64, 128, 64, 4, 4),
    (128, 128, 64, 4, 4),
    (128, 128, 64, 8, 4),
    (128, 128, 128, 8, 2),
    (64, 256, 64, 4, 4),
    (64, 128, 128, 4, 3),
    (128, 256, 64, 8, 3),
    (128, 64, 64, 4, 4),
]


def run(a, w, s, ws, plan=0):
    m, k = a.shape
    n = w.shape[0]
    assert a.dtype == w.dtype == torch.int8 and a.is_contiguous() and w.is_contiguous()
    assert w.shape[1] == k and s.numel() == m and ws.numel() == n
    assert (
        s.is_contiguous()
        and ws.is_contiguous()
        and s.dtype == ws.dtype == torch.float32
    )
    bm, bn, bk, warps, stages = PLANS[plan]
    if n % bn:
        bm, bn, bk, warps, stages = PLANS[0]
    assert n % bn == k % bk == 0
    c = torch.empty((m, n), dtype=torch.bfloat16, device=a.device)
    _gemm[(triton.cdiv(m, bm) * (n // bn),)](
        a, w, s, ws, c, m, n, k, bm, bn, bk, 8, num_warps=warps, num_stages=stages
    )
    return c
