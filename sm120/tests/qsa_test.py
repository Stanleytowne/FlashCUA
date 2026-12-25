"""Time QSA on the fixed 16:2 GQA layout, without touching the Live session."""

import os
import torch
from experts_test import elapsed, rel


def sample(t, length=16384, ordered=False, block=1088):
    dtype = torch.bfloat16
    q = torch.randn(t, 16, 256, device="cuda", dtype=dtype)
    gate = torch.randn_like(q)
    pages = (length + block - 1) // block
    kv = torch.randn(pages, 2, block, 512, device="cuda", dtype=dtype)
    k, v = kv.transpose(1, 2).split(256, dim=-1)
    table = torch.randperm(pages, dtype=torch.int32, device="cuda")[None]
    req = torch.zeros(t, device="cuda", dtype=torch.int32)
    pos = torch.arange(length - t, length, device="cuda", dtype=torch.int64)
    logits = torch.randn(t, length // 4, device="cuda")
    logits.add_(torch.randn(1, length // 4, device="cuda") * 1.6)
    logits.masked_fill_(
        torch.arange(length // 4, device="cuda")[None, :] >= (pos[:, None] + 1) // 4,
        -torch.inf,
    )
    val, indices = logits.topk(512)
    if ordered:
        indices[~val.isfinite()] = length
        indices = indices.sort(1).values
        indices[indices == length] = -1
    else:
        indices[~val.isfinite()] = -1
    return (q, k, v, indices.int(), table, req, t > 8), dict(
        output_gate=gate, positions=pos, compress_ratio=4
    )


@torch.inference_mode()
def main():
    from vllm.models.qwen4_exp.nvidia.ops import qsa

    torch.manual_seed(81)
    select = qsa._select_sm120_config
    for t, length, ordered in [
        (1025, 16384, False),
        (1025, 8192, True),
        (1526, 2614, False),
        (6, 16384, False),
    ]:
        inputs, kw = sample(t, length, ordered)
        base = select(t * 2, t > 8, False)

        def call():
            return qsa.qsa_sparse_paged_attention(*inputs, **kw)

        qsa._select_sm120_config = select
        ref = call()
        assert ref.isfinite().all()

        def timing():
            return round(elapsed([call] * 3, repeat=6 if t > 8 else 120), 2)

        timings = {}
        choices = [
            (n, s, w)
            for n in (32, 64, 128)
            for s in ((1, 2, 4) if t > 8 else (8, 16, 32, 64))
            for w in (1, 2, 4, 8)
            if n // w <= 32 and n // w >= 8
        ]
        print("baseline", t, length, ordered, base, timing())
        for choice in choices:
            if t > 8 and choice[1] == 4 and not os.getenv("FC_MORE"):
                continue
            qsa._select_sm120_config = lambda *args: choice
            try:
                out = call()
                d = rel(out, ref)
                assert d < 0.01, (d, choice)
                timings[choice] = (timing(), round(d, 6))
            except Exception as exc:
                print("invalid plan", choice, str(exc)[:100])
        print("fastest", sorted(timings.items(), key=lambda p: p[1][0])[:6])
        print("control", timings.get(base))
    qsa._select_sm120_config = select


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
