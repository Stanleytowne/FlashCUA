"""Correctness and cold-weight timing of the exact single-request MoE shapes."""

import os
from pathlib import Path
import json
import torch
import statistics
from experts import Bank
from mma import dequant


def random_bank():
    def w(n, k):
        raw = torch.randint(256, (256, n, k // 2), device="cuda", dtype=torch.uint8)
        scales = torch.randint(
            63, 122, (256, n, k // 16), device="cuda", dtype=torch.uint8
        )
        global_scales = 0.00014 + 0.00003 * torch.rand(256, device="cuda")
        return raw, scales, global_scales

    return *w(1024, 2048), *w(2048, 512), 336.0, 22.4


def routes(t, grouped):
    x = torch.randn(t, 2048, device="cuda").bfloat16()
    scores = torch.randn(t, 256, device="cuda")
    if grouped:
        scores += torch.randn(1, 256, device="cuda") * 2
    v, idx = scores.topk(8, -1)
    return x, idx.int(), v.softmax(-1)


def rel(a, b):
    return float((a.float() - b.float()).norm() / b.float().norm().clamp_min(1e-9))


def qref(x, gs):
    p = x.float().unflatten(-1, (-1, 16))
    sv = (
        (p.abs().amax(-1, keepdim=True) * gs / 6)
        .clamp_max(448)
        .to(torch.float8_e4m3fn)
        .float()
    )
    d = p * torch.where(sv > 0, gs / sv, 0.0)
    table = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6], device=x.device)
    mid = (table[:-1] + table[1:]) / 2
    idx = torch.searchsorted(mid, d.abs().contiguous()).clamp_max(7)
    idx += ((idx % 2 == 1) & (d.abs() == mid[idx.clamp_max(6)]) & (idx < 7)).long()
    return (d.sign() * table[idx] * sv / gs).flatten(-2)


def check(data, b, x, idx, pr, mode):
    q1, s1, q2, s2, actual, tmp, out = b.invoke(x, idx, pr, mode=mode, check=True)
    w13, s13, g13, w2, sw2, g2, gs1, gs2 = data

    def mv(q, s, g, v):
        matrix = dequant(q[idx], s[idx]) * g[idx][..., None, None]
        return (matrix @ v.unsqueeze(-1)).squeeze(-1)

    a = dequant(q1, s1) / gs1
    gate, up = mv(w13, s13, g13, a[:, None, :]).chunk(2, -1)
    mid = torch.nn.functional.silu(gate) * up
    inter = dequant(q2, s2) / gs2
    weighted = mv(w2, sw2, g2, inter) * pr[..., None]
    y = weighted.sum(1).bfloat16()
    errors = [
        rel(a, qref(x, gs1)),
        rel(actual, mid),
        rel(inter, qref(actual, gs2)),
        rel(tmp, weighted),
        rel(out, y),
    ]
    print("correctness", len(x), mode, [round(v, 7) for v in errors])
    assert max(errors) < 0.002 and errors[1] < 3e-5 and errors[3] < 3e-5
    assert torch.equal(out, b.invoke(x, idx, pr, mode=mode))


def elapsed(ops, repeat=10):
    g = torch.cuda.CUDAGraph()
    for i in ops:
        i()
    with torch.cuda.graph(g):
        for op in ops:
            op()
    for i in range(4):
        g.replay()
    ev = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
    for e in ev:
        e.record()
        for _ in range(repeat):
            g.replay()
    torch.cuda.synchronize()
    return statistics.median(
        ev[i].elapsed_time(ev[i + 1]) * 1000.0 / (len(ops) * repeat) for i in range(3)
    )


def main():
    torch.manual_seed(14)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    data = random_bank()
    b = Bank(*data)
    for t, m in [(1, 0), (6, 0), (6, 33), (8, 101)]:
        x, idx, pr = routes(t, True)
        x[0, :16] = 0
        check(data, b, x, idx, pr, m)
    print("checks passed")
    if os.environ.get("CHECK_ONLY"):
        return
    # Eight independent, physically separate layers (over 3 GiB).
    banks = [b] + [Bank(*data) for _ in range(7)]
    results = []
    for t, grouped in [(6, True), (6, False), (4, True), (1, False)]:
        items = [routes(t, grouped) for b in banks]
        scratch = [b.invoke(*i, check=True) for b, i in zip(banks, items)]

        def measure(mode=0, stage=0):
            return round(
                elapsed(
                    [
                        (
                            lambda b=b, i=i, w=w: b.invoke(
                                *i, mode=mode, stage=stage, scratch=w
                            )
                        )
                        for b, i, w in zip(banks, items, scratch)
                    ]
                ),
                3,
            )

        gate = {i: measure(i, 2) for i in range(1, 9)}
        down = {i: measure(i << 4, 4) for i in range(1, 7)}
        mode = min(gate, key=gate.get) + (min(down, key=down.get) << 4)
        stages = {i: measure(mode, i) for i in (1, 2, 3, 4, 5)}
        us = measure(mode)
        experts = statistics.mean(len(i[1].unique()) for i in items)
        r = dict(
            t=t,
            grouped=grouped,
            unique=experts,
            gate=gate,
            down=down,
            mode=mode,
            stages=stages,
            us=us,
            default=measure(),
            effective_GBs=round(experts * 1769472 / us / 1000),
        )
        print(r)
        results.append(r)
    if name := os.getenv("FC_RESULTS"):
        (Path(os.environ["FC_HOME"]) / "artifacts" / (name + ".json")).write_text(
            json.dumps(results, indent=2)
        )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
