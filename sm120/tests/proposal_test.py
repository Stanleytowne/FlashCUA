"""Numerical checks and bandwidth tests for a single MTP proposal."""

import json
import os
from pathlib import Path
import torch
from experts_test import elapsed
from proposal import Proposal


def run():
    torch.manual_seed(828)
    torch.backends.cuda.matmul.allow_tf32 = False
    weight = Path(os.environ["FC_HOME"]) / "weights/model-00010-of-00011.safetensors"
    if weight.is_file():
        import struct

        with weight.open("rb") as f:
            header_size = struct.unpack("<Q", f.read(8))[0]
            desc = json.loads(f.read(header_size))["lm_head.weight"]
        assert desc["shape"] == [248320, 2048] and desc["dtype"] == "BF16"
        lo, hi = desc["data_offsets"]
        fd = torch.from_file(
            str(weight), size=weight.stat().st_size // 2, dtype=torch.bfloat16
        )
        w = (
            fd[(8 + header_size + lo) // 2 : (8 + header_size + hi) // 2]
            .reshape(248320, -1)
            .cuda()
        )
        print("checkpoint rows")
    else:
        w = (
            torch.randn(248320, 2048, device="cuda", dtype=torch.bfloat16) * 0.017
        ).contiguous()
        print("random weights")
    x = torch.randn((1, 2048), device="cuda", dtype=w.dtype)
    x[0, 7] = 6
    ref = x @ w.T
    for group, c, levels in [
        (64, 2048, 2),
        (128, 1024, 2),
        (32, 1024, 2),
        (64, 2048, 4),
        (128, 1024, 4),
        (128, 128, 4),
        (0, 4096, 2),
        (0, 8192, 2),
        (0, 16384, 2),
    ]:
        p = Proposal(w, c, c, group, levels)
        o = p.run(x)
        rows = p.rows[p.rows >= 0].long()
        assert rows.unique().numel() == len(rows)
        assert torch.isfinite(o).sum() == len(rows)
        assert torch.isneginf(o).sum() + len(rows) == w.shape[0]
        err = (o[0, rows] - ref[0, rows]).abs()
        print(
            group,
            c,
            levels,
            len(rows),
            "error",
            float(err.max()),
            "count",
            int((err != 0).sum()),
        )
        torch.testing.assert_close(o[0, rows], ref[0, rows], rtol=1e-2, atol=0.0003)
        if group:
            w1 = w[:128].float()
            xq = (x.float() * 127 / x.abs().max().float()).round()
            if levels == 2:
                codes = (w1 > 0).float() * 2 - 1
            else:
                s = w1.abs().mean(-1, keepdim=True) * 0.615
                for _ in range(2):
                    codes = ((w1 > 0).float() * 2 - 1) * (1 + 2 * (w1.abs() >= 2 * s))
                    s = (w1 * codes).sum(-1, keepdim=True) / codes.square().sum(
                        -1, keepdim=True
                    )
                torch.testing.assert_close(s[:, 0], p.scale[:128])
                assert torch.equal(codes.sign(), torch.where(w1 > 0, 1.0, -1.0))
            pred = codes @ xq.T
            torch.testing.assert_close(
                p.scores[:128] / p.scale[:128], pred.flatten(), rtol=1e-5, atol=0.001
            )
        assert torch.equal(o, p.run(x))
        micros = elapsed([lambda: p.run(x)] * 8)
        hits = 0
        torch.manual_seed(2241)
        for j in range(96):
            z = torch.randn_like(x)
            if j % 2:
                z += w[113001 + j] * (0.13 / w[113001 + j].float().std())
            full = (z @ w.T).argmax()
            hits += int(p.run(z).argmax() == full)
        print("us", round(micros, 3), "random-query top1 recall", hits, "/96")
    print("all BF16 us", round(elapsed([lambda: x @ w.T] * 4), 3))
    print("checks passed")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
