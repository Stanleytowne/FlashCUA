"""Time the actual LM projection, and compare top-20 scores for synthetic inputs."""

import os
from pathlib import Path

import torch

from checkpoint import Source
from experts_test import elapsed
from head import Refined, metrics


def check_w4(w):
    from moe import pack, unpack, fake_q
    from shortlist import Packed

    rows = w[:4096]
    q, s = pack(rows[None], method="fit")
    ref = unpack(q, s)[0]
    module = Packed(rows)
    for t in (1, 3, 6, 8):
        x = torch.randn(t, 2048, device=w.device, dtype=w.dtype)
        x[0, 0:32] = 0
        expect = torch.nn.functional.linear(fake_q(x), ref)
        for mode in range(3):
            got = module.run(x, mode)
            rel = (got.float() - expect).norm() / expect.norm()
            print("W4 matmul relative error", t, mode, float(rel))
            assert rel < 0.003


@torch.inference_mode()
def main():
    torch.manual_seed(18)
    torch.backends.cuda.matmul.allow_tf32 = False
    path = Path(os.environ["FC_HOME"]) / "weights/model-00010-of-00011.safetensors"
    w = Source(path).get("lm_head.weight").cuda()
    inp = torch.randn((192, 2048), device="cuda")
    X = torch.cat([inp, inp + w[2048:2240].float() * 2], 0).bfloat16()
    bits = int(os.getenv("FC_TEST_BITS", "8"))
    if bits == 4:
        check_w4(w)
    head = Refined(w, rows=0, bits=bits)
    timings = {}
    for t in (1, 6, 8):
        x = X[:t]
        timings[t] = [elapsed([lambda: torch.nn.functional.linear(x, w)])]
        for mode in range(3):
            head.mode = mode
            timings[t].append(elapsed([lambda: head(x)]))
        print(f"BF16 and INT{bits} modes (us)", t, [round(s, 2) for s in timings[t]])
    head.mode = min(range(3), key=lambda mode: timings[6][mode + 1])
    print("mode", head.mode)
    configs = (
        (
            (False, 0),
            (False, 128),
            (False, 256),
            (True, 128),
            (True, 256),
        )
        if bits == 8
        else [(True, k) for k in (0, 128, 256, 512, 1024, 2048, 4096)]
    )
    for flash, rows in configs:
        head.rows, head.flash = rows, flash
        total = torch.zeros(4, device="cuda")
        for x in X.split(6):
            ref = torch.nn.functional.linear(x, w)
            y = head(x)
            total += metrics(y, ref)
            if rows:
                # Candidate recomputation must match the full BF16 head up to
                # small floating-point rounding differences.
                top = torch.topk(ref, 20)[0]
                check = torch.topk(y, 20)[0]
                assert torch.isfinite(check).all()
                if bits == 8 or rows >= 2048:
                    torch.testing.assert_close(top, check, rtol=0.015, atol=0.05)
        n, match, recall, tv = total.tolist()
        ms = [elapsed([lambda: head(X[:t])]) for t in (1, 6, 8)]
        print(
            f"fi={flash} refine={rows} n={int(n)} top1={match / n:.6f} recall20={recall / n:.6f} tv={tv / n:.6f} us={[round(s, 1) for s in ms]}"
        )


if __name__ == "__main__":
    main()
