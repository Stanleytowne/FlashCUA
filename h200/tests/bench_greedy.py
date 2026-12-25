"""Validate complete matches, every mismatch position, ties, NaNs and noncontiguous logits."""

import torch
from greedy import accept
from bench_predict import latency


@torch.inference_mode()
def run():
    torch.manual_seed(355)
    for dt in (torch.float32, torch.bfloat16):
        for t in range(2, 9):
            for n in (1537, 248320):
                x = torch.randn((t, n + 16), dtype=dt, device="cuda")[:, :n]
                x[:, 123] = float("nan")
                x[0, 100] = x[0, n - 1] = float("inf")
                x[1] = 0.0
                x[1, 0] = -0.0
                reference = x.nan_to_num(nan=-float("inf"), posinf=float("inf")).argmax(-1)
                for k in range(1, t + 1):
                    drafts = torch.zeros((t,), dtype=torch.int32, device="cuda")
                    drafts[1:] = reference[:-1]
                    if k < t:
                        drafts[k] = (drafts[k] + 1) % n
                    ids, got, rej = accept(x, drafts)
                    assert got.item() == k and rej.item() == t - k
                    assert torch.equal(ids[0, :k], reference[:k])
            if t in (3, 4, 6):
                print(dt, t, "greedy us", latency(lambda: accept(x, drafts)))
    print("all acceptance, ties and NaN checks passed")


if __name__ == "__main__":
    run()
