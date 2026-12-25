"""Equivalence and cache-cold timing for the routed tensor-core kernels."""

import os
import statistics
import torch

from experts_test import random_bank, routes, check, elapsed, Bank


@torch.inference_mode()
def run():
    torch.manual_seed(921)
    torch.backends.cuda.matmul.allow_tf32 = False
    data = random_bank()
    layer = Bank(*data)
    for t in range(1, 9):
        for grouped in [False, True]:
            x, ids, pr = routes(t, grouped)
            if grouped and t % 2 == 0:
                ids[:] = ids[0].clone()
                x[0, 64:80] = 0
            if t in (2, 6, 8):
                check(data, layer, x, ids, pr, 256)
            ref = layer.invoke(x, ids, pr, mode=0x32, check=True)
            for mode in (0x111, 0x132, 0x143, 0x124):
                result = layer.invoke(x, ids, pr, mode=mode, check=True)
                for a, b in zip(ref, result):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
    print("grouped checks passed")
    if os.getenv("CHECK_ONLY"):
        return
    layers = [layer] + [Bank(*data) for _ in range(7)]
    for t in (4, 6, 8):
        for bias in (0.0, 1.25, 2.0, 4.0):
            requests = []
            for _ in layers:
                x = torch.randn(t, 2048, device="cuda").bfloat16()
                v, ids = (
                    torch.randn(t, 256, device="cuda")
                    + torch.randn(1, 256, device="cuda") * bias
                ).topk(8, 1)
                requests.append((x, ids.int(), v.softmax(1)))
            count = statistics.mean(len(ids.unique()) for x, ids, pr in requests)

            def measure(mode):
                return elapsed(
                    [
                        lambda b=b, r=r: b.invoke(*r, mode=mode)
                        for b, r in zip(layers, requests)
                    ],
                    repeat=10,
                )

            cases = {
                m: round(measure(m), 2)
                for m in (0, 0x111, 0x122, 0x132, 0x133, 0x143, 0x144, 0x131)
            }
            print("t", t, "unique", count, "timings", cases)


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        run()
