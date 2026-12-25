"""Compare joint BF16 projection with the exact routing and all NVFP4 buffers."""

import torch
from experts_test import elapsed, random_bank, Bank, rel
from shared_mlp import Shared


@torch.inference_mode()
def main():
    torch.manual_seed(38197)
    data = random_bank()
    layers = []
    for _ in range(12):
        b = Bank(*data)

        def draw(n, k):
            return (torch.randn(n, k, device="cuda") / k**0.5).bfloat16()

        b.gate = draw(257, 2048)
        s = Shared(draw(1024, 2048), draw(2048, 512), b.gate)
        layers.append((b, s))
    alt = torch.cuda.Stream()
    diffs = [0, 0, 0]
    for t in range(1, 9):
        for i, (b, s) in enumerate(layers):
            x = torch.randn(t, 2048, device="cuda").bfloat16()
            if not i:
                x[-1] = 0
            orig = b.with_router(x, check=True)
            for a, d in [(8, 4), (16, 4), (16, 8), (32, 8)]:
                packed, ids, prob, gate, logits, z = s.joint(
                    b, x, first=a, second=d, check=True
                )
                diffs[0] += int((ids != orig[1]).sum())
                diffs[1] += int((logits != orig[4]).sum())
                diffs[2] += logits.numel()
                assert torch.equal(z, s.run(x, a, d))
                assert rel(logits, orig[4]) < 0.002
                assert rel(gate, orig[3]) < 0.008
                torch.testing.assert_close(
                    prob,
                    logits.float().gather(1, ids.long()).softmax(1),
                    rtol=2e-5,
                    atol=2e-6,
                )
                if torch.equal(ids, orig[1]) and torch.equal(prob, orig[2]):
                    for u, v in zip(packed, orig[0]):
                        torch.testing.assert_close(u, v, rtol=0, atol=0)
                else:
                    exact = b.invoke(x, ids, prob, check=True)
                    for u, v in zip(packed, exact):
                        torch.testing.assert_close(u, v, rtol=0, atol=0)
    print("routing id differences, logit differences, logits", diffs)
    for t in (4, 5, 6, 7, 8):
        x = [torch.randn(t, 2048, device="cuda").bfloat16() for _ in layers]

        def call(k, a, d):
            b, s = layers[k]
            if a > 0:
                return s.joint(b, x[k], first=a, second=d)
            if a < 0:
                main = torch.cuda.current_stream()
                alt.wait_stream(main)
                with torch.cuda.stream(alt):
                    y = s.run(x[k])
                z = b.with_router(x[k])
                main.wait_stream(alt)
                return z, y
            return b.with_router(x[k])

        def measure(a, d):
            return round(
                elapsed([lambda i=i: call(i, a, d) for i in range(len(x))], repeat=18),
                3,
            )

        print(
            t,
            [
                (a, d, measure(a, d))
                for a, d in [
                    (0, 0),
                    (-1, 0),
                    (8, 4),
                    (16, 4),
                    (16, 8),
                    (32, 8),
                    (-1, 0),
                    (0, 0),
                ]
            ],
        )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
