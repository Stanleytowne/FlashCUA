"""Numerical checks for fused routing and microbenchmarks on the same weights."""

import torch
from experts_test import random_bank, Bank, elapsed
from router import route


def ref(layer, x, check=False):
    ids, prob, gate, logits = route(x, layer.gate)
    y = layer.invoke(x, ids, prob, check=check)
    return (y, ids, prob, gate, logits) if check else (y, gate)


@torch.inference_mode()
def main():
    torch.manual_seed(727)
    data = random_bank()
    layers = [Bank(*data) for _ in range(8)]
    for layer in layers:
        layer.gate = (torch.randn(257, 2048, device="cuda") / 45.25).bfloat16()
    for t in range(1, 9):
        for i, layer in enumerate(layers):
            x = torch.randn(t, 2048, device="cuda").bfloat16()
            if i == 0:
                x[0].zero_()  # tie, including zero quantization scale
            if i == 1:
                x[-1, :16].zero_()
                x[0, 32:48] *= 22
            base = ref(layer, x, True)
            for tile in {0, 2, 4, t}:
                fused = layer.with_router(x, tile=tile, check=True)
                for a, b in zip((*base[0], *base[1:]), (*fused[0], *fused[1:])):
                    torch.testing.assert_close(a, b, rtol=0, atol=0)
    print("8 sizes x 8 banks, all routed intermediates and outputs identical")
    for t in (4, 5, 6, 7, 8):
        xs = [torch.randn(t, 2048, device="cuda").bfloat16() for _ in layers]

        def measure(m):
            return round(
                elapsed(
                    [
                        lambda b=b, x=x: (
                            ref(b, x) if m < 0 else b.with_router(x, tile=m)
                        )
                        for x, b in zip(xs, layers)
                    ],
                    repeat=24,
                ),
                2,
            )

        print(t, [(m, measure(m)) for m in (-1, 0, 2, 3, 4, t, -1, 0)])


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
