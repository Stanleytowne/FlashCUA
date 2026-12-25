"""Verify BF16 SiLU + gated shared MLP and time cold weights."""

import torch
from experts_test import elapsed, rel
from shared_mlp import Shared


@torch.inference_mode()
def main():
    torch.manual_seed(9280)

    def draw(n, k):
        return (torch.randn(n, k, device="cuda") / k**0.5).bfloat16()

    a, b = draw(1024, 2048), draw(2048, 512)
    sh = Shared(a, b)
    for t in range(1, 9):
        x = torch.randn(t, 2048, device="cuda").bfloat16()
        if t >= 2:
            x[-1].zero_()
        if t >= 3:
            x[1, 0:64] *= 10
        g, u = (x @ a.T).chunk(2, 1)
        mid = (torch.nn.functional.silu(g.float()) * u.float()).bfloat16()
        out = mid @ b.T
        buf = torch.empty_like(mid), torch.empty_like(x)
        errs = []
        for n1 in (4, 8, 16, 32):
            for n2 in (4, 8, 16):
                y = sh.run(x, n1, n2, scratch=buf)
                errs.append([rel(buf[0], mid), rel(y, out)])
                assert max(errs[-1]) < 0.003
        print(t, "worst", [max(z) for z in zip(*errs)])
    layers = [Shared(a, b) for _ in range(32)]
    for t in (1, 5, 6, 7, 8):
        x = torch.randn(t, 2048, device="cuda").bfloat16()
        buf = x.new_zeros((len(x), 512)), torch.empty_like(x)

        def measure(n1, n2, stage):
            return round(
                elapsed([lambda m=m: m.run(x, n1, n2, stage, buf) for m in layers]), 3
            )

        a1 = {n: measure(n, 8, 1) for n in (4, 8, 16, 32)}
        a2 = {n: measure(16, n, 2) for n in (4, 8, 16)}
        n1, n2 = min(a1, key=a1.get), min(a2, key=a2.get)
        print(t, a1, a2, "total", measure(n1, n2, 0))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
