"""Compare one-pass INT8 Triton GEMMs with BF16 and CUTLASS FP8."""

import torch
from dense import PromptProjection, quant
from prompt_mm import run, PLANS
from experts_test import elapsed, rel


@torch.inference_mode()
def main():
    torch.manual_seed(18)
    torch.backends.cuda.matmul.allow_tf32 = False
    for n, k in ((12288, 2048), (9856, 2048), (2048, 4096)):
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") / k**0.5
        fw = PromptProjection(w, "fp8")
        wq, ws = quant(w, "int8")
        for m in (1024, 1088, 1536, 960, 2747):
            x = torch.randn((m, k), dtype=w.dtype, device=w.device)
            xq, xs = quant(x, "int8")

            def linear(plan):
                a, s = quant(x, "int8")
                return run(a, wq, s, ws, plan)

            ref = torch.nn.functional.linear(x, w)
            check = (
                (xq[:32].float() @ wq.float().T)
                * xs.view(-1, 1)[:32]
                * ws.view(-1)[None, :]
            ).bfloat16()
            timings = {}
            for plan in range(len(PLANS)):
                if n % PLANS[plan][1]:
                    continue
                y = linear(plan)
                torch.testing.assert_close(check, y[:32], atol=2e-5, rtol=0.008)
                timings[plan] = round(elapsed([lambda: linear(plan)], repeat=24), 1)
            base = elapsed([lambda: torch.nn.functional.linear(x, w)], repeat=24)
            f8 = elapsed([lambda: fw.run(x)], repeat=24)
            print(
                m,
                n,
                k,
                "err",
                round(rel(y, ref), 5),
                "BF16",
                round(base, 1),
                "FP8",
                round(f8, 1),
                "S8",
                timings,
            )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
