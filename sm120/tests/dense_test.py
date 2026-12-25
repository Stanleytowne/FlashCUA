"""Compare candidate prompt projections at the engine's real prefill shapes."""

import torch
from dense import PromptProjection
from experts_test import elapsed, rel


@torch.inference_mode()
def main():
    torch.manual_seed(120)
    for n, k in ((12288, 2048), (9856, 2048), (2048, 4096)):
        w = torch.randn((n, k), dtype=torch.bfloat16, device="cuda") / k**0.5
        for mode in ("int8", "fp8"):
            try:
                module = PromptProjection(w, mode)
                for m in (512, 960, 1024, 1088, 1536, 2816):
                    x = torch.randn((m, k), dtype=w.dtype, device=w.device)
                    y = module.run(x)
                    ref = torch.nn.functional.linear(x, w)
                    err = rel(y, ref)
                    base = elapsed([lambda: torch.nn.functional.linear(x, w)])
                    cand = elapsed([lambda: module.run(x)])
                    print(
                        mode,
                        m,
                        n,
                        k,
                        "relative",
                        round(err, 6),
                        "BF16 vs quant us",
                        round(base, 1),
                        round(cand, 1),
                        round(base / cand, 2),
                    )
                    assert err < (0.023 if mode == "int8" else 0.05)
            except (RuntimeError, NotImplementedError) as exc:
                print(mode, n, "unavailable", str(exc)[:180])


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
