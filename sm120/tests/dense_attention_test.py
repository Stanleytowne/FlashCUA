"""Compare BF16 noncausal SDPA on random 72-channel tensors only."""

import torch
from torch.nn.attention import sdpa_kernel, SDPBackend
from experts_test import elapsed, rel


@torch.inference_mode()
def main():
    torch.manual_seed(1184)
    for t in (3680, 448):
        x = torch.randn(1, t, 3, 16, 72, device="cuda", dtype=torch.bfloat16)
        q, k, v = (s.transpose(1, 2) for s in x.unbind(2))

        def run():
            return torch.nn.functional.scaled_dot_product_attention(q, k, v)

        with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
            ref = run()
        for choice in (
            SDPBackend.FLASH_ATTENTION,
            SDPBackend.CUDNN_ATTENTION,
            SDPBackend.EFFICIENT_ATTENTION,
        ):
            with sdpa_kernel(choice):
                try:
                    y = run()
                except RuntimeError as e:
                    print(t, choice.name, str(e)[:128])
                    continue
                err = rel(y, ref)
                time = elapsed([run] * 5, repeat=12)
                print(t, choice.name, "us", round(time, 3), "err", round(err, 6))
                assert err < 0.008


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
