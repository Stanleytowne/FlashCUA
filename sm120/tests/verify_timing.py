"""Time actual vLLM verification kernels. Check accepted rows at fixed seeds."""

from types import SimpleNamespace

import torch

from experts_test import elapsed
from verification import sized


def fixture(n, k, v, missing):
    # 20 possible target words; the proposal has a wider support and can
    # entirely miss one of them. No fixed synthetic acceptance rates.
    p = torch.full((n, k + 1, v), -torch.inf)
    d = p[:, :k].clone()
    indices = (torch.randint(0, v, (n, k + 1, 1)) + torch.arange(2048) * 121) % v
    z = torch.randn(n, k + 1, 20) * 2
    p.scatter_(-1, indices[:, :, :20], z)
    d.scatter_(-1, indices[:, :k], torch.randn(n, k, 2048) - 7.0)
    d.scatter_(-1, indices[:, :k, :20], z[:, :k] + torch.randn(n, k, 20) * 0.5)
    if missing:
        d.scatter_(-1, indices[:, :k, :2], -torch.inf)
    x = torch.multinomial((d / 0.75).flatten(0, 1).softmax(-1), 1).view(n, k)
    draft = torch.nn.functional.pad(x, (1, 0)).int().flatten()
    idx = torch.arange(n, dtype=torch.int32)
    cu = torch.arange(n + 1, dtype=torch.int32) * (k + 1)
    pos = torch.arange(k + 1, dtype=torch.int32).repeat(n)
    seeds = torch.randint(1, 2**52, (n,), dtype=torch.int64)
    return (
        p.view(-1, v),
        SimpleNamespace(values=d, row_mapping=None),
        draft,
        cu,
        (pos + 1152).long(),
        idx,
        idx.repeat_interleave(k + 1),
        pos,
        torch.ones(n),
        seeds,
        k,
    )


@torch.inference_mode()
def main():
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import (
        rejection_sample as verify,
    )

    torch.manual_seed(791)
    torch.set_default_device("cuda")
    k, v = 5, 248320
    a = [fixture(1, k, v, i % 2) for i in range(8)]
    large = [fixture(48, k, v, m) for m in (False, True)]
    for block in (True, False):

        def run(f, args):
            return f(
                *args,
                use_block_verification=block,
                draft_temperature=args[8] * 0.75,
                skip_masked_vocab_blocks=True,
            )

        def samples(f):
            out = []
            for args in large:
                z, n = run(f, args)
                out.append(
                    (z.masked_fill(torch.arange(k + 1)[None] >= n[:, None], -1), n)
                )
            return out

        ref = samples(verify)
        for vb, rs in [
            (8192, 1024),
            (4096, 1024),
            (2048, 1024),
            (1024, 1024),
            (512, 1024),
            (2048, 512),
            (2048, 256),
            (2048, 2048),
            (1024, 512),
            (1024, 256),
        ]:
            f = sized(verify, vb, rs)
            got = samples(f)
            mismatch = sum(
                int((x != y).any(dim=-1).sum()) for (x, _), (y, _) in zip(ref, got)
            )
            time = elapsed([lambda args=args: run(f, args) for args in a], repeat=20)
            print("verify", block, vb, rs, "disagree", mismatch, "us", round(time, 3))


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
