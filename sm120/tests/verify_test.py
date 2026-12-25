"""Distribution check on the pinned GPU verifier, including missing draft rows.

Run many independent small-vocabulary examples on the same physical device.
Pad logits with -inf exactly like a sparse probabilistic proposal. Fully
synthetic, never used as evidence of real generation speed.
"""

from types import SimpleNamespace
import torch


@torch.inference_mode()
def main():
    from vllm.v1.worker.gpu.spec_decode.rejection_sampler_utils import rejection_sample

    torch.manual_seed(1912)
    torch.set_default_device("cuda")
    k, n, v = 5, 8192, 256

    def probabilities(values):
        a = torch.zeros(v)
        a[: len(values)] = torch.tensor(values)
        return a / a.sum()

    p = probabilities([0.38, 0.26, 0.24, 0.12, 0])
    q = probabilities([0.52, 0.20, 0.16, 0, 0.12])
    count = 12
    logits = p.log().expand(n * (k + 1), v).contiguous()
    cache = SimpleNamespace(
        values=(0.75 * q.log()).expand(n, k, v).contiguous(), row_mapping=None
    )
    idx = torch.arange(n, dtype=torch.int32)
    cu = torch.arange(n + 1, dtype=torch.int32) * (k + 1)
    pos = torch.arange(k + 1, dtype=torch.int32).repeat(n)
    offsets = idx.repeat_interleave(k + 1)
    temp = torch.ones(n)
    for block in (False, True):
        joint = torch.zeros(25)
        emitted = 0
        for i in range(count):
            inp = torch.multinomial(q, n * (k + 1), replacement=True).int()
            seed = torch.randint(1, 2**55, (n,), dtype=torch.int64)
            out, taken = rejection_sample(
                logits,
                cache,
                inp,
                cu,
                (pos + 256).long(),
                idx,
                offsets,
                pos,
                temp,
                seed,
                k,
                use_block_verification=block,
                draft_temperature=temp * 0.75,
            )
            assert ((taken > 0) & (taken <= k + 1)).all()
            active = pos.view(n, -1) < taken[:, None]
            assert ((out[active] >= 0) & (out[active] < 4)).all()
            emitted += int(taken.sum())
            # If only a single token was returned, complete this IID two-token
            # prefix with a draw from p. This avoids conditioning on acceptance.
            second = torch.where(
                taken >= 2, out[:, 1], torch.multinomial(p, n, replacement=True)
            )
            joint += torch.bincount(out[:, 0] * 5 + second, minlength=25)
        freq = joint.reshape(5, 5) / (count * n)
        diff = (freq - torch.outer(p[:5], p[:5])).abs()
        print(
            "block",
            block,
            "n",
            count * n,
            "max error",
            float(diff.max()),
            "TV",
            float(diff.sum() * 0.5),
            "mean tokens per call",
            emitted / count / n,
        )
        assert diff.max() < 0.008 and diff.sum() < 0.03


if __name__ == "__main__":
    main()
