"""Check the alternate MTP scorer against independent matrix multiplications."""

from pathlib import Path
import os

import torch
from checkpoint import Source
from draft8 import DraftBank
from moe import Bank, fake_q
from experts_test import routes, elapsed, rel


def unpack(w, s):
    v = w.transpose(-3, -2).reshape(*s.shape, 32).float()
    return (v * s.float().unsqueeze(-1)).flatten(-2)


@torch.inference_mode()
def main():
    torch.manual_seed(281)
    torch.backends.cuda.matmul.allow_tf32 = False
    f = Source(Path(os.environ["FC_HOME"]) / "weights/model-00011-of-00011.safetensors")
    gu = f.get("mtp.layers.0.mlp.experts.gate_up_proj").cuda()
    dn = f.get("mtp.layers.0.mlp.experts.down_proj").cuda()
    q4 = Bank(gu, dn)
    q8 = DraftBank(gu, dn)
    for t in (1, 2, 4, 6, 7, 8):
        x, idx, pr = routes(t, False)
        x[0, :32] = 0
        i = idx.long()

        def reference(quant):
            a = unpack(q8.w1[i], q8.s1[i]) if quant else gu[i].float()
            b = unpack(q8.w2[i], q8.s2[i]) if quant else dn[i].float()
            v = fake_q(x) if quant else x.float()
            g, u = (a @ v[:, None, :, None]).squeeze(-1).chunk(2, -1)
            z = torch.nn.functional.silu(g) * u
            if quant:
                z = fake_q(z.flatten(0, 1)).reshape_as(z)
            y = (b @ z.unsqueeze(-1)).squeeze(-1)
            return (y * pr[:, :, None]).sum(1).bfloat16()

        ref = reference(True)
        orig = reference(False)
        for m in (0, 1, 2):
            got = q8.run(x, idx, pr, m)
            err = rel(got, ref)
            assert err < 0.003, (t, m, err)
        items = [routes(t, False) for _ in range(16)]

        def measure(bank, mode):
            return round(
                elapsed(
                    [lambda row=row: bank.run(*row, mode=mode) for row in items],
                    repeat=16,
                ),
                2,
            )

        print(
            t,
            "errors W4/W8",
            *[round(rel(b.run(x, idx, pr), orig), 5) for b in (q4, q8)],
            "us W4",
            measure(q4, 1),
            "W8",
            [measure(q8, m) for m in (0, 1, 2)],
        )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
