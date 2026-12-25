"""Measure weight fit on real weights and exercise both endpoints with the signed format."""

import json
import os
from pathlib import Path
import torch
from safetensors import safe_open
from moe import pack, unpack


def verify(w):
    z = w.float().unflatten(-1, (-1, 32))
    first = unpack(*pack(w, method="max")).unflatten(-1, (-1, 32))
    new = w.clone()
    q, sc = pack(new, update=True, method="fit")
    assert (sc != 0).all() and torch.isfinite(sc).all()
    second = unpack(q, sc)
    assert torch.equal(new, second.bfloat16())
    err = (z - first).square().sum(-1)
    err2 = (z - second.unflatten(-1, (-1, 32))).square().sum(-1)
    assert (err2 <= err * 1.0001 + 1.0e-12).all(), (err2 - err).max()
    return dict(
        groups=sc.numel(),
        negative_fraction=round((sc < 0).float().mean().item(), 4),
        sse_over_max=round(err2.sum().item() / max(1.0e-20, err.sum().item()), 6),
    )


@torch.inference_mode()
def run():
    torch.manual_seed(650)
    w = torch.randn(3, 127, 2048, device="cuda", dtype=torch.bfloat16)
    w[0, 0].zero_()
    w[0, 1].fill_(0.01)
    w[0, 2].fill_(-0.02)
    w[0, 3].mul_(0.0000001)
    print("random", verify(w))
    model = Path(os.environ["FC_HOME"]) / "serving-new"
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    names = [next(k for k in index if k.endswith("lm_head.weight"))]
    names.extend(
        "model.language_model.layers." + str(i) + ".mlp.experts." + p
        for i in (0, 19, 39)
        for p in ("gate_up_proj", "down_proj")
    )
    for n in names:
        with safe_open(model / index[n], framework="pt", device="cpu") as f:
            w = f.get_slice(n)[: (4096 if "lm_head" in n else 4)].contiguous().cuda()
        if w.ndim == 2:
            w = w[None]
        print(n, verify(w))


if __name__ == "__main__":
    run()
