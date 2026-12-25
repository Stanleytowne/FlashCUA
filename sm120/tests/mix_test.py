"""Real checkpoint HC matrices, cold in L2. Compare on the same normalized inputs."""

import json
import os
from pathlib import Path

import torch
from torch.nn.functional import silu, pad
from checkpoint import Source
from experts_test import rel, elapsed
from fastmix import MixedCluster, quantize
from hc import Cluster


def values(i):
    root = Path(os.environ["FC_HOME"]) / "weights"
    index = json.loads((root / "model.safetensors.index.json").read_text())[
        "weight_map"
    ]
    prefix = f"model.language_model.layers.{i}.attn_hyper_connection."

    def get(key):
        k = prefix + key + ".weight"
        return Source(root / index[k]).get(k).cuda()

    down = pad(
        torch.cat((get("input_mix_weight_down"), get("block_inject_weight")), 0),
        (0, 0, 0, 12),
    )
    return down, get("input_mix_weight_up"), get("hc_norm")


def reference(x, d, u, grouped=False):
    def lin(x, w):
        q, s = quantize(w)
        return ((x.half().float() @ (q.float() - 128).T) * s).bfloat16()

    if grouped:
        q, s = quantize(d[:256].view(-1, 1024))
        dq = ((q.float() - 128) * s[:, None]).view(256, 8192)
        a = torch.cat(
            [x.half().float() @ dq.T, x.float() @ d[256:].float().T], 1
        ).bfloat16()
    else:
        a = lin(x, d)
    low = silu(a[:, :256].float() / 4).bfloat16()
    up = lin(low, u).float().sigmoid()
    mix = ((up * x.float()).view(len(x), 4, 2048).sum(1) / 4).bfloat16()
    return mix, a[:, 256:260], low


@torch.inference_mode()
def main():
    torch.manual_seed(16)
    torch.backends.cuda.matmul.allow_tf32 = False
    for layer in (2, 12, 25, 39):
        d, u, norm = values(layer)
        grouped = os.getenv("FC_MIX8") == "2"
        m = MixedCluster(d, u, grouped)
        baseline = Cluster(d, u)
        for t in (1, 3, 6, 8):
            x = (torch.randn(t, 8192, device="cuda") * (norm.float() + 1)).bfloat16()
            y = reference(x, d, u, grouped)
            ref = baseline.run(x)
            for mode in range(6):
                z = m.run(x, mode)
                diffs = [rel(a, b) for a, b in zip(z, y)]
                assert max(diffs) < 0.002, (layer, t, mode, diffs)
                if grouped:
                    assert torch.equal(baseline.run(x, mode)[1], z[1])
            print(
                "layer",
                layer,
                "t",
                t,
                "vs BF16",
                *[round(rel(a, b), 5) for a, b in zip(z, ref)],
            )
    base = [Cluster(d, u) for _ in range(36)]
    fast = [MixedCluster(d, u, grouped) for _ in range(36)]
    for t in (1, 4, 6, 8):
        x = torch.randn(t, 8192, device="cuda", dtype=torch.bfloat16)
        for label, items in (("bf16", base), ("W8A16", fast)):
            print(
                label,
                t,
                [
                    round(
                        elapsed([lambda c=c: c.run(x, mode) for c in items], repeat=25),
                        3,
                    )
                    for mode in range(6)
                ],
            )


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
