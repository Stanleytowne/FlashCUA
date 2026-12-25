"""Inspect register packing and cache-cold latency with real attention projections."""

import os
from pathlib import Path

import torch

from checkpoint import Source
from compact import Narrow, quantize
from skinny import Weights
from experts_test import elapsed


def projections():
    src = Source(
        Path(os.environ["FC_HOME"]) / "weights/model-00010-of-00011.safetensors"
    )

    def cat(layer, typ, *keys):
        return torch.cat(
            [
                src.get(f"model.language_model.layers.{layer}.{typ}_attn.{k}.weight")
                for k in keys
            ]
        ).cuda()

    yield cat(36, "linear", "in_proj_qkv", "in_proj_z")
    yield cat(39, "self", "q_proj", "k_proj", "v_proj", "indexer.index_qk_proj")
    yield cat(36, "linear", "out_proj")


def reference(w, bits):
    codes, s = quantize(w, bits)
    return (codes.float() * s.half().float()).reshape_as(w)


@torch.inference_mode()
def main():
    torch.manual_seed(954)
    torch.backends.cuda.matmul.allow_tf32 = False
    for w in projections():
        n, k = w.shape
        # Physical memory accessed per replay is at least 256 MiB.
        count = (512 * 1024 * 1024 + n * k - 1) // (n * k)
        x = torch.randn(8, k, device="cuda").bfloat16()
        x[0, 0:64].zero_()
        x[1, 0] = 12
        xs = [x[:6].clone() for _ in range(count)]
        ref = torch.nn.functional.linear(x.float(), w.float())

        def err(y, z):
            return float((y.float() - z).norm() / z.norm())

        def timing(layers, mode):
            return round(
                elapsed(
                    [lambda f=f, r=r: f.run(r, mode) for f, r in zip(layers, xs)],
                    repeat=12,
                ),
                3,
            )

        before = [Weights(w) for _ in xs]
        mode = 1 if k == 2048 else 2
        print(
            n, k, "s8", timing(before, mode), round(err(before[0].run(x, mode), ref), 5)
        )
        del before
        for bits in (4, 6, 8):
            layer = Narrow(w, bits)
            expect = torch.nn.functional.linear(reference(x, 8), reference(w, bits))
            for t in (1, 2, 3, 4, 5, 6, 7, 8):
                for m in (4, 8, 16):
                    y = layer.run(x[:t], m)
                    diff = err(y, expect[:t])
                    assert diff < 0.003, (n, k, bits, m, t, diff)
            layers = [layer] + [Narrow(w, bits) for _ in xs[1:]]
            print(
                n,
                k,
                bits,
                [timing(layers, m) for m in (4, 8, 16)],
                round(err(y, ref), 6),
            )
            del layers
    print("all sizes verified")


if __name__ == "__main__":
    with torch.cuda.stream(torch.cuda.Stream()):
        main()
