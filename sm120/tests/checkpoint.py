"""Inspect the real expert banks before the full engine is available."""

import json
import os
from pathlib import Path
import struct

import torch
from experts_test import check
from experts import Bank
from router import route


class Source:
    def __init__(self, path):
        with path.open("rb") as f:
            size = struct.unpack("<Q", f.read(8))[0]
            self.header = json.loads(f.read(size))
        self.offset = 8 + size
        self.buf = torch.from_file(
            str(path), size=path.stat().st_size, dtype=torch.uint8
        )

    def get(self, name):
        h = self.header[name]
        s, e = h["data_offsets"]
        return (
            self.buf[self.offset + s : self.offset + e]
            .view(
                {
                    "BF16": torch.bfloat16,
                    "F32": torch.float32,
                    "U8": torch.uint8,
                    "F8_E4M3": torch.uint8,
                }[h["dtype"]]
            )
            .view(*h["shape"] or [1])
        )


def layer(source, i):
    p = f"model.language_model.layers.{i}.mlp."

    def mat(*parts):
        def load(suffix):
            return torch.stack(
                [
                    torch.cat(
                        [
                            source.get(f"{p}experts.{e}.{side}_proj.{suffix}")
                            for side in parts
                        ]
                    )
                    if len(parts) > 1
                    else source.get(f"{p}experts.{e}.{parts[0]}_proj.{suffix}")
                    for e in range(256)
                ]
            ).cuda()

        weight = load("weight")
        scale = load("weight_scale")
        alpha = load("weight_scale_2")
        if len(parts) > 1:
            assert torch.equal(alpha[:, 0], alpha[:, 1])
        return (
            weight,
            scale,
            alpha[:, 0].contiguous(),
            1 / float(load("input_scale").max()),
        )

    g = mat("gate", "up")
    d = mat("down")
    gate = torch.cat(
        [source.get(p + "gate.weight"), source.get(p + "shared_expert_gate.weight")]
    ).cuda()
    return (*g[:3], *d[:3], g[-1], d[-1]), gate


def main():
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.set_num_threads(2)
    f = Source(Path(os.environ["FC_HOME"]) / "weights/model-00010-of-00011.safetensors")
    for idx in (34, 36, 39):
        data, gate = layer(f, idx)
        b = Bank(*data)
        print("layer", idx, "scales", data[-2:])
        for t in [1, 6, 8]:
            x = torch.randn(t, 2048, device="cuda").bfloat16()
            ids, pr, _, _ = route(x, gate)
            print("distinct", len(ids.unique()))
            check(data, b, x, ids, pr, 0)
    print("passed checkpoint tests")


if __name__ == "__main__":
    main()
