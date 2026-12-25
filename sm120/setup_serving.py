"""Construct the original Live processor/model split after verifying the inputs."""

import json
from pathlib import Path
from collections import Counter
import sys


def stage(home, metadata_only=False):
    out = home / "serving-new"
    out.mkdir(mode=0o700, exist_ok=True)
    bundles = {}
    for label in ("weights", "processor"):
        d = home / label
        manifest = json.loads(Path(__file__).with_name(label + ".json").read_text())
        if (not metadata_only or label == "processor") and (
            d / ".verified"
        ).read_text().strip() != manifest["sha"]:
            raise ValueError(f"unverified {d}")
        bundles[label] = manifest["sha"]
        for f in manifest["siblings"]:
            name = f["rfilename"]
            if (
                label == "weights"
                and name
                not in (
                    "config.json",
                    "generation_config.json",
                    "hf_quant_config.json",
                    "model.safetensors.index.json",
                )
                and not name.endswith(".safetensors")
            ):
                continue
            if metadata_only and name.endswith(".safetensors"):
                continue
            p = d / name
            if not p.is_file() or p.stat().st_size != f["size"] or p.parent != d:
                raise ValueError(p)
            link = out / name
            if not link.exists():
                link.symlink_to("../" + label + "/" + name)
            if link.resolve() != p.resolve():
                raise ValueError(f"stale link for {link}")
    cfg = json.loads((out / "config.json").read_text())
    layers = cfg["quantization_config"]["quantized_layers"]
    alg = Counter(
        v["quant_algo"] for k, v in layers.items() if k.endswith("mlp.experts")
    )
    assert alg["NVFP4"] >= 40 and len(alg) == 1
    index = json.loads((out / "model.safetensors.index.json").read_text())
    if not metadata_only:
        assert set(f.name for f in out.glob("*.safetensors")) == set(
            index["weight_map"].values()
        )
    ids = {
        k["content"]: k["id"]
        for k in json.loads((out / "tokenizer.json").read_text())["added_tokens"]
    }
    for name, tid in [
        ("im_start", 248045),
        ("im_end", 248046),
        ("vision_start", 248053),
        ("vision_end", 248054),
        ("image_pad", cfg["image_token_id"]),
    ]:
        assert ids[f"<|{name}|>"] == tid
    print(f"verified {dict(alg)} and Live token ids", bundles)
    if not metadata_only:
        (out / ".ready").write_text(json.dumps(bundles))


if __name__ == "__main__":
    stage(Path(__file__).resolve().parents[2], "--metadata-only" in sys.argv)
