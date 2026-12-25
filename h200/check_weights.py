"""Offline CPU-only validation of the pinned 33 shards in the private local runtime."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import time


def verify(root, rate, tail=False):
    manifest = Path(__file__).parent / "results/Qwen4-35B-A3B.sha256"
    wanted = {}
    for line in manifest.read_text().splitlines():
        digest, name = line.split()
        if name in wanted:
            raise ValueError("duplicated entry")
        wanted[name] = digest
    names = [f"model-{i:05d}-of-00033.safetensors" for i in range(1, 34)]
    if sorted(wanted) != names:
        raise ValueError("incomplete manifest")
    model = root / "serving-new"
    index = json.loads((model / "model.safetensors.index.json").read_text())["weight_map"]
    if set(index.values()) != set(names):
        raise ValueError("wrong shard index")
    if not any("mtp" in k for k in index):
        raise ValueError("the model has no MTP weights")
    checked = {}
    for name in names[-3:] if tail else names:
        path = (model / name).resolve(strict=True)
        if not path.is_relative_to(root) or not path.is_file():
            raise ValueError("expected an isolated local copy")
        h = hashlib.sha256()
        with path.open("rb", buffering=0) as f:
            while True:
                start = time.monotonic()
                chunk = f.read(4 << 20)
                if not chunk:
                    break
                h.update(chunk)
                time.sleep(max(0, len(chunk) / (rate * 1048576) - (time.monotonic() - start)))
        if h.hexdigest() != wanted[name]:
            raise ValueError(f"checksum mismatch for {name}")
        checked[name] = h.hexdigest()
        print(name, "OK", flush=True)
    return checked


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mib-s", type=float, default=192)
    p.add_argument("--last-three", action="store_true")
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    if not 1 <= a.mib_s <= 512:
        raise ValueError("use 1 to 512 MiB/s")
    os.umask(0o077)
    data = verify(Path(__file__).resolve().parents[2], a.mib_s, a.last_three)
    if a.out:
        with a.out.open("x") as f:
            json.dump(data, f, indent=2)
    print("Verified", len(data), "shards", flush=True)
