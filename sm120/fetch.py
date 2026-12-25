"""Resumable parallel fetch of the public NVFP4 checkpoint, pinned by HF digests."""

import concurrent.futures as cf
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import time

REPO = "RadixArk/Qwen4-35B-A3B-NVFP4"
SHA = "b5e5f103d0413640b83981af5b9cb932fd0e6d53"
BLOCK = 96 << 20
label = sys.argv[1] if len(sys.argv) > 1 else "weights"
if label == "processor":
    REPO = "Qwen/Qwen3.8-27B"
    SHA = "37561816e66b5b9153b1b64c10968c18c1e6f4a0"
elif label == "dflash2":
    REPO = "incoai/Qwen4-35B-A3B-DFlash2"
    SHA = "c5a9152602aa9af9165e518f1df3aa09688217fe"
elif label != "weights":
    raise ValueError(label)
BASE = Path(label)
PARTS = Path("tmp") / ("parts" if label == "weights" else label)
manifest = Path(__file__).parent / (BASE.name + ".json")
meta = json.loads(manifest.read_bytes())
assert meta["id"] == REPO and meta["sha"] == SHA
PARTS.mkdir(parents=True, exist_ok=True)
lock = (PARTS / "lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)


def valid(f, p):
    if not p.exists() or p.stat().st_size != f["size"]:
        return False
    if "lfs" in f:
        with p.open("rb") as data:
            return hashlib.file_digest(data, "sha256").hexdigest() == f["lfs"]["sha256"]
    return (
        hashlib.sha1(b"blob %d\0" % p.stat().st_size + p.read_bytes()).hexdigest()
        == f["blobId"]
    )


def chunk(f, start, stop):
    name = f["rfilename"]
    part = PARTS / (name.replace("/", "_") + f".{start}")
    for attempt in range(10):
        n = part.stat().st_size if part.exists() else 0
        if n == stop - start:
            return part
        if n > stop - start:
            part.unlink()
            n = 0
        mirror = attempt % 4 == 3
        url = (
            f"https://hf-mirror.com/{REPO}/resolve/{SHA}/{name}"
            if mirror
            else f"https://modelscope.cn/models/{REPO}/resolve/master/{name}"
        )
        args = [
            "curl",
            "-fsSL",
            "--connect-timeout",
            "15",
            "--speed-limit",
            "64000",
            "--speed-time",
            "28",
            "--max-time",
            "240",
        ]
        if limit := os.getenv("FC_CURL_LIMIT"):
            args.extend(["--limit-rate", limit])
        args.extend(["--max-filesize", str(stop - start - n)])
        if start + n or stop < f["size"]:
            args += ["-r", f"{start + n}-{stop - 1}"]
        with part.open("ab") as out:
            result = sp.run(args + [url], stdout=out)
        if result.returncode == 0 and part.stat().st_size == stop - start:
            return part
        time.sleep(min(attempt + 1, 8))
    raise RuntimeError((name, start))


def collect(f, out, tmp, futures):
    with tmp.open("ab") as dest:
        for start, job in futures:
            part = job.result()
            assert dest.tell() == start
            with part.open("rb") as inp:
                while b := inp.read(4 << 20):
                    dest.write(b)
            dest.flush()
            part.unlink()
    if not valid(f, tmp):
        tmp.rename(tmp.with_suffix(".bad"))
        raise ValueError(out)
    tmp.replace(out)
    print(time.strftime("%H:%M:%S"), "verified", out)


def priority(f):
    # Start with the experts and the projection head for numerical comparisons
    # while downloading the embedding-only shards.
    name = f["rfilename"]
    return (
        0
        if f["size"] < 500_000_000
        else 1
        if name.startswith(("model-00006-", "model-00010-"))
        else 2,
        f["size"],
    )


with (
    cf.ThreadPoolExecutor(int(os.getenv("FC_DOWNLOADS", "7"))) as pool,
    cf.ThreadPoolExecutor(5) as checks,
):
    jobs = []
    for f in sorted(meta["siblings"], key=priority):
        name = f["rfilename"]
        if name.endswith(".py") or name.startswith(".") or name.startswith("README"):
            continue
        out = BASE / name
        assert out.resolve().is_relative_to(BASE.resolve())
        out.parent.mkdir(exist_ok=True, parents=True)
        if out.exists():
            if not valid(f, out):
                raise ValueError(out)
            continue
        tmp = out.with_suffix(out.suffix + ".part")
        n = tmp.stat().st_size if tmp.exists() else 0
        tasks = [
            (i, pool.submit(chunk, f, i, min(i + BLOCK, f["size"])))
            for i in range(n, f["size"], BLOCK)
        ]
        jobs.append(checks.submit(collect, f, out, tmp, tasks))
    for j in cf.as_completed(jobs):
        j.result()
print("all verified")
(BASE / ".verified").write_text(SHA + "\n")
