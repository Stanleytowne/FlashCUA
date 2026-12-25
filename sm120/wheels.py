"""Fetch a pinned set of PyPI Linux wheels in small, resumable ranges."""

from concurrent.futures import ThreadPoolExecutor
import fcntl
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import shutil
import subprocess as sp
import sys
import time
from urllib.parse import unquote

folder = Path("downloads/wheels")
folder.mkdir(parents=True, exist_ok=True)
lock = (folder / "lock").open("w")
fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
pieces = Path("tmp/wheels")
pieces.mkdir(parents=True, exist_ok=True)
chunk_size = 12 << 20
origins = (
    "https://pypi.tuna.tsinghua.edu.cn/",
    "https://mirrors.cloud.tencent.com/pypi/",
    "https://mirrors.aliyun.com/pypi/",
    "https://files.pythonhosted.org/",
)
pw = Path(
    f"env/lib/python{sys.version_info.major}.{sys.version_info.minor}/site-packages"
)


def reuse(key):
    name, version = key.split("==")
    if not (name.startswith("nvidia-") and pw.is_dir()):
        return False
    try:
        dist = metadata.distribution(name)
    except metadata.PackageNotFoundError:
        return False
    if dist.version != version or not dist.files:
        return False
    for relative in dist.files:
        if ".." in relative.parts or relative.is_absolute():
            raise ValueError(relative)
    for relative in dist.files:
        if relative.suffix == ".pyc":
            continue
        source = dist.locate_file(relative)
        destination = pw / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not source.is_file():
            raise ValueError(source)
        if (
            not destination.exists()
            or destination.stat().st_size != source.stat().st_size
        ):
            shutil.copyfile(source, destination)
            shutil.copymode(source, destination)
    return True


def size(path):
    return path.stat().st_size if path.exists() else 0


def chunk(tail, part, a, b, idx):
    for retry in range(16):
        if size(part) > b - a:
            part.unlink()
        n = size(part)
        if n == b - a:
            return part
        src = origins[(idx + retry) % 3] if retry % 5 != 4 else origins[-1]
        with part.open("ab") as f:
            sp.run(
                [
                    "curl",
                    "--connect-timeout",
                    "12",
                    "--speed-limit",
                    "4096",
                    "--speed-time",
                    "30",
                    "--max-time",
                    "240",
                    "-r",
                    f"{a + n}-{b - 1}",
                    "-sfL",
                    "--max-filesize",
                    str(b - a - n),
                    src + tail,
                ],
                stdout=f,
            )
        if size(part) == b - a:
            return part
        time.sleep(min(4, retry / 2))
    raise OSError(part)


def verify(path, sha):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest() == sha


def task(record, pool, idx):
    key, url, digest, total = record
    assert url.startswith("https://files.pythonhosted.org/packages/")
    tail = url.split("org/", 1)[1]
    dest = folder / unquote(url.split("/")[-1])
    if not dest.name.endswith(".whl"):
        raise ValueError(key)
    if dest.exists() and verify(dest, digest):
        return
    part = dest.with_suffix(".part")
    if size(part) > total:
        part.unlink()
    jobs = []
    for a in range(size(part), total, chunk_size):
        jobs.append(
            (
                a,
                pool.submit(
                    chunk,
                    tail,
                    pieces / (dest.name + "." + str(a)),
                    a,
                    min(total, a + chunk_size),
                    idx + len(jobs),
                ),
            )
        )
    with part.open("ab") as out:
        for a, job in jobs:
            p = job.result()
            assert a == out.tell()
            with p.open("rb") as f:
                shutil.copyfileobj(f, out, 1 << 20)
            out.flush()
            p.unlink()
    if not verify(part, digest):
        part.rename(part.with_suffix(".bad"))
        raise ValueError(key)
    part.replace(dest)
    print(time.strftime("%T"), "verified", key)


if __name__ == "__main__":
    records = json.load(open(sys.argv[1]))
    todo = []
    for record in records:
        if reuse(record[0]):
            print("reuse", record[0])
        else:
            todo.append(record)
    print("to fetch", len(todo), sum(i[-1] for i in todo))
    errors = []
    with (
        ThreadPoolExecutor(int(os.environ.get("FC_WHEEL_WORKERS", "8"))) as large,
        ThreadPoolExecutor(3) as small,
        ThreadPoolExecutor(12) as submitters,
    ):
        q = [
            submitters.submit(task, r, large if r[-1] > chunk_size else small, i)
            for i, r in enumerate(todo)
        ]
        for f in q:
            try:
                f.result()
            except Exception as exc:
                errors.append(str(exc))
    if errors:
        raise RuntimeError(errors)
    print("all wheels verified")
