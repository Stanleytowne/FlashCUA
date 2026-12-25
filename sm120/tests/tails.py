"""Measure short SSH response latency with a tail of known size.

Use only random bytes. A Unix echo fixture emits the header and the test tail
in one write. Count the time to get the response (48 bytes) independently of
the time required to drain the tail. No user content or GPU access.
"""

import argparse
from collections import defaultdict
from contextlib import contextmanager
from hashlib import sha256
import json
import os
from pathlib import Path
import random
import re
import socket
import struct
import time


HEADER = struct.Struct("!II")
CLOCKS = struct.Struct("!QQ")


@contextmanager
def listener(job):
    path = Path(__file__).resolve().parents[3] / "run" / (job + ".sock")
    with socket.socket(socket.AF_UNIX) as sock:
        sock.bind(str(path))
        try:
            sock.listen(1)
            sock.settimeout(90)
            conn, _ = sock.accept()
            with conn:
                conn.settimeout(15)
                yield conn
        finally:
            path.unlink(missing_ok=True)


def serve(job):
    with listener(job) as peer, peer.makefile("rb") as f:
        while header := f.read(HEADER.size):
            a = time.monotonic_ns()
            n, extra = HEADER.unpack(header)
            assert 0 < n <= 2**20 and 0 <= extra <= 16384
            data = f.read(n)
            assert len(data) == n
            digest = sha256(data).digest()
            peer.sendall(digest + CLOCKS.pack(a, time.monotonic_ns()) + bytes(extra))


def summary(rows):
    from metrics import dist

    offset = (
        max(c - d for _, _, _, _, _, c, d, _ in rows)
        + min(b - a for _, _, _, a, b, _, _, _ in rows)
    ) * 0.5
    records = defaultdict(list)
    for _, n, pad, a, b, c, d, e in rows:
        records[pad].append(
            (
                (d - a) / 1e6,
                (b - a - offset) / 1e6,
                (d - c + offset) / 1e6,
                (e - d) / 1e6,
            )
        )
    for k in sorted(records):
        v = records[k]
        print(
            k,
            len(v),
            *[(z["median"], z["p95"], z["mean"]) for z in map(dist, zip(*v))],
            flush=True,
        )


def client(opts):
    from mac_suite import relay

    rng = random.Random(opts.seed)
    rows = []
    with relay(opts.job) as path, socket.socket(socket.AF_UNIX) as s:
        s.settimeout(13)
        s.connect(str(path))
        with s.makefile("rb") as f:
            for i in range(opts.count):
                n = opts.sizes[i % len(opts.sizes)]
                payload = os.urandom(n)
                digest = sha256(payload).digest()
                cases = list(opts.padding)
                rng.shuffle(cases)
                for pad in cases:
                    request = HEADER.pack(n, pad) + payload
                    time.sleep(opts.gap_ms / 1000)
                    a = time.monotonic_ns()
                    s.sendall(request)
                    response = f.read(48)
                    d = time.monotonic_ns()
                    assert response[:32] == digest
                    b, c = CLOCKS.unpack(response[32:])
                    assert f.read(pad) == bytes(pad)
                    e = time.monotonic_ns()
                    rows.append([i, n, pad, a, b, c, d, e])
                if (i + 1) % 12 == 0:
                    opts.out.write_text(json.dumps(rows))
                    summary(rows)
    opts.out.write_text(json.dumps(rows))
    summary(rows)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("--server", action="store_true")
    p.add_argument("--out", type=Path)
    p.add_argument("--seed", type=int, default=1126)
    p.add_argument(
        "--padding", type=int, nargs="+", default=[0, 768, 1408, 1856, 3000, 5200]
    )
    p.add_argument("--gap-ms", type=int, default=130)
    p.add_argument("--count", type=int, default=48)
    p.add_argument(
        "--sizes", type=int, nargs="+", default=[768, 2048, 4096, 16384, 65536, 8192]
    )
    args = p.parse_args()
    os.umask(0o077)
    assert re.fullmatch("fc-[a-f0-9]{16}", args.job)
    if args.server:
        serve(args.job)
    else:
        client(args)
