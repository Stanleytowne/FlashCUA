"""Measure the private app data channel without sending any real screen pixels."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import statistics
import struct
import time


def serve(job, sessions, stamps=False, stream=False):
    p = Path(__file__).resolve().parents[3] / "run" / (job + ".sock")
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(p))
        try:
            listener.listen(1)
            listener.settimeout(120)
            for _ in range(sessions):
                s, _ = listener.accept()
                s.settimeout(15)
                with s, s.makefile("rb") as inp:
                    while msg := inp.read(4):
                        start = time.monotonic_ns()
                        size = struct.unpack("!I", msg)[0]
                        assert 0 < size <= 1 << 20
                        data = inp.read(size)
                        assert len(data) == size
                        digest = hashlib.sha256(data).digest()
                        if stream:
                            # A compute gap followed by six small records. Use
                            # measured remote time, since sleep can overshoot.
                            begin = time.monotonic_ns()
                            for i in range(6):
                                time.sleep(0.100 if not i else 0.006)
                                s.sendall(
                                    digest
                                    + struct.pack("!IQ", i, time.monotonic_ns() - begin)
                                )
                            continue
                        if stamps:
                            digest += struct.pack("!QQ", start, time.monotonic_ns())
                        s.sendall(digest)
        finally:
            p.unlink(missing_ok=True)


def probe(job, sessions, out):
    from mac_suite import relay

    rows = []
    with relay(job) as path:
        for k in range(sessions):
            with socket.socket(socket.AF_UNIX) as s:
                s.settimeout(20)
                s.connect(str(path))
                with s.makefile("rb") as inp:
                    for n in [
                        64,
                        64,
                        1024,
                        8192,
                        16384,
                        32768,
                        65536,
                        131072,
                        262144,
                        4096,
                        64,
                    ]:
                        raw = os.urandom(n)
                        frame = struct.pack("!I", n) + raw
                        t0 = time.perf_counter()
                        s.sendall(frame)
                        response = inp.read(32)
                        ms = 1000 * (time.perf_counter() - t0)
                        assert response == hashlib.sha256(raw).digest()
                        rows.append((k, n, round(ms, 3)))
                        print(k, n, round(ms, 2), flush=True)
                        if out:
                            out.write_text(json.dumps(rows))
    print(
        "median ms",
        {
            n: round(statistics.median(ms for _, k, ms in rows if k == n), 2)
            for n in sorted({n for _, n, _ in rows})
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("--server", action="store_true")
    p.add_argument("--stamps", action="store_true")
    p.add_argument("--stream", action="store_true")
    p.add_argument("--sessions", type=int, default=3)
    p.add_argument("--out", type=Path)
    a = p.parse_args()
    os.umask(0o077)
    assert re.fullmatch(r"fc-[0-9a-f]{16}", a.job) and 0 < a.sessions < 50
    if a.server:
        serve(a.job, a.sessions, a.stamps, a.stream)
    else:
        probe(a.job, a.sessions, a.out)
