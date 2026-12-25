"""Upper bound on latency savings from a second encrypted stream.

Only random bytes are sent, each to an independent CPU echo service. No Live
connection, model request, capture or desktop action is duplicated.
"""

from contextlib import ExitStack
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import struct
import threading
import time

from mac_suite import relay
from metrics import dist


def main(a):
    rng = random.Random(a.seed)
    rows = []
    with ExitStack() as resources:
        links = []
        for job in a.jobs:
            path = resources.enter_context(relay(job))
            s = resources.enter_context(socket.socket(socket.AF_UNIX))
            s.settimeout(10)
            s.connect(str(path))
            f = resources.enter_context(s.makefile("rb"))
            links.append((s, f))
        pool = resources.enter_context(ThreadPoolExecutor(max_workers=2))

        def exchange(pair, index, data, sync):
            stream, inp = links[index]
            payload = struct.pack("!I", len(data)) + data
            expected = hashlib.sha256(data).digest()
            sync.wait(timeout=5)
            t = time.monotonic_ns()
            stream.sendall(payload)
            digest = inp.read(32)
            finish = time.monotonic_ns()
            assert digest == expected
            return t, finish

        def one(i, mode, n):
            data = os.urandom(n)
            indices = [0, 1] if mode == 2 else [mode]
            rng.shuffle(indices)
            sync = threading.Barrier(len(indices))
            time.sleep(a.gap / 1000)
            tests = {j: pool.submit(exchange, i, j, data, sync) for j in indices}
            series = {j: r.result() for j, r in tests.items()}
            begin = min(p[0] for p in series.values())
            times = [
                round((series[j][1] - begin) / 1e6, 3) if j in series else None
                for j in range(2)
            ]
            return [i, mode, n, times]

        for i in range(a.count):
            n = a.sizes[i % len(a.sizes)]
            modes = [rng.randrange(2), 2]
            rng.shuffle(modes)
            for m in modes:
                rows.append(one(i, m, n))
            if (i + 1) % 12 == 0:
                a.out.write_text(json.dumps(rows))
        a.out.write_text(json.dumps(rows))
    print("single", dist([x or y for _, m, _, (x, y) in rows if m != 2]))
    pairs = [p for _, m, _, p in rows if m == 2]
    print("first", dist([min(p) for p in pairs]))
    print("both", dist([z for p in pairs for z in p]))
    print("pair difference", dist([abs(x - y) for x, y in pairs]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("jobs", nargs=2)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--gap", type=int, default=135)
    parser.add_argument("--count", type=int, default=84)
    parser.add_argument("--seed", type=int, default=6724)
    parser.add_argument(
        "--sizes", nargs="+", type=int, default=[2048, 4096, 8192, 24576, 65536, 12288]
    )
    main(parser.parse_args())
