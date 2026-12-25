"""Check app transport with delayed, multi-record responses. No GPU or screen."""

import argparse
from collections import defaultdict
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import struct
import time

from aggregate import stats
from mac_suite import data_channel, send, PULSE, PERIODS

REPLY = struct.Struct("!32sIQ")


def measure(a):
    groups = []
    rng = random.Random(a.seed)
    assert len(set(a.modes)) == len(a.modes)
    if a.upstream:
        assert 8 in a.modes and set(a.modes) <= {0, 1, 2, 4, 8, 16}
    else:
        assert 1000 in a.modes and all(m in PERIODS for m in a.modes)
    with data_channel(a.job) as stream:
        app, bridge = socket.socketpair()
        with app, bridge:
            # Darwin defaults to an 8 KiB local socket buffer. Pump the same
            # transport as the app even while a large request is being sent.
            app.setblocking(False)
            stream.attach(bridge)
            for i in range(a.groups):
                mode_order = a.modes.copy()
                rng.shuffle(mode_order)
                size = a.sizes[i % len(a.sizes)]
                assert 0 < size <= 1 << 20
                payload = os.urandom(size)
                digest = hashlib.sha256(payload).digest()
                record = struct.pack("!I", size) + payload
                arms = {}
                for mode in mode_order:
                    # The mode is an out-of-band control on our echo stream.
                    if a.upstream:
                        stream.upstream = mode / 1000
                        stream.pulse_at = 0
                    else:
                        send(stream.outgoing, PULSE, b"usec" + mode.to_bytes(2, "big"))
                    begin = time.monotonic_ns()
                    pending = memoryview(record)
                    got = bytearray()
                    excess = []
                    while len(excess) < 6:
                        if (
                            stream.client is not bridge
                            or time.monotonic_ns() - begin > 8e9
                        ):
                            raise RuntimeError("incomplete network train")
                        if pending:
                            try:
                                pending = pending[app.send(pending) :]
                            except BlockingIOError:
                                pass
                        ready = stream.wait([app])
                        if app not in ready:
                            continue
                        part = app.recv(4096)
                        end = time.monotonic_ns()
                        if not part:
                            raise EOFError
                        got.extend(part)
                        while len(got) >= REPLY.size:
                            check, idx, remote = REPLY.unpack_from(got)
                            del got[: REPLY.size]
                            assert check == digest and idx == len(excess)
                            assert 100_000_000 <= remote <= end - begin
                            excess.append(round((end - begin - remote) / 1e6, 3))
                    assert not got and not pending and len(excess) == 6
                    arms[str(mode)] = excess
                groups.append(dict(bytes=size, arms=arms))
            stream.drop(notify=True)
    return groups


def report(rows, reference="1000"):
    modes = sorted(rows[0]["arms"])
    output = {}
    for mode in modes:
        by = defaultdict(list)
        for group in rows:
            assert sorted(group["arms"]) == modes
            base = group["arms"][reference]
            response = group["arms"][mode]
            assert len(response) == 6
            for label, i in [("first", 0), ("final", -1)]:
                t = response[i]
                by[label + "_ms"].append(t)
                by[label + "_paired_ms"].append(t - base[i])
        output[mode] = dict(
            n=len(rows),
            **{k: stats(vs) for k, vs in by.items()},
            faster_final=sum(x < 0 for x in by["final_paired_ms"]),
        )
    return output


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("--groups", type=int, default=64)
    p.add_argument("--seed", type=int, default=68250)
    p.add_argument("--upstream", action="store_true")
    p.add_argument(
        "--sizes", nargs="+", type=int, default=[1024, 4096, 8192, 16384, 32768, 65536]
    )
    p.add_argument("--modes", nargs="+", type=int, default=[1000, 6008])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    os.umask(0o077)
    data = measure(args)
    args.out.write_text(json.dumps(data))
    print(json.dumps(report(data, "8" if args.upstream else "1000"), indent=2))
