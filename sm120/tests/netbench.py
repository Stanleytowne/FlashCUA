"""Randomized in-stream latency comparisons on the Mac's encrypted Live channel."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import socket
import select
import statistics
import struct
import sys
import time

sys.path[:0] = [str(Path(__file__).resolve().parents[1])]
from pro_bridge import connection  # noqa: E402
from screen_transport import service  # noqa: E402
from desktop_link import PULSE, ID, MAX_RECORD  # noqa: E402
from transport import receive, send  # noqa: E402


def tcp_stats(tcp):
    # Darwin TCP_CONNECTION_INFO. Sample only our own direct SSH socket.
    data = tcp.getsockopt(socket.IPPROTO_TCP, 0x106, 256)
    x = struct.unpack_from("=14I7Q", data)
    fields = {
        "flags": 2,
        "rto": 3,
        "mss": 4,
        "cwnd": 6,
        "buffer": 8,
        "rtt": 10,
        "srtt": 11,
        "jitter": 12,
        "tx": 14,
        "rx": 17,
        "retransmit_bytes": 16,
        "retransmits": 20,
        "misordered_bytes": 19,
    }
    return {k: x[i] for k, i in fields.items()}


def run(a):
    rng = random.Random(a.seed)
    rows = []
    info = []
    clocks = []
    from socket_probe import measured

    with (
        measured(a.job, rv=not a.service)
        if a.tcp or a.service or a.ack or a.stats
        else connection("data " + a.job) as pipes
    ):
        w, r = pipes[:2]
        # Do not leave data in a BufferedReader invisible to select().
        r = r.raw
        assert receive(r) == (0, b"")
        if a.tcp or a.ack or a.stats:
            tcp = pipes[2]
            print(
                "Mac service after SSH handshake",
                tcp.getsockopt(socket.SOL_SOCKET, 0x1116),
            )
            assert a.service or tcp.getsockopt(socket.SOL_SOCKET, 0x1116) == int(
                service()
            )
            print(
                "TCP_NODELAY before",
                tcp.getsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY),
            )
        send(w, 0, ID.pack(1))
        for i in range(a.groups):
            modes = a.modes.copy()
            rng.shuffle(modes)
            n = a.sizes[i % len(a.sizes)]
            payload = os.urandom(n)
            buf = struct.pack("!I", n) + payload
            expected = hashlib.sha256(payload).digest()
            for mode in modes:
                label = mode
                if a.period:
                    from downlink import PERIODS

                    assert mode in PERIODS
                    send(w, PULSE, b"usec" + mode.to_bytes(2, "big"))
                    mode = -8
                if a.ack:
                    assert mode in (0, 1)
                    tcp.setsockopt(socket.IPPROTO_TCP, 0x103, mode)
                    mode = -2
                if a.tcp:
                    tcp.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, mode)
                    mode = -2
                if a.service:
                    assert sys.platform == "darwin" and mode in (0, 3, 5, 6, 8)
                    tcp = pipes[2]
                    # macOS sys/socket.h, SO_NET_SERVICE_TYPE. Compare best
                    # effort, screen sharing (RV), and responsive data (RD).
                    tcp.setsockopt(socket.SOL_SOCKET, 0x1116, mode)
                    assert tcp.getsockopt(socket.SOL_SOCKET, 0x1116) == mode
                    mode = -2
                if not a.period:
                    send(w, PULSE, b"pace" + bytes([1 if mode < 0 else mode]))
                for _ in range(a.repeat):
                    # Negative modes also pace upstream while waiting. This is
                    # done before t so the request follows its own setting.
                    until = time.monotonic() + a.gap_ms / 1000
                    if mode < 0:
                        while (remaining := until - time.monotonic()) > 0:
                            send(w, PULSE, b"")
                            time.sleep(min(-mode / 1e3, remaining))
                    else:
                        time.sleep(a.gap_ms / 1e3)
                    if a.stats:
                        before = tcp_stats(tcp)
                    t = time.monotonic()
                    # Mirror the app's stream fragmentation at the bridge.
                    for start in range(0, len(buf), MAX_RECORD):
                        send(w, 1, buf[start : start + MAX_RECORD])
                    data = b""
                    pulses = 0
                    next_write = t + abs(mode) * 1e-3
                    while len(data) < (48 if a.stamps else 32):
                        if a.duplex and mode < 0:
                            if time.monotonic() >= next_write:
                                send(w, PULSE, b"")
                                next_write = time.monotonic() - mode * 1e-3
                            timeout = max(0.0, next_write - time.monotonic())
                            if not select.select([r], [], [], timeout)[0]:
                                continue
                        kind, d = receive(r)
                        if kind == PULSE:
                            pulses += 1
                        else:
                            assert kind == 1 and d
                            data += d
                    end = time.monotonic()
                    ms = 1e3 * (end - t)
                    assert data[:32] == expected
                    if a.stamps:
                        start, done = struct.unpack("!QQ", data[32:])
                        clocks.append((round(t * 1e9), start, done, round(end * 1e9)))
                    rows.append((i, label, n, round(ms, 3), pulses))
                    if a.stats:
                        info.append((before, tcp_stats(tcp)))
                a.out.write_text(json.dumps(rows))
                if a.stats:
                    a.out.with_suffix(".tcp.json").write_text(json.dumps(info))
                if a.stamps:
                    a.out.with_suffix(".time.json").write_text(json.dumps(clocks))
            if i % 8 == 7:
                summary(rows)
        send(w, 1, b"")
    summary(rows)


def summary(rows):
    print("groups", rows[-1][0] + 1)
    for mode in sorted({m for _, m, *_ in rows}):
        xs = [t for i, m, n, t, p in rows if m == mode]
        print(
            "interval",
            mode,
            "n",
            len(xs),
            "p50 p95 mean",
            *[
                round(x, 2)
                for x in (
                    statistics.median(xs),
                    sorted(xs)[int(0.95 * len(xs))],
                    statistics.mean(xs),
                )
            ],
            flush=True,
        )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job")
    group = p.add_mutually_exclusive_group()
    group.add_argument("--tcp", action="store_true")
    group.add_argument("--period", action="store_true")
    group.add_argument("--service", action="store_true")
    group.add_argument("--ack", action="store_true")
    p.add_argument("--stats", action="store_true")
    p.add_argument("--stamps", action="store_true")
    p.add_argument("--duplex", action="store_true")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--modes", type=int, nargs="+", default=[0, 1, 4, 16])
    p.add_argument("--groups", type=int, default=32)
    p.add_argument("--gap-ms", type=int, default=80)
    p.add_argument("--sizes", type=int, nargs="+", default=[800, 4096, 8192, 24576])
    p.add_argument("--repeat", type=int, default=2)
    p.add_argument("--seed", type=int, default=165)
    a = p.parse_args()
    run(a)
