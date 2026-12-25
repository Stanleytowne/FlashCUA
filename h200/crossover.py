"""Counterbalanced pulse tests over one long-lived encrypted connection.
All variants see identical frame slices. Old replies drain between blocks.
"""

import argparse
import json
from pathlib import Path
import struct
import threading
import time
from transport import common, link, send, receive, stats
from probe_link import server
from relay import PULSE

SWITCH = 0xFFFFFFFD
ORDER = ((0, 1, 5, 2), (1, 2, 0, 5), (2, 5, 1, 0), (5, 0, 2, 1))


def reply(r):
    while True:
        k, b = receive(r)
        if k != PULSE:
            return k, b


def block(w, r, ms, frames, period, window):
    send(w, SWITCH, bytes([ms]))
    if reply(r) != (SWITCH, bytes([ms])):
        raise RuntimeError("switch failed")
    time.sleep(0.18)
    slots = threading.Semaphore(window)
    trace = []
    starts = []

    def drain():
        for i in range(len(frames)):
            k, b = reply(r)
            t = time.monotonic_ns()
            assert k == i
            remote = struct.unpack("!Q", b[:8])[0]
            trace.append(
                dict(
                    i=i,
                    ms=ms,
                    rtt=(t - starts[i]) / 1e6,
                    up=(remote - starts[i]) / 1e6,
                    down=(t - remote) / 1e6,
                    size=len(frames[i]),
                )
            )
            slots.release()

    rx = threading.Thread(target=drain, daemon=True)
    rx.start()
    deadline = time.monotonic()
    for i, data in enumerate(frames):
        if not slots.acquire(timeout=10):
            raise TimeoutError("no replies")
        time.sleep(max(0, deadline - time.monotonic()))
        deadline = max(deadline, time.monotonic()) + period
        starts.append(time.monotonic_ns())
        send(w, i, data)
    rx.join(timeout=12)
    assert len(trace) == len(frames)
    return trace


def run(a):
    frames = [p.read_bytes() for p in sorted(Path(a.frames).glob("*.hevc"))]
    assert len(frames) == 120
    rows = []
    cmd = "CUDA_VISIBLE_DEVICES= nice -n 12 python3 -B src/h200/crossover.py --server"
    with link(a, cmd) as (w, r):
        for b in range(4 * a.rounds):
            part = frames[(b % 4) * 30 : (b % 4 + 1) * 30]
            for ms in ORDER[(b + b // 4) % 4]:
                trace = block(w, r, ms, part, a.period / 1000, a.window)
                for row in trace:
                    row["block"] = b
                rows.extend(trace)
                print(b, ms, stats([row["rtt"] for row in trace]), flush=True)
    for k in ("up", "down"):
        floor = min(row[k] for row in rows)
        for row in rows:
            row[k + "_excess"] = row.pop(k) - floor
    summary = {
        ms: {
            k: stats([row[k] for row in rows if row["ms"] == ms])
            for k in ("rtt", "up_excess", "down_excess")
        }
        for ms in (0, 1, 2, 5)
    }
    print(summary, flush=True)
    Path(a.out).write_text(
        json.dumps(
            dict(
                period=a.period,
                window=a.window,
                rounds=a.rounds,
                mode=a.socket_mode,
                summary=summary,
                rows=rows,
            ),
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    common(p)
    p.add_argument("--frames")
    p.add_argument("--server", action="store_true")
    p.add_argument("--period", type=int, default=100)
    p.add_argument("--rounds", type=int, default=2)
    p.add_argument("--window", type=int, default=3)
    p.add_argument("--out", default="crossover.json")
    a = p.parse_args()
    server(0, 0) if a.server else run(a)
