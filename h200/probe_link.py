"""Compare serial & pipelined SSH. Same HEVC bytes, one request per 100 ms when not stalled.
Uses a monotonic clock on each machine. Only *excess* one-way delays are identifiable.
"""

import time
import argparse
import json
from pathlib import Path
import struct
import sys
from transport import send, receive, link, common, stats
import threading
import select


def server(ms, pad):
    # select must not hide frames already buffered inside a Python file.
    reader = sys.stdin.buffer.raw
    while True:
        if ms and not select.select([reader], [], [], ms / 1000)[0]:
            send(sys.stdout.buffer, 0xFFFFFFFF, b"0" * pad)
            continue
        try:
            k, b = receive(reader)
        except EOFError:
            return
        if k == 0xFFFFFFFD:
            if len(b) != 1:
                raise ValueError("invalid heartbeat")
            ms = b[0]
            send(sys.stdout.buffer, k, b)
            continue
        if k == 0xFFFFFFFE:
            continue
        t = time.monotonic_ns()
        send(sys.stdout.buffer, k, struct.pack("!Q", t) + b"X" * 40)


def run(a):
    frames = [f.read_bytes() for f in sorted(Path(a.frames).glob("*.hevc"))]
    assert frames
    cmd = (
        "CUDA_VISIBLE_DEVICES= python3 -B src/h200/probe_link.py --server --pulse "
        + str(a.pulse)
        + " --pad "
        + str(a.pad)
    )
    trace = []
    with link(a, cmd) as (w, r):
        send(w, 0, b"")
        while receive(r)[0] == 0xFFFFFFFF:
            pass
        sem = threading.Semaphore(a.window)
        times = []

        def reader():
            for i in range(len(frames) * a.rounds):
                k, out = receive(r)
                while k == 0xFFFFFFFF:
                    k, out = receive(r)
                t1 = time.monotonic_ns()
                assert k == i
                remote = struct.unpack("!Q", out[:8])[0]
                trace.append((times[i], remote, t1))
                sem.release()

        worker = threading.Thread(target=reader, daemon=True)
        worker.start()
        lock = threading.Lock()
        stop = threading.Event()

        def pulse():
            while not stop.wait(a.up / 1000):
                with lock:
                    send(w, 0xFFFFFFFE, b"")

        if a.up:
            sender = threading.Thread(target=pulse, daemon=True)
            sender.start()
        period = a.interval / 1000
        start = time.monotonic()
        for i in range(len(frames) * a.rounds):
            if not sem.acquire(timeout=10):
                raise TimeoutError("no replies")
            frame = frames[i % len(frames)]
            now = time.monotonic()
            if now < start:
                time.sleep(start - now)
            start = max(time.monotonic(), start) + period
            with lock:
                times.append(time.monotonic_ns())
                send(w, i, frame)
        worker.join(timeout=15)
        stop.set()
        if a.up:
            sender.join()
        assert len(trace) == len(times)
    # Remove the clock offset and the least observed one-way propagation delay.
    up = [(b - a) / 1e6 for a, b, c in trace]
    down = [(c - b) / 1e6 for a, b, c in trace]
    rtt = [(c - a) / 1e6 for a, b, c in trace]
    print(
        "wire",
        stats(rtt),
        "up_excess",
        stats([x - min(up) for x in up]),
        "down_excess",
        stats([x - min(down) for x in down]),
        "fps",
        len(trace) * 1e9 / (trace[-1][2] - trace[0][0]),
    )
    t0 = trace[0][0]
    Path(a.out).write_text(
        json.dumps(
            dict(
                window=a.window,
                pulse=a.pulse,
                pad=a.pad,
                period=period,
                qos=a.qos,
                up=a.up,
                socket_mode=a.socket_mode,
                rows=[
                    dict(
                        i=i,
                        at=(a - t0) / 1e6,
                        rtt=rtt[i],
                        up_excess=up[i] - min(up),
                        down_excess=down[i] - min(down),
                        size=len(frames[i % len(frames)]),
                    )
                    for i, (a, b, c) in enumerate(trace)
                ],
            ),
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    common(p)
    p.add_argument("--frames")
    p.add_argument("--window", type=int, default=3)
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--up", type=int, default=0)
    p.add_argument("--pad", type=int, default=0)
    p.add_argument("--pulse", type=int, default=0)
    p.add_argument("--interval", type=float, default=100)
    p.add_argument("--out", default="probe.json")
    p.add_argument("--server", action="store_true")
    a = p.parse_args()
    server(a.pulse, a.pad) if a.server else run(a)
