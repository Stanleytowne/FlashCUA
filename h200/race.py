"""Two encrypted return streams, one screen uplink, one model request.

An auxiliary SSH process connects to a one-time private Unix socket on the same
worker. Both paths carry the identical ordered replies (heartbeats excluded).
If one backs up, close that copy permanently. Never skip a frame within a copy.
"""

import argparse
import contextlib
import json
import os
from pathlib import Path
import queue
import secrets
import shlex
import socket
import struct
import sys
import threading
import time
from transport import common, link, send, receive, stats
from relay import PULSE, listener, validate, bridge

READY = 0xFFFFFFFB


def ordinary(r):
    while True:
        k, b = receive(r)
        if k != PULSE:
            return k, b


def copy_to_ssh(path):
    end = time.monotonic() + 20
    with socket.socket(socket.AF_UNIX) as s:
        while True:
            try:
                s.connect(str(validate(path)))
                break
            except (FileNotFoundError, ConnectionRefusedError):
                if time.monotonic() > end:
                    raise
                time.sleep(0.02)
        while True:
            b = s.recv(65536)
            if not b:
                return
            sys.stdout.buffer.write(b)
            sys.stdout.buffer.flush()


class Feed:
    def __init__(self, w, ms):
        self.w = w
        self.timeout = ms / 1000 if ms else None
        self.items = queue.Queue(maxsize=128)
        self.dead = threading.Event()
        self.worker = threading.Thread(target=self.loop, daemon=True)
        self.worker.start()

    def put(self, msg):
        if not self.dead.is_set():
            try:
                self.items.put_nowait(msg)
            except queue.Full:
                self.dead.set()

    def loop(self):
        try:
            while not self.dead.is_set():
                try:
                    msg = self.items.get(timeout=self.timeout)
                except queue.Empty:
                    msg = (PULSE, b"")
                if msg is None:
                    break
                send(self.w, *msg)
        except (OSError, ValueError):
            pass
        finally:
            self.dead.set()
            self.w.close()


def host(a):
    with listener(Path(a.pair)) as srv:
        srv.settimeout(25)
        side, _ = srv.accept()
    with side, contextlib.ExitStack() as contexts:
        endpoint = None
        if a.remote:
            endpoint = contexts.enter_context(socket.socket(socket.AF_UNIX))
            endpoint.connect(str(validate(Path(a.remote))))
        # Raw unbuffered file descriptors avoid a held Python IO lock at exit.
        main = os.fdopen(os.dup(1), "wb", buffering=65536)
        feeds = [Feed(main, a.pulse), Feed(side.makefile("wb"), a.pulse)]

        def publish(k, b):
            if all(f.dead.is_set() for f in feeds):
                raise EOFError
            for f in feeds:
                f.put((k, b))

        publish(READY, b"")
        source = sys.stdin.buffer.raw
        try:
            if endpoint is None:
                while True:
                    k, _ = ordinary(source)
                    publish(k, struct.pack("!Q", time.monotonic_ns()) + b"X" * 40)
            else:

                def upstream():
                    try:
                        with endpoint.makefile("wb") as w:
                            while True:
                                send(w, *ordinary(source))
                    except (OSError, EOFError):
                        pass
                    finally:
                        with contextlib.suppress(OSError):
                            endpoint.shutdown(socket.SHUT_RDWR)

                threading.Thread(target=upstream, daemon=True).start()
                with endpoint.makefile("rb") as r:
                    while True:
                        publish(*receive(r))
        except (OSError, EOFError):
            pass
        finally:
            for f in feeds:
                f.put(None)
            for f in feeds:
                f.worker.join(timeout=3)


@contextlib.contextmanager
def twins(a, remote=None):
    path = str(Path(a.root) / "run" / ("r" + secrets.token_hex(8) + ".sock"))
    base = [
        "env",
        "CUDA_VISIBLE_DEVICES=",
        "nice",
        "-n",
        "12",
        "python3",
        "-B",
        "src/h200/race.py",
        "--pair",
        path,
    ]
    args = ["--host", "--pulse", str(a.pulse)]
    if remote:
        args += ["--remote", str(Path(a.root) / "run" / remote)]
    with (
        link(a, shlex.join(base + ["--side"])) as (_, side),
        link(a, shlex.join(base + args)) as (w, r),
    ):
        streams = (r.raw, side.raw)
        for f in streams:
            if ordinary(f) != (READY, b""):
                raise ConnectionError("incomplete relay handshake")
        yield w, streams


def merge(streams):
    # Each connection is independently ordered and lossless until disconnection.
    # Numbering only non-pulse frames makes the index identical on both paths.
    events = queue.Queue(maxsize=256)

    def copy(r):
        i = 0
        try:
            while True:
                msg = ordinary(r)
                events.put((i, msg))
                i += 1
        except (OSError, ValueError, EOFError):
            pass
        finally:
            events.put((-1, None))

    for r in streams:
        threading.Thread(target=copy, args=(r,), daemon=True).start()
    expected = 0
    active = len(streams)
    while active:
        index, msg = events.get()
        if index == -1:
            active -= 1
        elif index == expected:
            expected += 1
            yield msg
        elif index > expected:
            raise ConnectionError("reply gap")


def tunnel(a, conn):
    with twins(a, a.remote) as (w, rs):
        replies = merge(rs)

        def take(_):
            try:
                return next(replies)
            except StopIteration:
                raise EOFError from None

        reader = bridge(conn, None, w, a.up, receiver=take)
        w.close()
        reader.join(timeout=5)


def probe(a):
    frames = [f.read_bytes() for f in sorted(Path(a.frames).glob("*.hevc"))] * a.rounds
    if not frames:
        raise ValueError("no frames")
    trace = [[None, None] for _ in frames]
    stamp = [None] * len(frames)
    times = []
    sem = threading.Semaphore(a.window)
    with twins(a) as (w, rs):
        lock = threading.Lock()

        def read(j, r):
            for i in range(len(frames)):
                k, b = ordinary(r)
                arrived = time.monotonic_ns()
                assert k == i
                remote = struct.unpack("!Q", b[:8])[0]
                with lock:
                    if stamp[i] is None:
                        stamp[i] = remote
                        sem.release()
                    else:
                        assert stamp[i] == remote
                    trace[i][j] = (arrived - times[i]) / 1e6

        workers = [threading.Thread(target=read, args=(j, r), daemon=True) for j, r in enumerate(rs)]
        for t in workers:
            t.start()
        tx = threading.Lock()
        stop = threading.Event()

        def pulse():
            while not stop.wait(a.up / 1000):
                with tx:
                    send(w, PULSE, b"")

        if a.up:
            p = threading.Thread(target=pulse, daemon=True)
            p.start()
        try:
            start = time.monotonic()
            for i, b in enumerate(frames):
                if not sem.acquire(timeout=15):
                    raise TimeoutError("no downstream")
                time.sleep(max(0, start - time.monotonic()))
                start = max(start, time.monotonic()) + a.interval / 1000
                with tx:
                    times.append(time.monotonic_ns())
                    send(w, i, b)
            for t in workers:
                t.join(timeout=15)
        finally:
            stop.set()
            if a.up:
                p.join()
    assert not any(None in row for row in trace)
    up = [(b - t) / 1e6 for b, t in zip(stamp, times)]
    r = dict(
        primary=stats([x for x, y in trace]),
        side=stats([y for x, y in trace]),
        first=stats([min(row) for row in trace]),
        saved=stats([max(x - y, 0.0) for x, y in trace]),
        excess_up=stats([x - min(up) for x in up]),
        side_wins=sum(y < x for x, y in trace),
    )
    print(r, flush=True)
    Path(a.out).write_text(
        json.dumps(
            dict(
                pulse=a.pulse,
                up=a.up,
                window=a.window,
                interval=a.interval,
                qos=a.qos,
                summary=r,
                rows=[
                    dict(
                        i=i,
                        primary=x,
                        side=y,
                        first=min(x, y),
                        up_excess=up[i] - min(up),
                        size=len(frames[i]),
                    )
                    for i, (x, y) in enumerate(trace)
                ],
            ),
            indent=1,
        )
        + "\n"
    )


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    common(p)
    p.add_argument("--pair")
    p.add_argument("--host", action="store_true")
    p.add_argument("--side", action="store_true")
    p.add_argument("--remote")
    p.add_argument("--frames")
    p.add_argument("--rounds", type=int, default=1)
    p.add_argument("--window", type=int, default=3)
    p.add_argument("--interval", type=int, default=100)
    p.add_argument("--pulse", type=int, default=5)
    p.add_argument("--up", type=int, default=0)
    p.add_argument("--out", default="paired.json")
    a = p.parse_args()
    if a.side:
        copy_to_ssh(Path(a.pair))
    elif a.host:
        host(a)
    else:
        probe(a)
