"""Live sessions over a persistent pair of SSH connections. Both endpoints are Unix sockets.
No HostKeyChecking override, no forwarded public port. See README for Mac launch syntax.
"""

import argparse
import os
import shlex
import socket
import stat
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from transport import HEADER, common, link, send, receive

PULSE = 0xFFFFFFFF


def validate(path):
    if not path.is_absolute() or len(os.fsencode(path)) >= 104:
        raise ValueError("Use a short, absolute Unix socket path")
    st = path.parent.lstat()
    if not stat.S_ISDIR(st.st_mode) or st.st_uid != os.getuid() or st.st_mode & 0o077:
        raise PermissionError("Socket parent must be an owner-only directory")
    return path


def bridge(sock, r, w, pulse_ms=0, receiver=receive, active_ms=600):
    """Relay complete messages only. Do not insert padding in a partial Live packet."""
    done = threading.Event()
    writer_lock = threading.Lock()
    last = [time.monotonic()]
    active_until = [0.0]
    activity = threading.Event()

    def mark_active(kind):
        if kind < 256 and pulse_ms:
            active_until[0] = time.monotonic() + active_ms / 1000
            activity.set()

    def close():
        done.set()
        activity.set()
        try:
            sock.shutdown(socket.SHUT_RDWR)
        except OSError:
            pass

    def incoming():
        try:
            while not done.is_set():
                kind, payload = receiver(r)
                if kind != PULSE:
                    mark_active(kind)
                    sock.sendall(HEADER.pack(kind, len(payload)) + payload)
        except (EOFError, ConnectionError, OSError):
            pass
        finally:
            close()

    def pulse():
        interval = pulse_ms / 1000
        try:
            while not done.is_set():
                if active_ms and time.monotonic() >= active_until[0]:
                    activity.clear()
                    if not done.is_set() and time.monotonic() >= active_until[0]:
                        activity.wait()
                    continue
                if done.wait(max(0, last[0] + interval - time.monotonic())):
                    break
                with writer_lock:
                    if time.monotonic() >= last[0] + interval and not done.is_set():
                        send(w, PULSE, b"")
                        last[0] = time.monotonic()
        except (OSError, ValueError):
            close()

    reader = threading.Thread(target=incoming, daemon=True)
    reader.start()
    heartbeat = None
    if pulse_ms:
        heartbeat = threading.Thread(target=pulse, daemon=True)
        heartbeat.start()
    try:
        with sock.makefile("rb") as inp:
            while not done.is_set():
                k, b = receive(inp)
                with writer_lock:
                    mark_active(k)
                    send(w, k, b)
                    last[0] = time.monotonic()
    except (EOFError, ConnectionError):
        pass
    finally:
        close()
        if heartbeat:
            heartbeat.join(timeout=2)
    return reader


def serve(a):
    path = validate(Path(a.socket))
    with socket.socket(socket.AF_UNIX) as s:
        s.connect(str(path))
        # Use raw stdin for daemon thread shutdown without the buffered-file lock.
        bridge(s, sys.stdin.buffer.raw, sys.stdout.buffer, a.pulse, active_ms=a.active_ms)


@contextmanager
def listener(path):
    validate(path)
    with socket.socket(socket.AF_UNIX) as s:
        s.bind(str(path))
        ino = path.lstat().st_ino
        try:
            path.chmod(0o600)
            s.listen(1)
            yield s
        finally:
            if path.exists() and path.lstat().st_ino == ino:
                path.unlink()


def tunnel(a, conn):
    cmd = shlex.join(
        [
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "nice",
            "-n",
            "10",
            "python3",
            "-B",
            "src/h200/relay.py",
            "--service",
            "--socket",
            str(Path(a.root) / "run" / a.remote),
            "--pulse",
            str(a.pulse),
            "--active-ms",
            str(a.active_ms),
        ]
    )
    with link(a, cmd) as (w, r):
        reader = bridge(conn, r, w, a.up, active_ms=a.active_ms)
        w.close()
        reader.join(timeout=5)


def run(a):
    with listener(Path(a.socket)) as server:
        print("Ready at unix:" + a.socket, flush=True)
        while True:
            conn, _ = server.accept()
            with conn:
                if a.race:
                    import race

                    race.tunnel(a, conn)
                else:
                    tunnel(a, conn)
            if a.once:
                return


if __name__ == "__main__":
    os.umask(0o077)
    p = argparse.ArgumentParser()
    common(p)
    p.add_argument("--service", action="store_true")
    p.add_argument(
        "--race", action="store_true", help="Send replies twice over independent SSH sessions"
    )
    p.add_argument("--once", action="store_true")
    p.add_argument("--socket", required=True)
    p.add_argument("--remote", default="live.sock")
    p.add_argument("--pulse", type=int, choices=range(0, 101), metavar="MS", default=1)
    p.add_argument(
        "--active-ms",
        type=int,
        choices=range(0, 60001),
        metavar="MS",
        default=600,
        help="Pause heartbeats after this much inactivity. 0 for a continuous probe.",
    )
    p.add_argument("--up", type=int, choices=range(0, 101), metavar="MS", default=0)
    args = p.parse_args()
    if args.race and args.active_ms:
        p.error("--race is a continuous diagnostic. Pass --active-ms 0 explicitly.")
    if Path(args.remote).name != args.remote or not args.remote.endswith(".sock"):
        p.error("remote must be a socket filename")
    serve(args) if args.service else run(args)
