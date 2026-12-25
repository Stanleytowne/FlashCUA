"""Owner-only connection for FlashCUA.app. Stdin EOF releases the foreground worker."""

import argparse
import json
import os
from pathlib import Path
import secrets
import shlex
import sys
import tempfile

from desktop_link import Channel
from relay import listener
from transport import common, link


def announce(**status):
    print(json.dumps(status), flush=True)


def supervise(options, parent, control, path, data):
    """Keep both SSH connections alive. Each instruction gets its own Live session."""
    event = None
    accepting = False
    try:
        with listener(path) as server:
            while True:
                ready = data.wait([parent, control] + ([server] if accepting else []))
                if parent in ready:
                    # The local protocol is stop-only. Never forward the user's stdin.
                    return
                if control in ready:
                    line = control.readline()
                    if not line:
                        raise ConnectionError("worker connection ended")
                    status = json.loads(line)
                    if "exit" in status:
                        announce(
                            status=status.get("reason", "failed"),
                            job=options.remote[:-5],
                        )
                        return
                    if not status.get("ready") or event is not None:
                        raise ConnectionError("unexpected worker state")
                    event = status
                if not accepting and event is not None and data.greeted:
                    accepting = True
                    announce(
                        status="ready",
                        relay="unix:" + str(path),
                        seconds=event["startup_s"],
                        job=options.remote[:-5],
                    )
                if server in ready:
                    client, _ = server.accept()
                    data.attach(client)
    finally:
        data.drop()


def data_command(a):
    return shlex.join(
        [
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "nice",
            "-n",
            "10",
            "python3",
            "-B",
            "src/h200/desktop_link.py",
            str(Path(a.root) / "run" / a.remote),
        ]
    )


def run(a):
    os.umask(0o077)
    name = "fc-" + secrets.token_hex(8)
    a.remote = name + ".sock"
    cmd = shlex.join(
        [
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "python3",
            "-B",
            "src/h200/managed.py",
            a.profile,
            name,
            a.size,
            "1",
            "--desktop",
            *(["--measure"] if a.measure else []),
        ]
    )
    # Close the worker's input before waiting for the data process to exit.
    with (
        tempfile.TemporaryDirectory(prefix="fcu-", dir="/tmp") as d,
        link(a, data_command(a)) as (w, r),
        link(a, cmd) as (_, control),
    ):
        supervise(a, sys.stdin.buffer, control, Path(d) / "app.sock", Channel(r, w))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument(
        "--profile",
        choices=["native", "bf16", "mtp", "mtp5", "mtp4p", "mtp5p", "balanced"],
        default="native",
    )
    p.add_argument("--measure", action="store_true")
    p.add_argument("--size", choices=["1280x736", "1024x576"], default="1280x736")
    try:
        args = p.parse_args()
        if args.profile != "native" and not args.measure:
            p.error("Experimental profiles require --measure")
        run(args)
    except (EOFError, OSError, ValueError, KeyError):
        announce(status="connection")
        sys.exit(1)
