"""Mac bridge for FlashCUA on an isolated, directly reachable SM120 machine."""

import argparse
from contextlib import contextmanager, suppress
import json
import os
from pathlib import Path
import re
import secrets
import select
import shlex
import subprocess
import sys
import tempfile
import time

_here = Path(__file__).resolve().parent
_support = _here if (_here / "desktop.py").is_file() else _here.parent / "h200"
sys.path.insert(0, str(_support))
from desktop import announce, supervise  # noqa: E402
from desktop_link import Channel as BaseChannel  # noqa: E402


def upstream_ms():
    return int(os.getenv("FC_UP_MS", "8"))


class Channel(BaseChannel):
    """Brief bidirectional pacing on a live request. No idle traffic."""

    def __init__(self, incoming, outgoing):
        super().__init__(incoming, outgoing, upstream_ms=upstream_ms())


@contextmanager
def connection(command, *, fdpass=None):
    config = Path.home() / ".config/flashcua/pro6000"
    info = json.loads((config / "server.json").read_text())
    host = info["host"]
    if (
        not re.fullmatch(r"[a-zA-Z0-9][.a-zA-Z0-9-]{0,252}", host)
        or not 1 <= int(info["port"]) <= 65535
    ):
        raise ValueError("invalid host")
    cipher = os.getenv(
        "FC_SSH_CIPHER", "aes128-gcm@openssh.com,chacha20-poly1305@openssh.com"
    )
    if cipher and not re.fullmatch(r"[a-zA-Z0-9@.,-]+", cipher):
        raise ValueError("invalid cipher")
    cmd = [
        "/usr/bin/ssh",
        "-T",
        "-F",
        "/dev/null",
        "-oBatchMode=yes",
        "-oIdentitiesOnly=yes",
        "-oIdentityAgent=none",
        "-oStrictHostKeyChecking=yes",
        "-oUpdateHostKeys=no",
        "-oUserKnownHostsFile=" + str(config / "known_hosts"),
        "-oGlobalKnownHostsFile=/dev/null",
        "-oForwardAgent=no",
        "-oClearAllForwardings=yes",
        "-oCompression=no",
        *(["-oCiphers=" + cipher] if cipher else []),
        "-oServerAliveInterval=10",
        "-oServerAliveCountMax=3",
        "-oConnectTimeout=12",
        "-i",
        str(config / "app_key"),
        "-p",
        str(info["port"]),
        "root@" + host,
        "flashcua " + command,
    ]
    if (
        fdpass is None
        and command.startswith("data ")
        and sys.platform == "darwin"
        and os.getenv("FC_NETWORK_RV", "1") == "1"
    ):
        helper = Path(__file__).resolve().with_name("screen_transport.py")
        fdpass = (
            shlex.join([sys.executable, "-I", "-B", str(helper)]).replace("%", "%%")
            + " %h %p"
        )
    if fdpass:
        cmd[1:1] = ["-oProxyUseFdpass=yes", "-oProxyCommand=" + fdpass]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        yield proc.stdin, proc.stdout
    finally:
        with suppress(BrokenPipeError):
            proc.stdin.close()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait()
        proc.stdout.close()


@contextmanager
def data_channel(name):
    """Retry one early transport close. Never replay a Live operation."""
    for attempt in range(2):
        with connection("data " + name) as (w, r):
            channel = Channel(r, w)
            deadline = time.monotonic() + 16
            try:
                while not channel.greeted:
                    remaining = deadline - time.monotonic()
                    if remaining <= 0 or not select.select([r], [], [], remaining)[0]:
                        raise TimeoutError("missing SSH data greeting")
                    channel.read()
            except EOFError:
                if attempt:
                    raise
                continue
            # Keep the yield outside the handler. EOF after the greeting must
            # reach the caller, even if it happens before the first response.
            yield channel
            return


def run(a):
    os.umask(0o077)
    name = "fc-" + secrets.token_hex(8)
    a.remote = name + ".sock"
    with (
        tempfile.TemporaryDirectory(prefix="fcu-", dir="/tmp") as d,
        connection(f"run {name} {a.size}") as (_, control),
        data_channel(name) as channel,
    ):
        supervise(a, sys.stdin.buffer, control, Path(d) / "app.sock", channel)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--size", choices=["1280x736", "1024x576"], default="1280x736")
    p.add_argument("--probe", action="store_true")
    args = p.parse_args()
    try:
        if args.probe:
            with connection("probe") as (_, r):
                if r.readline().strip() != b"FlashCUA/1 sm120":
                    raise ConnectionError("unexpected endpoint")
                announce(status="ok")
        else:
            run(args)
    except (EOFError, OSError, ValueError, KeyError):
        announce(status="connection")
        sys.exit(1)
