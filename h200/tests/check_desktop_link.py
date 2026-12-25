"""Exercise the signed bundle's persistent SSH data path. No GPU, model or desktop."""

import argparse
import os
from pathlib import Path
import secrets
import shlex
import sys
import tempfile
from threading import Thread
import time

ROOT = Path(__file__).resolve().parents[2]
# Import the bundled helper read-only. Writing .pyc files breaks the code seal.
sys.dont_write_bytecode = True
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "FlashCUA.app/Contents/Resources"))

from desktop import data_command, supervise
from desktop_link import Channel
from live.wire import Net, CTRL
from transport import common, link

REMOTE = """
from live.wire import Net
import json
net=Net("bin/libfcssh.so")
s=net.listen(0)
assert s
print(json.dumps(dict(ready=True, startup_s=0)), flush=True)
try:
    for j in range(6):
        c=net.accept(s,20000)
        assert c
        try:
            for i in range(3):
                k, b = c.recv(8000)
                assert c.send(k,b)
            try:
                c.recv(3000)
            except ConnectionError:
                pass
        finally:
            c.close()
finally:
    net.l.ln_close(s)
print(json.dumps(dict(exit=0, reason="closed")),flush=True)
"""


def check(a):
    a.remote = "test-" + secrets.token_hex(8) + ".sock"
    cmd = shlex.join(
        [
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "FC_SOCKET=" + str(Path(a.root) / "run" / a.remote),
            "PYTHONPATH=src",
            "nice",
            "-n",
            "18",
            "taskset",
            "-c",
            "82",
            "timeout",
            "90",
            "python3",
            "-B",
            "-c",
            REMOTE,
        ]
    )
    net = Net(str(ROOT / ".build/h200/bin/libfcssh.dylib"))
    parent, writer = os.pipe()
    start = time.monotonic()
    with (
        tempfile.TemporaryDirectory(dir="/tmp", prefix="fcu-") as folder,
        os.fdopen(parent, "rb") as p,
        os.fdopen(writer, "wb") as stop,
        link(a, data_command(a)) as (w, r),
        link(a, cmd) as (_, control),
    ):
        sock = Path(folder) / "test.sock"
        thread = Thread(target=supervise, args=(a, p, control, sock, Channel(r, w)), daemon=True)
        thread.start()
        try:
            while not sock.exists():
                if time.monotonic() - start > 20 or not thread.is_alive():
                    raise TimeoutError
                time.sleep(0.02)
            for j in range(6):
                t0 = time.monotonic()
                conn = net.connect("unix:" + str(sock))
                try:
                    delays = []
                    for n in [64, 172833, 0]:
                        block = os.urandom(n)
                        assert conn.send(CTRL, block)
                        assert conn.recv(20000) == (CTRL, block)
                        delays.append(round((time.monotonic() - t0) * 1000, 1))
                        t0 = time.monotonic()
                    print(
                        "session",
                        j + 1,
                        "64 B / 172833 B / empty round trips in ms",
                        delays,
                        flush=True,
                    )
                finally:
                    conn.close()
            thread.join(timeout=10)
            assert not thread.is_alive()
        finally:
            stop.close()
            thread.join(timeout=3)
    print("All six independent connections passed.")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    check(p.parse_args())
