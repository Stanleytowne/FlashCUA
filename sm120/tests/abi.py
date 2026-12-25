"""Exercise both native Live transports, session isolation and a short frame trace."""

import argparse
import os
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from live.wire import Net, CTRL  # noqa: E402

# Includes zero-length records, a payload larger than the native send buffer,
# and typical frame sizes. Echo all bytes in both directions.
SIZES = [64, 0, 172833, 1, 17, 8192, 500, 32768, 65536, 512 * 1024, 0]


def server(job):
    home = ROOT.parent
    os.environ["FC_SOCKET"] = str(home / "run" / (job + ".sock"))
    net = Net(str(home / "bin/libfcssh.so"))
    sock = net.listen(0)
    assert sock
    try:
        for i in range(6):
            peer = net.accept(sock, 45000)
            assert peer
            try:
                for size in SIZES:
                    k, body = peer.recv(15000)
                    assert len(body) == size and k == CTRL
                    assert peer.send(k, body)
            finally:
                peer.close()
    finally:
        net.l.ln_close(sock)
    print("server verified", len(SIZES) * 6)


def client(job):
    from mac_suite import relay, BIN

    net = Net(str(BIN / "libfcssh.dylib"))
    with relay(job) as name:
        for i in range(6):
            peer = net.connect("unix:" + str(name))
            try:
                now = time.monotonic()
                for n in SIZES:
                    data = os.urandom(n)
                    assert peer.send(CTRL, data)
                    assert peer.recv(15000) == (CTRL, data)
                print(i, len(SIZES), "ok", round(time.monotonic() - now, 2))
            finally:
                peer.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("job")
    p.add_argument("--server", action="store_true")
    a = p.parse_args()
    assert re.fullmatch("fc-[0-9a-f]{16}", a.job)
    (server if a.server else client)(a.job)
