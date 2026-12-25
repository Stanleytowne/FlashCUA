"""Exercise the Live C ABI at both ends, including fragmented frames, pings and EOF."""

import argparse
import os
from pathlib import Path
import socket
import tempfile

from live.wire import Net, CTRL, FRAME, SAY, TOKENS, parse_tokens, tokens
from transport import HEADER


def echo(net):
    listener = net.listen(0)
    assert listener
    try:
        print("ready", flush=True)
        c = net.accept(listener, 90000)
        assert c
        try:
            while True:
                msg = c.recv(5000)
                if not msg:
                    raise TimeoutError
                if msg == (CTRL, b"done"):
                    c.send(CTRL, b"ok")
                    return
                if msg[0] == FRAME:
                    c.send(TOKENS, tokens([(5, 6, True, b"click!350,100")]))
                else:
                    c.send(*msg)
        finally:
            c.close()
    finally:
        net.l.ln_close(listener)


def local_fragments(net):
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "fragment.sock"
        os.environ["FC_SOCKET"] = str(path)
        l = net.listen(0)
        assert l
        with socket.socket(socket.AF_UNIX) as sock:
            sock.connect(str(path))
            c = net.accept(l, 1000)
            assert c
            msg = HEADER.pack(SAY, 5) + b"12345"
            for b in msg[:-1]:
                sock.sendall(bytes([b]))
                assert c.recv(1) is None
            sock.sendall(msg[-1:] + HEADER.pack(CTRL, 0))
            assert c.recv(100) == (SAY, b"12345")
            assert c.recv(100) == (CTRL, b"")
            sock.sendall(HEADER.pack(FRAME, 9 << 20))
            try:
                c.recv(20)
            except ConnectionError:
                pass
            else:
                raise AssertionError("oversize accepted")
            c.close()
        net.l.ln_close(l)
        assert not path.exists()
    print("fragmentation, empty frame, limit and teardown passed")


def client(net, addr):
    c = net.connect("unix:" + str(addr))
    try:
        for n in (0, 5, 2048, 172833, 64, 128):
            b = os.urandom(n)
            assert c.send(SAY, b)
            assert c.recv(12000) == (SAY, b)
        for i in range(8):
            assert c.send(FRAME, os.urandom(4096 + i))
            k, msg = c.recv(5000)
            assert k == TOKENS and parse_tokens(msg) == [(5, 6, True, "click!350,100")]
        c.send(CTRL, b"done")
        assert c.recv(2000) == (CTRL, b"ok")
        print("echo test passed", round(c.rtt(), 2), "ms", flush=True)
    finally:
        c.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["echo", "fragments", "client"])
    p.add_argument("lib")
    p.add_argument("path", nargs="?")
    a = p.parse_args()
    net = Net(a.lib)
    if a.mode == "echo":
        echo(net)
    elif a.mode == "fragments":
        local_fragments(net)
    else:
        client(net, a.path)
