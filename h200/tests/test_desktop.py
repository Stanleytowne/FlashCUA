"""Worker lifecycle checks with two local pipes and no desktop, SSH or GPU."""

from contextlib import contextmanager
import io
import os
from pathlib import Path
import socket
import sys
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from desktop import supervise
from desktop_link import ACK_EVERY, Channel, ID, MAX_PULSES, MAX_RECORD, serve
from relay import listener, PULSE
from transport import HEADER, receive
from managed import exit_reason


class Desktop(unittest.TestCase):
    def test_heartbeat_backpressure(self):
        pipe = io.BytesIO()
        local = Channel(None, pipe, bounded=True)
        remote = Channel(None, None, Path("server"))
        self.assertEqual(remote.pulse_interval(), 0.001)
        default = Channel(None, pipe)
        default.dispatch(0, b"")
        for _ in range(MAX_PULSES):
            default.dispatch(PULSE, b"")
        self.assertEqual(pipe.getvalue(), b"")
        local.dispatch(0, b"")
        hello = pipe.getvalue()
        self.assertEqual(hello, HEADER.pack(PULSE, 4) + ID.pack(0))
        remote.dispatch(PULSE, ID.pack(0))
        intervals = []
        for n in range(MAX_PULSES):
            intervals.append(remote.pulse_interval())
            remote.pulses += 1
            local.dispatch(PULSE, b"")
        self.assertEqual(intervals, sorted(intervals))
        self.assertIsNone(remote.pulse_interval())
        # Full pulse window must never gate an actual packet.
        with self.pipe() as (tx, rx):
            remote.number = 1
            remote.client = tx
            remote.dispatch(1, b"response")
            self.assertEqual(rx.recv(8), b"response")
        remote.dispatch(PULSE, ID.pack(MAX_PULSES + 1))
        self.assertIsNone(remote.pulse_interval())
        pipe.seek(len(hello))
        for i in range(ACK_EVERY, MAX_PULSES + 1, ACK_EVERY):
            k, b = receive(pipe)
            self.assertEqual((k, b), (PULSE, ID.pack(i)))
            remote.dispatch(k, b)
        remote.dispatch(PULSE, ID.pack(ACK_EVERY))
        self.assertEqual(remote.confirmed, MAX_PULSES)
        self.assertEqual(remote.pulse_interval(), 0.001)

    def test_log_mapping(self):
        with tempfile.TemporaryDirectory() as folder:
            f = Path(folder, "worker.log")
            for line, state in [
                ("GPU 6 has active compute processes", "busy"),
                ("GPU 6 busy (64 MiB)", "busy"),
                ("Another FlashCUA command is active", "busy"),
                ("GPU mapping changed", "allocation"),
                ("Recheck the allocation before reuse", "allocation"),
                ("Failed to load", "failed"),
            ]:
                f.write_text(line + "\n")
                self.assertEqual(exit_reason(f, 1), state)
            self.assertEqual(exit_reason(f, 124), "expired")
            self.assertEqual(exit_reason(f, 0), "closed")

    def test_control(self):
        from queue import Queue

        for reason in ("during_load", "busy", "multiple", "expired"):
            with (
                self.subTest(reason=reason),
                tempfile.TemporaryDirectory(dir="/tmp") as d,
            ):
                path = Path(d, "app.sock")
                parent, writer = os.pipe()
                ctrl, remote = os.pipe()
                states = Queue()
                opts = SimpleNamespace(remote="fc-test.sock")
                with (
                    os.fdopen(parent, "rb") as p,
                    os.fdopen(ctrl, "rb") as r,
                    os.fdopen(writer, "wb", buffering=0) as w,
                    os.fdopen(remote, "wb", buffering=0) as s,
                    patch("desktop.announce", side_effect=lambda **x: states.put(x)),
                    listener(Path(d, "mock.sock")) as mock,
                    self.pipe() as pair,
                    pair[0].makefile("rwb", buffering=0) as up,
                    pair[1].makefile("rwb", buffering=0) as down,
                ):
                    relay = Thread(
                        target=serve,
                        args=(Channel(down, down, Path(d, "mock.sock")),),
                        daemon=True,
                    )
                    relay.start()
                    mock.settimeout(2)
                    t = Thread(
                        target=supervise,
                        args=(opts, p, r, path, Channel(up, up)),
                        daemon=True,
                    )
                    t.start()
                    if reason == "during_load":
                        w.close()
                    elif reason == "busy":
                        s.write(b'{"ready":false,"exit":1,"reason":"busy"}\n')
                        self.assertEqual(states.get(timeout=2)["status"], "busy")
                    else:
                        s.write(b'{"ready":true,"startup_s":98.2}\n')
                        self.assertEqual(
                            states.get(timeout=2)["relay"], "unix:" + str(path)
                        )
                        self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                        for _ in range(2):
                            with socket.socket(
                                socket.AF_UNIX, socket.SOCK_STREAM
                            ) as client:
                                client.settimeout(2)
                                client.connect(str(path))
                                server, _ = mock.accept()
                                with server:
                                    server.settimeout(2)
                                    client.sendall(b"abc")
                                    self.assertEqual(server.recv(3), b"abc")
                                    server.sendall(b"def")
                                    self.assertEqual(client.recv(3), b"def")
                        if reason == "multiple":
                            w.close()
                        else:
                            s.write(b'{"ready":true,"exit":124,"reason":"expired"}\n')
                            self.assertEqual(states.get(timeout=2)["status"], "expired")
                    t.join(timeout=2)
                    self.assertFalse(t.is_alive())
                    self.assertFalse(path.exists())
                    pair[0].shutdown(socket.SHUT_RDWR)
                    relay.join(timeout=2)
                    self.assertFalse(relay.is_alive())

    @contextmanager
    def pipe(self):
        a, b = socket.socketpair()
        with a, b:
            yield a, b

    def test_fragmentation_and_isolation(self):
        with (
            self.pipe() as pair,
            self.pipe() as ends,
            pair[0].makefile("rwb", buffering=0) as stream,
        ):
            ch = Channel(stream, stream)
            ch.dispatch(0, b"")
            ch.attach(ends[0])
            packet = HEADER.pack(1, 3) + b"abc"
            for byte in packet:
                pair[1].sendall(bytes([byte]))
                ch.read()
            self.assertEqual(ends[1].recv(3), b"abc")
            with self.pipe() as fresh:
                ch.attach(fresh[0])
                ch.dispatch(1, b"old")
                ch.dispatch(1, b"")
                ch.dispatch(2, b"new")
                self.assertEqual(fresh[1].recv(3), b"new")
                self.assertEqual(ends[1].recv(3), b"")
                pair[1].sendall(HEADER.pack(2, MAX_RECORD + 1))
                with self.assertRaises(ValueError):
                    ch.read()
                ch.drop()


if __name__ == "__main__":
    unittest.main()
