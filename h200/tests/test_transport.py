"""CPU-only protocol tests. No network, GPU, or real desktop."""

import io
from pathlib import Path
import select
import socket
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from relay import PULSE, bridge, listener, validate
from transport import HEADER, LIMIT, send, receive
from race import merge


class TransportTests(unittest.TestCase):
    def test_short_write(self):
        class Short(io.BytesIO):
            def write(self, data):
                return super().write(data[:11])

        stream = Short()
        for data in (b"", b"e", bytes(range(256)) * 300):
            send(stream, 1, data)
        stream.seek(0)
        for data in (b"", b"e", bytes(range(256)) * 300):
            self.assertEqual(receive(stream), (1, data))
        self.assertEqual(stream.read(), b"")

    def test_activity_and_teardown(self):
        app, relay = socket.socketpair()
        chan, peer = socket.socketpair()
        with (
            app,
            relay,
            chan,
            peer,
            chan.makefile("rb", buffering=0) as r,
            chan.makefile("wb") as w,
            peer.makefile("rb", buffering=0) as read,
            peer.makefile("wb") as write,
            app.makefile("rb", buffering=0) as rx,
            app.makefile("wb") as tx,
        ):
            task = threading.Thread(
                target=bridge, args=(relay, r, w, 4), kwargs=dict(active_ms=80), daemon=True
            )
            task.start()

            def readable(seconds):
                return bool(select.select([peer], [], [], seconds)[0])

            self.assertFalse(readable(0.04))
            send(write, PULSE, b"")
            self.assertFalse(readable(0.04))
            send(tx, 4, b"run")
            self.assertTrue(readable(1))
            self.assertEqual(receive(read), (4, b"run"))
            self.assertTrue(readable(0.4))
            self.assertEqual(receive(read), (PULSE, b""))
            time.sleep(0.14)
            while readable(0.002):
                self.assertEqual(receive(read), (PULSE, b""))
            self.assertFalse(readable(0.04))
            send(write, 1, b"resume")
            self.assertTrue(select.select([app], [], [], 1)[0])
            self.assertEqual(receive(rx), (1, b"resume"))
            self.assertTrue(readable(0.4))
            self.assertEqual(receive(read), (PULSE, b""))
            peer.shutdown(socket.SHUT_RDWR)
            task.join(timeout=2)
            self.assertFalse(task.is_alive())

    def test_fragmentation_limit(self):
        class Fragmented(io.BytesIO):
            def read(self, n):
                return super().read(min(1, n))

        data = Fragmented(HEADER.pack(1, 0) + HEADER.pack(5, 4) + b"abcd")
        self.assertEqual(receive(data), (1, b""))
        self.assertEqual(receive(data), (5, b"abcd"))
        with self.assertRaises(EOFError):
            receive(data)
        with self.assertRaises(ValueError):
            receive(io.BytesIO(HEADER.pack(1, LIMIT + 1)))

    def test_order_and_disconnection(self):
        def stream(n):
            f = io.BytesIO()
            for i in range(n):
                send(f, PULSE, b"")
                send(f, i, str(i).encode())
            f.seek(0)
            return f

        expected = [(i, str(i).encode()) for i in range(400)]
        self.assertEqual(list(merge([stream(160), stream(400)])), expected)
        self.assertEqual(list(merge([stream(400), stream(0)])), expected)

    def test_private_socket(self):
        with tempfile.TemporaryDirectory(dir="/tmp") as temp:
            folder = Path(temp)
            path = folder / "a.sock"
            folder.chmod(0o755)
            with self.assertRaises(PermissionError):
                validate(path)
            folder.chmod(0o700)
            with listener(path):
                self.assertTrue(path.is_socket())
                self.assertEqual(path.stat().st_mode & 0o777, 0o600)
                with self.assertRaises(OSError):
                    with listener(path):
                        pass
                self.assertTrue(path.is_socket())
            self.assertFalse(path.exists())


if __name__ == "__main__":
    unittest.main()
