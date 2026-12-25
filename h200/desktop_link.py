"""One SSH data stream, a fresh owner-only Live socket per user instruction.

Kind 0 opens a session (empty for the initial greeting). Other kinds are
session IDs. A zero-length record closes the matching session. SSH preserves
ordering. A late reply for a retired ID can never reach the next client.
"""

from contextlib import suppress
import os
from pathlib import Path
import select
import socket
import struct
import sys
import time

from relay import PULSE, validate
from transport import HEADER, send

ID = struct.Struct("!I")
MAX_RECORD = 65536
ACK_EVERY = 16
MAX_PULSES = 128
UNIX_BUF_SIZES = (524288, 262144, 131072, 65536)


def _tune_unix_socket(sock):
    for opt in (socket.SO_SNDBUF, socket.SO_RCVBUF):
        for size in UNIX_BUF_SIZES:
            try:
                sock.setsockopt(socket.SOL_SOCKET, opt, size)
                break
            except (OSError, AttributeError):
                continue


class Channel:
    def __init__(self, incoming, outgoing, path=None, *, bounded=False, upstream_ms=0):
        self.incoming = incoming
        self.outgoing = outgoing
        self.path = path
        self.client = None
        self.number = 0
        self.greeted = False
        self.buffer = bytearray()
        self.pulse_at = self.active_until = 0
        # Counts are per SSH stream, independent of Live's session IDs.
        self.pulses = self.confirmed = 0
        self.ack_enabled = bounded and path is None
        if upstream_ms not in (0, 1, 2, 4, 8, 16) or (path is not None and upstream_ms):
            raise ValueError("unexpected upstream pulse interval")
        self.upstream = upstream_ms / 1000

    def pulse_interval(self):
        if self.upstream:
            return self.upstream
        # The fixed interval won the interleaved HEVC echo trial.
        if not self.ack_enabled:
            return 0.001
        outstanding = self.pulses - self.confirmed
        if outstanding >= MAX_PULSES:
            return None
        if outstanding >= 112:
            return 0.020
        if outstanding >= 80:
            return 0.006
        if outstanding >= 48:
            return 0.002
        return 0.001

    def drop(self, notify=False):
        sock, self.client = self.client, None
        if sock is None:
            return
        with suppress(OSError):
            sock.shutdown(socket.SHUT_RDWR)
        sock.close()
        if notify:
            send(self.outgoing, self.number, b"")

    def attach(self, sock):
        if self.path is not None or not self.greeted:
            sock.close()
            raise ValueError("channel not ready")
        self.drop(notify=True)
        self.number += 1
        self.client = sock
        self.active_until = 0
        _tune_unix_socket(sock)
        sock.settimeout(2)
        send(self.outgoing, 0, ID.pack(self.number))

    def dispatch(self, kind, data):
        if kind == PULSE:
            if self.path is None and not data and self.ack_enabled:
                self.pulses += 1
                if self.pulses % ACK_EVERY == 0:
                    send(self.outgoing, PULSE, ID.pack(self.pulses))
            elif self.path is not None and len(data) == ID.size:
                (count,) = ID.unpack(data)
                if count == 0:
                    self.ack_enabled = True
                if self.confirmed < count <= self.pulses:
                    self.confirmed = count
            return
        if kind == 0:
            if self.path is None and not data and not self.greeted:
                self.greeted = True
                if self.ack_enabled:
                    send(self.outgoing, PULSE, ID.pack(0))
                return
            if self.path is None or len(data) != ID.size:
                raise ValueError("unexpected open")
            (number,) = ID.unpack(data)
            if not self.number < number < PULSE:
                raise ValueError("invalid session number")
            self.drop()
            self.number = number
            self.client = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            _tune_unix_socket(self.client)
            self.client.settimeout(2)
            try:
                self.client.connect(str(self.path))
            except OSError:
                self.drop(notify=True)
            return
        if kind != self.number or self.client is None:
            return
        if not data:
            self.drop()
            return
        if self.path is not None:
            self.active_until = time.monotonic() + 0.6
        try:
            self.client.sendall(data)
        except OSError:
            self.drop(notify=True)

    def read(self):
        block = os.read(self.incoming.fileno(), MAX_RECORD)
        if not block:
            raise EOFError
        self.buffer.extend(block)
        start = 0
        while len(self.buffer) - start >= HEADER.size:
            kind, count = HEADER.unpack_from(self.buffer, start)
            if count > MAX_RECORD:
                raise ValueError("oversized desktop record")
            stop = start + HEADER.size + count
            if stop > len(self.buffer):
                break
            self.dispatch(kind, self.buffer[start + HEADER.size : stop])
            start = stop
        if start:
            del self.buffer[:start]

    def wait(self, extra=()):
        fds = [self.incoming, *extra]
        if self.client is not None:
            fds.append(self.client)
        now = time.monotonic()
        timeout = None
        if (
            (self.path is not None or self.upstream)
            and self.client is not None
            and now < self.active_until
            and self.pulse_interval() is not None
        ):
            timeout = max(0, self.pulse_at - now)
        ready = select.select(fds, [], [], timeout)[0]
        if self.incoming in ready:
            self.read()
        if self.client is not None and self.client in ready:
            try:
                data = self.client.recv(MAX_RECORD)
            except OSError:
                data = b""
            if data:
                send(self.outgoing, self.number, data)
                if self.upstream:
                    self.active_until = time.monotonic() + 0.6
                self.pulse_at = time.monotonic() + (self.pulse_interval() or 0.020)
            else:
                self.drop(notify=True)
        now = time.monotonic()
        interval = self.pulse_interval()
        if (
            (self.path is not None or self.upstream)
            and self.client is not None
            and interval is not None
            and self.pulse_at <= now < self.active_until
        ):
            send(self.outgoing, PULSE, b"")
            self.pulses += 1
            self.pulse_at = now + interval
        return ready


def serve(channel):
    send(channel.outgoing, 0, b"")
    try:
        while True:
            channel.wait()
    except (EOFError, ConnectionError):
        pass
    finally:
        channel.drop()


if __name__ == "__main__":
    path = validate(Path(sys.argv[1]))
    serve(Channel(sys.stdin.buffer.raw, sys.stdout.buffer, path))
