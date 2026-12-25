"""Open the Mac's direct TCP socket for the existing OpenSSH data connection.

OpenSSH still authenticates both ends and carries every byte. No relay, system
network changes, unencrypted application data or changes to the control channel.
"""

import os
import socket
import sys

DEFAULT_SERVICE = "6"


def service():
    return os.environ.get("FC_VIDEO_SERVICE", DEFAULT_SERVICE)


def nodelay():
    return os.environ.get("FC_TCP_NODELAY", "1") == "1"


def configure(stream):
    if nodelay():
        try:
            stream.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        except OSError:
            pass
    if sys.platform != "darwin":
        return False
    # macOS sys/socket.h: interactive video, responsive multimedia and
    # audio/video streaming. Scope the service class to this one SSH socket.
    mode = service()
    if mode not in ("3", "5", "6"):
        return False
    try:
        stream.setsockopt(socket.SOL_SOCKET, 0x1116, int(mode))
        return stream.getsockopt(socket.SOL_SOCKET, 0x1116) == int(mode)
    except OSError:
        return False


def main(host, port):
    with (
        socket.create_connection((host, int(port)), timeout=10) as stream,
        socket.socket(fileno=1) as ssh,
    ):
        stream.settimeout(None)
        configure(stream)
        socket.send_fds(ssh, [b"\x00"], [stream.fileno()])


if __name__ == "__main__":
    main(*sys.argv[1:])
