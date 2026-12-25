"""Per-connection macOS SSH socket tuning. No sysctls, proxies, or global routing changes."""

import array
import socket
import sys


def fdpass(mode, host, port):
    if sys.platform != "darwin":
        raise RuntimeError("socket presets require macOS")
    with socket.create_connection((host, int(port)), timeout=10) as s:
        s.settimeout(None)
        s.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        if mode in ("ack", "video"):
            s.setsockopt(socket.IPPROTO_TCP, 0x103, 1)  # TCP_SENDMOREACKS
        if mode == "video":
            s.setsockopt(socket.SOL_SOCKET, 0x1116, 3)  # SO_NET_SERVICE_TYPE, interactive video
        with socket.socket(fileno=1) as ipc:
            ipc.sendmsg(
                [b"\0"], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", [s.fileno()]))]
            )


if __name__ == "__main__":
    fdpass(*sys.argv[1:])
