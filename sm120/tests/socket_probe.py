"""Pass a direct TCP connection to OpenSSH, keeping a local duplicate for A/B."""

from contextlib import contextmanager
from pathlib import Path
import shlex
import socket
import sys
import tempfile


def main():
    _, path, rv, host, port = sys.argv
    with (
        socket.create_connection((host, int(port)), timeout=10) as tcp,
        socket.socket(fileno=1) as dest,
        socket.socket(socket.AF_UNIX) as local,
    ):
        tcp.settimeout(None)
        if rv == "1":
            sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
            from screen_transport import configure

            assert configure(tcp)
        local.connect(path)
        for s in local, dest:
            socket.send_fds(s, [b"\x00"], [tcp.fileno()])


@contextmanager
def measured(job, rv=False):
    from pro_bridge import connection

    with (
        tempfile.TemporaryDirectory(prefix="fctcp-", dir="/tmp") as d,
        socket.socket(socket.AF_UNIX) as listener,
    ):
        path = d + "/client"
        listener.bind(path)
        listener.listen(1)
        listener.settimeout(15)
        command = (
            shlex.join(
                [
                    sys.executable,
                    "-I",
                    "-B",
                    str(Path(__file__).resolve()),
                    path,
                    str(int(rv)),
                ]
            )
            + " %h %p"
        )
        with connection("data " + job, fdpass=command) as (w, r):
            c, _ = listener.accept()
            with c:
                data, fds, _, _ = socket.recv_fds(c, 1, 1)
                assert len(fds) == 1 and data == b"\x00"
                with socket.socket(fileno=fds[0]) as tcp:
                    yield w, r, tcp


if __name__ == "__main__":
    main()
