"""Private framed pipe to a single worker. No TCP/UDP listener or inbound NAT required."""

import argparse
import contextlib
import io
import json
from pathlib import Path
import random
import shlex
import statistics
import struct
import subprocess
import sys
import time

HEADER = struct.Struct("!II")
LIMIT = 8 << 20
PING, IMAGE, VIDEO, TEXT, RESET = range(5)


def send(w, kind, buf):
    if len(buf) > LIMIT:
        raise ValueError("oversized message")
    record = HEADER.pack(kind, len(buf)) + buf
    offset = w.write(record)
    while offset != len(record):
        if not offset:
            raise BrokenPipeError("SSH stream stopped accepting data")
        n = w.write(memoryview(record)[offset:])
        if not n:
            raise BrokenPipeError("SSH stream stopped accepting data")
        offset += n
    w.flush()


def read_exact(r, n):
    data = bytearray()
    while len(data) < n:
        part = r.read(n - len(data))
        if not part:
            raise EOFError("stream closed")
        data.extend(part)
    return bytes(data)


def receive(r):
    h = read_exact(r, HEADER.size)
    kind, size = HEADER.unpack(h)
    if size > LIMIT:
        raise ValueError("oversized frame")
    return kind, read_exact(r, size)


class Decoder:
    def __init__(self):
        import av
        from PIL import Image

        self.av, self.Image = av, Image
        self.reset()

    def reset(self):
        self.ctx = self.av.CodecContext.create("hevc", "r")
        self.ctx.thread_count = 1

    def decode(self, kind, data):
        if kind == VIDEO:
            frames = self.ctx.decode(self.av.Packet(data))
            if len(frames) != 1:
                raise ValueError(f"expected a complete low-delay frame, got {len(frames)}")
            return frames[0].to_ndarray(format="rgb24", threads=1)
        if kind == IMAGE:
            import numpy as np

            with self.Image.open(io.BytesIO(data)) as im:
                if im.width * im.height > 4096 * 4096:
                    raise ValueError("frame too large")
                return np.asarray(im.convert("RGB"))
        raise ValueError(kind)


def service():
    d = Decoder()
    while True:
        try:
            kind, data = receive(sys.stdin.buffer)
        except EOFError:
            return
        start = time.perf_counter_ns()
        if kind == RESET:
            d.reset()
        elif kind in (IMAGE, VIDEO):
            pixels = d.decode(kind, data)
            assert pixels.shape == (736, 1280, 3)
        elif kind != PING:
            raise ValueError(kind)
        send(sys.stdout.buffer, kind, struct.pack("!Q", time.perf_counter_ns() - start))


@contextlib.contextmanager
def link(args, cmd):
    remote = "cd " + shlex.quote(args.root) + " && " + cmd
    ssh = [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oCompression=no",
        "-oConnectTimeout=10",
        "-oControlMaster=no",
        "-oControlPath=none",
        "-oServerAliveInterval=15",
        "-oServerAliveCountMax=3",
    ]
    if args.qos:
        ssh += ["-oIPQoS=" + args.qos]
    mode = getattr(args, "socket_mode", "default")
    if mode != "default":
        if sys.platform != "darwin":
            raise RuntimeError("socket presets require macOS")
        cfg = subprocess.check_output(["ssh", "-G", "-T", args.jump], text=True)
        data = dict(line.split(" ", 1) for line in cfg.splitlines() if " " in line)
        if any(data.get(k, "none") != "none" for k in ("proxycommand", "proxyjump")):
            raise ValueError("Use the default socket to preserve your configured SSH proxy")
        params = [
            sys.executable,
            str(Path(__file__).with_name("fastsocket.py").resolve()),
            mode,
            data["hostname"],
            data["port"],
        ]
        command = shlex.join(params).replace("%", "%%")
        ssh += ["-oProxyUseFdpass=yes", "-oProxyCommand=" + command]
    inner = [
        "ssh",
        "-T",
        "-oBatchMode=yes",
        "-oCompression=no",
        "-oConnectTimeout=10",
        "-oServerAliveInterval=15",
        "-oServerAliveCountMax=3",
        args.node,
        remote,
    ]
    p = subprocess.Popen(
        ssh + [args.jump, shlex.join(inner)], stdin=subprocess.PIPE, stdout=subprocess.PIPE
    )
    try:
        yield p.stdin, p.stdout
    finally:
        with contextlib.suppress(BrokenPipeError):
            p.stdin.close()
        try:
            p.wait(timeout=10)
        except subprocess.TimeoutExpired:
            p.terminate()
            p.wait()
        p.stdout.close()


def common(parser):
    config = Path.home() / ".config/flashcua/h200/server.json"
    defaults = json.loads(config.read_text()) if config.is_file() else {}
    for name in ("jump", "node", "root"):
        parser.add_argument("--" + name, default=defaults.get(name), required=name not in defaults)
    parser.add_argument("--qos", default=None)
    parser.add_argument(
        "--socket-mode", choices=["default", "nodelay", "ack", "video"], default="default"
    )


def stats(xs):
    xs = sorted(xs)
    return [round(q, 3) for q in [xs[0], statistics.median(xs), xs[(95 * len(xs) - 1) // 100], xs[-1]]]


def benchmark(args):
    rng = random.Random(42)
    trace = []
    from PIL import Image

    folder = Path(args.frames)
    sources = sorted((Path(__file__).resolve().parents[1] / "ril/workload").glob("ep*/screen-*.png"))
    frames = sorted(folder.glob("*.hevc"))
    assert len(sources) == len(frames) > 0
    jpeg = []
    for f in sources:
        with Image.open(f) as im:
            buf = io.BytesIO()
            im.convert("RGB").resize((1280, 736), Image.Resampling.BILINEAR).save(
                buf, "JPEG", quality=90, subsampling=0
            )
            jpeg.append(buf.getvalue())
    cmd = "CUDA_VISIBLE_DEVICES= OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 nice -n 15 env/bin/python -B src/h200/transport.py --service"
    with link(args, cmd) as (w, r):

        def ping(kind, payload):
            t = time.perf_counter_ns()
            send(w, kind, payload)
            k, out = receive(r)
            elapsed = (time.perf_counter_ns() - t) / 1e6
            assert k == kind
            return (elapsed, struct.unpack("!Q", out)[0] / 1e6)

        for k, b in [(PING, b"123"), (IMAGE, jpeg[0]), (VIDEO, frames[0].read_bytes())]:
            print("warm", k, ping(k, b), flush=True)
        for i, f in enumerate(frames):
            if sources[i].name == "screen-0000.png":
                ping(RESET, b"")
            order = [(PING, b"1" * 64), (VIDEO, f.read_bytes()), (IMAGE, jpeg[i])]
            rng.shuffle(order)
            for kind, buf in order:
                elapsed, cpu = ping(kind, buf)
                trace.append(
                    dict(i=i, kind=kind, bytes=len(buf), ms=elapsed, cpu=cpu, network=elapsed - cpu)
                )
    Path(args.out).write_text(json.dumps(trace, indent=1) + "\n")
    for k in [PING, IMAGE, VIDEO]:
        print(
            k,
            {
                s: stats([item[s] for item in trace if item["kind"] == k])
                for s in ("bytes", "ms", "network", "cpu")
            },
        )
    print(
        "paired jpeg - hevc",
        stats(
            [
                sum(
                    item["ms"] * (1 if item["kind"] == IMAGE else -1)
                    for item in trace
                    if item["i"] == i and item["kind"] != PING
                )
                for i in range(len(frames))
            ]
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    common(p)
    p.add_argument("--service", action="store_true")
    p.add_argument("--frames")
    p.add_argument("--out", default="link.json")
    a = p.parse_args()
    service() if a.service else benchmark(a)
