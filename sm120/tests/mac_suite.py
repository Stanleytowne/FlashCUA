"""Test an already-started private worker via the app's real SSH data path.

Uses only local generated screens and the repository's recorded HEVC frames.
No screen capture, accessibility calls, mouse events or actions on real apps.
"""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path
import re
import socket
import subprocess
import sys
import tempfile
import threading

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [
    str(ROOT / "sm120"),
    str(ROOT / "h200/tests"),
    str(ROOT / "h200"),
    str(ROOT),
]
from pro_bridge import data_channel, upstream_ms  # noqa: E402
from screen_transport import service  # noqa: E402
from downlink import DEFAULT, PERIODS  # noqa: E402
from transport import send  # noqa: E402
from desktop_link import PULSE  # noqa: E402
from relay import listener  # noqa: E402
from client import BIN, prepare  # noqa: E402
from native_report import report, read_engine, rate  # noqa: E402


@contextmanager
def relay(job, pacing=None):
    if not re.fullmatch("fc-[a-f0-9]{16}", job):
        raise ValueError(job)
    with (
        tempfile.TemporaryDirectory(prefix="fc-test-", dir="/tmp") as d,
        data_channel(job) as stream,
    ):
        if pacing is not None:
            if pacing not in PERIODS:
                raise ValueError(pacing)
            send(stream.outgoing, PULSE, b"usec" + pacing.to_bytes(2, "big"))
        path = Path(d) / "test.sock"
        wake, stop = socket.socketpair()
        faults = []
        with wake, stop, listener(path) as server:

            def run():
                try:
                    while True:
                        events = stream.wait(
                            [wake, server] if stream.greeted else [wake]
                        )
                        if wake in events:
                            break
                        if server in events:
                            stream.attach(server.accept()[0])
                except Exception as e:
                    faults.append(e)
                finally:
                    stream.drop()

            thread = threading.Thread(target=run, daemon=True)
            thread.start()
            try:
                yield path
            finally:
                stop.sendall(b"\x01")
                thread.join(3)
                if faults:
                    raise faults[0]


def run(args):
    os.umask(0o077)
    os.chdir(ROOT)
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    frames = args.frames
    if frames is None and "replay" in args.tests:
        args.mode = "replay"
        prepare(args, out)
        frames = out / "frames"
    if "replay" in args.tests and len(list(frames.glob("*.hevc"))) != 120:
        raise RuntimeError("need 120 recorded frames")
    aim = ["live_replay.py", "--targets", str(BIN / "encode"), "--seed", "20261224"]
    options = {
        "aim": aim,
        "replay": ["live_replay.py", "--frames", str(frames)],
        "clicks": ["desktop_clicks.py", "--delay", "2"],
        "keys": ["desktop_keys.py", "--limit", "12", "--cases", "delay", "key", "type"],
        "fresh": ["fresh_grounding.py"],
        "aim2": aim,
    }
    normal, fast, window = PERIODS[args.pacing or DEFAULT]
    (out / "config.json").write_text(
        json.dumps(
            {
                "profile": args.tag,
                "tests": args.tests,
                "size": args.size,
                "conversion": "exact_bt709",
                "heartbeat": {
                    "down_ms": normal / 1000,
                    "up_ms": upstream_ms(),
                    "after_write_us": fast,
                    "window_ms": window,
                },
                "mac_service": service()
                if os.getenv("FC_NETWORK_RV", "1") == "1"
                else "0",
            }
        )
    )
    with relay(args.job, args.pacing) as path:
        for name in args.tests:
            print("test", name, flush=True)
            program, *opts = options[name]
            if program == "live_replay.py":
                opts.extend(["--size", args.size])
            dest = out / f"{name}.json"
            cmd = [
                sys.executable,
                "-u",
                "h200/tests/" + program,
                *opts,
                "--socket",
                str(path),
                "--lib",
                str(BIN / "libfcssh.dylib"),
                "--out",
                str(dest),
            ]
            with (out / f"{name}.log").open("x") as log:
                proc = subprocess.run(
                    cmd,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    timeout=420,
                    env={
                        **os.environ,
                        "FC_FIXTURE_SIZE": args.size,
                        "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "h200")]),
                    },
                )
            if not (name == "clicks" and proc.returncode == 1 and dest.is_file()):
                proc.check_returncode()
    print("done", out)


def summary(d, start):
    import statistics

    raw = (d / "counts.log").read_text().splitlines()
    body = []
    valid = False
    for line in raw:
        if line.startswith("ready after"):
            body.append(line)
        if m := re.match(r"session (\d+):", line):
            idx = int(m[1]) - start
            valid = idx > 0
            if valid:
                body.append("session " + str(idx) + line[m.end(1) :])
        if line.startswith("FC: measurement ") and valid:
            body.append(line)
    log = d / "engine.log"
    log.write_text("\n".join(body) + "\n")
    config = json.loads((d / "config.json").read_text())
    cases = config["tests"]
    ready, groups = read_engine(log, config["size"])
    if cases == ["aim", "replay", "clicks", "keys", "fresh", "aim2"]:
        result = report(d, BIN / "validate-ril", config["size"])
        print(
            "scores",
            result["clicks"]["clean"],
            result["replay"]["within_25px"],
            result["fresh"]["within_25px"],
        )
    else:
        result = {
            "ready_s": ready,
            "all_decode": rate([x for rows in groups.values() for x in rows]),
            "by_session": {k: rate(v) for k, v in groups.items()},
            "decode": {},
        }
        idx = 0
        for c in cases:
            dat = json.loads((d / (c + ".json")).read_text())
            if c == "clicks":
                counts = [len(row["actions"]) for row in dat["rows"]]
            elif c == "keys":
                counts = [len(row["actions"]) for row in dat]
            elif c == "fresh":
                counts = [1] * len(dat["rows"])
            else:
                counts = [len(dat["rows"])]
            samples = []
            for n in counts:
                idx += 1
                assert len(groups[idx]) == n, (c, idx, n, len(groups[idx]))
                samples.extend(groups[idx])
            result["decode"][c] = rate(samples)
            if c in ["aim", "aim2", "replay", "fresh"]:
                result[c] = dat["summary"]
                print(
                    c,
                    "rows",
                    len(dat["rows"]),
                    "P50 ms",
                    [
                        (k, round(statistics.median(r[k] for r in dat["rows"]), 1))
                        for k in ("action_ms", "server_ms", "network_and_queue_ms")
                    ],
                )
        assert len(groups) == idx
    (d / "result.json").write_text(json.dumps(result, indent=2) + "\n")
    print(
        "sessions",
        len(groups),
        "overall",
        result["all_decode"],
        "aim",
        result.get("aim_decode", result.get("by_session", {}).get(1)),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--job")
    p.add_argument("--size", choices=["1280x736", "1024x576"], default="1280x736")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames", type=Path)
    p.add_argument("--tag")
    p.add_argument("--pacing", type=int, choices=sorted(PERIODS))
    p.add_argument(
        "--tests",
        nargs="+",
        default=["aim", "replay", "clicks", "keys", "fresh", "aim2"],
    )
    p.add_argument("--summarize", action="store_true")
    p.add_argument("--offset", type=int, default=0)
    a = p.parse_args()
    if a.summarize:
        summary(a.out, a.offset)
    else:
        run(a)
