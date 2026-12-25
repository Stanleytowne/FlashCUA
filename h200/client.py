"""Private single-GPU Live runner. Replay and targets never access the desktop."""

import argparse
from copy import copy
import json
import os
from pathlib import Path
import secrets
import shlex
import subprocess
import sys
import tempfile
from relay import listener, tunnel
from transport import common, link
from metrics import dist, summarize_live

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / ".build/h200"
BIN = BUILD / "bin"


def prepare(a, where):
    if (
        not (BIN / "libfcssh.dylib").exists()
        or not (BIN / "encode").exists()
        or (a.mode == "panel" and not (BIN / "Live").exists())
    ):
        subprocess.run(
            [str(ROOT / "h200/build_mac.sh")]
            + (["--replay-only"] if a.mode != "panel" else []),
            cwd=ROOT,
            check=True,
        )
    if a.mode != "replay":
        return
    images = sorted((ROOT / "ril/workload").glob("ep*/screen-*.png"))
    if len(images) != 120:
        raise ValueError("expected the original 120 workload screenshots")
    with (where / "encode.log").open("x") as out:
        subprocess.run(
            [str(BIN / "encode"), str(where / "frames"), *map(str, images)],
            env={**os.environ, "FC_SIZE": a.size},
            stdout=out,
            check=True,
        )


def read_status(r):
    line = r.readline()
    if not line:
        raise ConnectionError("the private worker disconnected")
    result = json.loads(line)
    if result.get("exit", 0) or not result.get("ready"):
        raise RuntimeError(f"worker failed, see {result['log']} on the node")
    return result


def one_session(a, i, sock, where):
    client = None
    with listener(sock) as server:
        if a.mode != "panel":
            path = where / f"{a.mode}-{i}.json"
            log = where / f"{a.mode}-{i}.log"
            args = [
                sys.executable,
                "-u",
                "h200/tests/live_replay.py",
                "--lib",
                str(BIN / "libfcssh.dylib"),
                "--socket",
                str(sock),
                "--size",
                a.size,
                *(
                    ["--frames", str(where / "frames")]
                    if a.mode == "replay"
                    else [
                        "--targets",
                        str(BIN / "encode"),
                        "--seed",
                        str(a.seed + i - 1),
                    ]
                ),
                "--out",
                str(path),
            ]
            with log.open("x") as out:
                client = subprocess.Popen(
                    args,
                    cwd=ROOT,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                    env={
                        **os.environ,
                        "PYTHONPATH": os.pathsep.join([str(ROOT), str(ROOT / "h200")]),
                    },
                )
            server.settimeout(15)
        else:
            print(
                "Open this command manually on an isolated desktop. It can capture the screen and execute actions.",
                flush=True,
            )
            print(
                shlex.join(
                    [
                        str(BIN / "Live"),
                        "app",
                        "--relay",
                        "unix:" + str(sock),
                        "--size",
                        a.size,
                    ]
                ),
                flush=True,
            )
            server.settimeout(300)
        try:
            conn, _ = server.accept()
            with conn:
                tunnel(a, conn)
            if client:
                if client.wait(timeout=12) != 0:
                    raise RuntimeError(f"Replay failed. See {log}")
                data = json.loads(path.read_text())["summary"]
                if a.mode == "targets":
                    print(
                        f"Session {i} · {data['hits']}/{data['goal']} targets · {data['attempts']} attempts · "
                        f"{data['elapsed_ms'] / 1000:.2f} s · "
                        f"median {data['action_ms']['median']:.1f} ms including rendering and encoding",
                        flush=True,
                    )
                    return
                if data["n"] != 36:
                    raise RuntimeError("incomplete replay")
                print(
                    f"Session {i} · "
                    f"server {data['server_ms']['median']:.1f} ms · "
                    f"round trip {data['action_ms']['median']:.1f} ms p95 {data['action_ms']['p95']:.1f} ms · "
                    f"within 25 px {data['within_25px']}/36",
                    flush=True,
                )
        finally:
            if client and client.poll() is None:
                client.terminate()
                client.wait()


def plan(a, where):
    """Use one resident engine for a resolution comparison with identical targets."""
    if a.mode != "sweep":
        prepare(a, where)
        return [(a, i, where) for i in range(1, a.sessions + 1)]
    if a.sessions != 1 or a.size != "1280x736":
        raise ValueError("sweep uses its own session schedule and sizes")
    cases = []
    sizes = ("1280x736", "768x448", "640x384", "1024x576")
    for mode, order in (("replay", sizes), ("targets", reversed(sizes))):
        for size in order:
            test = copy(a)
            test.mode = mode
            test.size = size
            path = where / size
            path.mkdir(exist_ok=True)
            prepare(test, path)
            cases.append((test, 1, path))
    cases.append((cases[0][0], 2, cases[0][2]))
    return cases


def sweep_report(a, cases, where, info):
    results = []
    for case, i, path in cases:
        run = json.loads((path / f"{case.mode}-{i}.json").read_text())
        if case.mode == "replay":
            data = [
                line.split() for line in (path / "encode.log").read_text().splitlines()
            ]
            run["encoding"] = dict(
                total_bytes=sum(int(r[1]) for r in data),
                ms=dist(float(r[2]) for r in data),
            )
        results.append(dict(mode=case.mode, **run))
    report = dict(
        profile=a.profile,
        pulse_ms=a.pulse,
        active_ms=a.active_ms,
        ready_s=info["startup_s"],
        runs=results,
    )
    out = where / "summary.json"
    out.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
    print("Results", out)


def main(a):
    os.umask(0o077)
    if a.mode == "panel" and a.sessions != 1:
        raise ValueError("one panel at a time")
    name = "fc-" + secrets.token_hex(8)
    where = BUILD / "runs" / name
    where.mkdir(parents=True, mode=0o700)
    a.remote = name + ".sock"
    a.up = 0
    (where / "config.json").write_text(json.dumps(vars(a), indent=2) + "\n")
    print("Local run", where, flush=True)
    cases = plan(a, where)
    cmd = shlex.join(
        [
            "env",
            "CUDA_VISIBLE_DEVICES=",
            "python3",
            "-B",
            "src/h200/managed.py",
            a.profile,
            name,
            "all" if a.mode == "sweep" else a.size,
            str(len(cases)),
        ]
    )
    print(
        "Starting one foreground session on GPU 6. Worker log",
        Path(a.root) / "logs" / (name + ".log"),
        flush=True,
    )
    with (
        tempfile.TemporaryDirectory(prefix="fcl-", dir="/tmp") as d,
        link(a, cmd) as (_, r),
    ):
        info = read_status(r)
        print("Ready in", info["startup_s"], "seconds", flush=True)
        for case, i, path in cases:
            if a.mode == "sweep":
                print(case.mode, case.size, flush=True)
            one_session(case, i, Path(d) / "live.sock", path)
        status = read_status(r)
        if status.get("exit") != 0:
            raise RuntimeError(status)
        print("Worker stopped", flush=True)
    if a.mode == "sweep":
        return sweep_report(a, cases, where, info)
    if a.mode != "panel":
        runs = {
            path.stem: json.loads(path.read_text())
            for path in sorted(where.glob(f"{a.mode}-*.json"))
        }
        if len(runs) != a.sessions:
            raise RuntimeError("missing session")
        overall = summarize_live(
            [row for run in runs.values() for row in run["rows"]], grid=False
        )
        if a.mode == "replay":
            logs = [
                line.split() for line in (where / "encode.log").read_text().splitlines()
            ]
            encoding = dict(
                frames=len(logs),
                total_bytes=sum(int(x[1]) for x in logs),
                ms=dist(float(x[2]) for x in logs),
            )
        else:
            targets = [t for run in runs.values() for t in run["target_intervals_ms"]]
            summaries = [run["summary"] for run in runs.values()]
            overall.update(
                hits=len(targets),
                goal=sum(r["goal"] for r in summaries),
                complete_sessions=sum(r["completed"] for r in summaries),
                interval_ms=dist(targets),
                elapsed_ms=sum(r["elapsed_ms"] for r in summaries),
            )
            encoding = dict(
                render_encode_ms=dist(
                    row["render_encode_ms"] for r in runs.values() for row in r["rows"]
                )
            )
        report = dict(
            mode=a.mode,
            profile=a.profile,
            pulse_ms=a.pulse,
            active_ms=a.active_ms,
            ready_s=info["startup_s"],
            mac_encoding=encoding,
            overall=overall,
            runs=runs,
        )
        path = where / "summary.json"
        path.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n")
        print(
            f"Overall · {overall['n']} turns · "
            f"round trip {overall['action_ms']['median']:.1f} ms p95 {overall['action_ms']['p95']:.1f} ms"
        )
        print("Results", path)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument(
        "mode",
        choices=("replay", "targets", "sweep", "panel"),
        help="panel only prints the manual app command",
    )
    p.add_argument(
        "--profile",
        choices=["fast", "balanced", "bf16", "mtp", "mtp5", "mtp4p", "mtp5p"],
        default="bf16",
    )
    p.add_argument(
        "--size",
        choices=["1280x736", "1152x640", "1024x576", "960x544", "768x448", "640x384"],
        default="1280x736",
    )
    p.add_argument("--sessions", type=int, choices=range(1, 10), default=1)
    p.add_argument("--pulse", type=int, choices=range(0, 101), metavar="MS", default=1)
    p.add_argument(
        "--active-ms", type=int, choices=range(0, 60001), metavar="MS", default=600
    )
    p.add_argument(
        "--seed",
        type=int,
        default=20261224,
        help="first target sequence, incremented per session",
    )
    main(p.parse_args())
