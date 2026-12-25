"""Run one unmodified Live profile on recorded/simulated screens via the Mac relay."""

import argparse
import json
import os
from pathlib import Path
import re
import select
import subprocess
import sys
from types import SimpleNamespace

from native_report import report
from client import BIN, ROOT, prepare
from transport import common, link


def run(a):
    os.umask(0o077)
    os.chdir(ROOT)
    where = a.out.resolve()
    where.mkdir(parents=True, exist_ok=False)
    if a.frames is None:
        prepare(SimpleNamespace(mode="replay", size="1280x736"), where)
        a.frames = where / "frames"
    if len(list(a.frames.glob("*.hevc"))) != 120:
        raise ValueError("Expected 120 encoded screenshots")
    live = "live_replay.py"
    aim = [live, "--targets", str(BIN / "encode"), "--seed", "20261224"]
    tests = {
        "aim": aim,
        "replay": [live, "--frames", str(a.frames)],
        "clicks": ["desktop_clicks.py", "--delay", "2"],
        "keys": ["desktop_keys.py", "--limit", "12", "--cases", "delay", "key", "type"],
        "fresh": ["fresh_grounding.py"],
        "aim2": aim,
    }
    if not a.main_only:
        tests["replay2"] = [live, "--frames", str(a.frames)]
    (where / "config.json").write_text(
        json.dumps(
            dict(
                profile=a.profile,
                size="1280x736",
                conversion="exact_bt709"
                if a.profile in ("mtp4p", "mtp5p")
                else "swscale",
                heartbeat="fixed_1ms",
                draft_temperature_scale=0.75
                if a.profile in ("mtp4p", "mtp5p")
                else None,
            )
        )
    )
    cmd = [sys.executable, "-u", "h200/desktop.py", "--profile", a.profile, "--measure"]
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE) as child:
        try:
            if not select.select([child.stdout], [], [], 300)[0]:
                raise TimeoutError("Worker not ready")
            status = json.loads(child.stdout.readline())
            print(status, flush=True)
            if status.get("status") != "ready":
                raise RuntimeError("Worker unavailable")
            job = status["job"]
            if not re.fullmatch(r"fc-[a-f0-9]{16}", job):
                raise ValueError(job)
            for name, (script, *args) in tests.items():
                print(name, flush=True)
                path = where / (name + ".json")
                command = [
                    sys.executable,
                    "-u",
                    "h200/tests/" + script,
                    *args,
                    "--socket",
                    status["relay"].removeprefix("unix:"),
                    "--lib",
                    str(BIN / "libfcssh.dylib"),
                    "--out",
                    str(path),
                ]
                with (where / (name + ".log")).open("x") as out:
                    r = subprocess.run(
                        command,
                        stdout=out,
                        stderr=subprocess.STDOUT,
                        env={
                            **os.environ,
                            "PYTHONPATH": os.pathsep.join(
                                [str(ROOT), str(ROOT / "h200")]
                            ),
                        },
                        timeout=420,
                    )
                # A complete but imperfect click run returns 1.
                if not (name == "clicks" and r.returncode == 1 and path.is_file()):
                    r.check_returncode()
        finally:
            child.stdin.close()
    defaults = argparse.ArgumentParser()
    common(defaults)
    with link(
        defaults.parse_args([]),
        f"grep -E '^(session [0-9]+(:| over:)|FC: measurement |ready after |warm-up |FC: using SM90|FC: exact BT|FC: standard rejection|FC: prepared single)' logs/{job}.log",
    ) as (_, reader):
        (where / "engine.log").write_bytes(reader.read())
    result = report(where)
    print(
        result["all_decode"],
        "clean",
        result["clicks"]["clean"],
        "fresh",
        result["fresh"]["within_25px"],
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--profile",
        choices=["bf16", "mtp", "mtp5", "mtp4p", "mtp5p", "balanced"],
        required=True,
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--frames", type=Path)
    p.add_argument(
        "--main-only",
        action="store_true",
        help="Run the 50 scored sessions without the supplementary replay",
    )
    run(p.parse_args())
