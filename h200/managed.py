"""Remote end of a foreground Mac session. Stop our child when the SSH control pipe closes."""

import argparse
from contextlib import suppress
import json
import os
from pathlib import Path
import re
import select
import signal
import subprocess
import time


def live_profile(profile, desktop, measure):
    # Older Mac bundles passed "balanced". They must not turn quantization on.
    if profile == "native" or (desktop and not measure):
        return "mtp5p"
    return profile


def emit(**kwargs):
    print(json.dumps(kwargs), flush=True)


def exit_reason(log, code):
    if code == 124:
        return "expired"
    if not code:
        return "closed"
    with log.open("rb") as f:
        line = f.readline(1024)
    if line.startswith(
        (b"Another FlashCUA command", b"GPU 6 has active", b"GPU 6 busy")
    ):
        return "busy"
    if line.startswith(
        (b"Recheck the allocation", b"GPU mapping changed", b"Wrong node/user")
    ):
        return "allocation"
    return "failed"


def main(a, *, runtime="h200"):
    home = Path(__file__).resolve().parents[2]
    if not re.fullmatch(r"fc-[a-f0-9]{16}", a.name):
        raise ValueError("bad session name")
    os.umask(0o077)
    if runtime not in {"h200", "sm120"}:
        raise ValueError("unknown worker")
    profile = (
        live_profile(a.profile, a.desktop, a.measure)
        if runtime == "h200"
        else a.profile
    )
    log = home / "logs" / (a.name + ".log")
    with log.open("xb") as output:
        proc = subprocess.Popen(
            [
                str(home / "src" / runtime / "profile.sh"),
                "live",
                profile,
                a.name,
                a.size,
                str(a.sessions),
            ],
            cwd=home,
            stdin=subprocess.DEVNULL,
            stdout=output,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            env={
                **os.environ,
                "FC_MEASURE": "1" if a.measure else "0",
                "FC_DESKTOP": "1" if a.desktop else "0",
            },
        )
    started = time.monotonic()
    ready = False

    def stop(*_):
        raise SystemExit("control connection ended")

    try:
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, stop)
        while proc.poll() is None:
            if not ready:
                flags = list((home / "run").glob(a.name + "-*/ready"))
                if flags and (home / "run" / (a.name + ".sock")).is_socket():
                    ready = True
                    emit(
                        ready=True,
                        startup_s=round(time.monotonic() - started, 2),
                        log=str(log),
                    )
            if select.select([0], [], [], 0.25)[0] and not os.read(0, 1):
                return
        emit(
            ready=ready,
            exit=proc.returncode,
            log=str(log),
            reason=exit_reason(log, proc.returncode),
        )
    finally:
        for sig in (signal.SIGHUP, signal.SIGTERM, signal.SIGINT):
            signal.signal(sig, signal.SIG_IGN)
        if proc.poll() is None:
            # The process group is a new session belonging exclusively to this child.
            with suppress(ProcessLookupError):
                os.killpg(proc.pid, signal.SIGTERM)
            try:
                proc.wait(timeout=26)
            except subprocess.TimeoutExpired:
                with suppress(ProcessLookupError):
                    os.killpg(proc.pid, signal.SIGKILL)
                proc.wait()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument(
        "profile",
        choices=["native", "fast", "balanced", "bf16", "mtp", "mtp5", "mtp4p", "mtp5p"],
    )
    p.add_argument("name")
    p.add_argument(
        "size",
        choices=[
            "1280x736",
            "1152x640",
            "1024x576",
            "960x544",
            "768x448",
            "640x384",
            "all",
        ],
    )
    p.add_argument("sessions", type=int, choices=range(1, 10))
    p.add_argument(
        "--desktop", action="store_true", help="Private sessions until the Mac quits"
    )
    p.add_argument("--measure", action="store_true")
    main(p.parse_args())
