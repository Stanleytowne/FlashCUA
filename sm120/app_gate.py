"""Forced SSH command for the private Mac key. No free-form commands or paths."""

import os
from pathlib import Path
import re
import sys
from types import SimpleNamespace

HOME = Path(__file__).resolve().parents[2]
NAME = r"fc-[a-f0-9]{16}"


def main(command):
    os.umask(0o077)
    os.chdir(HOME)
    os.environ["CUDA_VISIBLE_DEVICES"] = ""
    sys.path.insert(0, str(HOME / "src/h200"))
    if command == "flashcua probe":
        print("FlashCUA/1 sm120")
        return
    m = re.fullmatch(rf"flashcua data ({NAME})", command)
    if m:
        from desktop_link import serve, validate

        sys.path.insert(0, str(HOME / "src/sm120"))
        from downlink import ProChannel

        path = validate(HOME / "run" / (m[1] + ".sock"))
        serve(ProChannel(sys.stdin.buffer.raw, sys.stdout.buffer, path))
        return
    m = re.fullmatch(rf"flashcua run ({NAME}) (1280x736|1024x576)", command)
    if m:
        from managed import main as supervise

        supervise(
            SimpleNamespace(
                profile="native",
                name=m[1],
                size=m[2],
                sessions=1,
                desktop=True,
                measure=False,
            ),
            runtime="sm120",
        )
        return
    raise SystemExit("Only FlashCUA data and control are available.")


if __name__ == "__main__":
    main(os.environ.get("SSH_ORIGINAL_COMMAND", ""))
