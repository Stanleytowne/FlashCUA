"""Ground 36 recorded targets as independent instructions, using original Live defaults."""

import argparse
import json
import os
from pathlib import Path
import struct
import subprocess
import tempfile

from live import wire
from live_replay import FIXTURE, get_action, now, wait_log
from metrics import summarize_live
from workloads import ELEMENTS


def encode(folder):
    with tempfile.TemporaryDirectory() as tmp:
        images = []
        for ep, targets in ELEMENTS.items():
            for i in targets:
                src = Path(f"ril/workload/ep{ep}/screen-{i:04d}.png").resolve(
                    strict=True
                )
                image = Path(tmp) / f"{ep}-{i}-screen-0000.png"
                image.symlink_to(src)
                images.append(image)
        subprocess.run(
            [".build/h200/bin/encode", str(folder), *images],
            env={**os.environ, "FC_SIZE": "%dx%d" % FIXTURE},
            check=True,
            stdout=subprocess.DEVNULL,
        )


def run(args):
    net = wire.Net(args.lib)
    rows = []
    mask = bytes([255]) * ((FIXTURE[0] // 32 * (FIXTURE[1] // 32) + 7) // 8)
    with tempfile.TemporaryDirectory() as tmp:
        encode(tmp)
        for ep, targets in ELEMENTS.items():
            for i, label in targets.items():
                buf = (Path(tmp) / f"{len(rows):03d}.hevc").read_bytes()
                c = net.connect("unix:" + args.socket)
                try:
                    assert wait_log(c, "units") == [1279, 735]
                    payload = struct.pack("<4sBBH", b"H265", 1, 32, 0) + mask + buf
                    t = now()
                    c.send(wire.SAY, wire.say(t, f"Click the center of {label}."))
                    c.send(
                        wire.FRAME, wire.frame(0, t, wire.NONE, *FIXTURE, 0, payload)
                    )
                    _, row = get_action(c, 0, t)
                    row.update(
                        label=f"ground_{ep}_{i:02d}",
                        network_and_queue_ms=row["action_ms"] - row["server_ms"],
                    )
                    rows.append(row)
                    print(
                        len(rows),
                        row["label"],
                        row["text"][:24],
                        round(row["action_ms"]),
                        flush=True,
                    )
                finally:
                    c.close()
    summary = summarize_live(rows, grid=False)
    args.out.write_text(json.dumps(dict(rows=rows, summary=summary), indent=2) + "\n")
    print(summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", required=True)
    p.add_argument("--lib", default=".build/h200/bin/libfcssh.dylib")
    p.add_argument("--out", required=True, type=Path)
    run(p.parse_args())
