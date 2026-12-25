"""Alternate a fixed and a bounded heartbeat on the same two-hop SSH connection.

A CPU-only server acknowledges each recorded frame after 110 ms of synthetic
compute. The client consumes the regular heartbeat records while waiting.
"""

import argparse
import json
from pathlib import Path
import shlex
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from desktop_link import Channel
from metrics import dist
from relay import PULSE
from transport import common, link, send, receive

SWITCH = PULSE - 1
REMOTE = """
import sys,time,select
from desktop_link import Channel
from transport import receive,send
from relay import PULSE
ch=Channel(None,None,'echo')
ch.ack_enabled=True
r=sys.stdin.buffer.raw
w=sys.stdout.buffer
deadline=None
adaptive=False
next_beat=0
while True:
    now=time.monotonic()
    gap=ch.pulse_interval() if adaptive else .001
    wait=None if deadline is None else max(0,(min(next_beat,deadline) if gap else deadline)-now)
    if select.select([r],[],[],wait)[0]:
        try:k,b=receive(r)
        except EOFError:break
        if k==PULSE:ch.dispatch(k,b)
        elif k==PULSE-1:
            adaptive=bool(b[0])
            ch.pulses=ch.confirmed=0
            send(w,k,b)
        else:
            assert deadline is None
            idx=k
            deadline=time.monotonic()+0.110
            next_beat=0
    now=time.monotonic()
    if deadline is not None:
        if now>=deadline:
            send(w,idx,b'x'*48)
            deadline=None
        elif gap and now>=next_beat:
            send(w,PULSE,b'')
            ch.pulses+=1
            next_beat=now+gap
"""


def run(args):
    frames = [p.read_bytes() for p in sorted(args.frames.glob("*.hevc"))]
    assert len(frames) == 120
    cmd = (
        "CUDA_VISIBLE_DEVICES= PYTHONPATH=src/h200 nice -n 19 taskset -c 83 python3 -B -c "
        + shlex.quote(REMOTE)
    )
    rows = []
    with link(args, cmd) as (w, r):
        for i in range(8):
            # Include both large key frames and small deltas. The outer transport
            # handles full records here, without the desktop relay's chunking.
            for mode in (i % 2, 1 - i % 2):
                ch = Channel(None, w, bounded=bool(mode))
                send(w, SWITCH, bytes([mode]))
                assert receive(r) == (SWITCH, bytes([mode]))
                count = 0
                for j in range(i * 15, i * 15 + 15):
                    start = time.perf_counter()
                    send(w, j, frames[j])
                    while True:
                        k, b = receive(r)
                        if k != PULSE:
                            break
                        count += 1
                        if mode:
                            ch.dispatch(k, b)
                    assert k == j and len(b) == 48
                    rows.append(
                        dict(
                            frame=j,
                            bounded=bool(mode),
                            ms=round(1000 * (time.perf_counter() - start), 3),
                        )
                    )
                print(
                    i,
                    mode,
                    count,
                    dist(x["ms"] for x in rows[-15:])["median"],
                    flush=True,
                )
                rows[-1]["block_pulses"] = count
    result = {}
    for mode in (False, True):
        group = [x for x in rows if x["bounded"] == mode]
        result["bounded" if mode else "fixed"] = dict(
            rtt=dist(x["ms"] for x in group),
            pulses=sum(x.get("block_pulses", 0) for x in group),
        )
    print(result)
    args.out.write_text(json.dumps(dict(summary=result, rows=rows), indent=1) + "\n")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    common(p)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    run(p.parse_args())
