"""Closed-loop pointing test on synthetic graphics. No desktop APIs or action execution."""

import json
import math
import os
from pathlib import Path
import random
import re
import struct
import subprocess
from live import wire
from metrics import dist, summarize_live
from transport import read_exact

GOAL = 30
RADIUS = 32
REQUEST = (
    "Click the center of the red and white bullseye. Whenever the bullseye moves, "
    "click its new center. Continue until I stop you. Only click, no text."
)


def centers(seed):
    rng = random.Random(seed)
    previous = None
    while True:
        xy = (rng.randrange(48, 1232), rng.randrange(48, 688))
        if not previous or math.dist(previous, xy) > 130:
            previous = xy
            yield xy


def distance(text, target):
    m = re.fullmatch(r"\s*click!\s*(\d+)\s*,\s*(\d+)\s*»\s*", text)
    if not m:
        return None
    x, y = map(int, m.groups())
    if x > 1279 or y > 735:
        return None
    return math.dist(target, (x, y))


def play(a, c, get_action, now):
    w, h = map(int, a.size.split("x"))
    mask = bytes([255]) * (((w // 32) * (h // 32) + 7) // 8)
    positions = centers(a.seed)
    rows = []
    times = []
    center = next(positions)
    acted = misses = idx = 0
    proc = subprocess.Popen(
        [a.targets, "--targets"],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        env={**os.environ, "FC_SIZE": a.size},
    )
    try:
        if proc.stdout.readline() != b"READY\n":
            raise RuntimeError("encoder did not start")
        zero = last = now()
        while len(times) < GOAL and misses < 3:
            start = now()
            x, y = center
            proc.stdin.write(f"{x} {y}\n".encode())
            proc.stdin.flush()
            (n,) = struct.unpack("<I", read_exact(proc.stdout, 4))
            if not 0 < n <= 8 << 20:
                raise ValueError("invalid encoder output")
            buf = read_exact(proc.stdout, n)
            ready = now()
            payload = (
                struct.pack("<4sBBH", b"H265", int(idx == 0), 32, idx) + mask + buf
            )
            frame = wire.frame(
                idx, start, wire.NONE if idx == 0 else idx - 1, w, h, acted, payload
            )
            c.send(wire.FRAME, frame)
            if idx == 0:
                c.send(wire.SAY, wire.say(start, REQUEST))
            turn, row = get_action(c, idx, start)
            acted = turn["n"]
            c.send(wire.CTRL, wire.ctrl(did=acted, done=now()))
            d = distance(row["text"], center)
            hit = d is not None and d <= RADIUS
            row.update(
                label=f"aim_{x}_{y}",
                target_no=len(times) + 1,
                attempt=misses + 1,
                hit=hit,
                distance_px=d,
                bytes=len(frame),
                render_encode_ms=ready - start,
            )
            row["network_and_queue_ms"] = (
                row["action_ms"] - row["server_ms"] - row["render_encode_ms"]
            )
            rows.append(row)
            print(
                idx,
                row["text"][:36],
                round(row["action_ms"], 2),
                round(row["server_ms"], 2),
                hit,
                flush=True,
            )
            idx += 1
            if hit:
                current = now()
                times.append(current - last)
                last = current
                center = next(positions)
                misses = 0
            else:
                misses += 1
                if re.match(r"(done|answer|fail)!", row["text"]):
                    break
        elapsed = now() - zero
    finally:
        proc.stdin.close()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.terminate()
            proc.wait()
        proc.stdout.close()
    summary = summarize_live(rows, grid=False)
    summary.update(
        hits=len(times),
        goal=GOAL,
        hit_radius_px=RADIUS,
        attempts=len(rows),
        completed=len(times) == GOAL,
        elapsed_ms=round(elapsed, 3),
        interval_ms=dist(times),
        render_encode_ms=dist(r["render_encode_ms"] for r in rows),
    )
    Path(a.out).write_text(
        json.dumps(
            dict(
                size=a.size,
                seed=a.seed,
                summary=summary,
                target_intervals_ms=times,
                rows=rows,
            ),
            indent=1,
            ensure_ascii=False,
        )
        + "\n"
    )
    print("summary", summary)
