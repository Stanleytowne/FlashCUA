"""Send prerecorded or synthetic HEVC frames. Never capture the desktop or execute returned actions."""

import argparse
import json
import os
import struct
import time
from pathlib import Path
from live import wire
from workloads import ELEMENTS
from metrics import summarize_live


FIXTURE = tuple(map(int, os.getenv("FC_FIXTURE_SIZE", "1280x736").split("x")))
if FIXTURE not in ((1280, 736), (1024, 576)):
    raise ValueError(FIXTURE)


def now():
    return time.perf_counter_ns() / 1e6


def wait_log(c, key):
    limit = now() + 30000
    while now() < limit:
        pkt = c.recv(100)
        if pkt is not None and pkt[0] == wire.LOG:
            x = json.loads(pkt[1])
            if "error" in x or "resync" in x:
                raise RuntimeError(x)
            if key in x:
                return x[key]
    raise TimeoutError(key)


def get_action(c, idx, start):
    first = final = None
    turn = None
    action = None
    while now() - start < 20000 and (turn is None or not final):
        pkt = c.recv(100)
        if not pkt:
            continue
        k, d = pkt
        if k == wire.TOKENS:
            for n, f, fin, text in wire.parse_tokens(d):
                if f != idx:
                    continue
                first = first or now()
                if fin:
                    final = final or now()
                    action = text
        elif k == wire.LOG:
            info = json.loads(d)
            if "error" in info or "resync" in info:
                raise RuntimeError(info)
            if "turn" in info:
                turn = info["turn"]
                assert turn["frame"] == idx and turn["got"] is not None, (
                    turn["frame"],
                    idx,
                )
    if not turn or not final:
        raise TimeoutError(f"No completed action for {idx}")
    return turn, dict(
        text=action.partition("«")[2] or action,
        history_tokens=turn["tokens"],
        first_ms=first - start,
        action_ms=final - start,
        server_ms=turn["end"] - turn["got"],
        server_first_ms=turn["first"] - turn["got"],
        server_start_ms=turn.get("start", turn["got"]) - turn["got"],
        server_submit_ms=turn.get("p", turn["got"]) - turn["got"],
        decode_ms=turn.get("last_chunk_at", turn["end"]) - turn["first"],
        decode_tokens=max(0, turn["visible"] - turn["first_chunk"])
        if "visible" in turn
        else None,
        accepted_tokens=(turn["emitted"] - turn["first_chunk"])
        if "emitted" in turn
        else None,
        first_chunk=turn.get("first_chunk"),
        prompt_tokens=turn["prompt"],
        cached=turn["cached"],
    )


def run(a, c):
    units = wait_log(c, "units")
    assert units == [1279, 735], units
    for _ in range(4):
        start = now()
        c.send(wire.CTRL, wire.ctrl(ping=start))
        assert wait_log(c, "pong") == start
    print("RTT after startup", round(now() - start, 1), "ms", flush=True)
    if a.targets:
        from targets import play

        return play(a, c, get_action, now)
    files = sorted(Path(a.frames).glob("*.hevc"))
    assert len(files) == 120
    w, h = map(int, a.size.split("x"))
    mask = bytes([255]) * (((w // 32) * (h // 32) + 7) // 8)
    rows = []
    acted = 0
    for idx, path in enumerate(files):
        ep, i = divmod(idx, 40)
        if ep not in a.episodes:
            continue
        key = i == 0
        payload = (
            struct.pack("<4sBBH", b"H265", int(key), 32, i) + mask + path.read_bytes()
        )
        # The app is stopped between turns. Feeding a recorded next frame does
        # not imply the model's preceding action was actually executed.
        c.send(wire.CTRL, wire.ctrl(stop=True))
        start = now()
        frame = wire.frame(
            idx, start, wire.NONE if key else idx - 1, w, h, acted, payload
        )
        c.send(wire.FRAME, frame)
        if i not in ELEMENTS[ep]:
            time.sleep(0.1)
            continue
        c.send(wire.SAY, wire.say(start, f"Click the center of {ELEMENTS[ep][i]}."))
        turn, row = get_action(c, idx, start)
        acted = turn["n"]
        c.send(wire.CTRL, wire.ctrl(did=acted, done=now()))
        row.update(label=f"ground_{ep}_{i:02d}", bytes=len(frame))
        row["network_and_queue_ms"] = row["action_ms"] - row["server_ms"]
        print(
            idx,
            row["text"][:38],
            round(row["action_ms"], 1),
            round(row["server_ms"], 1),
            row["decode_tokens"],
            flush=True,
        )
        rows.append(row)
        if len(rows) >= a.count:
            break
    summary = summarize_live(rows, grid=False)
    Path(a.out).write_text(
        json.dumps(
            dict(size=a.size, summary=summary, rows=rows), indent=2, ensure_ascii=False
        )
        + "\n"
    )
    print("summary", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--lib", required=True)
    p.add_argument("--socket", required=True)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--frames")
    mode.add_argument("--targets", help="Path to the live synthetic HEVC generator")
    p.add_argument("--seed", type=int, default=20261224)
    p.add_argument("--episodes", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument(
        "--size",
        choices=["1280x736", "1024x576", "960x544", "768x448", "640x384", "1152x640"],
        default="1280x736",
    )
    p.add_argument("--count", type=int, default=36)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    c = wire.Net(a.lib).connect("unix:" + a.socket)
    try:
        run(a, c)
    finally:
        c.close()
