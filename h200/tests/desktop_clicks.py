"""Exercise an idle private Live worker with fake screens. Never post OS input."""

import argparse
from functools import lru_cache
import json
from pathlib import Path
import re
import time

from PIL import Image, ImageDraw, ImageFont
from live import wire
from live_replay import FIXTURE, get_action, now, wait_log


@lru_cache
def font(size):
    return ImageFont.truetype("/System/Library/Fonts/Helvetica.ttc", size)


def picture(i, step, shift):
    im = Image.new("RGB", (1280, 736), "#e2e6ee")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((65, 47, 1215, 680), 12, fill="#ffffff")
    d.rectangle((65, 47, 1215, 95), fill="#eff2f7")
    for x, c in enumerate(["#fc605a", "#fbc134", "#32c74a"]):
        d.ellipse((85 + 22 * x, 65, 97 + 22 * x, 77), fill=c)
    d.text((650, 71), "Project settings", font=font(16), fill="#141b27", anchor="mm")
    d.text((125, 138), "Workspaces", font=font(26), fill="#111827")
    names = [
        "Aurora",
        "Borealis",
        "Cloud",
        "Delta",
        "Everest",
        "Forest",
        "Glacier",
        "Harbor",
    ]
    if shift:
        names.reverse()
    for j, n in enumerate(names):
        x = 125 + 260 * (j % 4) + shift
        y = 205 + 155 * (j // 4) + shift
        d.rounded_rectangle((x, y, x + 230, y + 126), 9, fill="#eff3fa")
        d.text((x + 18, y + 16), n, font=font(21), fill="#111827")
        d.rounded_rectangle((x + 125, y + 73, x + 211, y + 108), 7, fill="#2366dd")
        d.text((x + 168, y + 91), "Open", font=font(16), fill="white", anchor="mm")
    if step:
        d.rounded_rectangle((85, 110, 1195, 655), 8, fill="#ffffff")
        d.text((150, 160), names[i], font=font(30), fill="#111827")
        d.text(
            (150, 248),
            ("Workspace opened" if step == 1 else "The workspace is now pinned."),
            font=font(21),
            fill="#111827",
        )
        if step == 1:
            d.rounded_rectangle((914, 540, 1060, 580), 7, fill="#2366dd")
            d.text((987, 560), "Pin", font=font(17), fill="white", anchor="mm")
    if im.size != FIXTURE:
        im = im.resize(FIXTURE, Image.Resampling.LANCZOS)
    return wire.whole(im.tobytes()), names[i]


def case(net, path, i, delay, shift):
    c = net.connect("unix:" + path)
    try:
        assert wait_log(c, "units") == [1279, 735]
        target = (293 + 260 * (i % 4) + shift, 296 + 155 * (i // 4) + shift)
        actions = []
        done = pending = step = 0
        pointer = (501, 480)
        changed = True
        for n in range(16):
            if pending:
                pending -= 1
                if not pending:
                    step += 1
                    changed = True
            raw, name = picture(i, step, shift)
            t = now()
            c.send(
                wire.FRAME,
                wire.frame(
                    n,
                    t,
                    wire.NONE if changed else n - 1,
                    *FIXTURE,
                    done,
                    raw if changed else b"",
                    *pointer,
                ),
            )
            changed = False
            if n == 0:
                c.send(
                    wire.SAY,
                    wire.say(t, f"打开 {name} 工作区，然后点击 Pin 按钮将它置顶。"),
                )
            turn, row = get_action(c, n, t)
            done = turn["n"]
            a = row["text"].rstrip("»")
            c.send(wire.CTRL, wire.ctrl(did=done, done=now()))
            verb = a.partition("!")[0]
            event = dict(verb=verb, ms=round(row["action_ms"], 1))
            actions.append(event)
            if verb in ("answer", "fail", "done"):
                break
            m = re.fullmatch(r"(?:click|double|move|triple|right)!(\d+),\s*(\d+)", a)
            if m:
                x, y = map(int, m.groups())
                pointer = (round(x * 999 / 1279), round(y * 999 / 735))
                tx, ty = target if not step else (987, 560)
                hit = (
                    abs(tx - x) <= (43 if not step else 73)
                    and abs(ty - y) <= 18
                    and step < 2
                )
                event.update(xy=pointer, dx=round(x - tx), dy=round(y - ty))
                if verb != "move":
                    event["result"] = (
                        "repeated"
                        if pending
                        else "hit"
                        if hit and verb == "click"
                        else "miss"
                    )
                    if event["result"] == "hit":
                        pending = delay + 1
            time.sleep(0.05)
        success = step == 2 and verb in ("done", "answer")
        counts = {
            k: sum(a.get("result") == k for a in actions)
            for k in ["hit", "miss", "repeated"]
        }
        print(name, success, counts, flush=True)
        return dict(name=name, success=success, **counts, actions=actions)
    finally:
        c.close()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", required=True)
    p.add_argument("--lib", default=".build/h200/bin/libfcssh.dylib")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--delay", type=int, default=2, choices=range(5))
    p.add_argument("--shift", type=int, default=0, choices=[0, 32])
    args = p.parse_args()
    net = wire.Net(args.lib)
    rows = [case(net, args.socket, i, args.delay, args.shift) for i in range(8)]
    args.out.write_text(
        json.dumps(dict(delay=args.delay, shift=args.shift, rows=rows), indent=2) + "\n"
    )
    if not all(r["success"] and not r["miss"] and not r["repeated"] for r in rows):
        raise SystemExit(1)
