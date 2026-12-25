"""Private desktop model regression. Synthetic frames only. No real HID events."""

import argparse
from pathlib import Path
import json
import time

from PIL import Image, ImageDraw
from desktop_clicks import font
from live import wire
from live_replay import FIXTURE, get_action, now, wait_log


def picture(value, saved, blink):
    im = Image.new("RGB", (1280, 736), "#e2e6ee")
    d = ImageDraw.Draw(im)
    d.rounded_rectangle((70, 60, 1210, 665), 14, fill="white")
    d.text(
        (640, 95),
        "TextEdit — Notes" + (" — Saved" if saved else " — Edited"),
        font=font(22),
        fill="black",
        anchor="mm",
    )
    d.line((70, 124, 1210, 124), fill="#c0c0c0")
    d.text((105, 150), value, font=font(24), fill="black")
    if blink:
        x = 106 + d.textlength(value, font=font(24))
        d.line((x, 152, x, 180), fill="blue", width=2)
    if im.size != FIXTURE:
        im = im.resize(FIXTURE, Image.Resampling.LANCZOS)
    return wire.whole(im.tobytes())


def trial(net, path, scenario, limit):
    task = {
        "key": "用快捷键保存当前文档，等到标题显示 Saved 才算完成。",
        "type": "在当前文稿光标处输入 Hello FlashCUA，确认文字已经出现。",
        "wait": "等待标题栏显示 Saved 再结束，期间不要操作电脑。",
        "delay": "在当前文稿光标处输入 Hello FlashCUA，然后用快捷键保存，等到标题显示 Saved 才算完成。",
    }[scenario]
    c = net.connect("unix:" + path)
    actions = []
    value = "" if scenario in ("type", "delay") else "Notes"
    saved = False
    pending = None
    done = 0
    start = now()
    try:
        assert wait_log(c, "units") == [1279, 735]
        for n in range(limit):
            if pending and n == pending[0]:
                if pending[1] == "type":
                    value = "Hello FlashCUA"
                else:
                    saved = True
                pending = None
            raw = picture(value, saved, n % 2 == 0)
            t = now()
            c.send(
                wire.FRAME, wire.frame(n, t, wire.NONE, *FIXTURE, done, raw, 450, 330)
            )
            if not n:
                c.send(wire.SAY, wire.say(t, task))
            turn, row = get_action(c, n, t)
            done = turn["n"]
            c.send(wire.CTRL, wire.ctrl(did=done, done=now()))
            a = row["text"].rstrip("»")
            verb = a.partition("!")[0]
            actions.append(a)
            if verb in ("fail", "answer", "done"):
                break
            if scenario == "delay" and not pending:
                if a == 'type!"Hello FlashCUA"' and not value:
                    pending = (n + 3, "type")
                elif a.lower() in ("key!cmd,s", "key!command,s") and value:
                    pending = (n + 3, "save")
            time.sleep(0.06)
    finally:
        c.close()
    print(scenario, "saved", saved, " | ".join(actions), flush=True)
    return dict(
        scenario=scenario, ms=round(now() - start), saved=saved, actions=actions
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--socket", required=True)
    p.add_argument("--lib", default=".build/h200/bin/libfcssh.dylib")
    p.add_argument("--limit", type=int, default=12)
    p.add_argument("--cases", nargs="+", default=["delay", "key", "type"])
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    net = wire.Net(args.lib)
    results = [trial(net, args.socket, s, args.limit) for s in args.cases]
    args.out.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
