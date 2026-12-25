"""Small deterministic probes for text correctness and unseen UI layouts.

Ground truth is computed from explicit operations or synthetic geometry. These
are smoke tests. A task-level evaluation needs a live interactive environment.
"""

import random
import re
import math
import json
from workloads import chat, screen_prompt


def text_cases():
    rng = random.Random(270636)
    for i in range(8):
        a, b, c = rng.randrange(17, 178), rng.randrange(13, 57), rng.randrange(6, 19)
        q = (
            f"只写最后的整数。计算 ({a} + {b}) × {c}。"
            if i % 2
            else f"Compute ({a} + {b}) * {c}. Output just the integer."
        )
        yield q, str((a + b) * c)
    for i in range(8):
        s = rng.sample(range(2, 99), 9)
        q = (
            f"仅输出一个 JSON 数组，按从小到大的顺序列出 {s} 中的三个最小数。"
            if i % 2
            else f"Give only a JSON array containing the three smallest numbers in {s}, in ascending order."
        )
        yield q, sorted(s)[:3]
    for i in range(8):
        a, b, c = rng.randrange(1, 9), rng.randrange(1, 6), rng.randrange(2, 7)
        q = f"What does this Python expression evaluate to? Output only an integer.\nsum(x*{b} for x in range({a},{a + 10}) if x%{c}!=0)"
        yield q, str(sum(x * b for x in range(a, a + 10) if x % c != 0))
    routes = [
        ("Paris", "Lyon", "Avignon"),
        ("南宁", "北海", "柳州"),
        ("杭州", "上海", "南京"),
        ("Berlin", "Munich", "Bonn"),
        ("东门", "西门", "花园"),
        ("North", "Lobby", "Elevator"),
        ("Green", "Red", "Pink"),
        ("周一", "周二", "周五"),
    ]
    for i, (a, b, c) in enumerate(routes):
        yield (
            (
                f"A to B ends in B. Depart {a}, first stop {b}, second stop {c}, then return to {a}. "
                f"What is the name of stop #{(i % 2) + 1}? Write only its name."
            ),
            [b, c][i % 2],
        )


def panel_cases(draw=False):
    rng = random.Random(947122)
    names = [
        "Print",
        "Select",
        "Save",
        "Close",
        "Import",
        "Paste",
        "Undo",
        "Cancel",
        "Search",
        "Help",
        "Export",
        "View",
    ]
    if draw:
        from PIL import Image, ImageDraw, ImageFont

        font = ImageFont.truetype("DejaVuSans.ttf", 22)
    for i in range(32):
        rng.shuffle(names)
        wanted = rng.randrange(len(names))
        if draw:
            im = Image.new("RGB", (1280, 736), "#f3f6f8")
            d = ImageDraw.Draw(im)
            d.rectangle((0, 0, 1280, 56), fill="#293846")
            d.text((44, 27), "Workspace   /   Tools", anchor="lm", font=font, fill="white")
        for j, name in enumerate(names):
            x = 185 + 300 * (j % 4) + rng.randrange(-32, 32)
            y = 177 + 202 * (j // 4) + rng.randrange(-33, 33)
            if draw:
                d.rounded_rectangle(
                    (x - 91, y - 31, x + 91, y + 31), 9, fill="white", outline="#7c8d98", width=2
                )
                d.text((x, y), name, anchor="mm", font=font, fill="#1e293b")
            if j == wanted:
                goal = (x, y)
        yield names[wanted], goal, (im if draw else None)


def checks():
    for i, (q, answer) in enumerate(text_cases()):
        yield f"textcheck_{i:02d}", chat(q), 48, [248046]
    for i, (name, _, image) in enumerate(panel_cases(True)):
        q = screen_prompt(f"Click the center of the {name} button.", grid=True)
        yield f"panel_{i:02d}", dict(prompt=q, multi_modal_data={"image": image}), 24, [12620, 248046]


def correct(label, text):
    group, i = label.split("_")
    i = int(i)
    text = text.removesuffix("<|im_end|>").strip()
    if group == "panel":
        name, (x, y), _ = list(panel_cases())[i]
        m = re.fullmatch(r"click!\s*(\d+)\s*,\s*(\d+)\s*»", text)
        if not m:
            return False
        px, py = map(int, m.groups())
        return math.dist((x, y), (px * 1279 / 999, py * 735 / 999)) <= 25
    _, ref = list(text_cases())[i]
    if isinstance(ref, list):
        try:
            return json.loads(text) == ref
        except ValueError:
            return False
    return text == ref


def normalized_correct(label, text):
    """Also score a prose-free final number and optional Markdown wrapping."""
    i = int(label.split("_")[1])
    text = text.removesuffix("<|im_end|>").strip()
    if i < 8:
        match = re.search(r"(-?\d+)(?:\*\*)?\s*$", text)
        if match:
            text = match.group(1)
    elif i < 16:
        match = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text, re.S)
        if match:
            text = match.group(1)
    if text.startswith("**") and text.endswith("**"):
        text = text[2:-2].strip()
    return correct(label, text)
