"""Fixed held-out latency probes. Never include model completions in a prompt cache."""

from pathlib import Path

PROMPTS = {
    "story": "Write a 2,000-word short story about a lighthouse keeper who finds a brass compass in an undelivered parcel. Begin immediately.",
    "code": "Write a complete Python program implementing a priority queue with update and cancellation. Include unit tests.",
    "zh": "写一篇约一千字的科普文章，向高中生解释为什么日落时的天空是红色的，给出两个生活中的例子。",
    "explain": "Explain how a camera sensor captures light and turns the image into a JPEG file. Use simple language and give a concrete example.",
}


def chat(request, system="You are a helpful assistant.", lead=""):
    return (
        "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n"
        f"<|im_start|>system\n{system}<|im_end|>\n<|im_start|>user\n{request}<|im_end|>\n"
        f"<|im_start|>assistant\n<think></think>{lead}"
    )


def screen_prompt(instruction, full=False, grid=False):
    system = 'You operate a 1280x736 desktop. Reply with exactly one action in RIL, e.g. «click!390,214» or «type!"hello"». Use the center of the requested element and use pixel coordinates from the top left.'
    if grid:
        system = (
            "You operate a Linux desktop. You see the current screenshot. "
            "Reply with exactly one RIL action between « and ». "
            "Use integer X,Y coordinates normalized to 0..999, with (0,0) at the top left "
            "and (999,999) at the bottom right, independent of image size. "
            "Aim at the center. Use «click!X,Y» to click."
        )
        if full:
            system += (
                " Other actions are «double!X,Y», «move!X,Y», «scroll!N», «key!ctrl,a», "
                '«type!"text"», «done!"summary"», «fail!"reason"» and «noop!» to wait if still loading. '
                "Choose the next useful action from what is visible on the current screen."
            )
    elif full:
        path = Path(__file__).resolve().parents[1] / "live/prompt.txt"
        system = path.read_text().format(
            MACHINE="a Mac",
            SIZE="1280x736",
            COORDINATES="Coordinates are the pixels of the screenshot, X in 0..1279 from the left and Y in 0..735 from the top.",
            FORM="After each screenshot answer with exactly one RIL program between « and » and nothing else.",
            TIME="",
        )
    return chat("<|vision_start|><|image_pad|><|vision_end|>\n" + instruction, system, "«")


def target(x, y):
    from PIL import Image, ImageDraw

    im = Image.new("RGB", (1280, 736), "#235f9a")
    draw = ImageDraw.Draw(im)
    for r, c in [(33, "white"), (29, "#ea593e"), (21, "white"), (13, "#ea593e")]:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=c)
    return im


EXTRA_PROMPTS = {
    "zh2": "用通俗的中文介绍一座大型城市的自来水系统是怎样工作的，并以一次真实的家庭用水场景串联起来。",
    "dialogue": "Write a short scene in which a glassblower, a chef and a retired swimmer share the last train out of town. Use natural dialogue.",
    "design": "Design a library for scheduling repeated calendar events across time zones. Give a structured proposal with failure cases.",
    "code2": "Write Rust code for an iterator over overlapping windows of a UTF-8 string by character, with tests demonstrating correct handling of Unicode.",
    "zh3": "给我一个周末去长江边观鸟的两天行程安排，列出需要携带的物品。解释该如何记录每次观察到的鸟类。",
    "math": "Explain the difference between a conditional probability and a joint probability, including a worked example using colored marbles.",
    "zh4": "写一个科幻短篇小说的开头。背景是未来的城市，主角在夜市发现有个人能认出所有从未见过的路人。",
    "poem": "Compose a long narrative poem in blank verse about the last day of a small-town railway station and the people who pass through.",
}


def _action(action, size, grid=False):
    import json

    if "mouse" in action:
        k, (x, y) = next(iter(action["mouse"].items()))
        verb = {"left_click": "click", "double_click": "double", "move": "move"}[k]
        return f"{verb}!{round(x * (999 if grid else 1280) / size[0])},{round(y * (999 if grid else 736) / size[1])}"
    if "keyboard" in action:
        kb = action["keyboard"]
        if "keys" in kb:
            return "key!" + ",".join(kb["keys"])
        return "type!" + json.dumps(kb["text"], ensure_ascii=False)
    if action.get("action") == "wait":
        return "noop!"
    raise ValueError(action)


def replay_prompts(root, limit=120, ground=False, grid=False):
    """Recorded HEVC frames, original task and only the preceding actions.
    Single-screen Live prompts. Not the multi-screen 48k training prompt or a task success test.
    """
    import json, struct
    from live.wire import Film
    from PIL import Image

    folder = Path(__file__).resolve().parents[1] / "ril/workload"
    episodes = json.loads((folder / "workload.json").read_text())["episodes"]
    frames = sorted((Path(root) / "artifacts/frames").glob("*.hevc"))
    assert len(frames) == sum(len(e["steps"]) for e in episodes)
    selected = {j * len(frames) // min(len(frames), limit) for j in range(min(len(frames), limit))}
    pos = 0
    w, h = 1280, 736
    mask = bytes([255]) * ((w // 32) * (h // 32) // 8)
    for ep, e in enumerate(episodes):
        film = Film()
        history = []
        for i, step in enumerate(e["steps"]):
            body = struct.pack("<4sBBH", b"H265", int(i == 0), 32, i) + mask + frames[pos].read_bytes()
            raw = bytearray(w * h * 3)
            film.apply(body, None, w, h, raw)
            pos += 1
            # For smaller runs use regular strides within each episode.
            if ground and i in ELEMENTS[ep]:
                q = screen_prompt(f"Click the center of {ELEMENTS[ep][i]}.", grid=grid)
                prompt = dict(
                    prompt=q, multi_modal_data={"image": Image.frombytes("RGB", (w, h), bytes(raw))}
                )
                yield f"ground_{ep}_{i:02d}", prompt
            elif not ground and pos - 1 in selected:
                past = "\nRecent actions in order: " + " ".join(history[-6:]) if history else ""
                q = screen_prompt(e["instruction"] + past, True, grid=grid).replace(
                    "operate a Mac", "operate a Linux desktop"
                )
                prompt = dict(
                    prompt=q, multi_modal_data={"image": Image.frombytes("RGB", (w, h), bytes(raw))}
                )
                yield f"ril_{ep}_{i:02d}", prompt
            for action in step["recorded_actions"]:
                history.append("«" + _action(action, step["screen_size"], grid) + "»")


def aim_prompts(count, grid=False):
    import random

    rng = random.Random(13579)
    locs = [(245, 411), (896, 226), (596, 625), (120, 126)]
    while len(locs) < count:
        locs.append((rng.randrange(45, 1235), rng.randrange(45, 691)))
    for x, y in locs[:count]:
        yield (
            f"aim_{x}_{y}",
            dict(
                prompt=screen_prompt("Click the center of the bullseye.", grid=grid),
                multi_modal_data={"image": target(x, y)},
            ),
        )


# A fixed grounding subset of the three recorded applications. Descriptions only,
# never the recorded coordinates, RIL, or next screenshot, are given to the model.
ELEMENTS = {
    0: {
        0: "the BACK OFFICE button",
        7: "Show Applications in the dock",
        9: "the applications grid",
        10: "Activities on the top bar",
        11: "Cancel in the login dialog",
        13: "the CANCEL button",
        14: "the nine dots for Show Applications",
        15: "Activities",
        17: "the overview search field",
        23: "the center of the terminal window",
        27: "the terminal title bar",
        30: "the terminal window maximize button",
    },
    1: {
        0: "Cancel on the Updates Available dialog",
        1: "the Cancel button",
        2: "the File menu",
        3: "File in the menu bar",
        4: "the File label on the application menu",
        5: "the Currency menu item",
        6: "Currency on the menu",
        7: "the E - I currencies submenu",
        8: "the E - I submenu",
        9: "the right arrow next to E - I",
        11: "the E - I menu item",
        13: "EUR (Euro) on the menu",
    },
    2: {
        0: "OK in the updater dialog",
        4: "the File menu",
        10: "Open in the file chooser",
        12: "OK on the error dialog",
        15: "Home in the file chooser sidebar",
        20: "File in the Fiji menu bar",
        23: "the Plugins menu",
        24: "Cancel in ROI Defaults",
        27: "the Plugins label",
        31: "OK on the No Image dialog",
        38: "the file manager in the dock",
        39: "the applications grid icon in the dock",
    },
}
