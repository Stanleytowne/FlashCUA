"""Check a replay against recorded actions and a BF16 reference. No task-score inference."""

import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import sys

sys.path[:0] = [str(Path(__file__).resolve().parents[i]) for i in (1, 2)]
from live.ril import Reader, problem
from metrics import dist, recording
from workloads import _action


def parse(s):
    r = Reader()
    data = r.feed("«" + s.removesuffix("<|im_end|>"))
    if r.at != "outside" or not data or any(problem(step) for step in data):
        return "invalid", None
    first = data[0]
    if first[0] == "text":
        return "type", None
    xy = None
    if first[1] in ("click", "double", "move", "right") and len(first[2]) == 2:
        x, y = map(float, first[2])
        if 0 <= x <= 999 and 0 <= y <= 999:
            xy = x * 1279 / 999, y * 735 / 999
    return first[1], xy


def describe(rows):
    counts = Counter()
    distances = []
    for r in rows:
        _, i, j = r["label"].split("_")
        step = recording()[int(i)]["steps"][int(j)]
        act = step["recorded_actions"][0]
        expected = _action(act, step["screen_size"], grid=True).split("!", 1)[0]
        verb, point = parse(r["text"])
        counts["requests"] += 1
        counts["parsed"] += verb != "invalid"
        counts["first_verb_matches_recording"] += verb == expected
        if expected == "click":
            counts["recorded_single_clicks"] += 1
            if point and verb == expected:
                x, y = act["mouse"]["left_click"]
                w, h = step["screen_size"]
                d = math.dist((x * 1280 / w, y * 736 / h), point)
                counts["predicted_click_within_25px"] += d <= 25
                distances.append(d)
    return dict(counts, click_distances_px=dist(distances))


def read(path):
    d = defaultdict(list)
    for row in json.loads(path.read_text()):
        key = row["label"].split("_")[0]
        if key in ("ground", "ril", "aim", "textcheck", "panel"):
            d[key].append(row)
    return d


def main(args):
    ref, test = read(args.baseline), read(args.optimized)
    result = {
        "note": "Comparison with the first action in each recorded step. A different action can be reasonable. Unfinished and unparsable programs count as mismatches.",
        "baseline": args.baseline.stem,
        "optimized": args.optimized.stem,
    }
    for name, rows in ref.items():
        other = test[name]
        assert [r["label"] for r in rows] == [r["label"] for r in other]
        data = dict(n=len(rows), same_ids=sum(a["tokens"] == b["tokens"] for a, b in zip(rows, other)))
        if name in ("ground", "ril", "aim"):
            data["same_first_verb"] = sum(
                parse(a["text"])[0] == parse(b["text"])[0] != "invalid" for a, b in zip(rows, other)
            )
        if name == "ril":
            for label, run in (("baseline", rows), ("optimized", other)):
                assert len(run) % 120 == 0
                data[label] = [describe(run[i : i + 120]) for i in range(0, len(run), 120)]
        result[name] = data
    args.out.write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("baseline", type=Path)
    ap.add_argument("optimized", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    main(ap.parse_args())
