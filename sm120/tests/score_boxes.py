"""Post-hoc visual audit of fixed fixtures. Never used by the inference path.

Labels are manually marked on public 1920x1088 source PNGs. Right and bottom
bounds are exclusive. An optional x,y pair marks a noncentral aim point. A hit
here only means the returned coordinate overlaps the annotated region.
"""

import argparse
import json
import math
from pathlib import Path
import re
import struct
from aggregate import load, stats
from metrics import accuracy, recording
from workloads import ELEMENTS

HERE = Path(__file__).resolve().parent
SX, SY = 1920 / 1280, 1088 / 736
CLICK = re.compile(r"\s*click!\s*(\d+)\s*,\s*(\d+)\s*»(?:<\|im_end\|>)?\s*")


def inside(pt, box, padding=0):
    x, y = pt
    left, top, right, bottom = box[:4]
    return (
        left - padding <= x < right + padding and top - padding <= y < bottom + padding
    )


def annotations():
    boxes = load(HERE / "fixture_boxes.json")
    expected = {
        f"ground_{ep}_{i:02}" for ep, frames in ELEMENTS.items() for i in frames
    }
    assert boxes.keys() == expected and len(expected) == 36
    records = {}
    for label, box in boxes.items():
        ep, frame = map(int, label.split("_")[1:])
        src = HERE.parents[1] / f"ril/workload/ep{ep}/screen-{frame:04}.png"
        with src.open("rb") as f:
            assert struct.unpack(">II", f.read(24)[16:]) == (1920, 1088)
        assert len(box) in (4, 6)
        lft, top, right, bot = box[:4]
        assert 0 <= lft < right <= 1920 and 0 <= top < bot <= 1088
        old = recording()[ep]["steps"][frame]
        xy = next(iter(old["recorded_actions"][0]["mouse"].values()))
        records[label] = inside(xy, box)
    return boxes, records


def score(folders, case, boxes):
    by_target = {k: dict(hits=0, attempts=0, historical_25px=0) for k in boxes}
    hits = old = both = valid = inner = outer = 0
    dist = []
    runs = []
    for folder in folders:
        data = load(folder / f"{case}.json")
        rows = data["rows"]
        assert len(rows) == len(boxes) and {r["label"] for r in rows} == boxes.keys()
        start = (hits, old, valid)
        for row in rows:
            box = boxes[row["label"]]
            detail = by_target[row["label"]]
            detail["attempts"] += 1
            match = CLICK.fullmatch(row["text"])
            if not match:
                continue
            x, y = map(int, match.groups())
            if x >= 1280 or y >= 736:
                continue
            valid += 1
            # The replay encoder draws the full PNG, including the eight
            # padding rows. The old point-distance score uses nominal height.
            pt = ((x + 0.5) * SX - 0.5, (y + 0.5) * SY - 0.5)
            cx, cy = box[4:] or [(box[0] + box[2] - 1) / 2, (box[1] + box[3] - 1) / 2]
            dist.append(math.hypot((pt[0] - cx) / SX, (pt[1] - cy) / SY))
            historical = accuracy([row], grid=False)["within_25px"]
            hit = inside(pt, box)
            old += historical
            hits += hit
            both += historical and hit
            inner += inside(pt, box, -2)
            outer += inside(pt, box, 2)
            detail["hits"] += hit
            detail["historical_25px"] += historical
        runs.append(hits - start[0])
        assert old - start[1] == data["summary"]["within_25px"]
        assert valid - start[2] == data["summary"]["valid_clicks"]
    return dict(
        attempts=len(boxes) * len(folders),
        valid_clicks=valid,
        historical_25px=old,
        inside=hits,
        inside_per_run=runs,
        inset_2_source_px=inner,
        outset_2_source_px=outer,
        inside_but_not_historical=hits - both,
        historical_but_not_inside=old - both,
        distance_to_center_px=stats(dist),
        center_25px=sum(d <= 25 for d in dist),
        targets=by_target,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--arm", nargs="+", action="append", required=True)
    p.add_argument("--out", type=Path, required=True)
    a = p.parse_args()
    boxes, recorded = annotations()
    out = dict(
        annotations="Post-hoc manual rectangles on 36 fixed PNGs. No desktop actions.",
        recorded_point_outside=[k for k, v in recorded.items() if not v],
        points_checked=len(boxes),
        arms={},
    )
    for arm, *locations in a.arm:
        folders = list(map(Path, locations))
        assert len(set(folders)) == len(folders) > 0
        assert arm not in out["arms"]
        out["arms"][arm] = {
            case: score(folders, case, boxes) for case in ("fresh", "replay")
        }
        for case, data in out["arms"][arm].items():
            print(arm, case, {k: v for k, v in data.items() if k != "targets"})
    print("Reference clicks outside", out["recorded_point_outside"])
    a.out.write_text(json.dumps(out, indent=2) + "\n")
