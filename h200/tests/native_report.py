"""Join the original Agent's client results with count-only inline engine measurements."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import dist


def read_engine(path, size="1280x736"):
    if size not in ("1280x736", "1024x576"):
        raise ValueError(size)
    expected = str(dict(sizes=[list(map(int, size.split("x")))], dump=False))
    groups = defaultdict(list)
    idx = 0
    ready = None
    for line in path.read_text().splitlines():
        if line.startswith("ready after"):
            ready = float(line.split()[2])
        if m := re.match(r"session (\d+):", line):
            idx = int(m[1])
            settings = line.partition("options ")[2]
            if settings != expected:
                raise ValueError(settings)
        if idx and line.startswith("FC: measurement "):
            _, _, _, total, first, ms = line.split()
            groups[idx].append([int(total), int(first), float(ms)])
    return ready, groups


def rate(rows):
    count = sum(n - first for n, first, _ in rows)
    elapsed = sum(ms for _, _, ms in rows)
    return dict(
        turns=len(rows),
        tokens_after_first=count,
        ms_after_first=round(elapsed, 3),
        tps=round(count * 1000 / elapsed, 2) if elapsed else None,
    )


def pooled(reports):
    """Sum actual counts/durations across re-runs, never average token rates."""
    return rate(
        [r for report in reports for group in report["timings"].values() for r in group]
    )


def report(folder, validator=None, size="1280x736"):
    ready, groups = read_engine(folder / "engine.log", size)

    def load(name):
        return json.loads((folder / (name + ".json")).read_text())

    trials = {
        "aim": [load("aim")["rows"]],
        "replay": [load("replay")["rows"]],
        "clicks": [r["actions"] for r in load("clicks")["rows"]],
        "keys": [r["actions"] for r in load("keys")],
        "fresh": [[r] for r in load("fresh")["rows"]],
        "aim2": [load("aim2")["rows"]],
    }
    counts = defaultdict(list)
    idx = 0
    for k, sessions in trials.items():
        for session in sessions:
            idx += 1
            assert len(groups[idx]) == len(session), (
                folder,
                k,
                idx,
                len(groups[idx]),
                len(session),
            )
            counts[k].extend(groups[idx])
    repeats = {}
    if (folder / "replay2.json").exists():
        extra = load("replay2")
        idx += 1
        assert len(groups[idx]) == len(extra["rows"]) == 36
        repeats["replay2"] = dict(
            timings=groups[idx],
            within_25px=extra["summary"]["within_25px"],
            valid_clicks=extra["summary"]["valid_clicks"],
        )
    assert set(groups) == set(range(1, idx + 1))
    all_rows = [r for rows in counts.values() for r in rows]
    non_aim = [r for k in ("replay", "clicks", "keys", "fresh") for r in counts[k]]
    result = dict(
        ready_s=ready,
        supplementary=repeats,
        all_decode=rate(all_rows),
        aim_decode=rate(counts["aim"] + counts["aim2"]),
        other_decode=rate(non_aim),
        decode={k: rate(v) for k, v in counts.items()},
    )
    if (folder / "config.json").exists():
        result["config"] = load("config")
    if validator:
        result["ril"] = {}
        for name in ("fresh", "replay", *repeats):
            output = subprocess.check_output(
                [validator, folder / (name + ".json")], text=True
            )
            m = re.search(r"rows (\d+) invalid (\d+) clicks (\d+)$", output)
            assert m and int(m[1]) == len(load(name)["rows"])
            result["ril"][name] = dict(
                rows=int(m[1]), invalid=int(m[2]), clicks=int(m[3])
            )
    for k in ("aim", "replay", "fresh"):
        rows = load(k)["rows"]
        if k == "aim":
            rows += load("aim2")["rows"]
        summary = {
            key: dist(r[key] for r in rows)
            for key in ["server_ms", "first_ms", "action_ms", "network_and_queue_ms"]
        }
        if k == "aim":
            summary.update(
                hits=sum(r["hit"] for r in rows),
                goal=60,
                attempts=len(rows),
                encode_ms=dist(r["render_encode_ms"] for r in rows),
                interval_ms=dist(
                    dt
                    for name in ("aim", "aim2")
                    for dt in load(name)["target_intervals_ms"]
                ),
                median_error_px=dist(
                    r["distance_px"] for r in rows if r["distance_px"] is not None
                ).get("median"),
            )
        else:
            s = load(k)["summary"]
            summary.update(
                {
                    key: s[key]
                    for key in (
                        "n",
                        "valid_clicks",
                        "within_25px",
                        "within_8px",
                        "pixel_distance",
                    )
                }
            )
        result[k] = summary
    tasks = load("clicks")["rows"]
    result["clicks"] = dict(
        n=len(tasks),
        completed=sum(t["success"] for t in tasks),
        misses=sum(t["miss"] for t in tasks),
        repeats=sum(t["repeated"] for t in tasks),
        action_ms=dist(a["ms"] for t in tasks for a in t["actions"]),
        turns=dist(len(t["actions"]) for t in tasks),
        clean=sum(t["success"] and not t["miss"] and not t["repeated"] for t in tasks),
        actions=[[a["verb"] for a in t["actions"]] for t in tasks],
    )
    result["keys"] = {}
    for t in load("keys"):
        acts = t["actions"]
        result["keys"][t["scenario"]] = dict(
            saved=t["saved"],
            elapsed_ms=t["ms"],
            typed=sum(a.startswith("type!") for a in acts),
            shortcuts=sum(a.startswith("key!") for a in acts),
            terminated=acts[-1].startswith(("done!", "fail!", "answer!")),
            actions=[a.partition("!")[0] for a in acts],
        )
    result["timings"] = counts
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folders", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--validator", type=Path)
    args = p.parse_args()
    result = {}
    for folder in args.folders:
        r = report(folder, args.validator)
        print(
            folder.name,
            r["all_decode"],
            [
                (
                    x,
                    r[x]["action_ms"]["median"],
                    r[x]["server_ms"]["median"],
                    r[x].get("within_25px", r[x].get("hits")),
                )
                for x in ("aim", "replay", "fresh")
            ],
            r["clicks"]["completed"],
            r["clicks"]["clean"],
        )
        result[folder.name] = r
    if args.out:
        by_mode = defaultdict(list)
        for r in result.values():
            if "config" in r:
                by_mode[r["config"]["profile"]].append(r)
        args.out.write_text(
            json.dumps(
                dict(
                    notes="Original Live 98aa3f4, 1280x736. Timings per turn: total engine output token count including reasoning, first chunk count, milliseconds from first to last chunk. Excludes warmup, prefix-only requests and supplementary replay2. Client replay distances refer to historical clicks. Frozen key/type tests stop after 12 turns. No desktop events.",
                    runs=result,
                    pooled_by_profile={
                        name: pooled(runs) for name, runs in by_mode.items()
                    },
                ),
                ensure_ascii=False,
                indent=1,
            )
            + "\n"
        )
