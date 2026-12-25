"""Audit identical screen fixtures under two engine presets without modifying Live.

Each run has a fresh single-step instruction and a history-bearing replay for
the same recorded element. These are repeated measurements of 36 references,
not 180 independent user tasks. Summaries exclude commands and model text.
"""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import re
from statistics import mean, median
import subprocess
from aggregate import load, stats
from metrics import accuracy


def screen_results(folders, case):
    by_label = defaultdict(list)
    distances = []
    actions = []
    first = []
    client_reply, lengths, decode, extra = [], [], [], []
    runs = []
    for folder in folders:
        data = load(folder / (case + ".json"))
        rows = data["rows"]
        assert len({r["label"] for r in rows}) == len(rows) == 36
        # Keep the same definitions (and malformed/non-click outputs)
        # as the existing replay harness. Never filter to successful actions.
        summary = accuracy(rows, grid=False)
        for k in ("within_8px", "within_25px", "valid_clicks"):
            assert summary[k] == data["summary"][k]
        runs.append({k: v for k, v in summary.items() if k != "pixel_distance"})
        timings = load(folder / "result.json")["timings"][case]
        for r, (ntokens, _, decode_ms) in zip(rows, timings, strict=True):
            score = accuracy([r], grid=False)
            if score["valid_clicks"]:
                distances.append(score["pixel_distance"]["median"])
            by_label[r["label"]].append((score["within_25px"], r["action_ms"]))
            actions.append(r["action_ms"])
            first.append(r["server_first_ms"])
            client_reply.append(r["first_ms"])
            lengths.append(ntokens)
            decode.append(decode_ms)
            extra.append(r["network_and_queue_ms"])
    assert len(by_label) == 36
    assert all(len(r) == len(folders) for r in by_label.values())
    counts = {k: sum(h for h, _ in v) for k, v in by_label.items()}
    times = {k: median(ms for _, ms in v) for k, v in by_label.items()}
    slowest = actions.index(max(actions))
    return (
        dict(
            attempts=len(actions),
            repeated_references=len(by_label),
            per_run_counts=runs,
            within_8px=sum(r["within_8px"] for r in runs),
            within_25px=sum(counts.values()),
            no_valid_click=len(actions) - len(distances),
            click_distance_px=stats(distances),
            over_100px=sum(d > 100 for d in distances),
            hit_frequency={
                str(n): sum(c == n for c in counts.values())
                for n in range(len(folders) + 1)
            },
            action_ms=stats(actions),
            first_action_packet_ms=stats(client_reply),
            server_first_ms=stats(first),
            tokens_including_first=stats(lengths),
            engine_decode_ms=stats(decode),
            network_and_queue_ms=stats(extra),
            num_over_500ms=sum(x > 500 for x in actions),
            longest_action={
                k: round(v[slowest], 3)
                for k, v in (
                    ("action_ms", actions),
                    ("server_first_ms", first),
                    ("network_and_queue_ms", extra),
                    ("tokens_including_first", lengths),
                    ("engine_decode_ms", decode),
                )
            },
        ),
        counts,
        times,
    )


def workspace(folders):
    trials = [r for f in folders for r in load(f / "clicks.json")["rows"]]
    missed = sum(bool(t["miss"]) for t in trials)
    duplicate = sum(bool(t["repeated"]) for t in trials)
    tests = [a for t in trials for a in t["actions"]]
    return dict(
        n=len(trials),
        completed=sum(t["success"] for t in trials),
        cases_with_miss=missed,
        cases_with_repeats=duplicate,
        done_before_second_feedback=sum(
            not t["success"]
            and t["hit"] == 2
            and t["actions"][-1]["verb"] in ("done", "answer")
            for t in trials
        ),
        repeated_events=sum(t["repeated"] for t in trials),
        clean=sum(t["success"] and not t["miss"] and not t["repeated"] for t in trials),
        pointer_outcomes={
            k: sum(e.get("result") == k for e in tests)
            for k in ("hit", "miss", "repeated")
        },
        first_action_ms=stats(r["actions"][0]["ms"] for r in trials),
        pointer_ms=stats(r["ms"] for r in tests if "result" in r),
    )


def swift_check(validator, folders):
    inputs = [
        d / f"{case}.json"
        for d in folders
        for case in ("aim", "aim2", "fresh", "replay")
    ]
    lines = subprocess.check_output([validator, *inputs], text=True).splitlines()
    results = defaultdict(lambda: dict(rows=0, invalid=0, clicks=0))
    for path, line in zip(inputs, lines, strict=True):
        m = re.search(r"rows (\d+) invalid (\d+) clicks (\d+)$", line)
        assert m and line.startswith(str(path) + " rows ")
        n, bad, clicks = map(int, m.groups())
        assert n == len(load(path)["rows"])
        kind = path.stem
        if kind in ("fresh", "replay"):
            assert load(path.parent / "result.json")["ril"][kind]["invalid"] == bad
        else:
            kind = "aim"
        row = results[kind]
        row["rows"] += n
        row["invalid"] += bad
        row["clicks"] += clicks
    return dict(results)


def compare(control, candidate, validator):
    assert len(control) == len(candidate)
    names = set()
    for folder in control + candidate:
        cfg = load(folder / "config.json")
        cfg.pop("profile")
        names.add(json.dumps(cfg, sort_keys=True))
    assert len(names) == 1, "different image, test sequence or network profile"
    out = dict(runs_per_arm=len(control), config=json.loads(names.pop()))
    out["swift_validation"] = dict(
        control=swift_check(validator, control),
        production=swift_check(validator, candidate),
    )
    for case in ("fresh", "replay"):
        a, ac, at = screen_results(control, case)
        b, bc, bt = screen_results(candidate, case)
        assert ac.keys() == bc.keys()
        dh = [bc[k] - ac[k] for k in ac]
        dt = [bt[k] - at[k] for k in at]
        out[case] = dict(
            control=a,
            production=b,
            references_with_more_hits=sum(d > 0 for d in dh),
            references_with_fewer_hits=sum(d < 0 for d in dh),
            references_with_equal_hit_count=sum(d == 0 for d in dh),
            references_with_zero_hits_in_both=sum(not ac[k] and not bc[k] for k in ac),
            references_with_all_hits_in_both=sum(
                ac[k] == bc[k] == len(control) for k in ac
            ),
            hit_rate_difference_pp=round(100 * mean(dh) / len(control), 3),
            per_reference_median_action_difference_ms=stats(dt),
            references_with_lower_median_ms=sum(d < 0 for d in dt),
        )
    out["workspace"] = dict(control=workspace(control), production=workspace(candidate))
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--control", nargs="+", type=Path, required=True)
    p.add_argument("--production", nargs="+", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--validator", type=Path, required=True)
    a = p.parse_args()
    a.out.write_text(
        json.dumps(compare(a.control, a.production, a.validator), indent=2) + "\n"
    )
