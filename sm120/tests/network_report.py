"""Export private socket trials as counts and quantiles, without IPs or payloads."""

from pathlib import Path
import argparse
from collections import defaultdict
import json
import random
from statistics import mean, median
import sys

from aggregate import stats, load
from network_summary import split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from downlink import PERIODS  # noqa: E402


def paired_median_ci(differences):
    """Resample whole pairs, preserving payload and within-group repeats."""
    rng = random.Random(20261225)
    n = len(differences)
    simulated = sorted(median(rng.choices(differences, k=n)) for _ in range(5000))
    return [round(simulated[i], 3) for i in (125, 4874)]


def combined(root, tags):
    times = defaultdict(list)
    pulses = defaultdict(list)
    paired = defaultdict(list)
    for tag in tags:
        for i, mode, size, rtt, count in load(root / (tag + ".json")):
            times[mode].append(rtt)
            pulses[mode].append(count)
            paired[tag, i, size, mode].append(rtt)
    summaries = {}
    for mode, values in sorted(times.items()):
        baseline = []
        for (tag, i, size, m), xs in paired.items():
            if m == mode and mode != 1000:
                same = paired[tag, i, size, 1000]
                assert len(xs) == len(same)
                baseline.append(mean(xs) - mean(same))
        regular, fast, duration = PERIODS[mode]
        summaries[str(mode)] = {
            "regular_us": regular,
            "after_write_us": fast,
            "window_ms": duration,
            "n": len(values),
            "roundtrip_ms": stats(values),
            "pulses_between_responses": stats(pulses[mode]),
            "paired_groups": len(baseline),
            "groups_faster_than_1ms": sum(x < 0 for x in baseline),
            "group_difference_ms": stats(baseline),
        }
    return summaries


def summarize(root):
    from stream_timing import report

    trains = {tag: load(root / f"{tag}.json") for tag in ("train1", "train2")}
    pairs = [t for rows in trains.values() for t in rows]
    delayed = [t["arms"]["6008"][-1] - t["arms"]["1000"][-1] for t in pairs]
    immediate = []
    for tag in ("period3", "period4"):
        paired = defaultdict(lambda: defaultdict(list))
        for i, mode, size, rtt, _ in load(root / f"{tag}.json"):
            paired[i, size][mode].append(rtt)
        for group in paired.values():
            assert len(group[6008]) == len(group[1000]) == 2
            immediate.append(mean(group[6008]) - mean(group[1000]))
    upstream = {
        name: load(root / f"{name}.json") for name in ("streamUp1", "streamUp2")
    }
    shared_modes = set.intersection(*(set(v[0]["arms"]) for v in upstream.values()))
    same = [
        {"arms": {m: g["arms"][m] for m in sorted(shared_modes)}}
        for rows in upstream.values()
        for g in rows
    ]
    vs8 = {
        m: [g["arms"][m][-1] - g["arms"]["8"][-1] for g in same]
        for m in sorted(shared_modes - {"8"})
    }
    out = {
        "paired_trials": combined(root, ["period3", "period4"]),
        "median_same_group_difference_6008_minus_1000_ms": {
            label: {
                "n": len(d),
                "median": round(median(d), 3),
                "bootstrap_95": paired_median_ci(d),
            }
            for label, d in (("echo", immediate), ("final_record", delayed))
        },
        "delayed_response": {
            "request_sizes": sorted(
                {t["bytes"] for rows in trains.values() for t in rows}
            ),
            "num_response_records": 6,
            "time_excludes_remote_wait": True,
            "combined": report(pairs),
            "trials": {k: report(v) for k, v in trains.items()},
        },
        "upstream_interval_ms": {
            "baseline": 8,
            "downstream_mode": 6008,
            "trials": {k: report(v, "8") for k, v in upstream.items()},
            "common_modes": report(same, "8"),
            "paired_median_difference_bootstrap_95_ms": {
                m: paired_median_ci(delta) for m, delta in vs8.items()
            },
        },
        "discovery_by_trial": {
            f"period{i}": combined(root, [f"period{i}"]) for i in range(1, 5)
        },
        "components_ms": {},
    }
    for key in (
        [f"split{i}" for i in range(1, 7)]
        + [f"period{i}" for i in range(1, 5)]
        + ["fill1"]
    ):
        data = split(root / key)
        out["components_ms"][key] = {
            "clock_bound_ms": data["clock_bound_ms"],
            "groups": {
                k: v for k, v in data["groups"].items() if k.startswith("mode_")
            },
        }
    tails = defaultdict(list)
    for _, _, n, a, _, _, d, _ in load(root / "tail1.json"):
        tails[str(n)].append((d - a) / 1e6)
    out["tail_bytes_rtt_ms"] = {k: {"n": len(v), **stats(v)} for k, v in tails.items()}
    for name in ("hedge1", "hedge2"):
        records = load(root / (name + ".json"))
        single = [x or y for _, m, _, (x, y) in records if m != 2]
        best = [min(pair) for _, m, _, pair in records if m == 2]
        assert len(single) == len(best)
        out[name] = {
            "n_pairs": len(single),
            "single_ms": stats(single),
            "faster_of_two_ms": stats(best),
        }
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    a.output.write_text(json.dumps(summarize(a.root), indent=2) + "\n")
