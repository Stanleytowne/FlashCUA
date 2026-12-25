"""Summarize immutable trace files with interleaved configurations, not best-of-N."""

from pathlib import Path
import json, sys, statistics as st, math


def percentile(xs, q):
    return sorted(xs)[math.ceil(q * len(xs)) - 1]


def summary(xs):
    return dict(
        n=len(xs),
        median=round(st.median(xs), 3),
        p95=round(percentile(xs, 0.95), 3),
        mean=round(st.mean(xs), 3),
        max=round(max(xs), 3),
    )


def burst(group):
    batches = {}
    for f in sorted(group.glob("*.json")):
        trace = json.loads(f.read_text())
        key = f"window{trace['window']}-pulse{trace['pulse'] if 'pulse' in trace else 0}-pad{trace.get('pad', 0)}"
        if trace.get("up"):
            key += f"-up{trace['up']}"
        batches.setdefault(key, []).append(trace)
    results = {}
    for k, b in batches.items():
        rows = [r for t in b for r in t["rows"]]
        total = sum(t["rows"][-1]["at"] + t["rows"][-1]["rtt"] for t in b)
        results[k] = dict(
            runs=len(b),
            fps=round(len(rows) * 1000 / total, 2),
            **{s: summary([r[s] for r in rows]) for s in ["rtt", "up_excess", "down_excess"]},
            median_per_run=[round(st.median(r["rtt"] for r in t["rows"]), 2) for t in b],
        )
    return results


def paired(f):
    trace = json.loads(f.read_text())
    return {
        k: {
            s: summary([r[s] for r in trace if r["kind"] == i])
            for s in ["ms", "network", "cpu", "bytes"]
        }
        for i, k in enumerate(["tiny", "jpeg", "hevc"])
    }


if __name__ == "__main__":
    d = Path(sys.argv[1])
    print(
        json.dumps(
            dict(
                link=paired(d / "link.json"),
                pipeline=burst(d / "probes"),
                heartbeat=burst(d / "probe2"),
            ),
            indent=2,
        )
    )
