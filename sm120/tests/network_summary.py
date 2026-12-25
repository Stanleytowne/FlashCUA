"""Separate transport delay from remote CPU echo time. No clock sync required."""

from pathlib import Path
import json
from collections import defaultdict
import argparse
from aggregate import stats, load


def split(root):
    times = load(root.with_suffix(".time.json"))
    rows = load(root.with_suffix(".json"))
    assert len(times) == len(rows)
    # Host clocks are monotonic. Propagation cannot take negative time.
    # Bound their difference by the fastest observed transit in each direction.
    # Estimates can be off by half the reported window plus clock drift.
    lower = max(c - d for a, b, c, d in times)
    upper = min(b - a for a, b, c, d in times)
    offset = (lower + upper) * 0.5
    by = defaultdict(list)
    for (_, mode, n, ms, _), (a, b, c, d) in zip(rows, times, strict=True):
        assert abs((d - a) * 1e-6 - ms) < 0.002
        record = (ms, (b - a - offset) * 1e-6, (c - b) * 1e-6, (d - c + offset) * 1e-6)
        for k in ["all", f"mode_{mode}", f"bytes_{n}"]:
            by[k].append(record)
        if ms >= 130:
            by["slow"].append(record)
    return dict(
        clock_bound_ms=round((upper - lower) * 5e-7, 3),
        groups={
            k: dict(
                n=len(v),
                **{
                    name: stats(vs)
                    for name, vs in zip(
                        ("roundtrip", "to_remote", "read_and_hash", "to_mac"),
                        zip(*v),
                    )
                },
            )
            for k, v in by.items()
        },
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("file", type=Path)
    a = p.parse_args()
    print(json.dumps(split(a.file), indent=2))
