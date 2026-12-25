"""Audit effective tokens per step for consecutive, complete mac_suite runs.

Read only the filtered session markers, measurement and step logs, never the
inputs, logits, token IDs, or output text. Matching step and token counts is
necessary: warm-up, zero-length prefixes, and partial sessions can skew tps.
"""

import argparse
from ast import literal_eval
from collections import Counter
import json
from pathlib import Path
import re
from aggregate import load


def collect(log, runs):
    session = 0
    pending = None
    buckets = Counter()
    with log.open() as f:
        for line in f:
            if match := re.match(r"session (\d+):", line):
                assert int(match[1]) == session + 1 and pending is None
                session += 1
            if not session:
                continue
            if line.startswith("FC: measurement "):
                assert pending is None
                _, _, request, n, first, elapsed = line.split()
                pending = (request, int(n), int(first), float(elapsed))
            elif line.startswith("FC: step ms and tokens ") and pending:
                request, n, first, elapsed = pending
                if request != line.split()[5]:
                    raise ValueError("Mismatched decode record")
                groups = literal_eval(line.partition(request)[2].strip())
                k = next(i for i, (_, size) in enumerate(groups) if size)
                assert groups[k][1] == first and sum(y for _, y in groups) == n
                rest = groups[k + 1 :]
                assert all(0 <= x and 0 <= y <= 6 for x, y in rest)
                assert abs(sum(x for x, y in rest) - elapsed) < 1.0 + len(rest) * 0.02
                s = (session - 1) % 50 + 1
                name = (
                    "aim"
                    if s in (1, 50)
                    else "replay"
                    if s == 2
                    else "clicks"
                    if s <= 10
                    else "keys"
                    if s <= 13
                    else "fresh"
                )
                for key in ("all", name, "non_aim" if name != "aim" else None):
                    if key:
                        buckets[key, "turns"] += 1
                        buckets[key, "steps"] += len(rest)
                        buckets[key, "tokens"] += n - first
                        buckets[key, "ms"] += elapsed
                pending = None
    assert pending is None and session == 50 * runs
    return buckets


def audit(base, log, folders):
    assert len(folders) == base["runs"]
    counters = collect(log, base["runs"])
    for k, group in base["groups"].items():
        assert counters[k, "turns"] == group["turns"]
        assert counters[k, "tokens"] == group["tokens_after_first"]
        assert abs(counters[k, "ms"] - group["ms_after_first"]) < 0.01
        count = counters[k, "steps"]
        group.update(
            decode_steps=count,
            mean_emitted_per_step=round(counters[k, "tokens"] / count, 4),
            mean_decode_step_ms=round(counters[k, "ms"] / count, 4),
        )
    base["engine_starts"] = 1
    assert len(set(base["ready_seconds"])) == 1
    base["per_run"] = [load(f / "result.json")["all_decode"] for f in folders]
    return base


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("report", type=Path)
    parser.add_argument("log", type=Path)
    parser.add_argument("runs", nargs="+", type=Path)
    args = parser.parse_args()
    result = audit(load(args.report), args.log, args.runs)
    args.report.write_text(json.dumps(result, indent=2) + "\n")
