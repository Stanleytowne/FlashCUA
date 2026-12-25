"""Summarize matched-window, duplicate-path and per-socket transport probes."""

import argparse
import json
from pathlib import Path
from net_summary import summary


def load(f):
    return json.loads(f.read_text())


def grouped(rows, k, fields):
    return {
        v: {f: summary([r[f] for r in rows if r[k] == v]) for f in fields}
        for v in sorted(set(r[k] for r in rows))
    }


def paired(folder):
    ds = [load(f) for f in sorted(folder.glob("*.json"))]
    cols = ["primary", "side", "first"]
    a = [r for d in ds for r in d["rows"]]
    results = {k: summary([r[k] for r in a]) for k in cols}
    results["runs"] = [
        dict(
            pulse=d["pulse"],
            up=d["up"],
            qos=d["qos"],
            **{k: summary([r[k] for r in d["rows"]]) for k in cols},
        )
        for d in ds
    ]
    return results


def crossover(paths):
    records = []
    runs = []
    for f in paths:
        d = load(f)
        data = d.pop("rows")
        assert d["period"] == 100 and d["window"] == 3
        for i in range(d["rounds"] * 4):
            block = [r for r in data if r["block"] == i]
            sizes = [[r["size"] for r in block if r["ms"] == v] for v in [0, 1, 2, 5]]
            assert all(s == sizes[0] and len(s) == 30 for s in sizes)
        records += data
        runs.append(
            dict(
                name=f.stem,
                rounds=d["rounds"],
                metrics=grouped(data, "ms", ["rtt", "up_excess", "down_excess"]),
            )
        )
    return dict(
        period=100,
        window=3,
        ms_by_pulse=grouped(records, "ms", ["rtt", "up_excess", "down_excess"]),
        runs=runs,
    )


def sockets(folder):
    rows = []
    for f in sorted(folder.glob("*.json")):
        d = load(f)
        rows.extend(dict(**r, mode=d["socket_mode"]) for r in d["rows"])
    return grouped(rows, "mode", ["rtt", "up_excess", "down_excess"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("mode", choices=["paired", "crossover", "sockets"])
    p.add_argument("paths", type=Path, nargs="+")
    p.add_argument("--out", required=True, type=Path)
    a = p.parse_args()
    if a.mode == "crossover":
        result = crossover(a.paths)
    elif a.mode == "sockets":
        result = sockets(a.paths[0])
    else:
        result = paired(a.paths[0])
    a.out.write_text(json.dumps(result, indent=2) + "\n")
