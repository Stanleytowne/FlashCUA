"""Report SM120 kernel totals from one offline Nsight Systems SQLite capture."""

import argparse
import collections
from pathlib import Path
import sqlite3
import re


def clean(name):
    name = name.removeprefix("void ").replace("(anonymous namespace)::", "")
    name = re.sub(r"kernel_cutlass[^_]*_kernel_[a-z0-9]+_", "", name)
    return name[:92]


def read(db):
    sql = """
    select k.start,k.end,k.streamId,k.gridX,k.gridY,k.gridZ,k.blockX,
           s.value,d.value,k.correlationId
    from CUPTI_ACTIVITY_KIND_KERNEL k join StringIds s on s.id=k.shortName
    join StringIds d on d.id=k.demangledName order by k.start"""
    labels = dict(db.execute("select id,value from StringIds"))
    spans = {}
    for start, end, name, textid in db.execute(
        "select start,end,text,textId from NVTX_EVENTS order by start"
    ):
        label = name or labels.get(textid, "")
        if label.startswith("live-step-") and end:
            spans[int(label.split("-")[-1])] = (start, end)
    steps = {}
    for corr, begin in db.execute(
        "select correlationId,start from CUPTI_ACTIVITY_KIND_RUNTIME"
    ):
        for i, (start, end) in spans.items():
            if start <= begin <= end:
                steps[corr] = i
                break
    kernels = list(db.execute(sql))
    return kernels, spans, steps


def show(kernels, limit=20, detailed=False):
    by = collections.defaultdict(list)
    end = busy = 0
    begin = kernels[0][0]
    for x, y, stream, gx, gy, gz, tx, name, full, corr in kernels:
        busy += max(0, y - max(x, end))
        end = max(y, end)
        by[(clean(name), gx, gy, gz, tx)].append((y - x) / 1e3)
    print(
        "kernels",
        len(kernels),
        "wall-ms",
        round((end - begin) / 1e6, 3),
        "busy-ms",
        round(busy / 1e6, 3),
        "sum-ms",
        round(sum(map(sum, by.values())) / 1e3, 3),
    )
    for (name, gx, gy, gz, tx), values in sorted(by.items(), key=lambda z: -sum(z[1]))[
        :limit
    ]:
        print(
            f"{sum(values):8.1f} us {len(values):4d}x{sum(values) / len(values):6.1f} {gx:6d},{gy},{gz} t{tx} {name}"
        )
    if detailed:
        for i, (x, y, stream, gx, gy, gz, tx, name, full, corr) in enumerate(kernels):
            print(
                f"{i:5d} {(x - begin) / 1e3:9.2f} {(y - x) / 1e3:7.2f} s{stream} {gx},{gy},{gz} {clean(name)}"
            )


def main(a):
    db = sqlite3.connect(a.db.absolute().as_uri() + "?mode=ro", uri=True)
    kernels, spans, steps = read(db)
    grouped = collections.defaultdict(list)
    for i, k in enumerate(kernels):
        grouped[steps.get(k[-1], -1)].append(k)
    for i, ks in grouped.items():
        print(
            "step",
            i,
            "n",
            len(ks),
            "host",
            round((spans[i][1] - spans[i][0]) / 1e6, 3) if i in spans else "-",
            "gpu",
            round((max(k[1] for k in ks) - ks[0][0]) / 1e6, 3),
        )
    ks = kernels if a.step is None else grouped[a.step]
    if a.begin is not None or a.end is not None:
        ks = ks[a.begin : a.end]
    if ks:
        show(ks, a.limit, a.list)
        if a.match:
            seen = set()
            for k in ks:
                if a.match in k[-2] and k[-2] not in seen:
                    print(k[-2][:350])
                    seen.add(k[-2])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("db", type=Path)
    p.add_argument("--step", type=int)
    p.add_argument("--begin", type=int)
    p.add_argument("--end", type=int)
    p.add_argument("--list", action="store_true")
    p.add_argument("--match")
    p.add_argument("--limit", type=int, default=20)
    main(p.parse_args())
