"""Merge foreground replays using accepted or visible token counts over total time.
Labels, timings and synthetic action outputs only. No screen or audio data.
"""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from metrics import summarize_live as summarize


def report(paths, audit=None):
    runs = {}
    for p in paths:
        data = json.loads(p.read_text())
        rows = data["rows"]
        if audit and p.stem in audit:
            # Older replays counted all emitted tokens, including a final EOS.
            # Require a separate tokenizer audit of every original server reply.
            for row, checked in zip(rows, audit[p.stem], strict=True):
                assert checked["text"] == row["text"]
                assert row["decode_tokens"] == checked["accepted_tokens"]
                row.update(checked)
        d = summarize(rows, grid=rows[0].get("decode_tokens") is not None)
        print(
            p.stem,
            d["n"],
            d.get("decode_tps"),
            d.get("accepted_tps"),
            d["within_25px"],
            *(
                d[k]["median"]
                for k in [
                    "server_first_ms",
                    "server_ms",
                    "network_and_queue_ms",
                    "action_ms",
                ]
            ),
            d["action_ms"]["p95"],
        )
        if p.stem in runs:
            raise ValueError("duplicate stem")
        runs[p.stem] = dict(size=data.get("size", "1280x736"), summary=d, rows=rows)
    rows = [r for x in runs.values() for r in x["rows"]]
    legacy = {r.get("decode_tokens") is not None for r in rows}
    if len(legacy) != 1:
        raise ValueError(
            "Cannot combine older normalized and current pixel coordinates"
        )
    metrics = summarize(rows, grid=legacy.pop())
    return dict(overall=metrics, runs=runs)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("files", type=Path, nargs="+")
    ap.add_argument("--audit", type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    result = report(a.files, json.loads(a.audit.read_text()) if a.audit else None)
    if "decode_tps" in result["overall"]:
        print("overall", result["overall"]["decode_tps"], "visible tps")
    if a.out:
        a.out.write_text(json.dumps(result, indent=1, ensure_ascii=False) + "\n")
