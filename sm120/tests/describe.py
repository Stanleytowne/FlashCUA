"""Summarize the whole app path, with no screenshots or generated text in output."""

import argparse
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "h200"))
from metrics import dist  # noqa: E402


def describe(path):
    report = json.loads((path / "result.json").read_text())
    groups = json.loads((path / "config.json").read_text())["tests"]
    print(path.name, report["all_decode"], "ready", report["ready_s"])
    for group in groups:
        data = json.loads((path / (group + ".json")).read_text())
        if group in {"aim", "aim2", "replay", "fresh"}:
            rows = data["rows"]
            if group.startswith("aim"):
                hits = sum(r["hit"] for r in rows)
            else:
                hits = data["summary"]["within_25px"]
            times = [
                dist(r[k] for r in rows if k in r)
                for k in (
                    "server_first_ms",
                    "server_ms",
                    "action_ms",
                    "network_and_queue_ms",
                )
            ]
            if "decode" in report:
                tps = report["decode"][group]["tps"]
            else:
                tps = report["by_session"][str(groups.index(group) + 1)]["tps"]
            print(
                group,
                f"{hits}/{len(rows)}",
                tps,
                *[f"{t['median']:.1f}/{t['p95']:.1f}" if t else "-" for t in times],
            )
        if group == "clicks":
            rows = data["rows"]
            print(
                "workspace",
                sum(t["success"] for t in rows),
                len(rows),
                "miss",
                sum(t["miss"] for t in rows),
                "repeats",
                sum(t["repeated"] for t in rows),
            )
        if group == "keys":
            print(
                "keys", [(t["scenario"], t["saved"], len(t["actions"])) for t in data]
            )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("runs", type=Path, nargs="+")
    for path in p.parse_args().runs:
        describe(path)
