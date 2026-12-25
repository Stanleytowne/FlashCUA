"""Compact measurements for complete single-pass configuration experiments."""

import json
from pathlib import Path
import argparse
from aggregate import pool, load


def trial(folder, flags):
    report = pool([folder])
    groups = report["groups"]
    return {
        "profile": folder.name,
        "engine_overrides": flags,
        "ready_s": report["ready_seconds"][0],
        "heartbeat_ms": report["network_profiles"][0]["heartbeat"],
        "service_class": report["network_profiles"][0]["service"],
        "decode_tps": {group: g["tps"] for group, g in groups.items()},
        "fresh_request": {
            k: groups["fresh"][k]
            for k in (
                "cached",
                "uncached_tokens",
                "server_first_ms",
                "prompt_to_first_ms",
            )
            if k in groups["fresh"]
        },
        **{
            k: groups["all"][k]
            for k in (
                "turns",
                "tokens_after_first",
                "ms_after_first",
                "action_ms",
                "server_ms",
                "network_and_queue_ms",
            )
        },
        "counts": report["counts"],
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("root", type=Path)
    p.add_argument("overrides", type=Path)
    p.add_argument("out", type=Path)
    a = p.parse_args()
    report = []
    for tag, opts in load(a.overrides).items():
        if not all(
            k.startswith("FC_")
            and isinstance(v, str)
            and v.replace(".", "").replace("-", "").isalnum()
            for k, v in opts.items()
        ):
            raise ValueError(tag)
        report.append(trial(a.root / tag, opts))
    a.out.write_text(json.dumps(report, indent=2) + "\n")
