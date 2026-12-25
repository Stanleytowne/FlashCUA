"""Summarize serial decode from streamed, accepted tokens. One sample = one request.
Keep synthetic targets apart from recorded UI clicks and long-task single-frame prompts.
"""

import argparse
import json
import math
from pathlib import Path
import re
import statistics as st


def dist(xs, scale=1.0):
    zs = sorted(x * scale for x in xs)
    if not zs:
        return {}
    return {
        "median": round(st.median(zs), 3),
        "mean": round(st.mean(zs), 3),
        "p95": round(zs[math.ceil(0.95 * len(zs)) - 1], 3),
        "min": round(zs[0], 3),
        "max": round(zs[-1], 3),
    }


def summarize(rows):
    durations = [r["chunks"][-1][0] - r["chunks"][0][0] for r in rows]
    tokens = [r["n"] - r["chunks"][0][1] for r in rows]
    steps = sum(r["steps"] - 1 for r in rows)
    chunks = [s[1] for r in rows for s in r["chunks"][1:]]
    assert sum(tokens) == sum(chunks) and steps == len(chunks)
    total = sum(durations)
    return dict(
        requests=len(rows),
        generated=sum(r["n"] for r in rows),
        tokens_after_first=sum(tokens),
        seconds_after_first=round(total, 6),
        tps=round(sum(tokens) / total, 2) if total else None,
        per_request_tps=dist(n / s for n, s in zip(tokens, durations) if s),
        ms_per_step=round(total * 1000 / steps, 4) if steps else None,
        accepted_per_step=round(sum(tokens) / steps, 4) if steps else None,
        first_ms=dist(r["ttft"] for r in rows),
        total_ms=dist(r["total"] for r in rows),
        prompt_tokens=dist(r["prompt_len"] for r in rows if "prompt_len" in r),
    )


def visible_sample(row):
    """Drop a trailing model EOS and any verified suffix after the RIL terminator."""
    ids = row["tokens"]
    n = ids.index(248046) if 248046 in ids else len(ids)
    if row["label"].startswith(("ground_", "aim_", "ril_", "panel_")) and 12620 in ids:
        n = min(n, ids.index(12620) + 1)
    return max(0, n - row["chunks"][0][1]), row["chunks"][-1][0] - row["chunks"][0][0]


def visible_counts(rows):
    samples = [visible_sample(row) for row in rows]
    count = sum(n for n, _ in samples)
    total = sum(s for _, s in samples)
    return dict(
        visible_tokens=count, visible_tps=round(count / total, 2) if total else None
    )


def visible_tps(rows):
    return visible_counts(rows)["visible_tps"]


def target_for(label):
    category, i, j = label.split("_")
    if category == "aim":
        return int(i), int(j)
    steps = recording()[int(i)]["steps"]
    step = steps[int(j)]
    x, y = next(iter(step["recorded_actions"][0]["mouse"].values()))
    w, h = step["screen_size"]
    return x * 1280 / w, y * 736 / h


def recording():
    global _episodes
    if "_episodes" not in globals():
        path = Path(__file__).absolute().parents[1] / "ril/workload/workload.json"
        _episodes = json.loads(path.read_text())["episodes"]
    return _episodes


def accuracy(rows, grid):
    distances = []
    for r in rows:
        target = target_for(r["label"])
        m = re.fullmatch(
            r"\s*click!\s*(\d+)\s*,\s*(\d+)\s*»(?:<\|im_end\|>)?\s*", r["text"]
        )
        if not m:
            continue
        x, y = map(int, m.groups())
        if grid:
            x, y = x * 1279 / 999, y * 735 / 999
        if 0 <= x < 1280 and 0 <= y < 736:
            distances.append(math.dist(target, (x, y)))
    return dict(
        valid_clicks=len(distances),
        within_8px=sum(d <= 8 for d in distances),
        within_25px=sum(d <= 25 for d in distances),
        pixel_distance=dist(distances),
    )


def report(a, grid):
    groups = {}
    for r in a:
        key = r["label"].split("_")[0]
        groups.setdefault(
            key
            if key.startswith("ctx")
            or key in ("fresh", "aim", "ril", "ground", "copy", "panel", "textcheck")
            else "free",
            [],
        ).append(r)
    out = {}
    for lab, rows in groups.items():
        info = summarize(rows)
        info.update(visible_counts(rows))
        speeds = [n / s for n, s in map(visible_sample, rows) if s > 0 and n > 0]
        info["visible_per_request_tps"] = dist(speeds)
        info["visible_measurable"] = len(speeds)
        info["at_least_500"] = sum(x >= 500 for x in speeds)
        if lab in ("ground", "aim"):
            info.update(accuracy(rows, grid))
        if lab in ("ril", "aim", "ground"):
            info["wait"] = sum("noop!" in r["text"] for r in rows)
            info["actions"] = sum(
                "»" in r["text"] and "noop!" not in r["text"] for r in rows
            )
            long = [r for r in rows if r["n"] > 8]
            if long:
                info["over_8_tokens"] = summarize(long)
        if lab in ("panel", "textcheck"):
            from checks import correct

            info["correct"] = sum(correct(r["label"], r["text"]) for r in rows)
        if lab == "textcheck":
            from checks import normalized_correct

            info["normalized_correct"] = sum(
                normalized_correct(r["label"], r["text"]) for r in rows
            )
        if lab == "fresh" or lab.startswith("ctx"):
            for lang in ("zh", "en", "code"):
                selected = [row for row in rows if row["label"].split("_")[1] == lang]
                if selected:
                    info[lang + "_tps"] = visible_tps(selected)
        if lab == "free":
            for lang, zh in [("zh", True), ("other", False)]:
                selected = [row for row in rows if row["label"].startswith("zh") == zh]
                if selected:
                    info[lang + "_tps"] = visible_tps(selected)
            info["tps_by_prompt"] = {
                k: visible_tps([r for r in rows if r["label"] == k])
                for k in dict.fromkeys(r["label"] for r in rows)
            }
        out[lab] = info
    return out


def summarize_live(rows, grid=True):
    assert rows
    result = dict(n=len(rows), **accuracy(rows, grid))
    for metric in (
        "first_ms",
        "action_ms",
        "server_first_ms",
        "server_ms",
        "decode_ms",
        "network_and_queue_ms",
    ):
        result[metric] = dist(r[metric] for r in rows)
    time_ms = sum(r["decode_ms"] for r in rows)
    if any(r.get("decode_tokens") is None for r in rows):
        # Unmodified upstream sessions report history length, not emitted IDs.
        return result
    assert time_ms > 0
    result["decode_total_ms"] = round(time_ms, 5)
    for key in ("decode", "accepted"):
        total = sum(r[key + "_tokens"] for r in rows)
        result[key + "_tokens"] = total
        result[key + "_tps"] = round(1000 * total / time_ms, 2)
    valid = [r for r in rows if r["decode_ms"] > 0 and r["decode_tokens"] > 0]
    rate = [1000 * r["decode_tokens"] / r["decode_ms"] for r in valid]
    result["individual_tps"] = dist(rate)
    result["at_least_500"] = sum(x >= 500 for x in rate)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("files", nargs="+", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument(
        "--timings",
        type=Path,
        help="Compact per-request timing evidence without raw text",
    )
    args = p.parse_args()
    trace = {
        "columns": [
            "label",
            "prompt_len",
            "ttft_ms",
            "visible_after_first",
            "decode_seconds",
            "accepted_after_first",
            "steps_after_first",
        ],
        "runs": {},
    }
    out = {}
    for f in args.files:
        a = json.loads(f.read_text())
        if args.timings:
            trace["runs"][f.stem] = [
                [
                    r["label"],
                    r.get("prompt_len"),
                    round(r["ttft"], 5),
                    visible_sample(r)[0],
                    round(visible_sample(r)[1], 9),
                    r["n"] - r["chunks"][0][1],
                    r["steps"] - 1,
                ]
                for r in a
            ]
        config = f.with_suffix(".config.json")
        opts = json.loads(config.read_text()) if config.exists() else {}
        results = report(a, opts.get("grid", False))
        repeats = opts.get("repeat", 1)
        if repeats > 1:
            timed = [
                r for r in a if r["label"].split("_")[0] not in ("panel", "textcheck")
            ]
            stride = len(timed) // repeats
            assert len(timed) == stride * repeats
            for i in range(repeats):
                for key, metrics in report(
                    timed[stride * i : stride * (i + 1)], opts.get("grid", False)
                ).items():
                    for field in ("visible_tps", "zh_tps", "within_25px"):
                        if field in metrics:
                            results[key].setdefault(field + "_by_run", []).append(
                                metrics[field]
                            )
        if "env" in opts:
            opts["env"] = {k: v for k, v in opts["env"].items() if "/" not in v}
        out[f.stem] = dict(settings=opts, metrics=results)
        for name, d in results.items():
            print(
                f.stem,
                name,
                d["requests"],
                d["visible_tps"],
                "visible tps",
                d["first_ms"]["median"],
                "ms first",
                d["total_ms"]["median"],
                "ms total",
                d.get("within_25px", ""),
                d.get("wait", ""),
            )
    if args.timings:
        args.timings.write_text(json.dumps(trace, separators=(",", ":")) + "\n")
    if args.out:
        args.out.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
