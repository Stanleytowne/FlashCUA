"""Build aggregate-only, count-checked measurements without user content."""

from pathlib import Path
import argparse
import json
import math
import sys
from collections import defaultdict

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "h200"))
from metrics import dist  # noqa: E402


def stats(data):
    return {k: v for k, v in dist(data).items() if k in ("median", "p95", "mean")}


def latency_tail(values):
    if not values:
        return {}
    samples = sorted(values)
    return {
        "n": len(samples),
        "p99": round(samples[math.ceil(0.99 * len(samples)) - 1], 3),
        "max": round(samples[-1], 3),
        "over_100_ms": sum(t > 100 for t in samples),
        "over_250_ms": sum(t > 250 for t in samples),
        "over_500_ms": sum(t > 500 for t in samples),
    }


def load(path):
    with open(path) as f:
        return json.load(f)


def pool(folders):
    totals = defaultdict(lambda: [0, 0, 0])
    times = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(int)
    startup = []
    configurations = []
    for d in folders:
        raw = load(d / "result.json")
        cfg = load(d / "config.json")
        assert cfg["size"] == "1280x736"
        assert cfg["tests"] == ["aim", "replay", "clicks", "keys", "fresh", "aim2"]
        startup.append(raw["ready_s"])
        configurations.append(
            {
                "heartbeat": cfg["heartbeat"],
                "service": int(
                    cfg.get("mac_service", "5" if cfg.get("mac_network_rv") else "0")
                ),
            }
        )

        def add(k, values):
            z = totals[k]
            z[0] += values["turns"]
            z[1] += values["tokens_after_first"]
            z[2] += values["ms_after_first"]

        add("all", raw["all_decode"])
        add("non_aim", raw["other_decode"])
        seen = 0
        for name in cfg["tests"]:
            group = "aim" if name == "aim2" else name
            data = load(d / (name + ".json"))
            if group == "keys":
                rows = [x for trial in data for x in trial["actions"]]
                counts["editors"] += len(data)
                for t in data:
                    # Only delay ever acknowledges an action. key and type
                    # deliberately keep the simulated editor unchanged.
                    scenario = t["scenario"]
                    actions = t["actions"]
                    counts["editor_" + scenario] += 1
                    presses = sum(
                        a.lower() in ("key!cmd,s", "key!command,s") for a in actions
                    )
                    writes = sum(a.startswith("type!") for a in actions)
                    if scenario == "delay":
                        counts["saved_delay"] += bool(t["saved"])
                    if scenario in ("delay", "type"):
                        counts["repeated_typing_" + scenario] += writes > 1
                    if scenario in ("delay", "key"):
                        counts["repeated_save_" + scenario] += presses > 1
                    times[group]["case_ms"].append(t["ms"])
            elif group == "clicks":
                tests = data["rows"]
                rows = [x for trial in tests for x in trial["actions"]]
                counts["workspaces"] += len(tests)
                counts["completed"] += sum(bool(t["success"]) for t in tests)
                counts["clean"] += sum(
                    bool(t["success"]) and not t["miss"] and not t["repeated"]
                    for t in tests
                )
                counts["repeats"] += sum(t["repeated"] for t in tests)
                counts["misses"] += sum(t["miss"] for t in tests)
            else:
                rows = data["rows"]
                if group == "aim":
                    counts["aim_hits"] += sum(bool(r["hit"]) for r in rows)
                    counts["aim_planned"] += data["summary"]["goal"]
                    counts["aim_sessions"] += 1
                    counts["aim_completed"] += data["summary"]["completed"]
                else:
                    counts[group + "_invalid"] += raw["ril"][name]["invalid"]
                    counts[group + "_25px"] += data["summary"]["within_25px"]
                    counts[group + "_valid_clicks"] += data["summary"]["valid_clicks"]
            seen += len(rows)
            assert len(rows) == raw["decode"][name]["turns"]
            add(group, raw["decode"][name])
            for row in rows:
                if group == "keys":
                    # Editor cases report one duration per case, not per action.
                    continue
                if group == "clicks":
                    row = {"action_ms": row["ms"]}
                if "server_submit_ms" in row:
                    # The existing turn log records p just before building the
                    # prompt. This interval includes that work and engine TTFT.
                    row["prompt_to_first_ms"] = (
                        row["server_first_ms"] - row["server_submit_ms"]
                    )
                if isinstance(row.get("cached"), int):
                    # These counts belong to the engine request that produced
                    # the action. An interrupted prefill can also populate KV.
                    assert 0 <= row["cached"] <= row["prompt_tokens"]
                    row["uncached_tokens"] = row["prompt_tokens"] - row["cached"]
                for k in (
                    "cached",
                    "uncached_tokens",
                    "action_ms",
                    "server_ms",
                    "server_first_ms",
                    "server_start_ms",
                    "server_submit_ms",
                    "prompt_to_first_ms",
                    "network_and_queue_ms",
                ):
                    if isinstance(row.get(k), (float, int)):
                        times[group][k].append(row[k])
                        times["all"][k].append(row[k])
        assert seen == raw["all_decode"]["turns"]

    def summary(k):
        n, t, ms = totals[k]
        return dict(
            turns=n,
            tokens_after_first=t,
            ms_after_first=round(ms, 3),
            tps=round(t * 1000 / ms, 2),
            **{key: {"n": len(data), **stats(data)} for key, data in times[k].items()},
        )

    return dict(
        runs=len(folders),
        ready_seconds=startup,
        network_profiles=configurations,
        counts=dict(counts),
        groups={key: summary(key) for key in totals},
        latency_tail_ms={
            k: latency_tail(times["all"][k])
            for k in ("action_ms", "server_ms", "network_and_queue_ms")
        },
    )


def network(root, names):
    rows = defaultdict(list)
    for name in names:
        for _, mode, _, ms, _ in load(root / (name + ".json")):
            rows[str(mode)].append(ms)
    return {k: {"n": len(v), **stats(v)} for k, v in rows.items()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--network", type=Path)
    a = parser.parse_args()
    result = pool(a.runs)
    if a.network:
        result["socket_tests"] = {
            k: network(a.network, names)
            for k, names in (
                ("service_type", ["qos1", "qos2"]),
                ("service_type_with_rd", ["qos3"]),
                ("tcp_nodelay_rv", ["tcpRV1"]),
                ("pace", ["pace1"]),
                ("duplex", ["pace2"]),
                ("extra_ack", ["rvAck"]),
                ("service_class_video", ["split1", "split3", "split4"]),
                ("downlink_with_stamps", ["split2"]),
                ("streaming_upload", ["split5", "split6"]),
            )
        }
    s = json.dumps(result, indent=2)
    if a.out:
        a.out.write_text(s + "\n")
    else:
        print(s)
