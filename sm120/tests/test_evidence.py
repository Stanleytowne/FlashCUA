"""Consistency checks on the published summaries. No GPU, Mac app or raw logs."""

import json
from pathlib import Path
import unittest

RESULTS = Path(__file__).resolve().parents[1] / "results"


def read(name):
    return json.loads((RESULTS / f"{name}.json").read_text())


class Evidence(unittest.TestCase):
    def test_counts_and_decode(self):
        for name in ("before-burst", "production", "control"):
            with self.subTest(cohort=name):
                x = read(name)
                self.assertEqual(x["runs"], len(x["per_run"]))
                self.assertEqual(x["engine_starts"], 1)
                self.assertEqual(x["engine_overrides"]["FC_MTP"], "5")
                g = x["groups"]
                a = g["all"]
                for summary in list(g.values()) + x["per_run"]:
                    self.assertEqual(
                        summary["tps"],
                        round(
                            1e3
                            * summary["tokens_after_first"]
                            / summary["ms_after_first"],
                            2,
                        ),
                    )
                for key in ("turns", "tokens_after_first", "ms_after_first"):
                    for breakdown in (
                        x["per_run"],
                        [g["aim"], g["non_aim"]],
                        [g[k] for k in ("aim", "replay", "fresh", "clicks", "keys")],
                    ):
                        self.assertAlmostEqual(
                            a[key], sum(t[key] for t in breakdown), delta=0.005
                        )
                self.assertEqual(
                    a["decode_steps"],
                    g["aim"]["decode_steps"] + g["non_aim"]["decode_steps"],
                )
                self.assertEqual(a["action_ms"]["n"], a["turns"] - g["keys"]["turns"])
                n = a["turns"] - g["clicks"]["turns"] - g["keys"]["turns"]
                for key in ("server_first_ms", "server_ms", "network_and_queue_ms"):
                    self.assertEqual(a[key]["n"], n)
                self.assertEqual(g["fresh"]["turns"], 36 * x["runs"])
                self.assertEqual(g["replay"]["turns"], 36 * x["runs"])
                self.assertEqual(x["counts"]["aim_planned"], 60 * x["runs"])
                self.assertEqual(x["counts"]["workspaces"], 8 * x["runs"])

    def test_same_inputs(self):
        comparison = read("comparison")
        for preset in ("production", "control"):
            x = read(preset)
            self.assertEqual(x["runs"], comparison["runs_per_arm"])
            for arm in x["network_profiles"]:
                self.assertEqual(arm["heartbeat"], comparison["config"]["heartbeat"])
                self.assertEqual(
                    arm["service"], int(comparison["config"]["mac_service"])
                )
            counts = x["counts"]
            for k in ("fresh", "replay"):
                quality = comparison[k][preset]
                self.assertEqual(counts[k + "_25px"], quality["within_25px"])
                self.assertEqual(
                    counts[k + "_invalid"],
                    comparison["swift_validation"][preset][k]["invalid"],
                )
                self.assertEqual(sum(quality["hit_frequency"].values()), 36)
                self.assertEqual(
                    sum(int(key) * n for key, n in quality["hit_frequency"].items()),
                    quality["within_25px"],
                )
            for key in ("completed", "clean"):
                self.assertEqual(counts[key], comparison["workspace"][preset][key])
            self.assertEqual(
                counts["repeats"], comparison["workspace"][preset]["repeated_events"]
            )

    def test_network(self):
        x = read("network-timing")
        echo = x["paired_trials"]
        burst = x["delayed_response"]["combined"]
        self.assertEqual(echo["1000"]["n"], echo["6008"]["n"])
        self.assertEqual(echo["6008"]["n"], 2 * echo["6008"]["paired_groups"])
        self.assertEqual(burst["1000"]["n"], burst["6008"]["n"])
        for label in ("1000", "6008"):
            self.assertEqual(
                burst[label]["n"],
                sum(v[label]["n"] for v in x["delayed_response"]["trials"].values()),
            )

    def test_exploration(self):
        trials = read("experiments")
        self.assertEqual(len({t["profile"] for t in trials}), len(trials))
        for t in trials:
            self.assertEqual(
                t["decode_tps"]["all"],
                round(1e3 * t["tokens_after_first"] / t["ms_after_first"], 2),
            )
            self.assertEqual(t["counts"]["workspaces"], 8)
            self.assertEqual(t["counts"]["aim_sessions"], 2)
            self.assertEqual(t["counts"]["editors"], 3)
