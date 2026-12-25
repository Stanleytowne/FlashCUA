"""Independently recompute the published rates from the saved request timings."""

import json
from pathlib import Path
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from metrics import summarize_live


def load(stem):
    return json.loads((ROOT / "results" / (stem + ".json")).read_text())


class Results(unittest.TestCase):
    def test_serial(self):
        data = load("decode-timings")
        reported = load("benchmarks")
        for name, rows in data["runs"].items():
            m = reported[name]["metrics"]
            self.assertFalse(reported[name]["settings"]["dummy"])
            grouped = {k: [] for k in m}
            for row in rows:
                label, _, _, count, seconds, accepted, steps = row
                self.assertTrue(0 <= count <= accepted)
                self.assertTrue(0 <= steps <= accepted)
                self.assertGreaterEqual(seconds, 0)
                group = label.partition("_")[0]
                grouped[group if group in m else "free"].append((count, seconds, accepted, steps))
            for group, samples in grouped.items():
                with self.subTest(run=name, group=group):
                    ref = m[group]
                    self.assertEqual(len(samples), ref["requests"])
                    ns, ds, accepted, steps = map(sum, zip(*samples))
                    self.assertEqual(ns, ref["visible_tokens"])
                    self.assertEqual(accepted, ref["tokens_after_first"])
                    self.assertAlmostEqual(ds, ref["seconds_after_first"], delta=1e-6)
                    self.assertAlmostEqual(ns / ds, ref["visible_tps"], delta=0.0051)
                    self.assertAlmostEqual(accepted / steps, ref["accepted_per_step"], delta=0.000051)
                    self.assertEqual(
                        sum(d > 0 and n >= 500 * d for n, d, *_ in samples),
                        ref["at_least_500"],
                    )

    def test_end_to_end(self):
        for stem in ("live-balanced", "targets-bf16", "targets-balanced", "sweep"):
            with self.subTest(report=stem):
                report = load(stem)
                runs = report["runs"]
                if isinstance(runs, dict):
                    runs = list(runs.values())
                for run in runs:
                    for k, v in summarize_live(run["rows"]).items():
                        self.assertEqual(v, run["summary"][k], k)
                if "overall" in report:
                    rows = [r for run in runs for r in run["rows"]]
                    for k, v in summarize_live(rows).items():
                        self.assertEqual(v, report["overall"][k], k)
                else:
                    self.assertEqual(len(runs), 9)
                    self.assertEqual(runs[0]["size"], runs[-1]["size"])

    def test_paired_targets(self):
        bf, opt = (load("targets-" + mode) for mode in ("bf16", "balanced"))

        def locations(report):
            return [
                (r["seed"], r["size"], p["target_no"], p["label"])
                for r in report["runs"].values()
                for p in r["rows"]
                if p["attempt"] == 1
            ]

        self.assertEqual(len(locations(bf)), 90)
        self.assertEqual(locations(bf), locations(opt))
        for report in (bf, opt):
            hits = sum(row["hit"] for run in report["runs"].values() for row in run["rows"])
            self.assertEqual(hits, report["overall"]["hits"])


if __name__ == "__main__":
    unittest.main()
