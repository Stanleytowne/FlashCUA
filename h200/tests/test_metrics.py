"""CPU-only accounting checks for the serial engine and generated actions."""

import io
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from metrics import visible_counts, dist, accuracy, summarize_live
from client import read_status, plan
from unittest.mock import patch
from types import SimpleNamespace
from tempfile import TemporaryDirectory
from targets import centers, distance


class Counts(unittest.TestCase):
    def test_visible(self):
        samples = [
            dict(label="ril_0_01", tokens=[8, 12, 12620, 39], chunks=[[0.2, 1], [0.24, 3]]),
            dict(label="text", tokens=[4, 2, 12620, 248046], chunks=[[0.3, 2], [0.32, 2]]),
            dict(label="text", tokens=[7, 248046], chunks=[[0.01, 2]]),
        ]
        self.assertEqual(visible_counts(samples), dict(visible_tokens=3, visible_tps=50))
        self.assertIsNone(visible_counts(samples[-1:])["visible_tps"])

    def test_pooled_live(self):
        def row(t, d, n):
            return dict(
                label="aim_640_368",
                text="click!500,500»",
                first_ms=t,
                action_ms=t + d,
                server_first_ms=t - 4,
                server_ms=t - 4 + d,
                decode_ms=d,
                network_and_queue_ms=4,
                decode_tokens=n,
                accepted_tokens=n + 1,
            )

        info = summarize_live([row(10, 5, 5), row(30, 25, 10)])
        self.assertEqual(info["decode_tps"], 500)
        self.assertEqual(info["accepted_tps"], 566.67)
        self.assertEqual(info["at_least_500"], 1)
        self.assertEqual(info["within_8px"], 2)
        self.assertEqual(dist(range(20))["p95"], 18)

    def test_incomplete_click(self):
        rows = [
            dict(label="aim_6_6", text=t)
            for t in ("click!5,8»", "noop!»", "click!4,2", "click!1050,3»")
        ]
        a = accuracy(rows, True)
        self.assertEqual(a["valid_clicks"], 1)
        self.assertEqual(a["within_8px"], 1)

    def test_synthetic(self):
        self.assertIsNone(distance("noop!»", (13, 52)))
        self.assertIsNone(distance("click!1280,50»", (13, 52)))
        self.assertEqual(distance("click!1279,735»", (1279, 735)), 0)
        a, b = centers(991), centers(991)
        self.assertEqual([next(a) for _ in range(60)], [next(b) for _ in range(60)])

    def test_sweep_order(self):
        a = SimpleNamespace(mode="sweep", sessions=1, size="1280x736", seed=9)
        with TemporaryDirectory() as work, patch("client.prepare"):
            runs = plan(a, Path(work))
            self.assertEqual(len(runs), 9)
            self.assertEqual(
                [(t.mode, i) for t, i, _ in runs],
                [("replay", 1)] * 4 + [("targets", 1)] * 4 + [("replay", 2)],
            )
            sizes = [t.size for t, _, _ in runs]
            self.assertEqual(sizes[:4], list(reversed(sizes[4:8])))
            self.assertEqual(sizes[0], sizes[-1])

    def test_control_disconnect(self):
        with self.assertRaises(ConnectionError):
            read_status(io.BytesIO())
        with self.assertRaises(RuntimeError):
            read_status(io.BytesIO(b'{"ready":false,"exit":1,"log":"x.log"}\n'))
        self.assertTrue(read_status(io.BytesIO(b'{"ready":true}\n'))["ready"])


if __name__ == "__main__":
    unittest.main()
