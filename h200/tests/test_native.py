"""Protect the upstream Qwen4 policy from infrastructure benchmark overrides."""

import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "h200"))
from live_h200 import engine_args, session_options  # noqa: E402
from native_report import rate  # noqa: E402
from managed import live_profile  # noqa: E402


class NativeAgent(unittest.TestCase):
    def test_upstream(self):
        # Original sources at 98aa3f468634443458114c77ca95f7e33ae1edc1.
        expected = {
            "live/session.py": "5c8aae360d4d14b412592f0231a84f43cbb181d7564c48eaa5d1597e0680e28e",
            "live/prompt.txt": "efb33c3497a6d2ff5ed2fc3f63a58b9a8471a5524d2df3192a5651afef2c6f62",
            "live/mac/Sources/Live/Session.swift": "451a49563558a63cf1f5c9cc2d570046517926789b7a639b6ecac243dd9790ed",
            "live/mac/Sources/Live/Ril.swift": "e847504190a38849c6102bbf3dfe9e6b31bab6411ec90c72b8c49a0b14516e14",
        }
        for file, h in expected.items():
            self.assertEqual(
                hashlib.sha256((ROOT / file).read_bytes()).hexdigest(), h, file
            )

    def test_agent_defaults(self):
        for desktop in ("0", "1"):
            for drafts in (0, 3, 5):
                with patch.dict(os.environ, FC_DESKTOP=desktop):
                    args = SimpleNamespace(
                        size="1280x736", no_prefix=False, mtp=drafts, kv8=False
                    )
                    self.assertEqual(
                        session_options(args), {"sizes": [[1280, 736]], "dump": False}
                    )
                    flags = engine_args(ROOT, args)
                    self.assertEqual(
                        flags[flags.index("--max-model-len") + 1], "131072"
                    )
                    self.assertEqual(flags[flags.index("--max-num-seqs") + 1], "1")
                    self.assertEqual("--speculative-config" in flags, bool(drafts))
                    if drafts:
                        spec = json.loads(
                            flags[flags.index("--speculative-config") + 1]
                        )
                        self.assertEqual(spec["num_speculative_tokens"], drafts)
                        self.assertEqual(spec["method"], "mtp")
                    self.assertNotIn("--kv-cache-dtype", flags)

    def test_probability_drafts_do_not_change_target(self):
        for n in (4, 5):
            args = SimpleNamespace(size="1280x736", no_prefix=False, mtp=n, kv8=False)
            with patch.dict(os.environ, clear=True):
                baseline = engine_args(ROOT, args)
                os.environ["FC_DRAFT_TEMP"] = "0.75"
                prob = engine_args(ROOT, args)
                self.assertEqual(prob[:-1], baseline[:-1])
                self.assertEqual(prob[-2], "--speculative-config")
                self.assertEqual(prob[prob.index("--dtype") + 1], "bfloat16")
                spec = json.loads(baseline[-1])
                spec.update(
                    draft_sample_method="probabilistic",
                    draft_temperature_scale=0.75,
                    use_local_argmax_reduction=False,
                    rejection_sample_method="standard",
                )
                self.assertEqual(json.loads(prob[-1]), spec)
                self.assertEqual(
                    session_options(args), {"sizes": [[1280, 736]], "dump": False}
                )
                for flag in (
                    "FC_W4",
                    "FC_S8",
                    "FC_GREEDY",
                    "VLLM_GREEDY_VERIFY",
                    "VLLM_DRAFT_VOCAB",
                    "FC_DRAFT_ROWS",
                ):
                    with (
                        patch.dict(os.environ, {flag: "1"}),
                        self.assertRaises(ValueError),
                    ):
                        engine_args(ROOT, args)

    def test_live_presets(self):
        # Execute the real shell profiles with a stub for the GPU launcher.
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            here = root / "src/h200"
            here.mkdir(parents=True)
            (root / "serving-new").mkdir()
            for name in ("env/bin/python", "bin/libfcssh.so"):
                path = root / name
                path.parent.mkdir(parents=True)
                path.write_text("stub")
                path.chmod(0o700)
            for script in ("profile.sh", "live.sh"):
                shutil.copy(ROOT / "h200" / script, here)
            stub = here / "gpu6.sh"
            stub.write_text(
                "#!/bin/bash\nset -eu\n"
                'echo "$FC_GREEDY $VLLM_GREEDY_VERIFY $VLLM_DRAFT_VOCAB $FC_VIDEO_FAST $FC_RERANK $FC_W4 $FC_S8 $4 ${FC_DRAFT_TEMP-0}"\n'
                'test -z "${FC_DRAFT_ROWS-}${FC_PREDICT-}"\n'
            )
            stub.chmod(0o700)
            for profile, n in (
                ("bf16", 0),
                ("mtp", 3),
                ("mtp5", 5),
                ("balanced", 3),
                ("mtp4p", 4),
                ("mtp5p", 5),
            ):
                out = subprocess.check_output(
                    ["bash", here / "profile.sh", "live", profile, "test"],
                    text=True,
                    env={
                        **os.environ,
                        "FC_GREEDY": "1",
                        "FC_DRAFT_ROWS": "1:100",
                        "FC_PREDICT": "1",
                        "FC_W4": "1",
                        "FC_S8": "1",
                        "FC_DRAFT_TEMP": "2",
                    },
                )
                quant = int(profile == "balanced")
                prob = int(profile in ("mtp4p", "mtp5p"))
                self.assertEqual(
                    out.strip(),
                    f"0 0 0 {prob} 0 {quant} {quant} {n} {0.75 if prob else 0}",
                )

    def test_rate(self):
        totals = rate([[5, 1, 10], [9, 3, 40], [1, 1, 0]])
        self.assertEqual(totals["tps"], 200)
        self.assertEqual(totals["tokens_after_first"], 10)

    def test_desktop_profile(self):
        native = live_profile("native", True, False)
        self.assertEqual(native, "mtp5p")
        for old in ("fast", "balanced"):
            self.assertEqual(live_profile(old, True, False), native)
            self.assertEqual(live_profile(old, True, True), old)

    def test_combined_counts(self):
        results = json.loads((ROOT / "h200/results/probability-agent.json").read_text())
        groups = {}
        for run in results["runs"].values():
            samples = run["timings"]
            self.assertEqual(len(samples["fresh"]), 36)
            self.assertEqual(len(samples["replay"]), 36)
            rows = [r for turns in samples.values() for r in turns]
            self.assertTrue(all(0 < first <= n and ms >= 0 for n, first, ms in rows))
            self.assertEqual(rate(rows), run["all_decode"])
            groups.setdefault(run["config"]["profile"], []).extend(rows)
        self.assertEqual(
            {k: rate(v) for k, v in groups.items()}, results["pooled_by_profile"]
        )

    def test_published_counts(self):
        results = ROOT / "h200/results/native-agent.json"
        for label, run in json.loads(results.read_text())["runs"].items():
            with self.subTest(label=label):
                samples = run["timings"]
                self.assertEqual(len(samples["fresh"]), 36)
                self.assertEqual(len(samples["replay"]), 36)
                self.assertEqual(
                    len(samples["aim"]) + len(samples["aim2"]), run["aim"]["attempts"]
                )
                rows = [row for group in samples.values() for row in group]
                for n, first, ms in rows:
                    self.assertTrue(0 < first <= n)
                    self.assertGreaterEqual(ms, 0)
                emitted = sum(n - first for n, first, _ in rows)
                seconds = sum(ms for _, _, ms in rows) / 1000
                self.assertEqual(run["all_decode"]["tps"], round(emitted / seconds, 2))
                self.assertEqual(run["all_decode"]["turns"], len(rows))
                self.assertEqual(
                    run["aim_decode"], rate(samples["aim"] + samples["aim2"])
                )


if __name__ == "__main__":
    unittest.main()
