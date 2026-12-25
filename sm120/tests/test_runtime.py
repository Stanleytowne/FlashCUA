"""CPU checks for the single-device backend, including the SSH permission boundary."""

import asyncio
import io
from contextlib import contextmanager
import json
import os
from pathlib import Path
import sys
import socket
import subprocess
from types import SimpleNamespace
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "sm120"), str(ROOT / "h200")]
from app_gate import main as dispatch  # noqa: E402
from live_sm120 import engine_args, serve  # noqa: E402
from pro_bridge import Channel, data_channel  # noqa: E402
from desktop_link import Channel as BaseChannel, PULSE  # noqa: E402
from downlink import ProChannel  # noqa: E402
from transport import receive, send  # noqa: E402


class Link(unittest.TestCase):
    def test_downlink_window(self):
        r, w = socket.socketpair()
        local, peer = socket.socketpair()
        pipe = io.BytesIO()
        with (
            r,
            w,
            local,
            peer,
            patch("downlink.time.monotonic", return_value=1.0) as now,
        ):
            channel = ProChannel(r, pipe, Path("/example"))
            channel.client, channel.number = local, 88
            channel.dispatch(PULSE, b"usec" + (3008).to_bytes(2, "big"))
            self.assertEqual(channel.pulse_interval(), 0.001)
            self.assertEqual(channel.active_until, 0)
            channel.dispatch(88, b"request")
            self.assertEqual(peer.recv(7), b"request")
            self.assertEqual(channel.active_until, 1.6)
            peer.sendall(b"reply")
            channel.wait()
            self.assertEqual(channel.pulse_interval(), 0.000125)
            self.assertAlmostEqual(channel.pulse_at, 1.000125)
            self.assertEqual(receive(io.BytesIO(pipe.getvalue())), (88, b"reply"))
            now.return_value = 1.009
            self.assertEqual(channel.pulse_interval(), 0.001)
            self.assertEqual(channel.active_until, 1.6)
            peer.sendall(b"second")
            channel.wait()
            self.assertEqual(channel.pulse_interval(), 0.000125)
            channel.drop()
            self.assertEqual(channel.fast_until, 0)
            self.assertEqual(channel.active_until, 0)

    def test_invalid_interval(self):
        chan = ProChannel(None, None, Path("/example"))
        for mode in (b"pace\x19", b"usec\x00\x00", b"usec\xff\xff"):
            with self.assertRaises(ValueError):
                chan.dispatch(PULSE, mode)

    def test_retry_only_before_greeting(self):
        attempts = []

        @contextmanager
        def open_data(command):
            self.assertEqual(command, "data fixture")
            attempts.append(io.BytesIO())
            read, write = os.pipe()
            with os.fdopen(write, "wb") as outgoing:
                if len(attempts) == 2:
                    send(outgoing, 0, b"")
            with os.fdopen(read, "rb") as incoming:
                yield attempts[-1], incoming

        with patch("pro_bridge.connection", open_data), self.assertRaises(EOFError):
            with data_channel("fixture") as channel:
                self.assertTrue(channel.greeted)
                self.assertEqual(len(attempts), 2)
                channel.read()
        self.assertEqual([f.getvalue() for f in attempts], [b"", b""])

    def test_retry_limit(self):
        @contextmanager
        def closed(command):
            read, write = os.pipe()
            os.close(write)
            with os.fdopen(read, "rb") as incoming:
                yield io.BytesIO(), incoming

        with patch("pro_bridge.connection", side_effect=closed) as connect:
            with self.assertRaises(EOFError), data_channel("fixture"):
                self.fail("missing greeting accepted")
            self.assertEqual(connect.call_count, 2)

    def test_upstream_activity(self):
        w = io.BytesIO()
        source, remote = socket.socketpair()
        sender, client = socket.socketpair()
        with source, remote, sender, client, patch.dict(os.environ, FC_UP_MS="2"):
            local = Channel(source, w)
            local.dispatch(0, b"")
            local.attach(client)
            self.assertEqual(local.active_until, 0)
            self.assertEqual(local.pulse_interval(), 0.002)
            sender.sendall(b"abc")
            local.wait()
            self.assertGreater(local.active_until, local.pulse_at)
            local.pulse_at = 0
            local.wait()
            local.drop()
            data = io.BytesIO(w.getvalue())
            self.assertEqual(receive(data), (0, b"\x00\x00\x00\x01"))
            self.assertEqual(receive(data), (1, b"abc"))
            self.assertEqual(receive(data), (PULSE, b""))

    def test_cadence_bound(self):
        with patch.dict(os.environ, clear=True):
            self.assertEqual(Channel(None, None).pulse_interval(), 0.008)
        with self.assertRaises(ValueError):
            BaseChannel(None, None, upstream_ms=-3)
        with self.assertRaises(ValueError):
            BaseChannel(None, None, Path("server"), upstream_ms=2)
        self.assertEqual(BaseChannel(None, None).upstream, 0)


class Worker(unittest.TestCase):
    def test_private_preset(self):
        # Check what the signed client's SSH gate actually selects rather
        # than relying on our optional benchmark overrides.
        script = ROOT / "sm120/options.sh"
        env = dict(
            PATH=os.environ["PATH"],
            FC_MEASURE="0",
            FC_DESKTOP="1",
            FC_DFLASH="1",
            FC_STEPS="1",
            FC_DRAFT_W4="1",
            FC_DRAFT_NVFP4="1",
            FC_FUSED_ROUTE="9",
            FC_GDN_CUDA="1",
            FC_NO_PDL="1",
            FC_DECODE_CHECK="1",
            VLLM_GREEDY_VERIFY="1",
            FC_VERIFY_STATS="1",
        )
        raw = subprocess.check_output(
            ["bash", "-c", 'set -eu; source "$1"; env', "check", str(script)],
            env=env,
            text=True,
        )
        actual = dict(x.split("=", 1) for x in raw.splitlines() if "=" in x)
        for name in (
            "FC_DFLASH",
            "FC_STEPS",
            "FC_DRAFT_W4",
            "FC_DRAFT_NVFP4",
            "FC_NO_PDL",
            "FC_DECODE_CHECK",
            "FC_VERIFY_STATS",
        ):
            self.assertNotIn(name, actual)
        for name in ("VLLM_GREEDY_VERIFY", "VLLM_DRAFT_VOCAB", "FC_GREEDY"):
            self.assertEqual(actual[name], "0")
        self.assertEqual(actual["FC_MTP"], "5")
        self.assertEqual(actual["FC_DRAFT_W8"], "1")
        wave21 = {
            "NV_MODE": "545",
            "BF_SHARED": "3",
            "CLUSTER": "14",
            "MIX8": "3",
            "MIX8_FINAL": "1",
            "COMPACT_SPLIT": "1",
            "MTP_FC": "w8",
            "MTP_LINEAR": "w8",
            "PROPOSAL": "32",
            "PROPOSAL_EN": "1024",
            "PROPOSAL_ZH": "1024",
            "PROPOSAL_RERANK": "w8",
            "HEAD": "fp4r",
            "HEAD_MODE": "2",
            "HEAD_ROWS": "512",
            "FAST_VERIFY": "1",
            "WARP_DECODE": "1",
            "HEVC_THREADS": "4",
            "DEFER_DRAIN": "1",
            "GDN_CUDA": "0",
            "FUSED_ROUTE": "0",
        }
        for flag, value in wave21.items():
            self.assertEqual(actual["FC_" + flag], value, flag)
        with patch.dict(os.environ, actual, clear=True):
            cfg = SimpleNamespace(mtp=5, kv8=False, no_prefix=False, size="1280x736")
            argv = engine_args(Path("/demo"), cfg)
        spec = json.loads(argv[argv.index("--speculative-config") + 1])
        self.assertEqual(spec["method"], "mtp")
        self.assertEqual(spec["draft_sample_method"], "probabilistic")
        self.assertEqual(spec["rejection_sample_method"], "block")
        self.assertFalse(spec["use_local_argmax_reduction"])

    def test_wave21_only_for_desktop(self):
        for desktop, measure in (("0", "0"), ("0", "1"), ("1", "1")):
            with self.subTest(desktop=desktop, measure=measure):
                subprocess.run(
                    [
                        "bash",
                        "-eu",
                        "-c",
                        'source "$1"; test "$FC_HEAD" = s4r; test "$FC_GDN_CUDA" = 1; '
                        'test -z "${FC_NV_MODE:-}"',
                        "check",
                        str(ROOT / "sm120/options.sh"),
                    ],
                    env=dict(
                        PATH=os.environ["PATH"],
                        FC_DESKTOP=desktop,
                        FC_MEASURE=measure,
                        FC_HEAD="s4r",
                        FC_GDN_CUDA="1",
                    ),
                    check=True,
                )

    def test_managed_stop(self):
        async def cancelled_by_supervisor(args):
            asyncio.current_task().cancel()
            await asyncio.sleep(0)

        with patch("live_sm120.live.run", cancelled_by_supervisor):
            asyncio.run(serve(None))

        async def lost_child(args):
            raise asyncio.CancelledError()

        with (
            patch("live_sm120.live.run", lost_child),
            self.assertRaises(asyncio.CancelledError),
        ):
            asyncio.run(serve(None))

    def test_parallel_only_on_benchmark(self):
        cfg = SimpleNamespace(mtp=7, kv8=False, no_prefix=False, size="1280x736")
        with (
            patch.dict(
                os.environ,
                FC_DRAFT_TEMP="0.85",
                FC_BLOCK="1",
                FC_DFLASH="1",
                FC_MEASURE="0",
            ),
            self.assertRaisesRegex(ValueError, "offline measurements"),
        ):
            engine_args(Path("/demo"), cfg)
        with (
            patch.dict(
                os.environ,
                FC_DRAFT_TEMP="0.85",
                FC_BLOCK="1",
                FC_DFLASH="1",
                FC_MEASURE="1",
            ),
            patch.object(
                Path,
                "read_text",
                return_value="c5a9152602aa9af9165e518f1df3aa09688217fe",
            ),
        ):
            argv = engine_args(Path("/demo"), cfg)
        spec = json.loads(argv[argv.index("--speculative-config") + 1])
        self.assertEqual(spec["method"], "dflash")
        self.assertEqual(spec["draft_sample_method"], "probabilistic")
        self.assertEqual(spec["rejection_sample_method"], "block")
        self.assertEqual(spec["draft_temperature_scale"], 0.85)
        self.assertNotIn("--prefix-match-unit", argv)

    def test_native_kv_paging(self):
        cfg = SimpleNamespace(mtp=5, kv8=False, no_prefix=False, size="1280x736")
        with patch.dict(os.environ, FC_DRAFT_TEMP="0.75", clear=True):
            ref = engine_args(Path("/demo"), cfg)
            with patch.dict(os.environ, FC_KV_PAGE="1600"):
                page = engine_args(Path("/demo"), cfg)
                self.assertEqual(page, ref + ["--block-size", "1600"])
            with patch.dict(os.environ, FC_KV_JUNCTION="1"):
                junc = engine_args(Path("/demo"), cfg)
                self.assertEqual(
                    junc, ref + ["--enable-mamba-shared-prefix-checkpoint"]
                )
            with (
                patch.dict(os.environ, FC_KV_PAGE="1089"),
                self.assertRaises(ValueError),
            ):
                engine_args(Path("/demo"), cfg)
            cfg.no_prefix = True
            with (
                patch.dict(os.environ, FC_KV_PAGE="1600"),
                self.assertRaises(ValueError),
            ):
                engine_args(Path("/demo"), cfg)

    def test_reject(self):
        for command in [
            "",
            "bash",
            "flashcua probe anything",
            "flashcua data /tmp/abc",
            "flashcua data fc-0123456789abcdef.sock",
            "flashcua run fc-0123456789abcdef 1280x736;true",
            "flashcua run fc-0123456789abcdef 1280x736\n",
            "flashcua run fc-0123456789abcdef 896x640",
            "flashcua run fc-0123456789abcdeF 1280x736",
        ]:
            with (
                self.subTest(command),
                patch("os.umask"),
                patch("os.chdir"),
                patch.dict(os.environ),
                patch.object(sys, "path", list(sys.path)),
            ):
                with self.assertRaises(SystemExit):
                    dispatch(command)

    def test_allowed(self):
        with (
            patch("os.umask"),
            patch("os.chdir"),
            patch.dict(os.environ),
            patch.object(sys, "path", list(sys.path)),
            patch("managed.main") as start,
        ):
            dispatch("flashcua run fc-0123456789abcdef 1280x736")
            start.assert_called_once()
            self.assertEqual(start.call_args.kwargs, {"runtime": "sm120"})
            a = start.call_args.args[0]
            self.assertEqual(
                (a.desktop, a.measure, a.profile, a.sessions, a.size),
                (True, False, "native", 1, "1280x736"),
            )

    def test_options(self):
        cfg = SimpleNamespace(mtp=5, kv8=False, no_prefix=False, size="1280x736")
        with patch.dict(
            os.environ,
            {"FC_DRAFT_TEMP": "0.75", "FC_MOE_BACKEND": "cutlass"},
            clear=True,
        ):
            argv = engine_args(Path("/demo"), cfg)

        def value(flag):
            return argv[argv.index("--" + flag) + 1]

        spec = json.loads(value("speculative-config"))
        self.assertEqual(value("model"), "/demo/serving-new")
        self.assertEqual(value("tensor-parallel-size"), "1")
        self.assertEqual(value("max-num-seqs"), "1")
        self.assertEqual(value("moe-backend"), "cutlass")
        self.assertEqual(value("load-format"), "safetensors")
        self.assertEqual(spec["num_speculative_tokens"], 5)
        self.assertEqual(spec["draft_sample_method"], "probabilistic")
        self.assertEqual(spec["rejection_sample_method"], "standard")
        self.assertFalse(spec["use_local_argmax_reduction"])
        self.assertNotIn("--trust-remote-code", argv)

        with patch.dict(os.environ, FC_DRAFT_TEMP="0.75", FC_BLOCK="1"):
            argv = engine_args(Path("/demo"), cfg)
        self.assertEqual(
            json.loads(value("speculative-config")),
            dict(spec, rejection_sample_method="block"),
        )

    def test_pins(self):
        d = json.loads((ROOT / "sm120/weights.json").read_text())
        self.assertEqual(d["id"], "RadixArk/Qwen4-35B-A3B-NVFP4")
        self.assertEqual(d["sha"], "b5e5f103d0413640b83981af5b9cb932fd0e6d53")
        files = [f for f in d["siblings"] if f["rfilename"].endswith(".safetensors")]
        self.assertEqual(len(files), 11)
        self.assertEqual(len({f["lfs"]["sha256"] for f in files}), 11)
        self.assertFalse(any(f["rfilename"].endswith(".py") for f in d["siblings"]))


if __name__ == "__main__":
    unittest.main()
