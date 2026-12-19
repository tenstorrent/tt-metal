# SPDX-License-Identifier: Apache-2.0
"""Exercise bounded admission without importing the live scheduler."""

import asyncio
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from enum import Enum, auto
from importlib.util import module_from_spec, spec_from_file_location
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

from . import launch
from .burst import BurstWindow, PendingReplies, counter


def request(length=128, computed=0, preemptions=0, state="WAITING"):
    return SimpleNamespace(
        num_prompt_tokens=length,
        num_computed_tokens=computed,
        num_preemptions=preemptions,
        status=SimpleNamespace(name=state),
    )


class Mode(Enum):
    DEFAULT = auto()
    DECODE_ONLY = auto()
    PREFILL_ONLY = auto()


class Base:
    def __init__(self):
        self.running = []
        self.kv_holding_waiting = []
        self.finished_req_ids = set()
        self._forced_mode = Mode.DEFAULT
        self._deferred_prefill = None
        self._unreleased_step = None
        self.waiting = [request()]

    def set_forced_mode(self, mode):
        self._forced_mode = mode

    def schedule(self, throttle):
        return self._forced_mode, throttle


class BurstTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.root = Path(directory.name)
        self.hint = self.root / "hint"
        self.hint.write_bytes(bytes(1))
        env = patch.dict(os.environ, NEMO_PACK_PREFILL="16", NEMO_BURST_HINT=str(self.hint), NEMO_COALESCE_MS="5")
        env.start()
        self.addCleanup(env.stop)

    def test_window(self):
        burst = BurstWindow(16, 5)
        for count in (0, 1):
            self.assertFalse(burst.hold(0, [request()], count))
        self.assertTrue(burst.hold(1, [request()], 2))
        self.assertTrue(burst.hold(5000000, [request(5)] * 15, 15))
        self.assertFalse(burst.hold(5000001, [request()] * 15, 19))
        self.assertTrue(burst.hold(6000000, [request()] * 2, 0))
        self.assertFalse(burst.hold(6001000, [request()] * 16, 16))
        self.assertIsNone(burst.deadline)
        for req in (request(4), request(129), request(computed=1), request(preemptions=1), request(state="PREEMPTED")):
            self.assertFalse(burst.hold(7000000, [request(), req], 2))

    def test_counter(self):
        async def simulate():
            with counter() as hint:

                async def send(message):
                    self.assertEqual(hint[0], 2 if message["type"] == "http.response.start" else 1)

                async def app(scope, receive, forward):
                    if scope.get("path") == "/health":
                        self.assertEqual(hint[0], 1)
                    elif receive is None:
                        self.assertEqual(hint[0], 1)
                        with self.assertRaises(asyncio.CancelledError):
                            await handler(scope, "abort", send)
                        self.assertEqual(hint[0], 1)
                        await handler(dict(scope, path="/health"), None, send)
                        await handler(dict(scope, path="/v1/chat/completions"), "reply", send)
                        self.assertEqual(hint[0], 1)
                    elif receive == "abort":
                        self.assertEqual(hint[0], 2)
                        raise asyncio.CancelledError
                    else:
                        await forward(dict(type="http.response.start"))
                        await forward(dict(type="http.response.body"))
                        await forward(dict(type="http.response.body"))

                handler = PendingReplies(app)
                with handler.hint:
                    await handler(dict(type="http", method="POST", path="/v1/completions"), None, send)
                    self.assertEqual(hint[0], 0)

        asyncio.run(simulate())

    def test_scheduler(self):
        fake = SimpleNamespace(TTScheduler=Base, TTSchedulingMode=Mode)
        spec = spec_from_file_location(__package__ + "._probe", Path(__file__).with_name("burst_scheduler.py"))
        module = module_from_spec(spec)
        with patch.dict(sys.modules, {"vllm_tt_plugin.scheduler": fake}):
            spec.loader.exec_module(module)
        scheduler = module.BurstScheduler()
        with scheduler.hint, counter(writable=True) as hint:
            hint[0] = 1
            self.assertEqual(scheduler.schedule(), (Mode.DEFAULT, False))
            hint[0] = 2
            self.assertEqual(scheduler.schedule(True), (Mode.DECODE_ONLY, True))
            self.assertEqual(scheduler._forced_mode, Mode.DEFAULT)
            for field in ("running", "kv_holding_waiting", "finished_req_ids", "_unreleased_step", "_deferred_prefill"):
                with patch.object(scheduler, field, [request()]):
                    self.assertEqual(scheduler.schedule(), (Mode.DEFAULT, False))
            with patch.object(scheduler, "_forced_mode", Mode.PREFILL_ONLY):
                self.assertEqual(scheduler.schedule(), (Mode.PREFILL_ONLY, False))
            with patch.object(Base, "schedule", side_effect=ValueError), self.assertRaises(ValueError):
                scheduler.schedule()
            self.assertEqual(scheduler._forced_mode, Mode.DEFAULT)

    def test_finish_limit(self):
        from .burst import finish_limit

        pref = SimpleNamespace(is_prefill_chunk=True, num_prompt_tokens=32768, num_computed_tokens=4096)
        dec = SimpleNamespace(is_prefill_chunk=False, max_tokens=128, num_output_tokens=30, num_output_placeholders=2)
        self.assertEqual(finish_limit([pref, dec], 16, 0), 96)
        self.assertEqual(finish_limit([dec, pref], 16, 1), 16)
        for running in ([], [pref], [pref, pref], [dec, dec], [pref, dec, dec]):
            self.assertEqual(finish_limit(running, 16, 0), 16)
        for consumed in (0, 8193, 16384, 20480, 32768):
            pref.num_computed_tokens = consumed
            expected = 96 if consumed == 8193 else 16
            self.assertEqual(finish_limit([pref, dec], 16, 0), expected)
        pref.num_computed_tokens = 8192
        for i in range(96):
            dec.num_output_tokens = 30 + i
            self.assertEqual(finish_limit([dec, pref], 16, i), 96)
        dec.num_output_tokens = 126
        self.assertEqual(finish_limit([dec, pref], 16, 96), 16)

    def test_cold_limit(self):
        from .burst import cold_limit

        dec = SimpleNamespace(
            is_prefill_chunk=False, num_preemptions=0, max_tokens=128, num_output_tokens=0, num_output_placeholders=1
        )
        prompts = [request(32768)]
        for i in range(127):
            dec.num_output_tokens = i
            self.assertEqual(cold_limit([dec], prompts, 16, i), 127)
        dec.num_output_tokens = 0
        for wait in (
            [],
            [request()],
            [request(28672)],
            [request(32768, computed=1)],
            [request(32768, preemptions=1)],
            [request(32768, state="PREEMPTED")],
        ):
            self.assertEqual(cold_limit([dec], wait, 16, 0), 16)
        for running in ([], [dec, dec]):
            self.assertEqual(cold_limit(running, prompts, 16, 0), 16)
        for k, v in dict(is_prefill_chunk=True, num_preemptions=1, num_output_tokens=127, max_tokens=130).items():
            with patch.object(dec, k, v):
                self.assertEqual(cold_limit([dec], prompts, 16, 0), 16)
        self.assertEqual(cold_limit([dec], prompts, 16, 1), 128)
        self.assertEqual(cold_limit([dec], prompts, 16, 2), 16)
        self.assertEqual(cold_limit([dec], prompts, 8, 0), 8)

    def test_cold_sweep(self):
        from . import spec_sweep

        flags = [
            "spec_sweep",
            str(self.root),
            "--dry-run",
            "--chunk",
            "4096",
            "--interleave",
            "1",
            "16",
            "--finish-burst",
            "--cold-finish",
        ]
        with patch.object(sys, "argv", flags), redirect_stdout(io.StringIO()) as output:
            spec_sweep.main()
        args = json.loads(output.getvalue())["flags"]
        self.assertTrue(launch.options(args).cold_finish)
        for argv in (
            args + ["--interleave", "1", "8"],
            args + ["--prefix-slots", "8"],
            [a for a in args if a != "--finish-burst"],
        ):
            with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
                launch.options(argv)

    def test_finish_extension(self):
        fake = SimpleNamespace(TTScheduler=Base, TTSchedulingMode=Mode)
        spec = spec_from_file_location(__package__ + "._probe", Path(__file__).with_name("burst_scheduler.py"))
        module = module_from_spec(spec)
        with patch.dict(sys.modules, {"vllm_tt_plugin.scheduler": fake}):
            spec.loader.exec_module(module)
        scheduler = module.FinishScheduler()
        policy = scheduler._decode_interleave = SimpleNamespace(_decode_steps=16, _decode_run=4)
        scheduler.running = [
            SimpleNamespace(is_prefill_chunk=True, num_prompt_tokens=16384, num_computed_tokens=4096),
            SimpleNamespace(is_prefill_chunk=False, max_tokens=100, num_output_tokens=58, num_output_placeholders=2),
        ]
        with scheduler.hint, patch.object(
            Base, "_schedule_default_mode", create=True, side_effect=lambda *a: policy._decode_steps
        ) as default:
            self.assertEqual(scheduler._schedule_default_mode(True, True), 44)
            self.assertEqual(policy._decode_steps, 16)
            self.assertEqual(scheduler._schedule_default_mode(False, True), 16)
            default.side_effect = RuntimeError
            with self.assertRaises(RuntimeError):
                scheduler._schedule_default_mode(True, True)
            self.assertEqual(policy._decode_steps, 16)

    def test_cohort_sweep(self):
        from . import spec_sweep

        flags = [
            "spec_sweep",
            str(self.root),
            "--dry-run",
            "--chunk",
            "4096",
            "--interleave",
            "1",
            "16",
            "--finish-burst",
            "--cohort-decode",
        ]
        with patch.object(sys, "argv", flags), redirect_stdout(io.StringIO()) as stream:
            spec_sweep.main()
        args = json.loads(stream.getvalue())["flags"]
        self.assertTrue(launch.options(args).cohort_decode)
        with self.assertRaises(SystemExit), redirect_stderr(io.StringIO()):
            launch.options([a for a in args if a != "--finish-burst"])

    def test_finish_sweep(self):
        from . import spec_sweep

        with patch.object(
            sys,
            "argv",
            ["spec_sweep", str(self.root), "--dry-run", "--chunk", "4096", "--interleave", "1", "16", "--finish-burst"],
        ), redirect_stdout(io.StringIO()) as handle:
            spec_sweep.main()
        options = launch.options(json.loads(handle.getvalue())["flags"])
        self.assertTrue(options.finish_burst)

    def test_defaults(self):
        for flags, ms in (
            ([], 8),
            (["--chunk", "2048"], 8),
            (["--chunk", "1792", "--pack-prefill", "16"], 0),
            (["--chunk", "4096", "--pack-prefill", "8"], 0),
            (["--users", "8"], 0),
            (["--users", "1"], 0),
            (["--standin"], 0),
            (["--device-penalties", "--pack-prefill", "16"], 0),
            (["--prefix-slots", "8"], 0),
            (["--coalesce-ms", "0"], 0),
            (["--coalesce-ms", "5"], 5),
        ):
            self.assertEqual(launch.options(flags).coalesce_ms, ms, flags)

    def test_spec_sweep(self):
        from . import spec_sweep

        for flags, ms in (
            ([], 8),
            (["--coalesce-ms", "0"], 0),
            (["--pack-prefill", "4"], 0),
            (["--profile", "million"], 0),
        ):
            with (
                patch.object(sys, "argv", ["spec_sweep", str(self.root), "--dry-run", *flags]),
                redirect_stdout(io.StringIO()) as handle,
            ):
                spec_sweep.main()
            result = json.loads(handle.getvalue())
            self.assertEqual(result["coalesce_ms"], ms)
            effective = result["flags"]
            self.assertEqual(effective.count("--coalesce-ms"), 1)
            self.assertEqual(launch.options(effective).coalesce_ms, ms)

    def test_packing_switches(self):
        from . import spec_sweep

        for name in ("params.json", "tekken.json"):
            (self.root / name).touch()
        for flags, expected in (
            ([], ("0", "0")),
            (["--pack-gdp", "--pack-mixed"], ("1", "1")),
            (["--no-pack-gdp", "--pack-mixed", "--pack-prefill", "4"], ("0", "1")),
            (["--pack-gdp", "--no-pack-mixed"], ("1", "0")),
            (["--pack-gdp", "--pack-prefill", "4"], ("1", "0")),
            (["--pack-gdp", "--pack-prefill", "8"], ("1", "0")),
        ):
            with (
                patch.object(sys, "argv", ["spec_sweep", str(self.root), "--dry-run", *flags]),
                redirect_stdout(io.StringIO()) as handle,
            ):
                spec_sweep.main()
            effective = json.loads(handle.getvalue())["flags"]
            settings = launch.options(["--path", str(self.root), *effective])
            directory = self.root / ("".join(expected) + str(settings.pack_prefill))
            directory.mkdir()
            env, _ = launch.command(settings, directory)
            self.assertEqual((env["NEMO_PACK_GDP"], env["NEMO_PACK_MIXED"]), expected)
        for bad in (["--pack-gdp", "--pack-prefill", "0"], ["--pack-mixed", "--pack-prefill", "0"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch.options(bad)

    def test_launch(self):
        for name in ("params.json", "tekken.json"):
            (self.root / name).touch()
        base = ["--path", str(self.root), "--users", "16", "--chunk", "4096", "--pack-prefill", "16", "--log-replies"]
        for ms in (0, 8):
            directory = self.root / str(ms)
            directory.mkdir()
            extra = [] if ms else ["--coalesce-ms", "0"]
            env, argv = launch.command(launch.options(base + extra), directory)
            self.assertEqual("--scheduler-cls" in argv, bool(ms))
            self.assertEqual(argv.count("--middleware"), 1 + bool(ms))
            self.assertEqual("NEMO_BURST_HINT" in env, bool(ms))
            if ms:
                self.assertEqual(Path(env["NEMO_BURST_HINT"]).read_bytes(), bytes(1))
                self.assertEqual(env["NEMO_COALESCE_MS"], str(ms))
        for extra in (
            ["--coalesce-ms", "21"],
            ["--coalesce-ms", "1", "--pack-prefill", "0"],
            ["--coalesce-ms", "1", "--chunk", "1024", "--no-prefill-4096"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch.options(base + extra)
