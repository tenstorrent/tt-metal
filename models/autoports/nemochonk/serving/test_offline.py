# SPDX-License-Identifier: Apache-2.0
"""Check cold adapter replay plans without importing any device code."""

import tempfile
import unittest
from pathlib import Path

from . import launch, offline


class Offline(unittest.TestCase):
    def test_million(self):
        settings, args = offline.resolve(
            "prompt --users 1 --context 1048576 --chunk 4096 --prefill-4096 --shared-w1 2 "
            "--protect-shared --dual --shadow-v --page-order xor --bf16-million --striped-tail "
            "-- data --lengths 1048576 --parts".split()
        )
        self.assertEqual(args[:4], ["tt.dsa.prefill.trial", "--early-stream", "--striped-tail", "tt.bench_prompt"])
        self.assertEqual(args[args.index("--capacity") + 1], "1")
        self.assertEqual(args[args.index("--trace-bytes") + 1], "96000000")
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "params.json").touch()
            (path / "tekken.json").touch()
            settings.path = path
            view = path / "view"
            view.mkdir()
            env, _ = launch.command(settings, view)
        self.assertEqual(env["NEMO_PAGE_ORDER"], "xor")
        for name in ("DUAL", "SHADOW_V", "PROTECT_SHARED", "BF16_MILLION"):
            self.assertEqual(env[f"NEMO_{name}"], "1")
        self.assertEqual(env["NEMO_BFP8_W1"], "2")
        self.assertEqual(env["NEMO_KV_TOKENS"], "1048576")
        self.assertEqual(env["NEMO_PREFILL_CHUNK"], "4096")

    def test_cold(self):
        for mode, entry in (
            ("prompt", "tt.bench_prompt"),
            ("routes", "serving.routes"),
            ("accuracy", "serving.accuracy"),
        ):
            settings, args = offline.resolve([mode, "--users", "16", "--context", "32896", "--", "data"])
            self.assertEqual(args[0], entry)
            self.assertEqual(args[args.index("--trace-bytes") + 1], str(settings.trace_bytes))
            self.assertEqual(args[args.index("--kv-tokens") + 1], str(settings.kv_tokens))
            self.assertEqual(args[args.index("--chunk") + 1], str(settings.chunk))

    def test_decode(self):
        opt, args = offline.resolve(
            "decode --users 16 --context 32896 --shared-w1 2 --dual --protect-shared --shadow-v "
            "-- data --contexts 4096 32768 --prefetch-keys 8".split()
        )
        self.assertEqual(args[:6], ["tt.bench", "data", "--contexts", "4096", "32768", "--prefetch-keys"])
        self.assertIn("--server-weights", args)
        self.assertEqual(args[args.index("--batch") + 1], "16")
        self.assertEqual(args[args.index("--trace-bytes") + 1], str(opt.trace_bytes))
        self.assertNotIn("--kv-tokens", args)
        self.assertNotIn("--chunk", args)
        self.assertEqual(launch.weight_environment(opt)["NEMO_BFP8_W1"], "2")
        with self.assertRaisesRegex(ValueError, "physical batch"):
            offline.resolve("decode --users 3 -- data".split())

    def test_no_overrides(self):
        for argument in offline.RESERVED:
            with self.assertRaises(ValueError):
                offline.resolve(["prompt", "--", "data", argument + "=0"])
        with self.assertRaises(ValueError):
            offline.resolve(["routes", "--striped-tail", "--", "data"])
