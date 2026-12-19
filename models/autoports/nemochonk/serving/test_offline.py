# SPDX-License-Identifier: Apache-2.0
"""Check cold adapter replay plans without importing any device code."""

import tempfile
import unittest
from pathlib import Path

from . import launch, offline


class Offline(unittest.TestCase):
    def test_prompt_precision(self):
        for mode in (None, "standard", "compute", "fp32", "fp32-direct"):
            args = ["--prompt-precision", mode] if mode else []
            opt, cmd = offline.resolve(["accuracy", *args, "--", "data"])
            self.assertEqual(launch.weight_environment(opt)["NEMO_PROMPT_PRECISION"], mode or "standard")
            self.assertNotIn("--prompt-precision", cmd)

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

    def test_long_scan_and_launch(self):
        from types import SimpleNamespace

        from ..tt import million_scan

        for mode in million_scan.MODES:
            args = ["--users", "1", "--context", "1048576", "--bf16-million", "--dual", "--million-scan", mode]
            opt, _ = offline.resolve(["prompt", *args, "--", "data"])
            self.assertEqual(launch.weight_environment(opt)["NEMO_MILLION_SCAN"], mode)
            with self.subTest(mode=mode):
                stage = SimpleNamespace(
                    long_shards=6,
                    early_stream=True,
                    multicast_after=32768,
                    pilot_carry=True,
                    pilot_tail=81920,
                    sample_threshold=4,
                    detach_at=3456,
                )
                million_scan.configure(stage, mode)
                self.assertTrue(stage.striped_tail)
                pool = mode in ("pooled_twin_adjacent", "resident_pool_adjacent")
                resident = mode in ("resident_twin_adjacent", "resident_pool_adjacent")
                for key in ("pilot_lanes", "pilot_pool"):
                    self.assertEqual(getattr(stage, key, False), pool)
                for key in ("resident_four", "twin_pack", "feed_ahead", "hit_path"):
                    self.assertEqual(getattr(stage, key, False), resident)
                if pool or resident:
                    mode = "fused_twin_adjacent"
                edges = {
                    "fused_twin_adjacent": "twin_rolling_adjacent",
                    "fused_buffered_adjacent": "buffered_rolling_adjacent",
                }
                self.assertEqual(getattr(stage, "rolling_edges", None), "both" if mode in edges else None)
                mode = edges.get(mode, mode)
                buffered = mode == "buffered_rolling_adjacent"
                self.assertEqual(getattr(stage, "relay_depth", 1), 3 if buffered else 1)
                self.assertEqual(getattr(stage, "idle_bins", False), buffered or resident)
                twin = buffered or mode == "twin_rolling_adjacent"
                self.assertEqual(getattr(stage, "twin_score", False), twin)
                self.assertEqual(getattr(stage, "short_packet", False), twin)
                if twin:
                    mode = "skew_rolling_adjacent"
                ordered = mode in ("ordered_adjacent", "ordered_rolling_adjacent")
                self.assertEqual(getattr(stage, "source_order", False), ordered)
                self.assertEqual(getattr(stage, "fused_window", False), ordered)
                if ordered:
                    mode = {
                        "ordered_adjacent": "skew_team_adjacent",
                        "ordered_rolling_adjacent": "skew_rolling_adjacent",
                    }[mode]
                rolling = mode in ("rolling_adjacent", "skew_rolling_adjacent")
                self.assertEqual(getattr(stage, "rolling_tail", 0), 16 if rolling else 0)
                if rolling:
                    # The underlying scan and all smaller buckets stay identical.
                    mode = "paired_adjacent" if mode == "rolling_adjacent" else "skew_team_adjacent"
                team = mode in ("team_adjacent", "sparse_team_adjacent", "skew_team_adjacent")
                extra = team or mode in ("paired", "pilot", "paired_adjacent", "pilot_adjacent")
                for field in ("team_refine", "rank_window"):
                    self.assertEqual(getattr(stage, field, False), team)
                self.assertEqual(
                    getattr(stage, "sparse_table", False), mode in ("sparse_team_adjacent", "skew_team_adjacent")
                )
                self.assertEqual(getattr(stage, "relay_skew", False), mode == "skew_team_adjacent")
                self.assertEqual(getattr(stage, "mask_pairs", False), extra)
                self.assertEqual(getattr(stage, "relay_pilot", False), mode in ("pilot", "pilot_adjacent"))
                self.assertEqual(getattr(stage, "overlap_projections", False), mode.endswith("_adjacent"))
                if mode.endswith("_adjacent"):
                    self.assertEqual(stage.pull_rows, 8)
                if extra:
                    mode = "peers_hand"
                self.assertEqual(getattr(stage, "pilot_bins", False), mode != "striped")
                self.assertEqual(getattr(stage, "balance_tail", False), mode == "balanced")
                ring = mode in ("ring", "handoff", "flow", "isolated", "peers", "peers_hand")
                self.assertEqual(getattr(stage, "ring_pairs", 0), 3 if ring else 0)
                self.assertEqual(stage.detach_at, 0 if ring else 3456)
                self.assertEqual(
                    getattr(stage, "handoff_tail", False), mode in ("handoff", "flow", "isolated", "peers_hand")
                )
                for field in ("flow_ring", "pair_stream", "window_stream"):
                    self.assertEqual(getattr(stage, field, False), mode in ("flow", "isolated", "peers", "peers_hand"))
                self.assertEqual(getattr(stage, "shared_tiles", False), ring)
                self.assertEqual(getattr(stage, "isolated_loaders", False), mode == "isolated")
                for field in ("relay_ring", "peer_signals"):
                    self.assertEqual(getattr(stage, field, False), mode in ("peers", "peers_hand"))
                self.assertEqual(getattr(stage, "key_masks", False), ring)
                self.assertEqual(getattr(stage, "local_pilot", False), ring)
                self.assertEqual(getattr(stage, "aligned_loaders", False), ring)

    def test_resident_options(self):
        from contextlib import redirect_stderr
        from io import StringIO
        from types import SimpleNamespace

        from ..tt import million_scan
        from .sweep import flags

        base = ["--users", "1", "--context", "1048576", "--bf16-million", "--dual", "--million-scan"]
        for name in ("resident_twin_adjacent", "resident_pool_adjacent"):
            for b in range(1, 32):
                features = ("early", "bins", "order", "buffer", "append")
                text = ",".join(key for i, key in enumerate(features) if b & (1 << i))
                opt, _ = offline.resolve(["prompt", *base, name, "--resident-options", text, "--", "data"])
                env = launch.weight_environment(opt)
                self.assertEqual(env["NEMO_RESIDENT_OPTIONS"], text)
                self.assertEqual(env["NEMO_MILLION_SCAN"], name)
                argv = flags(opt)
                self.assertEqual(argv[argv.index("--resident-options") + 1], text)
                st = SimpleNamespace(
                    long_shards=6,
                    early_stream=True,
                    multicast_after=32768,
                    pilot_carry=True,
                    pilot_tail=81920,
                    sample_threshold=4,
                    detach_at=3456,
                    relay_depth=1,
                )
                million_scan.configure(st, name, text)
                self.assertEqual(st.relay_depth, 3 if b & 8 else 1)
                self.assertEqual(st.resident_append, bool(b & 16))
                self.assertEqual(
                    (st.resident_early, st.resident_bins, st.tail_order), (bool(b & 1), bool(b & 2), bool(b & 4))
                )
                self.assertTrue(st.window_stream and st.key_masks and st.resident_four and st.idle_bins)
                self.assertTrue(st.handoff_tail and st.rank_window and st.feed_ahead and st.twin_pack and st.hit_path)
                self.assertEqual(st.rolling_edges, "both")
                self.assertEqual(getattr(st, "pilot_pool", False), name == "resident_pool_adjacent")
        for name, value in (
            ("striped", "bins"),
            ("paired_adjacent", "early"),
            ("resident_twin_adjacent", ""),
            ("resident_pool_adjacent", "bins,bins"),
            ("resident_twin_adjacent", "missing"),
        ):
            with self.assertRaises(SystemExit), redirect_stderr(StringIO()):
                launch.options([*base, name, "--resident-options", value])
        self.assertEqual(launch.weight_environment(launch.options([]))["NEMO_RESIDENT_OPTIONS"], "")

    def test_peers(self):
        from ..tt.million_scan import peer_packets

        for x in range(1, 16):
            for y in range(1, 8):
                for gap in range(4):
                    peers = [(c << 16) | r for r in range(y, y + 8) for c in (x, x + gap + 1)]
                    packets = [(peers[i], peers[i + 14], 8) for i in range(2)]
                    actual = peer_packets(packets, peers)
                    self.assertEqual(actual, [(v, v, 1) for v in peers])
                    if not gap:
                        self.assertEqual(peer_packets([(peers[0], peers[-1], 16)], peers), actual)
                    with self.assertRaises(AssertionError):
                        peer_packets(packets + [packets[0]], peers)
                    with self.assertRaises(AssertionError):
                        peer_packets(packets, peers[:-1] + [0])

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

    def test_rolling(self):
        opts = "gdp --users 16 --prefill-4096 --chunk 4096 --shadow-v --dual -- data --parts --lengths 4096".split()
        _, args = offline.resolve(opts)
        self.assertEqual(args[args.index("--paired-mode") + 1], "4617344928039534587")
        for flag in ["--parts", "--shadow-v", "--dual"]:
            with self.assertRaisesRegex(ValueError, "Rolling projection"):
                offline.resolve([f for f in opts if f != flag])

    def test_rolling_trace(self):
        import contextlib
        import io

        from ..tt.dispatch import prompt_gdp_mode
        from .shadow import MODE
        from .sweep import flags

        opts = "--users 16 --context 73728 --prefill-4096 --chunk 4096 --shadow-v --dual --rolling-gdp -- data --parts --lengths 4096".split()
        profile, _ = offline.resolve(["prompt", *opts])
        self.assertEqual(launch.weight_environment(profile)["NEMO_ROLLING_GDP"], "1")
        self.assertIn("--rolling-gdp", flags(profile))
        for n in (128, 256, 512, 1024, 2048, 4096, 8192):
            self.assertEqual(prompt_gdp_mode(MODE, n, True), 4617344928039534587 if n == 4096 else MODE)
            self.assertEqual(prompt_gdp_mode(MODE, n, False), MODE)
        with self.assertRaises(ValueError):
            prompt_gdp_mode(0, 4096, True)
        with self.assertRaisesRegex(ValueError, "unmodified control"):
            offline.resolve(["gdp", *opts])
        for flag in ("--dual", "--shadow-v", "--prefill-4096"):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                offline.resolve(["prompt", *["--no-" + flag[2:] if f == flag else f for f in opts]])

    def test_conversation(self):
        import contextlib
        import io

        opts = (
            "session --users 16 --context 131072 --kv-tokens 884736 --prefill-4096 --prefill-1024 "
            "--chunk 4096 --prefix-slots 32 --dual --shadow-v --conversation-pool -- data"
        ).split()
        settings, args = offline.resolve(opts)
        self.assertEqual(launch.weight_environment(settings)["NEMO_CONVERSATION_POOL"], "1")
        self.assertIn("--session", args)
        for remove in ["--conversation-pool", "--dual", "--prefill-1024", "--shadow-v", "--prefill-4096"]:
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                offline.resolve([x for x in opts if x != remove])

    def test_session(self):
        flags = "--users 8 --context 131072 --kv-tokens 524288 --chunk 4096 --prefill-4096 --prefill-1024".split()
        request = [*flags, "--prefix-slots", "32", "--prefix-consumed", "--prefix-tail", "--", "data"]
        settings, args = offline.resolve(["session", *request])
        self.assertEqual(settings.prefix_slots, 32)
        self.assertTrue(settings.prefix_consumed)
        self.assertEqual(args[:4], ["serving.accuracy", "data", "--session", "--prefix-tail"])
        for kind in ("accuracy", "routes", "prompt", "decode"):
            with self.assertRaisesRegex(ValueError, "Cold measurements"):
                offline.resolve([kind, *request])
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            offline.resolve(["session", *flags, "--", "data"])
        with self.assertRaisesRegex(ValueError, "prompt-only"):
            offline.resolve(["session", *flags, "--prefix-slots", "32", "--prefix-generated", "--", "data"])

    def test_no_overrides(self):
        for argument in offline.RESERVED:
            with self.assertRaises(ValueError):
                offline.resolve(["prompt", "--", "data", argument + "=0"])
        with self.assertRaises(ValueError):
            offline.resolve(["routes", "--striped-tail", "--", "data"])
