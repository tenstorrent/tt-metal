# SPDX-License-Identifier: Apache-2.0
"""Check the API, benchmark and direct-run L1 budget on CPU."""

import argparse
import importlib
import io
import json
import os
import sys
import unittest
from contextlib import redirect_stderr
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from ..tt.cache_size import CacheSize
from ..tt.dispatch import ring_option, worker_l1_size
from .adapter import NemoChonkForCausalLM
from .launch import command, options
from .sweep import flags, settings


class TestDispatch(unittest.TestCase):
    def test_worker_import_state(self):
        from ..tt import dispatch
        from .launch import weight_environment, worker_environment

        try:
            with patch.dict(os.environ, VLLM_WORKER_MULTIPROC_METHOD="fork"):
                for mode in (2, 0, 1):
                    worker_environment(weight_environment(options(["--shared-w1", str(mode)])))
                    self.assertEqual(dispatch.W1_MODE, str(mode))
                    self.assertEqual((dispatch.BFP8_W1, dispatch.BATCH_BFP8_W1), (mode != 0, mode == 2))
                    self.assertEqual(os.environ["VLLM_WORKER_MULTIPROC_METHOD"], "fork")
        finally:
            importlib.reload(dispatch)

    def test_direct_precision(self):
        from . import check_model

        for extra in (["--shadow-v"], ["--dual"], ["--shadow-v", "--dual"], ["--no-shadow-v", "--no-dual"]):
            with (
                patch.dict(os.environ, NEMO_SHADOW_V="1", NEMO_DUAL="1", NEMO_BF16_MILLION="1"),
                patch(
                    "sys.argv", ["check_model", "goldens", "--direct", "--shared-w1", "2", "--protect-shared", *extra]
                ),
                patch.object(check_model.torch, "set_num_threads"),
                patch.object(check_model.subprocess, "run", side_effect=StopIteration) as direct,
                self.assertRaises(StopIteration),
            ):
                check_model.main()
            child = direct.call_args.kwargs["env"]
            opt = options(["--shared-w1", "2", "--protect-shared", *extra])
            with TemporaryDirectory() as tmp:
                env, _ = command(opt, tmp)
            for key in (
                "NEMO_SHADOW_V",
                "NEMO_DUAL",
                "NEMO_BF16_MILLION",
                "NEMO_BFP8_W1",
                "NEMO_PROTECT_SHARED",
                "NEMO_PAGE_ORDER",
            ):
                self.assertEqual(child[key], env[key])
            self.assertEqual(child["NEMO_SHADOW_V"], str(int("--shadow-v" in extra)))
            self.assertEqual(child["NEMO_DUAL"], str(int("--dual" in extra)))

    def test_overlapped_launch(self):
        from . import shadow, sweep

        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            options(["--no-shadow-v", "--overlap-decode"])
        config = options(["--shadow-v", "--overlap-decode"])
        self.assertIn("--overlap-decode", sweep.flags(config))
        with TemporaryDirectory() as tmp:
            env, _ = command(config, tmp)
        self.assertEqual(env["NEMO_OVERLAP_DECODE"], "1")
        gdp, wide, attention = SimpleNamespace(head_waves=False), SimpleNamespace(), SimpleNamespace()
        shadow.configure(gdp, SimpleNamespace(later_gdp_mode=None))
        shadow.overlap(gdp, wide, attention)
        self.assertEqual((wide.retain_mode, wide.moe_retain_mode, gdp.value_depth), (6, 5, 10))
        self.assertTrue(attention.overlap_bins and gdp.pair_decode and gdp.near_values)
        gdp.pace_output = False
        with self.assertRaises(ValueError):
            shadow.overlap(gdp, wide, attention)

    def test_recurrent_placement(self):
        base = "--dual --batch-unpack --shadow-v --overlap-decode --row-decode --deep-experts --users 16".split()
        config = options(flags(options(base)))
        self.assertTrue(config.row_decode and config.deep_experts)
        with TemporaryDirectory() as tmp:
            env, _ = command(config, tmp)
        for key in ("NEMO_DEEP_EXPERTS", "NEMO_ROW_DECODE"):
            self.assertEqual(env[key], "1")
        for extra in ("--no-overlap-decode", "--no-batch-unpack", "--users 1"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*base, *extra.split()])

    def test_prefetch(self):
        base = "--dual --stripe-decode --overlap-decode --shadow-v --early-experts".split()
        for users in (1, 16):
            config = options([*base, "--users", str(users)])
            self.assertTrue(options(flags(config)).early_experts)
            with TemporaryDirectory() as tmp:
                env, _ = command(config, tmp)
            self.assertEqual(env["NEMO_EARLY_EXPERTS"], "1")
        for extra in ("--no-dual", "--no-stripe-decode", "--no-overlap-decode", "--no-shadow-v"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*base, extra])

    def test_sparse_experts(self):
        base = "--dual --stripe-decode --overlap-decode --shadow-v --early-experts --row-decode".split()
        for users in (1, 16):
            for delay in (28, 48):
                config = options([*base, "--users", str(users), "--stage-input", "6", "--sparse-experts", str(delay)])
                self.assertEqual(options(flags(config)).sparse_experts, delay)
                with TemporaryDirectory() as tmp:
                    env, _ = command(config, tmp)
                self.assertEqual(env["NEMO_SPARSE_EXPERTS"], str(delay))
        for extra in ("", "--stage-input 4", "--stage-input 6 --no-row-decode", "--stage-input 6 --sparse-experts 32"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*base, "--sparse-experts", "48", *extra.split()])

    def test_retain_down(self):
        from .profiles import CONVERSATION, EXTENDED, MILLION, STANDARD

        for profile in (STANDARD, CONVERSATION, EXTENDED):
            args = profile.server(baseline=True) + ["--retain-down"]
            config = options(args)
            from ..tt.cache_size import feature_flags

            wire = flags(config)
            if config.prefix_slots:
                wire.extend(["--prefix-slots", str(config.prefix_slots), *feature_flags(config)])
            restored = options(wire)
            self.assertTrue(restored.retain_down)
            self.assertEqual(
                (restored.prefix_slots, restored.prefix_consumed), (config.prefix_slots, config.prefix_consumed)
            )
            with TemporaryDirectory() as tmp:
                env, _ = command(config, tmp)
            self.assertEqual(env["NEMO_RETAIN_DOWN"], "1")
            for extra in ("--no-four-scatter", "--no-prefill-4096"):
                with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                    options(args + [extra])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            options(MILLION.server(baseline=True) + ["--retain-down"])

    def test_medium_launch(self):
        base = "--dual --local-plans --prefill-4096".split()
        selection = "--expert-read-2048 medium_peer --expert-read-1024 medium_full".split()
        opt = options(base + ["--prefill-1024", "--expert-read", "front_peer"] + selection)
        again = options(flags(opt))
        with TemporaryDirectory() as tmp:
            env, _ = command(again, tmp)
        self.assertEqual(env["NEMO_EXPERT_READ"], "front_peer")
        self.assertEqual(env["NEMO_EXPERT_READ_2048"], "medium_peer")
        self.assertEqual(env["NEMO_EXPERT_READ_1024"], "medium_full")
        for extra in (selection, selection[:2] + ["--no-local-plans"], ["--expert-read-2048", "front_peer"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(base + extra)

    def test_projection_tiles(self):
        from .profiles import MILLION, STANDARD

        base = STANDARD.server(baseline=True)
        for join in (False, True):
            config = options(base + ["--tiled-up", "--join-first" if join else "--no-join-first"])
            restored = options(flags(config))
            self.assertTrue(restored.tiled_up)
            self.assertEqual(restored.join_first, join)
            with TemporaryDirectory() as tmp:
                env, _ = command(config, tmp)
            self.assertEqual(env["NEMO_TILED_UP"], "1")
            self.assertEqual(env["NEMO_JOIN_FIRST"], str(int(join)))
        for argv in (
            base + ["--no-tiled-up", "--join-first"],
            base + ["--tiled-up", "--no-four-scatter"],
            base + ["--tiled-up", "--no-prefill-4096"],
            MILLION.server(baseline=True) + ["--tiled-up"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(argv)

    def test_index_overlap(self):
        base = ["--dual", "--stripe-decode"]
        for users in (1, 16):
            for name in ("late16", "early0", "early32", "early64"):
                cfg = options([*base, "--users", str(users), "--context", "73728", "--index-overlap", name])
                self.assertEqual(options(flags(cfg)).index_overlap, name)
                with TemporaryDirectory() as tmp:
                    env, _ = command(cfg, tmp)
                self.assertEqual(env["NEMO_INDEX_OVERLAP"], name)
        for extra in ("--context 2048", "--context 245760", "--no-stripe-decode", "--no-dual"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*base, "--index-overlap", "late16", *extra.split()])

    def test_sparse_waves(self):
        base = "--dual --stripe-decode --overlap-decode --shadow-v --early-experts --row-decode --stage-input 6".split()
        for users in (1, 16):
            for wave in (24, 32, 40, 48):
                cfg = options([*base, "--users", str(users), "--sparse-experts", "48", "--sparse-waves", str(wave)])
                self.assertEqual(options(flags(cfg)).sparse_waves, wave)
                with TemporaryDirectory() as tmp:
                    env, _ = command(cfg, tmp)
                self.assertEqual(env["NEMO_SPARSE_WAVES"], str(wave))
        for extra in (
            "--sparse-waves 48",
            "--sparse-experts 28 --sparse-waves 48",
            "--sparse-experts 48 --sparse-waves 16",
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*base, *extra.split()])

    def test_b1_worker_schedule(self):
        base = "--dual --stripe-decode --overlap-decode --shadow-v --early-experts --row-decode --stage-input 6 --stagger-input --sparse-experts 48 --gate-fraction 3".split()
        for users in (1, 16):
            for tail, mix in ((94, 1), (96, 2), (98, 3), (100, 1)):
                cfg = options([*base, "--users", str(users), "--b1-tail", str(tail), "--b1-input", str(mix)])
                parsed = options(flags(cfg))
                self.assertEqual((parsed.b1_tail, parsed.b1_input), (tail, mix))
                with TemporaryDirectory() as tmp:
                    env, _ = command(cfg, tmp)
                self.assertEqual((env["NEMO_B1_TAIL"], env["NEMO_B1_INPUT"]), (str(tail), str(mix)))
        for extra in ("--no-stagger-input", "--shared-tp", "--b1-tail 92", "--b1-input 4"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*base, "--b1-tail", "96", *extra.split()])
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            options([*base[:-2], "--b1-input", "1"])

    def test_stagger_input(self):
        base = "--dual --stripe-decode --overlap-decode --shadow-v --early-experts --row-decode --stage-input 6 --stagger-input".split()
        for users in (1, 16):
            config = options([*base, "--users", str(users), "--sparse-experts", "48"])
            self.assertTrue(options(flags(config)).stagger_input)
            with TemporaryDirectory() as tmp:
                env, _ = command(config, tmp)
            self.assertEqual(env["NEMO_STAGGER_INPUT"], "1")
        for extra in (
            "",
            "--sparse-experts 28",
            "--sparse-experts 48 --protect-gdp half",
            "--sparse-experts 48 --stage-input 4",
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*base, *extra.split()])

    def test_stage_input(self):
        base = "--dual --stripe-decode --overlap-decode --shadow-v --early-experts --row-decode".split()
        for depth in (4, 6):
            for users in (1, 16):
                config = options([*base, "--users", str(users), "--stage-input", str(depth)])
                self.assertEqual(options(flags(config)).stage_input, depth)
                with TemporaryDirectory() as tmp:
                    env, _ = command(config, tmp)
                self.assertEqual(env["NEMO_STAGE_INPUT"], str(depth))
        for extra in ("--no-row-decode", "--no-early-experts", "--stage-input 5"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*base, "--stage-input", "4", *extra.split()])

    def test_joined_pack(self):
        for width in (8, 16):
            config = options(["--users", "16", "--dual", "--pack-prefill", str(width), "--pack-dsa", "--pack-join"])
            self.assertTrue(options(flags(config)).pack_join)
            with TemporaryDirectory() as tmp:
                env, _ = command(config, tmp)
            self.assertEqual(env["NEMO_PACK_JOIN"], "1")
        for extra in ("--pack-prefill 4 --pack-dsa", "--pack-prefill 16 --no-pack-dsa"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(["--users", "16", "--dual", "--pack-join", *extra.split()])

    def test_batched_launch(self):
        from . import sweep

        extra = ["--short-fourth", "--pack-dsa", "--pack-head", "--local-plans", "--batch-unpack", "--stripe-decode"]
        for key in extra:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(["--pack-prefill", "0", "--no-dual", key])
        config = options(["--users", "16", "--dual", "--pack-prefill", "16", *extra])
        self.assertTrue(set(extra).issubset(sweep.flags(config)))
        with TemporaryDirectory() as tmp:
            env, _ = command(config, tmp)
        for key in extra:
            self.assertEqual(env["NEMO_" + key[2:].upper().replace("-", "_")], "1")

    def test_gdp_pack_round(self):
        from ..tt import dispatch
        from .launch import weight_environment, worker_environment

        try:
            with patch.dict(os.environ, NEMO_GDP_PACK_ROUND="both", NEMO_STAGE_INPUT="6"):
                worker_environment(weight_environment(options([])))
                self.assertEqual(os.environ["NEMO_GDP_PACK_ROUND"], "off")
                self.assertNotIn("NEMO_STAGE_INPUT", os.environ)
        finally:
            importlib.reload(dispatch)
        for mode in ("off", "decode", "prompt", "both"):
            cfg = options(flags(options(["--gdp-pack-round", mode])))
            self.assertEqual(cfg.gdp_pack_round, mode)
            self.assertEqual(weight_environment(cfg)["NEMO_GDP_PACK_ROUND"], mode)

    def test_dense_act(self):
        from .launch import weight_environment

        for enable in (True, False):
            args = ["--wide-dense", "--dense-tp"] if enable else ["--no-wide-dense", "--wide-shared"]
            cfg = options(flags(options(args)))
            self.assertEqual(cfg.wide_dense, enable)
            self.assertEqual(cfg.wide_shared, not enable)
            self.assertEqual(weight_environment(cfg)["NEMO_WIDE_DENSE"], str(int(enable)))

    def test_shared_act(self):
        from .launch import options, weight_environment
        from .sweep import flags

        for wide in (True, False):
            cfg = options(flags(options(["--wide-shared"] if wide else [])))
            self.assertEqual(cfg.wide_shared, wide)
            self.assertEqual(weight_environment(cfg)["NEMO_WIDE_SHARED"], str(int(wide)))

    def test_window_kv(self):
        from types import SimpleNamespace

        from ..tt import window_kv
        from .launch import weight_environment
        from .profiles import CONVERSATION, EXTENDED, MILLION, STANDARD

        with patch.dict(os.environ, NEMO_WINDOW_KV="hold-kv"):
            self.assertEqual(weight_environment(options([]))["NEMO_WINDOW_KV"], "")
        for profile in (STANDARD, CONVERSATION, EXTENDED):
            for value in ("pipe-kv", "dense-pages,hold-kv", ",".join(window_kv.FEATURES)):
                cfg = options(profile.server(tuned=True) + ["--window-kv", value])
                self.assertEqual(cfg.window_kv, value)
                self.assertEqual(weight_environment(cfg)["NEMO_WINDOW_KV"], value)
                self.assertEqual(flags(cfg)[flags(cfg).index("--window-kv") + 1], value)
                attrs = {k.replace("-", "_"): False for k in window_kv.FEATURES}
                stage = SimpleNamespace(**attrs)
                window_kv.configure(stage, value)
                self.assertEqual({k.replace("_", "-") for k, v in vars(stage).items() if v}, set(value.split(",")))
        base = STANDARD.server(tuned=True)
        for invalid in ("", "pipe-kv,", "quick-local", "row-exp,row-exp", "missing"):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                options(base + ["--window-kv", invalid])
        for worker in (
            STANDARD.server(baseline=True),
            MILLION.server(tuned=True),
            EXTENDED.server(tuned=True) + ["--extended-scan"],
            base + ["--prompt-precision", "fp32"],
            [x for x in base if x != "--join-first"],
        ):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                options(worker + ["--window-kv", "pipe-kv"])

    def test_gdp_prompt_tp(self):
        from .launch import weight_environment

        with patch.dict(os.environ, NEMO_GDP_PROMPT_TP="1"):
            self.assertEqual(weight_environment(options([]))["NEMO_GDP_PROMPT_TP"], "0")
        for active in (
            [],
            ["--gdp-tp"],
            ["--gdp-tp", "--gdp-prompt-tp"],
            ["--gdp-prompt-tp"],
            ["--gdp-prompt-tp", "--no-gdp-prompt-tp"],
        ):
            cfg = options(flags(options(active)))
            env = weight_environment(cfg)
            self.assertEqual(
                env["NEMO_GDP_PROMPT_TP"], str(int("--gdp-prompt-tp" in active and "--no-gdp-prompt-tp" not in active))
            )
            self.assertEqual(env["NEMO_GDP_TP"], str(int("--gdp-tp" in active)))

    def test_gdp_tp(self):
        from .launch import weight_environment

        with patch.dict(os.environ, NEMO_GDP_TP="1"):
            self.assertEqual(weight_environment(options([]))["NEMO_GDP_TP"], "0")
        for enabled in (True, False):
            args = ["--gdp-tp"] if enabled else ["--gdp-tp", "--no-gdp-tp"]
            cfg = options(flags(options(args)))
            self.assertEqual(cfg.gdp_tp, enabled)
            self.assertEqual(weight_environment(cfg)["NEMO_GDP_TP"], str(int(enabled)))

    def test_ffn_tp(self):
        from .launch import weight_environment

        for shared in (True, False):
            for dense in (True, False):
                args = (["--shared-tp"] if shared else []) + (["--dense-tp"] if dense else [])
                cfg = options(flags(options(args)))
                self.assertEqual((cfg.shared_tp, cfg.dense_tp), (shared, dense))
                env = weight_environment(cfg)
                self.assertEqual((env["NEMO_SHARED_TP"], env["NEMO_DENSE_TP"]), (str(int(shared)), str(int(dense))))

    def test_gdp_control(self):
        from .launch import weight_environment

        with patch.dict(os.environ, NEMO_GDP_CONTROL="both"):
            self.assertEqual(weight_environment(options([]))["NEMO_GDP_CONTROL"], "off")
        for mode in ("off", "decode", "prompt", "both"):
            for history in ("native", "explicit", "nearest"):
                cfg = options(flags(options(["--gdp-history", history, "--gdp-control", mode])))
                self.assertEqual(cfg.gdp_control, mode)
                env = weight_environment(cfg)
                self.assertEqual(env["NEMO_GDP_CONTROL"], mode)
                self.assertEqual(env["NEMO_GDP_HISTORY"], history)
        for history in ([], ["--gdp-history", "off"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*history, "--gdp-control", "both"])

    def test_gdp_history(self):
        from .launch import weight_environment

        with patch.dict(os.environ, NEMO_GDP_HISTORY="native"):
            self.assertEqual(weight_environment(options([]))["NEMO_GDP_HISTORY"], "off")
        for mode in ("off", "native", "explicit", "nearest"):
            cfg = options(flags(options(["--gdp-history", mode])))
            self.assertEqual(cfg.gdp_history, mode)
            self.assertEqual(weight_environment(cfg)["NEMO_GDP_HISTORY"], mode)

    def test_gdp_input(self):
        from .launch import weight_environment

        with patch.dict(os.environ, NEMO_GDP_INPUT="both"):
            self.assertEqual(weight_environment(options([]))["NEMO_GDP_INPUT"], "off")
        for mode in ("off", "decode", "prompt", "both"):
            cfg = options(flags(options(["--gdp-input", mode])))
            self.assertEqual(cfg.gdp_input, mode)
            self.assertEqual(weight_environment(cfg)["NEMO_GDP_INPUT"], mode)

    def test_gdp_wide_gate(self):
        from .launch import weight_environment

        with patch.dict(os.environ, NEMO_GDP_WIDE_GATE="both"):
            self.assertEqual(weight_environment(options([]))["NEMO_GDP_WIDE_GATE"], "off")
        for mode in ("off", "decode", "prompt", "both"):
            cfg = options(flags(options(["--gdp-wide-gate", mode])))
            self.assertEqual(cfg.gdp_wide_gate, mode)
            self.assertEqual(weight_environment(cfg)["NEMO_GDP_WIDE_GATE"], mode)

    def test_gdp_transport(self):
        flags0 = "--prefill-4096 --dual --shadow-v --rolling-gdp".split()
        for name in ("lead8", "direct8", "direct8lead8", "wave64", "wave64_lag_compact_x24"):
            selected = ["--gdp-transport", name]
            config = options(flags(options(flags0 + selected)))
            self.assertEqual(config.gdp_transport, name)
            with TemporaryDirectory() as tmp:
                env, _ = command(config, tmp)
            self.assertEqual(env["NEMO_GDP_TRANSPORT"], name)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(flags0[:-1] + selected)

        fast = flags0 + ["--short-projection", "--gdp-transport", "wave64_lag_compact_x24"]
        self.assertEqual(options(fast + ["--gdp-input", "decode"]).gdp_input, "decode")
        for path in ("prompt", "both"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(fast + ["--gdp-input", path])

    def test_routed_rms(self):
        from . import launch

        with patch.dict(os.environ, NEMO_ROUTED_RMS="both"):
            self.assertEqual(launch.weight_environment(options([]))["NEMO_ROUTED_RMS"], "off")
        for mode in ("off", "decode", "prompt", "both"):
            for precision in (0, 3, 7):
                base = ["--dual", "--gate-fraction", "3", "--routed-precision", str(precision)]
                cfg = options(flags(options([*base, "--routed-rms", mode])))
                self.assertEqual(cfg.routed_rms, mode)
                env = launch.weight_environment(cfg)
                self.assertEqual(env["NEMO_ROUTED_RMS"], mode)
                self.assertEqual(env["NEMO_ROUTED_PRECISION"], str(precision))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            options(["--routed-rms", "bfloat"])

    def test_routed_precision(self):
        from . import launch

        base = ["--dual", "--gate-fraction", "3"]
        self.assertEqual(launch.weight_environment(options(base))["NEMO_ROUTED_PRECISION"], "0")
        for mode in (-1, 8):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*base, "--routed-precision", str(mode)])
        for mode in range(1, 8):
            extra = ["--routed-precision", str(mode)]
            cfg = options(flags(options(base + extra)))
            self.assertEqual(cfg.routed_precision, mode)
            self.assertEqual(launch.weight_environment(cfg)["NEMO_ROUTED_PRECISION"], str(mode))
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(["--dual", *extra])

    def test_expert_read(self):
        from ..tt.read_channels import available

        base = "--dual --prefill-4096 --local-plans --expert-read".split()
        for name in available():
            config = options([*base, name])
            self.assertEqual(options(flags(config)).expert_read, name)
            with TemporaryDirectory() as tmp:
                env, _ = command(config, tmp)
            self.assertEqual(env["NEMO_EXPERT_READ"], name)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(["--dual", "--no-local-plans", "--expert-read", name])

    def test_scale_and_mixed(self):
        from . import sweep

        flags = "--users 16 --shadow-v --dual --overlap-decode".split()
        for item, scale in zip(("row10", "row12", "row12_stripe"), ("decode", "prompt", "both")):
            args = [*flags, "--batch-projection", item, "--rms-scale", scale]
            config = options(args)
            decoded = options(sweep.flags(config))
            self.assertEqual((decoded.batch_projection, decoded.rms_scale), (item, scale))
            with TemporaryDirectory() as tmp:
                env, _ = command(config, tmp)
            self.assertEqual(env["NEMO_BATCH_PROJECTION"], item)
            self.assertEqual(env["NEMO_RMS_SCALE"], scale)
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*args, "--users", "1"])

    def test_retained_and_rebalanced(self):
        from . import sweep

        flags = "--users 16 --shadow-v --dual --overlap-decode --retain-batch --gate-fraction".split()
        for n in (2, 3, 4, 7):
            config = options([*flags, str(n)])
            decoded = options(sweep.flags(config))
            self.assertTrue(decoded.retain_batch)
            self.assertEqual(decoded.gate_fraction, n)
            with TemporaryDirectory() as tmp:
                env, _ = command(config, tmp)
            self.assertEqual(env["NEMO_RETAIN_BATCH"], "1")
            self.assertEqual(env["NEMO_GATE_FRACTION"], str(n))
        for extra in ("--no-dual", "--no-overlap-decode", "--users 1"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*flags, "3", *extra.split()])

    def test_scratch(self):
        from . import sweep

        base = "--users 16 --dual --reuse-mixed".split()
        config = options(sweep.flags(options(base)))
        self.assertTrue(config.reuse_mixed)
        with TemporaryDirectory() as tmp:
            env, _ = command(config, tmp)
        self.assertEqual(env["NEMO_REUSE_MIXED"], "1")
        for extra in ("--users 8", "--no-dual"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*base, *extra.split()])

    def test_scatter(self):
        from . import sweep

        flags = "--dual --shadow-v --four-scatter".split()
        for c in (73728, 131072):
            config = options([*flags, "--context", str(c)])
            self.assertTrue(options(sweep.flags(config)).four_scatter)
            with TemporaryDirectory() as tmp:
                env, _ = command(config, tmp)
            self.assertEqual(env["NEMO_FOUR_SCATTER"], "1")
        for c in (16384, 262144):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*flags, "--context", str(c)])

    def test_expert_pipelines(self):
        from ..tt.read_channels import short_schedules
        from . import sweep

        flags = "--context 73728 --users 16 --dual --batch-unpack --overlap-decode --shadow-v".split()
        for name in short_schedules():
            for mask in range(1, 8):
                setting = [
                    "--batch-route",
                    "both14",
                    "--route-input",
                    "2",
                    "--early-tp",
                    str(mask),
                    "--short-read",
                    name,
                ]
                config = options(sweep.flags(options(flags + setting)))
                self.assertEqual((config.short_read, config.early_tp, config.route_input), (name, mask, 2))
                with TemporaryDirectory() as tmp:
                    env, _ = command(config, tmp)
                self.assertEqual(
                    (env["NEMO_EARLY_TP"], env["NEMO_ROUTE_INPUT"], env["NEMO_SHORT_READ"]), (str(mask), "2", name)
                )
        for invalid in (
            "--route-input 2",
            "--early-tp 7",
            "--short-read lag --short-fourth",
            "--short-read full --no-dual",
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(flags + invalid.split())

    def test_rolling_extended_layout(self):
        from ..tt.million_scan import extended_rolling

        stage = SimpleNamespace(
            long_shards=6,
            hybrid=True,
            hybrid_native=False,
            refine=True,
            sparse_table=True,
            rank_window=True,
            team_refine=True,
            relay_skew=True,
        )
        shape = (7680, 32, 512, 4096, 16)
        self.assertTrue(extended_rolling(stage, *shape))
        for i, value in enumerate((8192, 64, 272, 2048, 32)):
            self.assertFalse(extended_rolling(stage, *shape[:i], value, *shape[i + 1 :]))
        for key in ("sparse_table", "team_refine", "rank_window", "relay_skew", "refine"):
            with patch.object(stage, key, False):
                self.assertFalse(extended_rolling(stage, *shape))

    def test_extended_scan(self):
        from ..tt.million_scan import extended_shards
        from .profiles import CONVERSATION, EXTENDED, MILLION, STANDARD

        stage = SimpleNamespace(long_shards=6, hybrid=True, hybrid_native=False, refine=True)
        self.assertTrue(extended_shards(stage, 245760, 32, 512))
        for shape in [(245728, 32, 512), (262144, 32, 512), (245760, 64, 512), (245760, 32, 272)]:
            self.assertFalse(extended_shards(stage, *shape))
        for k, v in dict(long_shards=4, hybrid=False, hybrid_native=True, refine=None).items():
            with patch.object(stage, k, v):
                self.assertFalse(extended_shards(stage, 245760, 32, 512))
        for profile in (STANDARD, CONVERSATION, MILLION):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(profile.server(baseline=True) + ["--extended-scan"])
        for mode in (True, False):
            opt = options(EXTENDED.server(baseline=True) + ["--extended-scan" if mode else "--no-extended-scan"])
            again = options(flags(opt) + EXTENDED.scheduler())
            with TemporaryDirectory() as tmp:
                env, _ = command(again, tmp)
            self.assertEqual(env["NEMO_EXTENDED_SCAN"], str(int(mode)))

    def test_extended_conversation(self):
        from ..tt.cache_size import ExtendedConversationPool, LargeConversationPool, conversation_pool
        from .profiles import EXTENDED

        opt = options(EXTENDED.server(baseline=True))
        self.assertEqual((opt.extended_route, opt.batch_route), ("both14", "both14"))
        again = options(flags(opt) + EXTENDED.scheduler())
        self.assertEqual((again.extended_route, again.context), ("both14", 245760))
        with TemporaryDirectory() as tmp:
            env, _ = command(again, tmp)
            self.assertEqual((env["NEMO_BATCH_ROUTE"], env["NEMO_CONVERSATION_POOL"]), ("both14", "1"))
        pool = EXTENDED.arena
        self.assertIsInstance(pool, ExtendedConversationPool)
        self.assertFalse(pool.compact)
        self.assertEqual(pool.kv_bytes, LargeConversationPool(983040, 16, 131072).kv_bytes)
        for length in (131072, 245728, 245792, 262144):
            with self.assertRaises(ValueError):
                ExtendedConversationPool(983040, 16, length)
        with self.assertRaises(ValueError):
            LargeConversationPool(983040, 16, 245760)
        for count, users in ((884736, 16), (983040, 8), (983072, 16)):
            with self.assertRaises(ValueError):
                conversation_pool(count, users, 245760)
        for suffix in (
            "--context 131072",
            "--no-batch-unpack",
            "--no-overlap-decode",
            "--no-four-scatter",
            "--no-conversation-pool",
            "--batch-route both14",
            "--prefix-slots 31",
            "--chunk 2048",
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(EXTENDED.server(baseline=True) + suffix.split())
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            options(["--batch-route" if v == "--extended-route" else v for v in EXTENDED.server(baseline=True)])

    def test_candidate_routes(self):
        from . import shadow, sweep

        base = "--context 73728 --users 16 --dual --batch-unpack --overlap-decode --shadow-v --short-projection".split()
        for name in ("down", "both", "down14", "both14"):
            config = options([*base, "--batch-route", name])
            self.assertEqual(options(sweep.flags(config)).batch_route, name)
            with TemporaryDirectory() as tmp:
                env, _ = command(config, tmp)
            self.assertEqual(env["NEMO_BATCH_ROUTE"], name)
            self.assertEqual(env["NEMO_SHORT_PROJECTION"], "1")
        self.assertEqual(
            [shadow.columns(n, short_projection=True, prefill_256=True) for n in (0, 1, 128, 129, 256, 257)],
            [104284, 81840, 81840, 104284, 104284, 81840],
        )
        for extra in ("--no-dual", "--no-shadow-v", "--no-batch-unpack", "--no-overlap-decode", "--users 1"):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([*base, "--batch-route", "down", *extra.split()])

    def test_weight_configuration(self):
        from . import adapter, shadow

        tt = __package__.rsplit(".", 1)[0] + ".tt"
        gdp = SimpleNamespace(head_waves=0)
        prefill = SimpleNamespace(later_gdp_mode=None)
        attention = SimpleNamespace()
        moe = SimpleNamespace(half_row=False, bank_mode=None)
        pipe = SimpleNamespace(partition=True, small_groups=32, group_rows=32, pairs=0, block=0)
        modules = {
            tt + ".dense": SimpleNamespace(Dense=SimpleNamespace()),
            tt + ".terminal.head": SimpleNamespace(Head=SimpleNamespace()),
            tt + ".mixer": SimpleNamespace(GDP=gdp),
            tt + ".attention": SimpleNamespace(Attention=attention),
            tt + ".dsa": SimpleNamespace(cache=SimpleNamespace()),
            tt + ".prefill": SimpleNamespace(Prefill=prefill),
            tt + ".model": SimpleNamespace(Model=SimpleNamespace()),
            tt + ".moe": SimpleNamespace(MoE=moe),
            tt + ".moe.prompt.front": SimpleNamespace(Prompt=SimpleNamespace(projection_ahead=4)),
            tt + ".moe.prompt.grouped": SimpleNamespace(Pipeline=pipe),
        }
        with (
            patch.dict(sys.modules, modules),
            patch.dict(
                os.environ,
                NEMO_SHADOW_V="1",
                NEMO_DUAL="1",
                NEMO_LOCAL_PLANS="1",
                NEMO_SHORT_FOURTH="1",
                NEMO_BATCH_UNPACK="1",
                NEMO_STRIPE_DECODE="1",
                NEMO_BFP8_W1="2",
                NEMO_PROTECT_SHARED="1",
            ),
            patch.object(shadow, "verify") as verify_shadow,
            patch.object(adapter, "verify_shared") as verify_shared,
        ):
            adapter.configure_weights()
            head = modules[tt + ".terminal.head"].Head
            self.assertEqual(head.weight_stream, os.getenv("NEMO_VOCAB_STREAM", "control"))
            for selected in ("short", "narrow", "split", "control"):
                with patch.dict(os.environ, NEMO_VOCAB_STREAM=selected):
                    adapter.configure_weights()
                    self.assertEqual(head.weight_stream, selected)
            for ports in (1, 2, 0):
                with patch.dict(
                    os.environ, NEMO_GDP_GAINS=str(ports), NEMO_OVERLAP_DECODE="1", NEMO_ROW_DECODE="1"
                ), patch.object(modules[tt + ".dense"], "Wide", SimpleNamespace(), create=True):
                    adapter.configure_weights()
                    self.assertEqual(gdp.parallel_gains, ports)
            with patch.dict(
                os.environ,
                NEMO_OVERLAP_DECODE="1",
                NEMO_EARLY_EXPERTS="1",
                NEMO_ROW_DECODE="1",
                NEMO_STAGE_INPUT="6",
                NEMO_SPARSE_EXPERTS="48",
                NEMO_STAGGER_INPUT="1",
                NEMO_B1_TAIL="96",
                NEMO_B1_INPUT="2",
                NEMO_SHARED_TP="0",
                NEMO_GATE_FRACTION="3",
            ), patch.object(modules[tt + ".dense"], "Wide", SimpleNamespace(), create=True), patch.object(
                modules[tt + ".moe"], "LATENT", 2, create=True
            ):
                adapter.configure_weights()
                self.assertEqual((moe.parallel_tail, modules[tt + ".dense"].Wide.b1_input), (96, 2))
            self.assertEqual(prefill.gdp_mode, shadow.MODE)
            self.assertEqual((moe.stripe_unpack, attention.projection_vc), (3, 11))
            self.assertTrue(gdp.protect_v and gdp.shadow_v and gdp.pace_output and moe.dual)
            self.assertTrue(modules[tt + ".moe.prompt.front"].Prompt.local_plans)
            self.assertEqual(modules[tt + ".moe.prompt.front"].Prompt.short_fourth, 3)
            self.assertEqual(moe.batch_unpack, 3)
            dense = modules[tt + ".dense"].Dense
            with patch.dict(os.environ):
                for key in ("NEMO_DENSE_TP", "NEMO_WIDE_DENSE", "NEMO_SHARED_TP"):
                    os.environ.pop(key, None)
                dense.wide_dense = dense.dense_tp = moe.shared_tp = True
                adapter.configure_weights()
                self.assertEqual((dense.wide_dense, dense.dense_tp, moe.shared_tp), (True, True, True))
            for shared_tp, dense_tp in (("1", "0"), ("0", "1"), ("1", "1"), ("0", "0")):
                with patch.dict(
                    os.environ, NEMO_SHARED_TP=shared_tp, NEMO_DENSE_TP=dense_tp, NEMO_WIDE_DENSE=shared_tp
                ):
                    adapter.configure_weights()
                    self.assertEqual(dense.wide_dense, shared_tp == "1")
                    self.assertEqual((moe.shared_tp, dense.dense_tp), (shared_tp == "1", dense_tp == "1"))
            with patch.dict(
                os.environ, NEMO_SHORT_FOURTH="0", NEMO_SHORT_READ="full", NEMO_ROUTE_INPUT="2", NEMO_EARLY_TP="7"
            ):
                adapter.configure_weights()
                self.assertEqual((moe.route_input, moe.early_tp), (2, 7))
                self.assertEqual(
                    modules[tt + ".moe.prompt.front"].Prompt.short_reads,
                    dict(parallel_input=True, planner=True, lag=True, pack=True, plane_issue=2),
                )
            adapter.configure_weights()
            self.assertEqual((moe.route_input, moe.early_tp), (0, 0))
            self.assertIsNone(modules[tt + ".moe.prompt.front"].Prompt.short_reads)
            self.assertEqual((moe.dual_phases, pipe.phases, pipe.balance), (2, 2, 0))
            model = object()
            adapter.verify_weights(model)
            verify_shadow.assert_called_once_with(model, prefill)
            verify_shared.assert_called_once_with(model, 2, True)
            long_stage = SimpleNamespace(projection_vc=0)
            with patch.dict(os.environ, NEMO_BF16_MILLION="1"), patch.object(
                modules[tt + ".attention"], "Attention", long_stage
            ):
                adapter.configure_weights()
                self.assertFalse(modules[tt + ".dsa"].cache.KV_PHASE)
                with patch.dict(os.environ, NEMO_KV_PHASE="1"):
                    adapter.configure_weights()
                    self.assertTrue(modules[tt + ".dsa"].cache.KV_PHASE)
                adapter.configure_weights()
                self.assertFalse(modules[tt + ".dsa"].cache.KV_PHASE)
                self.assertTrue(long_stage.pull_exchange)
                self.assertEqual((long_stage.key_network, long_stage.projection_vc), (4, 0))

    def test_sorted_w1(self):
        from . import spec_sweep

        with self.assertRaises(SystemExit):
            options(["--shared-w1", "0", "--sort-shared"])
        for flag in ("--sort-shared", "--no-sort-shared"):
            with patch("sys.argv", ["spec_sweep", "goldens", "--dry-run", "--shared-w1", "2", flag]), patch(
                "builtins.print"
            ) as out:
                spec_sweep.main()
                plan = json.loads(out.call_args.args[0])
            opt = options(plan["flags"])
            self.assertEqual(bool(plan.get("sort_shared")), flag == "--sort-shared")
            with TemporaryDirectory() as temp:
                env, _ = command(opt, temp)
            self.assertEqual(env["NEMO_SORT_SHARED"], str(int(flag == "--sort-shared")))

    def test_shared_w1(self):
        from ..tt.dispatch import W1_MODE
        from . import check_model, spec_sweep
        from .sweep import shared_metadata

        self.assertEqual(options([]).shared_w1, int(W1_MODE))
        for mode, protect in ((0, False), (1, False), (1, True), (2, False), (2, True)):
            extra = ["--shared-w1", str(mode), "--protect-shared" if protect else "--no-protect-shared"]
            with (
                self.subTest(mode=mode),
                patch("sys.argv", ["spec_sweep", "goldens", "--dry-run", *extra]),
                patch("builtins.print") as out,
            ):
                spec_sweep.main()
                profile = json.loads(out.call_args.args[0])
                argv = profile["flags"]
                self.assertEqual(argv.count("--shared-w1"), 1)
                self.assertEqual(profile.get("protected_shared_layers", []), [32, 36, 41, 45] if protect else [])
                args = options(argv)
                with TemporaryDirectory() as temp:
                    env, _ = command(args, temp)
                self.assertEqual(env["NEMO_BFP8_W1"], str(mode))
                self.assertEqual(env["NEMO_PROTECT_SHARED"], str(int(protect)))
                expected = dict(
                    shared_w1=mode,
                    protect_shared=protect,
                    bfp8_w1=mode > 0,
                    batch_bfp8_w1=mode == 2,
                    bfp8_shared_layers=24 if protect else (28 if mode else 0),
                )
                self.assertEqual(shared_metadata(args), expected)
                self.assertEqual({k: profile[k] for k in expected}, expected)
                with (
                    patch("sys.argv", ["check_model", "goldens", "--direct", *extra]),
                    patch.object(check_model.torch, "set_num_threads"),
                    patch.object(check_model.subprocess, "run", side_effect=StopIteration) as direct,
                    self.assertRaises(StopIteration),
                ):
                    check_model.main()
                self.assertEqual(direct.call_args.kwargs["env"]["NEMO_BFP8_W1"], str(mode))

                self.assertEqual(direct.call_args.kwargs["env"]["NEMO_PROTECT_SHARED"], str(int(protect)))
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            options(["--shared-w1", "0", "--protect-shared"])

    def test_4k_protection(self):
        from ..tt.dispatch import protected_w1
        from . import spec_sweep
        from .adapter import verify_shared
        from .sweep import shared_metadata

        flags = ["--shared-w1", "2", "--protect-shared", "--protect-4k"]
        for bad in (["--protect-4k"], [*flags, "--sort-shared"], [*flags, "--no-protect-shared"]):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(bad)
        with patch("sys.argv", ["spec_sweep", "goldens", "--dry-run", *flags]), patch("builtins.print") as out:
            spec_sweep.main()
        profile = json.loads(out.call_args.args[0])
        selected = protected_w1(True)
        self.assertTrue(protected_w1(False) < selected)
        self.assertEqual(profile["protected_shared_layers"], sorted(selected))
        args = options(profile["flags"])
        self.assertEqual(shared_metadata(args)["bfp8_shared_layers"], 28 - len(selected))
        with TemporaryDirectory() as folder:
            env, _ = command(args, folder)
        self.assertEqual(env["NEMO_PROTECT_4K"], "1")
        pattern = "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-"
        layers = []
        for i, kind in enumerate(pattern):
            enabled = i - 1 not in selected
            layers.append(SimpleNamespace(short_w1=object() if enabled else None, batch_native_w1=enabled))
        with patch.dict(os.environ, env):
            model = SimpleNamespace(pattern=pattern, layers=layers)
            verify_shared(model, 2, True)
            layers[min(selected) + 1].short_w1 = object()
            with self.assertRaisesRegex(ValueError, "Incorrect shared W1"):
                verify_shared(model, 2, True)

    def test_optional_256(self):
        from ..tt.dispatch import prompt_buckets

        parser = argparse.ArgumentParser()
        settings(parser, users=16, context=32768)
        for narrow in (False, True):
            for middle in (False, True):
                for wide in (False, True):
                    opts = ["--chunk", "4096", "--pack-prefill", "16"]
                    if narrow:
                        opts.append("--prefill-256")
                    if middle:
                        opts.append("--prefill-1024")
                    opts.append("--prefill-4096" if wide else "--no-prefill-4096")
                    args = options(flags(parser.parse_args(opts)))
                    minimum = (192 if wide else 160) * 1000000 + 16000000 * (narrow + middle)
                    self.assertEqual(args.trace_bytes, minimum)
                    with TemporaryDirectory() as tmp:
                        env, _ = command(args, tmp)
                    self.assertEqual(env["NEMO_PREFILL_256"], str(int(narrow)))
                    sizes = prompt_buckets(prefill_256=narrow, prefill_1024=middle, prefill_4096=wide)
                    expected = [128] + [256] * narrow + [512] + [1024] * middle + [2048] + [4096] * wide
                    self.assertEqual(list(sizes), expected)
                    for n in range(128, 258):
                        self.assertEqual(
                            next(s for s in sizes if s >= n), 128 if n == 128 else 256 if narrow and n <= 256 else 512
                        )
                    if narrow:
                        with patch("sys.stderr"), self.assertRaises(SystemExit):
                            options([*opts, "--trace-bytes", str(minimum - 1)])
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            options(["--standin", "--prefill-256"])

    def test_physical_chunk_independent_of_admission(self):
        parser = argparse.ArgumentParser()
        settings(parser, users=4, context=8192)
        for physical in (False, True):
            for chunk in (2048, 4096):
                control = ["--prefill-4096" if physical else "--no-prefill-4096"]
                args = options(flags(parser.parse_args([*control, "--chunk", str(chunk)])))
                with TemporaryDirectory() as temp:
                    env, argv = command(args, temp)
                self.assertEqual(env.get("NEMO_PREFILL_CHUNK"), "4096" if physical else None)
                self.assertEqual(env["NEMO_PACK_PREFILL"], "4")
                self.assertEqual(argv[argv.index("--max-num-batched-tokens") + 1], str(chunk))

    def test_eight_k_prompt(self):
        from ..tt.dispatch import prompt_buckets

        base = "--context 73728 --prefill-8192 --dual --local-plans".split()
        self.assertEqual(prompt_buckets(prefill_8192=True), (128, 512, 2048, 4096, 8192))
        for count, reserve in [(1, 144), (16, 240)]:
            opts = options([*base, "--users", str(count), "--kv-tokens", "589312"])
            self.assertEqual((opts.chunk, opts.trace_bytes, opts.prefill_4096), (8192, reserve * 1_000_000, True))
            self.assertIn("--prefill-8192", flags(opts))
            with TemporaryDirectory() as temp:
                env, _ = command(opts, temp)
                self.assertEqual(env["NEMO_PREFILL_CHUNK"], "8192")
                self.assertEqual(env["NEMO_LOCAL_PLANS"], "1")
        for override in [
            "--context 4096",
            "--no-prefill-4096",
            "--kv-tokens 589824",
            "--prefix-slots 4",
            "--chunk 4096",
            "--trace-bytes 143999999",
        ]:
            with self.subTest(override=override), redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options(base + override.split())
        for flag in ["--dual", "--local-plans"]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                options([x for x in base if x != flag])

    def test_large_prompt_trace_sizing(self):
        extra = ["--prefill-4096", "--users", "16"]
        for width, reserve in ((0, 96000000), (4, 128000000), (8, 160000000), (16, 192000000)):
            flags = [*extra, "--pack-prefill", str(width)]
            for size in (None, reserve, reserve + 4096):
                args = options(flags + (["--trace-bytes", str(size)] if size else []))
                self.assertEqual((args.pack_prefill, args.trace_bytes), (width, size or reserve))
            with patch("sys.stderr") as err, self.assertRaises(SystemExit):
                options(flags + ["--trace-bytes", str(reserve - 1)])
            self.assertIn(f"--trace-bytes >= {reserve}", str(err.write.call_args_list))
        for flags, width, reserve in (
            ([], 16, 192000000),
            (["--prefix-slots", "16"], 0, 96000000),
            (["--users", "1"], 0, 96000000),
            (["--trace-bytes", "96000000"], 0, 96000000),
            (["--trace-bytes", "128000000"], 4, 128000000),
        ):
            args = options(extra + flags)
            self.assertEqual((args.pack_prefill, args.trace_bytes), (width, reserve))
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            options(extra + ["--trace-bytes", "64000000"])

    def test_release_defaults_and_overrides(self):
        with patch.dict(os.environ, VLLM_SERVER_DEV_MODE="1"):
            for flags, dev, budget, pack, trace in (
                ([], "0", 524288, 16, 192000000),
                (["--users", "4", "--context", "4096"], "0", 16384, 4, 128000000),
                (["--users", "16", "--context", "131072"], "0", 524288, 16, 192000000),
                (["--users", "1", "--context", "1048576"], "0", 1048576, 0, 64000000),
                (["--prefix-slots", "16"], "0", 524288, 0, 64000000),
                (["--dev-mode", "--kv-tokens", "32800"], "1", 32800, 16, 192000000),
            ):
                args = options(flags)
                with TemporaryDirectory() as temp:
                    env, argv = command(args, temp)
                self.assertEqual(env["VLLM_SERVER_DEV_MODE"], dev)
                self.assertEqual(int(env["NEMO_KV_TOKENS"]), budget)
                self.assertEqual(env["NEMO_PACK_PREFILL"], str(pack))
                self.assertEqual(env["NEMO_PREFIX_PROMPT_ONLY"], str(int(bool(args.prefix_slots))))
                self.assertEqual(args.trace_bytes, trace)
                tt = json.loads(argv[argv.index("--additional-config") + 1])["tt"]
                self.assertEqual(tt["trace_region_size"], args.trace_bytes)
                self.assertEqual(argv[argv.index("--host") + 1], "127.0.0.1")
                with patch.dict(os.environ):
                    os.environ.pop("NEMO_KV_TOKENS", None)
                    if "--kv-tokens" in flags:
                        os.environ["NEMO_KV_TOKENS"] = str(args.kv_tokens)
                    self.assertEqual(
                        NemoChonkForCausalLM.get_max_tokens_all_users(
                            max_model_len=args.context, max_num_seqs=args.users
                        ),
                        budget,
                    )

    def test_service_matrix(self):
        # Admission and physical traces are independent under explicit controls.
        for extra, chunk, physical, width, mb in (
            ([], 4096, True, 16, 192),
            (["--users", "1"], 4096, True, 0, 96),
            (["--users", "8"], 4096, True, 4, 128),
            (["--users", "15"], 4096, True, 4, 128),
            (["--standin"], 2048, False, 0, 64),
            (["--device-penalties"], 2048, False, 4, 96),
            (["--prefix-slots", "2"], 2048, False, 0, 64),
            (["--context", "4095"], 2048, False, 16, 160),
            (["--context", "131073"], 2048, False, 16, 160),
            (["--kv-tokens", "589312"], 4096, True, 16, 192),
            (["--kv-tokens", "589313"], 2048, False, 4, 96),
            (["--chunk", "1791"], 1791, False, 4, 96),
            (["--chunk", "1792"], 1792, False, 16, 160),
            (["--chunk", "2048"], 2048, False, 16, 160),
            (["--chunk", "4096", "--no-prefill-4096"], 4096, False, 16, 160),
            (["--chunk", "2048", "--prefill-4096"], 2048, True, 16, 192),
            (["--pack-prefill", "8"], 4096, True, 8, 160),
            (["--pack-prefill", "4"], 4096, True, 4, 128),
            (["--pack-prefill", "0"], 4096, True, 0, 96),
            (["--trace-bytes", "64000000"], 2048, False, 0, 64),
            (["--trace-bytes", "96000000"], 2048, False, 4, 96),
            (["--trace-bytes", "128000000"], 4096, True, 4, 128),
            (["--trace-bytes", "160000000"], 4096, True, 4, 160),
            (["--trace-bytes", "192000000"], 4096, True, 16, 192),
            (["--pack-prefill", "16", "--trace-bytes", "160000000"], 2048, False, 16, 160),
        ):
            with self.subTest(flags=extra), TemporaryDirectory() as temp:
                low = options(extra)
                env, cmd = command(low, temp)
                self.assertEqual(
                    (low.chunk, low.prefill_4096, low.pack_prefill, low.trace_bytes),
                    (chunk, physical, width, mb * 1000000),
                )
                self.assertEqual(env.get("NEMO_PREFILL_CHUNK"), "4096" if physical else None)
                self.assertEqual(env["NEMO_PACK_PREFILL"], str(width))
                self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], str(chunk))

    def test_combined_packed_geometry(self):
        from . import check_packed

        with (
            patch(
                "sys.argv",
                ["check_packed", "goldens", "--dry-run", "--prefill-4096", "--chunk", "4096", "--pack-prefill", "16"],
            ),
            patch("builtins.print") as out,
        ):
            check_packed.main()
            low = options(json.loads(out.call_args.args[0])["flags"])
            self.assertEqual(
                (low.chunk, low.prefill_4096, low.pack_prefill, low.trace_bytes), (4096, True, 16, 192000000)
            )

    def test_spec_sweep_profile_matrix(self):
        from . import spec_sweep

        for extra, chunk, width, mb in (
            ([], 4096, 16, 192),
            (["--profile", "million"], 2048, 0, 64),
            (["--no-prefill-4096", "--chunk", "2048", "--pack-prefill", "4"], 2048, 4, 96),
        ):
            with (
                self.subTest(flags=extra),
                patch("sys.argv", ["spec_sweep", "goldens", "--dry-run", *extra]),
                patch("builtins.print") as out,
            ):
                spec_sweep.main()
                argv = json.loads(out.call_args.args[0])["flags"]
                self.assertIn("--prefill-4096" if chunk == 4096 else "--no-prefill-4096", argv)
                for key, value in (("--chunk", chunk), ("--pack-prefill", width), ("--trace-bytes", mb * 1000000)):
                    self.assertEqual(argv[argv.index(key) + 1], str(value))

    def test_1024_opt_in(self):
        base = [
            "--users",
            "8",
            "--context",
            "131072",
            "--chunk",
            "2048",
            "--kv-tokens",
            "524288",
            "--prefix-slots",
            "32",
        ]
        for extra, width, mb in (
            (base, 0, 80),
            ([*base, "--prefill-4096", "--chunk", "4096"], 0, 112),
            (["--users", "16"], 16, 208),
            (["--users", "16", "--chunk", "2048"], 16, 176),
            (["--users", "16", "--trace-bytes", "144000000"], 4, 144),
            (["--users", "16", "--pack-prefill", "8"], 8, 176),
        ):
            with self.subTest(extra=extra), TemporaryDirectory() as temp:
                low = options([*extra, "--prefill-1024"])
                self.assertEqual((low.pack_prefill, low.trace_bytes, low.ring_kib), (width, mb * 1000000, 149))
                env, cmd = command(low, temp)
                self.assertEqual(env["NEMO_PREFILL_1024"], "1")
                self.assertEqual(
                    json.loads(cmd[cmd.index("--additional-config") + 1])["tt"]["trace_region_size"], mb * 1000000
                )
                with TemporaryDirectory() as baseline:
                    control, _ = command(options(extra), baseline)
                self.assertEqual(control["NEMO_PREFILL_1024"], "0")
        for extra in ([*base, "--trace-bytes", "79999999"], ["--standin"]):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                options([*extra, "--prefill-1024"])

    def test_million_page_order(self):
        from ..tt.page_order import LAYOUTS
        from . import spec_sweep

        for layout in (None, *LAYOUTS):
            extra = ["--page-order", layout] if layout else []
            with (
                self.subTest(layout=layout),
                patch("sys.argv", ["spec_sweep", "goldens", "--dry-run", "--profile", "million", *extra]),
                patch("builtins.print") as out,
                TemporaryDirectory() as temp,
            ):
                spec_sweep.main()
                record = json.loads(out.call_args.args[0])
                low = options(record["flags"])
                self.assertEqual(low.page_order, layout)
                env, _ = command(low, temp)
                self.assertEqual(env["NEMO_PAGE_ORDER"], layout or "")
        for bad in (
            ["--context", "32768"],
            ["--users", "2", "--context", "1048576"],
            ["--standin", "--context", "1048576"],
        ):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                options([*bad, "--page-order", "xor"])

    def test_million_physical_override(self):
        from . import spec_sweep

        for extra, chunk, physical, mb in (
            ([], 2048, False, 64),
            (["--chunk", "4096"], 4096, False, 64),
            (["--prefill-4096"], 4096, True, 96),
            (["--prefill-4096", "--chunk", "4096", "--trace-bytes", "96000000"], 4096, True, 96),
        ):
            with (
                self.subTest(flags=extra),
                patch("sys.argv", ["spec_sweep", "goldens", "--dry-run", "--profile", "million", *extra]),
                patch("builtins.print") as out,
                TemporaryDirectory() as temp,
            ):
                spec_sweep.main()
                record = json.loads(out.call_args.args[0])
                self.assertEqual(record["physical_slots"], 1048608)
                self.assertEqual(record["kv_bytes_per_chip"], 6711091200)
                self.assertEqual(record["points"][0]["length"], 1048448)
                low = options(record["flags"])
                self.assertEqual((low.users, low.context, low.kv_tokens), (1, 1048576, 1048576))
                self.assertEqual((low.chunk, low.prefill_4096, low.pack_prefill), (chunk, physical, 0))
                self.assertEqual(low.trace_bytes, mb * 1000000)
                self.assertTrue(low.device_prefill)
                env, cmd = command(low, temp)
                self.assertEqual(env.get("NEMO_PREFILL_CHUNK"), "4096" if physical else None)
                self.assertEqual(cmd[cmd.index("--max-num-batched-tokens") + 1], str(chunk))

    def test_parser_cache_switch(self):
        parser = argparse.ArgumentParser()
        settings(parser, users=4, context=8192)
        for switches in ([], ["--no-parser-cache"]):
            self.assertEqual(options(flags(parser.parse_args(switches))).no_parser_cache, bool(switches))

    def test_prefill_sampling_policy(self):
        for switch, active in (([], True), (["--device-prefill"], True), (["--no-device-prefill"], False)):
            for policy in ("host", "auto"):
                p = argparse.ArgumentParser()
                settings(p, users=4, context=4096)
                args = options(flags(p.parse_args(["--seeded-sampling-policy", policy, *switch])))
                with TemporaryDirectory() as temp:
                    env, argv = command(args, temp)
                self.assertEqual(env["NEMO_DEVICE_PREFILL"], str(int(active)))
                tt = json.loads(argv[argv.index("--additional-config") + 1])["tt"]
                self.assertEqual(tt["sample_on_device_mode"], "all" if active else "decode_only")
                self.assertEqual(tt["seeded_sampling_policy"], policy)
        with patch("sys.stderr"):
            for flags_in in (
                ["--standin"],
                ["--device-penalties"],
                ["--dev-mode", "--audit-prefix-pages", "dummy", "--prefix-slots", "2"],
            ):
                self.assertFalse(options(flags_in).device_prefill)
                self.assertFalse(options(["--no-device-prefill", *flags_in]).device_prefill)
                with self.assertRaises(SystemExit):
                    options(["--device-prefill", *flags_in])

    def test_interleave_config(self):
        p = argparse.ArgumentParser()
        settings(p, users=16, context=32896)
        for pair in (None, [1, 4], [2, 4], [2, 1]):
            extra = ["--interleave", *map(str, pair)] if pair else []
            args = options(flags(p.parse_args(extra)))
            self.assertEqual(args.interleave, pair)
            with TemporaryDirectory() as temp:
                _, cmd = command(args, temp)
            tt = json.loads(cmd[cmd.index("--additional-config") + 1])["tt"]
            if pair:
                self.assertEqual(tt["decode_interleave_prefill_steps"], pair[0])
                self.assertEqual(tt["decode_interleave_decode_steps"], pair[1])
            else:
                self.assertNotIn("decode_interleave_prefill_steps", tt)
                self.assertNotIn("decode_interleave_decode_steps", tt)
            self.assertNotIn("decode_interleave_enabled", tt)
        with patch("sys.stderr"):
            for invalid in (["0", "4"], ["2", "-1"], ["1"], ["x", "1"]):
                with self.assertRaises(SystemExit):
                    options(["--interleave", *invalid])

    def test_automatic_trace_selection(self):
        p = argparse.ArgumentParser()
        settings(p, users=16, context=32896)
        for extra, width, trace in (
            ([], 4, 96000000),
            (["--pack-prefill", "0"], 0, 64000000),
            (["--pack-prefill", "8"], 8, 128000000),
            (["--pack-prefill", "16"], 16, 160000000),
            (["--trace-bytes", "160000000"], 4, 160000000),
            (["--users", "2"], 0, 64000000),
            (["--trace-bytes", "64000000"], 0, 64000000),
            (["--trace-bytes", "96000000"], 4, 96000000),
            (["--trace-bytes", "128000000"], 4, 128000000),
            (["--users", "4", "--pack-prefill", "4", "--trace-bytes", "64000000"], 4, 64000000),
            (["--pack-prefill", "0", "--trace-bytes", "128000000"], 0, 128000000),
        ):
            low = options(flags(p.parse_args(extra)))
            self.assertEqual((low.pack_prefill, low.trace_bytes), (width, trace))
        self.assertEqual(options(["--standin"]).pack_prefill, 0)
        with patch("sys.stderr"):
            for extra in (["--users", "8"], ["--prefix-slots", "2"], ["--standin"]):
                with self.assertRaises(SystemExit):
                    options(["--users", "16", "--pack-prefill", "16", *extra])

    def test_http_wrappers_resolve_like_launch(self):
        from . import api_diagnostics, check_api, check_long, check_model, check_penalty_server, check_prefix, evaluate

        class Captured(Exception):
            pass

        def resolve(module, *argv):
            with (
                patch("sys.argv", [module.__name__, *argv]),
                patch.object(module, "server", side_effect=Captured) as call,
                self.assertRaises(Captured),
            ):
                module.main()
            return options(call.call_args.args[0])

        with (
            patch.object(evaluate, "gpqa_prompt_lengths", return_value=[78, 263]),
            patch.object(check_model.torch, "set_num_threads"),
            patch.object(check_api.subprocess, "check_output", return_value=check_api.SUITE),
            patch.object(check_long, "load_turns", return_value=[{}, {}]),
        ):
            for module, argv in (
                (evaluate, ["gpqa10", "--chunk", "128", "--kv-tokens", "524288"]),
                (evaluate, ["swe100", "--swe-python", "python", "--chunk", "128", "--prefix-slots", "0"]),
                (check_model, ["goldens"]),
                (check_api, ["home"]),
                (api_diagnostics, []),
                (check_penalty_server, []),
            ):
                with self.subTest(module=module.__name__, args=argv):
                    args = resolve(module, *argv, "--users", "16", "--context", "73728")
                    self.assertEqual((args.kv_tokens, args.pack_prefill, args.trace_bytes), (524288, 4, 96000000))
                    self.assertEqual(args.device_prefill, module is not check_penalty_server)
                    self.assertEqual(resolve(module, *argv, "--interleave", "1", "4").interleave, [1, 4])
                    self.assertFalse(resolve(module, *argv, "--no-device-prefill").device_prefill)
                    if module is not check_penalty_server:
                        self.assertTrue(resolve(module, *argv, "--device-prefill").device_prefill)
                    explicit = resolve(
                        module, *argv, "--users", "16", "--kv-tokens", "526336", "--trace-bytes", "64000000"
                    )
                    self.assertEqual(
                        (explicit.kv_tokens, explicit.pack_prefill, explicit.trace_bytes), (526336, 0, 64000000)
                    )
            for module, argv, slots in (
                (evaluate, ["swe10", "--swe-python", "python", "--prefix-slots", "16", "--chunk", "128"], 16),
                (check_prefix, ["goldens"], 2),
                (check_long, ["--load-log", "replies", "--replay-only"], 16),
            ):
                with self.subTest(module=module.__name__):
                    args = resolve(module, *argv, "--users", "16", "--context", "73728")
                    self.assertEqual((args.kv_tokens, args.pack_prefill, args.trace_bytes), (524288, 0, 64000000))
                    self.assertTrue(args.device_prefill)
                    self.assertEqual(resolve(module, *argv, "--interleave", "2", "4").interleave, [2, 4])
                    self.assertTrue(resolve(module, *argv, "--device-prefill").device_prefill)
                    self.assertFalse(resolve(module, *argv, "--no-device-prefill").device_prefill)
                    self.assertEqual(args.prefix_slots, slots)
                    self.assertTrue(args.prefix_prompt_only)

    def test_gpqa_context_budget(self):
        from . import evaluate

        class Captured(Exception):
            pass

        for task, longest in (("gpqa10", 263), ("gpqa198", 2831)):
            minimum = 65536 + longest
            with (
                self.subTest(task=task),
                patch.object(evaluate, "gpqa_prompt_lengths", return_value=[78, longest]),
                patch.object(evaluate, "server", side_effect=Captured) as call,
            ):
                with (
                    patch("sys.argv", ["evaluate", task, "--context", str(minimum - 1)]),
                    patch("sys.stderr"),
                    self.assertRaises(SystemExit) as rejected,
                ):
                    evaluate.main()
                self.assertEqual(rejected.exception.code, 2)
                call.assert_not_called()
                with (
                    patch("sys.argv", ["evaluate", task, "--context", str(minimum)]),
                    self.assertRaises(Captured),
                ):
                    evaluate.main()
                call.assert_called_once()

    def test_gpqa_long_socket_timeout(self):
        from . import evaluate

        for task in ("gpqa10", "gpqa198"):
            args = argparse.Namespace(task=task, users=16)
            with self.subTest(task=task), patch.object(evaluate.subprocess, "run") as run:
                evaluate.harness(args, "http://localhost:1")
                run.assert_called_once()
                cmd = run.call_args.args[0]
                self.assertEqual(cmd[2], task)
                self.assertEqual(cmd[cmd.index("--workers") + 1], "16")
                self.assertNotIn("--max-tokens", cmd)
                self.assertTrue(run.call_args.kwargs["check"])
                if task == "gpqa198":
                    self.assertEqual(cmd.count("--timeout"), 1)
                    self.assertEqual(cmd[cmd.index("--timeout") + 1], "1800")
                else:
                    self.assertNotIn("--timeout", cmd)

    def test_eval_task_profiles(self):
        from . import evaluate

        class Captured(Exception):
            pass

        def capture(task, *extra):
            argv = ["evaluate", task, *extra]
            if task.startswith("swe"):
                argv.extend(["--swe-python", "python"])
            with (
                patch("sys.argv", argv),
                patch.object(evaluate, "gpqa_prompt_lengths", return_value=[78, 2831]),
                patch.object(evaluate, "server", side_effect=Captured) as server,
                self.assertRaises(Captured),
            ):
                evaluate.main()
            flags = server.call_args.args[0]
            for name in ("--users", "--context", "--kv-tokens", "--chunk", "--pack-prefill", "--trace-bytes"):
                self.assertEqual(flags.count(name), 1)
            self.assertEqual("--log-token-ids" in flags, task in ("swe-short", "swe-easy", "swe-hard"))
            return options(flags)

        self.assertEqual(capture("gpqa198", "--shared-w1", "2").shared_w1, 2)
        self.assertEqual(capture("swe100", "--shared-w1", "0").shared_w1, 0)

        for task in ("swe-easy", "swe-hard", "swe-short", "swe10", "swe100", "gpqa10", "gpqa198", "probe"):
            with self.subTest(task=task):
                cfg = capture(task)
                profile = (
                    cfg.users,
                    cfg.context,
                    cfg.kv_tokens,
                    cfg.chunk,
                    cfg.prefix_slots,
                    cfg.pack_prefill,
                    cfg.prefill_1024,
                    cfg.prefill_4096,
                    cfg.trace_bytes,
                )
                if task.startswith("swe"):
                    self.assertEqual(profile, (8, 131072, 524288, 2048, 32, 0, True, False, 80000000))
                    self.assertTrue(cfg.prefix_prompt_only)
                elif task.startswith("gpqa"):
                    self.assertEqual(profile, (16, 73728, 589312, 4096, 0, 16, False, True, 192000000))
                else:
                    self.assertEqual(profile, (4, 73728, 294912, 128, 0, 4, False, False, 96000000))
                self.assertTrue(cfg.device_prefill)
                self.assertFalse(CacheSize(cfg.kv_tokens, cfg.users).compact)
        for args in (["--trace-bytes", "64000000"], ["--no-prefill-1024"], ["--chunk", "128"]):
            cfg = capture("swe-short", *args)
            self.assertEqual((cfg.prefill_1024, cfg.prefix_slots, cfg.trace_bytes), (False, 32, 64000000))
        for task, mb in (("swe100", 96), ("swe-short", 96), ("gpqa10", 208), ("gpqa198", 208)):
            self.assertFalse(capture(task).prefill_256)
            cfg = capture(task, "--prefill-256")
            self.assertEqual((cfg.prefill_256, cfg.trace_bytes), (True, mb * 1000000))
        limited = capture("swe100", "--prefill-256", "--trace-bytes", "80000000")
        self.assertTrue(limited.prefill_256)
        self.assertFalse(limited.prefill_1024)
        self.assertEqual(capture("swe100", "--prefix-slots", "0").prefix_slots, 0)
        self.assertEqual(capture("swe100", "--chunk", "16").prefix_slots, 0)
        self.assertEqual(capture("swe100", "--pack-prefill", "4").prefix_slots, 0)
        self.assertEqual(capture("swe100", "--kv-tokens", "589312").prefix_slots, 0)
        self.assertEqual(capture("swe-short", "--prefill-4096").trace_bytes, 112000000)
        self.assertEqual(capture("gpqa10", "--prefix-slots", "16").kv_tokens, 524288)
        with patch("sys.stderr"), self.assertRaises(SystemExit):
            capture("swe100", "--trace-bytes", "64000000", "--prefill-1024")

    def test_long_launch_flags(self):
        from . import evaluate

        class Captured(Exception):
            pass

        gpqa = ["gpqa198", "--users", "16", "--context", "73728", "--kv-tokens", "589312"]
        swe = [
            "swe100",
            "--users",
            "8",
            "--context",
            "131072",
            "--kv-tokens",
            "524288",
            "--prefix-slots",
            "32",
            "--swe-python",
            "python",
            "--swe-images",
            "images.json",
        ]
        for args, chunk, width, physical, mb in (
            (gpqa, 2048, 16, False, 160),
            (gpqa, 4096, 16, True, 192),
            ([*gpqa, "--pack-prefill", "4", "--no-prefill-4096", "--trace-bytes", "96000000"], 2048, 4, False, 96),
            ([*swe, "--no-prefill-1024"], 2048, 0, False, 64),
            ([*swe, "--prefill-1024"], 2048, 0, False, 80),
            ([*swe, "--no-prefill-1024"], 4096, 0, False, 64),
            ([*swe, "--prefill-4096", "--no-prefill-1024"], 4096, 0, True, 96),
        ):
            with (
                self.subTest(flags=args, chunk=chunk),
                patch("sys.argv", ["evaluate", *args, "--chunk", str(chunk)]),
                patch.object(evaluate, "gpqa_prompt_lengths", return_value=[78, 2831]),
                patch.object(evaluate, "server", side_effect=Captured) as call,
                self.assertRaises(Captured),
            ):
                evaluate.main()
            argv = call.call_args.args[0]
            for name, value in (("--chunk", chunk), ("--trace-bytes", mb * 1000000), ("--pack-prefill", width)):
                self.assertEqual(argv.count(name), 1)
                self.assertEqual(argv[argv.index(name) + 1], str(value))
            self.assertEqual(argv.count("--prefill-4096"), int(physical))
            self.assertEqual(argv.count("--no-prefill-4096"), int(not physical))
            cfg = options(argv)
            self.assertEqual(cfg.prefill_1024, "--prefill-1024" in args)
            self.assertTrue(cfg.device_prefill)
            self.assertEqual(cfg.prefix_prompt_only, args[0] == "swe100")
            self.assertTrue(cfg.device_seeded_companions)

    def test_middle_profile(self):
        from . import check_packed

        with (
            patch("sys.argv", ["check_packed", "goldens", "--dry-run", "--pack-prefill", "8"]),
            patch("builtins.print") as output,
        ):
            check_packed.main()
            record = json.loads(output.call_args.args[0])
            launch = options(record["flags"])
            self.assertEqual(
                (launch.users, launch.pack_prefill, launch.trace_bytes, launch.kv_tokens), (16, 8, 128000000, 526336)
            )
            self.assertEqual([pt["users"] for pt in record["points"]], [1, 8, 16])

    def test_wide_profile(self):
        from . import check_packed

        with (
            patch("sys.argv", ["check_packed", "goldens", "--dry-run", "--pack-prefill", "16"]),
            patch("builtins.print") as output,
        ):
            check_packed.main()
            launch = options(json.loads(output.call_args.args[0])["flags"])
            self.assertEqual((launch.pack_prefill, launch.trace_bytes), (16, 160000000))
        with TemporaryDirectory() as temp:
            log = Path(temp) / "steps.jsonl"
            log.write_text(
                "".join(
                    json.dumps(dict(step="prefill", starts=[0] * n, packed_rows=n, packed_groups=k)) + "\n"
                    for n, k in [(15, 4), (14, 1), (4, 1)]
                )
            )
            result = check_packed.groups(log, 0)
            self.assertEqual((result["packed_groups"], result["wide_groups"]), (6, 1))

    def test_profile_sampling_overrides(self):
        from . import check_packed, spec_sweep

        for module in (check_packed, spec_sweep):
            for extra, device in (([], True), (["--device-prefill"], True), (["--no-device-prefill"], False)):
                with (
                    self.subTest(module=module.__name__, args=extra),
                    patch(
                        "sys.argv",
                        [
                            module.__name__,
                            "goldens",
                            "--dry-run",
                            *extra,
                            "--seeded-sampling-policy",
                            "host",
                            "--interleave",
                            "1",
                            "4",
                        ],
                    ),
                    patch("builtins.print") as output,
                ):
                    module.main()
                    profile = json.loads(output.call_args.args[0])
                    launch = options(profile["flags"])
                    self.assertEqual(launch.device_prefill, device)
                    self.assertEqual(launch.seeded_sampling_policy, "host")
                    self.assertEqual(launch.interleave, [1, 4])

    def test_model_direct_budget(self):
        from . import check_model

        class Captured(Exception):
            pass

        for extra, expected in (([], "64000000"), (["--trace-bytes", "128000000"], "128000000")):
            with (
                patch("sys.argv", ["check_model", "goldens", "--users", "16", "--direct", *extra]),
                patch.object(check_model.torch, "set_num_threads"),
                patch.object(check_model.subprocess, "run", side_effect=Captured) as call,
                self.assertRaises(Captured),
            ):
                check_model.main()
            argv = call.call_args.args[0]
            self.assertEqual(argv[argv.index("--trace-bytes") + 1], expected)
            self.assertNotIn("--pack-prefill", argv)

    def test_worker_budget(self):
        benchmark = argparse.ArgumentParser()
        ring_option(benchmark)
        p = argparse.ArgumentParser()
        settings(p, context=4096)
        for args, kib, size in (
            ([], 149, 1378400),
            (["--ring-kib", "149"], 149, 1378400),
            (["--ring-kib", "101"], 101, 1427552),
            (["--ring-kib", "133"], 133, 1394784),
            (["--ring-kib", "69"], 69, 1460320),
        ):
            values = benchmark.parse_args(args)
            self.assertEqual(worker_l1_size(values.ring_kib), size)
            low = options(flags(p.parse_args(args)))
            self.assertEqual(low.ring_kib, kib)
            self.assertEqual(low.trace_bytes, 64000000)
            with TemporaryDirectory() as temp:
                _, cmd = command(low, temp)
                tt = json.loads(cmd[cmd.index("--additional-config") + 1])["tt"]
                self.assertEqual(tt["worker_l1_size"], size)

    def test_too_small(self):
        with self.assertRaises(ValueError):
            worker_l1_size(32)
