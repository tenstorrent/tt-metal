# SPDX-License-Identifier: Apache-2.0
"""Check every public command against the destination parser without a device."""

import argparse
import importlib
import unittest
from pathlib import Path
from unittest.mock import patch

from ..tt.cache_size import feature_flags
from . import launch, offline, release, spec_sweep
from .profiles import CONVERSATION, EXTENDED, MILLION, PROFILES
from .sweep import flags


def parsed(module, args):
    """Stop harnesses at argument parsing before they load external inputs."""
    harness = importlib.import_module("." + module, __package__)
    parse = argparse.ArgumentParser.parse_args

    class Parsed(Exception):
        pass

    def capture(parser):
        raise Parsed(parse(parser, args))

    with patch.object(argparse.ArgumentParser, "parse_args", capture):
        try:
            harness.main()
        except Parsed as result:
            return result.args[0]
    raise AssertionError("parser was never called")


class Release(unittest.TestCase):
    def test_default(self):
        args = release.options([])
        self.assertEqual((args.action, args.profile), ("serve", "standard"))
        for action in (*release.GPQA, *release.SWE):
            for historical in ("--baseline", "--candidate", "--tuned"):
                self.assertEqual(
                    release.options([action, historical]).profile,
                    "conversation" if action in release.SWE else "standard",
                )
            self.assertEqual(release.options([action]).profile, "extended" if action in release.SWE else "conversation")
        for flag in ("--candidate", "--tuned"):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                release.options(["--baseline", flag])
        for name, profile in PROFILES.items():
            module, argv = release.command(release.options(["serve", "--profile", name]))
            self.assertEqual(module, "launch")
            switches = [v for v in argv if v.startswith("--")]
            self.assertEqual(len(set(switches)), len(switches))
            opt = launch.options(argv)
            self.assertEqual(
                (opt.users, opt.context, opt.kv_tokens, opt.prefix_slots),
                (profile.users, profile.context, profile.kv, profile.snapshots),
            )
            self.assertEqual(
                (opt.expert_read, opt.short_read, opt.expert_read_2048), ("half_both", "carry-low", "medium_replica")
            )
            self.assertEqual((opt.sample_region, opt.gdp_gains), (64, 2))
            self.assertTrue(opt.stripe_decode and opt.overlap_decode and opt.local_plans and opt.early_experts)
            self.assertEqual(opt.gdp_transport, "wave64_lag_compact_x24")
            self.assertEqual(opt.batch_transfer, 10 if profile.users == 16 else None)
            self.assertEqual(bool(opt.prefix_inline and opt.prefix_reserve), bool(profile.snapshots))
            self.assertEqual(bool(opt.pack_join and opt.cohort_decode and opt.cold_finish), name == "standard")
            self.assertEqual(
                (opt.protect_gdp, opt.million_scan),
                ("half", "fused_twin_adjacent") if name == "million" else (None, None),
            )

    def test_sparse_relay_layout(self):
        for name, profile in PROFILES.items():
            for tuned in (False, True):
                opt = launch.options(profile.server(tuned=tuned))
                env = launch.weight_environment(opt)
                with self.subTest(profile=name, tuned=tuned):
                    self.assertEqual(env["NEMO_SPARSE_WAVES"], "32" if name in ("standard", "conversation") else "0")
                    if profile == EXTENDED:
                        self.assertEqual(env["NEMO_SPARSE_EXPERTS"], "48")
                        self.assertEqual(env["NEMO_BATCH_ROUTE"], "both14")
                        if not tuned:
                            self.assertIsNone(opt.sparse_waves)

    def test_gpqa_budget(self):
        from .evaluate import task_defaults

        for profile, cap in (("standard", 65536), ("conversation", 122880)):
            for action in release.GPQA:
                mod, command = release.command(release.options([action, "--profile", profile]))
                obj = parsed(mod, command)
                task_defaults(obj)
                self.assertEqual(obj.gpqa_cap, cap)
                self.assertLessEqual(2831 + obj.gpqa_cap, obj.context)
                from . import evaluate

                with patch.object(evaluate.subprocess, "run") as run:
                    evaluate.harness(obj, "http://localhost:1")
                cmd = run.call_args.args[0]
                if profile == "conversation":
                    self.assertEqual(cmd[cmd.index("--max-tokens") + 1], "122880")
                else:
                    self.assertNotIn("--max-tokens", cmd)

    def test_concurrent(self):
        opt = release.options(["accuracy", "--concurrent", "prior"])
        mod, cmd = release.command(opt)
        self.assertEqual(mod, "offline")
        _, test = offline.resolve(cmd)
        self.assertEqual(test[test.index("--concurrent") + 1], str(Path("prior").resolve()))
        for action in (["prompt"], ["accuracy", "--profile", "million"], ["accuracy", "--profile", "conversation"]):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                release.options([*action, "--concurrent", "prior"])

    def test_shapes(self):
        for profile in PROFILES.values():
            opt = launch.options(profile.server(baseline=True))
            self.assertTrue(opt.dual and opt.shadow_v and opt.overlap_decode and opt.stripe_decode and opt.batch_unpack)
            self.assertEqual(opt.shared_w1, 0)
            self.assertTrue(opt.row_decode and opt.early_experts and opt.short_projection and opt.rolling_gdp)
            self.assertEqual(opt.stage_input, 6)
            self.assertEqual(opt.expert_read, "prefix32")
            self.assertEqual(opt.short_read, "full64_late2")
            self.assertEqual(opt.route_input, 2 if profile.users == 16 else None)
            self.assertEqual(opt.early_tp, 5 if profile.users == 16 else None)
            self.assertEqual(opt.split_expansion, 16 if profile.users == 16 else None)
            self.assertEqual(opt.gdp_transport, "wave64")
            self.assertEqual(opt.gate_fraction, 3)
            self.assertEqual(opt.rms_scale, "both")
            self.assertEqual(opt.ring_kib, 149)
            self.assertEqual(bool(opt.reuse_mixed), profile.users == 16)
            self.assertEqual(bool(opt.four_scatter), opt.users == 16)
            self.assertEqual(opt.batch_route, "both14" if profile.users == 16 else None)
            self.assertEqual(bool(opt.deep_experts), profile.users == 16)
            self.assertEqual(bool(opt.retain_batch), profile.users == 16)
            self.assertEqual(opt.batch_projection, "row12" if profile.users == 16 else None)
            self.assertEqual(opt.protect_gdp, "half" if profile == MILLION else None)
            self.assertEqual(opt.million_scan, "paired_adjacent" if profile == MILLION else None)
            self.assertEqual(opt.tp_history, 8 if profile == MILLION else None)
            self.assertEqual(launch.weight_environment(opt).get("NEMO_TP_HISTORY"), "8" if profile == MILLION else None)
            self.assertEqual((opt.users, opt.context, opt.kv_tokens), (profile.users, profile.context, profile.kv))
            self.assertEqual(opt.prefix_slots, profile.snapshots)
            self.assertEqual(bool(opt.bf16_million), profile == MILLION)
            self.assertEqual(bool(opt.conversation_pool), profile in (CONVERSATION, EXTENDED))
            self.assertEqual(profile.arena.slots, profile.kv + profile.users * 32)
            self.assertFalse(profile.arena.compact)

    def test_turns_scheduler_features(self):
        from .check_turns import server_flags

        for name in release.SESSIONS:
            for inline in (False, True):
                for reserve in (False, True):
                    mod, cmd = release.command(release.options(["turns", "--profile", name, "--load-log", "/example"]))
                    cmd = [x for x in cmd if x not in ("--prefix-inline", "--prefix-reserve")]
                    if inline:
                        cmd.append("--prefix-inline")
                    if reserve:
                        cmd.append("--prefix-reserve")
                    args = parsed(mod, cmd)
                    flags = server_flags(args)
                    opt = launch.options(flags)
                    self.assertEqual(
                        (opt.prefix_slots, opt.prefix_consumed, opt.prefix_inline, opt.prefix_reserve),
                        (32, True, inline, reserve),
                    )
                    for flag in ("--prefix-inline", "--prefix-reserve", "--prefix-consumed", "--prefix-slots"):
                        self.assertEqual(flags.count(flag), int(bool(getattr(opt, flag[2:].replace("-", "_")))))

    def test_supplemental_replays(self):
        for profile in release.SESSIONS:
            mod, cmd = release.command(release.options(["tool-replay", "--profile", profile]))
            self.assertEqual((mod, cmd[0]), ("offline", "session"))
            self.assertEqual(cmd[-2:], ["--limit", "720"])
            self.assertEqual(
                [Path(p).name for p in cmd[cmd.index("--") + 1 : -2]],
                ["tool-reply", "tool-control", "stagger-0", "short", "long_32768", "agent_33811"],
            )
        opt = release.options(["horizon"])
        self.assertEqual(opt.profile, "extended")
        mod, cmd = release.command(opt)
        self.assertEqual(
            (mod, cmd[0], Path(cmd[-2]).name, cmd[-1]), ("offline", "session", "long_245248", "--check-buckets")
        )

    def test_horizon_tail(self):
        mod, cmd = release.command(release.options(["horizon-tail"]))
        self.assertEqual((mod, cmd[0], Path(cmd[-3]).name), ("offline", "session", "long_245248"))
        self.assertEqual(cmd[-2:], ["--check-buckets", "--horizon-tail"])

    def test_extended_session(self):
        self.assertEqual(EXTENDED.context, 245760)
        self.assertEqual(EXTENDED.kv, 983040)
        self.assertEqual(EXTENDED.snapshots, 32)
        for name in ("conversation", "extended"):
            mod, cmd = release.command(release.options(["accuracy", "--profile", name, "--load-log", "/example"]))
            self.assertEqual((mod, cmd[0]), ("offline", "session"))
            self.assertIn("--turn-count", cmd)
            self.assertEqual(cmd[cmd.index("--turn-count") + 1], "5")
            self.assertEqual("--extended-route" in cmd, name == "extended")
        for action in ("accuracy", "serve", "turns", "stagger", *release.SWE):
            self.assertIn("extended", release.ACTIONS[action])

    def test_inline_checkpoint(self):
        argv = CONVERSATION.server(baseline=True) + ["--prefix-inline"]
        opt = launch.options(argv)
        self.assertIn("--prefix-inline", feature_flags(opt))
        for unsupported in (
            release.STANDARD.server(baseline=True),
            MILLION.server(baseline=True),
            CONVERSATION.server(baseline=True) + ["--prefix-tail"],
        ):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                launch.options(unsupported + ["--prefix-inline"])

    def test_tall_projection(self):
        for profile in (CONVERSATION, release.STANDARD):
            opt = launch.options(
                profile.server(baseline=True) + ["--batch-projection", "row12_tall", "--batch-attention-depth", "4"]
            )
            env = launch.weight_environment(opt)
            self.assertEqual(env["NEMO_BATCH_PROJECTION"], "row12_tall")
            self.assertEqual(env["NEMO_BATCH_ATTENTION_DEPTH"], "4")
            argv = flags(opt) + feature_flags(opt)
            if profile.snapshots:
                argv += ["--prefix-slots", str(profile.snapshots)]
            self.assertEqual(launch.options(argv).batch_attention_depth, 4)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            launch.options(MILLION.server(baseline=True) + ["--batch-attention-depth", "4"])

    def test_batch_transfer(self):
        for profile in (CONVERSATION, EXTENDED, release.STANDARD):
            base = profile.server(candidate=True)
            self.assertEqual(launch.weight_environment(launch.options(base))["NEMO_BATCH_TRANSFER"], "0")
            for transfer in ("1", "2", "4", "6", "8", "10", "12", "14"):
                opt = launch.options(base + ["--batch-transfer", transfer])
                args = flags(opt) + feature_flags(opt)
                if profile.snapshots:
                    args += ["--prefix-slots", str(profile.snapshots)]
                worker = launch.weight_environment(launch.options(args))
                self.assertEqual(worker["NEMO_BATCH_TRANSFER"], transfer)
                self.assertEqual(worker["NEMO_BATCH_IDLE"], "2")
        standard = release.STANDARD.server(candidate=True)
        for base, mode in (
            (standard, "3"),
            (standard, "15"),
            (MILLION.server(candidate=True), "2"),
            (release.STANDARD.server(baseline=True), "2"),
            (["both" if v == "both14" else v for v in standard], "6"),
            ([v for v in standard if v != "--deep-experts"], "2"),
        ):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                launch.options(base + ["--batch-transfer", mode])

    def test_inactive_rows_and_short_gdp(self):
        for profile in (CONVERSATION, EXTENDED, release.STANDARD, MILLION):
            basic = profile.server(baseline=True)
            env = launch.weight_environment(launch.options(basic))
            self.assertEqual(env["NEMO_BATCH_IDLE"], "0")
            self.assertEqual(env["NEMO_GDP_SHORT"], "control")
            for mode in ("lag", "fold"):
                extra = ["--gdp-short", mode]
                if profile != MILLION:
                    extra += ["--batch-idle", "2", "--batch-startup", "3", "--batch-stage", "1"]
                opt = launch.options(basic + extra)
                args = flags(opt) + feature_flags(opt)
                if profile.snapshots:
                    args += ["--prefix-slots", str(profile.snapshots)]
                active = launch.weight_environment(launch.options(args))
                self.assertEqual(active["NEMO_BATCH_IDLE"], "0" if profile == MILLION else "2")
                self.assertEqual(active["NEMO_GDP_SHORT"], mode)
        standard = release.STANDARD.server(baseline=True)
        for args in [
            list(x for x in standard if x != "--short-projection") + ["--gdp-short", "fold"],
            standard + ["--batch-idle", "3"],
            MILLION.server(baseline=True) + ["--batch-idle", "2"],
            list(x for x in standard if x != "--deep-experts") + ["--batch-idle", "2"],
        ]:
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                launch.options(args)

    def test_gdp_gains(self):
        for profile in (release.STANDARD, CONVERSATION, EXTENDED, MILLION):
            base = profile.server(candidate=True)
            for ports in (0, 1, 2):
                opts = launch.options(base + (["--gdp-gains", str(ports)] if ports else []))
                args = flags(opts) + feature_flags(opts)
                if profile.snapshots:
                    args += ["--prefix-slots", str(profile.snapshots)]
                self.assertEqual(launch.weight_environment(launch.options(args))["NEMO_GDP_GAINS"], str(ports))
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            launch.options(["--gdp-gains", "1"])
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            launch.options(release.STANDARD.server(candidate=True) + ["--gdp-gains", "3"])

    def test_sample_region(self):
        import os
        from types import SimpleNamespace

        from ..tt.dispatch import configure_sampler

        sampler = SimpleNamespace()
        for profile in (release.STANDARD, CONVERSATION, EXTENDED, MILLION):
            for region in (64, 128, 0):
                opt = launch.options(
                    profile.server(baseline=True) + (["--sample-region", str(region)] if region else [])
                )
                args = flags(opt) + feature_flags(opt)
                if profile.snapshots:
                    args += ["--prefix-slots", str(profile.snapshots)]
                env = launch.weight_environment(launch.options(args))
                self.assertEqual(env["NEMO_SAMPLE_REGION"], str(region))
                with patch.dict(os.environ, env):
                    configure_sampler(sampler)
                self.assertEqual(
                    (sampler.region, sampler.score_first, sampler.rotate), (region or 128, bool(region), bool(region))
                )
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            launch.options(release.STANDARD.server(baseline=True) + ["--sample-region", "32"])
        with self.assertRaises(ValueError), patch.dict(os.environ, NEMO_SAMPLE_REGION="32"):
            configure_sampler(sampler)

    def test_vocab(self):
        for profile in (release.STANDARD, CONVERSATION, EXTENDED, MILLION):
            opts = launch.options(profile.server(baseline=True))
            self.assertEqual(launch.weight_environment(opts)["NEMO_VOCAB_STREAM"], "control")
            for mode in ("split", "short", "narrow"):
                opt = launch.options(profile.server(baseline=True) + ["--vocab-stream", mode])
                args = flags(opt) + feature_flags(opt)
                if profile.snapshots:
                    args += ["--prefix-slots", str(profile.snapshots)]
                self.assertEqual(launch.weight_environment(launch.options(args))["NEMO_VOCAB_STREAM"], mode)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            launch.options(release.STANDARD.server(baseline=True) + ["--vocab-stream", "fake"])

    def test_batch_schedules(self):
        extra = ["--batch-stage", "1", "--batch-startup", "3", "--batch-return", "15"]
        for profile in (CONVERSATION, EXTENDED, release.STANDARD):
            opt = launch.options(profile.server(baseline=True) + extra)
            args = flags(opt) + feature_flags(opt)
            if profile.snapshots:
                args += ["--prefix-slots", str(profile.snapshots)]
            env = launch.weight_environment(launch.options(args))
            for key, value in (("STAGE", 1), ("STARTUP", 3), ("RETURN", 15)):
                self.assertEqual(env["NEMO_BATCH_" + key], str(value))
        for argv in [
            MILLION.server(baseline=True) + extra,
            release.STANDARD.server(baseline=True) + extra + ["--route-input", "6"],
            release.STANDARD.server(baseline=True) + extra + ["--batch-return", "16"],
            release.STANDARD.server(baseline=True) + extra + ["--batch-stage", "3"],
            release.STANDARD.server(baseline=True) + extra + ["--batch-startup", "4"],
        ]:
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                launch.options(argv)

    def test_dense_address(self):
        for profile in (release.STANDARD, MILLION):
            for mode in ("1", "9", "18"):
                opt = launch.options(profile.server(baseline=True) + ["--dense-pipeline", mode, "--dense-alias"])
                self.assertIn("--dense-alias", flags(opt))
                disabled = launch.options(
                    profile.server(baseline=True) + ["--dense-pipeline", mode, "--no-dense-alias"]
                )
                self.assertIn("--no-dense-alias", flags(disabled))
                self.assertEqual(launch.weight_environment(disabled)["NEMO_DENSE_ALIAS"], "0")
                self.assertEqual(launch.weight_environment(opt)["NEMO_DENSE_ALIAS"], "1")
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            launch.options(["--dense-alias"])

    def test_dense_pipeline(self):
        for profile in (release.STANDARD, CONVERSATION, EXTENDED, MILLION):
            for mode in ("1", "9", "18"):
                opt = launch.options(profile.server(baseline=True) + ["--dense-pipeline", mode])
                args = flags(opt) + feature_flags(opt)
                if profile.snapshots:
                    args += ["--prefix-slots", str(profile.snapshots)]
                self.assertEqual(launch.weight_environment(launch.options(args))["NEMO_DENSE_PIPELINE"], mode)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            launch.options(release.STANDARD.server(baseline=True) + ["--dense-pipeline", "19"])

    def test_shared_reader_queue(self):
        for profile in (CONVERSATION, release.STANDARD):
            opt = launch.options(profile.server(baseline=True) + ["--batch-shared-depth", "3"])
            self.assertEqual(launch.weight_environment(opt)["NEMO_BATCH_SHARED_DEPTH"], "3")
            args = flags(opt) + feature_flags(opt)
            if profile.snapshots:
                args += ["--prefix-slots", str(profile.snapshots)]
            self.assertEqual(launch.options(args).batch_shared_depth, 3)
        for argv in [
            MILLION.server(baseline=True) + ["--batch-shared-depth", "3"],
            release.STANDARD.server(baseline=True) + ["--batch-shared-depth", "4"],
        ]:
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                launch.options(argv)

    def test_kv_phase(self):
        control = [arg for arg in MILLION.server(baseline=True) if arg != "--kv-phase"]
        self.assertEqual(launch.weight_environment(launch.options(control))["NEMO_KV_PHASE"], "0")
        opt = launch.options(control + ["--kv-phase"])
        self.assertEqual(launch.weight_environment(opt)["NEMO_KV_PHASE"], "1")
        self.assertEqual(flags(opt).count("--kv-phase"), 1)
        for base in (
            CONVERSATION.server(baseline=True),
            release.STANDARD.server(baseline=True),
            control + ["--tp-history", "12"],
            control + ["--page-order", "scramble"],
        ):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                launch.options(base + ["--kv-phase"])

    def test_queue_worker(self):
        for action, profile, recorder, queue in (
            ("http", "million", False, False),
            ("http", "standard", True, False),
            ("http-queue", "million", False, True),
        ):
            mod, command = release.command(release.options([action, "--profile", profile]))
            args = parsed(mod, command)
            self.assertEqual(args.record_routes, recorder)
            self.assertEqual(args.queued_clients, queue)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            release.options(["http-queue", "--profile", "standard"])

    def test_verify_ids(self):
        for profile in ("standard", "million"):
            base = ["http", "--profile", profile]
            name, cmd = release.command(release.options(base))
            self.assertNotIn("--verify-ids", cmd)
            check, argv = release.command(release.options(base + ["--verify-ids"]))
            self.assertEqual(name, check)
            self.assertEqual(argv.count("--verify-ids"), 1)
            argv.remove("--verify-ids")
            self.assertEqual(argv, cmd)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            release.options(["--verify-ids"])

    def test_tp_packets(self):
        control = MILLION.server(baseline=True)
        if "--tp-packets" in control:
            control.remove("--tp-packets")
        self.assertNotIn("NEMO_TP_PACKETS", launch.weight_environment(launch.options(control)))
        opt = launch.options(control + ["--tp-packets"])
        self.assertEqual(launch.weight_environment(opt)["NEMO_TP_PACKETS"], "1")
        self.assertEqual(flags(opt).count("--tp-packets"), 1)
        for profile in (CONVERSATION, release.STANDARD):
            with self.assertRaises(SystemExit), patch("sys.stderr"):
                launch.options(profile.server(baseline=True) + ["--tp-packets"])
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            launch.options(control + ["--tp-history", "12", "--tp-packets"])

    def test_swe_agent_limit(self):
        from . import evaluate

        for task, flags, expected in (
            ("swe100", ["--baseline"], 12),
            ("swe-short", ["--baseline"], 16),
            ("swe100", [], 13),
            ("swe-short", [], 16),
        ):
            args = parsed(*release.command(release.options([task, *flags])))
            with patch.object(evaluate.subprocess, "run") as run:
                evaluate.harness(args, "http://localhost:1")
                prepare, agent = run.call_args_list
                cmd = prepare.args[0]
                self.assertEqual(cmd[cmd.index("--workers") + 1], str(expected))
                self.assertEqual(args.users, 16)
                self.assertEqual(args.capture_turns, task == "swe100")
                if task == "swe100":
                    self.assertEqual(args.swe_images.name, "swe100-astra-r2.json")
                    self.assertEqual(cmd[cmd.index("--image-manifest") + 1], str(args.swe_images.resolve()))
                self.assertTrue(prepare.kwargs["check"] and agent.kwargs["check"])

    def test_expansion_trigger(self):
        argv = release.STANDARD.server(baseline=True)
        for mask in (1, 4, 5, 6, 7):
            with self.subTest(mask=mask):
                args = [*argv, "--early-tp", str(mask), "--split-expansion", "14"]
                if mask & 1:
                    result = launch.options(args)
                    self.assertEqual(launch.weight_environment(result)["NEMO_SPLIT_EXPANSION"], "14")
                    self.assertEqual(launch.options(flags(result)).split_expansion, 14)
                else:
                    with self.assertRaises(SystemExit):
                        launch.options(args)

    def test_full_worker_replays(self):
        from ..tt.cache_size import seeded_pool

        standard = launch.options(release.STANDARD.server())
        for b in (1, 16):
            mod, cmd = release.command(release.options([f"pool-b{b}"]))
            self.assertEqual(mod, "offline")
            opt, args = offline.resolve(cmd)
            self.assertEqual(launch.weight_environment(opt), launch.weight_environment(standard))
            self.assertEqual(args[0], "tt.bench")
            for flag, value in (
                ("batch", b),
                ("capacity", 16),
                ("pool-tokens", 589312),
                ("pool-context", 73728),
                ("profile", 80),
            ):
                self.assertEqual(args[args.index("--" + flag) + 1], str(value))
            self.assertIn("instrumentation", args)
            self.assertIn("--server-weights", args)
            self.assertEqual(seeded_pool(b, 16, 73728, 589312, 32896), release.STANDARD.arena)
            for override in ("--pool-context=16384", "--pool-tokens=589312"):
                with self.assertRaises(ValueError):
                    offline.resolve([*cmd, override])
        for bad in (
            (16, 16, 73728, 589312, 36833),
            (1, 16, 73728, 589312, 73729),
            (1, 16, None, 589312, 32768),
            (1, 16, 73728, 589824, 32768),
            (1, 1, 73728, 589312, 32768),
        ):
            with self.assertRaises(ValueError):
                seeded_pool(*bad)

    def test_intermediate_replays(self):
        standard = launch.options(release.STANDARD.server())
        for b in (2, 4, 8):
            mod, cmd = release.command(release.options([f"decode-b{b}"]))
            self.assertEqual(mod, "offline")
            opt, args = offline.resolve(cmd)
            self.assertEqual(launch.weight_environment(opt), launch.weight_environment(standard))
            self.assertEqual(args[0], "tt.bench")
            self.assertEqual(args[args.index("--batch") + 1], str(b))
            self.assertEqual(args[args.index("--capacity") + 1], "16")
            self.assertIn("65536", args)
            self.assertIn("--server-weights", args)
            self.assertNotIn("--profile", args)

    def test_commands(self):
        self.check_commands(False)

    def test_candidate_commands(self):
        self.check_commands(True)

    def test_candidate_profiles(self):
        for name, profile in PROFILES.items():
            with self.subTest(profile=name):
                _, args = release.command(release.options(["serve", "--profile", name, "--candidate"]))
                opt = launch.options(args)
                switches = [k for k in args if k.startswith("--")]
                self.assertEqual(len(switches), len(set(switches)))
                self.assertEqual((opt.expert_read, opt.short_read), ("front_peer", "dot-five-all"))
                self.assertEqual((opt.dense_pipeline, opt.gdp_short, opt.vocab_stream), (18, "fold", "split"))
                self.assertEqual(opt.gdp_transport, "wave64_lag_compact_x24")
                self.assertEqual(opt.batch_projection, "row12_tall" if profile.users == 16 else None)
                self.assertEqual(bool(opt.prefix_inline), bool(profile.snapshots))
                self.assertEqual(bool(opt.prefix_reserve), bool(profile.snapshots))
                self.assertEqual(bool(opt.stagger_input), name != "million")
                self.assertEqual(opt.million_scan, "fused_buffered_adjacent" if name == "million" else None)
                self.assertEqual(bool(opt.tp_packets), name == "million")
                if profile.users == 16:
                    self.assertTrue(opt.retain_down and opt.tiled_up and opt.join_first)
                    self.assertEqual(
                        (
                            opt.batch_shared_depth,
                            opt.batch_return,
                            opt.batch_attention_depth,
                            opt.batch_startup,
                            opt.batch_stage,
                            opt.batch_idle,
                        ),
                        (3, 15, 4, 3, 1, 2),
                    )
                    self.assertEqual(
                        bool(opt.cold_finish and opt.cohort_decode and opt.finish_burst), name == "standard"
                    )

    def test_tuned_commands(self):
        self.check_commands(False, tuned=True)
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            release.options(["--candidate", "--tuned"])
        for name, p in PROFILES.items():
            _, argv = release.command(release.options(["--profile", name, "--tuned"]))
            switches = [s for s in argv if s.startswith("--")]
            self.assertEqual(len(switches), len(set(switches)))
            opt = launch.options(argv)
            self.assertEqual(
                (opt.expert_read, opt.short_read, opt.expert_read_2048), ("half_both", "carry-low", "medium_replica")
            )
            self.assertEqual((opt.sample_region, opt.gdp_gains), (64, 2))
            self.assertEqual(bool(opt.pack_join), name == "standard")
            self.assertEqual(opt.expert_read_1024, "medium_lead" if p.snapshots else None)
            self.assertEqual(opt.batch_transfer, 10 if p.users == 16 else None)
            self.assertEqual(opt.sparse_waves, 32 if name != "million" else None)
            self.assertEqual(bool(opt.kv_phase), name == "million")
            self.assertEqual(opt.million_scan, "fused_twin_adjacent" if name == "million" else None)
        _, argv = release.command(release.options(["decode-one", "--tuned"]))
        solo, _ = offline.resolve(argv)
        self.assertEqual((solo.sparse_waves, solo.gdp_gains), (32, 2))
        self.assertFalse(solo.pack_join or solo.batch_transfer)

    def test_baseline_commands(self):
        self.check_commands(False, baseline=True)

    def check_commands(self, candidate, tuned=False, baseline=False):
        for action, profiles in release.ACTIONS.items():
            for name in profiles:
                with self.subTest(action=action, profile=name):
                    argv = [action, "--profile", name]
                    if baseline:
                        argv.append("--baseline")
                    if candidate:
                        argv.append("--candidate")
                    if tuned:
                        argv.append("--tuned")
                    if name in ("conversation", "extended") and action in ("stagger", "turns", "accuracy", "teacher"):
                        argv.extend(["--load-log", "/example"])
                    mod, command = release.command(release.options(argv))
                    if mod == "launch":
                        opt = launch.options(command)
                    elif mod == "offline":
                        opt, program = offline.resolve(command)
                        self.assertTrue(program)
                    else:
                        obj = parsed(mod, command)
                        if mod == "spec_sweep":
                            plan = spec_sweep.plan(
                                name,
                                dual=obj.dual,
                                shadow_v=obj.shadow_v,
                                bf16_million=bool(obj.bf16_million),
                                release_pool=obj.release_pool,
                                queued_clients=obj.queued_clients,
                            )
                            for attr in ("users", "context", "kv_tokens"):
                                setattr(obj, attr, plan[attr])
                        if mod == "evaluate":
                            from .evaluate import task_defaults

                            task_defaults(obj)
                            self.assertEqual(
                                obj.swe_workers, (13 if name == "extended" else 12) if action == "swe100" else None
                            )
                        launch_flags = flags(obj)
                        if getattr(obj, "prefix_slots", 0):
                            launch_flags.extend(["--prefix-slots", str(obj.prefix_slots)])
                            if mod == "check_turns":
                                self.assertTrue(obj.prefix_consumed)
                                launch_flags += feature_flags(obj)
                                self.assertIn("--prefix-consumed", launch_flags)
                            else:
                                launch_flags += feature_flags(obj)
                        opt = launch.options(launch_flags)
                    if action == "decode-one":
                        self.assertEqual((opt.users, opt.pack_prefill), (1, 0))
                        continue
                    expected = launch.options(
                        PROFILES[name].server(candidate=candidate, tuned=tuned, baseline=baseline)
                    )
                    ignored = {"cache", "path"}

                    def settings(args):
                        return {k: v for k, v in vars(args).items() if k not in ignored}

                    self.assertEqual(settings(opt), settings(expected))
                    self.assertIsInstance(opt.cache, Path)
