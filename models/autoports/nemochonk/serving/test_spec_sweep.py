# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of cold sweep geometry and replay projections."""

import io
import json
import sys
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import patch

from .prefix_projection import estimate, replay
from .spec_sweep import intervals, memory, plan


class SpecSweep(unittest.TestCase):
    def test_geometry(self):
        standard = plan("standard")
        self.assertEqual((standard["context"], standard["kv_tokens"]), (32896, 526336))
        self.assertEqual(standard["kv_bytes_per_chip"], (526336 + 16 * 32) * 10240)
        self.assertEqual(standard["kv_precision"], "BF16")
        self.assertEqual([p["length"] for p in standard["points"] if p["route_capture"]], [128, 2048])
        self.assertEqual([p["length"] for p in standard["points"] if p["users"] == 16], [128, 4096, 32768])
        million = plan("million")
        self.assertEqual(million["kv_bytes_per_chip"], (1048576 + 32) * 6400)
        self.assertEqual(million["kv_precision"], "BFP8_B")
        self.assertEqual(million["points"][0]["length"], 1048448)
        for profile in (standard, million):
            for row in profile["points"]:
                self.assertLessEqual(row["minimum_kv_bytes_per_chip"], profile["kv_bytes_per_chip"])
                self.assertLessEqual(row["length"] + row["outputs"], profile["context"])

    def test_queue_capacity(self):
        options = dict(dual=True, shadow_v=True, bf16_million=True, release_pool=True, queued_clients=True)
        profile = plan("million", **options)
        self.assertEqual(profile["users"], 1)
        (point,) = profile["points"]
        self.assertEqual((point["users"], point["resident"], point["length"] + point["outputs"]), (16, 1, 1048576))
        self.assertEqual(point["minimum_kv_bytes_per_chip"], 1048608 * 10240)
        with self.assertRaisesRegex(ValueError, "Queued clients"):
            plan("standard", **options)
        with self.assertRaisesRegex(ValueError, "Queued clients"):
            plan("million", queued_clients=True)

    def test_shared_layout(self):
        from .adapter import verify_shared

        model = SimpleNamespace(pattern="M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-")
        for mode in (1, 2):
            for protected in (False, True):
                model.layers = []
                for i in range(len(model.pattern)):
                    native = not (protected and i in (33, 37, 42, 46))
                    model.layers.append(
                        SimpleNamespace(short_w1=object() if native else None, batch_native_w1=native and mode == 2)
                    )
                verify_shared(model, mode, protected)
                with self.assertRaisesRegex(ValueError, "layer 32"):
                    verify_shared(model, mode, not protected)
                with self.assertRaisesRegex(ValueError, "layer 5"):
                    verify_shared(model, 3 - mode, protected)

    def test_dual_layout(self):
        from ..tt.cache_size import CacheSize
        from .adapter import split_experts, verify_split

        model = SimpleNamespace()
        moe = SimpleNamespace(half_row=False, bank_mode=None)
        pipe = SimpleNamespace(partition=True, small_groups=32, group_rows=32, pairs=0, block=0)
        prompt = SimpleNamespace(projection_ahead=4)
        split_experts(model, moe, pipe, prompt, bf16_million=True)
        self.assertTrue(model.bf16_million and moe.dual and moe.fast_dual and pipe.fast_dual)
        self.assertEqual((moe.dual_phases, pipe.phases, pipe.balance, pipe.expert_vc), (2, 2, 0, "one"))
        model.pattern = "E" * 28 + "*" * 8
        model.layers = [SimpleNamespace(dual=True, input_groups=True) for _ in model.pattern]
        for bf16 in (False, True):
            arena = CacheSize(1048576, 1, bf16_million=bf16)
            shape = (arena.slots, 512) if bf16 else (arena.slots // 2, 272)
            cache = {
                i: (SimpleNamespace(shape=shape), SimpleNamespace(shape=(arena.slots, 128)), 32) for i in range(28, 36)
            }
            verify_split(model, cache, arena, arena.slots)
            with self.assertRaises(ValueError):
                verify_split(model, cache, arena, arena.slots - 32)
            cache[32][0].shape = (1, 2)
            with self.assertRaises(ValueError):
                verify_split(model, cache, arena, arena.slots)
        pipe.group_rows = 16
        with self.assertRaises(ValueError):
            split_experts(model, moe, pipe, prompt, bf16_million=False)

    def test_shadow_launch(self):
        from . import launch, shadow, spec_sweep

        args = ["--dual", "--shadow-v", "--pack-prefill", "16", "--pack-gdp", "--pack-mixed"]
        with (
            patch.object(sys, "argv", ["spec_sweep", "unused", "--dry-run", *args]),
            redirect_stdout(io.StringIO()) as stream,
        ):
            spec_sweep.main()
        profile = json.loads(stream.getvalue())
        self.assertEqual((profile["gdp_mode"], profile["bfp8_gdp_columns"]), (5658840892669947, 104284))
        with TemporaryDirectory() as tmp, TemporaryDirectory() as model:
            for name in ("params.json", "tekken.json"):
                (Path(model) / name).touch()
            for extra, enabled in (([], "1"), (["--no-shadow-v"], "0")):
                options = launch.options(["--path", model, *profile["flags"], *extra])
                view = Path(tmp) / enabled
                view.mkdir()
                env, _ = launch.command(options, view)
                self.assertEqual(env["NEMO_SHADOW_V"], enabled)
                self.assertEqual((env["NEMO_PACK_GDP"], env["NEMO_PACK_MIXED"]), ("1", "1"))
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            launch.options(["--shadow-v", "--standin"])

        gdp = SimpleNamespace(head_waves=False)
        p = SimpleNamespace(gdp_mode=0, later_gdp_mode=None)
        shadow.configure(gdp, p)
        self.assertTrue(gdp.pace_output and gdp.shadow_v and gdp.protect_v)
        self.assertEqual(gdp.bfp8_from, 1)
        first = SimpleNamespace(bfp8=False, protect_v=False, shadow_v=False, projection_weights=[0])
        later = SimpleNamespace(bfp8=True, protect_v=True, shadow_v=True, projection_weights=[0, 1, 2])
        model = SimpleNamespace(pattern="M-" + "M" * 31, layers=[first, None] + [later] * 31)
        shadow.verify(model, p)
        p.later_gdp_mode = 81915
        with self.assertRaises(ValueError):
            shadow.configure(gdp, p)
        with self.assertRaises(ValueError):
            shadow.verify(model, p)
        p.later_gdp_mode = None
        later.shadow_v = False
        with self.assertRaises(ValueError):
            shadow.verify(model, p)

    def test_gdp_protection(self):
        from . import launch, shadow, sweep

        indices = {0, *shadow.RANKED}
        self.assertEqual(len(indices), 32)
        pattern = "".join("M" if i in indices else "-" for i in range(72))
        prefill = SimpleNamespace(gdp_mode=shadow.MODE, later_gdp_mode=None)
        for name, count in (("half", 5), ("wide", 12), ("full", 31)):
            self.assertEqual(len(shadow.retained(name)), count)
            for rows in (0, 128, 4096):
                self.assertEqual(shadow.columns(rows, protection=name) * 31, shadow.columns(rows) * (31 - count))
            opt = launch.options(["--shadow-v", "--protect-gdp", name])
            self.assertEqual(launch.options(sweep.flags(opt)).protect_gdp, name)
            self.assertEqual(launch.weight_environment(opt)["NEMO_PROTECT_GDP"], name)
            layers = []
            for i in range(72):
                mixed = i in indices and i and i not in shadow.RANKED[:count]
                layers.append(
                    SimpleNamespace(
                        bfp8=mixed, protect_v=mixed, shadow_v=mixed, projection_weights=[0] * (3 if mixed else 1)
                    )
                )
            model = SimpleNamespace(pattern=pattern, layers=layers)
            shadow.verify(model, prefill, name)
            with self.assertRaises(ValueError):
                shadow.verify(model, prefill)
            layers[34].shadow_v = True
            with self.assertRaises(ValueError):
                shadow.verify(model, prefill, name)
        with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            launch.options(["--no-shadow-v", "--protect-gdp", "half"])

    def test_split_launch(self):
        from . import launch, spec_sweep

        args = ["--dual", "--bf16-million", "--profile", "million"]
        with (
            patch.object(sys, "argv", ["spec_sweep", "unused", "--dry-run", *args]),
            redirect_stdout(io.StringIO()) as stream,
        ):
            spec_sweep.main()
        profile = json.loads(stream.getvalue())
        self.assertEqual(
            profile["split_experts"], dict(balance=0, phases=2, decode_phases=2, source_only=True, expert_vc="one")
        )
        self.assertEqual(profile["kv_bytes_per_chip"], 1048608 * 10240)
        self.assertEqual(profile["points"][0]["minimum_kv_bytes_per_chip"], profile["kv_bytes_per_chip"])
        self.assertEqual((profile["expert_tile_bytes"], profile["kv_precision"]), (896, "BF16"))
        self.assertEqual(plan("million", dual=True)["kv_bytes_per_chip"], 1048608 * 6400)
        with TemporaryDirectory() as tmp, TemporaryDirectory() as model:
            for name in ("params.json", "tekken.json"):
                (Path(model) / name).touch()
            options = launch.options(["--path", model, *profile["flags"]])
            env, _ = launch.command(options, tmp)
            self.assertEqual((env["NEMO_DUAL"], env["NEMO_BF16_MILLION"]), ("1", "1"))
        for bad in (
            ["--million-scan", "ring"],
            ["--bf16-million"],
            ["--dual", "--bf16-million"],
            ["--dual", "--standin"],
            ["--dual", "--bf16-million", "--users", "1", "--kv-tokens", "1049600"],
        ):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                launch.options(bad)

    def test_allocator_and_intervals(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "log"
            path.write_text(
                "Trace arena after B16 capture, per chip allocated=100 free=10 total=110 bytes DRAM free=1000000000 largest_per_bank=1234\n"
            )
            allocator = memory(path, plan("standard"))
            self.assertEqual(allocator["bucket"], 16)
            self.assertEqual(allocator["dram_free"], 1000000000)
            self.assertLess(allocator["estimated_dram_free_with_16_snapshots_and_524288_tokens"], 1000000000)
            rows = [
                dict(step="decode", active=users, host=False, start_ns=t * 1000000)
                for t, users in ((0, 4), (1, 4), (3, 1), (8, 4), (11, 4))
            ]
            path.write_text("".join(json.dumps(r) + "\n" for r in rows))
            self.assertEqual(
                intervals(path, 0, 4), dict(full_active_steps=4, full_active_intervals=2, mean_full_step_ms=2.0)
            )

    def test_generated_prefix(self):
        turns = [
            dict(prompt=list(range(33)), outputs=[list(range(33, 66))]),
            dict(prompt=list(range(68)), outputs=[[99]]),
        ]
        args = dict(slots=4, chunk=64, sizes=[128], costs={4096: {128: 0.086}}, tiny=0)
        prompt = replay(turns, mode="prompt", **args)
        generated = replay(turns, mode="generated", **args)
        self.assertEqual(prompt["restored"], 32)
        self.assertEqual(generated["restored"], 64)
        self.assertEqual(generated["generated"], 1)
        self.assertEqual(generated["physical"], {128: 3})
        self.assertAlmostEqual(generated["prefill_s"], 0.086 * 3)
        self.assertAlmostEqual(estimate([(4096, 4352)], [256], {4096: {128: 0.1, 512: 0.4}}, 0)[0], 0.2)
