# SPDX-License-Identifier: Apache-2.0
"""CPU-only checks of cold sweep geometry and replay projections."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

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
