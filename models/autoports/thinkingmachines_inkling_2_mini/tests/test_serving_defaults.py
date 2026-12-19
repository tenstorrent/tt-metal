# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Exercise the default launcher and all layer specializations without a board."""

import io
import json
import os
import runpy
import shlex
import sys
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from ..serving import launch
from ..tt.configuration import PROMPT_WIDTHS, ROUTER_PLANES, SERVING_VARIANT, SMALL_L1, TRACE_BYTES, WORKER_L1
from ..tt.decoder.variants import WIDE_W13_ROWS, cache_planes, float_history, schedule, visit_schedule
from ..tt.hybrid_layout import GROUPS, VISIT_COUNT

# Importing the sampler package would initialize the device runtime.
BUCKETS = runpy.run_path(str(Path(__file__).resolve().parents[1] / "tt/sampler/shapes.py"))["BUCKETS"]


class ServingDefaults(unittest.TestCase):
    def test_launch(self):
        out = io.StringIO()
        with (
            patch.object(launch, "metadata") as metadata,
            patch.object(sys, "argv", ["launch", "--dry-run"]),
            patch.dict(os.environ, VLLM_SERVER_DEV_MODE="1"),
            redirect_stdout(out),
        ):
            launch.main()
            metadata.assert_called_once()
            self.assertFalse(metadata.call_args.args[2])
            self.assertEqual(os.environ["MESH_DEVICE"], "P300x2")
            self.assertEqual(os.environ["VLLM_SERVER_DEV_MODE"], "0")
            self.assertEqual(os.environ["INKLING_KV_TOKENS"], "1048576")
            self.assertEqual(os.environ["INKLING_FILTER_PARALLEL"], "1")
            self.assertEqual(os.environ["TT_MODEL_CLASS_OVERRIDES"], f"{launch.ARCH}={launch.TARGET}")
        cmd = shlex.split(out.getvalue())
        self.assertEqual(cmd[:4], [sys.executable, "-m", "vllm.entrypoints.cli.main", "serve"])
        for name, value in (
            ("--host", "127.0.0.1"),
            ("--max-model-len", "1048576"),
            ("--max-num-seqs", "16"),
            ("--max-num-batched-tokens", "2048"),
            ("--block-size", "128"),
            ("--prefix-cache-retention-interval", "128"),
        ):
            self.assertEqual(cmd[cmd.index(name) + 1], value)
        for key in ("--enable-prefix-caching", "--enable-chunked-prefill", "--async-scheduling"):
            self.assertIn(key, cmd)
        config = json.loads(cmd[cmd.index("--additional-config") + 1])["tt"]
        self.assertEqual(config["trace_mode"], "decode_only")
        self.assertEqual(config["sample_on_device_mode"], "decode_only")
        self.assertEqual(config["trace_region_size"], TRACE_BYTES)
        self.assertEqual(config["worker_l1_size"], WORKER_L1)
        self.assertEqual(config["l1_small_size"], SMALL_L1)

    def test_prompt_cutoffs_leave_decode_unchanged(self):
        base = tuple(k for k in SERVING_VARIANT if k not in WIDE_W13_ROWS)
        self.assertEqual(sorted(WIDE_W13_ROWS.values()), [64, 1024, 2048])
        for rows in BUCKETS:
            ordinary = schedule(base, rows)
            for key in WIDE_W13_ROWS:
                selected = schedule((*base, key), rows)
                for visit in range(VISIT_COUNT):
                    self.assertEqual(visit_schedule(ordinary, visit), visit_schedule(selected, visit))
        with self.assertRaises(ValueError):
            schedule((*base, *WIDE_W13_ROWS), 16)
        with self.assertRaises(ValueError):
            schedule(("INK_WIDE_W13_64",), 16)
        with self.assertRaises(ValueError):
            schedule(("INK_KEY_GLOBAL",), 16)

    def test_scheduled_layout(self):
        flags = SERVING_VARIANT
        self.assertEqual(len(set(flags)), len(flags))
        self.assertIn("INK_KEY_GLOBAL", flags)
        self.assertEqual(WIDE_W13_ROWS.keys() & set(flags), {"INK_WIDE_W13_64"})
        self.assertEqual(BUCKETS, (1, 2, 4, 8, 16))
        self.assertEqual(ROUTER_PLANES, 8)
        self.assertEqual(PROMPT_WIDTHS, (32, 64, 96, 128, 160, 192, 224, 256, 512, 736, 1024, 2048))
        physical = [cache_planes(flags, i) for i in range(0, VISIT_COUNT, GROUPS)]
        self.assertEqual(sum(physical), 48)
        for rows in BUCKETS:
            variant = schedule(flags, rows)
            self.assertTrue(float_history(variant))
            for visit in range(VISIT_COUNT):
                current = visit_schedule(variant, visit)
                self.assertEqual(len(set(current)), len(current))
                planes = physical[visit // GROUPS]
                self.assertEqual(cache_planes(current, visit), planes)
                self.assertEqual("INK_SAT_BYTES" in current, planes == 6)
                self.assertEqual("INK_WIDE_FLOAT_ONCE" in current, planes == 6)
                self.assertEqual("INK_RESIDENT_ATTN" in current, planes == 4)
                self.assertEqual("INK_QKV_PIPE" in current, rows == 4)
                self.assertEqual("INK_ROUTE_SIGNS" in current, "INK_ROUTE_SIGNS" in flags)
                self.assertIn("INK_QKV_SIGNS", current)
                self.assertIn("INK_TP_SIGNS", current)
