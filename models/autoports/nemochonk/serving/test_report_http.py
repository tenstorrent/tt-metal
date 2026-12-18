# SPDX-License-Identifier: Apache-2.0
"""Device-free checks of concurrent decode DRAM accounting."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from .. import floors
from ..report_http import contribution, summarize
from ..tt.route_observer import ARTIFACT, LAYERS, PAGES, WIDTH, parse


class TestServedRoutes(unittest.TestCase):
    def test_headers_padding_and_overflow(self):
        blob = torch.zeros(PAGES, LAYERS, WIDTH, dtype=torch.int32)
        blob[0, :, 0] = 2
        blob[1, :, 16:18] = torch.tensor([1, 2])
        blob[2, :, 16:18] = torch.tensor([2, 16])
        rows, ids = parse(blob)
        self.assertEqual(rows.tolist(), [2, 16])
        self.assertEqual(ids.shape, (2, LAYERS, 16, 10))
        self.assertTrue((ids[0, :, 2:] == -1).all())
        blob[2, 3, 16] = 1
        with self.assertRaisesRegex(ValueError, "Missing"):
            parse(blob)
        blob[0, :, 0] = PAGES
        with self.assertRaisesRegex(ValueError, "overflow"):
            parse(blob)

    def test_full_synchronized(self):
        routes = torch.arange(160).reshape(16, 10).repeat(28, 1, 1)
        point = dict(context=32896, capacity=16, kv_tokens=526336, head_precision="bfp8")
        step = dict(active=16, context_min=32768, context_max=32768, contexts=[32768] * 16)
        hits, cost = contribution(point, 16, step, routes)
        self.assertEqual(hits, 160)
        control = floors.decode(routes[None], 32768, index_shards=4, kv_shards=4, bfp8_vocab=65536)
        self.assertAlmostEqual(cost, 1000 * sum(control.values()) / floors.BANDWIDTH)

    def test_ignore_inactive_warmup_and_flush(self):
        with tempfile.TemporaryDirectory() as name:
            job = Path(name)
            b1 = dict(step="decode", active=1, bucket=1, contexts=[2], context_min=2, context_max=2)
            b3 = dict(step="decode", active=3, bucket=4, contexts=[128, 129, 130], context_min=128, context_max=130)
            with (job / "steps.jsonl").open("w") as log:
                print(json.dumps(b1), file=log)
                start = log.tell()
                for row in [dict(step="prefill"), b3, b1]:
                    print(json.dumps(row), file=log)
            point = dict(
                users=3,
                length=128,
                outputs=2,
                repeats=1,
                decode_steps=1,
                stats_offset=start,
                context=4096,
                capacity=16,
                kv_tokens=65536,
                head_precision="bfp8",
                mean_step_ms=18,
            )
            (job / "sweep.jsonl").write_text(json.dumps(point))
            ids = torch.arange(10).expand(1, 28, 16, 10).clone()
            ids[0, :, 3:] = -1
            torch.save(dict(rows=torch.tensor([4]), ids=ids), job / ARTIFACT)
            (result,) = summarize(job)
            self.assertEqual(result["experts_per_layer"], 10)
            self.assertEqual(result["steps"], 1)
            ids[0, 5, 2, 1] = 0
            torch.save(dict(rows=torch.tensor([4]), ids=ids), job / ARTIFACT)
            with self.assertRaisesRegex(ValueError, "duplicated"):
                list(summarize(job))
