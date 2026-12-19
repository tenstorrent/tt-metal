# SPDX-License-Identifier: Apache-2.0
"""Device-free checks of concurrent decode DRAM accounting."""

import json
import tempfile
import unittest
from pathlib import Path

import torch

from .. import floors
from ..report_http import contribution, summarize
from ..report_served import prompt_counts, verify
from ..tt.route_observer import ARTIFACT, LAYERS, PAGES, WIDTH, parse
from .sweep import make_prompt
from .sweep import summarize as timing
from .trajectory import digest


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
        maximum = (16 * (3 + 1 + 1) * 128) // 2
        blob[0, :, 0] = maximum
        blob[1 : maximum + 1, :, 16] = torch.arange(1, maximum + 1)[:, None]
        blob[1 : maximum + 1, :, 17] = 2
        rows, ids = parse(blob)
        self.assertEqual(len(rows), maximum)
        self.assertEqual(ids.shape, (maximum, LAYERS, 16, 10))
        blob[0, :, 0] = PAGES
        with self.assertRaisesRegex(ValueError, "overflow"):
            parse(blob)

    def test_queued_solo_floor(self):
        from ..report_http import single_slot_floor

        point = dict(
            context=1048576,
            capacity=1,
            kv_tokens=1048576,
            bf16_million=True,
            head_precision="bfp8",
            length=1048573,
            outputs=3,
            users=2,
            repeats=1,
            decode_steps=4,
            stats_offset=0,
            host_steps=0,
            preemptions=0,
            recomputed_prompt_tokens=0,
        )
        steps = [
            dict(step="decode", active=1, bucket=1, context_min=i, context_max=i, host=False)
            for i in (1048573, 1048574) * 2
        ]
        with tempfile.TemporaryDirectory() as temp:
            job = Path(temp)

            def cost(records):
                (job / "steps.jsonl").write_text("".join(json.dumps(x) + "\n" for x in records))
                return single_slot_floor(job, point)

            self.assertGreater(cost(steps), 0)
            with self.assertRaisesRegex(ValueError, "Incomplete"):
                cost(steps[:-1])
            for error in (dict(active=2), dict(bucket=2), dict(context_min=1), dict(host=True), dict(contexts=[1])):
                with self.assertRaises(ValueError):
                    cost([*steps[:-1], dict(steps[-1], **error)])
            with self.assertRaisesRegex(ValueError, "Unexpected"):
                cost(steps[1:] + steps[:1])

    def test_full_synchronized(self):
        routes = torch.arange(160).reshape(16, 10).repeat(28, 1, 1)
        point = dict(context=32896, capacity=16, kv_tokens=526336, head_precision="bfp8")
        step = dict(active=16, context_min=32768, context_max=32768, contexts=[32768] * 16)
        hits, cost = contribution(point, 16, step, routes)
        self.assertEqual(hits, 160)
        self.assertEqual(contribution(dict(point, bfp8_w1=True), 16, step, routes), (hits, cost))
        control = floors.decode(routes[None], 32768, index_shards=4, kv_shards=4, bfp8_vocab=65536)
        self.assertAlmostEqual(cost, 1000 * sum(control.values()) / floors.BANDWIDTH)
        native = dict(point, bfp8_w1=True, batch_bfp8_w1=True)
        native_hits, reduced = contribution(native, 16, step, routes)
        self.assertEqual(native_hits, hits)
        saving = floors.MOE * 3072 * 4096 // 4 * (2 - 17 / 16)
        self.assertAlmostEqual(cost - reduced, 1000 * saving / floors.BANDWIDTH)

        protected = dict(native, bfp8_shared_layers=24)
        self.assertAlmostEqual(cost - contribution(protected, 16, step, routes)[1], 0.13824)
        split = dict(protected, dual=True, shadow_v=True, bfp8_gdp_columns=104284)
        self.assertEqual(contribution(split, 16, step, routes)[0], hits)
        expected = floors.decode(
            routes[None],
            32768,
            expert_bytes=896 / 1024,
            index_shards=4,
            kv_shards=4,
            bfp8_vocab=65536,
            bfp8_shared_layers=24,
            bfp8_gdp_columns=104284,
        )
        self.assertAlmostEqual(
            contribution(split, 16, step, routes)[1], 1000 * sum(expected.values()) / floors.BANDWIDTH
        )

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

    def test_derived_report_verifies_input_unions(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            ids = list(range(512))
            prompt = make_prompt(ids, 128, 1)
            routes = torch.arange(10).expand(1, 128, 28, 10).clone()
            torch.save(routes, job / "routes_128.pt")
            manifest = dict(
                length=128, repeat=1, expert_union=280, prompt_sha256=digest(prompt), exact_trace_logits=True
            )
            path = job / "routes.jsonl"
            path.write_text(json.dumps(manifest))
            self.assertEqual(prompt_counts(job, ids), {128: [280]})
            with self.assertRaisesRegex(ValueError, "hash mismatch"):
                prompt_counts(job, ids[::-1])
            path.write_text(json.dumps(dict(manifest, expert_union=281)))
            with self.assertRaisesRegex(ValueError, "expert counts"):
                prompt_counts(job, ids)

    def test_derived_report_recomputes_latency_and_samples(self):
        with tempfile.TemporaryDirectory() as folder:
            job = Path(folder)
            request = dict(
                start_s=1.0,
                first_s=1.0625,
                last_s=1.125,
                end_s=1.126,
                usage=dict(prompt_tokens=128, completion_tokens=2),
            )
            (job / "b1-p128-o2-r0.json").write_text(json.dumps([request]))
            (job / "steps.jsonl").write_text(json.dumps(dict(step="decode", active=1, host=True)))
            row = dict(
                users=1,
                length=128,
                outputs=2,
                repeats=1,
                stats_offset=0,
                decode_steps=1,
                host_steps=1,
                host_fraction=1,
                **timing([request]),
            )
            self.assertEqual(verify(job, row), 0.0)
            with self.assertRaisesRegex(ValueError, "accounting"):
                verify(job, dict(row, host_steps=0))
            with self.assertRaisesRegex(ValueError, "mean_ttft_s"):
                verify(job, dict(row, mean_ttft_s=0.125))


class TestSweepPairs(unittest.TestCase):
    def test_ingress_and_reply_identity(self):
        from .compare_sweeps import compare, responses

        row = dict(
            seed=1731,
            start_s=1,
            first_s=2,
            last_s=3,
            end_s=4,
            usage=dict(completion_tokens=2, prompt_tokens=128),
            tokens=[3, 4],
            text="two",
            events=[[1, 2], [2, 3]],
        )
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)

            def read(value):
                (root / "b1-p128-o2-r0.json").write_text(json.dumps([value]))
                return responses(root, dict(users=1, length=128, outputs=2, repeats=1))

            original = read(row)
            compare(original, read(dict(row, end_s=4.1)))
            for update in (
                dict(seed=1700),
                dict(events=[[1, 2], [1, 3]]),
                dict(events=[[1, 2], [2, 3], [2, 3]]),
                dict(tokens=[3]),
                dict(tokens=[3, -1]),
                dict(tokens=[3, 262144]),
                dict(events=[[1, 2], [2, 2.5]]),
                dict(start_s=2.5),
            ):
                with self.assertRaises(ValueError):
                    read(dict(row, **update))
            for update in (dict(tokens=[3, 6]), dict(text="too"), dict(usage={})):
                with self.assertRaises(ValueError):
                    compare(original, read(dict(row, **update)))
            with self.assertRaises(ValueError):
                compare(original, {})
