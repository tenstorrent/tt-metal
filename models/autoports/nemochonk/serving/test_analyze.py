# SPDX-License-Identifier: Apache-2.0
"""Synthetic GPQA, non-streaming agent and overlapping decode timing checks."""

import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

from .analyze import NS, analyze, benchmark, decode, http


def sample(i, **values):
    t = NS + 20_000_000 * i
    row = dict(step="decode", bucket=4, start_ns=t, end_ns=t + 200000, host=False, reload=i == 0, page_only=False)
    row.update(values)
    return row


def fixture(root, gpqa):
    f = root / ("gpqa10" if gpqa else "swe-easy")
    f.mkdir()
    replies = root / "replies"
    replies.mkdir()
    (f / "manifest.json").write_text('{"workers":2}')
    (f / ("summary.json" if gpqa else "serving.json")).write_text(
        '{"wall_s":2,"cached_prompt_tokens":32,"preemptions":0}'
    )
    usage = dict(prompt_tokens=128, completion_tokens=6)
    response = dict(id="ok", usage=usage)
    if gpqa:
        (f / "tasks.jsonl").write_text(
            json.dumps(dict(id_response="ok", usage=usage, elapsed_s=0.5, ttft_s=0.1, tokens_per_s_after_first=50))
        )
        (root / "probe.json").write_text('{"files":["replies/5000000-id.body"]}')
        (replies / "5000000-id.body").write_text("probe")
    else:
        (f / "model_replies.jsonl").write_text(json.dumps(dict(response=response, elapsed_s=0.5)))
        (f / "verify_timing.json").write_text('{"wall_s":42}')
    (replies / "900000000-id.body").write_text(("data: " if gpqa else "") + json.dumps(response))
    (replies / "900000000-id.timing").write_text(json.dumps(dict(start_ns=900000000, end_ns=1400000000)))
    p = sample(-1, step="prefill", starts=[32], ends=[128], final=[True], reused=32)
    first = json.dumps(sample(-45)) + "\n"
    rows = [p] + [
        sample(i, **({} if gpqa else dict(context_min=128 + i, context_max=128 + i, active=1))) for i in range(5)
    ]
    (root / "steps.jsonl").write_text(first + "".join(json.dumps(row) + "\n" for row in rows))
    if not gpqa:
        (root / "accounting.json").write_text(json.dumps(dict(step_offset=len(first), start_ns=50, end_ns=3 * NS + 50)))
    for label, base in (("before", 1), ("after", 2)):
        (f / f"metrics.{label}.txt").write_text(
            f'vllm:time_to_first_token_seconds_bucket{{le="0.1"}} {base}\n'
            f'vllm:time_to_first_token_seconds_sum{{engine="0"}} {base*0.09}\n'
            f'vllm:time_to_first_token_seconds_count{{engine="0"}} {base}\n'
        )


class AnalyzeTest(unittest.TestCase):
    def test_stream_and_agent(self):
        for gpqa in (True, False):
            with self.subTest(gpqa=gpqa), TemporaryDirectory() as tmp:
                root = Path(tmp)
                fixture(root, gpqa)
                log = root / "output.log"
                log.write_text("feedback B4 128 floor=1.25ms step=19.0000ms utilization=5%\n")
                csv = root / "device.csv"
                csv.write_text("mode,batch,context,step_ms\nforward,4,128,18.5\n")
                report = analyze(root, benchmark((log, csv)))
                self.assertEqual(report["benchmark"]["matched_steps"], 2)
                self.assertEqual(report["benchmark"]["estimated_gap_ms"], 1)
                self.assertEqual(report["buckets"][4]["steps"], 5)
                self.assertEqual(report["buckets"][4]["padding_rows"], None if gpqa else 15)
                self.assertEqual(report["buckets"][4]["max_context"], 132)
                self.assertEqual(report["buckets"][4]["occupancy"], {1: 5})
                self.assertEqual(report["http"]["wall_without_http_s"], 1.5)
                self.assertEqual(report["http"]["matched"], 1)
                self.assertEqual(report["ttft_s"]["n"], int(gpqa))
                self.assertAlmostEqual(report["server_mean_ttft_s"], 0.09)
                self.assertIsNone(report["server_mean_itl_s"])
                self.assertEqual(report["excess_prefill_tokens"], 0)
                self.assertEqual(report["server_histogram_upper_s"], {"time_to_first_token": {"0.1": 1}})
                self.assertEqual(report["useful_fraction"], 0.25)
                if not gpqa:
                    self.assertEqual(report["verification_s"], 42)
                    self.assertEqual(report["harness_wall_s"], 3)
                with self.assertRaises(ValueError):
                    benchmark((log, log))

    def test_busy_union(self):
        spans = [dict(start=i * NS, end=(i + 2) * NS, id=str(i), sidecar=True) for i in range(2)]
        result = http(spans, {}, 4, 2)
        self.assertEqual(result["busy_s"], 3)
        self.assertEqual(result["concurrent_s"], {1: 2, 2: 1})

    def test_no_matching_benchmark(self):
        rows = [sample(i, bucket=3, host=True, context_min=15, context_max=2048) for i in range(6)]
        result = decode(rows, {("feedback", 4): {2048: 12}})
        self.assertEqual(result["buckets"][3]["slots"], 24)
        self.assertEqual(result["benchmark"]["matched_steps"], 0)
        self.assertIsNone(result["benchmark"]["estimated_gap_ms"])


class DecodeClockTest(unittest.TestCase):
    def test_timing(self):
        from .decode_clock import MASK, records

        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "steps.jsonl.cycles"
            self.assertIsNone(records(path))
            rows = [sample(i, bucket=3) for i in range(7)]
            keys = [row["start_ns"] for row in rows]
            # One wrap inside the step. Omit the last readback.
            first = MASK - 2_000_000
            path.write_text(
                "".join(
                    f"{keys[i]} 4 {begin & MASK} {(begin + 24_300_000) & MASK}\n"
                    for i, begin in zip(range(2, 6), range(first, first + 108_000_000, 27_000_000), strict=True)
                )
            )
            data = records(path)
            report = decode(rows, {}, data)
            h = report["hardware"]
            self.assertEqual(h, report["buckets"][3]["hardware"])
            self.assertEqual(
                h,
                dict(
                    eligible=4,
                    steps=3,
                    missing=1,
                    censored=0,
                    submitted_ms=20,
                    cadence_ms=20,
                    device_ms=18,
                    between_ms=2,
                ),
            )
            for row in rows:
                row["host"] = True
            self.assertEqual(decode(rows, {}, data)["hardware"]["eligible"], 0)
            for row in rows:
                row["host"] = False
            for bad in ((2, first, 123), (4, first, 30_000_000)):
                with self.assertRaises(ValueError):
                    decode(rows, {}, {**data, keys[2]: bad})
            rows = rows[:4]
            rows[3]["start_ns"] += 3 * NS
            data[rows[3]["start_ns"]] = data[keys[3]]
            self.assertEqual(decode(rows, {}, data)["hardware"]["censored"], 1)
            for invalid in ("123 4 1 2\n" * 2, "345 3 1 2", "345 4 1 -1", "45 8 0 4294967296", "123 4 1 1"):
                path.write_text(invalid)
                with self.assertRaises(ValueError):
                    records(path)
