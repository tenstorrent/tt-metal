# SPDX-License-Identifier: Apache-2.0
"""CPU-only timing, count and raw reply capture tests."""

import asyncio
import json
import os
import unittest
from contextlib import nullcontext
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier
from unittest.mock import patch

from . import sweep
from .replies import ReplyLog


class TestSweep(unittest.TestCase):
    def test_rotations(self):
        ids = list(range(19))
        self.assertEqual(sweep.make_prompt(ids, 4, 0), [0, 1, 2, 3])
        self.assertEqual(sweep.make_prompt(ids, 8, 1), [13, 14, 15, 16, 17, 18, 0, 1])
        self.assertEqual(sweep.make_prompt(ids, 3, 2, 1), [6, 7, 8])
        self.assertEqual(sweep.make_prompt(ids, 2048, 3), [(1 + i) % 19 for i in range(2048)])

    def test_events(self):
        # Initial empty text is still a real generated token. The final
        # usage-only event must not count as a third token.
        def part(n, final=False):
            choices = (
                [] if final else [{"text": "" if n == 1 else "abc", "finish_reason": "length" if n == 2 else None}]
            )
            usage = dict(prompt_tokens=3, completion_tokens=n)
            return b"data: " + json.dumps(dict(id="run", choices=choices, usage=usage)).encode() + b"\n"

        raw = [part(1), part(2), part(2, True), b"data: [DONE]\n"]
        with patch.object(sweep, "urlopen", return_value=nullcontext(raw)):
            with patch.object(sweep.time, "monotonic", side_effect=[0, 1, 1.25, 1.5, 1.6, 2]):
                row = sweep.stream("http://127.0.0.1:8187", [1, 2, 3], 2, 42, Barrier(1), 10)
        self.assertEqual(row["text"], "abc")
        summary = sweep.summarize([row, row])
        self.assertEqual(summary["mean_ttft_s"], 1)
        self.assertEqual(summary["mean_step_ms"], 250)
        self.assertEqual(summary["user_tokens_per_s"], 4)
        self.assertEqual(summary["aggregate_decode_tokens_per_s"], 8)
        self.assertEqual(summary["aggregate_wall_tokens_per_s"], 2)

    def test_counts(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / "steps"
            records = [
                dict(step="prefill", starts=[0], ends=[12]),
                dict(step="prefill", starts=[12, 0], ends=[14, 77]),
                dict(step="decode", host=False, reload=False, page_only=True, bucket=4),
                dict(step="decode", host=True, reload=True, page_only=False, bucket=1),
            ]
            lines = [json.dumps(r) + "\n" for r in records]
            target.write_text("".join(lines))
            counts = sweep.step_counts(target, len(lines[0]))
            self.assertEqual(counts["computed_prompt_tokens"], 79)
            self.assertEqual(counts["continued_rows"], 1)
            self.assertEqual(counts["host_fraction"], 0.5)
            self.assertEqual(counts["page_only_steps"], 1)

    def test_first_token_counts(self):
        with TemporaryDirectory() as temp:
            target = Path(temp) / "steps"

            def prefill(final, **extra):
                fields = dict(step="prefill", starts=[0] * len(final), ends=[128] * len(final), final=final)
                return json.dumps(dict(fields, **extra)) + "\n"

            prior = prefill([True], device_first_tokens=1)
            target.write_text(
                prior
                + prefill([False])
                + prefill([True, True, True, True, False], device_first_tokens=4, packed_groups=1, packed_rows=4)
                + prefill([False, True], device_first_tokens=0)
                + prefill([True])
            )
            counts = sweep.step_counts(target, len(prior))
            self.assertEqual(counts["device_first_tokens"], 4)
            self.assertEqual(counts["host_first_tokens"], 2)
            self.assertEqual(counts["prefill_steps"], 4)
            target.write_text(prefill([True, False], device_first_tokens=2))
            with self.assertRaises(ValueError):
                sweep.step_counts(target)

    def test_stream_recording(self):
        with TemporaryDirectory() as temp, patch.dict(os.environ, NEMO_REPLY_DIR=temp):
            received = []

            async def receiver(message):
                received.append(message["body"])

            parts = iter((b"req", b"uest"))

            async def client():
                return dict(type="http.request", body=next(parts))

            async def producer(scope, receive, send):
                for expected in (b"req", b"uest"):
                    self.assertEqual((await receive())["body"], expected)
                (payload,) = list(Path(temp).glob("*.request"))
                self.assertEqual(payload.read_bytes(), b"request")
                for data in (b"partial", b" next", b""):
                    await send({"type": "http.response.body", "body": data})
                    self.assertEqual(received[-1], data)
                    self.assertFalse(list(Path(temp).glob("*.timing")))
                    (capture,) = list(Path(temp).glob("*.body"))
                    self.assertEqual(capture.read_bytes(), b"".join(received))

            scope = dict(type="http", path="/v1/chat/completions")
            asyncio.run(ReplyLog(producer)(scope, client, receiver))
            (clock,) = Path(temp).glob("*.timing")
            timing = json.loads(clock.read_text())
            self.assertEqual(timing["start_ns"], int(clock.name.split("-")[0]))
            self.assertLessEqual(timing["start_ns"], timing["end_ns"])
