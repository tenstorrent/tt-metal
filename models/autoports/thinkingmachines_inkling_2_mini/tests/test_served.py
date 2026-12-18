# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Pure CPU tests for the served client and teacher-forcing tools."""

import json
import tempfile
import unittest
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import replay, served


class TestClient(unittest.TestCase):
    def test_stream(self):
        req = served.Request("s", [1, 2], 2)

        def lines():
            for item in (
                dict(choices=[dict(index=0, prompt_token_ids=[1, 2], token_ids=[3])]),
                dict(choices=[dict(index=0, token_ids=[4], finish_reason="length")]),
                dict(usage=dict(prompt_tokens=2, completion_tokens=2, prompt_tokens_details=dict(cached_tokens=0))),
            ):
                yield b"data: " + json.dumps(item).encode()
            yield b"data: [DONE]"

        with patch.object(served.requests, "Session") as session:
            response = session.return_value.__enter__.return_value.post.return_value.__enter__.return_value
            response.status_code = 200
            response.iter_lines.return_value = list(lines())
            result = served.complete("mock", req, "salt", 1, 10)
            self.assertEqual(result["token_ids"], [3, 4])
            response.iter_lines.return_value = list(lines())[:-1]
            with self.assertRaises(ValueError):
                served.complete("mock", req, "salt", 1, 10)

    def test_full_schedule(self):
        batch = served.schedule("full")
        self.assertEqual(sum(r.count > 10000 for r in batch), 2)
        self.assertEqual(len(batch[-1].prompt), 30000)
        self.assertEqual(len(set(tuple(r.prompt) for r in batch)), 10)

    def test_reuse_proof(self):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            args = SimpleNamespace(
                port=1234,
                generator=root,
                profile="smoke",
                stagger=0,
                idle=1,
                deadline=2,
                accepted=None,
                output=root / "base",
            )
            for req in served.controls("smoke"):
                (root / (req.name + ".json")).write_text(
                    json.dumps(dict(request=asdict(req), token_ids=[3] * req.count))
                )

            def mock(url, req, salt, idle, deadline):
                cached = 384 if req.name == "continued" and salt.endswith("-session") and reuse else 0
                return dict(request=asdict(req), token_ids=[3] * req.count, cached=cached, first=1, last=2)

            with patch.object(served, "complete", mock):
                reuse = True
                self.assertEqual(served.run(args)["peak_generating"], 10)
                args.accepted = args.output
                args.output = root / "candidate"
                reuse = False
                with self.assertRaises(AssertionError):
                    served.run(args)


class TestReplay(unittest.TestCase):
    def test_selection(self):
        with tempfile.TemporaryDirectory() as root:
            args = SimpleNamespace(replies=Path(root) / "log.jsonl", task=["example"], context=32)
            item = dict(
                status=200,
                stream=True,
                stream_done=True,
                finish_reason="stop",
                task_id="example",
                response_id="r0",
                prompt_token_ids=[1, 2],
                token_ids=[3],
                usage=dict(prompt_tokens=2, completion_tokens=1),
            )
            args.replies.write_text(json.dumps(item))
            self.assertEqual(replay.select(args)[0]["token_ids"], [3])
            item["usage"]["completion_tokens"] = 2
            args.replies.write_text(json.dumps(item))
            with self.assertRaises(ValueError):
                replay.select(args)

    def test_teacher_forcing(self):
        calls = []

        class Model:
            def prefill_forward(self, **kwargs):
                calls.append((kwargs["start_pos"][0], kwargs["prompt_lens"][0]))
                return torch.tensor([[[2.0, 1.0, 0.0]]])

            def decode_forward(self, **kwargs):
                calls.append((kwargs["start_pos"].item(), kwargs["tokens"].item()))
                return torch.tensor([[[1.0, 2.0, 0.0]]])

        with tempfile.TemporaryDirectory() as root, patch.object(replay, "VOCAB", 3):
            root = Path(root)
            args = SimpleNamespace(controls=False, chunk=2, output=root / "base", accepted=None)
            rows = [dict(task_id="id", response_id="r", prompt_token_ids=[0, 1, 2], token_ids=[2, 0, 1])]
            args.output.mkdir()
            replay.run(Model(), None, replay.History(32, 2, hybrid=True), args, rows)
            self.assertEqual(calls, [(0, 2), (2, 3), (3, 2), (4, 0)])
            args.accepted = args.output
            args.output = root / "candidate"
            args.output.mkdir()
            result = replay.run(Model(), None, replay.History(32, 2, hybrid=True), args, rows)
            self.assertEqual((result["scored"], result["top1"], result["kl_mean"]), (3, 1.0, 0.0))
            logits = torch.tensor([2.0, 1.0, 0.0])
            changed = replay.score(logits, logits.flip(0))
            self.assertGreater(changed["kl"], 0.0)
            self.assertFalse(changed["top1"])
            self.assertEqual(replay.first_token(logits, None), 0)
            self.assertEqual(replay.first_token(logits, 123), replay.first_token(logits, 123))
