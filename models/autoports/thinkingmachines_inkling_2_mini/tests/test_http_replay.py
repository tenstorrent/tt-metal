# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""A CPU-only simulated serial worker, including a perturbed candidate."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import http_replay
from .teacher import Teacher


class TeacherTest(unittest.TestCase):
    def test_round_trip(self):
        with tempfile.TemporaryDirectory() as temp, patch.object(http_replay, "VOCAB", 3):
            root = Path(temp)
            records = [dict(prompt_token_ids=[1, 2], token_ids=[2, 0]), dict(prompt_token_ids=[2, 1, 0], token_ids=[1])]
            for index in range(2):
                dest = root / str(index)
                dest.mkdir()
                (dest / "inputs.json").write_text(json.dumps(dict(records=records, vocab=3)))
                with patch.dict("os.environ", INKLING_HTTP_REPLAY=str(dest)):
                    worker = Teacher(None, None, False)
                args = SimpleNamespace(output=dest, accepted=root / "0" if index else None)

                class Client:
                    def post(self, path, json, timeout):
                        p = SimpleNamespace(
                            extra_args=json["vllm_xargs"],
                            max_tokens=json["max_tokens"],
                            temperature=json["temperature"],
                            ignore_eos=True,
                        )
                        ids = []
                        worker.update_state(SimpleNamespace(batch_size=1, added=[(0, p, json["prompt"], ids)]))
                        for _ in range(json["max_tokens"]):
                            scores = torch.tensor([[4.0, 2.0, 1.0]])
                            if index and not ids:
                                scores = scores.flip(1)
                            ids.append(int(worker.apply(scores).argmax()))
                            worker.update_state(None)
                        result = dict(
                            choices=[dict(token_ids=ids, prompt_token_ids=json["prompt"], finish_reason="length")],
                            usage=dict(prompt_tokens=len(json["prompt"]), completion_tokens=len(ids)),
                        )
                        return SimpleNamespace(raise_for_status=lambda: None, json=lambda: result)

                result = http_replay.measure(args, Client(), "unused", records)
                self.assertEqual(result["scored"], 3)
                self.assertEqual(http_replay.scores(dest, 0, 2)[1].tolist(), [4, 2, 1])
                self.assertEqual(worker.apply(torch.tensor([[1.0, 2.0, 3.0]])).argmax().item(), 2)
            self.assertAlmostEqual(result["top1"], 1 / 3)
            self.assertGreater(result["kl_mean"], 0)
            self.assertGreater(result["kl_p95"], result["kl_mean"])
            self.assertEqual(len((dest / "positions.jsonl").read_text().splitlines()), 3)
