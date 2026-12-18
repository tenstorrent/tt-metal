# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from . import http_replay
from .http_accuracy import score


class Scores(unittest.TestCase):
    @patch.object(http_replay, "VOCAB", 3)
    def test_first(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            data = dict(prompt_token_ids=[2, 1, 1], token_ids=[0, 1])
            tag = "agent_first"
            origin = dict(reply_index=0, model_tokens=2, prompt=3, positions=4, dataset=tag)
            (root / "origin.json").write_text(json.dumps(origin))
            torch.save(torch.tensor([2, 1, 1, 0]), root / "ids.pt")
            torch.save(torch.arange(4), root / "positions.pt")
            torch.save(torch.ones(4, dtype=torch.bool), root / "mask.pt")
            x = torch.tensor([[9, 5, 0], [3, 12, 2]], dtype=torch.float32)
            torch.save(torch.cat([x.flip(0), x]), root / "logits.pt")
            np.save(root / "00000.npy", x.numpy())

            def run():
                return score(root, root, [data], tag, 0, data)["overall"]

            result = run()
            self.assertEqual(result["n"], 2)
            self.assertEqual(result["kl_mean"], 0.0)
            self.assertEqual(result["top1"], 1.0)
            np.save(root / "00000.npy", x.flip(0).numpy())
            self.assertEqual(run()["top1"], 0.0)
            torch.save(torch.zeros(4, dtype=torch.bool), root / "mask.pt")
            with self.assertRaises(ValueError):
                run()
            data["prompt_token_ids"][0] = 1
            with self.assertRaises(AssertionError):
                run()
