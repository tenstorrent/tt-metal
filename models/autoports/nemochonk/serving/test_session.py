# SPDX-License-Identifier: Apache-2.0
"""Run APC teacher forcing through the adapter's CPU model double."""

import io
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from ..tt.prefix.test_cache import setup
from .session import compare, fixed, session, trajectory


class TestTeacherSession(unittest.TestCase):
    def test_full_prefix_and_fixed(self):
        model, cache, backend = setup()
        first = list(range(46))
        second = first + [19, 4, 3, 81]
        turns = [dict(prompt=first, output=[7, 8]), dict(prompt=second, output=[1, 2, 3])]
        cases = trajectory(turns, 3)
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            report = session(model, cases, 32, output=Path(folder))
            self.assertEqual(cache.restores, 1)
            self.assertEqual(cache.reused, 32)
            self.assertEqual(report["agent_0001"]["cold"]["exact_rows"], 3)
            saved = torch.load(Path(folder) / "terminal_agent_0001.pt", weights_only=True)
            self.assertTrue(torch.equal(saved["cold"], saved["restored"]))
            teacher = torch.load(Path(folder) / "session_agent_0001.pt", weights_only=True)
            self.assertEqual(teacher["positions"].tolist(), [49, 50, 51])
            self.assertEqual(teacher["input_ids"].tolist(), second + [1, 2])
            model, cache, backend = setup()
            data = dict(input_ids=teacher["input_ids"], score_mask=cases[1].mask)
            case = fixed("agent_0001", data, teacher, 3)
            with TemporaryDirectory() as extra:
                info = session(model, [case], 32, output=Path(extra), accepted=Path(folder), prime=True)
            self.assertEqual(info[case.name]["fp32"]["all"]["kl_mean"], 0)
            self.assertEqual(info[case.name]["accepted"]["all"]["top1"], 1)

    def test_clipped_without_state(self):
        model, cache, backend = setup()
        cases = trajectory([dict(prompt=list(range(67)), output=[3])], 1)
        with self.assertRaisesRegex(AssertionError, "Lost restorable prefix"):
            session(model, cases, 32, clip=lambda owner, limit: 0, prime=True)

    def test_divergence(self):
        mask = torch.ones(16, dtype=torch.bool)
        ref = dict(positions=torch.arange(14, 16), logits=torch.tensor([[1.0, 2.0], [2.0, 1.0]]))
        row = compare(ref, dict(ref, logits=ref["logits"].flip(1)), mask)
        self.assertEqual(row["first_top1_mismatch"], 14)
        self.assertEqual(row["exact_rows"], 0)
        self.assertFalse(row["terminal_exact"])

    def test_generated_teacher(self):
        model, cache, backend = setup(capacity=4)
        cache.generated = True
        prompt = list(range(60))
        answer = [3, 4, 9, 18, 7]
        turns = [dict(prompt=prompt, output=answer), dict(prompt=prompt + answer + [30], output=[15, 16])]
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            report = session(model, trajectory(turns, 5), 32, output=Path(folder))
        self.assertEqual(cache.reused, 64)
        self.assertTrue(report["agent_0001"]["cold"]["terminal_exact"])
        self.assertEqual(report["agent_0001"]["cold"]["exact_rows"], 2)
