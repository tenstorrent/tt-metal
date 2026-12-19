# SPDX-License-Identifier: Apache-2.0
"""CPU contract for forced serial HTTP trajectories."""

import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch

from . import release
from .check_teacher import check_row
from .report_teacher import analyze, capture, teacher
from .teacher import PLAN, VOCAB, Replay, digest


class TeacherTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.prompt = [1, 2, 3, 4]
        self.row = dict(prompt_sha256=digest(self.prompt), output=[9, 7])
        (self.root / PLAN).write_text(json.dumps([self.row] * 2))
        self.params = SimpleNamespace(max_tokens=2, temperature=0, ignore_eos=True)
        self.add = SimpleNamespace(added=[(0, self.params, self.prompt, [])], moved=[], removed=[], batch_size=1)
        self.end = SimpleNamespace(added=[], moved=[], removed=[0], batch_size=0)
        self.replay = Replay(self.root)
        self.reply = dict(tokens=[9, 7], prompt_sha256=digest(self.prompt))

    def test_before_forcing(self):
        x = torch.arange(VOCAB).float()[None, :]
        self.assertFalse(self.replay.is_argmax_invariant())
        for i in range(2):
            self.replay.update_state(self.add)
            self.replay.update_state(None)
            for token in self.row["output"]:
                forced = self.replay.apply(x)
                self.assertEqual(forced.argmax().item(), token)
                self.assertEqual(forced.isfinite().sum().item(), 1)
                self.assertEqual(x.argmax().item(), VOCAB - 1)
            with self.assertRaises(ValueError):
                self.replay.apply(x)
            check_row(self.root, i, self.row, self.reply)
            got = teacher(self.root, i, dict(prompt=self.prompt), self.row)
            self.assertEqual(got["input_ids"].tolist(), self.prompt + [9])
            self.assertEqual(got["positions"].tolist(), [3, 4])
            self.assertTrue(torch.equal(got["logits"], x.expand(2, -1)))
            report = analyze(got, got)
            self.assertEqual(report["exact_rows"], 2)
            self.assertEqual(report["max_kl"], 0)
        self.replay.update_state(self.end)
        with self.assertRaises(ValueError):
            self.replay.update_state(self.add)
        (self.root / "teacher_http.json").write_text(json.dumps([self.reply] * 2))
        capture(self.root, [self.row] * 2)
        with self.assertRaises(ValueError):
            capture(self.root, [self.row])

    def test_invalid(self):
        self.prompt[0] = 2
        with self.assertRaises(ValueError):
            self.replay.update_state(self.add)
        self.prompt[0] = 1
        self.params.max_tokens = 3
        with self.assertRaises(ValueError):
            self.replay.update_state(self.add)
        self.params.max_tokens = 2
        self.replay.update_state(self.add)
        for x in (torch.zeros(1, 1), torch.full((1, VOCAB), torch.nan)):
            with self.assertRaises(ValueError):
                self.replay.apply(x)
        for obj in (self.add, self.end):
            with self.assertRaises(ValueError):
                self.replay.update_state(obj)
        with self.assertRaises(AssertionError):
            check_row(self.root, 0, self.row, self.reply)
        with self.assertRaises(AssertionError):
            check_row(self.root, 0, self.row, dict(self.reply, tokens=[9, 8]))

    def test_idle_and_readd(self):
        from .teacher import ScheduledReplay

        state = ScheduledReplay(self.root)
        state.update_state(self.add)
        x = torch.zeros(1, VOCAB)
        self.assertEqual(state.apply(x).argmax().item(), 9)
        state.update_state(self.end)
        state.update_state(None)
        with self.assertRaises(ValueError):
            state.apply(x)
        with self.assertRaises(ValueError):
            state.update_state(self.add)
        self.add.added[0][3].append(8)
        with self.assertRaises(ValueError):
            state.update_state(self.add)
        self.add.added[0][3][0] = 9
        for params, prompt, history in (
            (self.params, self.prompt, [9]),
            (SimpleNamespace(**vars(self.params)), self.prompt, self.add.added[0][3]),
            (self.params, [5, 4, 3, 2], self.add.added[0][3]),
        ):
            with self.assertRaises(ValueError):
                state.update_state(
                    SimpleNamespace(added=[(0, params, prompt, history)], removed=[], moved=[], batch_size=1)
                )
        state.update_state(self.add)
        self.assertEqual(state.apply(x).argmax().item(), 7)
        state.update_state(self.end)
        self.assertEqual(state.next, 1)
        check_row(self.root, 0, self.row, self.reply)

    def test_diagnostic_only(self):
        with self.assertRaises(SystemExit), patch("sys.stderr"):
            release.options(["teacher", "--profile", "conversation"])
        for name in release.PROFILES:
            _, cmd = release.command(release.options(["serve", "--profile", name]))
            self.assertNotIn("--logits-processors", cmd)


class Endpoint(unittest.TestCase):
    def test_teacher_inputs(self):
        from .teacher_inputs import manifest, schedule

        for profile in release.PROFILES.values():
            for key, start, n in schedule(profile):
                stop = 512 if key == "short" else start + 512
                ids = torch.arange(stop) % VOCAB
                turn, row = manifest(dict(input_ids=ids), key, start, n, profile.context)
                end = stop - int(stop == profile.context)
                self.assertEqual(row["stop"], end)
                self.assertEqual(n + len(row["output"]), end + 1)
                self.assertTrue(torch.equal(torch.tensor(turn["prompt"] + row["output"][:-1]), ids[:end]))
        for ids in (torch.arange(511), torch.arange(512).float(), torch.arange(512) - 1):
            with self.assertRaises(ValueError):
                manifest(dict(input_ids=ids), "short", 0, 1, 1024)

    def test_matching_positions(self):
        from .report_distributions import compare_adapter, span

        full = dict(positions=torch.arange(16, 30), logits=torch.zeros(14, 7))
        result = span(full, 17, 29)
        self.assertEqual(compare_adapter(full, result, 17, 29), 12)
        with self.assertRaises(ValueError):
            span(full, 17, 31)
        with self.assertRaises(ValueError):
            compare_adapter(full, result, 18, 30)
        x = result["logits"].clone()
        x[0, 0] = -0.0
        self.assertEqual(compare_adapter(full, dict(result, logits=x), 17, 29), 11)
