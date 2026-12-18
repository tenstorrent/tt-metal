# SPDX-License-Identifier: Apache-2.0
"""CPU probes for pressure evidence and selected score ID validation."""

import copy
import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import Mock, patch

import torch

from . import check_preemption as probe
from .launch import options


class TestPreemption(unittest.TestCase):
    def test_geometry_and_modes(self):
        a, b = probe.SIZES
        slots = probe.CacheSize(1024, 2).slots
        self.assertLess(a + b + 2 * probe.BLOCK, slots)
        self.assertGreater(a + b + 2 * probe.OUTPUT, slots)
        self.assertLess(max(a, b) + probe.OUTPUT, 1024)
        for mode in ["all", "selected-ids"]:
            with (
                patch("sys.argv", ["check_preemption", "test", "--mode", mode]),
                patch.object(probe.torch, "load", return_value={"input_ids": torch.arange(512)}),
                patch.object(probe, "server") as server,
                patch.object(probe, "explicit") as ids,
                patch.object(probe, "run") as run,
            ):
                probe.main()
                low = options(server.call_args.args[0])
                self.assertEqual((low.users, low.kv_tokens, low.prefix_slots), (2, 1024, 4))
                self.assertEqual(ids.called, mode == "selected-ids")
                self.assertEqual(run.called, mode == "all")
        self.assertGreater(probe.request([], "seeded", 1)["seed"], 2**60)
        self.assertEqual(probe.request([], "mixed", 1)["logprobs"], 2)

    def test_admit_after_first_decode(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "stats"
            path.write_text(json.dumps(dict(step="decode")) + "\n")
            probe.await_decode(path, 0, Mock(done=lambda: False))
            with self.assertRaises(AssertionError):
                probe.await_decode(path, 0, Mock(done=lambda: True))

    def test_evidence(self):
        case = dict(
            mode="greedy",
            preemptions=1,
            final_spans=[(352, 383), (384, 399), (384, 528)],
            steps=dict(decode_buckets={2: 118}, restored_prompt_tokens=736, host_steps=0, decode_steps=300),
        )
        probe.verify_pressure(case)
        for key, value in [
            ("preemptions", None),
            ("preemptions", 0),
            ("final_spans", case["final_spans"][:2]),
            ("final_spans", [(0, 383), (384, 399), (384, 528)]),
            ("decode_buckets", {1: 224}),
            ("host_steps", 1),
            ("restored_prompt_tokens", 735),
        ]:
            sample = copy.deepcopy(case)
            (sample if key in sample else sample["steps"])[key] = value
            with self.subTest(key=key, value=value), self.assertRaises(AssertionError):
                probe.verify_pressure(sample)
        case.update(mode="mixed", rows=[{}, dict(logprobs=dict(token_logprobs=[-0.1] * probe.OUTPUT))])
        case["steps"]["host_steps"] = 120
        probe.verify_pressure(case)
        case["rows"][1]["logprobs"]["token_logprobs"].pop()
        with self.assertRaises(AssertionError):
            probe.verify_pressure(case)

    def test_explicit_scores(self):
        def result(top):
            return dict(tokens=[12], logprobs=dict(top_logprobs=[top], token_logprobs=[-0.2]))

        control = result({"token_id:12": -0.2, "token_id:78": -5.5, "token_id:95": -6.7})
        scores = {"token_id:12": -0.2, "token_id:78": -5.5, "token_id:890": -22}
        probe.selected_scores(control, result(scores), [78, 890])
        for bad in [control, result({**scores, "token_id:78": -3}), result({**scores, "token_id:890": float("nan")})]:
            with self.assertRaises(AssertionError):
                probe.selected_scores(control, bad, [78, 890])
