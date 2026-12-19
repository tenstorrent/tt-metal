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
    def test_ingress_selection(self):
        from .ingress import validate_ids

        validate_ids(torch.arange(502, 512, dtype=torch.int32))
        for x in (torch.arange(503, 513), torch.arange(-1, 9), torch.arange(9), torch.zeros(10)):
            with self.assertRaises(ValueError):
                validate_ids(x)

    def test_ingress_positions(self):
        from .ingress import largest

        p = torch.arange(3, 9)
        ref = dict(positions=p, logits=torch.zeros(6, 2))
        test = dict(
            positions=p, logits=torch.stack([torch.zeros(6), torch.tensor([50.0, 1.0, 3.0, 4.0, 2.0, 80.0])], dim=-1)
        )
        mask = torch.ones(9, dtype=torch.bool)
        mask[8] = False
        self.assertEqual(list(largest(ref, test, mask, 2)), [6, 5])
        with self.assertRaises(ValueError):
            largest(ref, dict(test, positions=p + 1), mask, 2)
        with self.assertRaises(ValueError):
            largest(ref, test, torch.zeros_like(mask), 2)

    def test_capture_order(self):
        from ..reference.ingress_report import capture_order

        routes = {2: 22, 4: 44, 9: 99}
        self.assertEqual(list(capture_order(routes, [4, 9, 2]).items()), [(4, 44), (9, 99), (2, 22)])
        for bad in ([4, 4, 9, 2], [4, 9], [9, 2, 3], [9, 4, 2, 12]):
            with self.assertRaises(ValueError):
                capture_order(routes, bad)
        with self.assertRaises(ValueError):
            capture_order({9: 99, 2: 22}, [9, 2])

    def test_ingress_stats(self):
        from ..reference.ingress_report import rows

        p = torch.tensor([123, 124, 128])
        logits = torch.tensor([[1.5, 1.0], [4.5, 5.0], [0.0, 3.0]])
        ref = dict(positions=p, logits=logits)
        candidate = dict(positions=p, logits=logits.clone())
        candidate["logits"][2] = torch.tensor([2.0, 0.0])
        kl, expected, observed = rows(ref, candidate, [128, 124, 123])
        self.assertEqual(expected.tolist(), [1, 1, 0])
        self.assertEqual(observed.tolist(), [0, 1, 0])
        self.assertGreater(float(kl[0]), 1.0)
        self.assertEqual(kl[1:].tolist(), [0.0, 0.0])
        for position in (122, 126, 129):
            with self.assertRaises(ValueError):
                rows(ref, candidate, [position])
        with self.assertRaises(ValueError):
            rows(ref, dict(candidate, positions=p.flip(0)), [123])
        candidate["logits"][2, 0] = float("nan")
        with self.assertRaises(ValueError):
            rows(ref, candidate, [128])

    def test_ingress_replay(self):
        from types import SimpleNamespace
        from unittest.mock import patch

        from . import ingress
        from .session import Case

        x = torch.arange(7)
        case = Case("example", x, 2, x.bool(), dict(logits=torch.zeros(5, 2)))
        model = SimpleNamespace(generator=None, release_request=lambda slot: self.assertEqual(slot, 0))
        obs = SimpleNamespace(binding=SimpleNamespace(forward=None), rows=[torch.ones(3, 3072)])

        def decode(model, tokens, table, i, trace):
            self.assertEqual(trace, i != 4)
            return torch.tensor([i, i])

        for ordinary in (True, False):
            with patch.object(ingress, "Observer", return_value=obs), patch.object(
                ingress, "one", side_effect=decode
            ) as one, patch.object(ingress, "admit", return_value=torch.tensor([2, 2])) as admit:
                result, layers = ingress.replay(model, case, None, 4096, {4: 0.1}, ordinary)
                self.assertEqual(one.call_count, 4 if ordinary else 6)
                self.assertEqual(len(admit.call_args.args[1]), 3 if ordinary else 1)
                self.assertEqual(layers[4].shape, (1, 3, 3072))
                self.assertTrue(torch.equal(result["positions"], torch.arange(2, 7)))
                self.assertTrue(torch.equal(result["logits"][:, 0], torch.arange(2, 7)))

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

    def test_last_page_across_buckets(self):
        import json

        from ..tt.prefix.cache import PrefixCache
        from ..tt.prefix.test_cache import Bank
        from ..tt.test_generator import engine
        from .check_buckets import verify

        model, gen, _, backend = engine(16, 4608)
        gen.prefix = PrefixCache(Bank(backend, 32))
        case = trajectory([dict(prompt=list(range(4097)), output=list(range(512)))], 512)[0]
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            session(model, [case], 4096, output=root, prime=True)
            verify(model, case, gen.prefix.clip, 4096, root)
            results = json.loads((root / "buckets_agent_0000.json").read_text())
            self.assertEqual([row["active"] for row in results], [2, 4, 8, 9, 16])
            self.assertEqual(results[-1]["rows"], list(range(16)))
            self.assertTrue(all(row["final"] == 4607 and row["exact"] == 512 for row in results))

    def test_partial_page_across_buckets(self):
        import json

        from ..tt.prefix.cache import PrefixCache
        from ..tt.prefix.test_cache import Bank
        from ..tt.test_generator import engine
        from .check_buckets import inputs, partial_page, verify

        model, gen, _, backend = engine(16, 4608)
        gen.prefix = PrefixCache(Bank(backend, 32))
        case = trajectory([dict(prompt=list(range(4479)), output=list(range(130)))], 130)[0]
        with self.assertRaisesRegex(ValueError, "aligned"):
            inputs(case, gen.pages, 16)
        with self.assertRaisesRegex(ValueError, "aligned"):
            partial_page(case, gen.pages, 8)
        with self.assertRaisesRegex(ValueError, "Expected 31"):
            partial_page(trajectory([dict(prompt=list(range(4478)), output=list(range(131)))], 131)[0], gen.pages, 16)
        with TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            root = Path(folder)
            info = session(model, [case], 4096, output=root, prime=True)
            self.assertEqual(info[case.name]["restored"], 4448)
            with self.assertRaises(AssertionError):
                verify(model, case, lambda _, pos: pos - 32, 4096, root)
            verify(model, case, gen.prefix.clip, 4096, root)
            rows = json.loads((root / "buckets_agent_0000.json").read_text())
            for n, r in zip((2, 4, 8, 9, 16), rows, strict=True):
                self.assertEqual(r, dict(active=n, start=4478, final=4607, exact=130, rows=list(range(n))))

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
