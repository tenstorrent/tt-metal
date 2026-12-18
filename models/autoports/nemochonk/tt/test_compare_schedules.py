# SPDX-License-Identifier: Apache-2.0
"""CPU regression tests for paired schedule replays."""

import contextlib
import io
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

import torch

from . import compare_schedules as schedules


class Compare(unittest.TestCase):
    def test_matrices(self):
        for mode, n, c in [
            ("keys", 1, 1048576),
            ("batch", 16, 32768),
            ("networks", 16, 32768),
            ("single", 1, 4096),
            ("ahead", 1, 32768),
            ("late", 1, 32768),
            ("mixer", 1, 32768),
            ("joint", 1, 32768),
        ]:
            stages = [
                SimpleNamespace(key_network=0, pull_exchange=None, projection_vc=0, histogram=0, batch_digits=0)
                for _ in range(8)
            ]
            experts = [
                SimpleNamespace(
                    dual=True, stripe_unpack=0, batch_unpack=None, batch_networks=0, cache_level=None, ahead=None
                )
                for _ in range(28)
            ]
            mixers = [
                SimpleNamespace(single_state_vc=-1, single_w1_vc=0, single_row=False, readout_mode=0) for _ in range(32)
            ]
            model = SimpleNamespace(
                pattern="*" * 8 + "M" * 32 + "E" * 28,
                layers=[SimpleNamespace(stage=x) for x in stages + mixers] + experts,
            )
            by_kind = {"*": stages, "M": mixers, "E": experts}
            original = {id(obj): vars(obj).copy() for objects in by_kind.values() for obj in objects}
            variants = schedules.plan(mode, n, [c])
            args = SimpleNamespace(
                folder=Path("gold"), compare_routes=Path("prior"), compare_schedules=mode, batch=n, contexts=[c]
            )

            def replay(model, args, verify):
                self.assertTrue(args.folder.is_absolute() and args.compare_routes.is_absolute())
                self.assertEqual(Path.cwd().name, variants[verify.index][0])
                for k, value in variants[verify.index][1].items():
                    symbol, field = k.split(".")
                    self.assertTrue(all(getattr(x, field) == value for x in by_kind[symbol]))
                verify.check("ids", [torch.arange(32)])

            with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), contextlib.redirect_stdout(io.StringIO()):
                schedules.run(model, args, replay)
                for name, changes in variants:
                    self.assertIn(name, (Path(name) / "output.log").read_text())
                    for k, value in changes.items():
                        symbol, field = k.split(".")
                        self.assertTrue(all(getattr(x, field) == original[id(x)][field] for x in by_kind[symbol]))
            with self.assertRaises(ValueError):
                schedules.plan(mode, 8, [c])

    def test_batched_storage(self):
        cases = schedules.plan("networks", 16, [4096, 32768])
        self.assertEqual(cases[0], ("control", {}))
        self.assertEqual(len(dict(cases)), 9)
        self.assertEqual(
            {(c["E.batch_unpack"], c["E.batch_networks"], c["E.cache_level"]) for _, c in cases[1:]},
            {(u, n, d) for u in (2, 3) for n in (0, 14) for d in (4, 6)},
        )

    def test_instrumentation(self):
        seen = []

        def trial(model, args, verify):
            seen.append((Path.cwd().name, args.profile))
            verify.check("ranks", [torch.tensor([i]) for i in range(4)])

        opts = SimpleNamespace(
            compare_schedules="instrumentation",
            profile=80,
            batch=16,
            folder=Path("gold"),
            compare_routes=None,
            contexts=[32768],
        )
        with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp), contextlib.redirect_stdout(io.StringIO()):
            schedules.run(None, opts, trial)
        self.assertEqual(seen, [("unmarked", 0), ("profiled", 80)])
        self.assertEqual(opts.profile, 80)

    def test_relays(self):
        from random import Random

        from .ahead_layout import assign

        rng = Random(392)
        cells = [(x, y) for x in range(11) for y in range(10)]
        for n in (16, 40):
            for _ in range(256):
                used = set(rng.sample(cells, 39))
                targets = rng.sample(cells, n)
                readers = list(assign((11, 10), used, targets))
                self.assertEqual(n, len(set(readers)))
                self.assertFalse(used.intersection(readers))
                for reader, target in zip(readers, targets, strict=True):
                    self.assertTrue(reader == target or reader not in targets)
        with self.assertRaises(ValueError):
            list(assign((11, 10), [], [cells[0]] * 2))
        with self.assertRaises(ValueError):
            list(assign((11, 10), cells[:105], cells[:6]))

    def test_mismatch(self):
        for fault in ("absent", "drift", "extra", "rank", "dtype"):
            check = schedules.Comparison()
            a = torch.arange(14)
            check.check("tensor", [a])
            check.check("expected", [a])
            check.finish()
            check.check("tensor", [a])
            with self.assertRaises((ValueError, AssertionError, KeyError)):
                if fault == "extra":
                    check.check("extra", [a])
                if fault != "absent":
                    check.check("expected", {"rank": [a, a], "drift": [a + 1], "dtype": [a.float()]}[fault])
                check.finish()
