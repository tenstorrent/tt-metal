# SPDX-License-Identifier: Apache-2.0
"""Replay all group boundaries on one projected and one attended scratch region."""
import unittest
from types import SimpleNamespace

from .packed import join_projections


class PackedJoinTest(unittest.TestCase):
    def test_independent_metadata(self):
        for groups in (2, 4):
            calls = []
            pending = {}
            done = []

            def window(i):
                def up():
                    self.assertFalse(pending)
                    pending["projected"] = i

                def body():
                    self.assertEqual(pending.pop("projected"), i)
                    pending["attended"] = i
                    calls.append(("attention", i))

                def down():
                    self.assertEqual(pending.pop("attended"), i)
                    done.append(i)

                def overlap():
                    self.assertLess(i + 1, groups)

                    def run():
                        calls.append(("joined", i))
                        down()
                        windows[i + 1].parts[0]()

                    return run

                return SimpleNamespace(parts=(up, body, down), overlap=overlap)

            windows = [window(i) for i in range(groups)]
            bound = join_projections(windows)
            self.assertEqual(len(bound), groups)
            for _ in range(3):
                calls.clear()
                done.clear()
                for group in bound:
                    group()
                self.assertFalse(pending)
                self.assertEqual(done, list(range(groups)))
                expected = [(name, i) for i in range(groups) for name in ("attention", "joined")]
                self.assertEqual(calls, expected[:-1])

    def test_invalid(self):
        for n in (0, 1, 3, 5):
            with self.assertRaises(ValueError):
                join_projections([None] * n)
