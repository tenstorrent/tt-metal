# SPDX-License-Identifier: Apache-2.0

import unittest
from itertools import product
from types import SimpleNamespace

from .store_trials import controls


class Controls(unittest.TestCase):
    def test_split(self):
        for vc, phases, reuse, store in product(
            (["one"], ["inherit"]), ([2], [4], [4, 2]), ([0, 256, 128], [0]), ([0], [0, 1, 2, 3])
        ):
            requested = list(product(vc, phases, reuse, store))
            args = SimpleNamespace(dual=True, expert_vc=vc, phases=phases, slot_reuse=reuse, reader_store=store)
            cases = controls(args)
            self.assertEqual(cases[0], ("inherit", 4, 0, 0))
            self.assertEqual(cases[-len(requested) :], requested)
            self.assertEqual(args.expert_vc[0], "inherit")
            self.assertEqual(args.phases[0], 4)
            self.assertEqual(args.expert_vc, list(dict.fromkeys(x[0] for x in cases)))

    def test_preserve_controls(self):
        for dual in (False, True):
            args = SimpleNamespace(
                dual=dual, expert_vc=["inherit", "auto"], phases=[4, 2], slot_reuse=[0], reader_store=[0]
            )
            self.assertEqual(controls(args), list(product(["inherit", "auto"], [4, 2], [0], [0])))
