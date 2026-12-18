# SPDX-License-Identifier: Apache-2.0
import unittest
from itertools import product

from .read_channels import CHANNELS, channel


class ReadChannels(unittest.TestCase):
    def test_trials(self):
        seen = set()
        for name, (normal, up, down) in CHANNELS.items():
            assign = tuple(channel(name, k, b, r) for k, b, r in product((24, 32), range(8), range(3)))
            self.assertNotIn(assign, seen)
            self.assertTrue(all(x in range(4) for x in assign))
            self.assertEqual([assign[i] for i in (11, 28, 34, 43)], [up, down, down, down])
            self.assertTrue(all(x == normal for i, x in enumerate(assign) if i not in (11, 28, 34, 43)))
            self.assertNotEqual(assign, (1,) * 48)
            seen.add(assign)
