# SPDX-License-Identifier: Apache-2.0
"""CPU checks of the static circular buffer and live tensor margin."""

import unittest

from .audit import low_free, verify


class MemoryTest(unittest.TestCase):
    def test_low_hole(self):
        blocks = [
            dict(address="256", size="1024", allocated="no"),
            dict(address="192", size="64", allocated="yes"),
            dict(address="64", size="128", allocated="no"),
        ]
        self.assertEqual(low_free(blocks), 128)
        self.assertEqual(low_free(blocks[:2]), 0)

    def test_high(self):
        a, b = (0, 0, 1, 1), (2, 0, 3, 1)
        self.assertEqual(verify((((0,), 96, (a,)), ((1,), 64, (b,)), ((2,), 64, (a, b)))), 192)
