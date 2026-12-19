# SPDX-License-Identifier: Apache-2.0
"""Check decode scratch liveness and byte counts without loading device libraries."""
import unittest

from .batch.arena import reserve_mixed


class Boundary:
    def __init__(self):
        self.capacity = 16
        self._extra = {}
        self.sizes = []

    def alloc(self, pages):
        self.sizes.append(pages)
        return [bytearray(pages * 2048) for _ in range(self.capacity)]

    def scratch(self, k, p):
        if (k, p) not in self._extra:
            self._extra[k, p] = self.alloc(p)
        return self._extra[k, p]


class Arena(unittest.TestCase):
    def test_lifetimes(self):
        for size in (3, 6, 9):
            b = Boundary()
            reserve_mixed(b, size)
            keys = {"shortcut": size, "acts": 10, "selection": 1, "latent": 1, "scores": 1}
            expert = [b.scratch(k, p) for k, p in keys.items()]
            index = b.scratch("index_norm", 3)
            self.assertEqual(len({id(x) for x in expert}), len(expert))
            self.assertIsNot(index, b.mixed)
            self.assertIs(index, expert[0])
            self.assertIs(b.mixed, expert[1])
            self.assertEqual(sum(b.sizes), 16 + sum(keys.values()) + 3 - 13)
            for n in (1, 16, 8, 4, 2, 16):
                b.mixed[0][: n * 2048] = b"M" * (n * 2048)
                for i in range(n):
                    index[i][:6144] = b"I" * 6144
                self.assertEqual(b.mixed[0][: n * 2048], b"M" * (n * 2048))
                for i in range(n):
                    for j, (tensor, pages) in enumerate(zip(expert, keys.values(), strict=True)):
                        self.assertGreaterEqual(len(tensor[i]), pages * 2048)
                        tensor[i][: pages * 2048] = bytes([j]) * (pages * 2048)
                    for j, (tensor, pages) in enumerate(zip(expert, keys.values(), strict=True)):
                        self.assertEqual(tensor[i][: pages * 2048], bytes([j]) * (pages * 2048))
            with self.assertRaises(ValueError):
                reserve_mixed(b, size)

    def test_capacity(self):
        b = Boundary()
        b.capacity = 8
        with self.assertRaises(ValueError):
            reserve_mixed(b, 9)
