# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from .key_bursts import WIDTHS, burst_slots, pack, unpack


class Bursts(unittest.TestCase):
    def test_packets(self):
        for pages in (*range(1, 19), 131, 1025, 32768, 32771, 32800):
            # Physical row-major banks are independent byte streams.
            # Simulate a single packet from each bank touched by this page.
            logical = torch.arange(pages * 32)
            wanted = logical.reshape(-1, 4, 8).transpose(1, 2).reshape(pages, -1)
            for width in WIDTHS:
                index = burst_slots(len(logical), width)
                self.assertTrue(torch.equal(index.sort().values, logical))
                stored = pack(logical, width)
                self.assertTrue(torch.equal(unpack(stored, width), logical))
                full = pages - pages % width
                for bank in range(0, 8, width):
                    first = index[bank : full * 32 : 32]
                    self.assertTrue((first % 8 // width == bank // width).all())
                    expected = wanted[:full, 4 * bank : 4 * (bank + width)]
                    got = stored[first[:, None] + 8 * torch.arange(4 * width)]
                    self.assertTrue(torch.equal(got, expected))
                self.assertTrue(torch.equal(stored[full * 32 :], logical[full * 32 :]))

    def test_partial_update(self):
        for width in WIDTHS:
            keys = torch.arange(32 * 257 * 128).view(-1, 128).to(torch.int16)
            storage = pack(keys, width)
            # Update one key at each offset, preserving all other keys.
            for i in range(32):
                slot = (128 + i) * 32 + i
                storage[burst_slots(len(keys), width)[slot]].fill_(13 + i)
                keys[slot].fill_(13 + i)
            self.assertTrue(torch.equal(unpack(storage, width), keys))
