# SPDX-License-Identifier: Apache-2.0
import unittest

import torch

from .kv_order import permute, slots


class Layout(unittest.TestCase):
    def test_pages(self):
        rows = torch.arange(1048576 + 32)
        encoded = slots(rows)
        self.assertTrue(torch.equal(encoded // 8, rows // 8))
        self.assertTrue(torch.equal(slots(encoded), rows))
        self.assertTrue(torch.equal(encoded[:32], rows[:32]))
        # A 512-token periodic selection occupies every channel on
        # consecutive 4096-token intervals, even on linear pages.
        hot = encoded[:1048576:512].remainder(8).view(-1, 8)
        self.assertTrue(torch.equal(hot.sort().values, torch.arange(8).expand_as(hot)))

    def test_raw(self):
        data = torch.arange(32 * 128 * 512).short().view(torch.bfloat16).reshape(-1, 512)
        packed = permute(data)
        for page in range(128):
            # Independent expression using the page number only.
            for i in (0, 7, 18, 31):
                slot = 32 * page + (i ^ ((page ^ (page // 16)) % 8))
                self.assertTrue(torch.equal(packed[slot].view(torch.int16), data[32 * page + i].view(torch.int16)))
        self.assertTrue(torch.equal(data.view(torch.int16), permute(packed).view(torch.int16)))
        for wrong in (data[1:], data[:, :128], data.float()):
            with self.assertRaises(ValueError):
                permute(wrong)
