# SPDX-License-Identifier: Apache-2.0
"""Accounting and ordering checks for protected batched GDP weight transfers."""

import unittest
from types import SimpleNamespace as NS

from ..reference.value_columns import VALUE_SLOTS
from .batch.next_w1 import NextW1


class BatchNextTest(unittest.TestCase):
    def test_paired_shards(self):
        def group(start, width, off):
            lanes = [(None, bank, off + j) for bank in range(8) for j in range(width)]
            return NS(workers=lanes, peers=list(range(start, start + len(lanes))))

        def weight(bank, r):
            hi = VALUE_SLOTS[bank]
            return (0x810000, 0, 1) if r == hi else (0x300000, r - int(r > hi), 0)

        layer = NS(
            shadow_v=True,
            protect_v=True,
            rebalance=False,
            head_waves=False,
            cols=5,
            readers=4,
            projection_weights=[0, 1, 2],
            up_weight=weight,
        )
        buf = NS(buffer_address=lambda: 0x120000)
        b = NS(rows=[0], projection=buf, mixed_w1="row12_tall", capacity=16)
        for d, logical, physical in ((4, 4835328, 5332992), (6, 7190784, 7999488)):
            b.batch_next_w1 = d
            pair = NextW1(b, buf, layer)
            groups = group(1, 4, 0), group(33, 2, 0), group(49, 3, 0), group(73, 2, 2)
            pair.connect(*groups)
            staged = {}
            for group_ in groups:
                for (_, bank, _), worker in zip(group_.workers, group_.peers, strict=True):
                    transfer = pair.produce(worker, bank)
                    if group_ is groups[2]:
                        self.assertEqual(len(set(transfer)), 8)
                        self.assertTrue(all(pair.targets[v][0] // 4 == bank for v in transfer))
                        continue
                    dst, source, i, high = transfer
                    width = 12 * (2048 if high else 1088)
                    count = d if high else 3 * d // 2
                    self.assertGreaterEqual(dst, buf.buffer_address() + 12288)
                    self.assertLessEqual(dst + count * width, buf.buffer_address() + 80 * 2048)
                    for k in range(count):
                        staged[worker, dst + k * width] = (bank, source + (i + k) % 40 * width)
            useful = total = 0
            for stripe in range(32):
                src, slot, high = record = weight(*divmod(stripe, 4))
                gate = next((i // 32 % 5 for i in range(704, 4704, 784) if i // 160 == stripe), 0)
                left, dst, first, right = pair.read(stripe, record, gate * 96)
                self.assertEqual(first % 12, 0)
                count = d if high else 3 * d // 2
                self.assertLessEqual(first // 12 + 2 * count, 40)
                width = 12 * (2048 if high else 1088)
                for k in range(2 * count):
                    worker = left if k < count else right
                    actual = staged.pop((worker, dst + k % count * width))
                    block = (first // 12 + gate * 8 + k) % 40
                    self.assertEqual(actual, (stripe // 4, src + (40 * slot + block) * width))
                    col = 160 * stripe + 32 * (block // 8)
                    live = sum(i < 4704 and i % 784 < 772 for i in range(col, col + 32))
                    useful += width * live // 32
                    total += width
            self.assertFalse(staged)
            self.assertEqual((useful, total), (logical, physical))
