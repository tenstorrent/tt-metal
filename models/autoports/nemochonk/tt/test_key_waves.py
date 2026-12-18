# SPDX-License-Identifier: Apache-2.0
"""Model the padded B1 bitmap reader's two alternating CB39 regions."""

import unittest


def waves(length, limit, width):
    # The final page can be only partly valid. Do not assemble a wave
    # across the end of either the worker's stripe or the causal prefix.
    row = 0
    while row + 32 * width <= length and row + 32 * width <= limit:
        yield row, width
        row += 32 * width
    while row < length:
        yield row, 1
        row += 32


class KeyWaves(unittest.TestCase):
    def test_addresses_and_order(self):
        # 32800 pages at the largest guarded table width. Across TP4
        # and 64 owners there are up to 129 pages per worker.
        for width in [2, 4]:
            for n in range(1, 129 * 32 + 1):
                end = (n + 31) // 32 * 32
                capacity = 2 * width
                seen = 0
                for row, pages in waves(end, n, width):
                    self.assertEqual(row, seen)
                    self.assertLessEqual((row // 32) % capacity + pages, capacity)
                    self.assertTrue(pages == 1 or row + 32 * pages <= n)
                    seen += 32 * pages
                self.assertEqual(seen, end)

    def test_delayed_consumption(self):
        # All valid producer/consumer interleavings for each full-page
        # count, including a partial final page. The consumer pops
        # exactly one page (four tiles) at a time.
        for width in [2, 4]:
            cap = width * 2
            for pages in range(130):
                for valid in (32 * pages, 32 * pages - 1):
                    sizes = {start // 32: size for start, size in waves(32 * pages, valid, width)}
                    reached = set()
                    todo = [(0, 0)]
                    while todo:
                        sent, read = todo.pop()
                        if (sent, read) in reached:
                            continue
                        reached.add((sent, read))
                        pending = sent - read
                        self.assertTrue(0 <= pending <= cap)
                        if pending:
                            todo.append((sent, read + 1))
                        if sent in sizes and pending + sizes[sent] <= cap:
                            count = sizes[sent]
                            self.assertLessEqual(sent % cap + count, cap)
                            todo.append((sent + count, read))
                        elif not pending:
                            self.assertEqual(sent, pages)
                    self.assertIn((pages, pages), reached)
