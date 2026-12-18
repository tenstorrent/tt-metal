# SPDX-License-Identifier: Apache-2.0
"""Enumerate asynchronous gathers, tilizers, QK results and NoC transfers for B16 sparse attention."""

import unittest


def schedule(mode):
    # NCRISC loads one 32-row stripe into CB21 per request. TRISC
    # consumes through CB23 and BRISC reads the ordered score tiles.
    capacity = 1 + (mode & 1)
    interleave = bool(mode & 2)
    stream = bool(mode & 4)
    reached = set()
    todo = [(0, 0, 0, 0)]
    while todo:
        state = todo.pop()
        if state in reached:
            continue
        reached.add(state)
        issued, tiled, scores, sent = state
        assert 0 <= sent <= scores <= tiled <= issued <= 4
        assert issued - tiled <= capacity
        if issued < 4 and issued - tiled < capacity:
            # No live gather may be overwritten, even on the second wrap.
            assert all(i % capacity != issued % capacity for i in range(tiled, issued))
            todo.append((issued + 1, tiled, scores, sent))
        if tiled < issued and (not interleave or scores == tiled):
            todo.append((issued, tiled + 1, scores, sent))
        if scores < tiled and (interleave or tiled == 4):
            todo.append((issued, tiled, scores + 1, sent))
        if sent < scores and (stream or scores == 4):
            todo.append((issued, tiled, scores, sent + 1))
    return reached


class SparseKV(unittest.TestCase):
    def test_all_interleavings(self):
        final = (4, 4, 4, 4)
        for mode in range(8):
            reached = schedule(mode)
            self.assertIn(final, reached)
            for state in reached - {final}:
                # Every unfinished state has at least one live transition.
                self.assertTrue(any(state[:i] + (x + 1,) + state[i + 1 :] in reached for i, x in enumerate(state)))
            self.assertEqual(any(a > b + 1 for a, b, _, _ in reached), bool(mode & 1))
            self.assertEqual(any(b < 4 and c for _, b, c, _ in reached), bool(mode & 2))
            self.assertEqual(any(c < 4 and d for _, _, c, d in reached), bool(mode & 4))

    def test_padding(self):
        for n in range(2049):
            valid = [max(0, min(32, n - j * 32)) for j in range(64)]
            finite = [max(0, min(32, max(1, n) - j * 32)) for j in range(64)]
            self.assertEqual(sum(valid), n)
            self.assertEqual(sum(finite), max(1, n))
            self.assertEqual(valid[1:], finite[1:])
            self.assertEqual(finite[0] - valid[0], int(n == 0))


if __name__ == "__main__":
    unittest.main()
