# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import random
import unittest
from array import array

from ..tools.reuse_report import Prefix, measure


class Reuse(unittest.TestCase):
    def test_shared_branches(self):
        rng = random.Random(119)
        trie = Prefix()
        seen = [()]
        for _ in range(400):
            old = rng.choice(seen)
            ids = old[: rng.randrange(len(old) + 1)] + tuple(rng.randrange(4) for _ in range(rng.randrange(14)))
            expected = max(
                next((i for i, (a, b) in enumerate(zip(seq, ids)) if a != b), min(len(seq), len(ids))) for seq in seen
            )
            self.assertEqual(trie.add(array("I", ids)), expected)
            seen.append(ids)

    def test_worker_and_session_boundaries(self):
        def row(n, m, cached, session):
            return dict(
                session_id=session,
                prompt_token_ids=list(range(n)),
                token_ids=list(range(n, n + m)),
                usage=dict(prompt_tokens=n, completion_tokens=m, prompt_tokens_details={"cached_tokens": cached}),
            )

        a = row(128, 130, 0, "a")
        b = row(260, 1, 128, "a")
        c = row(260, 1, 256, "c")
        counts = measure([a, b, c])
        self.assertEqual(counts["repeated"], 129)
        self.assertEqual(counts["including_terminal"], 130)
        self.assertEqual(counts["partial_or_final"], 1)
        self.assertEqual(counts["full_page_repeats"], 128)
        self.assertEqual(counts["cached_beyond_history"], 256)
        self.assertEqual(measure([a, row(256, 1, 128, "a")])["full_page_repeats"], 0)
        with self.assertRaises(ValueError):
            measure([row(256, 1, 129, "b")])
