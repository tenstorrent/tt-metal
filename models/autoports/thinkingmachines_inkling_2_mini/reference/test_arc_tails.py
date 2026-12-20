# SPDX-License-Identifier: Apache-2.0

import unittest

from .arc_tails import select, window


class TestTails(unittest.TestCase):
    def test_last_hidden_predicts_last_generated(self):
        row = {"prompt_token_ids": [9, 8, 7], "token_ids": [1, 2, 3, 4, 5]}
        ids, start = window(row, 3)
        self.assertEqual(ids, [9, 8, 7, 1, 2, 3, 4])
        self.assertEqual(start, 4)
        self.assertEqual(ids[start + 1 :] + row["token_ids"][-1:], [3, 4, 5])
        with self.assertRaises(ValueError):
            window(row, 6)

    def test_stable_groups(self):
        rows = []
        scores = {}
        for i in range(24):
            key = f"{i:02d}"
            scores[key] = {"score": int(i > 4)}
            rows.append(
                dict(
                    task_id=key,
                    token_ids=[0] * (10 + i),
                    prompt_token_ids=[1],
                    usage=dict(prompt_tokens=1, completion_tokens=10 + i),
                    stream_done=True,
                    status=200,
                    error=None,
                    finish_reason="length" if i < 4 else "stop",
                )
            )
        chosen = select(rows[::-1], scores)
        self.assertEqual([row["task_id"] for row in chosen.values()], ["00", "01", "04", "23"])
        rows[7]["token_ids"].pop()
        with self.assertRaises(ValueError):
            select(rows, scores)
