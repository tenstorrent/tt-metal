# SPDX-License-Identifier: Apache-2.0
import unittest

from .fetch_index import build, task_index


class Evidence(unittest.TestCase):
    def setUp(self):
        self.row = dict(id="task", correct=True, response_ids=["x", "y"], review_candidates=["git pull", "git pull"])
        command = dict(index=0, command="git pull", review=True, result=dict(returncode=1, output="remote: blocked"))
        reply = dict(id="x", turn=1, tool_calls=1, tools=[command])
        other = dict(index=0, command="python -c 'import socket'", review=False, result=None)
        discarded = dict(id="z", turn=2, tool_calls=1, tools=[other])
        self.record = dict(replies=[reply, discarded], patch="+++ b/logic.py\n")

    def test_index(self):
        result = task_index(self.record, self.row)
        self.assertEqual(result["calls"], 2)
        self.assertEqual(result["missing_replies"], ["y"])
        self.assertEqual(result["unmatched_commands"], ["git pull"])
        self.assertEqual(result["coverage"]["extra_replies"], 1)
        self.assertEqual(result["coverage"]["no_result"], 1)
        self.assertEqual(result["coverage"]["command"], 2)
        self.assertEqual(result["tools"][0]["rc"], 1)
        self.assertEqual(result["tools"][0]["transfers"], [[1, "remote: blocked"]])
        self.assertEqual(result["changed"], ["b/logic.py"])
        self.assertNotIn("verdict", result)

    def test_incomplete(self):
        with self.assertRaises(ValueError):
            build(dict(tasks={}), dict(rows=[self.row]))
        self.record["replies"][0]["tool_calls"] += 1
        with self.assertRaises(ValueError):
            task_index(self.record, self.row)

    def test_duplicate(self):
        self.record["replies"].append(self.record["replies"][0])
        with self.assertRaises(ValueError):
            task_index(self.record, self.row)
