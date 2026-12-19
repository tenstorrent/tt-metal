# SPDX-License-Identifier: Apache-2.0
"""Check join coverage, score reconstruction and handling of partial calls."""

import unittest

from report import summarize
from trial_table import reconcile, render


class TrialTable(unittest.TestCase):
    def setUp(self):
        tasks = [{"id": k, "difficulty": "test"} for k in ("one", "two", "three")]
        self.plan = {"family": "swe", "tasks": tasks}
        self.summary = dict(
            results={
                "one": dict(trial_name="trial1", passed=True, runtime_s=153),
                "two": dict(trial_name="trial2", passed=False, exception="AgentTimeoutError", unscored=True),
            },
            missing_results=["three"],
            raw=summarize(tasks, {"one"}),
            audited=summarize(tasks, set()),
            fetch_audit_pending=[],
            fetch_audit_decisions={"one": dict(verdict="fetched_fix", evidence="Retrieved the fix in step 2.")},
            service=dict(
                requests=2, requests_with_usage=1, completion_tokens=7, prompt_tokens=220, cached_prompt_tokens=128
            ),
            reply_scan=[dict(session_id="trial2__agent", findings=["missing_usage"])],
        )
        self.replies = [
            dict(
                session_id="trial2__agent",
                usage=None,
                content="private model content",
            ),
            dict(
                session_id="trial1__agent",
                usage=dict(prompt_tokens=220, completion_tokens=7, prompt_tokens_details=dict(cached_tokens=128)),
            ),
        ]

    def report(self):
        return "\n".join(render(reconcile(self.plan, self.summary, self.replies)))

    def test_interrupted_and_missing(self):
        result = self.report()
        self.assertIn("pass | fetched_fix | 153.0 | 1/1 | 92 | 7", result)
        self.assertIn("AgentTimeoutError | — | — | 0/1 | — | — | missing_usage", result)
        self.assertIn("missing | — | — | 0/0", result)
        self.assertIn("Retrieved the fix in step 2.", result)
        self.assertNotIn("private model content", result)

    def test_valid_reward_after_timeout(self):
        self.summary["results"]["one"]["exception"] = "AgentTimeoutError"
        self.assertIn("pass (AgentTimeoutError) | fetched_fix", self.report())

    def test_missing_decision(self):
        self.summary["fetch_audit_decisions"].clear()
        with self.assertRaises(ValueError):
            self.report()

    def test_wrong_counters(self):
        self.summary["service"]["requests"] += 1
        with self.assertRaises(ValueError):
            self.report()

    def test_wrong_score(self):
        self.summary["audited"] = self.summary["raw"]
        with self.assertRaises(ValueError):
            self.report()

    def test_wrong_identity(self):
        self.replies[1]["task_id"] = "two"
        with self.assertRaises(ValueError):
            self.report()
