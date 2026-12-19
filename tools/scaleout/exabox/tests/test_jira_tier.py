#!/usr/bin/env python3
# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Which passing run may close a node's open health-check ticket."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

TESTS_DIR = Path(__file__).resolve().parent
SUITE_DIR = TESTS_DIR.parent / "health_check_test_suite"
sys.path.insert(0, str(SUITE_DIR / "test_infrastructure"))
sys.path.insert(0, str(SUITE_DIR))

from tiers import DEPRECATED_TIER_ALIASES, TIERS  # noqa: E402
from utils import jira_client  # noqa: E402
from utils.jira_client import OpenTicket, can_close, tier_label  # noqa: E402

NODE = "bh-glx-b02u02"
VERSIONS = {"fw_bundle": "19.17.10", "tt_smi": "3.0", "tt_kmd": "2.10"}
JIRA = {"jira_base_url": "https://jira.example", "jira_bearer_token": "t"}


def ticket(*tiers: str) -> OpenTicket:
    return OpenTicket("DCAMP-1", frozenset(["fabric-health-check", *(tier_label(t) for t in tiers)]))


def ok_response(json_body: dict) -> mock.Mock:
    resp = mock.Mock(ok=True, status_code=200)
    resp.json.return_value = json_body
    return resp


class TestCloseRule(unittest.TestCase):
    def test_daily_pass_closes_only_untiered_tickets(self):
        self.assertTrue(can_close(ticket(), "daily"))
        self.assertFalse(can_close(ticket("weekly"), "daily"))
        self.assertFalse(can_close(ticket("full"), "daily"))

    def test_weekly_pass_closes_daily_and_weekly_not_full(self):
        self.assertTrue(can_close(ticket(), "weekly"))
        self.assertTrue(can_close(ticket("weekly"), "weekly"))
        self.assertFalse(can_close(ticket("full"), "weekly"))
        self.assertFalse(can_close(ticket("weekly", "full"), "weekly"))

    def test_full_pass_closes_everything(self):
        self.assertTrue(can_close(ticket("weekly", "full"), "full"))

    def test_tiers_without_tests_close_no_tiered_ticket(self):
        for tier in ("flash", "pre_bmc_reboot", "post_bmc_reboot"):
            self.assertTrue(can_close(ticket(), tier))
            self.assertFalse(can_close(ticket("weekly"), tier))

    def test_deprecated_names_follow_tiers(self):
        self.assertEqual(jira_client._TIER_ALIASES, DEPRECATED_TIER_ALIASES)
        self.assertEqual(tier_label("deploy"), "fabric-health-check-weekly")
        self.assertFalse(can_close(ticket("weekly"), "medium"))

    def test_tiered_tickets_are_real_tiers(self):
        self.assertLessEqual(set(jira_client._CLOSED_BY), set(TIERS))
        for closers in jira_client._CLOSED_BY.values():
            self.assertLessEqual(closers, set(TIERS))


class TestJiraCalls(unittest.TestCase):
    def test_weekly_ticket_carries_tier_label_and_line(self):
        with mock.patch.object(jira_client.requests, "post", return_value=ok_response({"key": "DCAMP-9"})) as post:
            key = jira_client.create_jira_ticket(
                node=NODE,
                slurm_job_id="42",
                exit_code=1,
                test_output="boom",
                jira_site_url="https://site.example",
                jira_project_key="DCAMP",
                jira_issue_type="Bug",
                versions=VERSIONS,
                tier="deploy",
                **JIRA,
            )
        self.assertEqual(key, "DCAMP-9")
        fields = post.call_args.kwargs["json"]["fields"]
        self.assertEqual(fields["labels"], ["fabric-health-check", "fabric-health-check-weekly"])
        self.assertEqual(fields["summary"], f"[Fabric Health Check] Test failed on {NODE}")
        self.assertIn("*Tier:* weekly\n", fields["description"])

    def test_daily_ticket_keeps_the_base_label_only(self):
        with mock.patch.object(jira_client.requests, "post", return_value=ok_response({"key": "DCAMP-9"})) as post:
            jira_client.create_jira_ticket(
                node=NODE,
                slurm_job_id="42",
                exit_code=1,
                test_output="boom",
                jira_site_url="https://site.example",
                jira_project_key="DCAMP",
                jira_issue_type="Bug",
                versions=VERSIONS,
                tier="medium",
                **JIRA,
            )
        fields = post.call_args.kwargs["json"]["fields"]
        self.assertEqual(fields["labels"], ["fabric-health-check"])
        self.assertIn("*Tier:* daily\n", fields["description"])

    def test_search_returns_labels_of_the_exact_node(self):
        issues = [
            {"key": "DCAMP-2", "fields": {"summary": "[Fabric Health Check] Test failed on bh-glx-b02u08"}},
            {
                "key": "DCAMP-1",
                "fields": {
                    "summary": f"[Fabric Health Check] Test failed on {NODE}",
                    "labels": ["fabric-health-check", "fabric-health-check-weekly"],
                },
            },
        ]
        with mock.patch.object(jira_client.requests, "post", return_value=ok_response({"issues": issues})) as post:
            found = jira_client.find_open_ticket_for_node(node=NODE, jira_project_key="DCAMP", **JIRA)
        self.assertEqual(found, ticket("weekly"))
        self.assertIn("labels", post.call_args.kwargs["json"]["fields"])

    def test_version_update_adds_the_label(self):
        with mock.patch.object(jira_client.requests, "put", return_value=ok_response({})) as put:
            jira_client.update_jira_versions(
                ticket_key="DCAMP-1", versions=VERSIONS, add_label="fabric-health-check-weekly", **JIRA
            )
            body = put.call_args.kwargs["json"]
            self.assertEqual(body["update"], {"labels": [{"add": "fabric-health-check-weekly"}]})
            jira_client.update_jira_versions(ticket_key="DCAMP-1", versions=VERSIONS, **JIRA)
            self.assertNotIn("update", put.call_args.kwargs["json"])


if __name__ == "__main__":
    unittest.main()
