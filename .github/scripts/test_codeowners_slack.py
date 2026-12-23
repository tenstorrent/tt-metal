# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Network-free tests for codeowners_slack.py. Run with `pytest .github/scripts/test_codeowners_slack.py`."""

import http.client
import io
import json
import sys
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import codeowners_slack


class FakeSlack:
    """Stands in for urlopen: records each call and answers with the replies queued for its method."""

    def __init__(self, replies):
        self.replies = {method: list(queue) for method, queue in replies.items()}
        self.calls = []

    def __call__(self, request, timeout):
        url = urllib.parse.urlparse(request.full_url)
        method = url.path.rsplit("/", 1)[-1]
        args = json.loads(request.data) if request.data else dict(urllib.parse.parse_qsl(url.query))
        self.calls.append((method, args))
        reply = self.replies[method].pop(0)
        if isinstance(reply, Exception):
            raise reply
        return io.BytesIO(reply if isinstance(reply, bytes) else json.dumps(reply).encode())

    def sent(self, method):
        return [args for name, args in self.calls if name == method]


@pytest.fixture
def slack(monkeypatch):
    def install(**replies):
        fake = FakeSlack({name.replace("_", "."): queue for name, queue in replies.items()})
        monkeypatch.setattr(codeowners_slack.urllib.request, "urlopen", fake)
        return fake

    monkeypatch.delenv("CODEOWNERS_ADMIN_SLACK_IDS", raising=False)
    return install


def members(*users, cursor=""):
    return {"ok": True, "members": list(users), "response_metadata": {"next_cursor": cursor}}


def test_invite_reads_every_member_page_and_adds_only_missing_users(slack):
    fake = slack(conversations_members=[members("U1", cursor="p2"), members("U2")], conversations_invite=[{"ok": True}])
    codeowners_slack.invite("t", "C", ["U1", "U2", "U3", "", "U3", "U4"])
    assert [call.get("cursor") for call in fake.sent("conversations.members")] == [None, "p2"]
    assert fake.sent("conversations.invite") == [{"channel": "C", "users": "U3,U4", "force": True}]


def test_invite_sends_nothing_when_everyone_is_present(slack):
    fake = slack(conversations_members=[members("U1", "U2")])
    codeowners_slack.invite("t", "C", ["U1", "U2"])
    assert not fake.sent("conversations.invite")


def test_invite_does_nothing_when_a_member_page_fails(slack, capsys):
    fake = slack(conversations_members=[members("U1", cursor="p2"), {"ok": False, "error": "ratelimited"}])
    codeowners_slack.invite("t", "C", ["U2"])
    assert not fake.sent("conversations.invite")
    assert "::warning::Slack conversations.members failed: ratelimited" in capsys.readouterr().out


def test_report_goes_in_the_existing_thread(slack):
    fake = slack(chat_postMessage=[{"ok": True, "ts": "2"}])
    codeowners_slack.report("t", "C", "body\n", "1", "", "")
    (sent,) = fake.sent("chat.postMessage")
    assert (sent["thread_ts"], sent["text"]) == ("1", "body")


def test_report_without_a_ping_starts_its_own_thread(slack):
    fake = slack(chat_postMessage=[{"ok": True, "ts": "7"}, {"ok": True, "ts": "8"}])
    codeowners_slack.report("t", "C", "body", "", "https://pr", "title")
    parent, reply = fake.sent("chat.postMessage")
    assert "thread_ts" not in parent and "<https://pr|title>" in parent["text"]
    assert (reply["thread_ts"], reply["text"]) == ("7", "body")


def test_report_stops_when_its_parent_message_fails(slack):
    fake = slack(chat_postMessage=[{"ok": False, "error": "not_in_channel"}])
    codeowners_slack.report("t", "C", "body", "", "", "")
    assert len(fake.sent("chat.postMessage")) == 1


def test_report_invites_and_mentions_the_admins(slack, monkeypatch):
    monkeypatch.setenv("CODEOWNERS_ADMIN_SLACK_IDS", "A1, A2")
    fake = slack(
        conversations_members=[members("A1")],
        conversations_invite=[{"ok": True}],
        chat_postMessage=[{"ok": True, "ts": "2"}],
    )
    codeowners_slack.report("t", "C", "body", "1", "", "")
    assert fake.sent("conversations.invite")[0]["users"] == "A2"
    assert fake.sent("chat.postMessage")[0]["text"] == "<@A1> <@A2>\nbody"


@pytest.mark.parametrize(
    "failure",
    [
        urllib.error.HTTPError("u", 500, "server error", None, None),
        urllib.error.URLError("no route"),
        TimeoutError("timed out"),
        http.client.IncompleteRead(b"{"),
        b'{"ok": tr',
    ],
    ids=["http_500", "unreachable", "timeout", "incomplete_read", "truncated_json"],
)
def test_a_failed_call_is_a_warning_not_an_error(slack, monkeypatch, capsys, failure):
    slack(conversations_members=[failure])
    monkeypatch.setenv("SLACK_BOT_TOKEN", "t")
    monkeypatch.setattr(sys, "argv", ["codeowners_slack.py", "invite", "--channel", "C", "--users", "U1"])
    assert codeowners_slack.main() == 0
    assert "::warning::Slack conversations.members failed" in capsys.readouterr().out
