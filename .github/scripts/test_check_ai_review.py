# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Tests of the AI review gate on /codeowners ping.

Run with: python3 -m pytest .github/scripts/test_check_ai_review.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import check_ai_review as gate  # noqa: E402

AUTHOR = "alice"
BOT = {"login": "github-actions", "__typename": "Bot"}
COPILOT = {"login": gate.COPILOT_LOGIN, "__typename": "Bot"}


def comment(author, reactions=()):
    return {"author": author, "reactions": list(reactions)}


def thread(*comments, resolved=False):
    first = {
        "url": "https://example/c",
        "reactions": {"nodes": [{"user": {"login": r}} for r in comments[0]["reactions"]]},
    }
    return {
        "isResolved": resolved,
        "path": "src/a.cpp",
        "comments": {"nodes": [{"author": c["author"]} for c in comments]},
        "first": {"nodes": [first]},
    }


def pr(*threads, reviewers=(gate.COPILOT_LOGIN,)):
    return {"author": AUTHOR, "reviewers": list(reviewers), "threads": list(threads)}


def test_no_copilot_review_blocks():
    reason = gate.blocking_reason(pr(reviewers=["github-actions", "bob"]))
    assert reason is not None and "Copilot has not reviewed" in reason


def test_reviewed_with_no_findings_passes():
    assert gate.blocking_reason(pr()) is None


def test_open_ai_finding_blocks():
    reason = gate.blocking_reason(pr(thread(comment(COPILOT)), thread(comment(BOT))))
    assert reason is not None and "2 AI review comment(s)" in reason


def test_finding_acknowledged_by_resolve_reply_or_author_reaction():
    assert (
        gate.blocking_reason(
            pr(
                thread(comment(BOT), resolved=True),
                thread(comment(BOT), comment({"login": "carol", "__typename": "User"})),
                thread(comment(COPILOT, reactions=[AUTHOR])),
            )
        )
        is None
    )


def test_bot_reply_or_other_reaction_does_not_acknowledge():
    findings = gate.unacknowledged_findings(
        pr(thread(comment(BOT), comment(COPILOT)), thread(comment(BOT, reactions=["carol"])))
    )
    assert len(findings) == 2


def test_human_threads_do_not_block():
    assert gate.blocking_reason(pr(thread(comment({"login": "bob", "__typename": "User"})))) is None


def test_long_list_is_truncated():
    reason = gate.blocking_reason(pr(*[thread(comment(BOT)) for _ in range(gate.MAX_LISTED + 3)]))
    assert "and 3 more" in reason
