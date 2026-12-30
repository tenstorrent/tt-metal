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


def reactions(logins, more=False):
    return {"pageInfo": {"hasNextPage": more}, "nodes": [{"user": {"login": r}} for r in logins]}


def thread(*comments, resolved=False, more_comments=False):
    first = {"url": "https://example/c", "reactions": reactions(comments[0]["reactions"])}
    return {
        "isResolved": resolved,
        "path": "src/a.cpp",
        "comments": {"pageInfo": {"hasNextPage": more_comments}, "nodes": [{"author": c["author"]} for c in comments]},
        "first": {"nodes": [first]},
    }


def pr_comment(body, author=BOT, reacted=(), minimized=False):
    return {
        "url": "https://example/i",
        "body": body,
        "isMinimized": minimized,
        "author": author,
        "reactions": reactions(reacted),
    }


LLK_FINDING = (
    "`src/a.cpp:12`\n\nThis loop never ends.\n\n<!-- llk-pr-reviewer -->\n_Posted by the **LLK PR Reviewer**._"
)
LLK_SUMMARY = "## Code review\n\nNo issues found.\n\n<!-- llk-pr-reviewer -->"


def pr(*threads, reviewers=(gate.COPILOT_LOGIN,), comments=()):
    return {"author": AUTHOR, "reviewers": list(reviewers), "threads": list(threads), "comments": list(comments)}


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


def test_long_thread_counts_as_acknowledged():
    assert gate.blocking_reason(pr(thread(comment(BOT), more_comments=True))) is None


def test_llk_finding_posted_as_pr_comment_blocks():
    reason = gate.blocking_reason(pr(comments=[pr_comment(LLK_FINDING)]))
    assert reason is not None and "src/a.cpp:12" in reason


def test_llk_summary_and_other_bot_comments_do_not_block():
    assert gate.blocking_reason(pr(comments=[pr_comment(LLK_SUMMARY), pr_comment("CI passed")])) is None


def test_llk_pr_comment_acknowledged_by_author_reaction_or_hiding():
    assert (
        gate.blocking_reason(
            pr(comments=[pr_comment(LLK_FINDING, reacted=[AUTHOR]), pr_comment(LLK_FINDING, minimized=True)])
        )
        is None
    )
    assert gate.blocking_reason(pr(comments=[pr_comment(LLK_FINDING, reacted=["carol"])])) is not None
