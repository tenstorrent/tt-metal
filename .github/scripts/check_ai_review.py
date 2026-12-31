# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Decide whether a PR's code owners may be pinged: Copilot has reviewed it and every AI review finding is acknowledged.

The AI reviewers (Copilot, the LLK PR Reviewer, the Skills-Based and Tenstorrent Domain reviews) post their verdict
as a summary review ("No actionable issues", "Changes recommended", ...) and each finding as an inline review thread.
Only the findings count here: a finding is acknowledged when its thread is resolved, a person has replied in it, or
the PR author has reacted to its first comment. The LLK PR Reviewer posts a finding it cannot anchor inline as a PR
comment that starts with its location; that one is acknowledged by the PR author's reaction or by hiding it.

Environment: GITHUB_TOKEN, GITHUB_REPOSITORY, PR_NUMBER. Exits 0 when the ping may go ahead, 1 with the reason for the
PR author on stdout when it may not. An API failure prints a warning and exits 0, so it never blocks a ping.
"""

import json
import os
import sys
import urllib.request

COPILOT_LOGIN = "copilot-pull-request-reviewer"
LLK_REVIEWER_MARKER = "<!-- llk-pr-reviewer -->"
# The LLK PR Reviewer's summaries and notes; its findings start with their `path:line` location instead.
LLK_SUMMARY_PREFIX = "## Code review"
MAX_LISTED = 10

QUERY = """
query($owner: String!, $name: String!, $number: Int!, $threads: String, $reviews: String, $comments: String) {
  repository(owner: $owner, name: $name) {
    pullRequest(number: $number) {
      author { login }
      reviews(first: 100, after: $reviews) {
        pageInfo { hasNextPage endCursor }
        nodes { author { login } }
      }
      reviewThreads(first: 100, after: $threads) {
        pageInfo { hasNextPage endCursor }
        nodes {
          isResolved
          path
          comments(first: 50) { pageInfo { hasNextPage } nodes { author { login __typename } } }
          first: comments(first: 1) {
            nodes { url reactions(first: 100) { pageInfo { hasNextPage } nodes { user { login } } } }
          }
        }
      }
      comments(first: 100, after: $comments) {
        pageInfo { hasNextPage endCursor }
        nodes {
          url
          body
          isMinimized
          author { login __typename }
          reactions(first: 100) { pageInfo { hasNextPage } nodes { user { login } } }
        }
      }
    }
  }
}
"""


def graphql(token: str, query: str, variables: dict) -> dict:
    request = urllib.request.Request(
        "https://api.github.com/graphql",
        data=json.dumps({"query": query, "variables": variables}).encode(),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=30) as response:
        body = json.load(response)
    if body.get("errors"):
        raise RuntimeError(body["errors"])
    return body["data"]


def fetch_pr(token: str, repository: str, number: int) -> dict:
    """The PR author, the logins of its reviewers, its review threads and its comments, over every page."""
    owner, name = repository.split("/", 1)
    reviewers, threads, comments = [], [], []
    cursors = {"threads": None, "reviews": None, "comments": None}
    more_threads = more_reviews = more_comments = True
    author = None
    while more_threads or more_reviews or more_comments:
        pr = graphql(token, QUERY, {"owner": owner, "name": name, "number": number, **cursors})["repository"][
            "pullRequest"
        ]
        author = (pr["author"] or {}).get("login")
        if more_reviews:
            reviewers += [(r["author"] or {}).get("login") for r in pr["reviews"]["nodes"]]
            more_reviews = pr["reviews"]["pageInfo"]["hasNextPage"]
            cursors["reviews"] = pr["reviews"]["pageInfo"]["endCursor"]
        if more_threads:
            threads += pr["reviewThreads"]["nodes"]
            more_threads = pr["reviewThreads"]["pageInfo"]["hasNextPage"]
            cursors["threads"] = pr["reviewThreads"]["pageInfo"]["endCursor"]
        if more_comments:
            comments += pr["comments"]["nodes"]
            more_comments = pr["comments"]["pageInfo"]["hasNextPage"]
            cursors["comments"] = pr["comments"]["pageInfo"]["endCursor"]
    return {"author": author, "reviewers": reviewers, "threads": threads, "comments": comments}


def reacted_by(comment: dict, login: str) -> bool:
    # Past the first 100 reactions, a bot comment has had plenty of attention; it counts as acknowledged.
    reactions = comment["reactions"]
    return reactions["pageInfo"]["hasNextPage"] or any(
        (r["user"] or {}).get("login") == login for r in reactions["nodes"]
    )


def unacknowledged_findings(pr: dict) -> list[dict]:
    """The review threads an AI reviewer started that nobody has resolved, answered or reacted to as the author."""
    findings = []
    for thread in pr["threads"]:
        comments = thread["comments"]["nodes"]
        if not comments or thread["isResolved"]:
            continue
        starter = comments[0]["author"] or {}
        if starter.get("__typename") != "Bot":
            continue
        # A thread of more than 50 comments has had replies; it counts as acknowledged.
        if thread["comments"]["pageInfo"]["hasNextPage"]:
            continue
        if any((c["author"] or {}).get("__typename") == "User" for c in comments[1:]):
            continue
        first = thread["first"]["nodes"][0]
        if reacted_by(first, pr["author"]):
            continue
        findings.append({"path": thread["path"], "url": first["url"], "reviewer": starter["login"]})
    for comment in pr["comments"]:
        body = comment["body"]
        if (
            (comment["author"] or {}).get("__typename") != "Bot"
            or LLK_REVIEWER_MARKER not in body
            or body.lstrip().startswith(LLK_SUMMARY_PREFIX)
            or comment["isMinimized"]
            or reacted_by(comment, pr["author"])
        ):
            continue
        location = body.lstrip().split("`")[1] if body.lstrip().startswith("`") else "PR comment"
        findings.append({"path": location, "url": comment["url"], "reviewer": comment["author"]["login"]})
    return findings


def blocking_reason(pr: dict) -> str | None:
    """The message for the PR author when the ping may not go ahead, or None when it may."""
    if COPILOT_LOGIN not in pr["reviewers"]:
        return (
            "❌ **CodeOwners ping not sent:** Copilot has not reviewed this PR yet.\n\n"
            "Request a review from **Copilot** under Reviewers, address its comments, then ping again."
        )
    findings = unacknowledged_findings(pr)
    if not findings:
        return None
    lines = [
        f"❌ **CodeOwners ping not sent:** {len(findings)} AI review comment(s) are not acknowledged yet.",
        "",
        "Resolve each one, reply to it, or react to it, then ping again. One posted as a PR comment rather than on a "
        "line can't be resolved or replied to: react to it or hide it.",
        "",
    ]
    lines += [f"- [`{f['path']}`]({f['url']}) ({f['reviewer']})" for f in findings[:MAX_LISTED]]
    if len(findings) > MAX_LISTED:
        lines.append(f"- … and {len(findings) - MAX_LISTED} more")
    return "\n".join(lines)


def main() -> int:
    try:
        pr = fetch_pr(os.environ["GITHUB_TOKEN"], os.environ["GITHUB_REPOSITORY"], int(os.environ["PR_NUMBER"]))
    except Exception as error:  # noqa: BLE001 - an outage must not stop the ping
        print(f"::warning::Could not check the AI review state, pinging anyway: {error}", file=sys.stderr)
        return 0
    reason = blocking_reason(pr)
    if reason is None:
        return 0
    print(reason)
    return 1


if __name__ == "__main__":
    sys.exit(main())
