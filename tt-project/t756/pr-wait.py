#!/usr/bin/env python3
"""PR 66861 wait (task #756): CI on head fdee1aa99e3 and the queued body edit, read without a token.

pr-wait.py probe    retry_when: exit 1 while CI runs or the body edit is still queued for the
                    workstation; exit 0 once there is something to report (all good, or a problem)
pr-wait.py settle   on_pass_cmd: exit 0 and write the done hand-off to $TTP_RESULT only when the
                    head, draft state, files, body and every check are as the task wants; else
                    print what is off and exit 3, so the task wakes to look

Reads go through the harness's ttp.ghanon (the host's shared anonymous budget, cached), never gh.
Nothing here writes to GitHub. A finished check listing is reused from the cache, so a long wait
for the workstation costs no further calls. The checks are read once more after the body edit, which
is a pull request event of its own and can start checks on the same head.
"""
import json
import os
import signal
import sys
import time

ROOT = "/home/smarton/fasth3/tt-metal"
sys.path.insert(0, ROOT + "/tt-project/harness/runtime")
from ttp import ghanon, ghqueue  # noqa: E402

REPO = "tenstorrent/tt-metal"
PR = 66861
URL = f"https://github.com/{REPO}/pull/{PR}"
HEAD = "fdee1aa99e3e3b76f3ee99bf1eb45860b224092f"
FILES = {"models/tt_dit/models/MiniMaxH3.md",
         "models/tt_dit/models/transformers/minimax_h3/attention_minimax_h3.py"}
MARKS = ("The flag has no CPU test", "case matters")    # only the new body (t754/pr-body.md) has both
KEY = "f86f6f1e928abed21d08d93b6c5ebae9"                 # the queued `gh pr edit 66861 --body ...`
PUSHED = 1795427921                                      # 01:58 PST 2026-11-23, the fast-forward push
CI_FROM = PUSHED + 20 * 60
CI_DEADLINE = PUSHED + 6 * 3600
BODY_DEADLINE = PUSHED + 30 * 3600
AFTER_EDIT = 10 * 60                                     # checks an edit starts are listed and mostly done by then
AFTER_KEY = "t756 checks after the body edit, page "    # a cache key first written after the edit's answer
TTL, PIN = 25 * 60, 30 * 86400
PASSING = ("success", "skipped", "neutral")
NO_PUSH = "draft PR to main; nothing goes to ltx-rt or ttp/t48-ltx25-integrated"


def check_runs(ttl, key=None):
    runs, total, page = [], 0, 1
    while True:
        got = ghanon.get(f"repos/{REPO}/commits/{HEAD}/check-runs?per_page=100&page={page}", ttl,
                         key=key and key + str(page))
        some = got.get("check_runs") or []
        runs += some
        total = got.get("total_count") or 0
        if len(runs) >= total or len(some) < 100:
            return runs, total
        page += 1


def finished(runs, total):
    return bool(runs) and len(runs) >= total and all(r["status"] == "completed" for r in runs)


def checks_off(runs, total, late):
    """None when every listed check is complete and none failed, else (state, reason)."""
    if not runs or len(runs) < total:
        return late, f"check runs listed on {HEAD[:11]}: {len(runs)} of {total}"
    failed = [r for r in runs if r["status"] == "completed" and r["conclusion"] not in PASSING]
    if failed:
        return "judge", "not passing: " + "; ".join(
            f"{r['name']} ({r['conclusion']}) {r.get('html_url')}" for r in failed[:10])
    pending = sorted({r["name"] for r in runs if r["status"] != "completed"})
    if pending:
        return late, f"{len(pending)} of {len(runs)} checks still running on {HEAD[:11]}: " + ", ".join(pending[:6])
    return None


def pst(t):
    os.environ["TZ"] = "America/Los_Angeles"
    time.tzset()
    return time.strftime("%H:%M PST %Y-%m-%d", time.localtime(t))


def look(ttl, now):
    """("wait" | "judge", reason) or ("ok", facts)."""
    if now < CI_FROM:
        return "wait", f"CI on {HEAD[:11]} started 01:58 PST; first read from {pst(CI_FROM)}"
    try:
        runs, total = check_runs(PIN)
    except ghanon.Unreadable:       # a cached refusal: the read below retries it once it is older than ttl
        runs, total = [], 0
    if not finished(runs, total):
        runs, total = check_runs(ttl)
    off = checks_off(runs, total, "judge" if now > CI_DEADLINE else "wait")
    if off:
        return off

    out = ghqueue.outbox()
    if (out / f"{KEY}.q").exists() or (out / f"{KEY}.taken").exists():
        return ("judge" if now > BODY_DEADLINE else "wait"), \
            f"all {len(runs)} checks passed or were skipped; the body edit is still queued for the workstation"
    try:
        answer = json.loads((out / f"{KEY}.done").read_text())
    except (OSError, ValueError):
        answer = {}
    edited = (answer.get("at") or 0) if answer.get("rc") == 0 else 0
    if now < edited + AFTER_EDIT:
        return "wait", f"the workstation ran the body edit at {pst(edited)}; the checks are read again from " \
                       f"{pst(edited + AFTER_EDIT)}"
    late = "judge" if now > max(CI_DEADLINE, edited + 2 * 3600) else "wait"
    runs, total = check_runs(ttl, AFTER_KEY)
    off = checks_off(runs, total, late)
    if off:
        return off

    st = ghanon.get(f"repos/{REPO}/commits/{HEAD}/status?per_page=100", ttl)
    if st.get("statuses") and st.get("state") != "success":
        bad = [f"{s.get('context')} ({s.get('state')})" for s in st["statuses"] if s.get("state") != "success"]
        return (late if st.get("state") == "pending" else "judge"), \
            "commit statuses not passing: " + ", ".join(bad[:10])

    pr = ghanon.get(f"repos/{REPO}/pulls/{PR}", ttl)
    off = []
    if (pr.get("head") or {}).get("sha") != HEAD:
        off.append(f"head is {(pr.get('head') or {}).get('sha')}, not {HEAD}")
    if pr.get("state") != "open" or pr.get("merged"):
        off.append(f"state {pr.get('state')}, merged {pr.get('merged')}")
    if not pr.get("draft"):
        off.append("the PR is no longer a draft")
    if pr.get("requested_reviewers") or pr.get("requested_teams"):
        off.append("reviewers are requested")
    if pr.get("changed_files") != len(FILES):
        off.append(f"{pr.get('changed_files')} changed files, not {len(FILES)}")
    if off:
        return "judge", "; ".join(off)
    if not all(m in (pr.get("body") or "") for m in MARKS):
        # a spent budget serves a read up to ghanon.STALE_S old, so the old body can outlive the edit that long
        if answer.get("rc") == 0 and now - (answer.get("at") or 0) < ghanon.STALE_S + ttl:
            return "wait", "the workstation ran the body edit; the cached read still shows the old body"
        return "judge", (f"the body lacks {MARKS}; the workstation's answer: rc {answer.get('rc')}, "
                         f"{(answer.get('stderr') or answer.get('stdout') or 'none on file')[:300]!r}")
    files = ghanon.get(f"repos/{REPO}/pulls/{PR}/files?per_page=100", ttl)
    names = {f.get("filename") for f in files}
    if names != FILES:
        return "judge", f"PR files are {sorted(names)}"
    return "ok", {"runs": runs, "answer": answer, "additions": pr.get("additions"), "deletions": pr.get("deletions")}


def handoff(facts):
    runs = facts["runs"]
    count = {c: sum(r["conclusion"] == c for r in runs) for c in PASSING}
    quiet = sorted({f"{r['name']} ({r['conclusion']})" for r in runs if r["conclusion"] != "success"})
    at = facts["answer"].get("at") if facts["answer"].get("rc") == 0 else None
    body = "The body is the new one" + (f" (the workstation applied it at {pst(at)})" if at else "") + \
        ": it says the flag has no CPU test and that the value's case matters."
    ci = f"Checks on that head: {count['success']} passed, {count['skipped']} skipped, {count['neutral']} neutral, 0 failed."
    names = ", ".join(quiet[:30]) + (f" and {len(quiet) - 30} more" if len(quiet) > 30 else "")
    if quiet:
        ci += (f" Not a pass and not a failure: {names}. A skipped check is one its job's own condition left out "
               "for this PR; GitHub counts skipped and neutral as passing.")
    return {
        "status": "done",
        "summary": (
            f"Draft PR 66861 now has the reviewed fix. PR head: {HEAD}, published at 01:58 PST 2026-11-23 as a "
            "fast-forward from 57a777682a0b with `ttp push --own --detach` (no rebase, squash or force-push, no "
            f"other commit, no tt-project/ file). {body} The PR against main is only attention_minimax_h3.py and "
            f"MiniMaxH3.md (+{facts['additions']}/-{facts['deletions']}). {ci} The PR is still a draft with no "
            "reviewers requested. All of this was read from GitHub without a token by tt-project/t756/pr-wait.py."),
        "conclusion": f"PR head {HEAD}; body applied; "
                      + (f"no failed check; left out by their own job conditions, not failures: {names}"
                         if quiet else "every check passed"),
        "pr": URL,
        "no_push": NO_PUSH,
        "cells": ["ff-push", "body", "ci-read"],
        "self_check": (
            "Start check: review #755 passed head fdee1aa99e3 (run 2886). Step 1: fast-forward only, `ttp checks` "
            "3 of 3, pushed by `ttp push --own --detach`; the PR head was read back from the public API. Step 2: "
            "edit-pr-body.sh was run once (exit 75, queued); the workstation applied it and the live body has both "
            "marker sentences. Step 3: pr-wait.py settle read the head, draft state, reviewers, the two files, the "
            "body and every check run and commit status on the head (the checks once more after the body edit); "
            "it writes this hand-off only when all agree. "
            "This task added no diff of its own: the only new commit, fdee1aa99e3, is the one review #755 passed."),
        "artifacts": [URL, ROOT + "/tt-project/t756/pr-wait.py",
                      ROOT + "/tt-project/state/pushes/t756-20261123-095841-696004.json"],
        "metrics": {"checks_passed": count["success"], "checks_skipped": count["skipped"],
                    "checks_neutral": count["neutral"], "checks_failed": 0},
    }


def _alarm(*_):
    raise TimeoutError("50 s without an answer")


def main(argv):
    mode = argv[1] if len(argv) > 1 else ""
    if mode not in ("probe", "settle"):
        print(__doc__)
        return 2
    not_yet = 1 if mode == "probe" else 3
    signal.signal(signal.SIGALRM, _alarm)
    signal.alarm(50)
    try:
        state, what = look(TTL if mode == "probe" else 4 * TTL, time.time())
    except (ghanon.Spent, ghanon.Unreadable, OSError) as e:
        print(f"pr-wait: no answer from GitHub yet: {type(e).__name__}: {e}")
        return not_yet
    except Exception as e:      # a fault in this script or an answer it cannot read: wake the task
        print(f"pr-wait: broken: {type(e).__name__}: {e}")
        return 2 if mode == "probe" else 3
    finally:
        signal.alarm(0)
    if state != "ok":
        print(f"pr-wait: PR {PR}: {'to look at' if state == 'judge' else 'waiting'}: {what}")
        return not_yet if state == "wait" or mode == "settle" else 0
    print(f"pr-wait: PR {PR}: head {HEAD[:11]}, new body, {len(what['runs'])} checks, none failed")
    if mode == "settle":
        result = os.environ.get("TTP_RESULT")
        if not result:
            print("pr-wait: TTP_RESULT is not set; nothing written")
            return 3
        os.makedirs(os.path.dirname(result), exist_ok=True)
        with open(result + ".tmp", "w") as f:
            json.dump(handoff(what), f, indent=1)
        os.replace(result + ".tmp", result)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
