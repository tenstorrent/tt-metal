# t617: PR 65292 readiness read, and the 22-branch delete (2026-11-12 ~00:20 PST)

## A. Draft PR 65292 (PR-1, YUV export default), read over the Mac GitHub route
`gh pr view 65292 --json ...`:
- state = OPEN, isDraft = True
- headRefOid = f0deae4bbed5d195c8d865278a70d4136e62d34d (the head review #613 passed)
- mergeable = MERGEABLE, mergeStateStatus = BLOCKED, reviewDecision = REVIEW_REQUIRED (BLOCKED is only the required approving review)
- comments 0, reviews 0; `gh api .../pulls/65292/comments` = `[]` (no review-line comments)

`gh pr checks 65292`: 3 pass, 0 fail, 0 pending, 0 skipped:
```
Cycode: SAST	pass
Cycode: Secrets	pass
Cycode: Vulnerable Dependencies	pass
```
Only the Cycode scans have run. No repo CI workflow (pre-commit, all-post-commit) has run on this draft head. The body lists all-post-commit as an open checklist item.

Body: current, so it was not edited. It names the 3 changed files (diff vs merge-base: +130/-4). It says YUV export is on by default for single-host runs whose VAE layout supports it, that `LTX_YUV_EXPORT=0` opts out, and that `wide_rows=T <= 32`. It also says "this head has not run on a device".

## B. Branch deletes (user #473 consolidation)
Pre-checks (after `git fetch origin`):
- the remote sha, re-read with `git ls-remote` right before each delete, equals the sha in the list
- each sha is an ancestor of both origin/ltx-rt 85b0c0db242 and origin/ttp/t48-ltx25-integrated 1cbd0714a00
- `gh pr list --author @me --state open` heads: t610, t611, t609, t11249, t7079, ltx23-main-pr, t68, t59, t27, smarton/ltx-rt-pr1-cache-quality-20260904. None of these is on the list.

Each delete was `git push --force-with-lease=refs/heads/<b>:<sha> ssh://git@github.com/tenstorrent/tt-metal.git --delete <b>`. origin's push URL is rewritten to https by the global pushInsteadOf, and https relies on gh's credential helper, which is logged out on blx04. So the deletes used the ssh URL over the forwarded agent route instead.

Deleted (22/22, all rc=0, "[deleted]"):
t107, t113, t117, t125, t13, t154, t20, t22, t26, t31, t44, t48-integrate-all-ltx-2-5-wins-on-one-branch, t48-notes-archive, t52, t55, t67, t69, t72, t73, t8, t91, t92 (full names and shas: tt-project/state/branch-consolidation-20261110/remote-prune-list.txt).
Skipped: none. Log: tt-project/state/runs/2373/deletes.log.
All 22 commits stay reachable from ltx-rt and t48, so no work was lost.
