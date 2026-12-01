# t1096: PR 66680 description at head a428516beb69, every check run of the head read

PR: https://github.com/tenstorrent/tt-metal/pull/66680 (draft, branch `ttp/t711-draft-pr-to-tt-metal-main-h3-denoise-pre`).

## Check runs of head a428516beb6914bfc6aa9f8e17bc8457fcc45194 (read 03:57 PST 12-01)

`commits/<head>/check-runs?per_page=100&filter=all`, pages 1-4: total_count 105, 100 + 5 rows read, pages 3 and 4 empty. All rows: `check-runs.tsv`.

- failure, cancelled, timed_out: none.
- success 23, skipped 80, in_progress 2.
- The 2 in_progress rows are `Cycode: SAST` and `Cycode: Vulnerable Dependencies`, started 00:30:27 PST, never closed. Each has a later row of the same name and the same scan id that ended success (00:31:02 and 00:30:28 PST), so they are stale first rows, not open checks. The default `filter=latest` hides them (103 rows).
- By run: static checks 46607571448 (11 success, 2 skipped); Tier 1 minimax-h3 46607724301 (9 success, 8 skipped); PR gate 46607571798 (25 skipped), merge gate 46607572103 (34 skipped), LLK perf regression gate 46607571773 (11 skipped); Cycode 3 success.
- Tier 1 run 46607724301 (`gh run view`): workflow_dispatch, head a428516beb69, conclusion success, 17 jobs = 9 success + 8 skipped. The task spec and review #1090 say 10 passed, 7 skipped; the job list (also `../t1005/jobs.tsv`) says 9 and 8.

## Not run on this head

Tier 1 `model=dit-common` ("TT-DiT common unit tests", the job that runs `models/tt_dit/tests/unit/`, where the PR's new test file is). Its last run was 46053057874 on 80b3cbcb1f3e (failed the same way as main's scheduled run 46060941920, `../t834/NOTES.md`). Main 6e05edfdd307 has since changed the code two of those failing tests name (`min_blocked_pack_tiles=2`, `_force_copy_compile`). No CI run was started here (spec).

## Description

New text: `pr-66680-description.md`. Changed: "Merge with main" (head, the two merges, main's three changes in the cited files, attention line numbers 689 and 772-773 at this head), "Tests" (what ran on a428516beb69, what ran on 80b3cbcb1f3e), the tag's capital letter. The rest is as before.
Line numbers in the description were checked against a428516beb69 with `git show`.

## State (04:03 PST 12-01)

The description edit is in: the queued `gh pr edit 66680 --body-file -` returned 0 with the PR's URL at 04:02 PST. Nothing is left to do in this task.
Left for the coordinator: a Tier 1 `model=dit-common` run on a428516beb69, if wanted, and the ask for the user's yes to take the PR out of draft.
Read back at 04:06 PST: the live description equals `pr-66680-description.md`; the PR is an open draft at head a428516beb69, no review requests, updated 03:58:46 PST.
