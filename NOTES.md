# t977 notes (worker run 3478, written 08:37 PST 11-28)

## State
- Code: ONE commit eeae46c15f302d4b14800cdc84a74d3557fb9278 on ttp/t977-continue-10eros-max-10-s-text-cell-runs-, base c4776d4f357
  (= origin/ltx-rt at 08:20 PST). HEAD must stay exactly this commit until it is pushed: `tt-project/` and this file
  are untracked on purpose (commit them only after the code push, apart from code, then `ttp push --own --detach`).
- Host tests: 69 passed (3 files, command in result.json self_check). New tests fail on the base (ImportError SolTextCell).
- `ttp checks --target origin/ltx-rt`: 4 checks passed on eeae46c15f30 (run 3478; the added-test rerun was skipped
  because ltx-unit-tests.sh collects none of them).
- Lean-code verdict: pass, for eeae46c15f30 (runs/3478/ponytail.json; copy tt-project/t977/ponytail-eeae46c15f30.json).
  A NEW RUN NEEDS ITS OWN $TTP_RUN_DIR/ponytail.json: copy that file there before `ttp push` (same head).
- Machine change #6569 covers /home/smarton/fasth3/data/t977 (tree snapshot, jit reflink copy, weight links, out).

## Two detached jobs (both started in run 3478)
1. ms977 (Step 1, motion_smoothness rows of #946's 5 seeds): rc file runs/3478/ms977.rc. Ends about 09:30 PST.
   Output: /home/smarton/fasth3/data/t977/post/vbsum.txt, ms.done; it appends the motion section to
   /home/smarton/fasth3/data/t946/post/final.txt and writes t946's post.done.
   Rule: within spread if |gap| <= dense's seed sd; lower only if beyond it and over 2 x the gap's standard error.
   Lower: no default, no push, hand-off line `open condition:`.
   Then add the motion rows to /home/smarton/fasth3/private/sol10-text-9pct-sheet/index.html.
2. chain977 (Step 4, device proof): rc file runs/3478/chain977.rc; chain files tt-project/t977/chain977a.{state,log,results,done}.
   One preemptable 600 s blx04 broker job: `run977.sh cell eeae46c15f30` (plan `cell` of drive_t977.py: warm text 10 s,
   image 10 s, text 6 s; served text 10 s, image 10 s, text 6 s, text 10 s, image 10 s, text 6 s; 9 grid points).
   Results: /home/smarton/fasth3/data/t977/out/cell/results.jsonl; job log out/cell/batch/run.log.
   Read-out: `python3 tt-project/t977/judge977.py` (exit 0 = every Step 4 check passed). It checks: 0 programs and 0
   traces added on served requests, attention line tau 1.97 only on text 10 s, free L1 and DRAM not falling after the
   first served request, kept share about 9% (text 10 s) / 20% (others) from the warm gens, image 10 s and text 6 s
   within 0.6 s of #960 job 077 (13.93 s, 7.25 s), text 10 s under 13.1 s (#946: 12.70 s).
   Denoise tracing is quad-only (4x8 preset has no trace_denoise): on blx04 traces are 0 by construction; the third
   trace at the 10 s rung is covered by host tests only. Say so in the hand-off.
   A failed job: quote the last 20 lines of run.log and its first error line before naming a cause. A kernel
   compile that ran out the 600 s (stopped file) is a rerun of the same chain with the warmed jit, not a finding.

## Next steps once both ended
1. `cat /home/smarton/fasth3/data/t977/post/vbsum.txt`; apply the rule; sheet rows.
2. `python3 tt-project/t977/judge977.py`.
3. Both pass: `git fetch origin ltx-rt`; if the tip moved, rebase, rerun the named host tests, `ttp checks --target
   origin/ltx-rt`, a new lean verdict for the new head, and apply the carry rule for the device job (a landing that
   edits a function body this change edits reruns the job). Then `cp tt-project/t977/ponytail-eeae46c15f30.json
   $TTP_RUN_DIR/ponytail.json; ttp push --detach` (add --land if asked).
4. After the push: `ttp note "landed: <sha> ..."`; `ttp note --to sulphur` (commit; applies with H3_SOL_ATTN,
   H3_SOL_TAU and H3_SOL_POOLED all unset on v1t/v1tm text jobs over 6 s up to 10 s; off: H3_SOL_TAU or H3_SOL_POOLED
   set, H3_SOL_ATTN=1 = the plain preset, H3_SOL_ATTN=0 = dense; warm a 10 s rung with BOTH a text and an image gen,
   else the first request of the other kind builds its programs at request time; ends `[Authored by AI]`);
   `tt-project/harness/bin/fasth3-gap-row 10pct-kept 0.55 <sha> 977`; `ttp obligation progress o93`.
5. Commit tt-project/t977 and NOTES.md on the task branch (not code), `ttp push --own --detach`; `tp-commit --check`.
6. Hand-off: clip 12.70 s against 3.7 s, gap 9.0 s; reconcile 3 x 1779 + 5 x 1128 ms + 1.73 s stages = 12.70 s.
   Say: Option B (one pre-pass per rows, a route program per tau) instead of pre-passes per (rows, tau); Mystic (v1tm)
   gets the cell unmeasured; warm-up runs one more forward; update (a)'s weights rebuild was not needed (the v1t
   converted weights at t807 survived; t648 held the other Eros file); sulphur's own H3_SOL_* settings unconfirmed.

## State at the end of run 3507 (2026-11-28, about 10:25 PST)
- Head: ad4804c33efe (the one code commit, rebased onto origin/ltx-rt 955a0ebe2aa; 7 files, +198/-75). The first
  device job (129) ran on eeae46c15f3, before the rebase; its results are in data/t977/out/cell-129-eeae46c15f30/.
- Step 1: done. motion_smoothness dense 0.9911, arm 0.9914, gap +0.0003, dense sd 0.0005: within spread; 4 of 4
  pass on 5 seeds. The sheet (/home/smarton/fasth3/private/sol10-text-9pct-sheet/index.html) has the rows.
- Host tests on ad4804c33efe: 297 passed. `ttp checks --target origin/ltx-rt`: 4 checks passed (its rerun of the 5
  added tests was SKIPPED: the check script collects none of them).
- Lean verdict for ad4804c33efe: pass ($TTP_RUN_DIR of run 3507 /ponytail.json; copy tt-project/t977/ponytail-ad4804c33efe.json).
- judge977.py: the image job's kept-share band is 0.19-0.28 since job 129 read 0.2436 (reason in the file).
- Device proof on the exact head: chain977b -> blx04 job 156 (results in data/t977/out/cell/).
- Device proof on the exact head: PASSED. blx04 job 156 ended 10:21 PST; judge977.py: all checks passed
  (/home/smarton/fasth3/data/t977/land/judge.out). Text 10 s 13.24 and 12.87 s (the first wrote the 8-forward AdaLN
  table, 72 rows, 0.39 s: the driver's warm gens run 4 forwards), image 10 s 14.03 and 13.91 s, text 6 s 7.25 and
  7.29 s; +0 programs, 0 traces, free L1 flat from the last warm gen on, free DRAM flat from that table write on.
- Landing: REFUSED for this task at 10:21 PST. `ttp push --detach --land` (run by land977.sh, run 3507's
  land977.log): "`--land` needs a passed review of this exact commit (ad4804c33e) ... Commit, run `ttp checks` and
  hand off; the review lands the change". Run 3507 handed off `done`, not landed.
- HEAD stays the one code commit (the reviewed sha). NOTES.md and tt-project/t977 are untracked here and committed
  on the local branch ttp/t977-notes (never on the push branch).

## What is left
- The review lands ad4804c33efe on ltx-rt (`ttp push` from this worktree).
- After its push: `bash tt-project/t977/land977.sh` (or `land977.sh <landed sha>` if the review changed the patch).
  It finds the commit on origin/ltx-rt by subject and patch and posts, once each (markers
  /home/smarton/fasth3/data/t977/land/sent.*): `ttp note "landed: ..."`, the note to sulphur, `fasth3-gap-row
  10pct-kept 0.55 <sha> 977`, `ttp obligation progress o93`. `T977_DRY=1` prints them instead.
  Run before the push from a run whose $TTP_RUN_DIR/ponytail.json passes the head, it also pushes (after the judge
  and after checking that no landing edits this change's files); exit codes in its header.
- `tt-project/t977/finish977.py <result.json>` writes a landed hand-off from the markers (`--ready`: the one of run 3507).
