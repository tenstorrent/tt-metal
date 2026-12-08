# Task 1505 notes

## Run 5617 (2026-12-08 08:45 EST): nothing changed, waiting
- origin/ltx-rt tip 15bb9b9ec960 holds only task 1487's first trim commit (MINIMAX_H3_CHROMA_RAMP_TRIM).
- The second commit (e1004b93bcb6, MINIMAX_H3_CHROMA_PICTURE_REF) is still on local branch ttp/t1487-p0c:
  `git grep CHROMA_PICTURE_REF origin/ltx-rt -- models/tt_dit` finds nothing; `ttp landed e1004b93bcb6` exits 1.
- The wake probe `ttp landed --task 1487` passes on the first commit alone, so it woke this task too early.
- Wait probe now (project root): `ttp landed e1004b93bcb6 || git grep -q MINIMAX_H3_CHROMA_PICTURE_REF origin/ltx-rt -- models/tt_dit/pipelines/minimax_h3/policy.py || exit 1`
  (`ttp landed <sha>` fetches and follows a rebase by patch id; the grep covers a changed second commit).
- `ttp eta 1487`: likely 10:47 EST 12-08, conservative Wed 05:53 EST.

## Run 5663 (2026-12-08, EST): the six cuts are one commit, checked, waiting for the review
- Both trim commits are on origin/ltx-rt (tip 74111facfc6f when this run branched).
- Land branch `ttp/t1505-erosmax-chroma-trim-the-six-lean-cuts-of-land`, head 7c711cd14fb4 (one commit on 74111facfc6f):
  all six cuts, 4 files, 30 lines in, 46 out. This task branch is that head plus the notes commits.
- Cut 1 kept. Byte check (run folder 5663: cut1_bytes.py, cut1_before.npz, cut1_after.txt): 18 fixed clips
  (768x1344, 512x896, 140x200; rise 1.05, 1.03, 1.0; ramp alone and ramp + picture gain at 0.95; handed out as
  17 frames then the rest) through ChromaRampTrim, old dither set-up against new: all bytes equal.
  The decode-order test file as it was, with cut 1 alone: 9 passed.
- After all six cuts the two test files by exact path: 190 passed (run as tt-project/harness/checks/h3-host-tests.sh
  runs them: --noconftest and the two fasth3 plugins).
- The commit was made with SKIP=check-models-do-not-import-tests: that hook reads all of models/ and fails on
  models/tt_dit/tools/diffvae_bench.py:756, an LTX file this task does not touch (LTX stop). Every other hook passed.
- Ponytail lane (opus subagent, head 7c711cd14fb4): pass, no findings.
- `ttp checks --target origin/ltx-rt` on 7c711cd14fb4: see the hand-off of run 5663 (checks.out, checks.rc there).

## Next step
1. After the independent review passes: `git switch ttp/t1505-erosmax-chroma-trim-the-six-lean-cuts-of-land`,
   `ttp push --detach` (it rebases onto the ltx-rt tip), then `ttp note "landed: <sha> ..."` with the commit's link.
2. If the review asks for a change: make it on the land branch, rerun the two test files and `ttp checks`,
   then bring this branch's notes on top of it again.
