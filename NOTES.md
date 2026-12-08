# Task 1505 notes

## Run 5617 (2026-12-08 08:45 EST): nothing changed, waiting
- origin/ltx-rt tip 15bb9b9ec960 holds only task 1487's first trim commit (MINIMAX_H3_CHROMA_RAMP_TRIM).
- The second commit (e1004b93bcb6, MINIMAX_H3_CHROMA_PICTURE_REF) is still on local branch ttp/t1487-p0c:
  `git grep CHROMA_PICTURE_REF origin/ltx-rt -- models/tt_dit` finds nothing; `ttp landed e1004b93bcb6` exits 1.
- The wake probe `ttp landed --task 1487` passes on the first commit alone, so it woke this task too early.
- Wait probe now (project root): `ttp landed e1004b93bcb6 || git grep -q MINIMAX_H3_CHROMA_PICTURE_REF origin/ltx-rt -- models/tt_dit/pipelines/minimax_h3/policy.py || exit 1`
  (`ttp landed <sha>` fetches and follows a rebase by patch id; the grep covers a changed second commit).
- `ttp eta 1487`: likely 10:47 EST 12-08, conservative Wed 05:53 EST.

## Next step (once the probe passes)
1. `git fetch origin ltx-rt`; `git switch -c ttp/t1505-erosmax-chroma-trim-the-six-lean-cuts-of-land origin/ltx-rt`.
2. Apply cuts 2-6 of the spec; cut 1 only with the byte-equal proof (fixed random frame stack through the
   trim with each key on, old against new, arrays compared), else leave it out and say so.
3. Run the two test files by exact path, then `ttp checks --target origin/ltx-rt`; ponytail lane; hand off for review.
4. After the review passes: `ttp push --detach`, then `ttp note "landed: <sha> ..."`.
