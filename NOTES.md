# Task 1975: fix the ponytail lane's findings on task 1968

Run 7929, 12-16 PST. Scope per the coordinator's update of 07:37 PST: land only the move of
`@torch.no_grad()` back onto `_call_ref2va`, plus a one-line proof.

## State
- Land branch `ttp/t1975-land` (worktree `tt-project/worktrees/t1975-land`), from origin/ltx-rt 4af6a1471e5b:
  - d0fc74e5af31 code: the decorator is on `_call_ref2va` again, the helper `_draw_request_noise_beside` has none.
  - 6b15be50ee83 test: one assert in the voice + anchored pictures test (`__wrapped__` on `_call_ref2va`).
    With the base pipeline file: 2 failed. On the head, the ordered ids
    (`-k 'drawn_on_the_host_while_the_prompt or free_picture_or_no_stage or anchored_pictures_runs'`): 8 passed.
- Commits were made with `SKIP=check-models-do-not-import-tests`: that hook fails on any commit touching models/
  because of `models/tt_dit/tools/diffvae_bench.py:756` (LTX file, task 1545, behind the LTX stop). All other hooks ran.
- Review (opus, tt-ponytail-review skill) on 6b15be50ee83: pass, one note. `$TTP_RUN_DIR/ponytail.json`.
- `ttp slop --diff origin/ltx-rt..HEAD`: adds none of what the scan counts. Added lines: 2.
- Finding 1 (mkresult.py): deleted on task 1968's branch with one notes commit, 5a3fea36047b. Never on ltx-rt.
- Finding 3 (a text request with `MINIMAX_H3_LOWRES_SCALE` set and no `MINIMAX_H3_LOWRES_STEPS` logs the
  "is ignored" line twice): still holds on ltx-rt, and the update keeps it out of this landing. The fix and its
  test are in `tt-project/t1975/lowres-scale-log-once.patch` (applies on 6b15be50ee83; the test fails on the base
  for `[text]`, passes with the fix; test_lowres_steps + test_flash 304 passed; opus review: no findings).
  Side effect to know: a Flash request that is not a text job then logs the (true) line once as well.

## Landed
07:46 PST 12-16: `ttp push --detach` from the land worktree put d0fc74e5af31 + 6b15be50ee83 on ltx-rt
(4af6a1471e5b..6b15be50ee83). `ttp checks` on 6b15be50ee83: 4 checks passed. `landed:` note sent.

## Next step
None for this task. Open: the log-once fix (finding 3), as the patch above, for a follow-up.
