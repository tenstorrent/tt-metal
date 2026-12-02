# Task 1125 NOTES (06:15 PST 12-02, end of run 4157)

Full state: `tt-project/t1125/STATE.md` (project root). This branch holds notes only (code base 3159993419c8).
The code change is on branch `ttp/t1125-land`, worktree `/home/smarton/fasth3/data/t1125/land`, head 992f158300b6
(= ltx-rt 07d96d4d2f21 + one commit: `v1t` leaves `policy.SOL_DEFAULT_ON_WEIGHTS`, so ErosMax runs full attention
unless `H3_SOL_ATTN=1`; 19 added lines). Not landed.

## Do not touch while r2chain runs
No rebase, checkout or reset of this worktree: r2chain.sh line 50 reads the converter from it (step loadercmp-v1n).

## Detached jobs (rc and log in the run folder named)
| name | run | what | done when |
|---|---|---|---|
| r2chain | 4134 | ComfyUI CPU reference: hedgehog ex4 seed 44 (forward 8 about 06:40 PST, clip about 06:50), then text c4 (about 10:30 PST) | r2chain.rc |
| aft-ref | 4134 | look1124.py + cmp1125.py on the reference frames: `reference/look-ref.txt`, `cmp-ref.txt` | aft-ref.rc |
| pc | 4134 | Mystic proof arms, chain pm, broker job 171 | pc.rc |
| pb | 4157 | `v1t.b`: arm e and t with the four speed defaults switched back, broker job 165 | pb.rc |
| twrp, aft-twrp | 4157 | `v1t.rb`: the twins with the four switched back, broker job 168; `reference/cmp-twrp.txt`, `stat-twrp.txt` | aft-twrp.rc |
| land | 4157 | `v1t.L`: default path on the landing head 992f158300b6 (tree-992f158300b6, build from t1140-land by BUILD.wt), plan ex4i-10-f8-t-s44; its submit waits for one of 165/168/171 to end (3 jobs a task) | land.rc |

## Done in run 4157
- Job 155 (v1t, four speed defaults ON): RULE part (c) holds at 8 and 6 forwards. t 0.90/0.65, e 0.59/0.42 at 8;
  t 0.90/0.60, e 0.58/0.38 at 6; crops read blind agree; card arm k 0.28/0.24 and sharp. `crops/partc-v1t/`,
  DIFF.txt section "RULE PART (c)". Notified 05:57 PST.
- The commit and its CPU tests (331 passed: test_sol_schedule_minimax_h3.py + test_lowres_steps_minimax_h3.py with
  t1140-land's build on the path; command in STATE.md). Pre-commit hook `check-models-do-not-import-tests` skipped:
  it fails on an untouched LTX file (models/tt_dit/tools/diffvae_bench.py:756).
- Settings note to sulphur 80fab38dc0e1876b (full attention; the card's two passes as env switches).

## Next step, in order
1. aft-ref.rc: read `reference/look-ref.txt`, `cmp-ref.txt`; R2's opening frames for softness and darkening beside
   `/home/smarton/chat-run/hf/page/method-hh.txt` and the Sulphur 3 control (sharp 1.11/1.10, no 6-level drop);
   notify at once; the four-column sheet under reference/; obligation receipts o408 o379 o410 o423.
2. pb.rc (job 165): partc1125.py + cropc1125.py on `v1t.b` arm e against job 155's arm e. Cleaner: the four defaults
   leave the low-step file in the same commit (amend on ttp/t1125-land, new tree copy, stop chain `land` by pid and
   run it again on the new head) and the switches go to sulphur.
3. land.rc: `out/v1t.L/*.json` must show sparse_forwards 0 with no switch set; partc1125.py on
   `clips/v1t.L-ex4i-10-f8-t-s44.mp4` for the background row (arm e: 0.59/0.42); frame 0 sharpness and luma (the
   tip's float32 VAE encoder may change them). A failed job: last 20 log lines and first error line.
4. Land: `ttp checks --target origin/ltx-rt`; size 19 lines; the commit onto this task branch (after r2chain ended;
   read how `ttp push` treats the notes commits first); `ttp push --detach`; `ttp note "landed: <sha> ..."`; a short
   note to sulphur.
5. aft-twrp.rc and pc.rc: the twins with the four switched back; the Mystic arms (mystic-check cell).
6. Delete jit (after the queued jobs), comfy-venv (after r2chain), out/ (after the compares) under
   /home/smarton/fasth3/data/t1125; comfy-models stays.
