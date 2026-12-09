# Task 1552: ErosMax colour at 15 s (1344x768 and 768x768), square and portrait

Branch `ttp/t1552-erosmax-colour-at-15-s-1344x768-and-768x`, based on origin/ltx-rt 84df873aec96. Obligation o569.
Order: message id 3815. Takes up follow-ups 16202, 16203, 16204 of task 1520.

## Go-ahead rule (written 2026-12-08 19:46 EST, before any clip, row file or sheet of task 1520 was re-read in this task; never rewritten)

Decision of the coordinator (19:50 EST 12-08) under the user's standing rule (message id 3135). Line 1 of task 1520
(whole-frame chroma magnitude within 0.98-1.02 of the start picture at frames 0, 8, 24, 120 and last, every seed)
stays as written; its misses are reported with their numbers beside every listing.

As-is listing (cells square-asis, 15s-asis): a shape is listed with the trims as they are when, on the 16x16 blocks
that still show the start picture (tool still1520.py of task 1520: mean abs luma difference to the picture <= its
frame-0 value + 2 grey levels),
- square 768x768, per length: at frames 0, 8 and 24, trims on is nearer 1.00 than trims off on every pair (three
  seeds) of that length, and no trims-on value is under 0.98;
- 15 s 1344x768: the same at frames 0, 8, 24, 120 and last, on all three seeds.
"Nearer 1.00" means |on - 1| < |off - 1| at that frame of that pair. A frame where no block still shows the picture
(share 0) has no value and cannot meet the rule: it counts as not met.

Gain-by-frame (cells gain-by-frame, 15s-rise, portrait-fade):
- Stop check, before any device job: per shape, the curves of the three seeds (on blocks that still show the
  picture, at line 1's frames) may not differ by more than the width of the 0.98-1.02 band (max/min <= 1.02/0.98 =
  1.0408 at every frame of line 1). If they do, no single curve can pass: nothing is built for that shape; rows and
  a proposal with playable pairs instead.
- 15s-rise and portrait-fade land when line 1 holds, read on blocks that still show the picture, at every frame of
  the line on three seeds (0.98-1.02). Whole-frame line 1 is reported beside it.
- Luma planes byte-equal on every pair (the trims change chroma only). Shapes already on ltx-rt keep byte-equal
  output (tested).

## State
- 19:46 EST: nothing read yet beyond task 1520's NOTES.md summary.

## 19:55 EST 12-08: steps 1 and 2 read from task 1520's clips (STILL.txt, ROWS.txt under /home/smarton/fasth3/private/erosmax-colour/t1520/)

Rule as written above, on blocks that still show the picture. `on` = trims on, `off` = trims off, same noise.

square-asis (frames 0, 8, 24; seeds 42/43/44): all four lengths meet it.
- 4 s 768x768: on 1.0007-1.0132, off 1.0479-1.0688
- 8 s 768x768: on 1.0008-1.0319, off 1.0469-1.0794
- 10 s 768x768: on 0.9992-1.0492, off 1.0506-1.1011
- 15 s 768x768: on 0.9913-1.0006, off 1.0524-1.0771
Line 1 (whole frame) misses on every square pair: at frame 24 on reads 0.964-0.991 (off 1.013-1.066); the
later frames follow the scene (0.905-1.094 on).

15s-asis (frames 0, 8, 24, 120, 361): meets it on three seeds: on 0.9926-1.0635 except seed 44's last frame
1.3833 (off 1.4886, on 3% of the blocks); every on value nearer 1.00 than its off twin, none under 0.98.
Line 1 whole frame: seeds 42 and 43 pass (0.984-1.013), seed 44 misses at the last frame (1.081; off 1.164).

Landing-head pairs: origin/ltx-rt (84df873aec96) differs from 1520's tested head 62f80d88bdf5 in
pipeline_minimax_h3.py (a 6-line helper refactor) and in transformer/attention files. So one batched blx04
job renders one same-noise pair (seed 42) per listed shape on the landing head and compares bytes with
1520's clips: plan ex4s-{4,8,10,15}-768x768 and ex4s-15-1344x768, tokens -2o-s42-w, -2o-s42, -2p-s42.

Next: land branch from origin/ltx-rt with two commits (square, then 15 s 1344x768), kit in tt-project/t1552/,
the job, then step 3's per-seed curves.

## State at 20:05 EST 2026-12-08 (run 5900)

- Land worktree `tt-project/worktrees/t1552-land`, branch `ttp/t1552-erosmax-colour-land`, on origin/ltx-rt 84df873aec96:
  - bb9b74f16458 square-asis: list entries 4, 8, 10, 15 s 768x768 (low 512x512) + test rows.
  - 73465035f199babbcc2bb950444c01402ffe990e 15s-asis: list entry 15 s 1344x768 (low 896x512) + test row.
  - Exact-id CPU tests pass on both (build /home/smarton/fasth3/data/builds/38050129ed12; the key's own build
    folder eead2da1685c is empty); the new rows fail on the base policy. Commit with
    `SKIP=check-models-do-not-import-tests` (the hook fails on ltx-rt's own diffvae_bench.py).
- Kit: `tt-project/t1552/` (commit 92f48c08151d). Tree copy and caches staged by prep1552.sh in
  /home/smarton/fasth3/data/t1552 (tree-73465035f199). device-lint rc 0.
- Job 1 (spec-j1, plan-j1: seed 42, 2o-w, 2o, 2p for 4/8/10/15 s 768x768 and 15 s 1344x768, on head 73465035f199):
  chain `chain1552a` detached 20:04 EST; rc file state/runs/5900/chain1552a.rc; chain state in
  `tt-project/t1552/chain1552a.{state,log,results,done}`. Broker at 19:58 EST: mid-recovery (eth_frozen, held, not
  reset), jobs 282-285 queued ahead. The chain's submit waits.
- Next after job 1: byte-compare its clips with 1520's same-seed clips (`cmp` on .yuv in
  /home/smarton/fasth3/data/t1552/out/v1t against /home/smarton/fasth3/data/t1520/out/v1t); if they differ, read
  the in-job pair with still1552.py/rows1552.py and check luma byte-equal; page under
  /home/smarton/fasth3/private/erosmax-colour/t1552/. Then in the land worktree: `ttp checks --target origin/ltx-rt`
  on bb9b74f16458, `ttp push --detach`; then the same for 73465035f199. `landed:` note + note to sulphur each.
- Step 3 (gain-by-frame): per-seed curves from 1520's clips, CPU only, while job 1 waits.
