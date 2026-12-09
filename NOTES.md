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

## Step 3 (gain-by-frame): measured on task 1520's clips, 20:20 EST

Tools: `tt-project/t1552/curve1552.py` (curves on still-showing blocks, every 2 frames to 32, every 8 to 128, every
24 after), `curvetable.py` (tables), `fixed1552.py` (one fixed set of blocks through the clip). Output:
`/home/smarton/fasth3/private/erosmax-colour/t1552/{curves.json,CURVES.txt,FIXED-15s.txt,FIXED-8s.txt}`.

Trims on, still-showing blocks, s42 s43 s44 (share of blocks) max/min. Stop check limit: max/min <= 1.0408.
- 15 s 1344x768: f0 0.9999 0.9997 0.9996 -> 1.0003; f8 1.0058 1.0039 1.0026 (0.55/0.89/0.63) 1.0032;
  f24 1.0050 1.0108 0.9926 (0.36/0.83/0.38) 1.0183; f120 1.0358 1.0191 1.0090 (0.16/0.37/0.19) 1.0266;
  f361 1.0635 1.0554 1.3833 (0.08/0.23/0.03) 1.3107. FAILS at the last frame (seed 44: 1.38 on 3% of blocks).
- 15 s 768x768: f0-f64 0.991-1.001; f120 1.0209 0.9727 1.0484 (0.01/0.01/0.09) 1.0778; f361 1.0681 0.9702 1.0824
  (0.01/0.01/0.02) 1.1156. FAILS at frame 120 and last.
- Portrait 768x1344: 4 s f24 0.9546 0.9688 0.9454 -> 1.0248, last 0.9457 0.9279 1.8198 (FAILS at last);
  5 s f24 0.9420 0.8935 0.9545 -> 1.0683 (FAILS at 24); 6 s f24 0.9808 0.9824 0.9828, f120 0.9087 0.7532 0.9367
  -> 1.2436 (FAILS at 120); 8 s f24 0.9398 1.0142 0.9551 -> 1.0792 (FAILS at 24).
- 8 s 1344x768 (landed, for comparison): 0.996-1.012 on all seeds over the whole clip, spread <= 1.006.

Verdict: the stop check fails for every shape of steps 4 and 5. Nothing is built: no gain-by-frame mechanism,
no 15s-rise, no portrait-fade. Rows and a proposal with 1520's playable pairs instead.

Cause read (fixed set of blocks that show the picture at frames 240 and 361, 15 s 1344x768, trims on):
s42 (6.4% of blocks) 0.987-0.993 to frame 48, then smooth rise 1.005 (64), 1.021 (112), 1.040 (144), 1.067 (192),
1.073 (240); s43 (21.3%) 1.012-1.024 to frame 144, then 1.028 (160), 1.046 (192), 1.053 (240), 1.058 (end);
s44 (2.4%) falls to 0.940 at 48, jumps to 1.529 at 160 (scene change on those blocks, not a drift).
Smooth, no steps at chunk joins -> not the per-chunk decode. Absent at 8 s on the same shape and seeds -> tied to
length. Starts at a different frame per seed -> a gain fixed by frame index cannot follow it. Whole-frame line 1
(ROWS.txt of 1520) holds on s42 and s43 at all five frames with trims as they are (last 0.984, 1.008); a late gain
of about 0.94 would push them to 0.93-0.95, out of line 1.

Portrait: untrimmed offset +4-5% at frame 0, gone by about frame 24 on its own (off f24 0.933-1.054). A fixed fade
(0.96 at frame 0, linear to 1.00 at frame 24) would hold only 4 s at frames 0/8/24 and no length at late frames.

Proposal (not built; my recommendation is not to build it now): 15 s stays with the trims as listed by 15s-asis;
a real fix of the late rise is a per-clip measure against the start picture on still-showing blocks through the
clip, with a floor on the share of blocks; larger than a per-shape gain. Portrait stays without a trim.

## Coordinator update 20:04 EST: fold the trim test's positive loop

Fold the positive loop of the trim test into one loop over the lengths, inside the land commits. The hashes change;
job 290 rendered tree 73465035f199; the new heads differ from it only in the test file (show with git diff --stat).

## Exact next step

1. Fold in `worktrees/t1552-land` (amend bb9b74f16458 and 73465035f199), rerun exact-id tests.
2. When `chain1552a.done` exists: cmp job 290's clips with 1520's, still1552.py on the pairs, sheets and videos.
3. Land square-asis, then 15s-asis: `ttp checks --target origin/ltx-rt`, `ttp push --detach`, landed note, sulphur note.
4. Page README, ponytail review, result.json with the message.

## State at 20:20 EST 12-08 (after the landing-head job)

- Land branch `ttp/t1552-erosmax-colour-land` (worktree `tt-project/worktrees/t1552-land`), base origin/ltx-rt 84df873aec96:
  971cbf07a36bdf38b2ba12644e91a2f755e49d1c (square-asis) and 04caa094450627b184956c53afb52d1f4ce1a667 (15s-asis, head).
  The test's positive loop is one loop over the lengths (coordinator update 20:04 EST).
- `ttp checks --target origin/ltx-rt` on 04caa0944506: passed (run 5900 `checks1552.log`). Ponytail review: pass (`ponytail.json`).
- Broker job 290 (blx04, tree 73465035f199: same policy and pipeline code as the land head, only the test file differs):
  exit 0. All ten clips (five shapes, seed 42, trims on and off) are byte-equal to task 1520's: page `t1552/head/HEAD.txt`.
  So 1520's rows stand for the landing head. Luma planes byte-equal on all 15 pairs (1520 `CONTROL.txt`).
- Step 3: nothing built (stop check fails for every shape); rows and proposal in the page README.

Exact next step: `ttp push --detach` in the land worktree, landed notes, sulphur notes, fill `LANDING-LINES` in the page README,
o569 progress and receipt, result.json.

## State at 20:23 EST (12-08)

- `land1552.sh` runs detached (log and rc in the run folder of run 5900). It rebased the land branch onto
  origin/ltx-rt 891bd27dc747: square commit 6dc7eb2719db, 15 s commit 7a06b31c9dfe (head).
- `ttp checks --target origin/ltx-rt` passed on 7a06b31c9dfe (`tt-project/t1552/land.checks`); `ttp push --detach`
  started 20:20 EST (`land.pushout`, marker in `land.marker`).
- blx04 device hold from 20:12 EST (coordinator update 20:16 EST): no device job after broker job 290; none is needed.
- Steps 3-5: the stop check fails for every shape; nothing is built (rows and proposal on the page).
- Exact next step: when `tt-project/t1552/land.shas` and `land1552.done` exist, check both hashes are on
  origin/ltx-rt, the four notes went out and the page README's landing lines are filled; commit the `land.*`
  files as notes; o569 progress and receipt; `bin/fasth3-notes-paths-check`; `tp-commit --check`; result.json.

## State at 20:28 EST (12-08)
- `tt-project/t1552/message.md` is the chat message for result.json's `message`; `@SQ@` and `@L15@` take the two full landed hashes from `tt-project/t1552/land.shas` ("<square sha> <15 s sha>").
- self_check evidence: the head's trim test, run against origin/ltx-rt's policy.py (base 891bd27dc747), fails: `1 failed in 0.56s`, `AssertionError ... policy.chroma_ramp_trim(... 'image', 107, 1344, 768, ...)` is False (the 4 s check passes on the base; the first new shape the loop reaches fails). Reviewed diff and rebased diff: same patch-id 1042b2081f4cbe37.
- The push got past the host's load gate at about 20:25 EST and runs its checks on yyz2-c31u02 (log line 1278: h3-host-tests.sh).
- Exact next step: unchanged (see the state at 20:23 EST): when `land.shas` and `land1552.done` exist, verify, fill message.md, commit `land.*`, o569 receipt, the two checks, result.json.

## State at 20:31 EST (12-08): landed
- Both commits are on origin/ltx-rt (pushed 20:28 EST): square 6dc7eb2719db06193e250ed63b50e4e45cf16a46, 15 s 1344x768 7a06b31c9dfe1998a325bf1a1427c528b723712c. `land1552` ended rc 0; the two "landed:" notes went out; the two notes to sulphur are queued (outbox numbers 6 and 7, ids b13ded191b94a049 and 1247200e153429c9); the page's landing lines are filled.
- `tt-project/t1552/finish1552.py <result.json>` checks the landing and writes the hand-off from message.md.
- Exact next step: `bin/fasth3-notes-paths-check`, `tp-commit --check`, `python tt-project/t1552/finish1552.py $TTP_RUN_DIR/result.json`, `ttp obligation receipt o569`.

## State at 20:40 EST (12-08): send-back 1 of the hand-off check answered

The de-slop scan of the task branch named 9 duplicate helper names and 17 incident-style comment lines in the drivers under tt-project/t1552/. Both are fixed (rescan: 0). The magic numbers, long functions and one global stay; finish1552.py's `SLOP_LEFT` says why. Next step: `python tt-project/t1552/finish1552.py "$TTP_RUN_DIR/result.json"`, then stop.
