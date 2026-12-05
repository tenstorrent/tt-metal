# Task 1318: two passes for portrait and square on three seeds (order o497, message id 3131)

Cells (8): ErosMax (file v1t) 768x1344 at 4, 5, 6, 8 s and 768x768 at 4, 8, 10, 15 s; one pass (6 forwards, Euler,
as served) against the card's two-pass recipe (8 small + 3 full, LCM, learned upscaler); seeds 42, 44, 43, the same
start noise per seed for both arms; start picture and prompt of the shapes runs (hedgehog case ex4).
The 768x768 8 s cell was added by the coordinator's update of 02:45 PST 12-05; the sound line (ii) c is read as in
/home/smarton/fasth3/private/two-pass-shapes/RULE-SHAPES-READING.txt (no run of 3 or more full-scale samples in a row
in one channel). RULE-SHAPES.txt is never rewritten.

Tree: ltx-rt landing f08d45a1ebf1 (python tree copy /home/smarton/fasth3/data/t1318/tree-f08d45a1ebf1, build of
worktree t1140-land). ltx-rt has three later commits (d38be857ad21, 988af3f8762d, 1f60777b73a1: the memory fix and
the chunk-join fix); they are not in these clips, as the spec names f08d45a1ebf1.
Seed 44 is rendered again: the seed-44 clips of tasks 1257 and 1286 are from tree 68ead95632ea and their lossless
frames are gone.

## Files
- prep1318.sh: made the data folder (ledger #7342 on blx04).
- run1318.sh: the job script (copy of t1302/run1302.sh; plan from @file; a warm-up kept by an earlier job is rendered
  again when a timed clip of its shape and arm is missing). Driver: t1253/drive_t1253.py, unchanged.
- plan-a.txt (portrait), plan-b.txt (square): per shape and arm one warm-up (seed 42, untimed), then 42, 44, 43.
- blx04-submit.sh, chain1318.sh: submit and chain (copy of t1302's chain; task cap 4 jobs; one WAIT20 note a job).
- Clips: /home/smarton/fasth3/data/t1318/out/v1t/<v1t-token>.yuv/.aud.npy/.json, renders.jsonl, progress.jsonl.

## Jobs (times PST, 12-05; the cap of 4 is used up: no further job)
- job 716 (began 03:01, exit 0, 444 s): the four 768x1344 cells, both arms, three seeds.
- job 717 (exit 7 = the planned stop by the clock, 459 s): kept 768x768 10 s one pass; its 4 s and 8 s copies are in
  out/v1t-job717/ (json and sound only; their frames were removed once job 721 was good).
- job 719 (exit 0, 318 s): 768x768 10 s two-pass and 15 s both arms.
- job 721 (began 03:33, exit 0, 217 s): 768x768 4 s and 8 s both arms (re-render).
- Each job's log has one error-level line (mesh_partition ... already shards dim 0) in its first warm-up clip, no traceback.

## Coordinator updates acted on
- 02:45: sound line read by RULE-SHAPES-READING.txt (no run of 3 samples at full scale); cell sq768x768-8s added.
- 03:17: one pass is served with unsharp=5:5:0.5 and two-pass is not: every one-pass row also measured sharpened
  (rows/<cell>-s<seed>-sharp.json, pairs "...one-pass-sharpened-as-served..."); the table says where the result flips.
- 03:38 (order o496): rows use t1253/measure1253.py (Y as stored, true units), not perframe.py or bands.py; perframe.py
  as fixed is run on every export in one run as a cross-check (three-seeds/perframe.txt); tool hashes in the table.

## State at the hand-off (04:15 PST 12-05, run 4803: done)
- All 48 rows and 24 sharpened rows are in /home/smarton/fasth3/data/t1318/rows; sheets in three-seeds/crops.
- looks.json holds the seam and look read of all 8 cells (still sheets only; nobody watched a clip play).
- TABLE-3SEEDS.txt (written 04:12 PST), pairs.html and rows-3seeds.json are in
  /home/smarton/fasth3/private/two-pass-shapes/three-seeds/; no clip missing.
- Verdicts by the rule's letter: misses on p768x1344-4s (seed 43), p768x1344-5s (42, 43), sq768x768-15s (42, 43);
  the other five cells pass on all three seeds, sq768x768-8s too (sound line by the reading). Every three-seed mean
  passes. Against one pass sharpened as served two passes read worse on 23 of 24 rows (18 of 19 passing rows flip).
- Recommendation: keep the seven listed cells, add sq768x768-8s; by the letter alone the three cells with a miss
  come off. The list change is the coordinator's.
- post1318c and table1318f (ttp detach) both ended rc 0 at 04:15 PST: first.txt (72 lines), perframe.txt (290 lines),
  the warm-up frames removed, and the table written again (705 lines) with a perframe.py line in each row.
- cross1318.py sets perframe.txt beside the rows: CROSS-CHECK-PERFRAME.txt. Detail ratios agree within 0.016 at 132
  points. Luma does not: perframe.py takes still pixels, the rule's tool the whole frame; each puts 4 of 24 rows over
  the +2 bound and only p768x1344-5s seed 43 is in both. Still pixels put sq768x768-8s seed 42 and p768x1344-8s seeds
  43 and 44 over the bound; they do not show the luma misses of p768x1344-4s seed 43 and sq768x768-15s seeds 42, 43.
  No verdict uses the cross-check; the message to the chat says all this.

## Left open
- Machine changes #7342 (data folder) and #7347 (result folder) on blx04 stay open until their end dates.
