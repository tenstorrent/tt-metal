# t1667 notes (ref2va 4x8 rung at 212,992 rows; resize on a thread pool)

## Done
- Stop rule (a) holds: 13 s 1344x768 + one full-length video + audio reference packs at most 212,887 rows
  (3,008-token prompt cap, all 95 match-mode reference sizes) <= 212,992. 14 s tops at 223,616 and 15 s at 233,711:
  both stay on 240,640, no rung needed (rows.py in the root's tt-project/t1667/).
- Rule committed before any clip: root commit ee2aed273702 (tt-project/t1667/RULE-1667.txt, rows.py).
- Rung + its selection test: f70f9cc2bc0e on this branch (pipeline_minimax_h3.py ladder, test_policy_minimax_h3.py
  ::test_ref2va_4x8_rung_for_a_13s_clip_with_a_full_length_reference). Committed with
  SKIP=check-models-do-not-import-tests (hook fails on an untouched LTX tool file, models/tt_dit/tools/diffvae_bench.py).
  The test is NOT yet run (CPU tests go to yyz2-c31u02, checks stage /mnt/raid/smarton/fasth3-checks, wrap
  bin/fasth3-checks-wrap); it must also run on base 1eb139608025 (2 of 4 cases fail there).

## Boxes at 14:18 EST 12-09
- yyz2-d30u08: has tree-c1c2bd5c8ad3, build a29b7b89691c, transformer_ref, HyperFlow adapter. Lock held by FastH3
  task 1661 with 5 waiting; spec: use it only when no other FastH3 task's job waits for its lock.
- f201: gate1597.sh says BUSY (task 15534 of another project); no transformer_ref there.
- c21u08, d26u08 banned; cs04, f202, om-f3-gbh01/02 and the project host frozen.

## Next
1. Rung test on yyz2-c31u02 (head and base).
2. Pair: driver/job/chain in root tt-project/t1667/ from the t1663 precedent (job1663.sh, chain1663.sh,
   drive1663.py, stage1663.sh) for yyz2-d30u08; OLD arm = bucket_ladder without 212992; chain takes the lock only
   when nobody waits; detached; then `waiting`.
3. Cell 2: thread pool in packing_ref2va.prepare_reference_frames (492-523), test in
   test_references_minimax_h3.py, timing on yyz2-c31u02, own commit.
