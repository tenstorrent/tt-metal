# Task 1667 notes (ref2va 4x8 rung at 212,992; reference resize on a thread pool)

## Done
- Stop rule (a) holds: 13 s 1344x768 + one full-length video + audio reference packs at most
  209,879 rows + prompt; at the 3,008-token prompt cap 212,887 <= 212,992 (all 95 match-mode sizes).
  With one more 16:9 picture reference: 211,903 + prompt (fits to a 1,089-token prompt).
  14 s tops at 223,616 and 15 s at 233,711: both stay on 240,640, no rung needed for correctness.
  Script: /home/smarton/fasth3/tt-metal/tt-project/t1667/rows.py
- Cell `rule`: tt-project/t1667/RULE-1667.txt, commit ee2aed273702 on fasth3-opt (before any clip).

## Next (in order)
1. Add 212992 to MINIMAX_H3_REF2VA_BUCKET_LADDER_4X8 (pipeline_minimax_h3.py:430), one CPU test of the
   selection in test_policy_minimax_h3.py; run by exact id on yyz2-c31u02 (not the project host: freeze),
   and on the base commit (must fail there). Own code commit.
2. Pair: driver/job/chain in tt-project/t1667/ adapted from tt-project/t1663 (drive1663.py, job1663.sh,
   chain1663.sh). OLD arm = bucket_ladder without 212,992 (constructor argument), NEW = with it.
   Box: a READY lane (yyz2-d30u08 only when no other FastH3 job waits for its lock). Detached chain,
   jobs preemptable, <= 600 s. Then `waiting` hand-off.
3. Cell 2: thread-pool resize in packing_ref2va.prepare_reference_frames, test equal to one-thread arrays,
   one timing on yyz2-c31u02 at nice 19 (328 frames of 1920x1080), own commit.
4. Landing per spec (land branch off origin/ltx-rt, ttp push detached, landed note, note to sulphur,
   LTX-RT-SERVE.txt line 1 with backup .bak-1209m).
