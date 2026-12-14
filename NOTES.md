# Task 1814: warm-up for the split recipe with a voice

State at 18:47 PST 12-13 (run 7137).

## Done
- Step 1 (FIRST note sent): the 32.2 s is cold compiles in all five stages of a process built with warmup off
  (1803's driver). Extras over the steady clip: prompt encode +3.6 s, picture + voice encode +4.2 s, denoise +3.0 s,
  sound decode +12.3 s, video decode +1.0 s = 24.1 s.
- Step 2 code in pipeline_minimax_h3.py: key `MINIMAX_H3_WARMUP_SPLIT_VOICE` (value: the served request keys,
  `KEY=VALUE` space-separated), public `warm_split_voice()`, called at the end of `warmup()`. A host that sets its own
  `bucket_ladder` after the load (serving adds 2048-row rungs) calls `pipeline.warm_split_voice()` after that.

## Next
1. CPU test in models/tt_dit/tests/models/minimax_h3/test_lowres_steps_minimax_h3.py (with key: stages [2, 0, 2],
   reference kinds audio + 2 anchored pictures; without key or on t2va: nothing). Run on base commit too (self_check).
2. Rebase on origin/ltx-rt (coordinator update 18:45 PST), then device check on yyz2-d30u08 before 20:45 PST 12-13:
   copy 1803's drive1783.py / job1803.sh / stage1803.sh / procs from worktrees/t1803/tt-project/t1803 as t1814 files;
   proc 1 ref2va card with the key in env, warmup=False, `warm_split_voice()` timed before and after served_ladder,
   clips seeds 44/42/43; proc 2 plain t2va v1t. Hashes to match: /home/smarton/fasth3/data/split-voice/out1803/lh2/results.jsonl.
3. checks, slop, ponytail (opus), size check, land branch + `ttp push --detach`, `landed:` note.
4. Note to sulphur as a REPLY: `ttp note --reply 4f8a602a28c8411f ...`; SENT, ROWS notes; obligation o891 receipt.
