# Task 1923 notes (ErosMax fast: rough still areas; a recipe with the split's look at fast's time)

Run 7557, started about 16:45 PST 12-14. Measure task, nothing lands (no_push).

## Done
- Step 0 (records): serving recipes read from /home/smarton/sulphur/ltx-server/ltx_server/h3.py (read only):
  fast = Euler, 3 small (2/3 size) + learned upscaler + 1 full refine, export unsharp 0.25 (luma 5x5) after
  hqdn3d=0.0001:0.0001:6:4.5; fh2p2 / fh3p2 = LCM in every stage, 2 or 3 small + 2 refine, no unsharp;
  card = LCM 8 small + 3 refine. x264: veryfast crf 17, bframes=0, mbtree=0, bt709 tags, tv range.
- Tree keys at ltx-rt 03e000630779: one sampler for all stages (pipeline_minimax_h3.py:5171 reads
  MINIMAX_H3_SAMPLER once); MINIMAX_H3_LOWRES_STEPS, MINIMAX_H3_REFINE_STEPS per request.
  So arm (b) "3+1 with the split's refine sampler" can only run as LCM in both stages; Euler small +
  LCM refine has no key (line 5171), no tree change made.
- Step 1 flicker: measure1923.py flick() reproduces the agent's figures on its clips (exported / crf 23):
  fast s43 0.0915/0.0393, s44 0.0829/0.0331; fh2p2 0.0645/0.0299, 0.0651/0.0325, 0.0642/0.0311;
  fh3p2 0.0624/0.0293, 0.0656/0.0333, 0.0619/0.0313; card 0.0599/0.0287, 0.0579/0.0299, 0.0583/0.0283;
  high s42 0.1194/0.0582. All inside the agent's ranges.
- Step 1 shimmer, first pass (calib1923.py): d2 = a - 2b + c on full-size grey reads about twice the
  agent's figures on the plain right wall (fast 0.26-0.36, fh2p2 0.17-0.25, card 0.10-0.20), ratio right.
  Second pass running (calib2_1923.py, detached t1923-calib2): d2 = (a + c)/2 - b, full and half size,
  fast seed 42 = /home/smarton/relayer-momo/momo_erosmax_fast_s42.mp4, and the unsharp check on fh2p2.
- Point 3 code read done (facts in the run's summary; write as a ROWS note).

## Device job design (not yet written or sent)
- Box yyz2-d30u08 through its broker, kit tt-project/harness/templates/broker-box/, tree
  /mnt/raid/smarton/fasth3-d30u08/t1916/tree-03e000630779, build build-91b739f8f40b, driver to adapt from
  t1916/bin/drive1908.py and job1916.sh on the box (serving mesh: ring, l1_small 32768, 640 MiB).
- Arms (env per request, all raw yuv420 frames): a euler LOWRES_STEPS=3 REFINE_STEPS=1 n=4; b lcm same;
  c euler 3+2 n=4; d lcm 3+2 n=4 (fh3p2); e lcm LOWRES_STEPS=2 REFINE_STEPS=2 n=3 (fh2p2).
  Common: LOWRES_SCALE=2/3, LOWRES_UPSCALE=learned. Check PROMPT_KEYFRAMES / REFINE_COLOR defaults
  (policy file 262-304, 646-669) and set them the same for every arm.
- Job 1 seed 42 (each arm: first clip untimed, second timed); job 2 seeds 43, 44. Encode on the box,
  fetch mp4 with `ttp copy -- rsync` (route about 100-250 KiB/s).

## Next step
1. Read $TTP_RUN_DIR/t1923-calib2.log, pick the wall patch, write RULE.txt (never rewrite it).
2. Write drive1923.py + job1923.sh, stage under /mnt/raid/smarton/fasth3-d30u08/t1923 (ledger entry),
   device-lint, send seed 42 detached with BROKER_BOX_QUIET=1.
