# t1809 Flash reference overhead: notes (run 7127)

State at 18:15 PST 12-13: no code change, no device job, no copy, no ledger entry yet.

## Settled
- Why the reference job is slower, from code: the Flash speed tables are keyed ("t2va", 4, 8) only
  (pipeline_minimax_h3_flash.py:28-67: FLASH_TABLE_FLOOR_RUNGS, FLASH_BALANCED_RUNGS, FLASH_FLOOR_ONE_CANVAS_RUNGS).
  A ref2va Flash pipeline gets no floor rungs, no BALANCED pins. Reference packs 78025 (voice) / 79700 (sheet)
  -> rung 79872 (9984 rows/device); twin 77510/77676 -> 77824 (9728 rows/device, floor + BALANCED).
- 1793 ran dit_fsdp=False, MINIMAX_H3_DYNAMIC_LENGTH=0, LTX_TRACED=1: FSDP is not the cause.
- Recorded table gains (code comments): BALANCED at 77824 0.48 s a call, floor 0.2 s+ a clip: about 0.7 s of the
  +2.15 s (voice) / +2.52 s (sheet) a clip; +2.6% length about 0.06 s a forward; about 0.19 s a forward unexplained.
  Candidate: AdaLN tile-row map fallback to one-hot gather (pipeline_minimax_h3.py:5145-5154, log line
  "adaLN tile-row map not used") with ref2va's 12 slot rows / 4 roles. Not in 1793's logs (those keep no such line).
- Box: yyz2-c21u08 /mnt/raid has 62 GiB free; reference weights 26 GiB + cache leaf 37.3 GiB = 63.3 GiB do not fit;
  the leaf exists only on yyz2-d30u08; d30u08 cannot log in to c21u08; ttp copy through the project host is
  2000 KB/s. yyz2-d30u08 has all staged (/mnt/raid/smarton/fasth3-t1793: bin, in, weights; lane folder
  /mnt/raid/smarton/fasth3-d30u08: build-a29b7b89691c, tree-608e213b7de3, tree-b5fe2096ada7, venv), leaves about 19:30 PST.
  Its lock: #1810 at 18:06, #1808 at 18:11 PST.
- 1793 kit (templates): /home/smarton/fasth3/tt-metal/tt-project/t1793/{drive1793.py,job1793.sh,send1793.sh,read1793.py}
  logs /home/smarton/fasth3/data/flash-ref-weights/jobs/.

## Next step
1. Write tt-project/t1809/{drive1809.py,job1809.sh,send1809.sh} from 1793's kit: arms (a) twin, (b) twin with
   MINIMAX_H3_AGMM_TABLE_FLOOR=0, (c) voice ref, (d) voice ref with ("ref2va",4,8) lines added to the Flash tables
   by the driver; each arm its own process <= 570 s; first clip untimed; per-step times from on_event.
2. Stage worktree python on d30u08 (ttp copy rsync --link-dest tree-608e213b7de3), run under ttp lock yyz2-d30u08
   before 19:10 PST; results to /home/smarton/fasth3/data/flash-ref-overhead/.
3. Change tables, CPU test in models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py, device check, push.

## State at 18:26 PST 12-13 (run 7127, after the 5th compaction)
- Box: the split runs on yyz2-d30u08, not yyz2-c21u08 (c21u08 /mnt/raid has 62 GiB free; reference weights 26 GiB +
  ref2va cache leaf 37.3 GiB = 63.3 GiB do not fit; d30u08 cannot log in to c21u08; a copy by the project host is
  capped at 2000 KB/s). d30u08 leaves for another project's 12 h run at about 19:30 PST: nothing sent after 19:10 PST.
- Staged on d30u08: /mnt/raid/smarton/fasth3-d30u08/tree-13e7d49f9579 (COMMIT 13e7d49f9579..., build a29b7b89691c)
  and /mnt/raid/smarton/fasth3-d30u08/t1809/{out,jobs}. Ledger entry 10133 (undo: rm -rf of both).
- Finding from code: `_call_ref2va` passes no keyframe_anchors to `_denoise`, so Flash's `_request_ladder` gives a
  reference request `own = text rungs` = () for ref2va, and a ref2va floor rung would be skipped. The change must
  add ("ref2va", 4, 8): (79872,) to FLASH_TABLE_FLOOR_RUNGS and FLASH_FLOOR_ONE_CANVAS_RUNGS AND let
  `_request_ladder` keep a ref2va request's floor rung.
- Kit in the project root: tt-project/t1809/drive1809.py (written, one arm per process, T1809_* env; two warm clips of
  seed 41, then 42-44; rows for fasth3_ab.py; compares against earlier clips by T1809_CMP). To write: job1809.sh
  (from t1793/job1793.sh) and send1809.sh (from t1793/send1793.sh), then tp-commit.
- Arms: a twin as is; b twin with MINIMAX_H3_AGMM_TABLE_FLOOR=0; a79 twin at 79872 (OVR r79); c voice as is;
  d voice + OVR floor; d2 voice + OVR floor,pins; cs/ds sheet. Ref arms: MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0.
  Job 1 = c d a; job 2 = b a79 d2. About 135 s an arm, 3 arms a job (body 570 s).
- 18:25 PST: d30u08's lock is held by task 1808 (sheet1808). Next: finish the kit, send job 1 under
  `ttp lock yyz2-d30u08` detached, write the code change and its CPU test while it runs.

## 18:31 PST state (6th compaction)
- Kit committed in the project root: de746cebca17 (tt-project/t1809/{drive1809.py,job1809.sh,send1809.sh}).
- Job 1 = t1809-j1 (arms c d a, tree-13e7d49f9579) started on yyz2-d30u08 at 18:27:46 PST via
  `ttp detach split1809a` (log/rc: tt-project/state/runs/7127/split1809a.{log,rc}).
  Results sync to /home/smarton/fasth3/data/flash-ref-overhead/{jobs/t1809-j1.log,out/tree-13e7d49f9579/<arm>/}.
- DUE note and the box-deviation note are sent.
- Reading of the floor: a matmul blocking choice (agmm_config.py agmm_block_size floor=) plus
  FLOOR_RUNG_SDPA_CHUNKS / EXTRA_CORES, which only have 14208 rows/device (113664), not 9984.
  So at 79872 the floor is blocking only: exact maths expected. BALANCED pins are an approximation
  (missed picture lines elsewhere): not for ref2va unless d2 holds the picture.
- Next: read job 1 rows (c vs d steady step; d against base_c), send job 2 `b a79 d2` before 19:15 PST,
  note SPLIT; code change in pipeline_minimax_h3_flash.py (ref2va lines in FLASH_TABLE_FLOOR_RUNGS and
  FLASH_FLOOR_ONE_CANVAS_RUNGS; _request_ladder keeps a ref2va request's floor rung) + CPU test.

## 18:42 PST state (7th compaction)

- Code change committed: task branch 698b853489f3; land branch `ttp/t1809-flash-ref-floor-land` = origin/ltx-rt e0173af8d3b3
  (the steps key MINIMAX_H3_FLASH_STEPS_JOB landed) + cherry-pick = **01eb7c1234e5** (2 files, +30 -7).
  Commit needs `SKIP=check-models-do-not-import-tests` (hook fails on models/tt_dit/tools/diffvae_bench.py:756, not ours).
- CPU tests: 20 passed with B=/home/smarton/fasth3/data/builds/a29b7b89691c (eead2da1685c is an empty shell). Still to do:
  the other ids named in the summary, and the new test failing on base.
- Job 1 (t1809-j1, base tree, 6 forwards, seeds 42-44; clip wall s / steady step s / first step s):
  a twin 77824: 14.81 / 2.16 / 2.24 (same hash as t1793's)
  c voice ref 79872 as is: 16.98 / 2.54 / 2.72 (same hash as t1793's; sound same)
  d voice ref + floor: 16.04 / 2.375 / 2.56 -> floor gets back 0.94 s a clip (0.16 s a forward); 1.23 s over the twin left.
  **d against c is NOT the same picture**: mean 2.5-4.8 grey levels, PSNR 26.1-28.6 dB, sound cos 0.66-0.80
  (rms within 0.4 dB, clipping the same). The floor changes only matmul block sizes (agmm_config.py agmm_block_size):
  exact maths, but the 6-forward sampler re-rolls. So the floor is a picture change: it lands only with quality rows
  (VBench not worse, background stability, likeness), not on "hash or float noise".
  Sections: all of the overhead is in denoising (15.43 vs 13.06); vae 1.39, audio 0.06, encoder 0.03 on both.
- Job 2 (t1809-j2: cs ds a79, base tree) sent 18:36:53 PST: `split1809b.rc` in the run folder.
- Head tree staged on the box: /mnt/raid/smarton/fasth3-d30u08/tree-01eb7c1234e5 (ledger #10146).
- job1809.sh has arms c4 / a4 (4 forwards) (tp-commit 396c04e52d08).
- Plan before 19:15 PST: job 3 head tree `c cs a c4` (head c must equal base d by hash, cs = base ds, a = base a);
  job 4 head tree `a4 b b79` (b: spec arm, and the yardstick: what a re-blocking does to the twin's picture).
- No ffmpeg on the box; frames.yuv stay there (376 MB a clip). Quality rows need clips off the box: open.
- Order 5555 (cut at 500 chars) read and acked: nothing in it names this task.
