# Task 1923 notes (ErosMax fast: rough still areas; measure task, no_push)

State at 17:15 PST 12-14 (run 7557, after the 4th compaction). Obligation o944: `ttp obligation progress o944 "<evidence>"`
at each commit, `ttp obligation receipt o944` once table + page exist and are checked.

## Done
- Step 0 records. Step 1 calibration: both measures reproduce the agent's figures on its clips (read only,
  /home/smarton/relayer-momo/em, fast seed 42 = /home/smarton/relayer-momo/momo_erosmax_fast_s42.mp4).
  - flicker (measure1923.flick): all recipes inside the agent's ranges, exported and crf 23.
  - wall shimmer: form |(hp[t-1]+hp[t+1])/2 - hp[t]| (a - 2b + c reads twice as much), full-size grey,
    patch x,y,w,h = 1024,120,128,128: fast 0.142-0.159, 2+2 0.093-0.104, 3+2 0.092-0.102, card 0.072-0.086, high 0.187;
    2+2 + unsharp 0.25: 0.133 / 0.151 / 0.142 (agent 0.130). Maps: /home/smarton/fasth3/data/t1923/calib/.
- RULE.txt written 17:12 PST before any clip of mine (never rewrite).

## Device job design (nothing written or sent yet at 17:15)
Box yyz2-d30u08 via broker kit (templates/broker-box/send.sh, BROKER_BOX_QUIET=1, 570 s), tree t1916/tree-03e000630779,
build-91b739f8f40b, serving mesh (ring, l1_small 32768, trace 640 MiB), ErosMax env of t1916/bin/job1916.sh.
Local copies to adapt: /tmp/t1923-drive1908.py, /tmp/t1923-job1916.sh (from the box, t1916/bin).
Momo inputs on the box: /mnt/raid/smarton/fasth3-d30u08/t1912/in/{prompt.txt,home.png} (first and last picture = home.png).
All arms: MINIMAX_H3_PROMPT_KEYFRAMES=1 (serving sends 1 for a non-stream first+last ErosMax job), LOWRES_SCALE=2/3,
LOWRES_UPSCALE=learned, raw yuv420 frames saved, sharpen applied after.
  a   euler 3+1 n=4, REFINE_COLOR unset (tree table -> const)   fast as served
  a0  euler 3+1 n=4, REFINE_COLOR=off                           isolates the colour keep
  b   lcm   3+1 n=4, REFINE_COLOR=off   (one sampler for all stages: pipeline_minimax_h3.py:5171; no Euler-small + LCM-refine key)
  c   euler 3+2 n=4, REFINE_COLOR=off
  d   lcm   3+2 n=4 (fh3p2 as served)
  e   lcm   2+2 n=3 (fh2p2 as served)
Order (decided 17:20 PST, replaces the per-arm blocks): one job, one process, seed-major: seed 42 for all six arms
(each arm's first clip, saved, untimed), then seed 43 for all, then 44 (timed). Alternating is allowed: the three step
schedules need 36 + 45 + 36 = 117 AdaLN rows <= 128. Checkpoint a clip (row json + frames npy); resend with the same tag
on rc 7 skips saved clips, re-renders each arm's first planned clip as a warm clip (sha against the saved one).
Quiet kit: send with BROKER_BOX_QUIET=1; job script passes QUIET_SH, QUIET_DIR, QUIET_TAG through env -i; driver calls
`bash $QUIET_SH gate --dir $QUIET_DIR --tag $QUIET_TAG` once before the first timed clip and `mark start` / `mark end`
around each timed clip (pattern: tt-project/t1913/drive1891.py:_quiet). Stage job.env (TT_METAL_HOME=build) in the
t1923 folder on the box. Serving's load keys for ErosMax checked equal to job1916.sh's (SOL_ATTN=0, hifi2/balanced/
lofi/lofi, VAE overlap 32, yuv420, task t2va). Not checked: SOL_DENSE_JOB, chroma ramp trim, serving's deployed tree.
Patterns to adapt: /tmp/t1923-drive1908.py (driver), /tmp/t1923-job1916.sh (job script) (copies of our own box files).
Keys an arm leaves unset must be removed from os.environ between arms.
Box has no ffmpeg; its PyAV (17.1.0) has unsharp + libx264 but no hqdn3d -> numpy hqdn3d (temporal only in effect),
validate against ffmpeg on the project host, export on the box at nice 19, fetch mp4s with `ttp copy -- rsync`.
Serving export: -vf hqdn3d=0.0001:0.0001:6:4.5[,unsharp=5:5:0.25:5:5:0], libx264 veryfast crf 17 yuv420p,
x264-params colorprim=bt709:transfer=bt709:colormatrix=smpte170m:range=tv:bframes=0:mbtree=0, 24 fps.

## Next
1. box/drive1923.py, box/job1923.sh, box/export1923.py; stage to /mnt/raid/smarton/fasth3-d30u08/t1923 (+ ledger entry);
   device-lint; send job 1 detached; hand off waiting on its rc.
2. Export, fetch, measures (raw / 0.25 / 0.10), crf 23 copies, crops, difference videos, table, page
   /home/smarton/fasth3/private/erosmax-fast-aliasing/index.html; FIRST: note; ROWS notes; reply 29b59f3e15810926.
3. Point 3 ROWS note (voice in the small stage) from the code read (facts in the run's summary; lines of
   pipeline_minimax_h3.py at 03e000630779: 3203-3208, 4746-4750, 1378, 5113, 438-440; packing_ref2va 192-207).

## 17:25 PST: job kit written
- `box/drive1923.py` (compiled) and `box/job1923.sh` (bash -n, killscan clean) written. Send form:
  `ttp detach --step none t1923-j1 --idle-ok "waits on the yyz2-d30u08 broker" -- env BROKER_BOX_QUIET=1
  tt-project/harness/templates/broker-box/send.sh run yyz2-d30u08 1923 main 570 "<what>" -- bash
  /mnt/raid/smarton/fasth3-d30u08/t1923/job1923.sh /mnt/raid/smarton/fasth3-d30u08/t1916/tree-03e000630779
  03e000630779 /mnt/raid/smarton/fasth3-d30u08/build-91b739f8f40b`; rc 7 = send again with the same tag.
- Out folder on the box: `/mnt/raid/smarton/fasth3-d30u08/t1923/out/main` (rows.jsonl, frames-<arm>-s<seed>.npy,
  done-<arm>-s<seed>.json, job.log, run-*.log).
- Still open: box read-only checks, staging (bin/drive1923.py, job1923.sh, job.env) with a ledger entry,
  device-lint, the send; then export1923.py (numpy hqdn3d checked against ffmpeg on the project host), fetch,
  measures, page, ROWS notes (point 3 from the code read), reply to serving, receipt for o944.

## 17:22 PST: device job sent
- Sent 17:21:38 PST: broker job 410 on yyz2-d30u08, tag `main`, detach `t1923-j1`
  (rc file `tt-project/state/runs/7557/t1923-j1.rc`, log beside it). Ledger #10700 (folder t1923 on the box).
- Read it: `tt-project/harness/templates/broker-box/send.sh probe yyz2-d30u08 1923 main` (0 ended), then
  `send.sh collect yyz2-d30u08 1923 main`; rows in `/mnt/raid/smarton/fasth3-d30u08/t1923/out/main/rows.jsonl`,
  log `out/main/job.log`. rc 7: send again with the same tag (new detach name). rc 6: first error line + last 20 lines.
- Next: export1923.py on the box (numpy hqdn3d + PyAV unsharp 0/0.25/0.10 + x264 crf 17), fetch mp4s, measures,
  crops, difference videos, page, notes (FIRST:, ROWS per point, reply to serving), o944 receipt, result.json.

## 17:38 PST 12-14: job 410 done, export done, fetch chain running (run 7557 hands off waiting)

- Device job 410 on yyz2-d30u08 ended by itself: RC 0 after 263 s, one model load (28.9 s), all 18 clips saved raw
  (arms a, a0, b, c, d, e x seeds 42-44). Rows and log on the project host: `/home/smarton/fasth3/data/t1923/job/`.
- QUIET row: clean: no (the box's 1-minute load was 11-18 during the timed clips, 27 at the job's start; other
  owners' processes, AICLK 1350 MHz at the start, 1231-1350 during clips). The seconds are posted as not clean with
  both loads. They are steady all the same (each arm's two timed clips within 0.07 s).
- Seconds of the pipeline call, no export (`secs1923.py`, mean of the timed clips of seeds 43 and 44):
  a 6.23 = small 2.42 + upscaler 0.35 + full 2.19 + decode 1.27; a0 6.21; b 6.45 (small 2.65, full 2.21);
  c 8.34 (full 4.30); d 8.74 (small 2.66, full 4.49); e 7.88 (small 1.85, full 4.44).
  A full forward is about 2.1 s, a small one about 0.71 s (Euler) or 0.77 s (LCM). By RULE.txt 'at the fast
  recipe's time' (within 0.3 s of a): a0 and b yes; c, d, e no (+2.1, +2.5, +1.65 s).
- Arm b's limit: one sampler for every stage (pipeline_minimax_h3.py:5171); b ran LCM in both stages.
- Export (cell one-encode): `box/export1923.py` ran on the box's CPU at nice 19 (a raw clip is 376 MB, over the
  copy limit): numpy hqdn3d (bit for bit ffmpeg's, `check_hqdn3d.py`: 0 differing samples of 61,931,520 on 40
  frames), unsharp 0 / 0.25 / 0.10 through PyAV 17.1.0, libx264 veryfast crf 17 with serving's x264-params.
  54 files in `$Q/out/export/` (5.7-6.9 MB each), about 8 s a clip. T1923 EXPORT DONE at about 17:33 PST.
- Fetch chain: `ttp detach t1923-fetch` runs `fetch1923.sh` (seed 42 first, 0.10 copies last; after each batch
  `rows1923.py` writes S, F, F23 per clip to `/home/smarton/fasth3/data/t1923/clips/measures.jsonl` and the crf 23
  copies to `clips/enc23/`). Wait probe: `tt-project/t1923/probe1923.sh` (36 rows of sharpen 0 and 0.25).
- Next wake: read measures.jsonl; table by RULE.txt (parts, shares, the split's look, comparable to the agent's
  rows); FIRST: note with the seed-42 row; 3x crops (teeth, lips, knit at a low-motion frame of seed 42), the
  difference videos (x8) under the colour videos, the page `/home/smarton/fasth3/private/erosmax-fast-aliasing/`;
  ROWS notes for points 1-3; reply to serving (`ttp note --reply 29b59f3e15810926`); `ttp obligation receipt o944`;
  result.json with `message`, `cells`, `no_push`. After the table is final: free the raw frames on the box
  (`$Q/out/main/frames-*.npy`, 6.8 GB) and close ledger #10700 when the folder is removed.
- Order o945 (user msg 6143) is for task 1925: nothing changed here. The 17:25 PST fact on cold kernel caches:
  nothing changed (job 410 ended by itself on the warm build; no further device job planned).

## 17:47 PST 12-14: FIRST note sent, result.json written (waiting)
- `FIRST:` note sent (841 characters) with the seed-42 rows (S / F / F23): a at 0.25 0.133 / 0.078 / 0.032; a at 0
  0.090 / 0.061 / 0.031; a0 0.094 / 0.063 / 0.031; b 0.095 / 0.068 / 0.034; c 0.085 / 0.060 / 0.034;
  d 0.097 / 0.067 / 0.041; e 0.104 / 0.073 / 0.047. At 0.25, seed 42: a0 0.141, b 0.141, c 0.126, d 0.133, e 0.145.
- First reading (seed 42 only, to be checked by RULE.txt on 3 seeds): the export sharpen is the part (a: 0.090 to
  0.133, +47 %); sampler none (a0 vs b); second forward 10 % with Euler (a0 vs c), none with LCM (b vs d).
- Seeds 43, 44 at sharpen 0 so far: a 0.096, 0.103; a0 0.098, 0.100; b 0.092, 0.096; c 0.089, 0.073.
- The ack note for order 6143 (for task 1925, nothing changes here) is sent.
- Next wake: as in the block above (table by RULE.txt from `measures.jsonl`, crops, difference videos, page,
  ROWS notes for points 1 and 2, reply to serving, o944 receipt, final result.json, free the raw frames on the box).
