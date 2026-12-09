# Task 1584: Flash text rung 109568, the other served shapes (notes)

Times are EST (America/Toronto). No code change, nothing goes to ltx-rt (no_push).

## Done
- 2026-12-08 23:55 EST: note to sulphur, id 2b332d860f0aa2d8 (the rung is on ltx-rt tip 632e733c6260, only 15 s 1344x768
  text was measured, rows for the other shapes follow; off switch MINIMAX_H3_AGMM_TABLE_FLOOR=0 at load).
- Shape table on CPU: `tt-project/t1584/SHAPES.txt`, `shapes.json`, script `tokens1584.py` (commit 13158d913619).
  Rerun: `HF_HUB_OFFLINE=1 tt-project/harness/bin/fasth3-cpu python_env/bin/python tt-project/t1584/tokens1584.py /home/smarton/fasth3/data/t1526/tree-632e733c6260`
- FIRST line sent (ttp note): six Flash text shapes pack into 103425..109568 tokens and take the rung:
  15 s and 14 s at 1344x768, 768x1344 and 1536x672 (all 1008 rows a frame). 15 s = 109151 tokens with the mo prompt
  (89 tokens), in range for prompts of 1..506 tokens; 14 s = 104055 tokens, in range for every prompt length.
  4-13 s and the ratios 4:3, 1:1, 3:4 are outside at any prompt length. 15 s 1344x768 was measured by task 1560.
  Five shapes are left to render: 15 s 768x1344, 15 s 1536x672, 14 s 1344x768, 14 s 768x1344, 14 s 1536x672.

## Order changes
- 2026-12-09 00:03 EST (coordinator, user msg 4346, order o634): renders moved from blx04 to exabox.
- 2026-12-09 00:13 EST (coordinator, turn 6005.7): VOID again. Exabox has no free node tonight. The five shapes render
  on blx04 through its broker: at most 4 preemptable jobs of at most 600 s, ONE FastH3 job in the broker at a time, a
  waiting job of another owner goes before our next one; we are second in line after task 1577's two jobs. Submit the
  first when no FastH3 job is queued or running in blx04's broker, or once
  `test -x tt-project/harness/bin/fasth3-blx04-turn` passes (then device-lint answers 75 while we must wait; the chain
  retries on 75 no faster than once a minute).
- Order o635 (user msg 4353): serve name is sulphur's to take from /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt
  (serve: 14036f3c9c2f; next: tip ba296b215de6 once these five shapes pass). Write `ROWS` the moment the rows are in,
  one line per shape (seconds on and off, the look's verdict).
- What I changed for them: nothing was ever submitted to exabox or blx04 by this task before the plan below. Note to
  sulphur a8e78dfbf7cf6e75 (00:16 EST): which of the five shapes does its server offer; serve name 14036f3c9c2f; the tip
  waits only for these shapes; the ask to keep 632e733c6260 off serving boxes is taken back.

## Plan (blx04)
- Rendered commit: 632e733c6260 (the spec's; tree copy /home/smarton/fasth3/data/t1526/tree-632e733c6260, shared build
  /home/smarton/fasth3/data/builds/f1d42f712847). The tip ba296b215de6 adds one Python-only commit (video decoder at
  HiFi4, off key H3_VAE_DECODER_MM_FIDELITY=off): same rung code, same build key; say so in the rows.
- Driver `tt-project/t1584/drive_flash1584.py` (commit 575403f908a2): task 1526's driver, plan tokens with a size
  (`-z768x1344-`, `-z1536x672-`) and 345 frames. T1584_CONVERT stays unset on blx04.
- Runner `tt-project/t1584/run1584.sh` = `tt-project/t1560/run1560.sh` with the driver path changed:
  `run1584.sh <commit> <label> <budget<=570|check> <plan>`; label flashon* = served keys, flashoff* = plus
  MINIMAX_H3_AGMM_TABLE_FLOOR=0. Output /home/smarton/fasth3/data/t1526/out/<label>/ (results.jsonl, progress.jsonl,
  times.json, noise/, <label>-<token>.mp4, frames/*.yuv).
- Chain `tt-project/t1584/chain1584.sh` (chain_job, one job in the broker at a time, 4 jobs at most):
  job 1 flashon-t1584 and job 2 flashoff-t1584, plan
  `wmos-z768x1344-n362-f6-t-s44,mos-z768x1344-n362-f6-t-s44,wmos-z1536x672-n362-f6-t-s44,mos-z1536x672-n362-f6-t-s44`;
  job 3 on and job 4 off, the three 14 s shapes (n345 at 1344x768, 768x1344, 1536x672), each warm-up then row.
- Timing known from task 1560 job 338 (15 s 1344x768): load 85 s, first clip 228 s (encoder 28, denoise 76, audio 96
  cold, vae 28), warm row 26.1-26.4 s. A job has 530 s of driver time. A later new kind needs the driver's guard
  (170 s for 362, 165 s for 345) still left; clips a job does not reach are named not checked (14 s shapes last).
- After the jobs: rows (forwards x seconds + VAE + other = call_s) per shape and arm, same-noise check (noise/*.json),
  pairs off left / on right with the x8 frame-difference video below (lossless frames, x264 veryfast crf 17), TABLE.txt
  under /home/smarton/fasth3/private/flash/text-rung-shapes/, `ROWS` note, note to sulphur, obligation o569 receipt.

## The Flash look rule, lines 1-9, copied by command before any clip of this task is opened (never rewritten)
RULE flash (FastH3 task #1445). Written 2026-12-07 10:27 PST, before any frame of a HyperFlow Flash clip is opened.
Never rewritten: changes come only as dated addenda below the last line.

What is judged: HyperFlow Flash (VideoRebirthAI/hyperflow-h3-flash, fl2va_bf16) at its default 6 forwards, and at its
4- and 8-forward grids, on three arms:
  A = its author's branch as is (tenstorrent/tt-metal pshah/hyperflow-flash 4bf18ea1f153, python tree over a build of
      tt-metal main 87a83b29395d), at that tree's own defaults;
  S = the ltx-rt port as it would be served (its speed defaults named in every row);
  O = the ltx-rt port with each speed default of ours off.

## State at 00:30 EST 12-09 (chain built, launched)
- Files: `run1584.sh` (t1560's runner with this task's driver), `blx04-submit.sh` (t1560's copy), `chain1584.sh`
  (written by `tmp/mkchain.py` from t1560's chain), `drive_flash1584.py` (written by `tmp/mkdriver.py`; a new kind
  later in a process needs the measured seconds of the last such kind + 25 s once one was measured, else COLD_S).
- Arms and labels (outputs `/home/smarton/fasth3/data/t1526/out/<label>/`), commit 632e733c6260, seed 44, mo:
  on15 `flashon-t1584-15`, off15 `flashoff-t1584-15`: 15 s 768x1344 then 15 s 1536x672 (2 jobs an arm at most);
  on14 `flashon-t1584-14`, off14 `flashoff-t1584-14`: 14 s 1344x768, 768x1344, 1536x672 (1 job an arm; start only
  with 2 jobs left). 4 jobs in all; a job stopped by a preempt or kill with no new row clip does not count (twice).
- `run1584.sh ... check` passed for both plans; the off label shows MINIMAX_H3_AGMM_TABLE_FLOOR=0 in its load keys.
- Broker read about 00:24 EST: nothing running or queued (task 1577's jobs 350 and 357 ended).
- First launch (detach name chain1584) was refused at the submit by `bin/fasth3-blx04-last-resort` (rc 75: blx04 is
  the last resort, set FASTH3_BLX04_REASON). One exabox read at about 00:26 EST (bh_wan_machines: 5 nodes drained,
  2 allocated, 1 idle, 10 jobs pending, 1 running) agreed with the coordinator's 00:13 EST order, so the chain sets
  FASTH3_BLX04_REASON (line 15) and was started again as detach name `chain1584r` (pid 233703); I stopped my own
  first chain by pid (its `chain1584.rc` reads 143).
- blx04 job 359 (arm on15) submitted 00:27 EST. Wait check:
  `ttp detach --check tt-project/state/runs/6003/chain1584r.rc`.
- Chain: `ttp detach chain1584r --idle-ok "waits on the blx04 broker" -- bash tt-project/t1584/chain1584.sh 632e733c6260`;
  log `tt-project/t1584/chain1584.log`, jobs `chain1584.results`, end file
  `/home/smarton/fasth3/data/t1526/RESULT-1584.txt` (last line `CHAIN1584 DONE`).

## Exact next step
1. When the chain has ended: read RESULT-1584.txt and each label's `results.jsonl`, `progress.jsonl`, `noise/*.json`.
2. Rows per shape: seconds on and off as task 1560 counted (forwards x seconds + VAE + other = call_s), tokens, rung,
   job ids, host load; the same-noise check (noise sha256 on = off); the warm-up clip of each kind is not a row.
3. Pairs: off left, on right, labelled, the x8 frame-difference video below; lossless frames, x264 veryfast crf 17, no
   sharpen (adapt `tt-project/t1526/qual1526.sh`; run through `fasth3-cpu`); the look by the rule lines above;
   pairs and TABLE.txt to `/home/smarton/fasth3/private/flash/text-rung-shapes/`.
4. `ttp note "ROWS ..."` one line per shape; note to sulphur (checked shapes with seconds, unchecked ones; its answer
   to a8e78dfbf7cf6e75); `ttp obligation receipt o569`; result.json with `message`, `no_push`.
