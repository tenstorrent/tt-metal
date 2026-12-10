# Task 1682 notes (H3 ref2va 4x8: warm-up stages after the walk, clips, serving's 69-rung ladder)

Checked commit: ltx-rt 54bc1bd94258eb5f3bda1743713deeef9eb05f98. Box: yyz2-d30u08 (lock `yyz2-d30u08`,
folder /mnt/raid/smarton/fasth3-d30u08, hostname bh-glx-803-d30u08). Limit: 6 device jobs, each 570 s.

## State (22:12 EST 12-09, run 6477)
- Step 0 done: reply note 5d5d6d7f4fd3fccd to the serving project (to 5a62a5ea3786809c).
- Step 1 done: `rungs69.txt` (18 tree rungs + 51 added by serving's `h3_dense_ladder`).
- No device job run yet (0 of 6). No file on the box yet. No ledger entry yet.

## Findings from the read (step 1)
- Serving (ltx-server worker.py, mode h3-hyperflow-r2v) sets: LTX_PIPELINE=h3, H3_TASK=ref2va, H3_STEPS=9,
  MINIMAX_H3_DYNAMIC_LENGTH=0, MINIMAX_H3_LORA_PATH=<hyperflow 8step v1.0>, MINIMAX_H3_LORA_STRENGTH=1.0,
  MINIMAX_H3_VIDEO_SHIFT=12.0, MINIMAX_H3_AUDIO_SHIFT=3.0, MINIMAX_H3_DIT_FSDP=1, MINIMAX_H3_LOWRES_STEPS=0,
  H3_SOL_ATTN=0, TT_DIT_WARM_BUILD_ONLY=1. Per request MINIMAX_H3_PROMPT_KEYFRAMES=1, num_inference_steps=9.
- Serving does not run the tree's warm-up (create_pipeline(warmup=False)); it runs its own shape warm
  (2 generations at 9 steps) and an audio trace capture. Added rungs are not bound at start: each binds at
  the first job that pads to it.
- MINIMAX_H3_DIT_FSDP=1 selects cache leaf `transformer_ref_resident_adaln_fsdp_minimax_h3_hyperflow_8step_v1.0_9297f4505bfd_x1.0`.
  It is NOT on the box (tasks 1679 and 1667 ran with FSDP unset: leaf `..._resident_adaln_...`, 63 G).
  blx04 has a copy (data/t1524/dit_cache, 64 G) but the route carries about 3.8 MB/s: no copy. The first job
  with FSDP=1 converts and writes the leaf (cache miss must go on, not abort as in drive1679.py).
- Tree warm-up order at 54bc1bd94258 (`warmup()`): `_warm_denoise_buckets` (walk) -> `_warm_vae_decode`
  (yuv420 only) -> `_warm_audio_decode` -> `_warm_prompt_encoder` -> `_capture_traces` -> lowres default
  requests (none for ref2va). `fitted` is used only by `_capture_traces`.
- Task 1679 rows (FSDP unset): tables-only bind of 18 rungs done at 76-119 s since process start; free
  998.1 MiB a bank, largest free block 903.8; vae decode warm 171.9 s; the audio decoder warm ran over 120 s
  and hit the job's deadline.
- Task 1667 `new` clip (seed 44, 328 frames, 1344x768, ref.mp4 with audio, prompt.txt): packed 210,063 ->
  rung 212,992; 14.09 s a step; outputs still on the box at out/t1667/new/{frames.raw,audio.f32} for the
  byte compare of (b2).

## Plan (one arm per job, each under `ttp lock yyz2-d30u08`, chain detached)
1. A: served keys; cache miss converts the FSDP leaf; bind 18 tables without forwards; then the stages after
   the walk as far as 570 s allow; memory row after each stage.
2. A again with T1682_SKIP=<stages that passed>.
3. B1: 18 tables bound, one 8-forward clip that pads to 326,656.
4. B23: 18 tables bound, (b2) 1667's request, (b3) a 4 s reference clip; sha256 against 1667's files.
5. C: ladder = 69 rungs, bind all without forwards, then generate on 326,656, then 212,992 if time.
6. C68 only if C fails; else a third A job if A is still cut.

## Exact next step
Write drive1682.py, job1682.sh, stage1682.sh, chain1682.sh in this folder from the t1679 templates, check
them (py_compile, bash -n, ttp killscan), commit, stage to /mnt/raid/smarton/fasth3-d30u08/t1682, add the
ledger entry, launch `ttp detach t1682-chain ...`, hand off waiting.

## State at 22:17 EST 12-09 (run 6477, after the 5th compaction)

Decided, not yet written (no 1682 script exists, nothing staged, 0 of 6 device jobs used):
- B1 request (top rung 326,656): task 1667's request with ref.mp4 given twice as two video + audio references,
  seed 44, 328 frames, 1344x768: packed about 210,063 + 97,776 + 1,094 + ~12,1xx = about 321k, inside
  (283,136, 326,656]. Serving offers it (up to 3 videos and 3 audio, each 2-15 s). Fallbacks checked at the first
  step from `last_seq_len`: second video without audio; two videos at 311 frames; picture references if too short.
- b2 = 1667's request (seed 44, 328 frames, 1344x768, ref.mp4 with audio, prompt.txt), MINIMAX_H3_PROMPT_KEYFRAMES
  unset as in 1667 (policy.py:227: the key concerns start/last-frame requests, not references), sha256 of the
  frames and audio against /mnt/raid/smarton/fasth3-d30u08/out/t1667/new/{frames.raw,audio.f32}.
- b3 = 4 s reference clip (90 or 107 frames: frame counts are 17n+5; check ltx_server/h3.py for the snap), rung 65,280.
- drive1682.py = copy of t1679/drive1679.py (1679 -> 1682) with: arms A, A2, A3, B1, B23, C, C68; the walk wrapper
  always binds tables without forwards and returns fitted = {rung: kwargs}; a transformer cache miss continues
  (the first FSDP=1 job writes the leaf); for C/C68 the ladder gets the 51 added rungs first (C68 without 212,992);
  stage wrappers for _warm_vae_decode, _warm_audio_decode, _warm_prompt_encoder, _capture_traces with a skip list
  (env T1682_SKIP), a call count, seconds and memory before/after; after create_pipeline the B and C arms run
  clips with a memory row after each step (on_event DenoiseStep) and a cut from _before_step at the deadline.
- chain1682.sh + plan1682.py: A -> A2 (skip the stages that passed, only if A was cut) -> B1 -> B23 -> C ->
  C68 if C failed, else A3 if A is still cut. At most 6 jobs, each under `ttp lock --timeout 20 yyz2-d30u08`.
- Served env for every job: MINIMAX_H3_DIT_FSDP=1 TT_DIT_WARM_BUILD_ONLY=1 MINIMAX_H3_LOWRES_STEPS=0 H3_SOL_ATTN=0
  MINIMAX_H3_DYNAMIC_LENGTH=0 (+ MINIMAX_H3_DRAM_PROBE=1 for the memory reads).
- Obligation o569: record `ttp obligation progress o569 "<evidence>"` at each commit/result, a receipt at the end.

Exact next step: write drive1682.py, job1682.sh, stage1682.sh, plan1682.py, chain1682.sh here; check them
(py_compile, bash -n, ttp killscan); commit; stage; ledger entry; `ttp detach t1682-chain ...`; hand off waiting.

## State 22:27 EST 12-09 (after compaction 6)
- Coordinator update 22:21 EST: the serving freeze ended; serving rolls the tip only after this task's check. Done: note
  1db096ce0f2d1639 to serving (f45ee407c95d can roll now; the tip waits). Each case's verdict goes to serving as its own
  short note (reply to 5a62a5ea3786809c) and as a progress line (`FIRST:` for the first). The 4 s clip runs last. The note
  after the third of {whole warm-up, 13 s clip, 69 tables} says whether the tip is clear to roll.
- Chain order now: A (whole warm-up; job 1 also converts the FSDP leaf) -> A2 if A was cut -> B2 (clip b2, the 13 s clip)
  -> C (69 tables, clips b1 then b2) -> C68 only if C fails, else B1 (clips b1, then b3 = the 4 s clip, last).
- drive1682.py: part 1 of the patch is applied (config SKIP/CLIPS/EST/CLIP_NEED, arms A A2 A3 B1 B2 C C68, tables-only
  walk that returns `fitted`, the 69/68 ladder for C, stage wrappers with skip and cut records, the before-step hook with
  the rung check and the deadline cut). Left: part 2 = the clips in `_run` (b1, b2, b3 with per-step memory rows and the
  sha256 compare of b2 with 1667's files), then py_compile.
- Not written yet: job1682.sh, stage1682.sh, plan1682.py, chain1682.sh (templates: ../t1679/). Nothing staged, no ledger
  entry, 0 of 6 device jobs used.

## State 22:31 EST 12-09 (after compaction 7)

- Driver part 2 applied (`/tmp/patch1682b.py`): `_variants`, `_outputs`, `_clip`, `_clips`; drive1682.py is 898 lines and compiles.
  The clips run at the end of `_run` when `T1682_CLIPS` is set (b1, b2, b3); each try record has per-step memory rows,
  step seconds, the rung, outputs (shape, frames, finite, sha256) and for b2 the compare with task 1667's files.
- Left, in this order: job1682.sh, stage1682.sh, plan1682.py, chain1682.sh (templates ../t1679/), `bash -n` + `ttp killscan`,
  commit; read-only box checks; stage; ledger entry; `ttp detach t1682-chain ...`; hand off `waiting`.
- Nothing staged, no ledger entry, 0 of 6 device jobs used.

## State 22:43 EST 12-09 (after compaction 9): chain relaunched, hand-off `waiting`

Done:
- Scripts on fasth3-opt (tp-commit): drive1682.py, job1682.sh, stage1682.sh (98218e854a55), chain1682.sh, plan1682.py,
  probe1682.sh (ca2b732d001b), job1682.sh fix (4fba0ae1a0af). Ledger entry 8815 on yyz2-d30u08 (our files there; expires 3 d).
- First chain (t1682-chain, 22:39 EST): stage ok; job A-1 ended rc 6 in seconds at pytest collection
  (`T1682_CLIP_NEED=-` -> ValueError, drive1682.py:60). No device was opened: it does not count toward the 6 jobs.
  Its log: /home/smarton/fasth3/data/t1682/chain/A-1.collect-fail.log; old state file: chain/state.first.
  I stopped that chain by its pid (rc 143). Fix: job1682.sh line 59 turns a `-` clip-need into 0.
- Second chain: `ttp detach t1682-chain2 ... chain1682.sh 54bc1bd94258...` at 22:42 EST, from run dir 6477
  (log /home/smarton/fasth3/tt-metal/tt-project/state/runs/6477/t1682-chain2.log). State file reset to the commit line,
  so the stage copies the fixed files again and the jobs start at A-1. At launch the lock was held (shared) by
  ttproject task 11514 since 22:41 EST; the chain waits for it (up to 120 tries of 60 s a job).

Chain files (project host): /home/smarton/fasth3/data/t1682/chain/{state,done,<tag>.log,stage.log,fetch.log};
fetched records: /home/smarton/fasth3/data/t1682/out/<ARM>/{arm.json,log-lines.txt,setup.jsonl,rungs.jsonl}.
Job order (plan1682.py): A (whole warm-up; the first job also converts the FSDP cache leaf, about 6 min) -> A2, A3 while
cut -> B2 (13 s clip on 212,992) -> C (69 tables, clips b1 then b2) -> C68 only if C failed -> B1 (top rung on the 18
tables, then the 4 s clip) -> spare job for the 4 s clip. At most 6 jobs, 570 s each.

A wake does (probe: `bash tt-project/t1682/probe1682.sh <cases already reported>`):
1. `cat /home/smarton/fasth3/data/t1682/chain/state; cat .../chain/done 2>/dev/null`; for each new arm read
   `out/<ARM>/arm.json` (verdict, stages, clips, first_error, min_free_mb_a_bank) and `log-lines.txt`.
2. Per case with a verdict: `ttp note "FIRST: ..."` (first case) or a plain line, AND one short note to sulphur:
   `ttp note --to sulphur --reply 5a62a5ea3786809c "... [Authored by AI]"` with out of memory or not, the tightest free memory and the
   largest free block a bank. Do not hold a verdict back. After the last of {whole warm-up, 13 s clip, 69 tables}: say
   whether the tip is clear to roll from our side. `ttp obligation progress o569 "<evidence>"` each time.
3. Serve file: only if C fails with 69 and C68 passes: line 1 of /home/smarton/fasth3/private/serve/LTX-RT-SERVE.txt back
   to f45ee407c95dc6400ca714e15b36277108b3f2db (backup `.bak-1209t`), run `fasth3-serve-stale`, note to sulphur with rows.
4. Chain not done: hand off `waiting` again with the probe's number raised to the cases reported.
5. Chain done: final result.json (`message`, cells caseA-warmup, caseB-top, caseB-13s, caseB-4s, caseC-69 in `cells` or
   `cells_unrunnable`, `no_push`), reconcile rows (per-step x steps + stages = clip, residue named; box and 1-minute load),
   remove our files on the box with entry 8815's undo and close it, `ttp obligation receipt o569 "<evidence>"`.

Caveats to report: FSDP=1 here (served key) against unsharded in tasks 1679 and 1667, so (b2) may not be byte-equal for
that reason; B and C jobs skip warm-up stages (state = tables plus what the clips bind); the peak inside a forward is not
read; MINIMAX_H3_PROMPT_KEYFRAMES unset; if a job fails with a device-open error right after a clean job, read the box and
ask Quad by note before calling it a fault.

## State 22:47 EST 12-09: the running chain is t1682-chain3

- t1682-chain2 never started the chain: the detach wrapper's stream check of the project host (g15blx04, step test) read
  `unknown` and it ended rc 75 at 22:44 EST. The chain touches no device on the project host (it only does ssh and rsync
  from it, and checks the yyz2-d30u08 lock itself before each job), so the relaunch uses `--step none`:
  `ttp detach --step none --idle-ok "..." t1682-chain3 -- bash tt-project/t1682/chain1682.sh 54bc1bd94258...` (22:45 EST,
  run dir 6477; log state/runs/6477/t1682-chain3.log, rc file t1682-chain3.rc).
- Stage ok 22:45:45 EST. Job A-1 (device job 1 of 6) started 22:45:59 EST on yyz2-d30u08 with the fixed options
  (skip '', clips '', est '', clip need 0), 528 s to its deadline, host load 35.59 (1 min) at start.
- Wake probe: `bash /home/smarton/fasth3/tt-metal/tt-project/t1682/probe1682.sh 0` (raise the number per reported case).

## State 23:19 EST 12-09 (run 6493): case A reported, job 4 (B2) runs

- Jobs used: 3 of 6 on case A (A-1 22:45-22:54, A2-2 22:54-23:04, A3-3 23:04-23:13 EST), all ended at their deadline (rc 7,
  device closed by the fixture). Job 4 = B2-4 started 23:13:32 EST. Left after it: C (job 5), then C68 or B1 (job 6).
- Case A rows (FSDP=1, served keys; MB = MiB a bank, 8 banks, 4074.4 a bank):
  tables 18 of 18 bound: free 2688.8, largest free block 2600.1 (22.56 GB a device).
  vae warm ok 39.6 s (job A-1): free 2685.6, largest 2597.2.
  audio warm ok 132.6 s (job A3-3, load 9.09) and 302.3 s (job A2-2, load 47.49): free 2540.3, largest 2531.8 (21.31 GB).
  prompt warm: cut at the deadline after 125.6 s (A2-2) and 294.7 s (A3-3); the log shows riscv-tt-elf-g++ compiles;
  nothing raised. traces: not reached. Lowres default requests: none for ref2va.
  FSDP leaf conversion in A-1: cache miss, load 266.3 s; later jobs read it in 7-8 s.
- Reported: progress `FIRST:` 23:15 EST; note 723e9730455d9fd7 to sulphur (reply to 5a62a5ea3786809c).
- Serving does not run the tree's warm-up (step 1), so the cut prompt warm is the tree's own stage, not serving's.
- Decision for job 6 if C passes: B1 as planned (top rung on 18 tables + the 4 s clip); case A then ends at
  "prompt warm cut, 295 s without an end; traces not run" with a follow-up. If C fails: C68.
- Wake probe now: `bash tt-project/t1682/probe1682.sh 1` (1 case reported).

## State 23:21 EST 12-09 (run 6493): b2 reported, job 5 (C, 69 tables) runs since 23:18:30 EST

- B2-4 (23:13:20-23:18:30 EST, rc 0; leaf read 6.4 s; tables by 75.5 s; vae warm 25.6 s; load 54.66 at the clip's start,
  15.91 at its end). b2 = 1667's request, seed 44, 328 frames, 1344x768: packed 210,063 -> rung 212,992, result ok.
  - Memory (MB = MiB a bank): before the clip free 2685.7 / largest 2597.3; at the first step 2683.0 / 2599.3;
    after each of the 8 steps 2124.4 / 2043.1 (tightest read; 17.82 GB a device; the peak inside a forward is not read);
    after the clip 2614.3 / 2458.1.
  - Steps: 17.41, 14.10, 14.16, 14.18, 14.15, 14.15, 14.13, 14.13 s (sum 116.41). Clip 145.81 s.
  - reconcile b2: before the encoder 6.55 + encoder 1.61 + gap 0.97 + reference encode (vae_encode) 11.00 + gap 0.40 +
    denoise set-up 0.91 + 8 steps 116.41 (first 17.41, then 14.14 x 7 = 99.00) + 0.02 + audio decode 5.93 +
    video decode 1.81 + tail 0.20 = 145.81 s. Residue named: 6.55 s before the encoder (request set-up, reading the
    reference), gaps 1.59 s. Audio decode untraced here (the audio warm and trace capture were skipped in this job).
  - Output: 328 of 328 frames (yuv420 1152x1344 planes for 768x1344), mean 114.83, std 38.98; audio 2x437,600 finite,
    abs max 0.958. sha256 frames 4ca37928..., audio 19aaf43e....
  - Against 1667's clip: NOT byte-equal; start noise equal (video 419fd5d1, audio f30d6eae); PSNR 26.42 dB on every 8th
    frame, 52.4 % of bytes equal, max diff 218. Keys differ: here the served keys (FSDP=1, H3_SOL_ATTN=0,
    MINIMAX_H3_LOWRES_STEPS=0); 1667 ran the tree's defaults (unsharded, sparse attention, low-res steps as the tree sets).
    No picture check was done here: this task reads memory.
- Reported: progress note 23:19 EST; note ca818815ba7a4ffe to sulphur. Obligation progress recorded 23:16 EST.
- Reply syntax: `ttp note --reply 5a62a5ea3786809c "..."` (no `--to`).
- Next wake: read out/C/arm.json (tables_bound_n of 69, first_error, clips b1 then b2 with tries), send the C line and
  the note that says whether the tip is clear to roll (needs: A no OOM through the audio warm with the prompt warm cut
  by time, b2 pass, C). C failed -> the chain runs C68 as job 6; C passed -> B1 (b1 on 18 tables, then b3).
- Wake probe now: `bash tt-project/t1682/probe1682.sh 2`.

## State 23:31 EST 12-09 (run 6495): case C reported, job 6 (B1: b1 then the 4 s clip) runs since 23:25:15 EST

- C-5 (23:18:30-23:25:15 EST, rc 0, served keys, FSDP=1): 69 of 69 tables bound in one process (135.8 s since start), no
  out of memory. After the last table free 2609.1 MiB a bank (21.89 GB a device), largest free block 2603.4. The 212,992
  rung's tables took 1.9 MiB a bank (2715.2 -> 2713.3). Top rung's tables 22.9 s (first bind), the others 1-10 s.
  - b2 with 69 tables resident: rung 212,992, 8 of 8 forwards, 328 of 328 frames, audio finite; frames and audio sha256
    equal to job B2-4's clip (4ca37928..., 19aaf43e...): byte-equal on 18 and 69 tables. Tightest read after a step free
    2047.6 MiB a bank (17.18 GB a device), largest free block 1962.3; after the clip 2537.4 / 2456.8.
    Steps 16.31, 14.22, 14.20, 14.17, 14.14, 14.13, 14.11, 14.09 s (sum 115.37). Clip 139.41 s, host load 15.6 at start,
    5.5 at end. reconcile: before the encoder 1.62 + encoder 1.51 + gap 0.97 + reference encode 10.69 + gap 0.36 +
    denoise set-up 0.78 + 8 steps 115.37 + 0.02 + audio decode 5.24 + video decode 2.65 + tail 0.20 = 139.41 s.
  - b1 (top rung 326,656): NOT run. All 3 requests of the list were refused before the first step, each after about 29 s
    (encoder + reference encode): `ValueError: request exceeds the arena caps: condition video rows 195552 > 149632`
    (two full-length references at 328 frames; 185,472 at 311 frames). Not memory. MiniMaxH3ArenaCaps.for_task("ref2va")
    has condition_video_rows=149632 on f45ee407c95d and on the tip alike (the diff between them in the pipeline file is
    the ladder line only). The top rung is the sum of the caps: prompt 61,440 + video 111,712 + audio 1,216 + condition
    video 149,632 + condition audio 2,432 = 326,432 -> 326,656. A request that pads to it needs the 15 s target
    (362 frames) and references of 130k-149.6k condition rows in total (one full 13 s reference is 97,776), so that the
    packed length passes 283,136. My three requests were wrong for that reason. Job 6 (B1) has the same list for b1 and
    was already submitted when this was read: its b1 will be refused the same way (about 87 s), then it runs b3.
- Reported 23:29 EST: progress line; note e941240acb18e6c8 to sulphur (reply to 5a62a5ea3786809c) with the verdict
  "clear to roll from our side on memory" and the top-rung gap; obligation progress.
- Top-rung generation measured so far: only task 1679 (tree defaults, unsharded): 2 forwards forced on 326,656 with 18
  tables resident, 3.29 GB a device free. Under served keys: not measured. Estimate only: the 212,992 forward takes
  561.5 MiB a bank over the tables; by rows (x1.534) about 861 MiB a bank on the top rung, leaving about 1750 of 2609.
- After job 6: 6 of 6 device jobs used. Left for a follow-up task (2 jobs): (1) 69 tables + one 8-forward clip that pads
  to 326,656 (362 frames, two references inside the cap; fallback `_run_forced` to the top rung); (2) 18 tables + the
  tree's prompt encoder warm and trace capture (skip vae and audio; the kernel cache now holds what A2/A3 compiled).
- Next: read out/B1/arm.json (b3), send its line (progress + reply to 5a62a5ea3786809c), final result.json with `message`,
  clean-up of the box under entry 8815 and its close, obligation receipt.

## State 23:35 EST 12-09 (run 6495): chain done, 6 of 6 device jobs used, final hand-off

- B1-6 (23:25:15-23:29:39 EST, rc 0, 18 tables, FSDP leaf read in 6.4 s, host load 42-127):
  - b1: refused 3 times before the first step by the arena cap, as in C-5 (195,552 / 195,552 / 185,472 > 149,632). NOT run.
  - b3 (one video+audio reference, 96 frames asked, 107 out: frames snap up to 17n+5): packed 70,501 -> rung 76,800,
    32,256 condition rows, 8 of 8 forwards, no out of memory. Before the clip free 2688.6 / largest free block 2600.0 MiB
    a bank; after each step 2240.2 / 2184.6 (18.79 GB a device); after the clip 2625.3 / 2463.1.
    Steps 4.26, 2.22, 2.24, 2.24, 2.23, 2.23, 2.25, 2.23 s (sum 19.90). Clip 34.01 s, host load 66.99 at start, 42.33 at
    end. Audio 2x142,400 finite (abs max 0.9281). sha256 frames 12f0eb14..., audio 6e97afe1...
    reconcile: before the encoder 0.52 + encoder 0.95 + gap 0.56 + reference encode 4.48 + gap 0.19 + denoise set-up 0.51
    + 8 steps 19.90 + 0.02 + audio decode 5.32 + video decode 1.37 + tail 0.19 = 34.01 s.
- Reported about 23:33 EST: note 751966cb4c8a03b8 to sulphur (reply to 5a62a5ea3786809c), result per case, "clear to roll on
  memory"; sulphur's daemon read it. Progress line sent.
- Box clean-up about 23:34 EST: out/t1682 copied home to /home/smarton/fasth3/data/t1682/out-box (2.8 MB, with run.log), then
  entry 8815's undo run (tree1682-54bc1bd94258, in/t1682, out/t1682, jobs/1682-*, bin/job1682.sh removed; none left, no
  process of ours), entry 8815 closed. The serve file was not touched (case C passed).
- Open, for the `continue:` follow-up: caseB-top (8 forwards on 326,656 with 69 tables under served keys, a request
  inside the caps or the tree's fitted one) and the rest of caseA-warmup (prompt encoder warm to its end, trace capture).
