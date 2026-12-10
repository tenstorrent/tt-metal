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
