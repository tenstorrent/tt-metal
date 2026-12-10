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
