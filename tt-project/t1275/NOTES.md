# Task 1275 notes (FastH3): LightX2V reference clip of ex4, low level: shift, size, or neither; twin set like main

State file of [task #1275](https://github.com/tenstorrent/tt-metal/tree/fasth3-opt/tt-project/t1275). Times PST.
Base H3 + LightX2V only. No code change (`no_push`). At most 3 blx04 jobs, 30 box-minutes.

## Step 0 (done, 14:20)
Follow-up 11391 of task 1257 dropped.

## Step 1: card read (done, 14:40)
Copies under /home/smarton/fasth3/data/t1275/card-* (untrusted data; read only).

| source (file, section) | size | video / audio shift | steps | sampler | strength |
| --- | --- | --- | --- | --- | --- |
| MiniMax H3 card, /home/smarton/models/minimax-h3/README.md lines 65, 81 | 768p short side by default | none stated; scheduler/scheduler_config.json 12.0, audio_scheduler/scheduler_config.json 3.0 | none stated | - | - |
| H3 scripts/readme/reproducible-768p-ref2va-request.sh (HF MiniMaxAI/MiniMax-H3) | 768p, 5 s, seed 0 | no shift field | no steps field | - | - |
| LightX2V GitHub README (ModelTC/MiniMax-H3-Turbo), model table, row "Ref2VA Turbo 4-step v0.1" (the only Ref2VA row) | 544p mixed aspect | 12 / 3 | 4 | - | - |
| same table, rows "FL2VA Turbo 4-step v1.0 768p", "FL2VA Turbo 8-step v1.0 768p" | 1344x768 | 6 / 3 | 4 / 8 | - | - |
| same README, "Note on shift" | - | NFE 4, video 12, audio 3: video sigma 1, 0.9730, 0.9231, 0.8000, 0 | 4 | - | - |
| DIFFUSERS_SETUP_AND_INFERENCE.md, Ref2VA 4 NFE example (v0.1 file) | - | no flag (defaults 12 / 3) | `--inference-steps 4` | - | - |
| same file, 768p example (FL2VA only) | 1.0 megapixel 16:9 | `--video-shift 6` | 4 | - | `--lora-alpha 128` |
| inference_minimax_h3.py lines 76-77, 1017-1018 | - | DEFAULT_VIDEO_SHIFT 12.0, DEFAULT_AUDIO_SHIFT 3.0 | - | - | - |
| ComfyUI workflow video_minimax_h3_ref2v_lightx2v_turbo.json (v0.1 adapter) | 1344x768 x 124, resize "match" | MiniMaxH3SigmaShift 12 / 3 | BasicScheduler simple, 4 | euler | 1 |
| HF card lightx2v/Minimax-h3-Turbo README (current, repo sha ff0edf44b7a9, and four older versions) | - | none | - | - | - |

- No card or repo source names our file (`minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16`; HF commit 30f485ed of
  2026-10-20 added it without a card row) and none gives a reference-adapter shift other than 12 / 3.
- Video shift 6 (audio 3) is the stated value of the FL2VA 768p files only.
- Our request: video 12.0, audio 3.0, 4 forwards (sigmas 1, 0.97297, 0.92308, 0.8, 0), Euler, strength 1.0: equal
  to the only Ref2VA row and to the Ref2VA ComfyUI workflow (which runs at 1344x768).
- Task 1257's "shift 6 is the card's value for 768p" holds for the FL2VA 768p files, not for the reference file.

Where our code sets it (ltx-rt 51a4e808fa4c, models/tt_dit/pipelines/minimax_h3/):
- `pipeline_minimax_h3.py:212-213` VIDEO_SHIFT = 12.0, AUDIO_SHIFT = 3.0 (the checkpoint's).
- `weights_minimax_h3.py:157-158` env keys MINIMAX_H3_VIDEO_SHIFT / MINIMAX_H3_AUDIO_SHIFT; `:160-169`
  ADAPTER_VIDEO_SHIFTS lists 6.0 for the fl2v 768p files only ("Every file not listed runs at the checkpoint's, its
  ref2v 4-step 768p file ... among them"); `:187-218` resolve_adapter_settings: argument, then env, then the
  adapter's entry, then the checkpoint's.
- `pipeline_minimax_h3_turbo.py:113-164` create_pipeline takes video_shift / audio_shift; `:318-330` the schedulers
  are built per request from `self.video_shift`.
- So the shift is a load-time setting (kwarg or env when the pipeline is made), not a field of a request.

## Decisions
- Arm S runs at video shift 6.0 / audio 3.0: the 768p value of the FL2VA siblings. No source gives it for the
  reference file; the hand-off says so under C and X.
- Tree for S, H and the twin: /home/smarton/fasth3/data/t1227/tree-51a4e808fa4c (job 477's). ltx-rt's tip
  68ead95632ea is one commit ahead and touches only the two-pass latent upscaler; staying on 51a4e808fa4c keeps
  S a one-change pair against job 477.
- Twin: the two 'set like main' lists differ in one item. Job 422's line (t1200/runo1200.sh, arm lm) has
  MINIMAX_H3_DYNAMIC_LENGTH=1 because main ran dynamic on that t2va request; main's job 514 ran
  dynamic_length=False, bucket_denoise=False (exact 52206 rows) by kwargs. The twin matches job 514: kwargs
  bucket_denoise=False, trace_audio=False, dit_fsdp=None, MINIMAX_H3_DYNAMIC_LENGTH unset, and the switches both
  lists share: AGMM balanced, the three matmul fidelities hifi2, H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0,
  MINIMAX_H3_STEP_CACHE=0, MINIMAX_H3_ADALN_PRECOMPUTE=0, H3_VAE_ENCODER_BF16=1.

## Step 2: rule (done, 14:47)
RULE.txt written and committed before any clip of this task exists.

## Jobs
(none yet)

## Next step
Build the t1275 copies (submit script with the 1253 line rule, driver, run script, chain), CPU checks, submit job A.
