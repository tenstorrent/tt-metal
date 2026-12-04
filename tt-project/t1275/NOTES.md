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
- Tree for S, H and the twin: commit 51a4e808fa4c (job 477's), this task's own copy
  /home/smarton/fasth3/data/t1275/tree-51a4e808fa4c. ltx-rt's tip 68ead95632ea is one commit ahead and touches
  only the two-pass latent upscaler; staying on 51a4e808fa4c keeps S a one-change pair against job 477.
- Twin: the two 'set like main' lists differ in one item. Job 422's line (t1200/runo1200.sh, arm lm) has
  MINIMAX_H3_DYNAMIC_LENGTH=1 because main ran dynamic on that t2va request; main's job 514 ran
  dynamic_length=False, bucket_denoise=False (exact 52206 rows) by kwargs. The twin matches job 514: kwargs
  bucket_denoise=False, trace_audio=False, dit_fsdp=None, MINIMAX_H3_DYNAMIC_LENGTH unset, and the switches both
  lists share: AGMM balanced, the three matmul fidelities hifi2, H3_SOL_ATTN=0, MINIMAX_H3_LOWRES_STEPS=0,
  MINIMAX_H3_STEP_CACHE=0, MINIMAX_H3_ADALN_PRECOMPUTE=0, H3_VAE_ENCODER_BF16=1.

## Step 2: rule (done, 14:47)
RULE.txt written and committed before any clip of this task exists.

## Coordinator update of 14:51 PST (wins over the spec where it differs; acked 14:53)
- (a) Jobs 477 and 514 both ran shifts 12 / 3: that is 'our shift'. Line S says what the card names for 1344x768
  and where (the Ref2VA ComfyUI workflow, 1344x768 x 124: 12 / 3; the README's FL2VA 768p rows: 6 / 3).
- (b) Job 514 ran main with dynamic length off (kwarg bucket_denoise=False), not main's default. Job B's load line
  equals job 514's own environment in each key that is not a 'set like main' switch, dynamic length included;
  line T names each key that differs.
- (c) Job C, third and last, only if A and B leave box-minutes inside 30: tt-metal main at its own default load
  line (default dynamic length + FSDP), request and start noise of job 514; five-frame luma beside 514's, PSNR-Y.
  Else 'main at its default: not run'. Line M:.
- (d) X: says which prebuilt weight leaf each job loaded (477 and 514 loaded the same-named leaf).
- cells: card-shift-768p, half-size-158, set-like-main-twin, main-default.
- Obligation o413 (owed to the user): `ttp obligation progress o413 "<evidence>"` at least every 2 h (first 14:55
  with commit ec3401033d06); `ttp obligation receipt o413 "<evidence>"` once the deliverable exists and is checked.

## Job 514's record (main ef845e9eb28a; /home/smarton/fasth3/data/t1257/out/main-fp-d/setup.jsonl)
- switches set: only MINIMAX_H3_MODEL_PATH=/home/smarton/models/minimax-h3 and
  TT_DIT_CACHE_DIR=/home/smarton/fasth3/data/t1257/dit_cache-main. No LTX_TRACED, no
  MINIMAX_H3_WARMUP_SKIP_DECODE_WARM, no MINIMAX_H3_DYNAMIC_LENGTH.
- attrs: task ref2va, video_shift 12.0, audio_shift 3.0, coresident True, vae_residency_mode keep, trace_denoise
  False, bucket_denoise False, dynamic_length False, encoder_dynamic_length False, agmm_mode AgmmMode.BALANCED,
  trace_audio False, vae_output_type yuv420, dit_fsdp False, max_sequence_length 326656, transformer_subfolder
  transformer_ref, lora_strength 1.0, bucket_ladder 24064 ... 326656 (17 rungs).
- kwargs (t1257/drive_main1257.py:128-140): dit_fsdp=None, bucket_denoise=False, trace_audio=False, warmup=False.
- leaf: transformer_ref_resident_adaln_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0/
  TP4_0_SP8_1_mesh4x8_bf16 (from_leaf True); text encoder text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP.
- result: frames sha256 971f5508ef7c..., latent sha256 4b2db9d5a670d87f, latent 49392 x 96.
- Job 477 (ours): same-named transformer leaf (cache read, 53.9 s), dynamic_length False (MINIMAX_H3_DYNAMIC_LENGTH=0,
  bucketed to rung 55296), trace_denoise False, adaln_curve False, step_cache_serves True, preset lightx2v-ref,
  pattern dddd, VAE encoder float32, load 98.1 s, latent sha256 c2362982bc53f8e5.

## Finding: the shift is read per request on this tree (no reload needed)
- `pipeline_minimax_h3_turbo.py:313-332` builds `MiniMaxH3Scheduler(shift=self.video_shift)` on each request.
- The one load-time use, `MiniMaxH3HyperFlow.from_adapter_metadata` (hyperflow_minimax_h3.py:55-68), returns None
  for an adapter without the HyperFlow marker; the LightX2V file has none (job 477's sigmas are the plain grid).
- So arm S = the pipeline loaded at 12 / 3 (job 477's load line), `pipeline.video_shift = 6.0` for that one request,
  put back after. Proof per clip: the recorded video sigmas (shift 6: 1, 0.94737, 0.85714, 0.66667, 0).
- AdaLN rows: 2 schedules x 4 forwards x 12 = 96, under 128: both fit one process.

## Decision: job B's VAE encoder leaf
H3_VAE_ENCODER_BF16=1 asks for leaf dir vae_encoder_t1_h256_w256_taps1_pxnorm_bfloat16_cin40278e44 with a
hash-suffixed sub-leaf on this tree; t1227's cache has only the float32 one, and the bf16 one in task 1200's cache
belongs to a variant task (not used). Job B converts this small encoder into t1275's own cache (the driver's
cache-hit guard covers only transformer* folders).

## Plan
- Own dirs under /home/smarton/fasth3/data/t1275: tree-51a4e808fa4c (own copy: the driver is copied into it),
  dit_cache/minimax-h3 (links to t1227's leaves; new leaves land in ours), jit (reflink copy), tmp, out/<label>.
- Job A, label lxa: job 477's load line, plan s6-d (1344x768 x 158, video 6.0) then hp-d (896x512 x 158, 12.0).
- Job B, label twin: plan fp-d, T1275_MAIN=1, job 514's environment + the set-like-main switches.
- Job C: main at its default, if it can fit one 600 s job and box-minutes remain.

## Data copies (15:00)
/home/smarton/fasth3/data/t1275 (ledger #7235 on blx04, undo `rm -rf /home/smarton/fasth3/data/t1275`, ends
2026-12-09 14:46 PST): tree-51a4e808fa4c, dit_cache (own minimax-h3 folder; the transformer leaf is a real folder
of 534 links), jit, tree-main-ef845e9eb28a, dit_cache-main, jit-main, frames, cases.json, tmp, out. Reflink copies or
links of task 1227's and 1257's; nothing is written into theirs.

## Findings for job C (main at its default), from main's tree ef845e9eb28a
- Main's Blackhole 4x8 preset: dynamic_length True, encoder_dynamic_length True, bucket_denoise True, trace_audio
  True. Its dynamic default yields when the caller pins trace_denoise, bucket_denoise or bucket_ladder: job 514
  passed bucket_denoise=False, so it ran eager, exact 52206 rows, non-dynamic, non-FSDP.
- With dynamic length on and task ref2va, `_resolve_dit_fsdp` (pipeline_minimax_h3.py:284-295) gives FSDP, and the
  weight mode (:1645) is `resident_adaln_fsdp_...`: subfolder
  transformer_ref_resident_adaln_fsdp_minimax_h3_ref2v_turbo_4step_v1.0_768p_bf16_e470d3043fb3_x1.0.
  That LightX2V leaf exists nowhere on this box (serving's cache has only HyperFlow's FSDP leaf).
- `cache.load_model` (utils/cache.py:61-155): no complete leaf -> converts from the safetensors in memory; it writes
  the leaf only `if create_cache`. Job C's load hook passes create_cache=False for the transformer: converted in
  memory, nothing written.
- The text encoder is always built with is_fsdp=True (:947-956, :1925-1930): the same leaf
  text_encoder/TP4_0_SP8_1_mesh4x8_bf16_FSDP with or without dynamic length.
- Time: converting a transformer leaf took 214 s (task 1197), 325 s (1108), 351 s (1160, in memory), 280-446 s
  (1109). Job 514 with a prebuilt leaf took about 187 s in all. So job C may not fit 600 s; if it is cut, line M
  says 'started, not finished inside 600 s' with the log's last lines. No fourth job.
- Job C's driver keeps job 514's kwargs except bucket_denoise=False: warmup=False and trace_audio=False stay (the
  audio decode does not touch video pixels); said under X.

## Other findings
- The step cache is off for the adapter's ref2va pipeline unless MINIMAX_H3_STEP_CACHE is set, so S then H in one
  process carry nothing over.
- ltx-rt 51a4e808fa4c names the leaf the same way (`_dit_weight_mode`, pipeline_minimax_h3.py:2027,
  pipeline_minimax_h3_turbo.py:187) and resolves FSDP the same way (:354-368): with job 514's kwargs the twin asks
  for the existing non-FSDP leaf.

## Static windows for rule 3 (picked 15:20 on job 477's clip, before any clip of this task exists)
windows1275.py on /home/smarton/fasth3/data/t1227/out/lxd/lxd-fp-d-s44.yuv (sha256 abf31e4a2b4f...), lossless luma:
96x96 windows on a 48-pixel grid; among those with texture (spatial std, five frames) at or above the median
26.55, the two with the lowest mean absolute change between neighbouring frames, centres 300 pixels or more apart.
- window A: x 432, y 48, 96x96: change 0.721 a frame, texture 45.5
- window B: x 48, y 96, 96x96: change 0.752 a frame, texture 27.2
- whole frame: 2.91 a frame. File: windows.json. The rule's measure runs on the crf 17 exports of both clips.

## Plan: one chain, three jobs at most
chain1275.sh: job A -> rows1275 (five-frame luma of A's clips from crf 17 exports, appended here and committed)
-> job B -> job C only if A + B leave room inside 30 box-minutes. Each job once; the chain stops at the first job
that ends non-zero.

## Scripts (built 15:10-15:50 PST, all in tt-project/t1275; CPU checks passed)
- make1275.py writes the two drivers as scripted copies (each change by its exact text and count):
  drive_t1275.py (from t1227/drive_t1227.py, job 477's driver; test_t1275) and drive_mainc1275.py (from
  t1257/drive_main1257.py, job 514's driver; test_t1275c).
- run1275.sh <ltx-rt commit> lxa|twin <budget>|check <tokens>: job A (label lxa, tokens s6-d,hp-d: job 477's load
  line, MINIMAX_H3_DYNAMIC_LENGTH=0 LTX_TRACED=1 H3_SOL_ATTN=1 MINIMAX_H3_LOWRES_STEPS=0) and job B (label twin, token
  fp-d: the nine 'set like main' switches of t1257/NOTES.md lines 24-26 and T1275_MAIN=1, which builds the pipeline
  with job 514's kwargs bucket_denoise=False, trace_audio=False, dit_fsdp=None). check ok and collect ok for both.
- runc1275.sh <main commit> <budget>|check: job C, main ef845e9eb28a with no bucket_denoise kwarg (the preset's
  dynamic length, FSDP). Its transformer leaf (resident_adaln_fsdp) is on no disk: converted in memory with
  create_cache=False, nothing written. May not fit 600 s: one try, no resume. check ok, collect ok.
- Arm S: the pipeline is loaded at 12/3 and pipeline.video_shift = 6.0 is set for that one request (put back after);
  the proof is the clip record's video_sigmas (shift 6: 1.0, 0.94737, 0.85714, 0.66667, 0.0).
- cases.json points at t1275's own copies of the pictures (sha256 equal to the originals); ex4h = ex4 at 896x512.
- rows1275.py / rowsA1275.sh: crf 17 export, five-frame luma, clip mean, rule 2; tested on job 477's clip: 75.7/
  80.4/79.1/79.2/79.1, clip mean 79.2 (equal to task 1257's table). rowsA1275.sh appends '## Job A rows' to this file.
- blx04-submit.sh: this task's copy with the task-1253 line rule (refuses with 75 while a 1253 job is queued or
  running; the chain asks again each minute). device-lint passes on the three commands (rc 0, 15:42 PST).
- chain1275.sh: A1 -> rows into this file -> B1 -> C1. A or B a second time only when cut (exit 7 or preempted) with
  a clip missing; a failed job is not repeated, the chain then stops before C. Cap 3 started jobs (chain1275.ran)
  and 1800 box seconds (out/boxtime.txt, 600 for a job without a line). State chain1275.state, results
  chain1275.results, log chain1275.log, end marker chain1275.done (its content: 0 = all clean).
- Gates at 15:42 PST: fasth3-box-health blx04 rc 0 (broker up, device not held); ttp occupancy blx04 --step test:
  no live stream; change list: nothing of another owner blocks a broker job; broker: job 528 (task 1253) running,
  529 (task 1253) queued, 531 (Quad), 532 (sulphur) queued: our job A is submitted only after 528 and 529 ended.

## Jobs
(the chain writes each job to chain1275.results; job A's rows are appended at the end of this file)

## Next step
At the wake (chain1275.done exists): read chain1275.results, each job's record (out/lxa/*.json, out/twin/*.json,
out/mainc-fp-d/*), '## Job A rows' below; run post1275.sh if the chain did not (step 5 reads, twin against job 514,
job C against job 514, TABLE.txt, the page under /home/smarton/fasth3/private/lx-ref-dark/shift/); look at the
crops, pairs and difference videos; verdicts by RULE.txt; step 6 estimate; hand-off lines C/S/H/T/M/E/J/P/X;
ttp obligation receipt o413. If a clip is missing: read the job's last 20 log lines and first error line first.

## State at 15:55 PST (appended; the chain is running)
- Chain launched 15:43 PST: `ttp detach chain1275 --idle-ok "waits on the blx04 broker"`, pid 377609. Its own log:
  tt-project/t1275/chain1275.log; results: chain1275.results; state: chain1275.state; end marker: chain1275.done.
  Detach log and rc: tt-project/state/runs/4636/chain1275.{log,rc}. Wait probe:
  `/home/smarton/fasth3/tt-metal/tt-project/harness/bin/ttp detach --check /home/smarton/fasth3/tt-metal/tt-project/state/runs/4636/chain1275.rc`
  A1 is refused by the line rule while task 1253's jobs are queued or running (asks again each minute): as designed.
- post1275.py + post1275.sh written and dry-run (44 s through fasth3-cpu, existing base-model clips standing in, into
  /home/smarton/fasth3/data/t1275/tmp/dry: table, rows.json, page, crops, step and pair videos all made). The chain
  runs post1275.sh at its end. It reads the clips that exist; a missing clip is 'no clip', not an error.
  Eye read: after looking at crop-detail.png, crop-static.png, S-with-step.mp4, ours-with-step.mp4, pair-S-ours.mp4
  write tt-project/t1275/look.json {"crops_no_loss": true|false, "no_flashing": true|false, "notes": "..."} and rerun
  `tt-project/harness/bin/fasth3-cpu bash tt-project/t1275/post1275.sh`: rule 3's rows then carry the verdict.
  Page: /home/smarton/fasth3/private/lx-ref-dark/shift/{index.html,TABLE.txt,rows.json}.
- rowsA1275.sh now also sends `ttp progress report --key jobA result` (obligation o413 stays on time).
- Step 6 estimate (not started, as ordered). Source: /home/smarton/fasth3/data/t1227/ref/ex4-plain-s44/progress.jsonl
  and record.json: the authors' code at 448x256 x 124 frames on 4 threads took 1214.5, 1144.7, 1633.9 and 1154.0 s
  for its 4 forwards (mean 1287 s), 220.6 s for the text encode, 5879 s for the whole call (103.5 min with the load).
  Rows there: video 37 x 8 x 14 = 4144, pictures 2 x 112, audio 414: 4782. At 896x512 x 158: video 49 x 16 x 28 =
  21952 (job 477's 1344x768 x 158 latent is 49392 = 49 x 1008 rows), pictures 2 x 448, other 798 (job 477's
  52206 - 49392 - 2016): 23646 rows, 4.94 times as many. A forward then takes between 4.94 x 1287 s = 1.8 h (cost
  linear in rows) and 4.94^2 x 1287 s = 8.7 h (self-attention's square law): 4 forwards 7 to 35 h; VAE and export
  about 730 s x 4 x 158/124 = 1 h; text 4 min. E: about 8 to 36 hours on 4 threads, most likely 15 to 20 h; memory
  is the second risk (a 23646-row attention map is 2.2 GB per head in float32). Not measured: an estimate.

## Job A rows (rowsA1275.sh, 2026-12-03 16:29 PST)

Measure of RULE.txt (crf 17 export decoded back). Beside them: our shift (job 477) 75.7/80.4/79.1/79.2/79.1, clip mean 79.2; the pictures 125.05; 448x256 gives 113-116.
- arm S (lxa-s6-d-s44, blx04 job 533, 1344x768 x 158): luma at frames 0/40/79/120/157 78.9/79.8/78.7/79.1/79.1, mean of the five 79.1, clip mean 79.0, lowest 77.2 at frame 6; rule 2: low; video sigmas [1.0, 0.94737, 0.85714, 0.66667, 0.0], audio sigmas [1.0, 0.9, 0.75, 0.5, 0.0]; start noise equal to job 477's; forwards 4 (dddd); driver warnings: none
- arm H (lxa-hp-d-s44, blx04 job 533, 896x512 x 158): luma at frames 0/40/79/120/157 115.5/119.6/119.3/119.3/120.3, mean of the five 118.8, clip mean 119.0, lowest 115.5 at frame 0; rule 2: holds the level; video sigmas [1.0, 0.97297, 0.92308, 0.8, 0.0], audio sigmas [1.0, 0.9, 0.75, 0.5, 0.0]; start noise not job 477's; forwards 4 (dddd); driver warnings: none

## Results (written 18:20 PST 12-03; the task is at its hand-off, nothing runs)
Jobs, all through blx04's broker, --preemptable, 600 s, each after the line ahead of it: 533 (arms S and H, 147 s,
ended 16:29 PST), 540 (twin, 163 s, ended 17:18 PST), 549 (main at its default, 420 s, ended 17:37 PST). 3 jobs,
730 box seconds = 12.2 box-minutes of 30. No further job is allowed (stop condition).
Table and page: /home/smarton/fasth3/private/lx-ref-dark/shift/TABLE.txt (31 lines), index.html, rows.json.
- S (video shift 6.0 / audio 3.0, same request and start noise as job 477): five-frame mean 79.1 against ours 78.7
  (pictures 125.05): low. Detail and flicker not worse (numbers and the look, look.json). Not a proposal (rule 4).
- H (896x512 x 158, shifts 12 / 3, its own start noise): 118.8: holds the level.
- Rule 6: S low, H holds: the low level is tied to full size, not to the shift.
- Twin (ltx-rt 51a4e808fa4c set like main, job 514's request and start noise): not bit-identical; PSNR(Y) 20.9 dB,
  PCC 0.839; level the same from frame 40 on (gaps 0.3-1.2), frame 0 is 87.8 against 76.6 (gap 11.2: 'differs' by
  rule 1); its level falls to about 80 by frame 4-8 (largest level step 3.2 at frame 4). Not equal.
  The table's one differing key, agmm_mode None against AgmmMode.BALANCED, is how ltx-rt records it only:
  pipeline_minimax_h3.py:995-996 keeps None and agmm_config.py:100-113 resolves MINIMAX_H3_AGMM_MODE=balanced per
  block, so the blocks ran balanced as on main. No recorded key explains the pixel difference.
- look1275.py (gray decode of the exports, one measure for the three pairs): twin against ltx-rt's own clip (job
  477) 21.04 dB / PCC 0.879; twin against main 19.58 dB / 0.839; ltx-rt as tested against main 22.3 dB / 0.913.
  The twin is no nearer main than ltx-rt as tested is. Where it departs was not localized (no job left).
- Job C (main ef845e9eb28a at its own default: dynamic length on, FSDP on, transformer converted in memory):
  five-frame mean 80.9, clip mean 81.5: low; against job 514: same level (gaps 1.0-1.4), 22.0 dB, PCC 0.877.
- Weight leaf: jobs 477, 514, 533 and 540 loaded the same prebuilt transformer leaf: this task's cache and main's
  cache (t1257/dit_cache-main) are folders of links to the same 534 tensor files (same inodes; only the empty
  cache_dict.json marker is a separate, equal file). Job 549 loaded no prebuilt leaf.
- Eye read: look.json (a model's read of crops, sheets and stills; the videos were not played; no person looked).
- Chore of the 15:27 PST digest: done at 18:10 PST, both commands exit 0 (the reply was already in Quad's inbox).
- Full-size CPU reference (not asked, for the follow-up only): 1344x768 x 158 is about 53,200 rows against 4,782
  at 448x256 x 124 (11.1x): 4 forwards 16 h (linear) to 176 h (quadratic) on 4 threads, 11 GB a head attention map.

## Correction from task 1288 (2026-12-03 19:24 PST)

The line above 'so the blocks ran balanced as on main. No recorded key explains the pixel difference' is wrong for
this request. On ltx-rt MINIMAX_H3_AGMM_MODE=balanced takes bucketed AGMM pins for ff1 and to_qkv with fp32 dest
accumulation off even with dynamic length off (agmm_config.py:141-155, :254-257; the twin's record has
applied.agmm_pins True); main takes no pins with dynamic length off (attention_minimax_h3.py:250,
transformer_block_minimax_h3.py:170) and has no balanced pins for Blackhole. Task 1288's stage compare found the
twin and main bit-equal up to forward 1 and parted after it (relative L2 0.01083). Details: tt-project/t1288/STW.txt.
