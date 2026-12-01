# t1073: model-call inputs on the hedgehog clip, varied against never varied

Clip: case 4 (s4 wording, 1276 chars, equal to Chili's slo-ex4 prompt), seeds 42 and 43, 10 s, 243 frames, 1344x768,
text to video. Code lines are from ltx-rt 044720054576 (the tree of job 743) unless named. Records only, CPU only.
"unverified" = not found in a record I read. "judgement" = my opinion, not a measure.

## Cost basis (device box-minutes)
- A job: blx04 broker, 600 s, preemptable, one model load (t1048/NOTES.md:12). Model load 59.5 s
  (data/t1062/out/044720054576-turbo-ra/setup.jsonl `load_s`); first clip with warm-up 44.1 s (results.jsonl).
- Job 743 (t1062): 15:42-15:48, 6 clips at exact math, about 30 s a clip: about 6 box-min (t1062/NOTES.md:8, RECIPE.txt:38).
- Job 710 (t1059): 255 s, 6 clips at served math (t1059/NOTES.md:28). Job 709 (t1048): 10 min, 30 low-res clips;
  job 711: 9 min, 20 clips; job 718: 8 min, 7 clips of 8-24 forwards (t1048/NOTES.md:220-221, 251).
- Clip at 8 forwards: 16.3 s served math, 30.3 s exact (row4-forwards/ROW4.txt).
- New weights file: t1060 spent 6 jobs, 1986 s = 33.1 box-min for 2 models x 2 clips, including 2 conversion jobs
  (713: state 188 s + convert 321 s + save 127 s; 727: convert 300 s) (t1060/NOTES.md:13-16, 30-32): about 16 box-min a model.
- Unit costs used below, for one input at seeds 42 and 43 plus the 2 controls:
  A = switch or driver arm exists: 1 job, about 6 box-min. B = needs a code change first (host build, no device),
  then 1 job, about 6-8 box-min. C = new weights file: 2-4 jobs, about 16 box-min. D = CPU torch: 0 jobs,
  about 2 days CPU for a 10 s clip (RECIPE.txt "not run", from task 1029's 76 min a forward).

## 1. Start-noise generator
- Default: CPU `torch.Generator().manual_seed(seed)`, fp32 (pipeline_minimax_h3.py:2516); order keyframe noise (none
  for t2v), video randn (1,24,72,48,84) patchified to [72576,96], then audio [810,32] (:638-678). LCM noise seed+1
  (:2580, scheduler.py:166-185).
- Varied: nothing. Every arm of every task used the same draw per seed (private/fine-noise/noise/*.json:
  s42 video 3fde9827836fc7a0, s43 79fed4900cfd250f; hf and lx draws equal).
- Never varied: CUDA (Philox) generator; noise drawn in another shape or order (audio first, ComfyUI nested-latent
  order, unpatchified layout); separate seeds for video and audio; fp16/bf16 draw.
- Cost: B, about 6-8 box-min (no noise switch in the tree; a noise-from-file input is needed). A CUDA draw needs
  a CUDA box to make the bits (unverified that one is reachable).
- Judgement: explains "same seed, other picture"; unlikely to make the subject larger at both seeds.

## 2. Sampler and sigma list
- Default: Euler, eta 0; 9-point list linspace(1,0,9) through shift 12 video / 3 audio (scheduler.py:27-34, 67-97;
  pipeline :199-201): 1, .9882, .9730, .9524, .9231, .8780, .8000, .6316, 0. LCM by `MINIMAX_H3_SAMPLER` (:4265).
  No low-res stage for Turbo 8 forwards (:681-706).
- Varied: LCM vs Euler (chat msg 1953; t1057 refine-switch; t1062); HyperFlow's list on Turbo (t1062 hfsig,
  recipe-audit); forwards 6/8/12/16/24 (t1048 row4-forwards, lowres-upscale); 4/8/12 and shifts 12, 8, 6, 4, 3 plus
  one hand list (t1030 dense-parity-v1t/shift, LADDER, EXACT: OLD wording, seed 42 only, shimmer only, no fur, size
  or brightness score); low-res + refine and card two-pass (t1030 card-workflow, refine-same-res, t1057).
- Never varied: shift other than 12 on the s4 wording at 8 forwards, seed 43, scored for fur/size/brightness;
  shift on audio (3); `beta`/`karras`-type lists; SDE or ancestral sampling with eta > 0 other than LCM; DPM-type
  solvers.
- Cost: shift as a sigma list: A, about 6 box-min (job 743's driver took a whole list as an arm, `arm_def.sigmas`;
  arbitrary lists unverified). Other solvers: B. Zero-cost look: t1030's shift clips (seed 42, old wording) are on
  disk and were never scored for subject size or brightness.
- Judgement: shift moves work to the high-noise steps that set layout and tone: medium.

## 3. Text encoder and prompt handling
- Default: raw prompt, no chat template, no special tokens, every row text-tagged (:1665-1690); device encoder
  with `attention_mask=None` (~:1840); last of 50 layers (`MINIMAX_H3_TEXT_ENCODER_LAYER`, :67), no final norm, no pad
  tokens (RECIPE.txt:108); BF16 Qwen3-VL (:1851). The token count also sets the RoPE origin of every video and audio
  row (packing.py:307, 316, 327).
- Varied: nothing on the hedgehog. Prompt wording old ex4 vs s4 only (t1030 vs later). Prompt rewriting: off for
  Chili in all 46 records and never on for us: no gap.
- Never varied: chat or system template; padding to a fixed length (moves the RoPE origin too); attention mask;
  other hidden layer or layer mix; final norm on; fp32 encoder; quantised encoder (card: 4/6-bit build).
- Cost: B, about 6-8 box-min; encoder time is small (0.2 s a clip, ROW4.txt; 3.3 s in job 743's warm-up).
- Judgement: text steers layout and subject scale, and padding shifts all positions: highest of the cheap ones.
  RECIPE.txt marks ours equal to ComfyUI; what Chili runs is unverified.

## 4. Guidance
- Default: none; one forward a step, no unconditional branch, no guider (:9-10). ComfyUI card: BasicGuider.
- Varied: nothing.
- Never varied: CFG > 1 with an empty or negative prompt; any negative prompt.
- Cost: B (no guider code), 2 forwards a step: clip about 33 s served / 61 s exact; 1 job, about 8 box-min.
- Judgement: low. Chili's record has no guidance or negative-prompt field; CFG on a distilled model tends to
  raise contrast, not shrink detail.

## 5. Size, frame count, fps
- Default: 1344x768, 243 frames (17n+5), 24 fps (packing.py:38; pipeline :770); temporal RoPE fixed 24 fps x 5/3
  (packing.py:242-251, 315); spatial RoPE sqrt-area normalised (packing.py:232-239). `__call__` defaults
  124 frames / 50 steps (:2397-2410) are overridden by serving (unverified where).
- Varied: render size 896x512, 1024x576, 1056x608 + Lanczos (t1048 lowres-upscale); low-res first passes (t1030,
  t1048 LOWRES defaults); subject size matched on CPU (t1068 size-matched).
- Never varied: aspect or size other than 16:9 1344x768 at full resolution; frame count other than 243; fps or
  temporal RoPE spacing.
- Cost: size/frames: A, about 6 box-min. fps spacing: B.
- Judgement: low. Chili's file is 1344x768, 243 frames at 24 fps (chili-pipeline/CHILI.txt:19, 23); the request
  holds only "768P" and "16:9" (chili-jobs/*.job.json). t1068: size does not close the fur gap.
  Note (judgement): Chili's picture moves about 2x as far a frame (CHILI.txt:27); temporal RoPE spacing is the
  one input here that sets motion speed, and it was never varied.

## 6. Model file
- Default: served Turbo + Mystic 0.25 (v1tm025.safetensors, mystic-build); bug-hunt control Turbo v1t
  (`H3_TRANSFORMER_FILE`, :801; job 743 setup.jsonl).
- Varied: Turbo; Mystic 0.25, 0.20, 0.15 (t1049); HyperFlow 8 and LightX2V 4 on ltx-rt (t1059 row1-ltx-rt) and
  main (t1060 row2-main); Turbo on main vs ltx-rt (t1060).
- Never varied: base MiniMax-H3 (no distillation) on the hedgehog (not found in records read; unverified that no
  older task ran it); Mystic above 0.25; other 10Eros-Max builds (quantised card build); HyperFlow under
  10Eros-Max's list (RECIPE.txt:67).
- Cost: base H3 at 50 steps: weights under `MINIMAX_H3_MODEL_PATH` (job 743 switches), clip about 89 s served:
  1 job, about 8 box-min if no conversion is needed (unverified), else C, about 16. Mystic > 0.25: CPU merge
  (t1049 did it) + A, about 6. Quantised build: C plus a converter for it (none, unverified).
- Judgement: medium-high for subject size; Chili's model file is not readable (CHILI.txt). HyperFlow and LightX2V
  only went halfway on fur (ROW1.txt).

## 7. Anything else
- VAE: chunks of 7 latents, 5-frame cross-fade, 256 px tiles, overlap 64 (`H3_VAE_TILE_OVERLAP`, :1174), decoder
  fidelity varied served vs HiFi4. Never varied: tile overlap, no tiling, fp32 decode, int8 VAE. Cost A
  (overlap) or B. Judgement: low; a decoder cannot resize the subject.
- RoPE frequencies: varied (t1062 ropefile, same). Positions: equal to ComfyUI (RECIPE.txt:99), never varied.
- DiT precision: BF16 latent, patch projections, heads, final modulation (ComfyUI fp32), no switch (RECIPE.txt:103).
  Never varied on the hedgehog; t1029 parity is seed 6 alley, 4 s only. Cost B or D. Judgement: low.
- `MINIMAX_H3_FOLD_NORM_WEIGHT`: ours only, never varied. Cost A (unverified that it can be turned off). Judgement: low.
- Audio branch: audio noise, audio shift 3, audio t factor 8 (`MINIMAX_H3_AUDIO_T_FACTOR`, :204-205), never varied.
  Cost A (t factor) or B. Judgement: low.
- Latent mean/std: equal to ComfyUI (RECIPE.txt:111), never varied; no reason to.
- Device math served vs exact and Sol vs dense: varied (t1048 slow-camera-switches, row4, t1059, t1062).
- Export: unsharp and grain varied (t1048 websol.txt); Chili's file chain cleared (t1064).

## Ranked never-varied inputs (judgement on rank; costs from the basis above)
| # | Input | Kind | Jobs | Box-min | Why this rank (judgement) |
|---|-------|------|------|---------|---------------------------|
| 1 | Text handling: template, fixed-length padding (moves RoPE origin), mask, layer | B | 1 | 6-8 | steers layout and scale; cheap |
| 2 | Shift on s4 wording, 8 forwards, both seeds, scored for size/brightness | A | 1 | 6 | sets layout and tone; t1030 clips: 0-job look |
| 3 | Base MiniMax-H3 (and Mystic > 0.25) | C / A | 1-4 | 6-16 | Chili's file unknown; different picture likely |
| 4 | Temporal RoPE / fps spacing | B | 1 | 6-8 | only input tied to Chili's 2x motion |
| 5 | Start-noise generator, order, layout | B | 1 | 6-8 | other picture per seed, not a size bias |
| 6 | CFG > 1 / negative prompt | B | 1 | 8 | Chili has no such field |
| 7 | DiT precision fp32 (heads, latent, modulation) | B / D | 1 / 0 | 6-8 / 2 CPU days | t1029 parity says small |
| 8 | VAE tile overlap, no tiling, fp32, int8 | A / B | 1 | 6 | cannot resize a subject |
| 9 | Audio branch (noise, shift, t factor) | A / B | 1 | 6 | weak link to picture |
| 10 | Other solvers (SDE, DPM) | B | 1 | 6-8 | LCM already tried, same |
| 11 | Size/aspect/frames other than 1344x768x243 | A | 1 | 6 | Chili equals ours |
Several B items fit in one job together: 2 clips an input at about 30 s exact (16 s served) after a 60 s load,
so 4-6 inputs a 600 s job.
