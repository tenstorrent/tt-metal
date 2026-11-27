# t853: H3 Sol and low-res clips are quieter than dense (o152, o157)

27 Nov 2026 (PST). CPU only; no device job, no Slurm job. Nothing pushed (notes and measurement only).

## What changed mid-task (user msg #1202, 10:00 PST)

The first question became: does sulphur's served export level the cells? Only if not, the cause. Answer: it does not
(below), so the cause analysis that was already done is reported too.

## Result 1: after sulphur's served export the arms are still quieter

Export used: sulphur `ltx-server` main at c747f36fd944, `ltx_server/audio_limit.py` (last changed by e1c59b2b; sha256
6f9a2f1a...7251), read with `git show` and copied to `/home/smarton/fasth3/data/t853/sulphur_export/audio_limit.py`;
nothing was written in sulphur's tree. Called as `ltx_server/h3.py` `_pcm` calls it (h3.py:703-719): `lift()` to the
model's level (10Eros-Max V1 -15 dB, h3.py:135; other H3 modes -18 dB, h3.py:147) by at most +15 dB
(`LIFT_MAX_DB`), `limit()` at -2 dBFS, clip, s16le, AAC 192k stereo (h3.py:616). Measured on the decoded AAC.

All 49 clips (dense and arm) need more than +15 dB to reach the level (+15.5 to +38.0 dB), so the lift is at its
bound on 49 of 49: every clip gets exactly +15 dB and the gap stays. The limiter turned down 12 of 49 (dense peaks
mostly), which is the only reason the 10Eros-Max gap shrinks by about 0.5 LU. After export: -16.2 to -38.3 LUFS,
highest true peak -1.5 dBTP, 0 clipped samples.

Rule (the coordinator's): level with dense = integrated loudness within 1 LU of dense, and neither loudness range
(LRA) nor crest factor below dense by more than the dense seed-to-seed spread after export (10Eros-Max: LRA 2.2 LU,
crest 2.4 dB; HyperFlow: LRA 2.6 LU, crest 1.7 dB).

| arm | cells | raw gap (LU) | gap after export (LU) | level | louder | still quieter | of those also lose dynamics | lose dynamics only | lift needed, dense / arm (dB) | gap with no lift bound (LU, arithmetic) |
|---|---|---|---|---|---|---|---|---|---|---|
| 10Eros-Max card13 | 8 | -3.7 | -3.2 | 0 | 0 | 8 | 2 | 0 | 23.4 / 26.7 | -0.4 |
| 10Eros-Max c@1.97 | 8 | -4.1 | -3.6 | 0 | 0 | 8 | 0 | 0 | 23.4 / 27.3 | -0.2 |
| HyperFlow hf | 8 | -1.1 | -1.1 | 3 | 1 | 3 | 2 | 1 | 21.9 / 22.6 | -0.5 |
| HyperFlow d2 | 4 | -3.2 | -3.2 | 0 | 0 | 4 | 0 | 0 | 22.6 / 25.5 | -0.3 |
| low-res first forwards | 3 | -3.5 | -3.4 | 0 | 0 | 3 | 2 | 0 | 33.1 / 35.7 | -1.0 |

Per cell after export (dense or default / arm):

| pair | raw gap | gap after export | LRA (LU) | crest (dB) | 99th-10th range (dB) | verdict |
|---|---|---|---|---|---|---|
| eros 6 s text s0 card13 | -4.0 | -2.9 | 1.1 / 0.8 | 23.2 / 23.0 | 13.2 / 11.2 | still quieter |
| eros 6 s text s0 c@1.97 | -4.6 | -3.4 | 1.1 / 1.1 | 23.2 / 23.1 | 13.2 / 11.6 | still quieter |
| eros 6 s text s1 card13 | -7.5 | -7.4 | 2.7 / 1.6 | 19.0 / 17.6 | 20.7 / 7.1 | still quieter |
| eros 6 s text s1 c@1.97 | -2.9 | -2.9 | 2.7 / 2.0 | 19.0 / 19.7 | 20.7 / 15.9 | still quieter |
| eros 6 s image s0 card13 | -3.8 | -3.9 | 3.6 / 2.2 | 23.8 / 20.4 | 14.6 / 10.6 | still quieter and loses dynamics |
| eros 6 s image s0 c@1.97 | -4.1 | -4.1 | 3.6 / 3.5 | 23.8 / 24.2 | 14.6 / 13.2 | still quieter |
| eros 6 s image s1 card13 | -2.5 | -1.9 | 0.7 / 0.7 | 20.2 / 21.7 | 17.8 / 17.2 | still quieter |
| eros 6 s image s1 c@1.97 | -6.1 | -5.3 | 0.7 / 0.8 | 20.2 / 25.4 | 17.8 / 15.3 | still quieter |
| eros 10 s text s0 card13 | -4.5 | -3.1 | 2.7 / 2.4 | 22.0 / 24.2 | 14.1 / 9.8 | still quieter |
| eros 10 s text s0 c@1.97 | -4.4 | -2.9 | 2.7 / 2.9 | 22.0 / 24.4 | 14.1 / 11.6 | still quieter |
| eros 10 s text s1 card13 | -1.9 | -1.8 | 1.6 / 1.3 | 20.8 / 16.9 | 8.7 / 7.8 | still quieter and loses dynamics |
| eros 10 s text s1 c@1.97 | -2.3 | -2.2 | 1.6 / 1.5 | 20.8 / 19.8 | 8.7 / 8.9 | still quieter |
| eros 10 s image s0 card13 | -2.7 | -2.3 | 4.5 / 2.8 | 20.1 / 22.4 | 11.6 / 9.4 | still quieter |
| eros 10 s image s0 c@1.97 | -4.3 | -3.9 | 4.5 / 2.8 | 20.1 / 21.5 | 11.6 / 8.5 | still quieter |
| eros 10 s image s1 card13 | -2.9 | -2.6 | 1.2 / 1.5 | 20.6 / 23.4 | 13.3 / 12.4 | still quieter |
| eros 10 s image s1 c@1.97 | -4.4 | -4.0 | 1.2 / 1.5 | 20.6 / 23.9 | 13.3 / 12.3 | still quieter |
| hyperflow 6 s text s0 hf | +0.1 | +0.0 | 1.5 / 0.7 | 15.5 / 14.1 | 10.6 / 5.1 | level |
| hyperflow 6 s text s0 d2 | -4.6 | -4.6 | 1.5 / 1.4 | 15.5 / 16.6 | 10.6 / 13.6 | still quieter |
| hyperflow 6 s text s1 hf | +1.9 | +1.9 | 0.9 / 1.1 | 15.2 / 14.6 | 8.0 / 6.8 | louder |
| hyperflow 6 s text s1 d2 | -1.4 | -1.4 | 0.9 / 3.3 | 15.2 / 19.7 | 8.0 / 13.0 | still quieter |
| hyperflow 6 s image s0 hf | -1.8 | -1.8 | 3.2 / 1.9 | 16.3 / 13.9 | 11.7 / 7.4 | still quieter and loses dynamics |
| hyperflow 6 s image s0 d2 | -3.9 | -3.9 | 3.2 / 1.8 | 16.3 / 14.7 | 11.7 / 7.3 | still quieter |
| hyperflow 6 s image s1 hf | -7.9 | -7.8 | 3.7 / 3.2 | 15.8 / 19.0 | 11.8 / 12.0 | still quieter |
| hyperflow 6 s image s1 d2 | -2.8 | -2.8 | 3.7 / 8.5 | 15.8 / 18.0 | 11.8 / 16.2 | still quieter |
| hyperflow 10 s text s0 hf | +0.2 | +0.2 | 4.5 / 1.9 | 13.4 / 13.5 | 13.8 / 7.1 | loses dynamics |
| hyperflow 10 s text s1 hf | +0.9 | +0.9 | 2.6 / 3.1 | 15.3 / 16.0 | 9.2 / 9.7 | level |
| hyperflow 10 s image s0 hf | -3.4 | -3.3 | 9.0 / 6.3 | 19.1 / 16.5 | 14.0 / 11.7 | still quieter and loses dynamics |
| hyperflow 10 s image s1 hf | +0.9 | +0.9 | 1.8 / 1.7 | 14.9 / 15.7 | 10.9 / 10.3 | level |
| low-res 2 of 4 forwards | -3.5 | -3.3 | 1.9 / 1.0 | 20.4 / 22.1 | 10.4 / 7.6 | still quieter |
| low-res 2 of 8 forwards | -4.3 | -4.3 | 2.1 / 2.6 | 25.5 / 22.1 | 15.4 / 10.6 | still quieter and loses dynamics |
| low-res 4 of 8 forwards | -2.8 | -2.7 | 2.1 / 1.2 | 25.5 / 22.7 | 15.4 / 12.0 | still quieter and loses dynamics |

Limit of this result: all 49 clips are quiet scenes without speech (raw -31 to -53 LUFS). A clip whose raw level is
within 15 dB of the model's level (above -30 dB for 10Eros-Max) is lifted to the level, dense and arm alike, and the
gap closes there by construction (the arithmetic column: -0.2 to -0.5 LU left for the Sol arms). No such clip is in
these sets, so that case is not measured. LRA of a 6-10 s clip rests on a handful of 3 s windows: coarse.

## Result 2: what the raw gap is made of (arm minus dense, dB, mean per arm)

| arm | pairs | loudness (lower in) | background (10th pct) | median | 90th | loudest (99th) | loudest minus background (smaller in) | band std | level curve match | events |
|---|---|---|---|---|---|---|---|---|---|---|
| card13 | 8 | -3.7 (8/8) | -1.0 | -1.9 | -3.5 | -5.8 | -4.8 (8/8) | 1.3 | 0.85 | -3.6 |
| c@1.97 | 8 | -4.1 (8/8) | -1.9 | -2.6 | -4.1 | -5.5 | -3.5 (7/8) | 1.2 | 0.81 | -2.0 |
| hf | 8 | -1.1 (3/8) | +1.1 | -0.4 | -1.3 | -1.4 | -2.5 (6/8) | 3.5 | 0.63 | +0.5 |
| d2 | 4 | -3.2 (4/4) | -3.1 | -3.6 | -3.1 | -1.1 | +2.0 (1/4) | 2.8 | 0.73 | +0.5 |
| low-res | 3 | -3.5 (3/3) | -0.8 | -0.7 | -2.9 | -4.4 | -3.6 (3/3) | 1.7 | 0.28 | -9.0 |
| dense seed 1 vs seed 0, 10Eros-Max (size) | 4 | 3.6 | 1.1 | | | 4.4 | | 2.5 | about 0.1 | |
| dense seed 1 vs seed 0, HyperFlow (size) | 4 | 6.5 | 6.5 | | | 5.5 | | 5.2 | about 0.1 | |

Levels are of 50 ms slices; an event is a run of slices more than 6 dB above the clip's median; "level curve match"
is the correlation of the two 50 ms level curves. Per pair: `/home/smarton/fasth3/data/t853/audio853.json` and the
page `sol-audio-level`.

Verdict per arm:
- **card13, c@1.97 (10Eros-Max): lost (weaker) sound events, not a uniform level drop.** The background moves 1-2 dB,
  the loudest moments 5.5-5.8 dB; the range between them shrinks from 15.7 to 11.0 dB (card13) and 12.2 dB (c@1.97).
  The events stay at the same times and the drop is even across frequency. A mild quality loss: events stand out
  less. No clipping, no higher noise bed, no speech in any clip (so no speech or sync to judge). The size equals the
  dense seed-to-seed spread (3.6 LU) but its sign is the same in 8 of 8.
- **low-res first forwards: weaker and changed events.** The level curve no longer follows the default (0.28) and
  14, 7 and 6 events are gone. Seed 0 only, on a tree (d2306e205dc8) without the Sol pre-pass race fix, so its
  run-to-run change is not sized.
- **hf (HyperFlow, NVIDIA's recipe): not quieter** (3 of 8, inside the seed spread). Content changes: the background
  rises 4-5 dB in the three seed-0 cells and the band balance shifts; one outlier (6 s image seed 1, -7.9 LU).
- **d2 (HyperFlow, audio rows dense): nearest to a uniform drop** (background -3.1, median -3.6, loudest -1.1 dB), on
  4 pairs against a 6.5 LU seed spread: weak evidence.

## Code (step 2)

Sol, tree 57a5048bffc1 (the sheet's):
- Sequence `[text | keyframe cond | target audio | target video]`, 40 audio latents a second, 2 channels
  (`models/tt_dit/pipelines/minimax_h3/packing.py:1-70`). 10 s text job: 73,419 rows, 843 in front of the video
  (810 audio + 33 text): audio is 1.1% of the rows.
- The pipeline passes `sink_tokens = l_len + num_cond + num_cond_audio + a_target`
  (`pipeline_minimax_h3.py:3526`), or 0 with `H3_SOL_SINKS=0` (`:3433`; switches `policy.py:63-95`).
- Mask (`models/tt_dit/models/transformers/minimax_h3/sol_prepass.py:141-153`): every query block that starts before
  `sink_tokens` keeps all full key blocks (audio and text queries attend densely); every key block that starts
  before `sink_tokens` is exact for every query (audio keys are never pooled for video queries).
- So with sinks on (card13, c@1.97, d2, and the low-res tree's Sol) the kept share is 100% for audio rows and 21%
  (card13) or 10% (c@1.97) for video rows. No audio key is dropped. The audio can only change through the changed
  video rows it reads (assumption about the mechanism; not measured).
- With sinks off (hf) audio rows are routed like any row. Their own kept share is not recorded (`last_density`,
  `sol_prepass.py:666`, is one average over the whole mask).
- No level step in our export: denormalise, audio decoder (`pipeline_minimax_h3.py:3922-3937`).

Low-res, tree d2306e205dc8 (`pipeline_minimax_h3.py:3528-3606`): the audio rows are carried over, not resized and
not re-noised: "the audio rows keep stepping through their own schedule, whatever the video's resolution"
(`:3543-3550`); the low-res forwards run with `audio_rows` and `audio_scheduler.window(0, steps)` (`:3592-3601`) and
hand them on unchanged with `audio_scheduler.window(steps, total)` (`:3605-3606`). The video is upscaled (trilinear)
and re-noised with the request's own noise (`:675-693`). Text jobs only. In those forwards the audio reads a picture
with 0.44 of the video rows.

## Latents (step 3)

None saved: the `.npy` beside each clip is the decoded waveform. One device job would have to save, for dense and
the arm at the same seed: per step the audio latent rows (or their norm and std per channel) before and after the
step, the audio velocity norm, the final audio latents before the decoder, and the kept share by row group (audio
queries, video queries, audio key blocks) per layer.

## Fix, sized by arithmetic

- Keep audio rows and keys dense: already so in card13, c@1.97 and d2 (cost 0, nothing to gain). For hf it would add
  about 2 points of kept share: at (23.5 - 11.7) / (1 - 0.21) = 14.9 ms per call per unit of kept share that is
  0.3 ms a call, x 48 calls = 14 ms a step, x 6 sparse steps = 0.1 s a clip. d2 is that setting and it is the
  quieter one, so the data do not back it.
- One more dense step (`H3_SOL_DENSE_STEPS` 2 to 3) for 10Eros-Max: +0.50 s on a 10 s clip (1876.7 - 1381 ms; the
  saving falls from 3.05 s to 2.55 s of 16.89 s), +0.30 s on a 6 s clip (1.049 - 0.751 s; 1.94 s to 1.64 s of
  9.85 s). Whether it brings the events back is unknown until a device arm runs.
- A gain on our side: not honest for the 10Eros-Max and low-res arms. The loss is in the loud moments, so a gain
  raises the background by the same amount and brings no event back.
- The export's lift bound is sulphur's setting. With no bound the loudness gap would be about -0.2 to -0.5 LU for the
  Sol arms (arithmetic: both tracks land on the same lift level), but the quietest clips would be raised by up to
  38 dB, noise included, and the weaker events would stay. Sent to sulphur as a note with the numbers.

Reconcile (times quoted): 10 s dense 16.885 s = 2.268 to step 1 + 13.142 steps 2-8 + 1.475 after (residue 0.000);
card13 13.837 s = 2.227 + 10.164 (1.877 + 6 x 1.381) + 1.446 (residue 0.000) (t828 job 828). 6 s dense
1.36 + 7 x 1.049 + 1.15 = 9.86 s against 9.85 s measured (residue -0.01); card13 1.37 + 1.05 + 6 x 0.751 + 0.98 =
7.90 s against 7.92 s (residue +0.02) (t807).

## Sources

- HyperFlow card (`/home/smarton/fasth3/data/t832/cards/hyperflow/README.md`): 8 forwards on a fixed sigma grid,
  video shift 12, audio shift 3 (line 47); Sol optional and off by default, "a further approximation (PSNR ≈ 23 dB
  against the dense run); check its output before adopting it" (lines 149-152). No claim about audio under Sol.
- HyperFlow repo (`/home/smarton/fasth3/data/t772/hyperflow_src/raw/src/hyperflow_h3/sol_attn.py:10-22,56-63`,
  `raw/README.md:176-186`): recipe dense_steps=2, dense_layers=(0,1), tau=1.0, sink tokens none. So NVIDIA's
  HyperFlow recipe routes audio rows like any row. No claim about audio.
- Sol-Attn (arXiv 2607.24027): no statement on audio. Sol-H3 (arXiv 2609.35110, section 3.4): prefix (text,
  conditioning video, audio) queries stay dense and prefix key blocks are "always-attended sinks"; "we observed
  severe dialogue degradation even in a case that achieved the highest visual-quality score"; first two layers
  dense. Sol3 (arXiv 2611.32562, tables 2, A2, A4): audio quality score dense / Sol-Attn: 7.150 / 6.878 (H3-Base),
  6.995 / 6.948 (FastH3 243 frames), 6.639 / 6.601 (345 frames). None of the three mentions loudness.
- 10Eros-Max card (https://huggingface.co/TenStrip/10Eros-Max; copy in
  `tt-project/state/runs/3048/card/TenStrip__10Eros-Max/README.md`): line 25 "8-12 steps with 10% VSA sparsity or 13%
  SLA sparsity on all blocks with start at 0.2 ... First pass MP resolution around 0.4-0.6 will produce better
  quality"; line 50 "Non-turbo full step audio will always be better than audio on turbo versions"; line 61
  "LCM/simple 6-8 steps (best turbo audio)". No claim about audio under sparse attention.
- Assumption (no cite): that the weaker events come through the sparser or lower-resolution video rows the audio
  reads.

Model cards beside what we run:

| card setting | card says | we run | difference |
|---|---|---|---|
| 10Eros-Max steps | 8-12, LCM/simple; 6-8 for the best turbo audio | 8 forwards, turbo weights v1.0 | none |
| 10Eros-Max sparsity | 10% VSA or 13% SLA, all blocks, start at 0.2 | served dense; arms card13 (first 2 of 8 steps dense, all blocks sparse) and c@1.97 (10% kept) | the arms are the card's setting |
| 10Eros-Max resolution, passes | first pass at 0.4-0.6 MP, then an upscale pass | one pass at 1344x768 (1.03 MP) | arm: first 2 or 4 forwards at 896x512 (0.46 MP), task 832 |
| HyperFlow steps, shifts | 8 forwards, video shift 12, audio shift 3 | the same | none |
| HyperFlow sparsity | Sol optional, off by default; recipe 2 dense steps, layers 0-1 dense, tau 1.0, no sinks | served dense; arm hf is the recipe, arm d2 adds the sinks | d2 is ours |

## Follow-ups (device arms; not run here)

1. 10Eros-Max v1.0, 6 s text, seeds 0 and 1 (the worst cell, -7.5 LU): dense, card13, card13 with
   `H3_SOL_DENSE_STEPS=3`, card13 with `H3_SOL_SINKS=0`; save the latents listed above; judge by the level
   percentiles, the 99th-10th range and the export numbers of this note.
2. Prompts with speech or music at a served level (sulphur's comparison set), dense against card13, through the same
   export: this is the case the export should level, and the one where speech and sync can be judged.

## Files

- `tt-project/t853/audio853.py` (raw numbers), `export853.py` (export and its sheet), `page853.py` (raw gap page).
- `/home/smarton/fasth3/data/t853/audio853.json`, `export853.json`, `export/*.m4a`, `sulphur_export/audio_limit.py`.
- Pages: `/home/smarton/fasth3/private/audio-export-sheet/index.html` (exported clips, dense beside the arm, 452 MB),
  `/home/smarton/fasth3/private/sol-audio-level/index.html` (loudness over time, bands, raw tracks, 25 MB).
- Task 832's clips were on blx04 (`/home/smarton/fasth3/data/exabox/t832-eros243-1127T161224/`); nothing was
  fetched from exabox.
