# t1553: Flash text clips, the pan steps twice as far once every 24 frames

Times are EST (America/Toronto). Run 5899 started 2026-12-08 19:45 EST.

## Step 1, export ruled out (done for arm O, the rest running as `step1553a`)

`step1553.py` reads the pipeline's own lossless frames (`frames/<clip>.yuv`) and the mp4 with the same code.
O seeds 43, 44, 45: both show the long step at frames 52, 76, 100, 124, 148, 172, 196, 220 (2.0-2.3 times the
median, both methods), no long step at frames 4 and 28, no short step anywhere. The mp4 has 243 frames at even
1/24 s timestamps. So the export does not drop or repeat a frame: the doubled step is in the frames the VAE hands out.
Results: `/home/smarton/fasth3/data/t1553/flash9.json`.

## Step 2, frame count and rate (read on origin/ltx-rt 84df873aec96)

- 10 s: round(10 * 24) = 240, snapped up to 17n + 5 = 243 frames, 72 latent frames (5n + 2), exported at 24 fps.
  No resample anywhere on the text path (`packing.py` `get_num_frames`, `policy.py`, `pipeline_minimax_h3.py`).
- The Flash pipeline (`pipeline_minimax_h3_flash.py`) has no frame handling of its own.
- VAE decode (`vae_minimax_h3.py` `_decode`): chunks of 7 latents (5 new + 2 overlap), each decodes to 17 frames
  plus a 5-frame tail cross-faded into the next chunk. Its period is 17 frames, not 24.
- The long steps sit at 52, 76, ... = chunk offsets 1, 8, 15, 5, 12, 2, 9, 16 and at varying places inside
  a latent frame (latents 16, 22, 29, 37, 43, 51, 58, 64): not tied to the chunk grid or to the latent grid.

## Step 1, all nine clips (job `step1553a`, rc 0, `/home/smarton/fasth3/data/t1553/flash9.json`)

Arms O, S, O2 at seeds 43, 44, 45, lossless yuv and mp4 alike: long step at 52, 76, 100, 124, 148, 172, 196, 220
(frame mod 24 = 4), ratios 2.0-2.33, no short step, both methods. Every mp4: 243 frames, 24/1, even timestamps.
Median step by seed: 43 about 4.8 px, 44 about 7.4, 45 about 9.4. The export is ruled out for all arms and seeds.

## Step 2, rotary time

`packing.py`: frame positions scaled by 5/3, 4 frames per latent after the first; audio rows share the clock
(40 audio latents a second = 24 fps * 5/3). Nothing in the positions has a 24-frame period.

## Step 3, other models (job `step1553b`, rc 0, `/home/smarton/fasth3/data/t1553/others.json`, log in run 5899)

Phase correlation (pc), long = over 1.6 times the median of 12 neighbours each side.

| label | model, clip | frames | long steps (pc) |
| --- | --- | --- | --- |
| H50cam1s0 | base H3, 50 steps, cache off, t1013 cam1 seed 0 | 243 | 57, 81, ..., 225 (8, every 24, ratios 1.85-2.2) |
| H50cam1s0sc | same with the step cache on | 243 | 57, 81, ..., 225 |
| H50cam2s16 | base H3, 50 steps, cam2 seed 16 | 243 | 56, 80, 104, 128, 176, 200, 224 (152 below the line) |
| H50cam2s18 | base H3, 50 steps, cam2 seed 18 | 243 | 45, 69, ..., 237 (9, every 24) |
| H50cam1s15 | base H3, 50 steps, cam1 seed 15 | 243 | another pattern: every 4th step about twice as long (latent rate) |
| FLmo124 | Flash 6, "mo" seed 44, t1526 flashon-b5 | 124 | 60, 84, 108 |
| FLmo243 | Flash 6, "mo" seed 44, t1526 flashon-b10 | 243 | 52, 76, ..., 220 (same frames as the sc1 clips) |
| FLmo362 | Flash 6, "mo" seed 44, t1526 flashon-b15 | 362 | noisy; 52, 220, 244, 292, 316, 340 among others |
| HF8mo243 | HyperFlow 8, "mo" seed 44, t1429 hffm1 | 243 | none (a few short steps: 51, 80, 164, 192) |
| HF8mo124 | HyperFlow 8, "mo" seed 44, t1488 servedbase1 | 124 | none |
| LX4mo124 | LightX2V 4, "mo" seed 44, t1488 servedbase1 | 124 | none |

Read: base H3 at full steps has the same once-a-second doubled step, with a phase that changes with seed and
prompt (frame mod 24 = 9, 8, 21) and a first one at frames 45-57. So it is not Flash, not the speed defaults,
not the export, not the decode joins: it is in what the transformer generates. HyperFlow 8 and LightX2V 4 show
none on the one prompt and seed checked so far.
No authors'-code CPU clip with a pan exists (task 1446's Flash CPU reference and the LightX2V cadence CPU clips
are the hedgehog start picture, static camera).

## Step 3, batch c (job `step1553c`, rc 0, `/home/smarton/fasth3/data/t1553/batchc.json`)

| label | model, clip | long steps (pc) |
| --- | --- | --- |
| HF8mo243s42 | HyperFlow 8, "mo" seed 42, t1465 hffm4 | none |
| HF8mo243s43 | HyperFlow 8, "mo" seed 43, t1465 hffm4 | 45, 69, 93, 117, 141, 165, 189, 213, 237 (every 24, ratios about 2.0) |
| H50cam1s17 | base H3, 50 steps, cam1 seed 17 | none |
| H50cam2s19 | base H3, 50 steps, cam2 seed 19 | 52, 76, ..., 220 (plus an uneven start, frames 11-29) |
| FLOmo243s42, s43 | Flash 6 dense, "mo" seeds 42, 43, t1465 flasho61 | 52, 76, ..., 220 both |

So HyperFlow has it too, on one seed of three; base H3 at 50 steps on 4 clips of 6 (one more has the 4-frame
pattern instead); Flash on every clip (13 of 13 at 243 frames, always frames 52 + 24k).

## Authors' own clips (job `step1553d`, rc 0)

No authors'-code CPU clip with a pan exists here. The model card's sample videos: 14 mp4 in
`MiniMaxAI/MiniMax-H3` `assets/` (made by the authors, 24 fps, 243 / 192 / 124 frames, 1344x768 and 2560x1440),
fetched to `/home/smarton/fasth3/data/t1553/authors/assets/`. None has a steady pan (median step 0.05-0.3 px;
r2va 1.6 px), so `step1553.py` cannot read them; `fold1553.py` (frame-difference ratio r folded by 24) can.
Outputs: `/home/smarton/fasth3/data/t1553/fold.json`, `/home/smarton/fasth3/data/t1553/authors.json`,
log `tt-project/state/runs/5899/step1553d.log`.

| clip | frames | top phase, median r, frames over 1.25 | next phase r | read |
| --- | --- | --- | --- | --- |
| ours FLsc1O45 (known yes) | 243 | 4, 1.31, 8/9 (52 ... 220) | 1.01 | yes |
| ours HF8mo243s43 (known yes) | 243 | 21, 1.44, 9/10 (45 ... 237) | | yes |
| ours H50cam1s0 (known yes) | 243 | 9, 1.49, 8/9 (57 ... 225) | | yes |
| ours HF8mo243s44, H50cam1s17 (known no) | 243 | 1.05 and 1.15, 0 frames | | no |
| A_t2va, A_t2va_2k | 243 | 1.05 and 1.04, 1/10 and 0/10 | 1.02 | no |
| A_h3_direct_768p | 243 | 17, 1.28, 5/10 | 1.08 | weaker yes: r at 65, 89, ..., 209 = 1.16, 1.34, 1.23, 1.33, 1.63, 1.76, 1.43; clean before frame 65 |
| A_h3_direct_2k | 243 | 0, 1.08, 1/10 | 1.06 | no (phase 17: only 137 and 209 stand out) |
| A_i2va, A_i2va_2k, A_fl2va (one scene) | 192 | every 4th frame high (1.4-1.85), the one after it 0.13-0.2 | | a 4-frame pattern, not a 24-frame one |
| A_i2va_direct_768p, _2k | 192 | 1.18 and 1.22, 3/8 and 3/7 | 1.17 | no clear phase |
| A_r2va, _2k, _direct, A_ref2va | 124 | 1.07-1.17, at most 2/5 | 1.05-1.16 | too short and slow to tell |

`region1553.py` on A_h3_direct_768p (a person on a ship's bridge, light streaks in the window, no pan): at frame
161 the ratio is 1.9-2.4 in 9 of 12 cells of a 3x4 grid, at 209 1.25-2.2 in all 12 (but the picture hardly
moves there: cell differences about 0.1 grey level), at 185 uneven (0.8-6.6).
Strip: `/home/smarton/fasth3/data/t1553/authors-h3direct768-f183-186.jpg`. A hint that the authors' code makes
it too (same period, same clean first 2.5 s), not a proof: the scene's own light pulses could do it.

## Step 4, the stage

No stage of our pipeline loses a frame. The doubled step is in the motion the transformer generates:
- the lossless decoded frames have it exactly as the mp4 (all nine clips), the mp4 has 243 frames at even stamps;
- nothing in the pipeline has a 24-frame period (17 frames per 5 latents, decode chunks of 17 frames, rotary
  time without a period), and the long steps sit off the chunk grid and off the latent grid;
- base H3 at 50 steps has it on 4 of 6 pan clips, HyperFlow 8 on 1 of 4, through the same packing, transformer
  code, decode and export, with a phase that changes with seed and prompt; other clips of theirs are clean;
- Flash has it on 13 of 13 clips at 243 frames, always at 52 + 24k (60, 84, 108 at 124 frames), dense and with
  the speed defaults alike;
- LightX2V 4: clean on the one 5 s clip that exists; no 10 s pan clip of it exists.
Posted as the `FIRST:` note at about 20:05 EST 12-08.

Not settled: whether the weights make it under the authors' code too (likely: one authors' sample shows a
weaker form) or our transformer port adds it. Not explained: why the first 2 s are always clean, why Flash's
phase is fixed. Untested guess for the cause: training video converted from 25 to 24 frames a second by
dropping one frame each second.

## Next (a task of its own)

A CPU reference render with the authors' code of a text-alone pan prompt (Flash 6, the "mo" or sc1 prompt,
5 s = 124 frames is enough: ours shows 60, 84, 108 there), read with `step1553.py` and `fold1553.py`.
Has it: nothing to fix in our port. Clean: compare our transformer with it forward by forward.
