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

## Authors' own clips (job `step1553d`, running)

No authors'-code CPU clip with a pan exists here. The model card's sample videos do: 14 mp4 in
`MiniMaxAI/MiniMax-H3` `assets/` (made by the authors, 24 fps, 243 / 192 / 124 frames, 1344x768 and 2560x1440),
fetched to `/home/smarton/fasth3/data/t1553/authors/assets/`. `step1553d` runs `fold1553.py` (frame-difference
series folded by 24, needs no steady pan; five of our clips first as known yes and no cases) and `step1553.py`
on the 768p ones. Outputs: `/home/smarton/fasth3/data/t1553/fold.json`, `/home/smarton/fasth3/data/t1553/authors.json`,
log `tt-project/state/runs/5899/step1553d.log`.

## Next

- Read `step1553d` (rc file `tt-project/state/runs/5899/step1553d.rc`). If an authors' clip shows a 24-frame
  long step: the base model's weights make it, on their code too. If none has a pan or a clear fold: say so.
- Step 4: name the stage, write result.json, `ttp obligation receipt o569`.
