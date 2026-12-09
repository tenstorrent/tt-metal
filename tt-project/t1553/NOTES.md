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

## Next

- Step 3: the same check on HyperFlow, LightX2V and base H3 pan clips and on an authors'-code CPU clip with a pan.
- Step 4: name the stage.
