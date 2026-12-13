# FastH3 task 1769: rule for the luma stage read

## Rule block 1, written 2026-12-13 09:20 PST, before any clip of this task is rendered or opened

Question: at which stage does the ErosMax start-picture clip, as served (two passes: 8 small forwards at 2/3 scale
with the LCM step, the learned latent upscaler, 3 full forwards), lose luma against the start picture from frame 0.

Stages, each decoded to frames by the same device VAE decode and export as the clip:
- (a) the start picture through the VAE encode and decode alone, no denoise (the picture held as a still video of the
  clip's length: a single latent decoded alone reads about -34 and is no measure, task 1524);
- (b) the clean latent after the small pass (896x512; its frames are scaled to 1344x768 with bicubic before the read);
- (c) the latent after the learned upscale, before the noise of the full pass is added;
- (d) the latent after the full pass: the clip.

Measure: the tool /home/smarton/chat-run/dark.py (read only), called as tt-project/t1712/ruleA1712.sh calls it, on one
encode of the lossless frames (libx264 veryfast crf 17 yuv420p), frames 0, 8, 24 and 120, still pixels as the tool
picks them. The offset in grey levels is task 1712's B1 arithmetic (tt-project/t1712/lines1712.py): frame 0 offset =
(mean Y of frame 0 - 124.7) x 255/219 with 124.7 the picture's mean in clip range; frame N offset = frame 0 offset +
(a x Y0 + b - Y0) x 255/219 from the tool's fit. Seeds 44 and 42, hedgehog ex4, 10 s 1344x768 (243 frames), the noise
of task 1741's clips (same tree 3dba04a274bc, same keys).

Rule: a stage loses the luma when the still-pixel luma offset against the start picture at frame 0 grows by more than
1.0 grey level across it, on seed 44 and on seed 42. "Across it" is: (a) against the picture (0); (b) against (a);
(c) against (b); (d) against (c). More than one stage may pass the rule; a stage that passes on one seed only is
named as not shown. If no stage passes and (d) still sits more than 2.0 under the picture, the loss is spread and
the answer says so with the largest step.

Check that the read is the same clip: (d) must match task 1741's row for ex4s-10-f8r3-2p (seed 44: -4.22 at frame 0;
seed 42: its row in /home/smarton/fasth3/data/t1741/measures) within 0.3 grey levels, else the stage rows are not
compared with the records.

From the records (RECORDS.md under /home/smarton/fasth3/data/luma-stages/), stated before the job: the card's own
workflow on CPU shows the same dark frame 0 (tasks 1125 and 1342) and task 1472 put over 80 % of it on the model's
own latents on the first+last path. So this job is one confirming stage row a seed; what is new is where on the
two-pass path the model's loss arises (small pass, upscaler or full pass) and the device VAE round trip of the still.

No person watches the clips. No seconds are measured. No default and no tree file is changed.

Correction, 2026-12-13 09:02 PST: the stamp "09:20 PST" of block 1 above was written without reading the clock. The block
was written at about 08:47 PST; commit c8dcd30caba0's own time is the proof that it predates any clip of this task.
