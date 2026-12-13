# FastH3 task 1769 notes (luma stages)

## State at 09:30 PST 12-13 (run 6990)
Done:
- Step 1 (records, cell luma-records): /home/smarton/fasth3/data/luma-stages/RECORDS.md (table of about 65 arms,
  what is known a-h, flags). Conclusion: the card's own workflow on CPU shows the same dark frame 0 (task 1125:
  shadows -5.61, highlights -5.12 at 448x256; task 1342: -3.54 CPU card workflow against -4.02 device as served, 22
  frames, seed 44); task 1472 put over 80 % on the model's own latents (first+last path). So the loss is the model's
  own, and step 3 shrinks to one confirming stage job. Not on record: device stage decodes after the small pass and
  after the learned upscale, a device VAE round trip of the still on the two-pass path.
- Step 2: RULE.md (rule block 1, committed c8dcd30caba0, before any clip).
- Update 08:42 PST acked: my job goes after jobs of tasks 1763, the stream task (1771), 1770 and 1768 on
  yyz2-d30u08; neither refine-denoise 0.2 nor Mystic two passes is rendered.
Not done yet: driver, staging, job, measure, ROWS notes, result.json.

## Plan for step 3 (hook design, no tree change)
- Copy tt-project/t1741/{drive1741.py,job1741.sh,stage1741.sh} to t1769 with 1741 -> 1769, label em-a1769, plan
  ex4s-10-f8r3-2p-s44-w,ex4s-10-f8r3-2p-s44,ex4s-10-f8r3-2p-s42 (same keys and noise as task 1741's em-a1741).
- Hook in the driver: wrap module function pm.lowres_handoff_rows (called in _denoise_lowres): its arg lowres_rows is
  the clean small-pass latent as rows (b); wrap the upscaler it is given to keep the upscaled latent (c); final rows
  are held["rows"] (d). Save each as .npy, then decode (b) and (c) with the original pipeline._decode_video
  (num_condition_video_rows=0) and write frames/<clip>.<stage>.yuv.
- (a): device keyframe encode is pipeline._encode_keyframes (T=1); a single latent decoded alone is no measure.
  Decide after reading vae.encode_clips whether a still clip can be encoded on the device; else (a) from records.
- Tree on the box at 3dba04a274bc was removed at the end of task 1741: stage again (stage1741.sh), ledger entry.
- Box checks before sending: ttp occupancy yyz2-d30u08 --step test; ttp lock --probe yyz2-d30u08; no job of tasks
  1763, 1764, 1768, 1770, 1771 waiting.
- Scratch copy of the pipeline at 3dba04a274bc: /tmp/claude-p1769.py (delete at the end).
