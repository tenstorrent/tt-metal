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

## State at 09:02 PST 12-13 (the "09:30 PST" stamp above was wrong: that block was written at about 08:50 PST)

Done: records table (/home/smarton/fasth3/data/luma-stages/RECORDS.md, cell luma-records) and the rule (RULE.md).
Records verdict: CPU runs of the card's workflow show the same dark frame 0 (task 1125: -5.6/-5.1 at 448x256;
task 1342: CPU card workflow -3.54, device as served -4.02 at 1344x768 seed 44; task 1472: over 80 % of the loss is in
the model's own latents, VAE round trip 0.85, device decode 0.20, export 0). So step 3 is one confirming stage job.

Driver design (not yet written at 09:02 PST): mk1769.py patches tt-project/t1741/drive1741.py into drive1769.py
(anchored inserts, then 1741 -> 1769). Hooks: pm.lowres_handoff_rows (keeps the small pass's clean rows (b), wraps
the learned upscaler to keep its output (c)), pipeline._encode_keyframes (keeps the encoded start picture), and the
decode wrapper keeps the decode args. After each kept clip: decode (c) and (bb) = (b) upscaled bicubic in latent space,
at full size with the pipeline's own _decode_video; at the end: (a) = the encoded picture repeated in every latent slot,
then (b) decoded at its own 896x512. Each stage writes frames 0, 8, 24, 120 (npy) and the mean Y of every frame.
Label em-a1769, plan ex4s-10-f8r3-2p-s44-w,ex4s-10-f8r3-2p-s44,ex4s-10-f8r3-2p-s42 (same clips as task 1741).
Same-clip proof: frames_sha256 of (d) against task 1741's results.jsonl (s44 2a9a668f..., s42 097e8f60...).
Measure on blx04 (fasth3-cpu): a reduced clip from the 4 frames, same x264 command, dark.py, B1 arithmetic; the method
is checked on (d) against task 1741's row (-4.22/-3.63/-3.84/-3.47).

Box at 09:01 PST: lock held by task 1771 (chain1771) since 08:58 PST, 0 waiting. tree-3dba04a274bc exists at the lane
top (COMMIT 3dba04a274bc, BUILD a29b7b89691c): no tree staging is needed, only in/t1769, bin/job1769.sh, tasks/t1769.env.
Queue order (update of 08:42 PST): after tasks 1763, 1771, 1770, 1768. Render neither refine 0.2 nor Mystic two passes.

Next step: write mk1769.py, job1769.sh; py_compile, bash -n, killscan; commit; stage the small files when the lock is
free; ledger entry; send the one job detached; RATE note.
