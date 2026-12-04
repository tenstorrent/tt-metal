# Task 1303: two-pass clips, last frames nearly still (question task, read only)

Run 4734, started 03:40 PST 2026-12-04.

## State
- Step 1 (clips): script `tt-project/t1303/tail_frames.py`, list `/home/smarton/fasth3/data/t1303/clips.tsv` (55 clips:
  43 of two-pass-shapes/clips, 12 of stream-split/euler/web-8plus3/clips), rows in
  `/home/smarton/fasth3/data/t1303/steps.jsonl`, log `tail_frames.log` there. Started in the background through
  fasth3-cpu at about 03:50 PST. All reads are mp4 exports (x264 yuv420p); no lossless frames of these clips are kept
  (data/t1253 and data/t1302 hold only mp4 files, sound .npy and the start pictures).
- Housekeeping a: task 1302's SC-H line says 6475 and 6541 are both renewed to 2026-12-10 00:00 PST: nothing to run.
- Housekeeping b: the refusal ("68ead95632 is already in branch ttp/t1253-..., so it predates the work") comes from
  landed.py:976: the commit is an ancestor of task 1253's own branch head (8966e0fbc3a8, a notes commit on top of it).
  Not the short hash, not the caller: not run.
- Housekeeping c: open.

## Result (04 Dec, PST): the frozen last two frames are made by the mp4 encode, not by the model

- The mp4s under private/two-pass-shapes/clips and private/stream-split/euler/web-8plus3/clips are not served
  exports: the measuring scripts made them from the lossless yuv420p frames with libx264 veryfast crf 17
  (tt-project/t1253/measure1253.py:30, tt-project/t1302/measure1302.py:30).
- Lossless frames (yuv_frames.py, yuv_steps.jsonl): 0 frozen of 32 files, 27 distinct clips (10 s 1344x768
  ErosMax and Mystic, two-pass LCM, two-pass Euler, one pass; two 5 s one-pass clips). Mystic 10 s two-pass LCM
  s44: 1.348 0.456 0.399 0.406 against a median of 2.868 (its mp4: 0.635 0.357 0.034 0.025 against 3.211).
- Encoder check (enc_check.py, enc_check2.py, enc_steps.jsonl): veryfast crf 17 of the lossless frames gives the
  mp4 numbers to 3 decimals; the last two frames get 3-20 % of a mean frame's bytes. mbtree=0 keeps them moving
  (0.183 0.161 Mystic, 0.124 0.110 ErosMax at veryfast crf 23); bframes=0 alone does not (0.028 0.003).
  The tree's default export is ultrafast crf 20 (models/tt_dit/utils/video.py:163-164, no mbtree): last frames
  move (Mystic 0.314 0.447, ErosMax 0.282 0.165). LTX_EXPORT_PRESET=veryfast would still them (0.007 0.005).
- Lossless frames still show a milder end slow-down in both arms: last 3 pairs 0.47 of the 12 pairs before
  (median over clips; 0.89 after seams inside a clip), from the decode's last overlap part written without a
  cross-fade (temporal_minimax_h3.py:242-243 at origin/ltx-rt, as in the authors' decode).
- Two-pass code read: upscaler pads copies of the last latent and crops them again
  (latent_upscaler_minimax_h3.py:81-89, 315-333); refine re-noises all rows alike (pipeline_minimax_h3.py:4113-4117).
- Not from 68ead95632ea: it touched no decode or export file; the 10 s clip is bit-identical before and after.
- Rows file: /home/smarton/fasth3/data/t1303/TAIL-FRAMES.txt (rows2.py), copied to
  /home/smarton/fasth3/private/two-pass-shapes/TAIL-FRAMES.txt.
- Housekeeping: a) already renewed, nothing run; b) not run (cause: the commit is an ancestor of task 1253's own
  branch head); c) note 5736208bc4debf6b names f08d45a1ebf1, nothing sent.
- Left: result.json only.
