# Task 1289: why the x264 export's 17-frame step reads higher with the chunk-join fade fix (CPU only, no push)

The one notes file of this task. Times PST. Nothing is pushed; no device job; RULE-JOIN.txt and the page of
task 1284 are read only.

## Facts found before any encode (12-03 18:55)
- The +0.093 and +0.000 are differences of R17, a RATIO (not grey levels): R17 = mean s[t] over frames
  17,18,34,35,51,52,68 divided by mean s[t] over the other frames 9-68 ("rest"); s[t] = mean |frame t - frame t-1|
  with the window's mean change taken off, luma grey levels (tt-project/t1250/read17.py ratio/read_box,
  through t1254/read1254.py measure, t0 9, frames 0-68).
  +0.093 = export of job 551's device clip (D.new, fixed join) 1.178 minus export of the float join (L.cpu) 1.085;
  +0.000 = export of job 366's device clip (L.dev, old join) 1.085 minus the same 1.085. Leaves window.
  Files: /home/smarton/fasth3/data/t1284/export/{D.new,L.dev,L.cpu}.mp4 (+ .back.yuv), rows in t1284/rows-device.*.
- Their encode command (t1278/join1278.py export): ffmpeg rawvideo yuv420p 24 fps -> libx264 veryfast crf 17
  yuv420p -threads 4, first 69 frames only (-frames:v 69). No x264-params colour flags (metadata only).
  The encode is deterministic: t1278's and t1284's L.cpu / L.dev / L.new mp4 have equal md5.
- Sources differ: "before" = job 366's yuv (t1205/out/lxh), "fix" = job 551's yuv (t1284/out/lxh): two device
  jobs, latents equal byte for byte; the float join is a CPU decode (t1254/L/cpu.yuv).
- The pure-join family on the same saved CPU decodes: t1254/L/cpu.yuv (float), t1254/L/join.yuv (old 8-bit),
  t1284/L/join-new.yuv (fixed).

## Plan
- t1289/exp1289.py: enc (encodes into /home/smarton/fasth3/data/t1289/enc), read (series -> npz), table, sheet, page.
- Output: /home/smarton/fasth3/private/flicker-17/join-fix/export/{TABLE-EXPORT.txt,sheet-*.png,index.html}.

## State

Done 12-03 19:20 PST (run 4680; hand-off in its result.json). All five cells done; nothing is running; no device job, nothing pushed (no_push).

Outputs:
- /home/smarton/fasth3/private/flicker-17/join-fix/export/TABLE-EXPORT.txt (the read on top, then E1-E4 in full)
- /home/smarton/fasth3/private/flicker-17/join-fix/export/index.html
- /home/smarton/fasth3/private/flicker-17/join-fix/export/sheet-leaves-export.png (E5), sheet-leaves-export-saved.png,
  sheet-leaves-lossless.png, diff-leaves-export-x32.png
- scratch: /home/smarton/fasth3/data/t1289/ (enc/ 52 mp4, series.npz, summary.json, TABLE-body.txt, exp-lines.json)
- Rerun: `tt-project/harness/bin/fasth3-cpu python_env/bin/python -I -B tt-project/t1289/exp1289.py <enc|read|table|sheet|page>`

Sources: F float join = t1254/L/cpu.yuv, O old 8-bit join = t1254/L/join.yuv, N fixed join = t1284/L/join-new.yuv
(the same saved CPU decodes joined three ways); Od = job 366's device clip (old join), Nd = job 551's (fixed join).

What the hand-off says (the lines come from exp-lines.json, made by the page stage from summary.json and the
table; the table and the page carry the same lines):

EXP-V (a read): part of it is the fix, most of it is how the number was read. The fix moves the fade's one-level
  pixel flips from frame 17k+3 onto frames 17k+1 to 17k+5, and 17k+1 is one of the two step frames, so the step row
  rises a little by design: in the lossless frames too (leaves R17 1.691 to 1.725), and in the export by +0.009,
  +0.007, +0.004 grey levels (leaves, grid, sign text; the whole 10 s clip, 13 joins), which is +0.06, +0.06, +0.03
  in the ratio. The rest of the +0.093 (here +0.0936) comes from reading a ratio of two values near 0.2 grey levels
  (step frames 0.229 against 0.204) on the first three joins only, between exports of different sources (a device
  clip against a CPU decode): there the old join's +0.000 is a coincidence of where x264's frame types fall, and
  encoded from a start 1 to 7 frames later it reads +0.04 to +0.18, the fixed join +0.06 to +0.13. x264 gives every
  export the same frame types, and a second encode repeats the files byte for byte.

EXP-N: around a join (the sum over frames 17k-2 to 17k+6, 13 joins of the 10 s clip, the two device clips) the
  export with the fix is level with the old join's export in the leaves window (+0.013 +-0.021 grey levels over the
  nine frames) and in the sign text (+0.005 +-0.016), and lower by 0.024 on the grid (17 of 21 still boxes); between
  joins, where the lossless frames are identical, one such nine-frame sum still scatters by about 0.045 from the
  encoder alone. Frame by frame the fade frame 17k+3 is lower with the fix by 0.010 (leaves), 0.030 (grid, 21 of 21
  boxes) and 0.024 (sign text), and frames 17k-1 to 17k+1 are higher by 0.002 to 0.009. On joins 1 to 3 alone the
  sign turns with the source: old minus fixed is +0.020, +0.026, +0.084 (leaves, grid, text) on the same saved
  decodes and -0.028, +0.010, -0.044 on the device clips. For a viewer: neither better nor worse, these are
  hundredths of a grey level a frame.

EXP-S: yes. A second encode gives the byte-identical file for each of the five sources, so every reading repeats to
  the last digit (same value, same sign on the grid); one encoder thread instead of four reads the same within
  0.001. It is not run-to-run noise. It does move with the frame the encode starts on: over 8 starts the fixed
  join's device clip against the old one reads R17 -0.07 to +0.09 in leaves, -0.11 to +0.08 on the grid and -0.09 to
  +0.22 in the sign text; the fade row (a ratio too) is lower with the fix in every start: leaves -0.18 to -0.07,
  grid -0.47 to -0.23, sign text -0.29 to -0.12.

EXP-X: one clip (LightX2V on base H3, hedgehog ex4 start picture, seed 44, 1344x768), one seed, one encoder build
  (ffmpeg 4.4.2, x264 core 163) with the stream recipe; three-join rows on frames 0-68, the 13-join figures on the
  two device clips only. A model looked at the crops, no person: the three exports look the same, the step shows as
  a little more speckle at frames 17 and 18 in every row, the float join's too, and the differences between old and
  fixed (hundredths of a grey level) cannot be seen in them, also at 32 times gain. Something moves in the bottom
  right corner of the leaves window in frames 16-21, in every row.

Things worth knowing for a later task:
- The colour -x264-params flags change no decoded pixel: the spec recipe's decodes equal the earlier exports of tasks
  1278 and 1284 for all five sources.
- Picture types are the same fixed pattern in every export (I B B B P ..., a P at every 4th frame); no export has a
  shifted plan. A step frame's reading depends on whether it falls on a P or a B frame (leaves: P 0.220, B 0.180).
- R17 and phase 3 are ratios to the rest row; the rest row itself moves between exports (0.187 to 0.196 in leaves).
- The lossless frames of the two device clips are identical at frames 17k (and 17k-1), yet their exports differ
  there by up to +0.03 grey levels: B frames are predicted from neighbours that do differ.
- The grid column of the 13-join profile is the mean over the still boxes of each box's own difference (the
  frame-wise median series does not add up to E4's net).
- This task wrote no pass line and judged nothing: RULE-JOIN.txt and task 1278's 0.05 line stand as written.
