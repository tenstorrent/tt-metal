# Task 1760: the card's ErosMax reference file after the hand-over (continues task 1756)

Run 6962, started 06:17 PST 2026-12-13. Folder on the box: task 1756's own, /mnt/raid/smarton/fasth3-d30u08/t1756
(ledger entry 9915), with new inputs `in-pier`, the process lists `procs/` and new labels under `out/`.

## Rule lines (written 06:25 PST 2026-12-13, before any clip of this task)

Task 1756's lines V, W, P-A, P-B1, P-B2, P-B3, P-C, P-D, P-E, S and Q hold unchanged (tt-project/t1756/NOTES.md).
Added for part A, dated 06:25 PST 2026-12-13:

- (P-B1m) beside the luma offset at frame 120: the mean over frames 100-140 of the luma offset from the start
  picture on the still pixels (the same mask and trim as `picture_offsets`), the card's file against v1t of the same
  seed and arm. The darkening "repeats" on a seed when the card's frame-120 offset is more than 2.0 grey levels under
  v1t's (line P-B1 as written) on at least one of that seed's clips; it is "a band, not one frame" when the 100-140
  mean is also more than 2.0 under. The whole-frame mean luma (no mask) at 120 and over 100-140 is given beside it.
- Part A's verdict word: "repeats" = 2 of 3 seeds or more with a frame-120 miss on the second picture.
- Windows of line P-A on the second picture (fixed before the clips, the man's picture's own): wl = 16,40,192,192
  (sky, upper left) and wr = 1120,470,192,192 (sea, right).

## Second picture (part A): the fisherman on the pier

- Source: the project's own generated clip tt-project/baselines/t19/conv_gen2.mp4 (sha256 b2db587eb3ee, 1920x1088,
  24 fps, 145 frames), the sibling of the man's source clip conv_gen0.mp4. No real person, no user data.
- first.jpg = frame 24 (1.0 s), last.jpg = frame 132 (5.5 s), the same times as the man's set, scaled to 768 high
  and centre-cropped to 1344x768 with ffmpeg lanczos. Set: /home/smarton/fasth3/private/voice-ref/set-pier.
- Why: of the pictures the project holds it is the one other clip with a person and clear camera motion (a push-in
  toward the man with the horizon and the pier moving through the frame), and the person is a man, so voice A (male,
  LibriSpeech speaker 61) fits. Weak points, said up front: the man is small and back-lit at the start and his mouth
  is hard to see, so the model may speak less clearly; the words line W tells.
- Prompt: the set's form with the same spoken line (prompt.txt there).
- Plan a file: wanc-s42, anc-s42/43/44 (no sound reference), va-s42/43/44 (voice A). 12 timed clips in all.

## Jobs
(see the log below)

## Update of 06:27 PST 12-13 (coordinator, message 5280) and what is done

- Step 1 done 06:31 PST: two replies on the serving project's note d50da307ffd32fd2: dfe78e5381040035 (where the
  file is, what comes when) and e3fca07b869b69ee (the owner's agent's three conditions, verbatim). Texts: tmp/reply-a.txt, tmp/reply-b.txt.
- Step 2 (added read): luma fit against the start picture on still pixels at frames 0, 8, 24, 120 by the method of
  /home/smarton/chat-run/dark.py (read only), copied into read1760.py mode `luma` with PyAV (no ffmpeg on the box):
  5x5 means, still = |f24 - f8| < 3 and |f120 - f24| < 6, x = the picture's luma in the clip's range
  (TV: 16 + 0.859 x picture, BT.601, cover-cropped), fit Y[frame] = gain * x + offset; the mean offset on the still
  pixels; the line's value at 30 (shadows) and 220 (highlights); whole-frame mean luma against the picture; the
  rule's two windows. First on task 1756's clips (woman, man), then pier. Note `ROWS card luma:` + the same to sulphur.
- Step 3: swap seconds beside the owner's agent's line of about 2 s.
- Taking the file is the serving project's decision; this task withdraws nothing.

## State (06:35 PST)

- Written: read1760.py. To write: job1760.sh (procs list), send1760.sh, stage1760.sh. Nothing staged, no job sent yet.
- Next: stage in-pier + scripts on the box, run `luma` on task 1756's clips under `ttp lock --cpu yyz2-d30u08`,
  queue part A's job under `ttp lock yyz2-d30u08` detached.
