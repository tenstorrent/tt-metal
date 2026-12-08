# Task 1519: ErosMax picture-referenced colour gain on pan clips

Question: does the picture-referenced colour gain (ltx-rt e1004b93bcb6, key
`MINIMAX_H3_CHROMA_PICTURE_REF`, on by default for ErosMax v1t two-pass start-picture
clips at 10 s 1344x768) make the background of clips with a moving camera read or look
worse than the same clip without it?

## Pass lines (written 2026-12-08 10:50 EST, before any clip of this task was opened; never rewritten)

1. Background-stability measure (tool: /home/smarton/fasth3/private/background-stability/TOOL):
   the key-on clip is not worse than its key-off twin by more than two key-off renders of
   one seed (seed 44) differ from each other. Read on swim_mean and on static_frac of the
   clip's own rows (`--one` per clip, and the pair row's ratio_own with the key-off clip in
   the dense place): |key on - key off| <= |key-off render 1 - key-off render 2| of seed 44
   for a miss to be called; "worse" means swim_mean higher or static_frac lower.
2. VBench background consistency: key on within 0.005 of the key-off twin (on - off >= -0.005).
3. By eye on the playable pair (key off left, key on right) and its frame-difference videos:
   no swim, no pulse and no colour step in the key-on clip that the key-off clip does not have.

Verdict: `PAN: holds` only if all three hold on all three seeds (42, 43, 44); otherwise
`PAN: misses <which line>` with the rows. A first-pass miss is reported, never dropped.
A number is quoted only after the difference videos and crops show the same thing.

## Plan (written before the first submit)

- Clips: ErosMax v1t (`/home/sulphur/models/v1/v1t.safetensors`), two passes as served
  (arm 2p: 8 small + 3 full forwards, LCM, learned upscaler), start picture of task 1487's
  pan request (case ex2, `ex2-first.png`, the beach-bar clip), 10 s 1344x768.
  Seeds 42, 43, 44: one clip with the key on (arm 2p) and one with
  `MINIMAX_H3_CHROMA_PICTURE_REF=0` (arm po) from the same noise; a second key-off
  render of seed 44 (the floor). 7 clips.
- Job count: 2 device jobs planned, 3 at most (the third only as the resume of a job that
  was preempted or ran out of its 570 s), each 600 s at most, preemptable, one model load
  per job. About 20 box-minutes planned, 30 at most.
- Box: blx04, through its broker, all clips there (both clips of every pair on the same box).
- Tree: ltx-rt e1004b93bcb6 (the commit that added the gain), on the t1140-land build.
- Driver: task 1482's driver at 4091f610860c with task 1487's two edits (arms 2o and po).
