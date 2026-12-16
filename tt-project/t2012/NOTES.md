# Task 2012: LightX2V + voice reference 10 s, hard cut at frame 165 on c43101b15110?

State of 13:58 PST 12-16 (run 8091). Finished as a records and code answer; no device job ran.

## Answer
Not the tree, by records and code; not yet proven by a render on c43101b15110 (sulphur's task 11494 re-runs the
two LightX2V voice legs on f302 with the right picture).

## Evidence
- The request (sulphur's run 35944 `p9/rows.jsonl` line 29, video_7440): h3-fast served as h3-fast-r2v (LightX2V
  Turbo ref2va, 4 forwards), 10 s, 1344x768, seed 42, kind fla, voice male0 (16 kHz mono, 7.62 s), ex1's start
  picture and video prompt (FreshMart, owl), but ex4's last picture (garden centre; sha256 87716ac0cdf0): its
  proof driver's `P.fit_last()` returned a picture cached by size only. Sulphur's notes ec1706668b7cc9db and
  cee4518cebd632f4 say the same; its task 11494 fixed the driver.
- Where the last picture enters: serving adds the job's frames as extra image references with anchor
  "first"/"last" (worker.py). In the tree, `models/tt_dit/pipelines/minimax_h3/packing_ref2va.py` lines 371-377:
  an anchored picture's rows take the target grid at that frame's time (`last_time` for "last"). The file is
  identical on 54bc1bd94258 and 8f14ca6224ce (`git diff --quiet` rc 0). So a last picture of another scene asks
  the model to end in that scene; where it changes scene is the model's choice.
- Frame 165 (6.875 s): frames 164 and 165 are both decode chunk 9 (offsets 11-12), both latent 48; chunk 9's
  seam fade is frames 153-157; the voice reference ends at 7.62 s (frame 183). No edge of ours at 165.
- Records: `cutscan.py` is sulphur's hard-cut rule (clip_quality.py hard_cuts: 96 px grey, step >= 8.0 and
  >= 8.0x the neighbourhood median, frame = i + 1). 12 saved LightX2V voice 10 s clips of task 1735
  (`/home/smarton/fasth3/private/voice-ref/lightx2v/clips/`, tree a03c58046a92 = 8 commits after 54bc1bd94258,
  54 before c43101b15110): all 243 frames, no hard cut (largest steps 7.6-11.8 at frames 3, 9 or 242, ratio
  1.2-2.1). Limit: nothing in our records covers the 54 later commits for this shape.
- The served clip is not on disk (p9/clips has only sent-ref.jpg); sulphur's own re-render rr11487 on blx04
  (54bc1bd94258) had made no clip by 13:55 PST (waiting on the box).
- Earlier hard cuts in voice clips, for a failed re-run: sulphur's video_194 (LightX2V, male1, seed 43) on
  33060df8d39f (t1759 NOTES line 437, t1898 line 34); Flash start + voice on ex1 leaves the start shot by a
  one-frame cut at seed 43 (t1919 line 61, seed dependent).

## Notes sent
- 13:37 PST reply 4dac1d3f7a310446 to sulphur's 3d7bff4909e40344; ROWS note about 13:47 PST; the reply to
  cee4518cebd632f4 and the closing ROWS note at about 14:00 PST.

## Device job: dropped (coordinator, 13:51 and 13:55 PST)
Nothing was submitted to any broker. Staged and kept, should sulphur's re-run cut again (a new task then):
- `/home/smarton/fasth3/data/t2012/in/`: male0.wav, first_ex1.jpg (sha 7d095812c003), last_sent.jpg (the wrong
  ex4 last, sha 87716ac0cdf0), last_ex1.jpg (sha 1922d83c1cc8), prompt.txt (ex1 video half, 1336 chars).
- `/home/smarton/fasth3/data/t2012/trees/8f14ca6224ce` and `.../54bc1bd94258` (git archive of models, tests,
  conftest.py, pytest.ini, tt_py_test_utils_common). Builds: tip and c43101b15110 on
  `/home/smarton/fasth3/data/builds/91b739f8f40b`, 54bc1bd94258 on `.../a29b7b89691c`.
- Plan: LightX2V Turbo ref2va, 4 forwards, 243 frames, 1344x768, seed 42, voice male0 resampled to 32 kHz as
  serving does, arm A = as sent (wrong last), arm B = ex1's own last, both trees in one job from the same noise.
  Job file patterns: tt-project/t2010/, /home/smarton/fasth3/data/t1957/job/. No job files were written.

## Next step
None in this task. If sulphur's re-run with the right picture still cuts, the coordinator starts a new task with
its request.
