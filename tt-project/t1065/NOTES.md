# t1065 notes (final state, 20:56 PST 2026-11-30)

Task: FastH3 task #1065, the Mystic stream clip's time split (10 s, 4 s) and fewer dense forwards. Nothing lands
(`no_push`: measurement and look only). The task is done; nothing is running.

## What was done
- Step 1 (code reading) posted. The per-request switch is FastH3 task #1070's (`H3_SOL_DENSE_STEPS_JOB`): not built here.
- Step 2, device: blx04 job 787 (s10, 15 clips) and job 790 (s4, 12 clips), both clean. 2 device jobs allowed, 2 used.
  Output: /home/smarton/fasth3/data/t1065/out/9cf21b09f31b-<s10|s4>/ (results.jsonl, events.jsonl, clips, frames/, audio/).
- Step 3, split notes posted (s10 19:37 PST, corrected 19:42 PST; s4 19:47 PST). Tables: split-s10.txt, split-s4.txt
  (regenerated 19:50 PST with the right cause of the 4 s one-offs; the posted s4 note's cause for ddds ca-s6 was wrong).
  - 10 s: ddds 9.06 s steady (3 clips), ddss saves 0.52 s, dsss 0.95 s. One-off: ddds c1-s42 13.89 s (21 programs, prompt encode).
  - 4 s: ddds 3.92 s steady (2 clips), ddss saves 0.03 s (0.11 s in the forward), dsss 0.22 s. One-offs: ddds c1-s42 4.39 s
    (21 programs, prompt encode) and ddds ca-s6 9.89 s (20 programs in forwards 1 and 4: its 36757 packed rows run in the
    36864-row rung, the other clips in the 38912-row rung; it was the first clip of that rung in the process).
- RULE.txt written 19:26 PST before any clip was rendered. Never rewritten.
- Windows placed on the control's frame-100 stills before any measure: windows.json (10 s and 4 s), stills in place/.
- Lossless exports of all 27 clips: /home/smarton/fasth3/data/t1065/lossless/. /v1 exports: private folder clips/.
- Step 4 measures (step4-1065) ended STEP4_OK 20:32 PST. VBench (vb1065, 24 clips through fasth3-score) ended 20:56 PST.
- Look on stills (rule check 8) done 20:50 PST, by AI, nobody played the clips: look1065.py wrote look/ in the private
  folder; look.json says holds for the 4 cells. Chunk join positions are not on record, so only the frame-jump measure
  (look/jumps.json) speaks for them.

## Result by RULE.txt (page stage of 20:56 PST; /home/smarton/fasth3/private/streaming/dense-steps/RESULT.txt)
- dense2-10s (ddss, `H3_SOL_DENSE_STEPS=2`): pass on 4 pairs; saves 0.52 s a clip (9.06 s to 8.54 s).
- dense1-10s (dsss, `=1`): MISS on check 1 only (shimmer worst tenth 0.1467 to 0.1485, N 0.001, higher in 3 of 4: 1.2%);
  saves 0.95 s (9.06 s to 8.11 s). Reported as a miss; goes to the user as a proposal with the pairs.
- dense2-4s (ddss): pass on 4 pairs; saves 0.03 s (3.92 s to 3.89 s).
- dense1-4s (dsss): pass on 4 pairs; saves 0.22 s (3.92 s to 3.69 s).
- The answer for the user's chat: ANSWER.md (result.json `message` of run 3890 is this text).

## Left for others
- The per-request preset (`H3_SOL_DENSE_STEPS_JOB`) is FastH3 task #1070's; a default-on change for a passing cell is a
  follow-up named in the hand-off, not done here. Nothing in serving was changed.
