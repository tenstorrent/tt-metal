# Task 2090: Flash going black (nobody listened). All times PST.

## Rules written 2026-12-18 08:25 PST, before any clip is opened (never rewritten)
- Black background: per raw frame (Y plane of the pipeline's yuv420 frames), BG = pixels where the first picture and the last
  picture both have luma > 24 and |first - last| <= 40 (static, not near-black in the pictures; the subjects that move are out).
  share = fraction of BG pixels with luma <= 24. A clip is BLACK when share > 0.50 on 12 frames in a row. Report k of N,
  the first frame of the first such run, the per-frame BG mean luma, and the frame the share first passes 0.20.
- Garbled dialog (rule, per clip, two recognizers): the line's words in order (LCS share of the script's words found in the
  transcript); garbled = below 0.7 by BOTH recognizers; invented words = transcript words not in the script, counted.
  Also level (peak, rms dBFS) and samples at full scale. A recognizer's text judges no word.
- Job: task ref2va (first + last + voice), job 432's pictures, prompt and voice, ref2va_bf16, 6 forwards, dense, 10 s 1344x768,
  seeds 42-61, kit /home/smarton/fasth3/data/t2090/kit (a copy of task 2089's), output /home/smarton/fasth3/data/t2090/out/r1.
- Settings source: router data is not on our host; note to sulphur 4caa28f0c1add720 asks for his ids/models/settings. Until it
  answers: served defaults of the Flash form (first + last + voice, 10 s, 1344x768).

## State
- 08:20 chain2090-r1 submitted (run dir chain2090-r1.log). Next: when rows exist, run scratch/black2090.py on the yuv files.
