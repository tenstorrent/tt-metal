# Task 2083: off-by-default key that evens out the 17-frame anchor step (notes)

## State (16:43 PST 12-17)
- Code: `models/tt_dit/pipelines/minimax_h3/anchor_fade.py` written (class `AnchorFade(height, on_frames)`).
  Still to do: `ANCHOR_FADE_ENV = "MINIMAX_H3_ANCHOR_FADE"` in policy.py, the hook at the end of
  `_decode_on_frames` in pipeline_minimax_h3.py (yuv420 only, key unset = today's return value), one CPU test.
- Drivers in scratch/: `run2083.sh <args>` (runs scratch/$PY through fasth3-cpu with build eead2da1685c),
  `proto2083.py <in.yuv> <out prefix>` (rows as one JSON line + `<out>.yuv`), `look2083.py <off> <on> <tag> <dir>`.
- Inputs: /home/smarton/fasth3/data/t2080/out/{b/frames/ctl-s42.yuv, hf/frames/hf8-s4[234].yuv, lx/frames/lx4-s42.yuv}
- Outputs: /home/smarton/fasth3/data/t2083/out/<clip>-on.yuv, rows-<clip>.json; pictures in
  /home/smarton/fasth3/private/anchor-step/.

## Item 1 rows (peaks on 17k of 14, lag-17, 2nd diff at 17k / elsewhere; rail | reel)
- flash-j432 off: 14, 0.949, 1.945/1.034 (1.88x) | 12, 0.853, 3.766/1.701 (2.21x)
             on : 0, 0.913, 0.494/0.959 (0.52x) | 1, 0.778, 0.707/1.548 (0.46x); Y-PSNR min 47.21 mean 55.05
- hf8-s42 off: 14, 0.941, 2.246/0.972 (2.31x) | 13, 0.872, 3.369/1.465 (2.30x)
          on : 0, 0.878, 0.569/0.898 (0.63x) | 1, 0.784, 0.667/1.33 (0.50x); PSNR min 47.4 mean 55.6
- hf8-s43 off: 14, 0.94, 2.271/0.97 (2.34x) | 13, 0.886, 3.584/1.496 (2.40x)
          on : 0, 0.861, 0.594/0.892 (0.67x) | 3, 0.651, 1.134/1.375 (0.83x); PSNR min 47.24 mean 55.56
- hf8-s44 off: 14, 0.957, 2.317/0.978 (2.37x) | 12, 0.883, 3.367/1.477 (2.28x)
          on : 3, 0.728, 0.671/0.905 (0.74x) | 1, 0.763, 0.747/1.346 (0.56x); PSNR min 46.91 mean 55.53
- lx4-s42 off: 13, 0.951, 1.318/0.779 (1.69x) | 12, 0.917, 2.9/1.378 (2.10x)
          on : 0, 0.939, 0.44/0.733 (0.60x) | 0, 0.923, 0.499/1.259 (0.40x); PSNR min 47.56 mean 56.45
- All five: 42 frames changed (14 marks x 3), every other frame byte-equal; about 41-43% of a mark frame's
  pixels edited. lag-17 stays high because the marks are now dips (less change than elsewhere).
- Look (Flash f17, f119): edits on the still background and the hedgehog's still belly; no ghosting or
  double edges on the moving head, arms, rabbit.

## Next
1. look sheets + crops + MP4 pairs for the other clips, then `ttp note "FIRST: ..."` + obligation receipt
   (`ttp obligation receipt o1133 "<evidence>" --milestone anchor-step-rows`).
2. policy key, hook, test, `ttp checks --tests <file> --base origin/ltx-rt`, code commit.
3. blx04 job (kit in tt-project/t2083/, from tt-project/t2080/drive2080.py ctl arm: key unset, then set).
4. slop, ponytail lane, `ttp checks`, land branch, `ttp push --detach`, landed note, result.json.
