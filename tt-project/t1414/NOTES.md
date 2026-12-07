# t1414 notes: a CPU stand-in for the old Eros card's post step on existing clips

Every row here is an EXPORT-STEP CANDIDATE. The 12-05 blur rule (raw export against TT Console's row less 0.3)
is not what this judges and is not rewritten.

## What was run
- Sources: served old Eros (h3-10eros, file q7a), hedgehog ex4 first+last-frame clip, 10 s 243 frames 1344x768,
  4 Euler forwards, seeds 42/43/44: the raw mp4s of task 1388 (`private/blur-olderos/twopass/clips/q7a-ex4fl-10-sv-s4X-raw.mp4`);
  seed 44 also from lossless frames (`data/t1388/out/q7a/q7a-ex4fl-10-sv-s44.yuv`); the card's CPU clip of task 1412
  (`private/blur-olderos/cardref/clips/cpu-card-olderos.lossless.mkv`, 39 frames); TT Console's clips
  (`/home/smarton/chat-run/cb/b1/ttc-s4X.mp4`, read only).
- Every arm and the control: the same decode and the same encode (libx264 veryfast crf 17 yuv420p, bframes=0, mbtree=0).
  Sources are never mixed inside one comparison.
- Arms: U `scale=1614:922:flags=lanczos`; A1/A2/A3 = U + `cas=strength=0.4|0.67|0.9:planes=1`; B1/B2/B3 = A + `noise=c0s=3:c0f=t`;
  B2g6 = A2 + `noise=c0s=6:c0f=t`; C = cas 0.67 at 1344x768; H = serving's `hqdn3d=0.0001:0.0001:6:4.5` (a base, not a candidate);
  HA2 = H then A2; HC = H then C.
- Scripts: `arms1414.sh`, `measure1414.py`, `table1414.py`, `sheets1414.py`, `pairs1414.sh` (CPU batches through `fasth3-cpu`).
- Script check before use: Console seed 44 detail 2.45 / 2.13 and flicker 2.073, served flicker 1.61 / 1.09 / 1.43, all as on record.

## Result (three-seed means; detail at frames 8 / 24 / 120, fur flicker, sign-text flicker)
- control (no filter)          1.17 / 1.44 / 1.16   1.484   0.526
- serving today (hqdn3d, H)    1.18 / 1.43 / 1.18   1.312   0.343
- TT Console as delivered      2.39 / 2.45 / 2.31   2.040   0.710
- U   x1.2 lanczos             1.12 / 1.35 / 1.10   1.499   0.519 (x0.99)   numbers hold, look no closer
- A1  + cas 0.4                1.49 / 1.79 / 1.49   1.608   0.590 (x1.12)   sign line fails
- A2  + cas 0.67               1.79 / 2.13 / 1.82   1.665   0.618 (x1.17)   sign line fails
- A3  + cas 0.9                3.65 / 4.15 / 3.95   2.059   0.838 (x1.59)   fur and sign lines fail
- B1/B2/B3 (+ grain 3)         fur 1.956 / 2.019 / 2.428, sign x1.64 / x1.70 / x2.11   sign line fails (B3 fur too)
- B2g6 (+ grain 6)             fur 3.566, sign x3.94, grain crawls
- C   cas 0.67, no upscale     2.02 / 2.43 / 2.05   1.666   0.627 (x1.19)   sign line fails; broken colours
- HA2 hqdn3d then A2           1.81 / 2.13 / 1.89   1.481   0.424 (x1.24 of H)   sign line fails against H
- HC  hqdn3d then cas 0.67     2.12 / 2.52 / 2.24   1.481   0.441 (x1.29 of H)   sign line fails against H
- The look (AI reading 2x crops, not blind): no arm brings the fur closer to Console's strands. A sharpen crisps spine
  and eye edges; cheek and chest fur stays a smooth gradient.
- The same pattern on the lossless seed-44 frames and on the card's own CPU clip (table blocks L44 and CARD).

Verdict: no arm passes. No note to sulphur.

## Beside the verdict
- HC and HA2 fail the sign line only against what serving delivers today (0.343). Against the raw export their sign flicker
  is lower (0.44 / 0.42 against 0.526) and under Console's 0.710, with fur flicker equal to the raw export's. HC's detail
  number reaches Console's, but the look does not get closer: the number rewards edge contrast, not strands.
- Arm C: `cas=strength=0.67:planes=1` fed straight from an mp4 or mkv decoder on ffmpeg 4.4.2 breaks the chroma planes
  (PSNR against the control: luma 44 dB, chroma 20 and 18 dB; green and blue bands). Clean from raw frames and when another
  filter sits before cas (HC: chroma 52 dB). The cause inside ffmpeg was not traced.
- Seconds added per 10 s clip (one run each, 4 threads, nice 19; control 1.09 s): U +0.57, A1 +1.04, A2 +0.97, A3 +1.34,
  B1 +1.47, B2 +1.32, B3 +1.53, B2g6 +1.74, C +0.37, H +0.01, HA2 +1.65, HC +0.63.
- File size of the 10 s clip (MB): control 6.7, H 5.8, HC 8.2, C 9.6, U 10.0, HA2 12.0, A2 13.5, A3 19.1, B arms 24-28, B2g6 46.3.

## Limits
Three seeds of one scene and one window; an AI look at stills; second-encode clips for the judged set; lanczos + cas is an
assumed stand-in for a closed GPU filter (RTX Video Super Resolution): no source says they match.

## Next step
None in this task. Open decision for the coordinator: whether HC is worth sulphur's own A/B (see result.json follow-up).
Data folder `/home/smarton/fasth3/data/t1414` ends with change #7651 (2026-12-20).
