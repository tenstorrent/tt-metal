# t1657: the rule for the job with the serving callbacks (written 2026-12-09 about 12:00 EST and committed 12:01 EST in f45b9449f667, before the job; the heading first said 12:15, a wrong clock reading)

Job: ErosMax two passes (8 small + 3 full), 10 s, 1344x768, start picture ex4, tree 48f9f6a47a13, one process on
blx04's device, arms as blocks (an untimed clip opens each block, two open the process), then seeds 44, 42, 43:

| arm | frames callback (on_video_frames)                   | MINIMAX_H3_CHROMA_RAMP_TRIM | stands for |
|-----|-----------------------------------------------------|-----------------------------|------------|
| K   | none                                                | 0                           | job 485's arm K, the twin |
| S7  | ltx_server f24efa8d53ce's StreamedEncode.feed       | 0                           | the 12-07 request (no trim in tree c66a4ba22f62, no band hold) |
| S9  | ltx_server 7e905fb9e66c's feed (band hold per frame) | 0                           | the 12-09 request as served (its request_env sets the trim off where its band hold runs) |
| T7  | the 12-07 feed                                      | unset (trim on)             | the tree's trim around a serving callback |

The callback is the release's own code, built as H3PipelineAdapter._stream builds it for this job; ffmpeg is
replaced by cat (queue and writer thread real, no encode load on the host).

The measure: D = the median over an arm's three timed clips of the decode's seconds (`total` of the tree's VAE
decode profile); `blend` (the wait for the hand-out thread) is given beside it.
For scale: the served decode went from 1.13 s to 2.48-2.54 s (+1.35 to +1.41 s; blend 1.45 s on 12-09) and the clip
from 14.2-14.5 s to 15.2-15.5 s (+0.9 s). In job 485 the three clips of an arm were within 0.007 s of each other in D.

The rows count only if all of this holds:
- seed 44 in K, S7 and S9 gives frames with video_sha f09313190279729c (job 485's arm K) and in T7 6b06e62099f63d6d
  (job 485's arm A): bytes equal to the twins, with the callback or without;
- every timed clip ran two passes with 11 forwards;
- S9's rows say band_hold true, S7's and T7's false, and no row says the encode broke.

The rule:
- The trim is named when D(T7) - D(S7) is 0.45 s or more (half the served rise of the clip).
  The trim is cleared when D(T7) - D(S7) is 0.30 s or less. Between the two: neither, said as such.
- The server's band hold is named when D(S9) - D(S7) is 0.45 s or more; it is cleared when that is 0.30 s or less
  (then the CPU model of scratch/consumer_bench.py is wrong and neither layer explains the served rise).
- Whatever T7 reads, the trim can only be the cause of the served rise if it ran in the served request: the serving
  project's answer to question 2 of note b1267f456664a10d decides that. T7 then reads what the trim costs where
  serving lets it run (option b of that note).
- Each row carries the 1-minute host load. A comparison whose two arms' median loads differ by more than 10 is
  marked weak. No retake follows by itself: the task has three device jobs and this is the second.
