# Task 1552: ErosMax colour at 15 s (1344x768 and 768x768), square and portrait

Branch `ttp/t1552-erosmax-colour-at-15-s-1344x768-and-768x`, based on origin/ltx-rt 84df873aec96. Obligation o569.
Order: message id 3815. Takes up follow-ups 16202, 16203, 16204 of task 1520.

## Go-ahead rule (written 2026-12-08 19:53 EST, before any clip, row file or sheet of task 1520 was re-read in this task; never rewritten)

Decision of the coordinator (19:50 EST 12-08) under the user's standing rule (message id 3135). Line 1 of task 1520
(whole-frame chroma magnitude within 0.98-1.02 of the start picture at frames 0, 8, 24, 120 and last, every seed)
stays as written; its misses are reported with their numbers beside every listing.

As-is listing (cells square-asis, 15s-asis): a shape is listed with the trims as they are when, on the 16x16 blocks
that still show the start picture (tool still1520.py of task 1520: mean abs luma difference to the picture <= its
frame-0 value + 2 grey levels),
- square 768x768, per length: at frames 0, 8 and 24, trims on is nearer 1.00 than trims off on every pair (three
  seeds) of that length, and no trims-on value is under 0.98;
- 15 s 1344x768: the same at frames 0, 8, 24, 120 and last, on all three seeds.
"Nearer 1.00" means |on - 1| < |off - 1| at that frame of that pair. A frame where no block still shows the picture
(share 0) has no value and cannot meet the rule: it counts as not met.

Gain-by-frame (cells gain-by-frame, 15s-rise, portrait-fade):
- Stop check, before any device job: per shape, the curves of the three seeds (on blocks that still show the
  picture, at line 1's frames) may not differ by more than the width of the 0.98-1.02 band (max/min <= 1.02/0.98 =
  1.0408 at every frame of line 1). If they do, no single curve can pass: nothing is built for that shape; rows and
  a proposal with playable pairs instead.
- 15s-rise and portrait-fade land when line 1 holds, read on blocks that still show the picture, at every frame of
  the line on three seeds (0.98-1.02). Whole-frame line 1 is reported beside it.
- Luma planes byte-equal on every pair (the trims change chroma only). Shapes already on ltx-rt keep byte-equal
  output (tested).

## State
- 19:53 EST: nothing read yet beyond task 1520's NOTES.md summary.
