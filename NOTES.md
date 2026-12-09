# Task 1572: ErosMax chroma ramp trim, a dither that reads even under stride-2 sampling

Order o569 (message id 3815). Base and old arm: ltx-rt 5c9369c8e26e (the tip at 22:02 EST 12-08, unchanged
chroma_ramp.py and policy since task 1565 read it).

## Pass rule (written 22:20 EST 12-08, before any clip of the new dither; never rewritten)

All six must hold for a landing on ltx-rt:
(a) trim + export inside 0.98-1.02 at frames 8 and 24 on all three seeds (42, 43, 44) of the 10 s 1344x768 cell,
    and at frame 8 on the 15 s 1344x768 and 8 s 768x768 cells (seeds 42-44);
(b) trim alone within 0.003 of the current tip's trim alone at every read frame (0, 8, 24, 120, last);
(c) the Y plane byte-equal, old against new;
(d) the test passes and fails without the change;
(e) still-pixel flicker of the sign text (1150,300,192) and the leaves (0,270,192) on the 10 s seed 44 clip not
    above the old by more than 0.02 grey levels;
(f) no pattern or banding in the 2x crops.
Any miss: no landing; hand off blocked with the rows and playable old/new pairs.

Measure: colour = mean chroma magnitude of a frame over the start picture's (8 px chroma border left out), on
blx04's saved decoded frames replayed on CPU. Export = ltx-server 2940cbbdd `ToneHold` band hold + `pin_first_frame`.

## Step 0, stray files of run 5942 (task 1565)

- `/home/smarton/fasth3/data/t1520`: nothing of run 5942 (it started 21:14 EST). No file there has a change or
  modify time after 21:10 EST; the newest are task 1520's own from 21:02 EST. It only read `frames/` and `out/v1t/`.
- `/tmp/t1565-h3-main.py`: gone; run 5942 removed it itself (`rm -f` in its log), no process names it.
- pages folder `/home/smarton/fasth3/private/erosmax-colour/t1565`: 1565's results (rows/, rows-sheets/,
  fourway-*.png, trims-*.png, table.txt, check1565.json). They stay: this task's old arm is read against them.
- Mine: `/tmp/t1572-h3-read.py` (a read copy of the server's h3.py), removed in the same step.

## Step 2, the order

Bayer `[[0,8,2,10],[12,4,14,6],[3,11,1,9],[15,7,13,5]]`: the four stride-2 subsets hold levels {0,1,2,3},
{8,9,10,11}, {12,13,14,15}, {4,5,6,7}: means 1.5, 9.5, 13.5, 5.5 of 15, so the subset the server reads (offset 0,0)
rounds 0.375 code values low.
New `[[0,13,10,7],[11,6,1,12],[5,8,15,2],[14,3,4,9]]`: subsets {0,5,10,15}, {2,7,8,13}, {1,4,11,14}, {3,6,9,12}
(the spec's example sets), each sums to 30; every wrapped 2x2 block, row and column sums to 30 too.
`scratch/dither_search1572.py`: 8 such orders with level 0 at the top left, all at the same spread
(void-and-cluster energy 10.70; Bayer 7.93; `scratch/dither_search_wide1572.py`: no order with these subsets is
lower, with or without the 2x2-block condition).
