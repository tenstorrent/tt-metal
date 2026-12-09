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

## Step 2-3, the commit and the test

Code commit 828ec9e4c52e275f617602dd4e22919456a21c32 (on 5c9369c8e26e, the ltx-rt tip at 22:02 and 22:20 EST):
`chroma_ramp.py` order `[[0, 13, 10, 7], [11, 6, 1, 12], [5, 8, 15, 2], [14, 3, 4, 9]]`, and the test
`models/tt_dit/tests/models/minimax_h3/test_decode_order_minimax_h3.py::test_a_trimmed_frame_has_the_mean_chroma_of_all_its_pixels_at_every_second_pixel`.
On the base dither: `1 failed in 3.27s`; with the change, it and the neighbouring trim test: `2 passed in 4.94s`.
The commit skipped one pre-commit hook (`SKIP=check-models-do-not-import-tests`): it fails on
`models/tt_dit/tools/diffvae_bench.py:756`, an LTX tool this change does not touch (LTX work is stopped).

## Step 4, replay (CPU, blx04's decoded frames; OLD = 5c9369c8e26e, NEW = 828ec9e4c52e, export = ltx-server 2940cbbdd, stride 2)

Drivers: `tt-project/t1572/recompute1572.py`, `run1572.sh` (commit c87d824ad7d7). Output:
`/home/smarton/fasth3/private/erosmax-colour/t1572/` (`rows/<name>.json`, `fourway-<name>.png`,
`crops-<name>-<window>-f<8|24>.png`; `rows/pre-luma/` holds the first run's JSONs, before the luma stats).

Colour against the start picture, trim + export, old -> new:

| cell | seed | frame 8 | frame 24 | frame 120 | last |
|---|---|---|---|---|---|
| 10 s 1344x768 | 42 | 0.964 -> 0.997 | 0.957 -> 0.989 | 0.967 -> 0.998 | 0.972 -> 0.998 |
| 10 s 1344x768 | 43 | 0.969 -> 0.994 | 0.969 -> 0.993 | 0.970 -> 0.993 | 0.974 -> 0.996 |
| 10 s 1344x768 | 44 | 0.969 -> 0.993 | 0.969 -> 0.992 | 0.986 -> 1.003 | 0.986 -> 1.007 |
| 15 s 1344x768 | 42 | 0.967 -> 1.004 | 0.963 -> 0.987 | 0.962 -> 0.981 | 0.946 -> 0.948 |
| 15 s 1344x768 | 43 | 0.974 -> 0.989 | 0.977 -> 0.996 | 0.968 -> 0.990 | 0.970 -> 0.967 |
| 8 s 768x768 | 42 | 0.958 -> 1.003 | 0.927 -> 0.929 | 0.930 -> 0.945 | 0.971 -> 0.982 |
| 8 s 768x768 | 43 | 0.960 -> 1.001 | 0.947 -> 0.988 | 0.966 -> 0.975 | 1.050 -> 1.065 |
| 8 s 768x768 | 44 | 0.958 -> 0.997 | 0.940 -> 0.942 | 0.879 -> 0.897 | 0.951 -> 0.959 |

(15 s seed 44: in the rerun, see the JSON. On the 8 s 768x768 and late 15 s frames the camera moves and the
picture is no longer the scene: export alone reads the same there, e.g. 8 s seed 44 off+exp 0.983 0.962 0.884 0.953.)

- trim alone, new against old: largest difference over ALL frames 0.00007 to 0.00015 (rule (b): 0.003).
- Y plane of the trim's output: byte-equal old against new on all nine clips (`y_equal["new==old"]`).
- Y plane after the server's export: NOT byte-equal old+exp against new+exp, at most 1 grey level, mean
  |difference| 0.012 to 0.061 on the five clips read so far. Cause, from ltx-server 2940cbbdd `ToneHold._hold_bands`:
  its `ok` mask counts a pixel only where Y, Cb and Cr are all near the picture's, so a chroma change moves which
  pixels set the luma band offsets. off+exp differs from both in the same range. This is the server's layer.
- stride-2 read minus all-pixel mean, chroma code values, frame 8: old -0.37 to -0.52 (from start (0,0)), new within 0.09
  from every one of the four starts.
- still-pixel flicker, 10 s seed 44 (fl_still, grey levels; old -> new): sign Y 0.6501 -> 0.6501, Cb 0.3933 -> 0.3954,
  Cr 0.4408 -> 0.4413, RGB 1.1068 -> 1.1077; leaves Y 0.5711 -> 0.5711, Cb 0.3201 -> 0.3205, Cr 0.3177 -> 0.3181,
  RGB 0.9308 -> 0.9310. After export: sign RGB 1.1310 -> 1.1282, leaves RGB 0.9458 -> 0.9428.

## Next step (as of 22:50 EST)

1. `ttp detach --check $TTP_RUN_DIR/replay1572b.rc` (rerun of the three 10 s pairs and 15 s seed 44 with luma stats).
2. Look at every four-way sheet and crop for pattern or banding (rule (f)); then `ttp note "FIRST: ..."`.
3. All six hold: `ttp checks --target origin/ltx-rt`, the ponytail lane on `git diff 5c9369c8e26e..828ec9e4c52e`,
   re-fetch origin/ltx-rt, land branch, cherry-pick 828ec9e4c52e, `ttp push --detach`, `ttp note "landed: ..."`.
4. One note to sulphur (step 6), then result.json.
