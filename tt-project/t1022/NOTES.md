# t1022: low-res first 2 forwards (2/3) for 10Eros-Max v1.0 Turbo 10 s text at 4 steps

Cell: v1t, t2va, 1344x768, 243 frames, 4 forwards; table key (EROS_MAX_V1_TURBO, 72, 48, 84, 4).
Arm T of #1020 (MINIMAX_H3_LOWRES_STEPS=2, MINIMAX_H3_LOWRES_SCALE=2/3): 6.76 s a clip against 8.41 s (today's
default: no low-res, Sol on forward 4) and 8.91 s dense.

## Inputs (read only, from #1020)
- dense clips (job 349): /home/smarton/fasth3/data/t1020/out/1bdbeebd963c-ab/dense_s{0..19}.mp4
- arm T clips (jobs 395, 409): /home/smarton/fasth3/data/t1020/out/1bdbeebd963c-cause/T_s{0..19}.mp4
- T's rows: /home/smarton/fasth3/private/lowres-v1t-10s-20seeds/cause-T/tables.txt, bg rows <cause out>/bg.T.jsonl
- first blind pass: /home/smarton/fasth3/private/lowres-v1t-10s-20seeds/blind/cause-T-ratings.txt (rng seed 1023):
  T worse 7, same 3, dense worse 10. Its rater called side A the softer one on 15 of 20 pairs with the arm on A
  in 10: a side bias, so the pass is a weak instrument.

## Step 1 plan (CPU only), written 11:15 PST 11-29 before any look or rating
1. Watch seeds 1, 7, 8, 16, T beside dense: frame grids (same frames), the bgstab residual series at 12 and at 4
   frames apart, the frames around each burst of the series, a background crop held still by the fitted camera
   (strip over time and an x-t slice: straight lines = rigid background, wavy = swim), and for seed 8 the top and
   bottom bands in both clips. Stills under <sheet>/watch/.
2. Second blind pass on all 20 pairs: blind1020.py with rng seed 2022 (pass 2), and the same pairs with the sides
   mirrored (pass 2m) as a check on the side bias; one fresh opus rater a pass, sheets only, key kept apart.
3. Sheet /home/smarton/fasth3/private/lowres-first2-v1t-10s/index.html, the four seeds first.

## Rule for step 1, fixed before the look (a miss means: no device job, nothing lands)
The arm misses when any of:
- (w) on seed 1, 7, 8 or 16 the arm's background visibly swims (warps, breathes or shimmers against the fitted
  camera; a different but coherent camera or scene motion does not count), or it shows bands or seams that the
  dense clip of the same seed does not;
- (b) blind pass 2: the arm is the worse picture on at least 5 more pairs than dense is (first pass: 7 against 10,
  so -3), or clearly worse on at least 3 more pairs than dense is clearly worse; pass 2m is reported beside it and
  a pair counts as worse only when it is not the mirror image of a side preference (worse in both passes, or worse
  in one and same in the other);
- (c) a rater names warping, seams, bands or garbled detail in the arm only on a pair and my own look at that pair's
  clips confirms it (#1020's rule (iii)).
#1020's rules (i) and (ii) already hold for T on its 20 seeds (background +0.047 px against the 0.1 limit, imaging
+0.0131).
