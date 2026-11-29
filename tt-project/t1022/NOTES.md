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

## Run 3673: rule (c) after passes 2 and 2m (written 12:50 PST 11-29, before pass 3 was rated)
Rules (w) and (b) hold (numbers below). Rule (c) as written above is met on seed 6: rater 2m named the woman's
face smeared in the arm, and the clips confirm it (look/s6.T.face.jpg: the arm's small face is blurred, then
garbled at frames 195 and 218; look/s6.dense.face.jpg: soft but whole). The same rule turned round is met by
dense: raters named garbled or warped detail in dense only on seeds 1, 4 and 7 (seed 7 in both passes). So (c)
as written cannot tell an effect of the arm from the model's own rate of garbled detail: dense would miss
against the arm by it. The spec's own miss rule (the four seeds, and "#1020's rule", whose (iii) is on the
worst, median and best pairs by imaging: seeds 2, 3, 5 for T) holds.
(c) is not dropped: it is tested once more on fresh sheets with both sides counted alike. Pass 3 and its mirror
3m (full1022.py): whole frames at 0.78 of the clip (the crop sheets show 27% of the frame; 0.78 is near seed 6's
garbled face, which counts against the arm), two fresh raters, keys kept apart. Fixed before they rate:
- (c2) the arm misses when garbled, smeared or warped faces, hands, objects or structures (sign text apart) are
  named in the arm only on at least 3 more seeds than in dense only, or in both passes on at least 2 more seeds
  than dense; or when the arm is the worse picture on at least 5 more seeds than dense. A seed counts when named
  in both passes, or in one and same in the other; opposite namings are a side preference and count for neither.
If (c2) holds, the arm goes on to step 2, and the hand-off, the note to sulphur and the sheet say that (c) as
first written was met on seed 6. If (c2) misses, the arm misses.

## State at the hand-off of run 3673 (13:20 PST 2026-11-29): step 1 HOLDS, step 2 waits on blx04

Step 1 verdict: the arm holds (stills, crops and numbers, by AI, not playback).
- (w) seeds 8, 16, 1, 7 clean. Seed 8's bands: only in bgstab's 12-frames-apart map of the arm (0.172 -> 0.481 px a
  frame); gone 4 apart (0.243 -> 0.226). Cause: the one-jump match slips on the arm's faster pan (10.0 against 9.1 px
  a frame) over repeating book spines. Followed points: h12 0.118 -> 0.101, epi8 0.326 -> 0.310, loc24 1.32 -> 1.17.
  Seed 16 the same (12 apart 0.119 -> 0.771, 4 apart 0.235 -> 0.296; epi8 0.289 -> 0.299).
- (b) pass 2: arm worse 3, same 12, dense worse 5 (clearly: dense 1, arm 0); pass 2m: 5 / 11 / 4 (none clearly).
- (c2) pass 3: arm worse 4, same 8, dense worse 8 (clearly: dense 2); pass 3m: 3 / 10 / 7 (clearly: arm 1, dense 3).
  Per seed: arm 3 (s9, s15, s18), dense 8, same 6, side 3. Artifacts arm only s9, s18; dense only s4, s5, s6, s7, s11,
  s12, s13, s14; in both passes arm s9, dense s5. Miss = false. Rule (c) as first written was met on seed 6: disclose.
- Sheet: /home/smarton/fasth3/private/lowres-first2-v1t-10s/index.html (sheet1022.py html <folder> rebuilds it; it
  takes step 2's part from <folder>/step2.html).

Piece 1 (the table entry): commit 4dd5215c522ca005507889234727e1adc3a0d9cb on ttp/t1022-..., base origin/ltx-rt
0177141a772. 8 added lines. Host tests: six-file suite 257 passed, 1 skipped; the lowres test file 42 passed (on the
base pipeline: 1 failed, the new param). `ttp checks --target origin/ltx-rt` rc 0 (state/runs/3673/checks.out).
Ponytail: pass (state/runs/3673/ponytail.json, names the full sha). Its note: lowres_default_requests() returns
nothing on ref2va pipelines, so a 10 s 4-step text job served by a ref2va process builds its low-res programs on the
first request (older code): say so to sulphur, follow-up.
NOT pushed yet: it waits for arm A's device check.

Step 2, running detached from run 3673 (both survive the run):
- chain1022 (chain1022.sh 4dd5215c522 first2): one blx04 job, arms A (no switch, seeds 0,1,2,3,5,7,8,16) and S
  (H3_SOL_COUNT_LOWRES=1, 20 seeds). rc file state/runs/3673/chain1022.rc, results chain1022first2.results, job log
  /home/smarton/fasth3/data/t1022/out/4dd5215c522c-first2/batch/run.log. At 13:13 PST still refused (try 9): t1013's
  job goes first. Exit 7 = out of time or preempted: the chain resubmits and resumes.
- post1022 (post1022.sh <chain rc> 4dd5215c522c): waits for the chain, writes <out>/A.txt (path proof of A and S,
  close1022.py against job 409's clips, timing table) and <out>/A.ready, then S's blind sheets
  (blind/passS, passSm: centre crops; passSf, passSfm: whole frames; keys /home/smarton/fasth3/data/t1022/blindkeys/)
  and score1022.sh -> <out>/rows.S.txt, bg.S.jsonl, score.S.log, score.S.rc, sheet <sheet folder>/sol/.
  rc file state/runs/3673/post1022.rc. Probe: probe1022.sh [A|S].

Next wake (standard tier; O=/home/smarton/fasth3/data/t1022/out/4dd5215c522c-first2):
1. cat $O/A.txt. Failed job: quote the last 20 lines of $O/batch/run.log and its first error line.
2. Arm A passes when: proof rc=0 (2 of 4 forwards low-res, the other 2 dense, no switch set), its clips are close to
   T's of the same seeds (close1022.py's lines; say how close), clip time about 6.76 s (timing table).
   Then: git fetch; origin/ltx-rt still 0177141a772? (else rebase, rerun host tests, checks and ponytail on the new
   head). `ttp push --detach`; once landed `ttp note "landed: <sha> ..."`,
   `tt-project/harness/bin/fasth3-gap-row low-res <saved s> <sha> 1022`, `ttp note --to sulphur` (verdict, commit,
   clip time, numbers, sheet, off switch MINIMAX_H3_LOWRES_STEPS=0, reaches users only once sulphur drops its
   per-request switch for this cell, rule (c) met on seed 6 and why (c2), the ref2va warm-up note; [Authored by AI]),
   `ttp obligation receipt o93`.
3. Arm S: proof line in A.txt (only forward 4 sparse), $O/rows.S.txt, sheet sol/. Blind raters (4 subagents, one a
   pass, ratings to blind/<pass>-ratings.txt in the line format of pass3-ratings.txt; never show them the keys),
   tallies: tally1022.py's way for passS/passSm, `tallyarm1022.py <blind> passSf passSfm S` after copying the keys to
   blind/<pass>-key.json. Judge by #1020's rule (i)-(iii) + audio. Holds: piece 2 = own commit making this cell count
   its low-res forwards for Sol by default (test, checks, ponytail, push, notes, gap row). Misses: numbers + note.
4. step2.html into the sheet folder, `sheet1022.py html <folder>`; result.json with the Return items.

The final hand-off must also carry (spec's Return): run 3671's actions outside its folder (it made tt-project/t1022/
with NOTES.md, watch1022.py, xt1022.py and /home/smarton/fasth3/private/lowres-first2-v1t-10s/watch/ with stills,
series files and run.log; the rest were reads; none repeated; xt1022.py was never run); a self_check line (host test
ids, checks rc 0, ponytail pass and its ref2va warm-up note); cells v1t-t2va-10s-4-first2 and
v1t-t2va-10s-4-first2-sol; that all looks are by AI on stills, crops and numbers; that rule (c) as first written was
met on seed 6 and why (c2) replaced it; ledger entries #6695 (data folder, ends 12-06) and #6696 (sheet folder, ends
12-13); the gap line (8.41 s today, 6.76 s with piece 1, target 3.7 s; piece 2 about 0.29 s more, estimated from
#1020's sparse forward 1.486 s against 1.78 s dense); follow-up: lowres_default_requests() on ref2va pipelines.

## Run 3685 (14:03-14:25 PST 2026-11-29): piece 1 LANDED; arm S's look, and one more pass fixed before it is rated
Piece 1: job 438 ran arm A on 4dd5215c522 (9 clips, low-res on 2 of 4 forwards, both full-res forwards dense, no switch;
8 of 8 files byte-identical to job 409's T clips; 6.73 s a clip). Pushed to origin/ltx-rt at 14:03 PST. Notes: landed
note, gap row (low-res 1.68 s, tp-commit b80aff05398), sulphur note 6e6158c2d2b68685, o93 progress.
Arm S (job 438, 20 seeds, Sol on forward 4 only, 6.20 s a clip). Blind passes against dense, unblinded
(tallycrop1022.py <blind> passS passSm S; tallyarm1022.py <blind> passSf passSfm S):
- crop passes: passS arm worse 6, same 10, dense worse 4 (clearly: arm 1, dense 0); passSm 7 / 7 / 6 (none clearly).
  Per seed: arm 8, same 5, dense 7. Rule (b) holds (+2 and +1 against the limit of 5; clearly +1 against 3).
  Artifacts named in the arm in BOTH passes on 5 seeds (s6, s10, s15, s16, s17), in dense in both on 3 (s1, s4, s7).
- whole-frame passes: passSf arm worse 2, same 16, dense worse 2; passSfm 4 / 9 / 7. (c2): arm only s9, s10, s15, dense
  only s6, s13, s14; in both passes arm s9, dense none; worse arm 3, dense 6. Miss = false.
- My look at the named seeds, dense | T | S at the sheets' own crops (sol/look/s<N>.tri.jpg, tri1022.py): on s10
  (painted figures), s15 (copper pot, ticket over the face), s16 (board text, fanlight) and s19 (small face) S shows
  what T shows: the scene of the low-res stage, not Sol. On s17 S's face at frame 145 and the kiosk at 218 look a
  little worse than T's.
- Sharpness S against T (same scenes): mean +1.2%, median +0.8%, worst -2.0% (s6), lower by over 1% on 4 of 20.
The crop passes against dense cannot tell Sol's effect from the low-res stage's (already landed) or from the raters'
spread (T's own crop passes named artifacts in the arm in both passes on 0 seeds, on the same scenes). So one more
pair of mirrored crop passes, S against T directly (same scenes, so a difference is Sol's): passST and passSTm
(blind1020.py and blind1022.py on a folder where T's clips stand under dense's names; keys in blindkeys/), two fresh
opus raters. Rule fixed now, before the sheets are made or rated:
- (st) arm S misses when in passST/passSTm S is the worse picture on at least 5 more seeds than T (a seed counts when
  named in both passes, or in one and same in the other), or clearly worse on at least 3 more seeds than T in a pass,
  or artifacts are named in S in both passes on at least 2 more seeds than in T in both passes.
S lands only if (b), (c2), (st), #1020's (i) background and (ii) imaging and the audio check all hold.
