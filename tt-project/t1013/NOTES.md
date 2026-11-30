# t1013: 20-seed check of the 10 s step cache on 10Eros-Max Non-Turbo (user msg 1613)

## Result (run 3709, 2026-11-29 evening PST): neither cell holds, nothing lands
Rule (fixed before scoring): per cell, mean VBench imaging delta over the 20 pairs >= -0.005 holds on numbers;
<= -0.010 misses on numbers; between, the look decides. In every case the worst three pairs are looked at: visible
softening, seams, doubled figures or a swimming background mean the cell does not hold.
- Text cell (10 s text jobs, camera prompts, 20 pairs = task 932's 5 + 15 new): imaging 0.6191 -> 0.6069, mean delta
  -0.0122 +- 0.003 (SE), -2.1%, lower on 16 of 20, worst -0.0398 (seed 1). Misses on numbers. Keeps full steps.
- Start-frame cell (10 s image jobs with a start frame, camera prompts, part b, 20 pairs): imaging 0.5835 -> 0.5779,
  mean delta -0.0055 +- 0.0018 (SE), -1.0%, lower on 15 of 20, worst -0.0242 (seed 18); sharpness -1.5%, lower on 17
  of 20. Between the two limits, so the look decided: blind same-frame crops at native resolution (`look/` in the sheet
  folder: crops, key, calls) of the four worst pairs (seeds 18, 4, 0, 6): full steps called sharper in 7 of 16, the
  cache in 0 (9 no difference); control on three median and three best pairs: 3 to 1 (8 no difference). The softening
  is slight and grows toward the end of the clip, but it is there. No seams, no doubled figures, no swimming background
  (ratio median 1.01, max 1.23, limit about 1.6). Does not hold. Keeps full steps.
- First+last-frame group (part a, still prompts, task 932's test, 20 pairs): imaging delta +0.00004 +- 0.0013, lower
  on 10 of 20: no softening there, and task 932's '2 of 5 softer' was noise on this group. For information only: since
  0e37c03133a the image default table covers start-frame requests only, a request with a last frame runs every step.
- Task 932's text result (5 pairs, mean -0.0216) overstated the size (its seeds 1 and 2 are the two worst of the 20)
  but not the direction.
- Clip time (steady clips): start frame 91.5 s -> 52.4 s with the cache (21-23 of 49 forwards reused), text 86.5 s ->
  51.3 s (21-22 reused), first+last frame 95.9 s -> 43.9 s (28 reused). Not a row of the 3.7 s table (50-step model).
- Sheet: `/home/smarton/fasth3/private/stepcache-nt-20seeds/index.html` (VERDICT.txt on top, tables.txt, numbers.json,
  side-by-sides of the worst three, median and best pair per cell, `look/index.html`).

## State
- Branch `ttp/t1013-20-seed-check-of-the-10-s-step-cache-on-` = origin/ltx-rt b4e392ce433, no commit of its own
  (`no_push`). The default-on commits made ahead of the result (d11671662c3 clean-ups, f760e198163 image entry,
  6a9cb0b21cf text entry, on c70e2d5810b) are kept under tag `archive/t1013-unlanded-defaults-6a9cb0b21cf`; they are
  stale: `step_cache_default` changed in 0e37c03133a (`keyframe_anchors`, start-frame requests only). The evaluated
  commit is tag `archive/t1013-eval-b8512e3204a`.
- If the user orders the start-frame default on anyway: one entry `video_latent_num_frames(get_num_frames(10)): "0.06276"`
  under `EROS_MAX_V1_NON_TURBO` in `MINIMAX_H3_STEP_CACHE_IMAGE_DEFAULTS` (policy.py), the policy test
  `test_step_cache_default_is_the_listed_weights_at_their_checked_lengths` asking `step_cache_default(50, ten, non_turbo,
  keyframe_anchors=("first",)) == "0.06276"` and `""` for text, `("first", "last")` and `("last",)`, then the head run
  (`setup1013.sh <sha>`, `chain1013e.sh <sha> 243 hi`), checks and push.
- Device chain: `run1013.sh b8512e3204a` = parts a, t, b (`chain1013e.sh`, 600 s preemptable blx04 broker jobs; job
  ids in `chain1013-e2e-<part>.results` / `.state`); rc `tt-project/state/runs/3605/chain1013.rc`. First job 296, last
  job 482 (seed 19 of part b); both ended with rc 0 (chain 18:13 PST, scoring 18:20 PST 11-29: 52 pairs scored).
  Jobs 380-408 of part b were cancelled before they started and made no clips. Scoring loop `score1013.sh`,
  rc `tt-project/state/runs/3605/score1013.rc`.
  `after1013.sh` (the head run on the stale heads) was stopped in run 3709 before it could start anything.
- Data: `/home/smarton/fasth3/data/t1013` (ledger #6637; `look/` holds the blind crops and their scripts); sheet
  folder `/home/smarton/fasth3/private/stepcache-nt-20seeds` (ledger #6638).
- Report in one command (tables, numbers.json, media, sheet):
  `tt-project/harness/bin/fasth3-cpu /home/smarton/fasth3/tt-metal/python_env/bin/python -I tt-project/t1013/report1013.py`

## The pairs
| part | what | pairs | plan |
|---|---|---|---|
| a | first+last-frame jobs, still prompts ex1/ex2 (task 932's 10 s image test) | 15 new (seeds 5-19) + ex2 seed 0 again | `plan.a` |
| t | text cell: camera prompts cam1-cam4 | 15 new (seeds 5-19) + cam1 seed 0 again | `plan.t` |
| b | start-frame jobs, camera prompts (what msg 1613 asked) | 20 (seeds 0-19) | `plan.b` |
Task 932's five pairs a cell are seeds 0-4 of parts a and t: `rows1013.py a932`, `rows1013.py t932`. The seed-0 pairs
rendered again match task 932's clips exactly (PSNR inf), so its clips stand for today's code.
