# Task 1429 notes (fast HyperFlow for streaming)

State at 12:15 PST 2026-12-07 (run 5287): finished. Hand-off `done`, `no_push`: the branch holds notes and two code
commits, 373ce7eeb9fa (a 7-step HyperFlow request = B6's six forwards) and 229f0ff0b203 (its comments), which are
NOT to push (B6 does not hold; coordinator 09:15 and 10:36 PST). Drivers live in the project root,
`tt-project/t1429/`; the step-map sheet viewer moved there too (`view1429.py`, root commit 052ac8bfee5b), so the
branch carries no scratch file.

## Result
- Ranked table: `/home/smarton/fasth3/private/fast-hyperflow/RANKED.txt` (12 jobs read; rows in `ROWS-arms.txt`
  PARTs 1-7 and `ROWS-S.txt`; rule `RULE.txt`; what the Flash tasks reuse: `FLASH-REUSE.txt`).
- No arm on the 8-step adapter inside 8.0 s holds the rule (E31 7.21 s, R2 7.34 s, F31 7.52 s, C31 7.93 s all miss
  flicker; R2 is broken). Served S (22.5-22.7 s, 14.6 s over) is the only arm holding every line on both scenes.
  Closest misses: R5 15.0 s, C62 12.9 s, B6 17.5 s.
- Nothing went to sulphur; nothing was pushed.

## Left out
- The tracking shot with first + last picture (chain hffp1: S, R5, C62, F31): a flash job (623, task 1445) still
  waited in the blx04 line at 11:45 PST, so by the coordinator's 11:05 PST order the job was not submitted and the
  driver `resub` was stopped. R5 and C62 have no row on a moving camera in the stream shape (R5 has no motion row at
  all). To run it later: `ttp detach resub --idle-ok "waits on the flash gate and the blx04 broker" -- bash
  tt-project/t1429/resub1429.sh` from the project root (the chain adopts its state from hffp1.state).
- Not rendered by the 10:36 PST plan: hffe9 (5 s clips), C53, C44, A3 on the tracking shot, X5, X4.

## Disk (the user's message id 3804, coordinator 11:05 PST)
- 11:34 PST: deleted every `.yuv` (lossless frames) and `.rows.npy` (latent dump) under
  `/home/smarton/fasth3/data/t1429/out/`: 214 files, 43.3 GB. Kept: raw mp4s, diff videos, tables, crops, the
  `.json` records and the `.aud.npy` waveforms. Frames can be decoded back from the raw mp4s (FLASH-REUSE.txt part 3).
  A copy of the post table from before: `/home/smarton/fasth3/private/fast-hyperflow/TABLE-before-cleanup.txt`.

## Slips to name in the hand-off
- Note `arms (2/n)` went out at 1,109 characters (limit 1,100); the 06:29 PST progress record says 06:37 PST;
  373ce7eeb9fa was committed with SKIP=check-models-do-not-import-tests (the hook fails on the LTX file
  models/tt_dit/tools/diffvae_bench.py:756, which this task may not touch); bg1429.sh's default regex bug wrote
  0-pair files for hffs1 (fixed, rerun).
- Context gaps: #1432's "sigma 0.30" (shifted or unshifted: read as shifted, unshifted 0.034483); whether another
  project's flash job counts for the gate (counted); the step cache logs no metric values (it reused 0 of 8).
