# Task 1847: Flash 4-step text jobs, first forward at two-thirds size as a per-job key

State at 22:12 PST 12-13 (run 7214, after the 3rd compaction).

## Done
- Code commits to land (base origin/ltx-rt 721c4cfd08d2):
  - 7bc2bd60a895: cherry-pick of e22a55b68f4d (Flash asks its last low-res forward for the grid's own endpoint).
  - 616ae9fff066: Flash `_lowres_stage` override: a low-res first stage only on a text job of 4 forwards.
- Keys (existing ones, read per job from the environment): `MINIMAX_H3_FLASH_STEPS_JOB=4`,
  `MINIMAX_H3_LOWRES_STEPS=1`, `MINIMAX_H3_LOWRES_SCALE=2/3` (upscale bicubic by default).
  Off: keys unset or `MINIMAX_H3_LOWRES_STEPS=0`. Guard: start picture, last picture, reference or 6 forwards
  run full size whatever the keys say (request or worker).
- CPU tests (scratch/cpu-test.sh, build 7521c0d87053): 7 new cases pass on head; 6 of 7 fail on 721c4cfd08d2
  (the one that passes is the text positive control); both full files on head: 285 passed.
- Commit made with `SKIP=check-models-do-not-import-tests` (hook fails on origin/ltx-rt in an LTX file).

## Coordinator update 22:10 PST
- The note to sulphur goes as `ttp note --reply aa90276752852ba1`, answering four points: key name and values,
  the ltx-rt commit, the exact serve line, which other keys go beside it (MINIMAX_H3_FLASH_STEPS_JOB=4 yes;
  H3_SOL_DENSE_JOB=1 not needed from fd342a5f7f68 on).
- Broker job: the broker command ends 0 for the job script's own stop codes (75, 7; true code in an rc file);
  holder check reads only the head of each command line. Pattern: project-root commit 2332a72cf86b.

## Next
1. Device check on yyz2-d30u08 through its broker (drivers from tt-project/t1842, t1839, t1815):
   stage tree-616ae9fff066 with --link-dest against tree-721c4cfd08d2, ledger entry, one job at -t 600.
   (a) text s42 with keys = task 1839's arm clip; (b) text s42 no keys = its twin; (c) first + last s42 with keys =
   the twin of record; (d) voice reference with keys = without.
2. `ttp checks --target origin/ltx-rt`, `ttp slop`, ponytail review.
3. Land branch off origin/ltx-rt with the two code commits, `ttp push --detach`; landed note, serve line,
   reply to sulphur, SENT note, obligation receipt o917.
