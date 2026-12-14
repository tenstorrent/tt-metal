# Task 1823 notes (Flash: a 4-forward job runs every forward dense)

State at 19:35 PST 12-13 (run 7155):
- Code commit ec4e4c36866e on origin/ltx-rt 29a2f8f5d5cc: the Flash pipeline file (+11) and its test (+45).
- CPU test: `scratch/pytest.sh $PWD models/tt_dit/tests/models/minimax_h3/test_flash_minimax_h3.py -k "4_forwards_runs_every" -q`
  passes on the head (whole file 87 passed); with the base's pipeline file it gives 6 failed, 6 passed (the six 4-forward cases).
- `ttp checks --target origin/ltx-rt`: 4 checks passed on ec4e4c36866e (run folder 7155, checks.log).
- Commits were made with `SKIP=check-models-do-not-import-tests` (the hook fails on models/tt_dit/tools/diffvae_bench.py:756,
  untouched and the same on origin/ltx-rt).

Records to compare with (task 1801, /home/smarton/fasth3/data/flash-4step/out/):
- 4-step dense text seed 42 (t1801k2-served, clip ...-f4-t-s42-d3): frames fdf46a3ce7ed3b92fe25b165601f37ad793eea0906eb9840a315bd2dd85bbb89,
  audio a34c716221f1b5a839bdf2ec245e981fc3bc8ddaa487288924476d512ffb38d8, 9.79 s (load 38.2).
- 6-step twin, forwards 2-4 sparse (t1801t-served, clip ...-f6-t-s42-d2): frames 2f6c61037810..., audio 41bef797424c..., 11.536 s (load 24.5).
- Must not be: 4-step sparse 2-4 (...-f4-t-s42-d0) frames dfb594bc9eed..., audio 4a2eae98bccb...

Next step: the device job on yyz2-c21u08 (own kit in tt-project/t1823/, own box folder under /mnt/raid/smarton/, tree copy by
hard links from t1801/tree-e0173af8d3b3 plus the files that differ up to my head; worker env adds H3_SOL_SPARSE_STEPS=2-4;
plan wst1s-n243-f6-t-s42,st1s-n243-f6-t-s42,wst1s-n243-f4-t-s42,st1s-n243-f4-t-s42; one job, 570 s). Then the ponytail
review, the land branch and `ttp push`, the notes (landed, sulphur, SENT), result.json.
