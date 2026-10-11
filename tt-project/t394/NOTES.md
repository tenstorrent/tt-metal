# t394: FastH3 baseline switch + t2va ghost-fox check on seeds 1-4

## Done
- Baseline switched to fl2va + /var/tmp/fasth3/baseline/kf_fox_f0.png (commit 6cee4352321; see
  tt-project/baselines/FASTH3.md and t286/NOTES.md).

## Running (started 2026-10-10 23:00 PDT)
- blx01 tree /var/tmp/fasth3/t288/b @ 931b486dce (same as #330 jobs 642/643), run394.sh = run330.sh +
  -p t394_seed (T394_SEED overrides the test's hard-coded SEED; job 644 log shows "[t394] SEED=1").
- Specs specs/blx01/s{1..4}.txt: -t 360 (job 642 wall 235 s +50%), pytest kill 330, warm deadline 250.
- Chain chain394.sh (ttp detach chain394, run 1496): seeds 1..4 serially via t288/blx01-submit.sh,
  each retried once on failure, stills at 0/1.5/2.5/3.5/4.5 s -> stills/, mp4 -> mp4/ (untracked),
  logs -> logs/, md5-checked, then blx01 out_* deleted. Log chain.log, last line T394_CHAIN_DONE <rc>.
- Seed 1 = blx01 job 644.

## Next step
Read chain.log (job ids, drops), view stills/still_t2va_s*_{2.5,4.5}.jpg vs
../t330/stills/still_t2va_{2.5,4.5}.jpg, verdict per seed; rm -rf blx01 /var/tmp/fasth3/t394.
