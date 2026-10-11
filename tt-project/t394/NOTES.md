# t394: FastH3 baseline switch + t2va ghost-fox check on seeds 1-4

## Done
- Baseline switched to fl2va + /var/tmp/fasth3/baseline/kf_fox_f0.png (commit 6cee4352321; see
  tt-project/baselines/FASTH3.md and t286/NOTES.md).

## Ghost-fox check: done 2026-10-10 23:22 PDT
blx01 tree /var/tmp/fasth3/t288/b @ 931b486dce (same as #330 jobs 642/643), t2va 768p 5 s, 4x8, Turbo 4-step,
CALIBRATED_FOX_PROMPT. run394.sh = run330.sh + -p t394_seed (T394_SEED overrides SEED; logs show "[t394] SEED=n").

| seed | blx01 job | verdict |
|---|---|---|
| 0 (#330) | 642 | faint second set of ears/back behind the fox at 2.5 s and 4.5 s (translucent ghost) |
| 1 | 647 (644 failed, see below) | clean: one fox in every still |
| 2 | 648 | clean |
| 3 | 649 | clean |
| 4 | 650 | bad: a second, nearly opaque fox merged with the first at 1.5/2.5/3.5/4.5 s |

Duplicate-subject artifact on 2 of 5 seeds (0 faint, 4 strong). It is seed-dependent, so not a fixed device
fault, but these runs cannot say whether it comes from the 4-step Turbo adapter, the model itself or the TT port:
that needs the same seed 4 on a reference (non-TT) run or with the full-step sampler.

Job 644 (seed 1, 1st try) was not a drop: construction warmup took 246 s (vs 173-179 s on 647-650, first job
after an idle box, likely a cold page cache) and hit run394's 250 s warm deadline. Rerun 647 passed. No drops.
Timings are relative only (900 MHz clamp).

Outputs: stills/still_t2va_s{1..4}_{0,1.5,2.5,3.5,4.5}.jpg, stills/sheet_s{1..4}.jpg (2x2: 1.5/2.5/3.5/4.5 s),
mp4/t2va_s{1..4}.mp4 (md5 in mp4/MD5SUMS, md5-checked against blx01 before delete), logs/. Untracked
(tt-project/.gitignore), on g15blx02 disk only. blx01 /var/tmp/fasth3/t394 and out_* deleted.
