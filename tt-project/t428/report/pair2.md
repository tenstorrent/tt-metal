# t428 pair 2: main 3ba039aee20 (A) vs PR 60209 head 2981ef5d2a9 (B)

Box blx01, AICLK clamped at 900 MHz in both jobs (UMD warning, 32 chips). Relative numbers only.
PR 60209 checked 2026-10-12 11:2x UTC with gh: head 2981ef5d2a9, draft, open. Not touched.

Same test file in both arms (md5 0ee93e51, identical to main's copy), same command apart from the tree path,
same test id, same prompts. The warm table is gen #2 (third PERFORMANCE box) in both arms, prompt "A red paper boat ...".

A: broker job 930 (2026-10-12 10:51-11:02 UTC, 319.6 s), log logs/A2-main_job930.log
[t428] cmd: python -u -m pytest -c /var/tmp/fasth3/t428/main/pytest.ini --rootdir=/var/tmp/fasth3/t428/main -sv -p no:cacheprovider --timeout=390 /var/tmp/fasth3/t428/main/models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled -k 4x8sp1tp0nl2_ring_is_fsdp0

Warm table (gen #2, third PERFORMANCE box):
```
┌──────────────────────────────────────────────────────────────────────────┐
│                       LTX DISTILLED — PERFORMANCE                        │
│ Resolution   1088x1920 · 145 frames                                      │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                   │
│ Output       ltx_av_fast_1920x1088_2.mp4                                 │
│ Prompt       A red paper boat drifts across a still pond at dusk, ripp...│
├─────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                           │   Time │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                         │ 0.24 s │
│ Stage 1 denoise                                                 │ 2.90 s │
│ Latent upsample                                                 │ 0.14 s │
│ Stage 2 denoise                                                 │ 3.36 s │
│ VAE decode                                                      │ 0.96 s │
│ Audio decode                                                    │ 0.48 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 8.08 s │
└─────────────────────────────────────────────────────────────────┴────────┘
PASSED
```

B: broker job 933 (2026-10-12 11:02-11:12 UTC, 319.7 s), log logs/B2-pr_job933.log
[t428] cmd: python -u -m pytest -c /var/tmp/fasth3/t428/pr/pytest.ini --rootdir=/var/tmp/fasth3/t428/pr -sv -p no:cacheprovider --timeout=390 /var/tmp/fasth3/t428/pr/models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled -k 4x8sp1tp0nl2_ring_is_fsdp0

Warm table (gen #2, third PERFORMANCE box):
```
┌──────────────────────────────────────────────────────────────────────────┐
│                       LTX DISTILLED — PERFORMANCE                        │
│ Resolution   1088x1920 · 145 frames                                      │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                   │
│ Output       ltx_av_fast_1920x1088_2.mp4                                 │
│ Prompt       A red paper boat drifts across a still pond at dusk, ripp...│
├─────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                           │   Time │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                         │ 0.26 s │
│ Stage 1 denoise                                                 │ 2.85 s │
│ Latent upsample                                                 │ 0.14 s │
│ Stage 2 denoise                                                 │ 3.20 s │
│ VAE decode                                                      │ 0.94 s │
│ Audio decode                                                    │ 0.47 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 7.86 s │
└─────────────────────────────────────────────────────────────────┴────────┘
PASSED
```

## B/A ratios (warm tables, 900 MHz clamp, relative only)

| Stage | A main | B PR 60209 | B/A |
|---|---|---|---|
| Encoder | 0.24 s | 0.26 s | 1.08 |
| Stage 1 denoise (8 steps) | 2.90 s | 2.85 s | 0.98 |
| Latent upsample | 0.14 s | 0.14 s | 1.00 |
| Stage 2 denoise (3 steps) | 3.36 s | 3.20 s | 0.95 |
| VAE decode | 0.96 s | 0.94 s | 0.98 |
| Audio decode | 0.48 s | 0.47 s | 0.98 |
| Total | 8.08 s | 7.86 s | 0.973 |

PR 60209 is 2.7% faster end to end on the warm table (-0.22 s): stage 2 -0.16 s, stage 1 -0.05 s.
The gen #1 table (prompt "A grey tabby cat ...", also a trace replay) agrees: 10.23 s vs 9.85 s, B/A 0.963.

Noise reference: the same main build ran twice (job 903 in pair 1, job 930 here). Warm totals 8.12 s and 8.08 s;
stage 1 2.94 / 2.90 s, stage 2 3.36 / 3.36 s, VAE 0.96 / 0.96 s. So differences under ~0.05 s per stage
(stage 1, VAE, audio, encoder here) are within run-to-run noise; the stage 2 gain (-0.16 s) is not.

Compared with pair 1 (t48 B/A 0.884): the PR keeps a small part of t48's gain. t48's biggest win, VAE decode
0.96 -> 0.47 s, is not in the PR (0.94 s here).

## Fairness notes
- PR head 2981ef5d2a9 is based on main 14565689d1e (merge-base), 5 commits behind A's 3ba039aee20. Those 5
  commits touch no models/tt_dit file; they change tt-llk (experimental custom_mm / sdpa_custom_mm, sfpu reduce,
  quasar transpose) and the prod_nc op. Not expected to move LTX timings, but B does not contain them.
- Both JIT caches were filled by earlier jobs (main: 892; pr: 910 and 925, 910 stopped by pytest-timeout 540 s
  during the warmup, as main's 892 did). Both timed tables are trace replays. TT_DIT_CACHE_DIR unset in both.
- Same box, back-to-back jobs (10:51 and 11:02 UTC), same 900 MHz clamp, no drops.
