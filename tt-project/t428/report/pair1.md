# t428 pair 1: main 3ba039aee20 (A) vs ttp/t48-ltx25-integrated 1c5a2127400 (B)

Box blx01, AICLK clamped at 900 MHz in both jobs (UMD warning, 32 chips). Relative numbers only.

A: broker job 903 (2026-10-12 09:27-09:35 UTC), log logs/A1-main_job903.log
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
│ Stage 1 denoise                                                 │ 2.94 s │
│ Latent upsample                                                 │ 0.14 s │
│ Stage 2 denoise                                                 │ 3.36 s │
│ VAE decode                                                      │ 0.96 s │
│ Audio decode                                                    │ 0.48 s │
├─────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                           │ 8.12 s │
```

B: broker job 905 (2026-10-12 09:40-09:46 UTC), log logs/B1-t48_job905.log
[t428] cmd: python -u -m pytest -c /var/tmp/fasth3/t428/t48/pytest.ini --rootdir=/var/tmp/fasth3/t428/t48 -sv -p no:cacheprovider --timeout=390 /var/tmp/fasth3/t428/t48/models/tt_dit/tests/models/ltx/test_pipeline_ltx_distilled.py::test_pipeline_distilled -k bh_4x8sp1tp0_ring

Warm table (gen #1, second PERFORMANCE box):
```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         LTX DISTILLED — PERFORMANCE                         │
│ Resolution   1088x1920 · 145 frames                                         │
│ Mesh         (4, 8) · sp=8 tp=4 · Ring                                      │
│ Output       /var/tmp/fasth3/t428/out_t48_B1-t48/ltx_av_fast_1920x1088_1.mp4│
│ Prompt       A confident rapper in a black leather jacket and gold cha...   │
├────────────────────────────────────────────────────────────────────┬────────┤
│ Stage                                                              │   Time │
├────────────────────────────────────────────────────────────────────┼────────┤
│ Encoder                                                            │ 0.24 s │
│ Stage 1 denoise                                                    │ 2.78 s │
│ Latent upsample                                                    │ 0.18 s │
│ Stage 2 denoise                                                    │ 3.04 s │
│ VAE decode                                                         │ 0.47 s │
│ Audio decode                                                       │ 0.47 s │
├────────────────────────────────────────────────────────────────────┼────────┤
│ Total                                                              │ 7.18 s │
```

## B/A ratios (warm tables, 900 MHz clamp, relative only)

| Stage | A main | B t48 | B/A |
|---|---|---|---|
| Encoder | 0.24 s | 0.24 s | 1.00 |
| Stage 1 denoise (8 steps) | 2.94 s | 2.78 s | 0.95 |
| Latent upsample | 0.14 s | 0.18 s | 1.29 |
| Stage 2 denoise (3 steps) | 3.36 s | 3.04 s | 0.90 |
| VAE decode | 0.96 s | 0.47 s | 0.49 |
| Audio decode | 0.48 s | 0.47 s | 0.98 |
| Total | 8.12 s | 7.18 s | 0.884 |

t48 is 11.6% faster end to end; most of it is VAE decode (-0.49 s), then stage 2 (-0.32 s) and stage 1 (-0.16 s).

## Fairness notes
- Each arm runs its own copy of the standard test, unmodified: main md5 0ee93e51, t48 md5 d9a26aaf (different
  test ids and prompt lists). Both log "Stage 1: 544x960, 8 steps" and "Stage 2: 1088x1920, 3 steps", 1088x1920x145.
- main's warm table is its 3rd generation (prompt "A red paper boat ..."); t48's is its 2nd (prompt "A confident
  rapper ..."). Different prompts; the encoder time is equal, so the prompt does not move the timing measurably.
- Both JIT caches were filled by earlier jobs (main 892, t48 897/899); both timed tables are trace replays.
  TT_DIT_CACHE_DIR unset in both (weights load from the state dict; not part of the table).
- Same box, back-to-back jobs (09:27 and 09:40 UTC), same 900 MHz clamp.
