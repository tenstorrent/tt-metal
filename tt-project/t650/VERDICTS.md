# t650 verdicts (2026-11-13 PST)

| cell | job | head | gen md5s | gen1/2 vs gen0 | stills |
|---|---|---|---|---|---|
| e25s-3528 (2x4 sub, no cache) | 712 | 3528cdce107 | gen0 dff8e327128626aa03efc41b369913e1, gen1 0dfc9c42a6adc5484bc40016fb09e466 | gen1 PCC 0.0166, PSNR 10.83 dB: noise | data/t650/out_e25s-3528/*_t3s.png |
| e25s-fix (2x4 sub, no cache) | 690 | 147a4d43784 | both dff8e327128626aa03efc41b369913e1 | bit-identical | data/t650/out_e25s-fix/ |
| e25g-fix (4x8, no cache) | 695 | 147a4d43784 | both 1c7e95537ee780b4cbe955b9a2f711ba (= ref) | bit-identical | data/t650/out_e25g-fix/ |
| e25s-cache (2x4 sub, cache) | 704 | 7e3e32abbc7 (t645, no fix) | both dff8e327128626aa03efc41b369913e1 | bit-identical | data/t650/out_e25s-cache/ |
| e25g-cache (4x8, cache, gens 0-2) | 716 | 1e6d794847d | - | failed at build: 'parameter has no data' (4x8 cache write) | - |
| e25g-cache (4x8, cache, gens 0-2) | 721 | e5ee8fa1625 | all 7b75f954ad9bf8c6b12523b6c21d3cc9 | bit-identical; video stream = job 695's, audio PCC 0.994 vs 695 | data/t650/out_e25g-cache/ |

- Regression: no. 3528cdce107 has the same 2x4 gen-1 noise without TT_DIT_CACHE_DIR.
- Submesh-only: no. It is general to dynamic-load meshes (the 2x4 default): a reload without the cache lands the DiT weights at new addresses, and the replayed denoise traces read the old ones. With the cache, reloads land at the same addresses (job 704; sulphur's cs04 canary). The bisect cell is not needed.
- Fix 1e6d794847d: re-capture the DiT traces when a dynamic-load reload moves the weights.
- Fix e5ee8fa1625: fold the attention gates after the cache write. LTX_FUSE_GATE_ON_DEVICE folded inside the pre-save hook, so a cold 4x8 cache crashed the build (job 716; also in 3528cdce107).
