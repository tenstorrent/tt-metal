# t1511: dense ring SDPA, exact against lazy rescale (CPU emulation, bf16)

dump: /home/smarton/fasth3/data/t1511/dump15; options: exp=math, round=nearest, mm-acc=tile, thr=16 octaves, qchunks=4, devices=first + middle

## f1_b00
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 113366, heads 2, Q devices [0, 3], Q chunks [0, 18, 37, 55] of 56

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 0.719 | 0.0105 | 0.899 | 0.0131 | 0.000362 |
| exact vs float64 | 0.859 | 0.0289 | 1.1 | 0.0368 | 0.00125 |
| lazy vs float64 | 0.789 | 0.0288 | 1.01 | 0.0367 | 0.00125 |
| exact vs device out | 0.609 | 0.0221 | 0.762 | 0.0277 | 0.000661 |
| lazy vs device out | 0.703 | 0.0271 | 0.88 | 0.0339 | 0.000965 |
| device out vs float64 | 0.871 | 0.0354 | 1.11 | 0.0452 | 0.00156 |

- (head, Q chunk, K chunk) steps after the first: 3568; redo (growth > thr): 1 (0.028 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0185 %; largest growth x scale: 14.14 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 1/432, 0/448, 0/448, 0/448, 0/448, 0/448, 0/448, 0/448
- redo / steps by K step index (bins): [1-1] 0/16, [2-3] 0/32, [4-7] 0/64, [8-15] 1/128, [16-31] 0/256, [32-63] 0/512, [64-127] 0/1024, [128-223] 0/1536

## f1_b23
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 113366, heads 2, Q devices [0, 3], Q chunks [0, 18, 37, 55] of 56

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 1.75 | 0.0582 | 0.289 | 0.0096 | 8.31e-05 |
| exact vs float64 | 2.51 | 0.112 | 0.415 | 0.0186 | 0.000229 |
| lazy vs float64 | 2.36 | 0.112 | 0.391 | 0.0186 | 0.00023 |
| exact vs device out | 3.31 | 0.119 | 0.549 | 0.0197 | 0.000261 |
| lazy vs device out | 3.56 | 0.126 | 0.59 | 0.0209 | 0.000291 |
| device out vs float64 | 3.62 | 0.134 | 0.599 | 0.0222 | 0.000311 |

- (head, Q chunk, K chunk) steps after the first: 3568; redo (growth > thr): 7 (0.196 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0255 %; largest growth x scale: 15.56 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 7/432, 0/448, 0/448, 0/448, 0/448, 0/448, 0/448, 0/448
- redo / steps by K step index (bins): [1-1] 0/16, [2-3] 0/32, [4-7] 4/64, [8-15] 3/128, [16-31] 0/256, [32-63] 0/512, [64-127] 0/1024, [128-223] 0/1536

## f1_b46
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 113366, heads 2, Q devices [0, 3], Q chunks [0, 18, 37, 55] of 56

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 7.5 | 0.256 | 0.297 | 0.0101 | 9.69e-05 |
| exact vs float64 | 15.7 | 0.763 | 0.627 | 0.0305 | 0.000571 |
| lazy vs float64 | 15.7 | 0.759 | 0.627 | 0.0303 | 0.000563 |
| exact vs device out | 23 | 0.949 | 0.912 | 0.0376 | 0.000984 |
| lazy vs device out | 25 | 0.966 | 0.992 | 0.0383 | 0.001 |
| device out vs float64 | 20.8 | 1.13 | 0.83 | 0.0449 | 0.00123 |

- (head, Q chunk, K chunk) steps after the first: 3568; redo (growth > thr): 5 (0.140 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0084 %; largest growth x scale: 15.03 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 5/432, 0/448, 0/448, 0/448, 0/448, 0/448, 0/448, 0/448
- redo / steps by K step index (bins): [1-1] 2/16, [2-3] 2/32, [4-7] 0/64, [8-15] 0/128, [16-31] 1/256, [32-63] 0/512, [64-127] 0/1024, [128-223] 0/1536

## f4_b00
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 113366, heads 2, Q devices [0, 3], Q chunks [0, 18, 37, 55] of 56

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 0.625 | 0.016 | 0.579 | 0.0148 | 0.000406 |
| exact vs float64 | 0.687 | 0.0267 | 0.642 | 0.025 | 0.000587 |
| lazy vs float64 | 0.687 | 0.0267 | 0.642 | 0.025 | 0.000582 |
| exact vs device out | 0.453 | 0.0139 | 0.421 | 0.0129 | 0.000135 |
| lazy vs device out | 0.609 | 0.0232 | 0.566 | 0.0216 | 0.000491 |
| device out vs float64 | 0.696 | 0.0283 | 0.651 | 0.0265 | 0.00062 |

- (head, Q chunk, K chunk) steps after the first: 3568; redo (growth > thr): 4 (0.112 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0055 %; largest growth x scale: 11.84 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 4/432, 0/448, 0/448, 0/448, 0/448, 0/448, 0/448, 0/448
- redo / steps by K step index (bins): [1-1] 0/16, [2-3] 0/32, [4-7] 0/64, [8-15] 1/128, [16-31] 3/256, [32-63] 0/512, [64-127] 0/1024, [128-223] 0/1536

## f4_b23
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 113366, heads 2, Q devices [0, 3], Q chunks [0, 18, 37, 55] of 56

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 2.5 | 0.0674 | 0.36 | 0.00972 | 8.48e-05 |
| exact vs float64 | 3.42 | 0.13 | 0.494 | 0.0187 | 0.000233 |
| lazy vs float64 | 4.78 | 0.13 | 0.69 | 0.0188 | 0.000234 |
| exact vs device out | 4.97 | 0.129 | 0.719 | 0.0187 | 0.000254 |
| lazy vs device out | 4.97 | 0.137 | 0.719 | 0.0198 | 0.000279 |
| device out vs float64 | 3.81 | 0.161 | 0.55 | 0.0232 | 0.000338 |

- (head, Q chunk, K chunk) steps after the first: 3568; redo (growth > thr): 9 (0.252 %); growth > 28 ln2 / scale: 1 (0.028 %); single rows over thr: 0.0435 %; largest growth x scale: 22.45 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 9/432, 0/448, 0/448, 0/448, 0/448, 0/448, 0/448, 0/448
- redo / steps by K step index (bins): [1-1] 0/16, [2-3] 2/32, [4-7] 5/64, [8-15] 2/128, [16-31] 0/256, [32-63] 0/512, [64-127] 0/1024, [128-223] 0/1536

## f4_b46
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 113366, heads 2, Q devices [0, 3], Q chunks [0, 18, 37, 55] of 56

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 10 | 0.266 | 0.364 | 0.00968 | 9.82e-05 |
| exact vs float64 | 21.9 | 0.663 | 0.8 | 0.0242 | 0.000434 |
| lazy vs float64 | 21.9 | 0.659 | 0.8 | 0.0241 | 0.000426 |
| exact vs device out | 28.8 | 0.903 | 1.05 | 0.0329 | 0.000784 |
| lazy vs device out | 28.8 | 0.914 | 1.05 | 0.0333 | 0.000793 |
| device out vs float64 | 25.6 | 0.997 | 0.934 | 0.0364 | 0.000949 |

- (head, Q chunk, K chunk) steps after the first: 3568; redo (growth > thr): 8 (0.224 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0177 %; largest growth x scale: 18.03 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 8/432, 0/448, 0/448, 0/448, 0/448, 0/448, 0/448, 0/448
- redo / steps by K step index (bins): [1-1] 4/16, [2-3] 1/32, [4-7] 1/64, [8-15] 1/128, [16-31] 1/256, [32-63] 0/512, [64-127] 0/1024, [128-223] 0/1536

## overall

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 10 | 0.112 | 0.887 | 0.00996 | 9.73e-05 |
| exact vs float64 | 21.9 | 0.287 | 1.95 | 0.0256 | 0.000482 |
| lazy vs float64 | 21.9 | 0.286 | 1.95 | 0.0255 | 0.000475 |
| exact vs device out | 28.8 | 0.356 | 2.56 | 0.0316 | 0.000841 |
| lazy vs device out | 28.8 | 0.365 | 2.56 | 0.0325 | 0.000855 |
| device out vs float64 | 25.6 | 0.413 | 2.28 | 0.0369 | 0.00103 |

- (head, Q chunk, K chunk) steps after the first: 21408; redo (growth > thr): 34 (0.159 %); growth > 28 ln2 / scale: 1 (0.005 %); single rows over thr: 0.0199 %; largest growth x scale: 22.45 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 34/2592, 0/2688, 0/2688, 0/2688, 0/2688, 0/2688, 0/2688, 0/2688
- redo / steps by K step index (bins): [1-1] 6/96, [2-3] 5/192, [4-7] 10/384, [8-15] 8/768, [16-31] 5/1536, [32-63] 0/3072, [64-127] 0/6144, [128-223] 0/9216
