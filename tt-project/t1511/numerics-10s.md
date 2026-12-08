# t1511: dense ring SDPA, exact against lazy rescale (CPU emulation, bf16)

dump: /home/smarton/fasth3/data/t1511/dump; options: exp=math, round=nearest, mm-acc=tile, thr=16 octaves, qchunks=6, devices=first + middle

## f1_b00
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 77690, heads 2, Q devices [0, 3], Q chunks [0, 7, 15, 22, 30, 37] of 38

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 0.547 | 0.00811 | 0.624 | 0.00925 | 9.96e-05 |
| exact vs float64 | 0.813 | 0.0178 | 0.933 | 0.0205 | 0.000439 |
| lazy vs float64 | 0.813 | 0.0178 | 0.933 | 0.0204 | 0.000437 |
| exact vs device out | 0.875 | 0.0228 | 0.998 | 0.026 | 0.000529 |
| lazy vs device out | 0.938 | 0.025 | 1.07 | 0.0286 | 0.000591 |
| device out vs float64 | 0.782 | 0.0254 | 0.897 | 0.0291 | 0.000706 |

- (head, Q chunk, K chunk) steps after the first: 3624; redo (growth > thr): 2 (0.055 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0351 %; largest growth x scale: 15.03 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 2/432, 0/456, 0/456, 0/456, 0/456, 0/456, 0/456, 0/456
- redo / steps by K step index (bins): [1-1] 0/24, [2-3] 0/48, [4-7] 1/96, [8-15] 1/192, [16-31] 0/384, [32-63] 0/768, [64-127] 0/1536, [128-151] 0/576

## f1_b23
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 77690, heads 2, Q devices [0, 3], Q chunks [0, 7, 15, 22, 30, 37] of 38

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 1.5 | 0.0598 | 0.226 | 0.009 | 6.75e-05 |
| exact vs float64 | 2.56 | 0.11 | 0.388 | 0.0166 | 0.000167 |
| lazy vs float64 | 2.56 | 0.11 | 0.388 | 0.0166 | 0.000168 |
| exact vs device out | 4.5 | 0.134 | 0.68 | 0.0202 | 0.000266 |
| lazy vs device out | 5 | 0.14 | 0.755 | 0.0211 | 0.000287 |
| device out vs float64 | 3.66 | 0.14 | 0.554 | 0.0212 | 0.000278 |

- (head, Q chunk, K chunk) steps after the first: 3624; redo (growth > thr): 9 (0.248 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0068 %; largest growth x scale: 14.14 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 8/432, 1/456, 0/456, 0/456, 0/456, 0/456, 0/456, 0/456
- redo / steps by K step index (bins): [1-1] 0/24, [2-3] 0/48, [4-7] 6/96, [8-15] 2/192, [16-31] 1/384, [32-63] 0/768, [64-127] 0/1536, [128-151] 0/576

## f1_b46
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 77690, heads 2, Q devices [0, 3], Q chunks [0, 7, 15, 22, 30, 37] of 38

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 8 | 0.197 | 0.358 | 0.00881 | 6.84e-05 |
| exact vs float64 | 18.7 | 0.727 | 0.849 | 0.0331 | 0.000692 |
| lazy vs float64 | 18.1 | 0.726 | 0.826 | 0.033 | 0.000687 |
| exact vs device out | 39 | 1 | 1.74 | 0.0448 | 0.00139 |
| lazy vs device out | 39 | 1.01 | 1.74 | 0.0452 | 0.0014 |
| device out vs float64 | 35.3 | 1.2 | 1.61 | 0.0545 | 0.00175 |

- (head, Q chunk, K chunk) steps after the first: 3624; redo (growth > thr): 8 (0.221 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0032 %; largest growth x scale: 14.32 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 6/432, 1/456, 0/456, 0/456, 0/456, 0/456, 1/456, 0/456
- redo / steps by K step index (bins): [1-1] 5/24, [2-3] 1/48, [4-7] 0/96, [8-15] 0/192, [16-31] 1/384, [32-63] 0/768, [64-127] 1/1536, [128-151] 0/576

## f4_b00
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 77690, heads 2, Q devices [0, 3], Q chunks [0, 7, 15, 22, 30, 37] of 38

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 0.516 | 0.00961 | 0.43 | 0.00802 | 7.8e-05 |
| exact vs float64 | 0.652 | 0.0184 | 0.547 | 0.0155 | 0.000248 |
| lazy vs float64 | 0.652 | 0.0186 | 0.547 | 0.0156 | 0.000248 |
| exact vs device out | 0.562 | 0.0139 | 0.47 | 0.0116 | 0.000106 |
| lazy vs device out | 0.594 | 0.0172 | 0.496 | 0.0143 | 0.000156 |
| device out vs float64 | 0.645 | 0.0204 | 0.541 | 0.0172 | 0.000284 |

- (head, Q chunk, K chunk) steps after the first: 3624; redo (growth > thr): 6 (0.166 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0379 %; largest growth x scale: 13.61 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 6/432, 0/456, 0/456, 0/456, 0/456, 0/456, 0/456, 0/456
- redo / steps by K step index (bins): [1-1] 0/24, [2-3] 0/48, [4-7] 3/96, [8-15] 2/192, [16-31] 1/384, [32-63] 0/768, [64-127] 0/1536, [128-151] 0/576

## f4_b23
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 77690, heads 2, Q devices [0, 3], Q chunks [0, 7, 15, 22, 30, 37] of 38

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 2 | 0.0638 | 0.278 | 0.00888 | 7e-05 |
| exact vs float64 | 2.41 | 0.123 | 0.336 | 0.0171 | 0.00018 |
| lazy vs float64 | 2.59 | 0.123 | 0.362 | 0.0172 | 0.00018 |
| exact vs device out | 4.88 | 0.145 | 0.681 | 0.0203 | 0.000283 |
| lazy vs device out | 4.62 | 0.152 | 0.646 | 0.0212 | 0.000303 |
| device out vs float64 | 4.13 | 0.159 | 0.576 | 0.0222 | 0.000296 |

- (head, Q chunk, K chunk) steps after the first: 3624; redo (growth > thr): 21 (0.579 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0127 %; largest growth x scale: 17.06 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 19/432, 1/456, 1/456, 0/456, 0/456, 0/456, 0/456, 0/456
- redo / steps by K step index (bins): [1-1] 0/24, [2-3] 5/48, [4-7] 9/96, [8-15] 4/192, [16-31] 2/384, [32-63] 1/768, [64-127] 0/1536, [128-151] 0/576

## f4_b46
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 77690, heads 2, Q devices [0, 3], Q chunks [0, 7, 15, 22, 30, 37] of 38

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 8 | 0.209 | 0.308 | 0.00804 | 6.07e-05 |
| exact vs float64 | 21.3 | 0.659 | 0.825 | 0.0256 | 0.000449 |
| lazy vs float64 | 21.3 | 0.658 | 0.825 | 0.0255 | 0.000449 |
| exact vs device out | 33.5 | 1.06 | 1.29 | 0.0409 | 0.00122 |
| lazy vs device out | 35 | 1.07 | 1.35 | 0.0412 | 0.00123 |
| device out vs float64 | 27 | 1.11 | 1.05 | 0.043 | 0.00124 |

- (head, Q chunk, K chunk) steps after the first: 3624; redo (growth > thr): 15 (0.414 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0262 %; largest growth x scale: 18.74 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 14/432, 0/456, 0/456, 0/456, 0/456, 0/456, 1/456, 0/456
- redo / steps by K step index (bins): [1-1] 5/24, [2-3] 1/48, [4-7] 2/96, [8-15] 4/192, [16-31] 2/384, [32-63] 0/768, [64-127] 1/1536, [128-151] 0/576

## overall

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 8 | 0.0911 | 0.748 | 0.00852 | 6.43e-05 |
| exact vs float64 | 21.3 | 0.276 | 2.01 | 0.026 | 0.000538 |
| lazy vs float64 | 21.3 | 0.275 | 2.01 | 0.026 | 0.000537 |
| exact vs device out | 39 | 0.397 | 3.64 | 0.0371 | 0.00123 |
| lazy vs device out | 39 | 0.403 | 3.64 | 0.0376 | 0.00123 |
| device out vs float64 | 35.3 | 0.442 | 3.33 | 0.0417 | 0.00139 |

- (head, Q chunk, K chunk) steps after the first: 21744; redo (growth > thr): 61 (0.281 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0203 %; largest growth x scale: 18.74 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 55/2592, 3/2736, 1/2736, 0/2736, 0/2736, 0/2736, 2/2736, 0/2736
- redo / steps by K step index (bins): [1-1] 10/144, [2-3] 7/288, [4-7] 21/576, [8-15] 13/1152, [16-31] 7/2304, [32-63] 1/4608, [64-127] 2/9216, [128-151] 0/3456
