# t1511: dense ring SDPA, exact against lazy rescale (CPU emulation, bf16)

dump: /home/smarton/fasth3/data/t1511/dump; options: exp=fast, round=nearest, mm-acc=tile, thr=16 octaves, qchunks=6, devices=first + middle

## f1_b00
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 77690, heads 2, Q devices [0, 3], Q chunks [0, 7, 15, 22, 30, 37] of 38

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 0.531 | 0.00965 | 0.607 | 0.011 | 0.00012 |
| exact vs float64 | 0.813 | 0.018 | 0.933 | 0.0206 | 0.000439 |
| lazy vs float64 | 0.813 | 0.0181 | 0.933 | 0.0208 | 0.000448 |
| exact vs device out | 0.75 | 0.0225 | 0.856 | 0.0257 | 0.000517 |
| lazy vs device out | 0.875 | 0.0251 | 0.998 | 0.0286 | 0.000594 |
| device out vs float64 | 0.782 | 0.0254 | 0.897 | 0.0291 | 0.000706 |

- (head, Q chunk, K chunk) steps after the first: 3624; redo (growth > thr): 2 (0.055 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0351 %; largest growth x scale: 15.03 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 2/432, 0/456, 0/456, 0/456, 0/456, 0/456, 0/456, 0/456
- redo / steps by K step index (bins): [1-1] 0/24, [2-3] 0/48, [4-7] 1/96, [8-15] 1/192, [16-31] 0/384, [32-63] 0/768, [64-127] 0/1536, [128-151] 0/576

## f1_b23
scale 0.0883883, q_chunk 256, k_chunk 512, logical_n 77690, heads 2, Q devices [0, 3], Q chunks [0, 7, 15, 22, 30, 37] of 38

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 1.75 | 0.073 | 0.264 | 0.011 | 8.79e-05 |
| exact vs float64 | 2.27 | 0.111 | 0.344 | 0.0168 | 0.00017 |
| lazy vs float64 | 2.44 | 0.112 | 0.369 | 0.017 | 0.000175 |
| exact vs device out | 4.38 | 0.131 | 0.661 | 0.0197 | 0.000256 |
| lazy vs device out | 5.25 | 0.141 | 0.793 | 0.0213 | 0.000293 |
| device out vs float64 | 3.66 | 0.14 | 0.554 | 0.0212 | 0.000278 |

- (head, Q chunk, K chunk) steps after the first: 3624; redo (growth > thr): 9 (0.248 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0068 %; largest growth x scale: 14.14 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 8/432, 1/456, 0/456, 0/456, 0/456, 0/456, 0/456, 0/456
- redo / steps by K step index (bins): [1-1] 0/24, [2-3] 0/48, [4-7] 6/96, [8-15] 2/192, [16-31] 1/384, [32-63] 0/768, [64-127] 0/1536, [128-151] 0/576

## overall

| pair (a vs reference) | max abs | mean abs | max / mean abs ref | mean / mean abs ref | 1 - PCC |
|---|---|---|---|---|---|
| lazy vs exact | 1.75 | 0.0413 | 0.466 | 0.011 | 8.84e-05 |
| exact vs float64 | 2.27 | 0.0644 | 0.607 | 0.0172 | 0.000174 |
| lazy vs float64 | 2.44 | 0.0653 | 0.652 | 0.0175 | 0.00018 |
| exact vs device out | 4.38 | 0.0766 | 1.17 | 0.0204 | 0.00026 |
| lazy vs device out | 5.25 | 0.0832 | 1.4 | 0.0222 | 0.000298 |
| device out vs float64 | 3.66 | 0.0829 | 0.978 | 0.0222 | 0.000286 |

- (head, Q chunk, K chunk) steps after the first: 7248; redo (growth > thr): 11 (0.152 %); growth > 28 ln2 / scale: 0 (0.000 %); single rows over thr: 0.0210 %; largest growth x scale: 15.03 (16 ln2 = 11.09, 28 ln2 = 19.41)
- redo / steps by ring iteration (own device first): 10/864, 1/912, 0/912, 0/912, 0/912, 0/912, 0/912, 0/912
- redo / steps by K step index (bins): [1-1] 0/48, [2-3] 0/96, [4-7] 7/192, [8-15] 3/384, [16-31] 1/768, [32-63] 0/1536, [64-127] 0/3072, [128-151] 0/1152
