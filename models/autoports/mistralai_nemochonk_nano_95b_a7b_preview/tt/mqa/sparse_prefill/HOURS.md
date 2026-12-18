# Sparse MQA prefill: attempts, hours, expected vs measured

| # | attempt | est. h | actual h | expected gain | measured | kept |
|---|---|---|---|---|---|---|
| 1 | read ARCH/README/prefill/decode/cache, design + floors (README.md) | 1.5 | 2.5 | - | - | yes |
| 2 | v1 kernels: idx_pass (5 radix passes, SFPU histograms, FPU bit packing, union records), attn_unit (flash over union records), combine; card test | 3 | 3.5 | 32K per-layer 215 ms -> ~20-30 ms; chunk time flat in position | card: compiled after 2 fixes (TRISC InterleavedAddrGen, CB wrap); selection short of 2048 above 2048 positions, attention pcc 0.968 / NaN | fixing |
| 3 | v2 indexer: 4 strided (1/16) histogram passes -> sampled threshold, 1 candidate pass (lists + 256-bin hist), BRISC radix resolve (sel_resolve.cpp), v1 fallback | 1.5 | 1.5 | indexer ~5 -> ~1.3 scoring passes | (testing) | |
| 4 | debug v1 histograms: device bins vs host -> a 32-bit unpack-to-DEST copy re-clears DEST zero flags of tile t % 4 (LLK assumes 4-tile banks; full sync has 8): stale data under the score matmuls; fix: SFPU zeros | 0.5 | 1 | v1 selection exact | (testing) | |
| 5 | v2 32-bit candidate keys + 4-round resolve (16-bit key ties broke the 1e-3 margin at scores ~ -0.3) | 0.5 | 0.5 | selection valid at 2560 | (testing) | |
| 6 | lead request: shape-stable MQA prefill (NEMOCHONK_PREFILL_P0_BUCKETS=1): bucketed key length, padded page tables, paged_rows.cpp (fill / gather with zero padding / row shift, runtime offsets, fixed cores), dense + sparse wiring, card + whole-model tests | 3.5 (told lead 3-4) | (running) | 0 compiles per new cached-prefix length; MQA key side padded <= 25 % | (testing) | |
