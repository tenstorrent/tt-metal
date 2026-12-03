# resident_shard_locality — resplit vs local vs local_alias

box=bh-50-special-adamjanovic-for-reservation-188663  arch=BH  grid=11x10  clock=1350 MHz  N=1 (single pass)  kernel-iters=1 (per-launch latency)  NoCs: reader NoC0 / writer NoC1

Tilize -> untilize of an L1-sharded ROW_MAJOR bf16 (fp32 where marked) tensor; output sharded the same way. Sticks per Tensix core = shard height; bytes per stick = shard width x bytes per element. `resplit` deals out work units (32 sticks x one column chunk) over the same Tensix cores.

| Case | TensorMemoryLayout | Tensix cores | Shard [sticks, elements] | B per stick | resplit units | Method | ns | vs resplit | Correct |
|---|---|---:|---|---:|---:|---|---:|---:|---|
| h12x128 | HEIGHT_SHARDED | 110 | [12, 128] | 256 | 42 | resplit | 3730 | 1.00x | yes |
| h12x128 | HEIGHT_SHARDED | 110 | [12, 128] | 256 | 42 | local | 1415 | 2.64x | yes |
| h12x128 | HEIGHT_SHARDED | 110 | [12, 128] | 256 | 42 | local_alias | n/a (shard not whole tiles) | | |
| h40x320 | HEIGHT_SHARDED | 110 | [40, 320] | 640 | 138 | resplit | 18469 | 1.00x | yes |
| h40x320 | HEIGHT_SHARDED | 110 | [40, 320] | 640 | 138 | local | 3083 | 5.99x | yes |
| h40x320 | HEIGHT_SHARDED | 110 | [40, 320] | 640 | 138 | local_alias | n/a (shard not whole tiles) | | |
| h72x544 | HEIGHT_SHARDED | 110 | [72, 544] | 1088 | 248 | resplit | 51476 | 1.00x | yes |
| h72x544 | HEIGHT_SHARDED | 110 | [72, 544] | 1088 | 248 | local | 5312 | 9.69x | yes |
| h72x544 | HEIGHT_SHARDED | 110 | [72, 544] | 1088 | 248 | local_alias | n/a (shard not whole tiles) | | |
| h78x544 | HEIGHT_SHARDED | 110 | [78, 544] | 1088 | 269 | resplit | 50776 | 1.00x | yes |
| h78x544 | HEIGHT_SHARDED | 110 | [78, 544] | 1088 | 269 | local | 5413 | 9.38x | yes |
| h78x544 | HEIGHT_SHARDED | 110 | [78, 544] | 1088 | 269 | local_alias | n/a (shard not whole tiles) | | |
| h32x128 | HEIGHT_SHARDED | 110 | [32, 128] | 256 | 110 | resplit | 3180 | 1.00x | yes |
| h32x128 | HEIGHT_SHARDED | 110 | [32, 128] | 256 | 110 | local | 2053 | 1.55x | yes |
| h32x128 | HEIGHT_SHARDED | 110 | [32, 128] | 256 | 110 | local_alias | 1252 | 2.54x | yes |
| h32x1024 | HEIGHT_SHARDED | 110 | [32, 1024] | 2048 | 110 | resplit | 4787 | 1.00x | yes |
| h32x1024 | HEIGHT_SHARDED | 110 | [32, 1024] | 2048 | 110 | local | 4242 | 1.13x | yes |
| h32x1024 | HEIGHT_SHARDED | 110 | [32, 1024] | 2048 | 110 | local_alias | 2706 | 1.77x | yes |
| h64x544 | HEIGHT_SHARDED | 110 | [64, 544] | 1088 | 220 | resplit | 5446 | 1.00x | yes |
| h64x544 | HEIGHT_SHARDED | 110 | [64, 544] | 1088 | 220 | local | 4341 | 1.25x | yes |
| h64x544 | HEIGHT_SHARDED | 110 | [64, 544] | 1088 | 220 | local_alias | 3428 | 1.59x | yes |
| h96x544 | HEIGHT_SHARDED | 110 | [96, 544] | 1088 | 330 | resplit | 7010 | 1.00x | yes |
| h96x544 | HEIGHT_SHARDED | 110 | [96, 544] | 1088 | 330 | local | 5706 | 1.23x | yes |
| h96x544 | HEIGHT_SHARDED | 110 | [96, 544] | 1088 | 330 | local_alias | 4799 | 1.46x | yes |
| b311x320 | BLOCK_SHARDED 10x11 | 110 | [311, 320] | 640 | 1078 | resplit | 47747 | 1.00x | yes |
| b311x320 | BLOCK_SHARDED 10x11 | 110 | [311, 320] | 640 | 1078 | local | 11154 | 4.28x | yes |
| b311x320 | BLOCK_SHARDED 10x11 | 110 | [311, 320] | 640 | 1078 | local_alias | n/a (shard not whole tiles) | | |
| b23x848 | BLOCK_SHARDED 10x11 | 110 | [23, 848] | 1696 | 88 | resplit | 21553 | 1.00x | yes |
| b23x848 | BLOCK_SHARDED 10x11 | 110 | [23, 848] | 1696 | 88 | local | 3400 | 6.34x | yes |
| b23x848 | BLOCK_SHARDED 10x11 | 110 | [23, 848] | 1696 | 88 | local_alias | n/a (shard not whole tiles) | | |
| h1x1024 | HEIGHT_SHARDED | 96 | [1, 1024] | 2048 | 3 | resplit | 4583 | 1.00x | yes |
| h1x1024 | HEIGHT_SHARDED | 96 | [1, 1024] | 2048 | 3 | local | 2859 | 1.60x | yes |
| h1x1024 | HEIGHT_SHARDED | 96 | [1, 1024] | 2048 | 3 | local_alias | n/a (shard not whole tiles) | | |
| h2x1024 | HEIGHT_SHARDED | 96 | [2, 1024] | 2048 | 6 | resplit | 4824 | 1.00x | yes |
| h2x1024 | HEIGHT_SHARDED | 96 | [2, 1024] | 2048 | 6 | local | 3000 | 1.61x | yes |
| h2x1024 | HEIGHT_SHARDED | 96 | [2, 1024] | 2048 | 6 | local_alias | n/a (shard not whole tiles) | | |
| h4x1024 | HEIGHT_SHARDED | 96 | [4, 1024] | 2048 | 12 | resplit | 5193 | 1.00x | yes |
| h4x1024 | HEIGHT_SHARDED | 96 | [4, 1024] | 2048 | 12 | local | 3033 | 1.71x | yes |
| h4x1024 | HEIGHT_SHARDED | 96 | [4, 1024] | 2048 | 12 | local_alias | n/a (shard not whole tiles) | | |
| h1x4096 | HEIGHT_SHARDED | 96 | [1, 4096] | 8192 | 12 | resplit | 5864 | 1.00x | yes |
| h1x4096 | HEIGHT_SHARDED | 96 | [1, 4096] | 8192 | 12 | local | 9087 | 0.65x | yes |
| h1x4096 | HEIGHT_SHARDED | 96 | [1, 4096] | 8192 | 12 | local_alias | n/a (shard not whole tiles) | | |
| h2x4096 | HEIGHT_SHARDED | 96 | [2, 4096] | 8192 | 24 | resplit | 7614 | 1.00x | yes |
| h2x4096 | HEIGHT_SHARDED | 96 | [2, 4096] | 8192 | 24 | local | 9105 | 0.84x | yes |
| h2x4096 | HEIGHT_SHARDED | 96 | [2, 4096] | 8192 | 24 | local_alias | n/a (shard not whole tiles) | | |
| h3x4096 | HEIGHT_SHARDED | 96 | [3, 4096] | 8192 | 36 | resplit | 9983 | 1.00x | yes |
| h3x4096 | HEIGHT_SHARDED | 96 | [3, 4096] | 8192 | 36 | local | 9136 | 1.09x | yes |
| h3x4096 | HEIGHT_SHARDED | 96 | [3, 4096] | 8192 | 36 | local_alias | n/a (shard not whole tiles) | | |
| h1x8192 | HEIGHT_SHARDED | 96 | [1, 8192] | 16384 | 24 | resplit | 8524 | 1.00x | yes |
| h1x8192 | HEIGHT_SHARDED | 96 | [1, 8192] | 16384 | 24 | local | 17308 | 0.49x | yes |
| h1x8192 | HEIGHT_SHARDED | 96 | [1, 8192] | 16384 | 24 | local_alias | n/a (shard not whole tiles) | | |
| h2x8192 | HEIGHT_SHARDED | 96 | [2, 8192] | 16384 | 48 | resplit | 13710 | 1.00x | yes |
| h2x8192 | HEIGHT_SHARDED | 96 | [2, 8192] | 16384 | 48 | local | 17356 | 0.79x | yes |
| h2x8192 | HEIGHT_SHARDED | 96 | [2, 8192] | 16384 | 48 | local_alias | n/a (shard not whole tiles) | | |
| h3x8192 | HEIGHT_SHARDED | 96 | [3, 8192] | 16384 | 72 | resplit | 18954 | 1.00x | yes |
| h3x8192 | HEIGHT_SHARDED | 96 | [3, 8192] | 16384 | 72 | local | 17305 | 1.10x | yes |
| h3x8192 | HEIGHT_SHARDED | 96 | [3, 8192] | 16384 | 72 | local_alias | n/a (shard not whole tiles) | | |
| h4x8192 | HEIGHT_SHARDED | 96 | [4, 8192] | 16384 | 96 | resplit | 28694 | 1.00x | yes |
| h4x8192 | HEIGHT_SHARDED | 96 | [4, 8192] | 16384 | 96 | local | 17352 | 1.65x | yes |
| h4x8192 | HEIGHT_SHARDED | 96 | [4, 8192] | 16384 | 96 | local_alias | n/a (shard not whole tiles) | | |
| h8x8192 | HEIGHT_SHARDED | 96 | [8, 8192] | 16384 | 192 | resplit | 32433 | 1.00x | yes |
| h8x8192 | HEIGHT_SHARDED | 96 | [8, 8192] | 16384 | 192 | local | 17454 | 1.86x | yes |
| h8x8192 | HEIGHT_SHARDED | 96 | [8, 8192] | 16384 | 192 | local_alias | n/a (shard not whole tiles) | | |
| h24x4064 | HEIGHT_SHARDED | 110 | [24, 4064] | 8128 | 332 | resplit | 61001 | 1.00x | yes |
| h24x4064 | HEIGHT_SHARDED | 110 | [24, 4064] | 8128 | 332 | local | 10190 | 5.99x | yes |
| h24x4064 | HEIGHT_SHARDED | 110 | [24, 4064] | 8128 | 332 | local_alias | n/a (shard not whole tiles) | | |
| h17x5120 | HEIGHT_SHARDED | 110 | [17, 5120] | 10240 | 295 | resplit | 110304 | 1.00x | yes |
| h17x5120 | HEIGHT_SHARDED | 110 | [17, 5120] | 10240 | 295 | local | 11763 | 9.38x | yes |
| h17x5120 | HEIGHT_SHARDED | 110 | [17, 5120] | 10240 | 295 | local_alias | n/a (shard not whole tiles) | | |
| b13x632f32 | BLOCK_SHARDED 10x11 | 110 | [13, 632] | 2528 | 55 | resplit | 11848 | 1.00x | yes |
| b13x632f32 | BLOCK_SHARDED 10x11 | 110 | [13, 632] | 2528 | 55 | local | 5544 | 2.14x | yes |
| b13x632f32 | BLOCK_SHARDED 10x11 | 110 | [13, 632] | 2528 | 55 | local_alias | n/a (shard not whole tiles) | | |
| b221x400 | BLOCK_SHARDED 10x11 | 110 | [221, 400] | 800 | 770 | resplit | 42279 | 1.00x | yes |
| b221x400 | BLOCK_SHARDED 10x11 | 110 | [221, 400] | 800 | 770 | local | 9608 | 4.40x | yes |
| b221x400 | BLOCK_SHARDED 10x11 | 110 | [221, 400] | 800 | 770 | local_alias | n/a (shard not whole tiles) | | |
| b16x848 | BLOCK_SHARDED 10x11 | 110 | [16, 848] | 1696 | 55 | resplit | 13238 | 1.00x | yes |
| b16x848 | BLOCK_SHARDED 10x11 | 110 | [16, 848] | 1696 | 55 | local | 3096 | 4.28x | yes |
| b16x848 | BLOCK_SHARDED 10x11 | 110 | [16, 848] | 1696 | 55 | local_alias | n/a (shard not whole tiles) | | |

## L1 per Tensix core: `local` staging one column chunk vs staging the whole row

Circular buffers (CBs) only (input staging, tiled, output staging; 2 chunks deep each; one page = one tile); the input and output shards come on top. Whole-row staging = the same 3 CBs, 2 deep, one chunk = the whole padded width.

| Case | dtype | Width tiles | Chunks x tiles | local CB KB | whole-row CB KB | Shards in+out KB |
|---|---|---:|---|---:|---:|---:|
| b23x848 | bf16 | 27 | 1 x 27 | 324 | 324 | 76 |
| h1x4096 | bf16 | 128 | 4 x 32 | 384 | 1536 | 16 |
| h2x4096 | bf16 | 128 | 4 x 32 | 384 | 1536 | 32 |
| h3x4096 | bf16 | 128 | 4 x 32 | 384 | 1536 | 48 |
| h1x8192 | bf16 | 256 | 8 x 32 | 384 | 3072 | 32 |
| h2x8192 | bf16 | 256 | 8 x 32 | 384 | 3072 | 64 |
| h3x8192 | bf16 | 256 | 8 x 32 | 384 | 3072 | 96 |
| h4x8192 | bf16 | 256 | 8 x 32 | 384 | 3072 | 128 |
| h8x8192 | bf16 | 256 | 8 x 32 | 384 | 3072 | 256 |
| h24x4064 | bf16 | 127 | 4 x 32 | 384 | 1524 | 381 |
| h17x5120 | bf16 | 160 | 5 x 32 | 384 | 1920 | 340 |
| b13x632f32 | fp32 | 20 | 1 x 20 | 480 | 480 | 64 |
| b221x400 | bf16 | 13 | 1 x 13 | 156 | 156 | 345 |
| b16x848 | bf16 | 27 | 1 x 27 | 324 | 324 | 53 |

## Mechanism: resplit cost vs Tensix cores and NoC direction ([72, 544] HEIGHT_SHARDED shards)

Same shards, more Tensix cores in row-major order. `swapped` = reader on NoC1, writer on NoC0.

| Tensix cores | resplit ns | resplit swapped ns | local ns | resplit / local | resplit swapped / local |
|---:|---:|---:|---:|---:|---:|
| 1 | 5378 | 5342 | 5152 | 1.04x | 1.04x |
| 2 | 6819 | 6836 | 5161 | 1.32x | 1.32x |
| 13 | 21555 | 6910 | 5339 | 4.04x | 1.29x |
| 26 | 54442 | 7301 | 5287 | 10.30x | 1.38x |
| 65 | 53787 | 19850 | 5379 | 10.00x | 3.69x |
| 110 | 51977 | 50295 | 5311 | 9.79x | 9.47x |

## One grid row (one-off probe, same box, median of 3)

The mechanism table's 13 Tensix cores are one 11-core grid row plus two on this 11×10 grid. The same
[72, 544] shards on exactly one grid row (11 Tensix cores):

| Tensix cores | resplit ns | resplit swapped ns | local ns | resplit / local | resplit swapped / local |
|---:|---:|---:|---:|---:|---:|
| 11 | 22530 | 6864 | 5290 | 4.26x | 1.30x |

## Copy ablation (one-off probe, same box, median of 3; timing only, the stubbed outputs are wrong)

`resplit` at HEIGHT [72, 544] on 110 Tensix cores with the reader's NoC reads and/or the writer's NoC writes
removed (everything else, including the barriers and the compute, unchanged):

| resplit build | ns |
|---|---:|
| full | 54 410 |
| no reads | 21 041 |
| no writes | 50 415 |
| neither | 4 782 |
| `local` (for reference) | 5 293 |

## Chunk rule ablation: balanced ≤ 32-tile chunks vs the widest divisor ≤ 32 (one-off probe, median of 3)

The previous rule took the widest divisor of the width in tiles that is ≤ 32. For a prime width (127 tiles)
that is 1 tile, so every stick was moved in 127 NoC transactions of 64 B and tilized one tile at a time.

| Case | Old plan (chunks × tiles) | New plan | resplit old → new ns | local old → new ns | local speedup over resplit, old → new |
|---|---|---|---:|---:|---:|
| h24x4064 | 127 × 1 | 4 × 32 | 140 967 → 61 694 | 71 560 → 10 153 | 1.97× → 6.08× |
| h17x5120 | 5 × 32 | 5 × 32 | 107 492 → 106 438 | 11 779 → 11 750 | (same plan) |

## Regimes (`test_resident_shard_locality_regimes`, interleaved A/B, median of 7 per pass, 3 passes)

| Regime | Baseline | Lever | Baseline ns (median of passes) | Lever ns | Speedup min–max |
|---|---|---|---:|---:|---:|
| HEIGHT [72, 544] bf16, 110 Tensix cores | resplit | local | 54 199 | 5 320 | 10.04–10.24× |
| BLOCK [311, 320] bf16, 10×11 | resplit | local | 48 796 | 11 173 | 4.29–4.37× |
| HEIGHT [32, 1024] bf16, 110 Tensix cores | local | local_alias | 4 223 | 2 729 | 1.53–1.55× |
| HEIGHT [24, 4064] bf16, 110 Tensix cores | resplit | local | 61 381 | 10 154 | 6.01–6.05× |
| HEIGHT [17, 5120] bf16, 110 Tensix cores | resplit | local | 109 452 | 11 732 | 8.86–9.34× |
| BLOCK [13, 632] fp32, 10×11 | resplit | local | 11 943 | 5 524 | 2.15–2.17× |
| BLOCK [221, 400] bf16, 10×11 | resplit | local | 39 490 | 9 601 | 4.06–4.19× |
| BLOCK [23, 848] bf16, 10×11 | resplit | local | 21 667 | 3 414 | 6.29–6.36× |
| BLOCK [16, 848] bf16, 10×11 | resplit | local | 13 094 | 3 091 | 4.23–4.27× |
| HEIGHT [1, 8192] bf16, 96 Tensix cores | resplit | local | 8 970 | 17 143 | 0.51–0.54× |

Sub-tile-row cells (single-pass sweep above, min–max over 3 sweep passes), local vs resplit on 96 Tensix cores:
[1, 1024] 1.59–1.60×, [2, 1024] 1.61–1.64×, [4, 1024] 1.71–1.75×; [1, 4096] 0.65×, [2, 4096] 0.83–0.85×,
[3, 4096] 1.09–1.17×; [1, 8192] 0.49–0.50×, [2, 8192] 0.79–0.81×, [3, 8192] 1.10–1.12×, [4, 8192] 1.57–1.69×,
[8, 8192] 1.86–1.94×.
