# row_major_flat_tiles — tilize_untilize vs flat_tiles

box=bh-50-special-adamjanovic-for-reservation-188663  arch=BH  grid=11x10  clock=1350 MHz  N=1 (single pass)  kernel-iters=1 (per-launch latency)

Interleaved DRAM ROW_MAJOR bf16 [H, W] in and out. Tile-rows (32 sticks) split in contiguous ranges over min(H / 32, grid) Tensix cores, identical for both variants. GB/s = (bytes read + bytes written) / time (baseline / lever). CB KB = circular buffers per Tensix core. Reduce datapath = the one each variant runs (`resolve_reduce_algo`).

| Case | Op | H | W | Tensix cores | tilize_untilize ns | flat_tiles ns | speedup | GB/s | CB KB base / lever | reduce datapath base / lever |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---|
| eltwise | relu | 32 | 64 | 1 | 3253 | 2915 | 1.12x | 2.5 / 2.8 | 32 / 16 |  |
| eltwise | relu | 512 | 64 | 16 | 3460 | 3013 | 1.15x | 37.9 / 43.5 | 32 / 16 |  |
| eltwise | relu | 2048 | 64 | 64 | 5851 | 5509 | 1.06x | 89.6 / 95.2 | 32 / 16 |  |
| eltwise | relu | 8192 | 64 | 110 | 18387 | 18032 | 1.02x | 114.1 / 116.3 | 32 / 16 |  |
| eltwise | relu | 32 | 1024 | 1 | 9759 | 7695 | 1.27x | 13.4 / 17.0 | 512 / 256 |  |
| eltwise | relu | 512 | 1024 | 16 | 13835 | 11767 | 1.18x | 151.6 / 178.2 | 512 / 256 |  |
| eltwise | relu | 2048 | 1024 | 64 | 25432 | 23939 | 1.06x | 329.8 / 350.4 | 512 / 256 |  |
| eltwise | relu | 8192 | 1024 | 110 | 84576 | 82804 | 1.02x | 396.7 / 405.2 | 512 / 256 |  |
| eltwise | relu | 32 | 4096 | 1 | 31850 | 22149 | 1.44x | 16.5 / 23.7 | 512 / 256 |  |
| eltwise | relu | 512 | 4096 | 16 | 35729 | 26150 | 1.37x | 234.8 / 320.8 | 512 / 256 |  |
| eltwise | relu | 2048 | 4096 | 64 | 81732 | 80796 | 1.01x | 410.5 / 415.3 | 512 / 256 |  |
| eltwise | relu | 8192 | 4096 | 110 | 323902 | 311127 | 1.04x | 414.4 / 431.4 | 512 / 256 |  |
| eltwise | gelu | 32 | 64 | 1 | 3339 | 2910 | 1.15x | 2.5 / 2.8 | 32 / 16 |  |
| eltwise | gelu | 512 | 64 | 16 | 3502 | 3063 | 1.14x | 37.4 / 42.8 | 32 / 16 |  |
| eltwise | gelu | 2048 | 64 | 64 | 5875 | 5604 | 1.05x | 89.2 / 93.6 | 32 / 16 |  |
| eltwise | gelu | 8192 | 64 | 110 | 18267 | 18016 | 1.01x | 114.8 / 116.4 | 32 / 16 |  |
| eltwise | gelu | 32 | 1024 | 1 | 10508 | 8423 | 1.25x | 12.5 / 15.6 | 512 / 256 |  |
| eltwise | gelu | 512 | 1024 | 16 | 14533 | 12331 | 1.18x | 144.3 / 170.1 | 512 / 256 |  |
| eltwise | gelu | 2048 | 1024 | 64 | 26627 | 24261 | 1.10x | 315.0 / 345.8 | 512 / 256 |  |
| eltwise | gelu | 8192 | 1024 | 110 | 84575 | 83585 | 1.01x | 396.7 / 401.4 | 512 / 256 |  |
| eltwise | gelu | 32 | 4096 | 1 | 34890 | 25193 | 1.38x | 15.0 / 20.8 | 512 / 256 |  |
| eltwise | gelu | 512 | 4096 | 16 | 39019 | 29291 | 1.33x | 215.0 / 286.4 | 512 / 256 |  |
| eltwise | gelu | 2048 | 4096 | 64 | 80406 | 81346 | 0.99x | 417.3 / 412.5 | 512 / 256 |  |
| eltwise | gelu | 8192 | 4096 | 110 | 318486 | 313464 | 1.02x | 421.4 / 428.2 | 512 / 256 |  |
| eltwise | relu x16 | 32 | 1024 | 1 | 73104 | 70921 | 1.03x | 1.8 / 1.8 | 512 / 256 |  |
| eltwise | relu x16 | 512 | 1024 | 16 | 77051 | 74921 | 1.03x | 27.2 / 28.0 | 512 / 256 |  |
| eltwise | relu x16 | 2048 | 1024 | 64 | 88902 | 86876 | 1.02x | 94.4 / 96.6 | 512 / 256 |  |
| eltwise | relu x16 | 8192 | 1024 | 110 | 247478 | 239597 | 1.03x | 135.6 / 140.0 | 512 / 256 |  |
| eltwise | relu x16 | 32 | 4096 | 1 | 285055 | 275590 | 1.03x | 1.8 / 1.9 | 512 / 256 |  |
| eltwise | relu x16 | 512 | 4096 | 16 | 289030 | 279770 | 1.03x | 29.0 / 30.0 | 512 / 256 |  |
| eltwise | relu x16 | 2048 | 4096 | 64 | 306687 | 293402 | 1.05x | 109.4 / 114.4 | 512 / 256 |  |
| eltwise | relu x16 | 8192 | 4096 | 110 | 893281 | 853099 | 1.05x | 150.3 / 157.3 | 512 / 256 |  |
| reduce | x - mean | 32 | 1024 | 1 | 6299 | 7582 | 0.83x | 20.8 / 17.3 | 516 / 322 | accumulate / reduce_tile |
| reduce | x - mean | 512 | 1024 | 16 | 10320 | 11639 | 0.89x | 203.2 / 180.2 | 516 / 322 | accumulate / reduce_tile |
| reduce | x - mean | 2048 | 1024 | 64 | 23031 | 23920 | 0.96x | 364.2 / 350.7 | 516 / 322 | accumulate / reduce_tile |
| reduce | x - mean | 8192 | 1024 | 110 | 81131 | 82681 | 0.98x | 413.6 / 405.8 | 516 / 322 | accumulate / reduce_tile |
| reduce | x - mean | 32 | 2048 | 1 | 10119 | 11392 | 0.89x | 25.9 / 23.0 | 644 / 290 | accumulate / reduce_tile |
| reduce | x - mean | 512 | 2048 | 16 | 16625 | 15368 | 1.08x | 252.3 / 272.9 | 644 / 290 | accumulate / reduce_tile |
| reduce | x - mean | 2048 | 2048 | 64 | 43988 | 43027 | 1.02x | 381.4 / 389.9 | 644 / 290 | accumulate / reduce_tile |
| reduce | x - mean | 8192 | 2048 | 110 | 158924 | 156861 | 1.01x | 422.3 / 427.8 | 644 / 290 | accumulate / reduce_tile |
| reduce | x - mean | 32 | 4096 | 1 | 17734 | 17375 | 1.02x | 29.6 / 30.2 | 900 / 274 | accumulate / accumulate |
| reduce | x - mean | 512 | 4096 | 16 | 28736 | 23304 | 1.23x | 291.9 / 360.0 | 900 / 274 | accumulate / accumulate |
| reduce | x - mean | 2048 | 4096 | 64 | 85022 | 79844 | 1.06x | 394.7 / 420.2 | 900 / 274 | accumulate / accumulate |
| reduce | x - mean | 8192 | 4096 | 110 | 315816 | 306730 | 1.03x | 425.0 / 437.6 | 900 / 274 | accumulate / accumulate |
| reduce | x - mean | 32 | 8192 | 1 | 32607 | 22899 | 1.42x | 32.2 / 45.8 | 900 / 266 | accumulate / accumulate |
| reduce | x - mean | 512 | 8192 | 16 | 55724 | 47247 | 1.18x | 301.1 / 355.1 | 900 / 266 | accumulate / accumulate |
| reduce | x - mean | 2048 | 8192 | 64 | 165504 | 167777 | 0.99x | 405.5 / 400.0 | 900 / 266 | accumulate / accumulate |
| reduce | x - mean | 8192 | 8192 | 110 | 633456 | 645967 | 0.98x | 423.8 / 415.6 | 900 / 266 | accumulate / accumulate |
| reduce | x - mean | 32 | 1536 | 1 | 8770 | n/a (W % 1024 != 0: refused) |  | 22.4 | 484 / - | accumulate / - |
| reduce | x - mean | 512 | 1536 | 16 | 12799 | n/a (W % 1024 != 0: refused) |  | 245.8 | 484 / - | accumulate / - |
| reduce | x - mean | 2048 | 1536 | 64 | 32493 | n/a (W % 1024 != 0: refused) |  | 387.2 | 484 / - | accumulate / - |
| reduce | x - mean | 8192 | 1536 | 110 | 115669 | n/a (W % 1024 != 0: refused) |  | 435.1 | 484 / - | accumulate / - |

## Reduce ablation: datapath and read order

`accumulate` = pairwise add_tiles in DEST + SFPU within-tile collapse + x 1/W (one collapse per output); `reduce_tile` = FPU reduce_tile per tile with a scaler tile. flat_tiles produces one mean per row (32 per tile-row), the baseline one per tile-row. Read order (flat_tiles): `row` = a stick's Wf flat tiles back to back (Wf consecutive 2 KB transfers to one DRAM bank), `interleaved` = flat-tile column by column across the block's sticks. ns, median.

| H | W | Wf | Tensix cores | tilize_untilize accumulate | tilize_untilize reduce_tile | flat_tiles accumulate row | flat_tiles accumulate interleaved | flat_tiles reduce_tile interleaved |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 32 | 1024 | 1 | 1 | 6280 | 7195 | 14941 | 14949 | 7601 |
| 32 | 2048 | 2 | 1 | 10148 | 11767 | 15114 | 15002 | 11426 |
| 32 | 4096 | 4 | 1 | 17576 | 20799 | 17347 | 17426 | 19591 |
| 32 | 8192 | 8 | 1 | 32570 | 38947 | 22745 | 22901 | 36396 |
| 2048 | 4096 | 4 | 64 | 85188 | 86101 | 90866 | 80940 | 81263 |
| 8192 | 8192 | 8 | 110 | 632312 | 639456 | 703207 | 644810 | 657083 |
