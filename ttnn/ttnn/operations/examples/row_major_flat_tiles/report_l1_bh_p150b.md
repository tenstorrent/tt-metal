# row_major_flat_tiles — l1_sharded reduce (x - mean_row), tilize_untilize vs flat_tiles

box=bh-50-special-adamjanovic-for-reservation-188663  arch=BH  grid=11x10  clock=1350 MHz  N=3 (median)  kernel-iters=1 (per-launch latency)

HEIGHT_SHARDED L1 ROW_MAJOR bf16 [H, W] in and out, S sticks per Tensix core, H / S Tensix cores. Baseline: stage each shard into 32-stick tile-rows (zero rows past S, zero columns past W), tilize, REDUCE_ROW mean, subtract, untilize, copy back. Lever: flat tiles in the mode W picks.

| H | W | S | Tensix cores | flat mode | tilize_untilize ns | flat_tiles ns | speedup |
|---:|---:|---:|---:|---|---:|---:|---:|
| 32 | 4096 | 1 | 32 | whole | 18746 | 1221 | 15.35x |
| 64 | 8192 | 1 | 64 | whole | 32881 | 1353 | 24.30x |
| 256 | 4096 | 4 | 64 | whole | 18967 | 2537 | 7.48x |
| 512 | 2048 | 8 | 64 | whole | 12119 | 2959 | 4.10x |
| 2048 | 2048 | 32 | 64 | whole | 13428 | 9194 | 1.46x |
| 8192 | 1024 | 128 | 64 | whole | 21637 | 19404 | 1.12x |
| 8192 | 8 | 128 | 64 | narrow | 6004 | 6639 | 0.90x |
| 32768 | 8 | 512 | 64 | narrow | 18621 | 7099 | 2.62x |
| 65536 | 8 | 1024 | 64 | narrow | 35419 | 7719 | 4.59x |
| 4096 | 16 | 64 | 64 | narrow | 3921 | 11465 | 0.34x |
| 8192 | 16 | 128 | 64 | narrow | 6020 | 11628 | 0.52x |
| 32768 | 16 | 512 | 64 | narrow | 18613 | 12503 | 1.49x |
| 131072 | 16 | 2048 | 64 | narrow | 68924 | 16350 | 4.22x |
| 64 | 544 | 1 | 64 | padded | 5199 | 1308 | 3.97x |
| 256 | 544 | 4 | 64 | padded | 5330 | 2188 | 2.44x |
| 512 | 544 | 8 | 64 | padded | 5483 | 3376 | 1.62x |
| 1024 | 544 | 16 | 64 | padded | 5784 | 5756 | 1.00x |
| 2048 | 544 | 32 | 64 | padded | 6217 | 10483 | 0.59x |
| 64 | 1056 | 1 | 64 | padded | 7553 | 1592 | 4.74x |
| 512 | 1056 | 8 | 64 | padded | 7850 | 5417 | 1.45x |
| 2048 | 1056 | 32 | 64 | padded | 8674 | 14049 | 0.62x |
| 64 | 96 | 1 | 64 | padded | 2249 | 1284 | 1.75x |
| 512 | 96 | 8 | 64 | padded | 2364 | 3383 | 0.70x |
| 2048 | 96 | 32 | 64 | padded | 3133 | 10456 | 0.30x |
