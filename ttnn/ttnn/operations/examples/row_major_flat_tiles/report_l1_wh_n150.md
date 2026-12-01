# row_major_flat_tiles — l1_sharded reduce (x - mean_row), tilize_untilize vs flat_tiles

box=bgd-lab-22-special-adamjanovic-for-reservation-180289  arch=WH_B0  grid=8x8  clock=unknown MHz  N=5 (median)  kernel-iters=1 (per-launch latency)  date=2026-12-01  sha=f9224c41177

HEIGHT_SHARDED L1 ROW_MAJOR bf16 [H, W] in and out, S sticks per Tensix core, H / S Tensix cores. Baseline: stage each shard into 32-stick tile-rows (zero rows past S, zero columns past W), tilize, REDUCE_ROW mean, subtract, untilize, copy back. Lever: flat tiles in the mode W picks.

| H | W | S | Tensix cores | flat mode | tilize_untilize ns | flat_tiles ns | speedup |
|---:|---:|---:|---:|---|---:|---:|---:|
| 32 | 4096 | 1 | 32 | whole | 44586 | 1870 | 23.84x |
| 64 | 8192 | 1 | 64 | whole | 82243 | 2281 | 36.06x |
| 256 | 4096 | 4 | 64 | whole | 45127 | 4340 | 10.40x |
| 512 | 2048 | 8 | 64 | whole | 26876 | 5147 | 5.22x |
| 2048 | 2048 | 32 | 64 | whole | 30448 | 16604 | 1.83x |
| 8192 | 1024 | 128 | 64 | whole | 52494 | 33660 | 1.56x |
| 8192 | 8 | 128 | 64 | narrow | 9655 | 14959 | 0.65x |
| 32768 | 8 | 512 | 64 | narrow | 32512 | 15692 | 2.07x |
| 65536 | 8 | 1024 | 64 | narrow | 63045 | 16692 | 3.78x |
| 4096 | 16 | 64 | 64 | narrow | 5840 | 26617 | 0.22x |
| 8192 | 16 | 128 | 64 | narrow | 9688 | 26838 | 0.36x |
| 32768 | 16 | 512 | 64 | narrow | 32557 | 28324 | 1.15x |
| 131072 | 16 | 2048 | 64 | narrow | 124890 | 34632 | 3.61x |
| 64 | 544 | 1 | 64 | padded | 12959 | 2052 | 6.32x |
| 256 | 544 | 4 | 64 | padded | 13136 | 3547 | 3.70x |
| 512 | 544 | 8 | 64 | padded | 13432 | 5537 | 2.43x |
| 1024 | 544 | 16 | 64 | padded | 13979 | 9539 | 1.47x |
| 2048 | 544 | 32 | 64 | padded | 15201 | 17558 | 0.87x |
| 64 | 1056 | 1 | 64 | padded | 21112 | 2515 | 8.39x |
| 512 | 1056 | 8 | 64 | padded | 21803 | 9317 | 2.34x |
| 2048 | 1056 | 32 | 64 | padded | 22693 | 25751 | 0.88x |
| 64 | 96 | 1 | 64 | padded | 3509 | 1992 | 1.76x |
| 512 | 96 | 8 | 64 | padded | 3753 | 5260 | 0.71x |
| 2048 | 96 | 32 | 64 | padded | 4765 | 16502 | 0.29x |
