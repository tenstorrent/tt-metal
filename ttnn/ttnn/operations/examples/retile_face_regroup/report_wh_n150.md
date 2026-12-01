# retile_face_regroup — via_row_major vs face_rows vs runs

box=bgd-lab-22-special-adamjanovic-for-reservation-180289  arch=WH_B0  grid=8x8  clock=unknown MHz  N=5 (median)  kernel-iters=1 (per-launch latency)  date=2026-12-01

Interleaved DRAM bf16 TILE [H, W] with [th_in, 32] tiles in, [th_out, 32] tiles out. Units of max(th_in, th_out) rows x CW tile-columns over min(units, grid) Tensix cores, identical for all variants.

| H | W | th_in -> th_out | Tensix cores | via_row_major ns | face_rows ns | runs ns | runs vs via_row_major |
|---:|---:|---|---:|---:|---:|---:|---:|
| 32 | 64 | 16 -> 32 | 1 | 5705 | 5580 | 1492 | 3.82x |
| 32 | 64 | 32 -> 16 | 1 | 5809 | 4845 | 1480 | 3.92x |
| 32 | 64 | 1 -> 32 | 1 | 8056 | 7663 | 7668 | 1.05x |
| 32 | 64 | 32 -> 1 | 1 | 11148 | 7850 | 7813 | 1.43x |
| 32 | 64 | 8 -> 4 | 4 | 2786 | 2072 | 1479 | 1.88x |
| 32 | 256 | 16 -> 32 | 1 | 16558 | 20168 | 3278 | 5.05x |
| 32 | 256 | 32 -> 16 | 1 | 17361 | 16623 | 2955 | 5.88x |
| 128 | 512 | 16 -> 32 | 8 | 17093 | 20788 | 3912 | 4.37x |
| 128 | 512 | 1 -> 32 | 8 | 26105 | 27522 | 27406 | 0.95x |
| 2048 | 2048 | 16 -> 32 | 64 | 134068 | 173651 | 91730 | 1.46x |
| 2048 | 2048 | 32 -> 16 | 64 | 136483 | 141847 | 84098 | 1.62x |
| 2048 | 2048 | 1 -> 32 | 64 | 209458 | 227665 | 227216 | 0.92x |
