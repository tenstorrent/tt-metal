# retile_face_regroup — via_row_major vs face_rows vs runs

box=bh-50-special-adamjanovic-for-reservation-188663  arch=BH  grid=11x10  clock=1350 MHz  N=3 (median)  kernel-iters=1 (per-launch latency)

Interleaved DRAM bf16 TILE [H, W] with [th_in, 32] tiles in, [th_out, 32] tiles out. Units of max(th_in, th_out) rows x CW tile-columns over min(units, grid) Tensix cores, identical for all variants.

| H | W | th_in -> th_out | Tensix cores | via_row_major ns | face_rows ns | runs ns | runs vs via_row_major |
|---:|---:|---|---:|---:|---:|---:|---:|
| 32 | 64 | 16 -> 32 | 1 | 4125 | 4107 | 1121 | 3.68x |
| 32 | 64 | 32 -> 16 | 1 | 4293 | 3584 | 1101 | 3.90x |
| 32 | 64 | 1 -> 32 | 1 | 5805 | 5420 | 5388 | 1.08x |
| 32 | 64 | 32 -> 1 | 1 | 7873 | 5704 | 5704 | 1.38x |
| 32 | 64 | 8 -> 4 | 4 | 1955 | 1564 | 1136 | 1.72x |
| 32 | 256 | 16 -> 32 | 1 | 12063 | 14124 | 2197 | 5.49x |
| 32 | 256 | 32 -> 16 | 1 | 12847 | 11837 | 2060 | 6.24x |
| 128 | 512 | 16 -> 32 | 8 | 12265 | 14312 | 2380 | 5.15x |
| 128 | 512 | 1 -> 32 | 8 | 18384 | 18821 | 18821 | 0.98x |
| 2048 | 2048 | 16 -> 32 | 110 | 68843 | 82360 | 40359 | 1.71x |
| 2048 | 2048 | 32 -> 16 | 110 | 68164 | 66796 | 40249 | 1.69x |
| 2048 | 2048 | 1 -> 32 | 110 | 271341 | 274496 | 275130 | 0.99x |
