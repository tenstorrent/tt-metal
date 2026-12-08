# Row all-reduce: one-shot vs wave-pipelined exchange

box=bh-50-special-adamjanovic-for-reservation-188663 arch=BH grid=11x10=110 Tensix cores CHIP_FREQ=1350.0 MHz  arch=BH  N=3 (median)  kernel-iters=1  group=8 Tensix cores along a grid row  groups=8  Tensix cores=64

| Case | Tile-rows x tiles per Tensix core | Method | Tiles per wave | ns per all-reduce | vs one_shot |
|---|---:|---|---:|---:|---:|
| tall | 32 x 4 | one_shot | 128 | 22024 | 1.00x |
| tall | 32 x 4 | waves=2 | 64 | 17779 | 1.24x |
| tall | 32 x 4 | waves=4 | 32 | 16019 | 1.37x |
| tall | 32 x 4 | waves=8 | 16 | 16233 | 1.36x |
| wide | 8 x 16 | one_shot | 128 | 13801 | 1.00x |
| wide | 8 x 16 | waves=2 | 64 | 12416 | 1.11x |
| wide | 8 x 16 | waves=4 | 32 | 11896 | 1.16x |
| wide | 8 x 16 | waves=8 | 16 | 13474 | 1.02x |
| short_narrow | 8 x 1 | one_shot | 8 | 5476 | 1.00x |
| short_narrow | 8 x 1 | waves=2 | 4 | 5376 | 1.02x |
| short_narrow | 8 x 1 | waves=4 | 2 | 5916 | 0.93x |
| short_narrow | 8 x 1 | waves=8 | 1 | 8326 | 0.66x |

BH p150b 11x10 = 110 Tensix cores, fw 19.7.0, AICLK 1350 MHz (profiler `CHIP_FREQ`); 64 of the 110 Tensix cores
are used (8 groups of 8 along grid rows). Methods of one case are measured interleaved, so a ratio holds even if
the clock moves between cases. Re-run when an absolute number looks off.
