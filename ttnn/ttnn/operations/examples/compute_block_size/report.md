# Compute block size — (A + B) @ C, single-core report

box=bgd-lab-t3003-special-mstaletovic-for-reservation-40918  arch=WH_B0  cores=1  placement=single-core sharded-L1  N=5 (median)  kernel-iters=100 (steady-state)
problem: M=256 K=128 N=128  (M_tiles=8, K_tiles=4, N_tiles=4)  dtype=bf16  fidelity=HiFi2 fp32_dest_acc

Metric: DEVICE KERNEL DURATION [ns] per (A+B)@C evaluation. Speedup = per_tile_row / variant. Correctness gate: PCC vs torch.

| Variant | block_rows | num_blocks | Median ns | Std/med | Speedup | PCC |
|---|---:|---:|---:|---:|---:|---:|
| per_tile_row | 1 | 8 | 28526.8 | 0.0% | 1.00x | 0.99999 |
| block2 | 2 | 4 | 22518.8 | 0.0% | 1.27x | 0.99999 |
| block4 | 4 | 2 | 19026.6 | 0.0% | 1.50x | 0.99999 |
| one_block | 8 | 1 | 17387.6 | 0.0% | 1.64x | 0.99999 |

## Regimes (Wormhole B0 n150), `test_compute_block_size_regimes`
11 interleaved trials per variant, kernel-iters 20, ns per evaluation. Three runs gave identical medians to within 0.1 percent.

| M,K,N (tiles) | baseline | median ns | lever | median ns | speedup | baseline min..max | lever min..max |
|---|---|---:|---|---:|---:|---|---|
| 8,4,4 | per_tile_row (8 passes) | 29064 | one_block (1 pass) | 17271 | 1.68x | 29019..29108 | 17231..17284 |
| 2,16,16 | per_tile_row (2 passes) | 37202 | one_block (1 pass) | 35634 | 1.04x | 37178..37215 | 35624..35637 |

Exploratory sweep (`test_compute_block_size_device_perf`, 10 trials, per_tile_row -> one_block): 8,2,16 = 1.39x; 8,8,8 = 1.25x; 4,4,16 = 1.21x; 2,8,16 = 1.08x; 2,8,24 = 1.06x; 2,16,12 = 1.05x; 2,4,4 = 1.29x.
M=8 with K,N tiles of 8,12 or 16,4 does not fit in L1 (static CB region clashes with the sharded tensors).

## Blackhole p150b 11x10 — bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores (card 5, fw 19.7.0), 8 DRAM banks, AICLK 1350 MHz (this test uses 1 Tensix core) |
| metric / method | same as the blocks above: DEVICE KERNEL DURATION [ns] per (A+B)@C evaluation; `test_compute_block_size_device_perf` (N=5 median, kernel-iters 100) and `test_compute_block_size_regimes` (11 interleaved trials, kernel-iters 20, 3 passes) |

### Sweep (`test_compute_block_size_device_perf`) — M=256 K=128 N=128 (M_tiles=8, K_tiles=4, N_tiles=4), bf16, HiFi2, fp32_dest_acc

| Variant | block_rows | num_blocks | Median ns | Std/med | Speedup | PCC |
|---|---:|---:|---:|---:|---:|---:|
| per_tile_row | 1 | 8 | 17934.9 | 0.1% | 1.00x | 0.99999 |
| block2 | 2 | 4 | 12779.6 | 0.1% | 1.40x | 0.99999 |
| block4 | 4 | 2 | 10127.8 | 0.0% | 1.77x | 0.99999 |
| one_block | 8 | 1 | 8950.8 | 0.0% | 2.00x | 0.99999 |

### Regimes (`test_compute_block_size_regimes`, 3 passes)

Median of the three passes' medians; min..max over every trial of the three passes.

| M,K,N (tiles) | baseline | median ns | lever | median ns | speedup (3 passes) | verdict | baseline min..max | lever min..max |
|---|---|---:|---|---:|---:|---|---|---|
| 8,4,4 | per_tile_row (8 passes) | 17964 | one_block (1 pass) | 8978 | 2.000–2.001x | helps | 17882..18004 | 8974..8988 |
| 2,16,16 | per_tile_row (2 passes) | 19879 | one_block (1 pass) | 18620 | 1.068x | does_not_help (small gain; WH 1.04x flat) | 19875..19969 | 18613..18624 |

M,K,N = 2,32,16 · 2,16,32 · 2,32,32 · 4,16,16 do not fit in L1 (CB / sharded-tensor allocation fails; 2,16,16 runs,
PCC 0.99999), so no flat (≤ 1.05x) case is reachable on one Tensix core.
The reconfig ON/OFF ablation on this board is in `report_reconfig_ablation.md`.

### Reading it
- Same monotonic, diminishing-returns curve as WH B0 n150, but steeper: one_block is 2.00x on BH p150b vs 1.64x.
- The per-pass fixed cost barely moves (~1.3 µs per removed pass on BH p150b vs ~1.7 µs on WH B0 n150) while the
  payload halves (one_block 8951 ns vs 17388 ns), so the fixed cost is a larger share and the lever pays more.
- The WH "does not help" shape 2,16,16 still gains 1.07x on BH p150b; anything bigger runs out of L1 first.
