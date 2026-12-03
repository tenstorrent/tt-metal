# matmul_output_subblock — device report

- box: `bh-50-special-adamjanovic-for-reservation-188663`
- arch: Arch.BLACKHOLE (p150b, compute grid 11x10 = 110 Tensix cores, AICLK 1350 MHz)
- shape: M=16 N=16 K=1 tiles (single K-block); kernel_iters=100; rounds=10x5
- output tiles: 256; DEST capacity = 8 tiles (fp16, no fp32 accumulator)
- metric: DEVICE KERNEL DURATION [ns], median over rounds (±% = pstdev/median)
- takeaway: the matmul_block SRC-register operand reuse is the lever. A wide subblock (sb_w)
  loads one A-tile and reuses it across sb_w B-tiles; a tall subblock (sb_h) reuses one B-tile
  across sb_h A-rows; 1x1 reloads both operands per output tile. Bigger subblock -> fewer SRC
  loads (+ fewer per-subblock cycles) -> faster, up to the DEST budget (8 tiles).

| variant | sb (h×w) | reuses | ns/op | ±% | vs 1x1 |
|---------|----------|--------|-------|----|--------|
| sb_1x1 | 1×1 | none | 1038920.2 | 0.0 | 1.00x |
| sb_1x8 | 1×8 | A (across B) | 709476.4 | 0.0 | 1.46x |
| sb_8x1 | 8×1 | B (across A) | 709608.7 | 0.0 | 1.46x |
| sb_2x4 | 2×4 | A (across B) | 711477.3 | 0.0 | 1.46x |
| sb_4x2 | 4×2 | B (across A) | 711866.3 | 0.0 | 1.46x |
| sb_2x2 | 2×2 | A (across B) | 739682.3 | 0.0 | 1.40x |

## Regimes (Wormhole B0 n150), `test_matmul_output_subblock_regimes`
11 interleaved trials per variant, kernel-iters 20, ns per matmul; three runs identical to within 0.1 percent.

| Mt x Nt, Kt (tiles) | baseline | median ns | lever | median ns | speedup | baseline min..max | lever min..max |
|---|---|---:|---|---:|---:|---|---|
| 16x16, 1 | sb_1x1 | 24312 | sb_2x4 | 13905 | 1.75x | 24273..24325 | 13886..13915 |
| 16x16, 1 | sb_8x1 | 19167 | sb_1x8 | 13662 | 1.40x | 19151..19179 | 13647..13676 |
| 2x2, 1 | sb_1x1 | 670 | sb_2x2 | 656 | 1.02x | 666..675 | 654..659 |

Wormhole B0 Kt sweep at 16x16 output tiles (ns/op per 100 in-kernel iterations, vs sb_1x1), 10 trials, `test_matmul_output_subblock_device_perf`:
- Kt=1: 1x1 2418890; 1x8 1.77x; 8x1 1.26x; 2x4 1.74x; 4x2 1.58x; 2x2 1.56x.
- Kt=2: 1x1 3591548; 1x8 1.57x; 8x1 1.22x; 2x4 1.64x; 4x2 1.66x; 2x2 1.46x.
- Kt=4: 1x1 7018784; 1x8 1.61x; 8x1 1.36x; 2x4 1.69x; 4x2 1.69x; 2x2 1.51x.
- Kt=8: 1x1 13626296; 1x8 1.61x; 8x1 1.42x; 2x4 1.68x; 4x2 1.68x; 2x2 1.53x.
- Kt=12: 1x1 20256916; 2x4 1.69x; 4x2 1.69x. Kt=16: does not fit L1.
Small outputs (1x1 -> largest legal subblock, Kt=1): 2x2 1.01x; 1x8 (Mt=1,Nt=8) 1.07x; 2x4 (Mt=2,Nt=4) 1.06x; 4x4 1.27x (2x4); 2x2 at Kt=8 1.34x.

## Blackhole p150b 11x10 — regimes and sweeps

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores (card 5, fw 19.7.0), 8 DRAM banks, AICLK 1350 MHz (this test uses 1 Tensix core); box `bh-50-special-adamjanovic-for-reservation-188663` (the sweep at the top of this file is the same board) |
| metric / method | DEVICE KERNEL DURATION [ns]; `test_matmul_output_subblock_device_perf` (kernel-iters 100, rounds 10×5, ns per 100 iterations; shape via `MOS_MT` / `MOS_NT` / `MOS_KT`) and `test_matmul_output_subblock_regimes` (kernel-iters 20, 11 interleaved trials, ns per matmul, 3 passes) |

### Regimes (`test_matmul_output_subblock_regimes`, 3 passes)

Median of the three passes' medians; min..max over every trial of the three passes.

| Mt x Nt, Kt (tiles) | baseline | median ns | lever | median ns | speedup (3 passes) | verdict | baseline min..max | lever min..max |
|---|---|---:|---|---:|---:|---|---|---|
| 16x16, 1 | sb_1x1 | 10403 | sb_2x4 | 7123 | 1.46x | helps | 10396..10406 | 7121..7125 |
| 16x16, 1 | sb_8x1 | 7106 | sb_1x8 | 7104 | 1.00x | measure (logged only — verdict differs by arch) — WH 1.40x | 7104..7109 | 7101..7109 |
| 16x16, 4 | sb_1x1 | 29298 | sb_2x4 | 26624 | 1.10x | measure (logged only — verdict differs by arch) — WH ~1.69x | 29294..29299 | 26621..26628 |
| 2x2, 1 | sb_1x1 | 345 | sb_2x2 | 354 | 0.97–0.98x | does_not_help | 343..348 | 352..356 |

### Kt sweep at 16×16 output tiles (`test_matmul_output_subblock_device_perf`, ns per 100 iterations, vs sb_1x1)
- Kt=1: 1x1 1038920; 1x8 1.46x; 8x1 1.46x; 2x4 1.46x; 4x2 1.46x; 2x2 1.40x.
- Kt=2: 1x1 1599177; 1x8 1.18x; 8x1 1.18x; 2x4 1.17x; 4x2 1.17x; 2x2 1.15x.
- Kt=4: 1x1 2920303; 1x8 1.10x; 8x1 1.10x; 2x4 1.10x; 4x2 1.10x; 2x2 1.08x.
- Kt=8: 1x1 5574829; 1x8 1.06x; 8x1 1.06x; 2x4 1.06x; 4x2 1.06x; 2x2 1.05x.
- Kt=12: 1x1 8229533; 1x8 1.05x; 2x4 1.05x; 4x2 1.05x. Kt=16: does not fit L1 (allocator out of memory).

### Output-size sweep (`test_matmul_output_subblock_device_perf`, vs sb_1x1)
- 8×8 output tiles, Kt=1: 1x1 271261; 1x8 1.36x; 8x1 1.35x; 2x4 1.35x; 4x2 1.35x; 2x2 1.34x.
- 4×4 output tiles, Kt=1: 1x1 79568; 2x4 1.07x; 4x2 1.07x; 2x2 1.15x.
- 2×2 output tiles, Kt=8: 1x1 105313; 2x2 0.98x (WH 1.34x).

### Reading it
- The Kt=1 subblock win is 1.46x on BH p150b vs 1.75x on WH B0 n150, and on BH it collapses with K (1.18x at Kt=2,
  1.10x at Kt=4, 1.05x at Kt=12) where WH B0 n150 holds 1.66–1.69x up to Kt=12.
- Tall `8×1` == wide `1×8` on BH p150b at every Kt; the WH B0 n150 orientation penalty (`sb_8x1` 1.26x vs `sb_1x8`
  1.77x) does not exist on Blackhole. Any 8-tile subblock is fine on BH.
- BH p150b's `sb_1x1` baseline is 2.3x faster than WH B0 n150's (10403 vs 24312 ns) — more than the 1.35x AICLK ratio —
  so what a bigger subblock saves on BH is mostly the per-subblock fixed cost, which K inner steps already amortize.
- Small outputs gain little on BH p150b: 2×2 at Kt=8 0.98x (WH 1.34x); 4×4 at Kt=1 1.07x with `2×4`, 1.15x with `2×2`.
