# eltwise_l1_vs_dest_accumulate — device report

- box: `bh-50-special-adamjanovic-for-reservation-188663`
- arch: Arch.BLACKHOLE (p150b, compute grid 11x10 = 110 Tensix cores, AICLK 1350 MHz)
- shape: 64 blocks x 1 tiles (fp32); kernel_iters=100; rounds=10x5
- accumulation steps per launch: 6400
- metric: DEVICE KERNEL DURATION [ns], median over rounds (±% = pstdev/median)
- takeaway: the win tracks how much L1 traffic the accumulator pays. rmw round-trips acc through
  unpack+add+pack every tile; pack_l1_acc only packs acc (packer folds DEST onto it, never
  unpacks) once per pair; dest_acc keeps the running sum in DEST and touches L1 once, at the end.

| method | ns/op | ±% | vs rmw |
|--------|-------|----|--------|
| rmw | 988128.1 | 0.0 | 1.00x |
| pack_l1_acc | 194649.4 | 0.1 | 5.08x |
| dest_acc | 92980.2 | 0.0 | 10.63x |

## Regimes (Wormhole B0 n150), `test_eltwise_l1_vs_dest_accumulate_regimes`
11 interleaved trials per variant, kernel-iters 100, ns per accumulation pass; three runs identical to within 0.1 percent.

| B steps | baseline | median ns | lever | median ns | speedup | baseline min..max | lever min..max |
|---:|---|---:|---|---:|---:|---|---|
| 64 | rmw | 23784 | pack_l1_acc | 5769 | 4.12x | 23653..23791 | 5735..5808 |
| 2 | pack_l1_acc | 367 | dest_acc | 370 | 0.99x | 366..368 | 365..373 |

Exploratory step sweep on WH B0 (`test_eltwise_l1_vs_dest_accumulate_device_perf`, ns per pass; rmw / pack_l1_acc / dest_acc):
B=2: 745 / 368 / 369; B=4: 1484 / 539 / 495; B=8: 2973 / 884 / 754; B=16: 5940 / 1599 / 1278; B=64: 23639 / 5768 / 4447.
With kernel_iters=1 (cold, includes launch/startup) B=2 is 1199 / 555 / 554 ns, B=4 is 1904 / 883 / 602 ns.

## Blackhole p150b 11x10 — regimes and step sweep

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores (card 5, fw 19.7.0), 8 DRAM banks, AICLK 1350 MHz (this test uses 1 Tensix core); box `bh-50-special-adamjanovic-for-reservation-188663` (the table at the top of this file is the same board) |
| metric / method | DEVICE KERNEL DURATION [ns]; `test_eltwise_l1_vs_dest_accumulate_device_perf` (B × 1 tile, fp32, kernel-iters 100, rounds 10×5, ns per 100 passes; B via `ELDA_B`) and `test_eltwise_l1_vs_dest_accumulate_regimes` (kernel-iters 100, 11 interleaved trials, ns per accumulation pass, 3 passes) |

### Regimes (`test_eltwise_l1_vs_dest_accumulate_regimes`, 3 passes)

Median of the three passes' medians; min..max over every trial of the three passes.

| B steps | baseline | median ns | lever | median ns | speedup (3 passes) | verdict | baseline min..max | lever min..max |
|---:|---|---:|---|---:|---:|---|---|---|
| 64 | rmw | 9879 | pack_l1_acc | 1946 | 5.08x | helps | 9642..9888 | 1946..1947 |
| 64 | pack_l1_acc | 1947 | dest_acc | 930 | 2.09x | helps — WH 1.30x | 1946..1947 | 929..931 |
| 2 | pack_l1_acc | 156 | dest_acc | 156 | 1.00x | does_not_help | 155..159 | 156..156 |

### Step sweep (`test_eltwise_l1_vs_dest_accumulate_device_perf`, ns per pass = ns/op ÷ 100; rmw / pack_l1_acc / dest_acc)
B=2: 326 / 156 / 156; B=4: 631 / 210 / 180; B=8: 1245 / 324 / 229; B=16: 2487 / 553 / 330; B=64: 9881 / 1946 / 930.
- rmw → pack_l1_acc: 2.09x / 3.00x / 3.84x / 4.50x / 5.08x (WH 2.03x … 4.10x).
- pack_l1_acc → dest_acc: 1.00x / 1.17x / 1.42x / 1.68x / 2.09x (WH 0.99x / 1.09x / 1.17x / 1.25x / 1.30x).

### Reading it
- Same ordering as WH B0 n150 (rmw < pack_l1_acc < dest_acc), but every gap is wider: dest_acc vs rmw is 10.63x
  at 64 steps.
- DEST-resident accumulation pays sooner and more on BH p150b: 1.17x already at 4 steps, 2.09x at 64 (WH 1.09x / 1.30x).
  The marginal cost per step is ~29 ns (pack_l1_acc) vs ~12.5 ns (dest_acc) on BH p150b, ~87 vs ~66 ns on WH B0 n150.
- B = 2 is flat on both boards: one pair costs one add plus one pack whichever way it is folded.
