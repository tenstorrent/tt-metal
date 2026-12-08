# bank_stagger — measured report

| stamp | value |
|---|---|
| box | `bh-50-special-adamjanovic-for-reservation-188663` |
| arch | Blackhole p150b, compute grid 11×10 = 110 Tensix cores, 8 DRAM banks, AICLK 1350 MHz |
| metric | `DEVICE KERNEL DURATION [ns]`, read in-process (`ttnn.ReadDeviceProfiler` + `ttnn.get_latest_programs_perf_data`) |
| method | `test_bank_stagger_device_perf`: 3 warmup launches per variant, then 5 trials × 10 launches, variants interleaved per trial, median of trials, `kernel-iters=1`; every variant checked bit-exact first. Shapes sized to 110 tile-rows (`3520`) |

> Illustrative, not a CI bound. WH B0 n150: [`report_wh_n150.md`](report_wh_n150.md).

Op: layout conversion bf16, `ROW_MAJOR` DRAM → `TILE` interleaved DRAM, units of 32 rows × `chunk` tiles.
Source `ws` = width-sharded, one shard per bank; `il` = interleaved. `nt_h` = tile-rows, `n_w` =
units per tile-row, `blk` = blocks per core. `spread` = (max − min) / median over trials.

## Width-sharded (`ws`) and interleaved (`il`) sources — all three variants

`stagger` = `stagger_blocks` (block rotation), `rows` = `stagger_rows` (row rotation).

```
         shape src chunk read B nt_h  n_w cores blk  variant        ns  spread  vs none
   3520x1024    ws     4    256  110    8   110   8  none       101138    1.3%    base
   3520x1024    ws     4    256  110    8   110   8  stagger     77137    1.7%  1.311x
   3520x1024    ws     4    256  110    8   110   8  rows       102367    0.7%  0.988x

   7040x1024    ws     4    256  220    8   110  16  none       193286    0.5%    base
   7040x1024    ws     4    256  220    8   110  16  stagger    160399    1.8%  1.205x
   7040x1024    ws     4    256  220    8   110  16  rows       193566    0.7%  0.999x

   3520x4096    ws    16   1024  110    8   110   8  none       185780    1.0%    base
   3520x4096    ws    16   1024  110    8   110   8  stagger    157211    0.7%  1.182x
   3520x4096    ws    16   1024  110    8   110   8  rows       185797    0.8%  1.000x

   7040x4096    ws    16   1024  220    8   110  16  none       355180    1.8%    base
   7040x4096    ws    16   1024  220    8   110  16  stagger    315957    1.1%  1.124x
   7040x4096    ws    16   1024  220    8   110  16  rows       354824    0.8%  1.001x

     32x7040    il     2    128    1  110   110   1  none         7372    0.9%    base
     32x7040    il     2    128    1  110   110   1  stagger      7386    1.3%  0.998x
     32x7040    il     2    128    1  110   110   1  rows         7080    1.3%  1.041x

     32x56320   il    16   1024    1  110   110   1  none        18876    1.2%    base
     32x56320   il    16   1024    1  110   110   1  stagger     18993    0.7%  0.994x
     32x56320   il    16   1024    1  110   110   1  rows        17959    1.5%  1.051x

   3520x512     il    16   1024  110    1   110   1  none        18305    1.3%    base
   3520x512     il    16   1024  110    1   110   1  stagger     18413    1.3%  0.994x
   3520x512     il    16   1024  110    1   110   1  rows        17812    1.0%  1.028x
```

Four blocks per core on the interleaved source (same test, `BS_CASES=128x56320x16il`, same method):

```
         shape src chunk read B nt_h  n_w cores blk  variant        ns  spread  vs none
    128x56320   il    16   1024    4  110   110   4  none        66088    0.6%    base
    128x56320   il    16   1024    4  110   110   4  stagger     66036    0.3%  1.001x
    128x56320   il    16   1024    4  110   110   4  rows        65530    0.8%  1.009x
```

## Regimes (`test_bank_stagger_regimes`, 5 alternated trials per variant, 3 runs)

```
regime                             setup                                    baseline -> lever   speedup (min-max of 3 runs)
helps_stagger_ws_256B_1row         [3520, 1024] ws, 256 B reads, 8 blocks    none -> stagger     1.33x
helps_stagger_ws_1024B_1row        [3520, 4096] ws, 1024 B reads, 8 blocks   none -> stagger     1.18-1.19x
helps_stagger_ws_256B_2rows        [7040, 1024] ws, 256 B reads, 16 blocks   none -> stagger     1.20-1.21x
does_not_help_rows_ws_256B_1row    [3520, 1024] ws, 256 B reads, 8 blocks    none -> rows        0.99x
does_not_help_stagger_il_height    [3520, 512] il, 1024 B reads, 1 block     none -> stagger     0.99-1.00x
```

## Reading

- **`stagger` on the width-sharded source:** 1.31× / 1.21× at 256 B reads and 1.18× / 1.12× at 1024 B for 8 / 16
  blocks per core. Runtime reduction falls from 23.7% to 17.0% at 256 B reads, and from 15.4% to 11.0% at 1024 B.
- Total time saved increases (24 → 33 µs and 29 → 39 µs), but savings per unit of work decrease. The benefit is
  stronger for the shorter workloads tested; the 8-block speedups should not be extrapolated to workloads with many
  blocks per core. These two workload sizes do not establish the cause of the declining relative gain or whether
  the benefit eventually disappears.
- **`rows` on the interleaved source:** interleaved DRAM puts row `r` in bank `r % 8`. Width blocking (`32xW`, all
  110 cores read the same 32 rows at different width offsets) and height blocking (`Hx512`, core k reads rows
  `32·k ..`, and `32·k % 8 == 0`) both start every core on the same bank; `rows` starts core k at row `k % 32`.
  It was faster on every shape measured: 1.03–1.05× with one block per core, 1.01× with four. The time saved does
  not grow with the work (0.3–0.9 µs at one block, 0.6 µs at four), so the ratio shrinks as the run gets longer.
  These measurements do not establish why the saving stays flat.
- **Each rotation only fixes its own source.** `stagger` (block rotation) helps only the width-sharded source and
  `rows` (row rotation) only the interleaved one; the crossed variants are flat (0.99–1.00×), which confirms the
  two pile-ups are different.
