# Read coalescing — plain-copy measurements

Measured on `bh-50-special-adamjanovic-for-reservation-188663`: Blackhole p150b,
11×10 = 110 Tensix cores, eight DRAM banks, 1350 MHz. All arms use the same 104
cores (13 per bank with affinity enabled); the other six cores are unused.

The operation copies bf16 ROW_MAJOR width-sharded DRAM to ROW_MAJOR
interleaved DRAM. It has **two data-movement kernels and one double-buffered
CB, with no compute kernel**. The reader produces unchanged bytes; the writer
consumes them directly. CB capacity is 8/16/64 KiB per core for 128/256/1024 B
shard rows, identical across switches. Each arm copies the same bytes and
issues the same 32 output row writes per block. Coalescing changes 32 reader
calls into one wide call; hardware burst splitting remains the API's job.

Five trials × ten launches after three warmups per arm, rotating arm order
(`test_read_coalescing_device_perf`); medians below. Each arm is checked
bit-exact before timing. `kernel_iters=1`. Default shapes give equal block
counts per core under both assignments.

## Storage and equal-work control for the headline case

For **3328×512 bf16**, bank `b` stores columns `64*b` through `64*b+63`
for all 3328 rows, in row-major order. Each shard row is **128 B**; its 32
consecutive rows form a contiguous **4 KiB** block with no alignment gaps.

- **Affinity off:** each core copies one 32-row band from all eight banks
  (8 banks × 1 block × 4 KiB = **32 KiB/core**).
- **Affinity on:** 13 cores serve each bank; each core copies eight 32-row
  bands within that bank (1 bank × 8 blocks × 4 KiB = **32 KiB/core**).
- Independently, **coalescing off/on** issues 32 × 128 B calls or one 4 KiB
  call for each block. Both issue one read barrier per block.

No data is re-sharded between arms. Coalescing is a transfer-size choice;
affinity is an assignment across successive transfers. On this case the table
below shows both paying off: **88.545 → 27.288 µs** for coalescing, then
**27.288 → 22.720 µs** with affinity added. The affinity-only control is
**60.501 µs**. See the [README](README.md#concrete-storage-and-work-assignment)
for the storage diagram and the other shapes below for the limits of the gain.

## Timing qualification

The benchmark reads raw kernel zones, groups starts separated by more than
1e8 cycles into separate timer clusters, and takes the **maximum within-cluster
span** per program, so a board with mismatched core timer bases can still be
measured. Every core participates. The raw header supplies clock frequency. The
benchmark verifies the expected program count before averaging launches.

On this board no program had more than one timer base (`multi-base programs
observed=0` in the raw summary), so every number below is the ordinary
first-start to last-end kernel duration. Host setup and input creation are
excluded.

## Four-way result

Times in microseconds. Speedups are baseline / variant.

| H × W | Shard-row bytes | Baseline | Coalesce | Affinity | Both | Coalesce speedup | Combined speedup |
|---|---:|---:|---:|---:|---:|---:|---:|
| 3328 × 512 | 128 | 88.545 | 27.288 | 60.501 | 22.720 | 3.24× | 3.90× |
| 6656 × 512 | 128 | 172.837 | 47.226 | 125.981 | 52.753 | 3.66× | 3.28× |
| 3328 × 1024 | 256 | 99.890 | 48.697 | 67.393 | 41.009 | 2.05× | 2.44× |
| 6656 × 1024 | 256 | 189.341 | 86.275 | 139.525 | 91.253 | 2.19× | 2.07× |
| 3328 × 4096 | 1024 | 181.639 | 163.283 | 140.332 | 128.624 | 1.11× | 1.41× |
| 6656 × 4096 | 1024 | 343.808 | 295.317 | 279.190 | 258.045 | 1.16× | 1.33× |

Coalescing alone wins **1.11–3.66×**, strongest for the smallest original reads.
Affinity alone wins **1.23–1.48×**. Added after coalescing, affinity ranges from
**0.90× to 1.27×**: it helps four cases but loses on **6656×512** and
**6656×1024** (52.753 vs 47.226 µs, and 91.253 vs 86.275 µs). Both beat the
unoptimized baseline in every measured case, but **both is not always best**.
The switches stay independent and coalescing alone remains the default.

The output writes can limit the total copy even when read time improves.
These measurements do not isolate read versus write stage cost, so they do
not establish the cause of the affinity regressions. They also do not prove
one full-block call is the best transfer size for every workload.

## Regimes (`test_read_coalescing_regimes`, 7 alternated trials per arm, min–max of 3 runs)

```
regime                                   shape         baseline -> lever     speedup
coalesce_128B_rows                       3328 x 512    none -> coalesce      3.24-3.25x
coalesce_128B_rows_2blk                  6656 x 512    none -> coalesce      3.65-3.67x
affinity_128B_rows                       3328 x 512    none -> affinity      1.46-1.47x
both_128B_rows                           3328 x 512    none -> both          3.90-3.91x
affinity_256B_rows                       3328 x 1024   none -> affinity      1.43-1.44x
coalesce_1024B_rows                      3328 x 4096   none -> coalesce      1.11x
affinity_after_coalesce_128B_rows_2blk   6656 x 512    coalesce -> both      0.90-0.91x
```
`affinity_256B_rows` is 1.43–1.44× in the regimes test and 1.48× in the sweep above (same shape and arms; the
sweep rotates all four arms per trial, the regime alternates two).

## Reproduce

```bash
python -m ttnn.operations.examples.read_coalescing --trials 5 --launches 10
```

## Raw summary

```text
read_coalescing   box=bh-50-special-adamjanovic-for-reservation-188663  arch=BLACKHOLE  grid=11x10  dram_banks=8  N=5 trials x 10 launches (median)  kernel-iters=1
  timing = max within-timer-cluster kernel span; multi-base programs observed=0
  op = copy bf16, ROW_MAJOR DRAM (ws = width-sharded, one shard per bank) -> ROW_MAJOR interleaved DRAM; placement = row-major grid; blk = blocks per core

         shape src chunk read B nt_h  n_w cores blk  variant        ns  spread  vs none
   3328x512     ws    64    128  104    8   104   8  none        88545    0.5%    base
   3328x512     ws    64    128  104    8   104   8  coalesce     27288    0.7%  3.245x
   3328x512     ws    64    128  104    8   104   8  affinity     60501    0.6%  1.464x
   3328x512     ws    64    128  104    8   104   8  both        22720    0.6%  3.897x
    coalescing added to affinity: 2.663x
    affinity added to coalescing: 1.201x

   6656x512     ws    64    128  208    8   104  16  none       172837    1.6%    base
   6656x512     ws    64    128  208    8   104  16  coalesce     47226    0.5%  3.660x
   6656x512     ws    64    128  208    8   104  16  affinity    125981    0.8%  1.372x
   6656x512     ws    64    128  208    8   104  16  both        52753    1.5%  3.276x
    coalescing added to affinity: 2.388x
    affinity added to coalescing: 0.895x

   3328x1024    ws   128    256  104    8   104   8  none        99890    1.1%    base
   3328x1024    ws   128    256  104    8   104   8  coalesce     48697    0.3%  2.051x
   3328x1024    ws   128    256  104    8   104   8  affinity     67393    1.4%  1.482x
   3328x1024    ws   128    256  104    8   104   8  both        41009    0.6%  2.436x
    coalescing added to affinity: 1.643x
    affinity added to coalescing: 1.187x

   6656x1024    ws   128    256  208    8   104  16  none       189341    1.0%    base
   6656x1024    ws   128    256  208    8   104  16  coalesce     86275    0.1%  2.195x
   6656x1024    ws   128    256  208    8   104  16  affinity    139525    1.0%  1.357x
   6656x1024    ws   128    256  208    8   104  16  both        91253    2.8%  2.075x
    coalescing added to affinity: 1.529x
    affinity added to coalescing: 0.945x

   3328x4096    ws   512   1024  104    8   104   8  none       181639    1.3%    base
   3328x4096    ws   512   1024  104    8   104   8  coalesce    163283    0.5%  1.112x
   3328x4096    ws   512   1024  104    8   104   8  affinity    140332    1.5%  1.294x
   3328x4096    ws   512   1024  104    8   104   8  both       128624    0.5%  1.412x
    coalescing added to affinity: 1.091x
    affinity added to coalescing: 1.269x

   6656x4096    ws   512   1024  208    8   104  16  none       343808    0.8%    base
   6656x4096    ws   512   1024  208    8   104  16  coalesce    295317    0.6%  1.164x
   6656x4096    ws   512   1024  208    8   104  16  affinity    279190    0.4%  1.231x
   6656x4096    ws   512   1024  208    8   104  16  both       258045    0.3%  1.332x
    coalescing added to affinity: 1.082x
    affinity added to coalescing: 1.144x
```

## Validation

All **21 tests passed** on this board (20 exact-output/layout checks plus the
six-shape, four-arm performance sweep). The 20 correctness cases cover ragged
work splits, every supported shard width, and repeated in-kernel copies.
All **20 correctness cases also passed with watcher/NoC sanitization** on this
board (`--dev`). Profiling was disabled for the sanitizer run to avoid the known
profiler-plus-watcher firmware size limit.

```bash
TT_METAL_DEVICE_PROFILER=0 scripts/run_safe_pytest.sh --dev --no-precompile \
  tests/ttnn/unit_tests/operations/examples/test_read_coalescing.py -k correctness
```
