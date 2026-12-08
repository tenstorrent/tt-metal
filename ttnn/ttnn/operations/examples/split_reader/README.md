# split_reader

**Measured on:** WH B0 n150 (`bgd-lab-08-special-astancov-for-reservation-44672`: sweep; regimes on another WH B0 n150) · BH p150b 11x10 = 110 Tensix cores (`bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz)

![One consumer core gathers an L1 tensor sharded across a source row and writes the identical tensor to DRAM.](split_reader.svg)

**Trick:** when a *single* data-movement RISC-V is the bottleneck because it is saturated **issuing**
NoC read transactions, split those independent reads between NCRISC and BRISC so the issue work runs
in parallel. In this example the existing BRISC writer also reads half of each block before writing
the unchanged tensor to DRAM.

Consider this pattern once you have measured that one reader RISC-V is issue-bound — it is on the
critical path and its time goes to issuing NoC commands — the reads partition without changing data
dependencies or order, and the other data-movement RISC-V has spare capacity. It is *not* a general
"make reads faster" trick: it does nothing unless a data-movement RISC-V is itself the bottleneck,
so confirm you are RISC-V-issue-bound first. Small transactions, row-sharded L1 input, and the
copy-only workload are just what make that bottleneck easy to create and isolate here.

**Op:** `row_gather_copy(input, split_reader=False|True, num_cores=N, block_tiles=B,
transaction_bytes=T)` — one consumer core gathers a tensor height-sharded across an L1 source row
and copies it to DRAM with the same shape, values, and tile order.

## Data path

Sources are logical cores `(0,0)..(N-1,0)` and the only consumer is `(0,1)`. With the default
`block_tiles=8`, every streaming block is handled as follows:

```text
row-sharded L1 block: [t0 t1 t2 t3 | t4 t5 t6 t7]

split off:
  NCRISC reads t0..t7 -> CB0/CB1
  BRISC writes        -> DRAM [t0 t1 t2 t3 t4 t5 t6 t7]

split on:
  NCRISC reads t0..t3 -> CB0
  BRISC  reads t4..t7 -> CB1
  BRISC writes        -> DRAM [t0 t1 t2 t3 t4 t5 t6 t7]
```

The blocks only bound buffering and assign read work. They do not transform the output. There is
no shuffle, interleave, accumulation, or Tensix compute kernel.

## RISC-V bottleneck signal

`transaction_bytes` is the knob this example uses to *manufacture* a RISC-V-issue bottleneck — it is
not the point of the optimization. It controls how many NoC reads reconstruct each 2 KiB tile, and
must be a multiple of 16 and divide 2,048. At the default 64 B, 8 source cores with 8 tiles each
issue:

```text
64 gathered tiles * 32 transactions/tile = 2,048 NoC reads/launch
```

The transferred bytes never change. Smaller transactions increase the number of NoC commands that
NCRISC must issue. The primary signal is therefore the NCRISC kernel lifetime: it grows as the read
count grows even though the payload is fixed. Once that RISC-V becomes the bottleneck, split mode
lets BRISC issue half of those reads concurrently. Larger transactions remove most of that RISC-V
issue work, so the fixed writer and data-transfer work dominate and the split-reader gain shrinks.
Both modes read the same tensor and perform the same original-order DRAM writes.

## Measured result

Wormhole B0 (`bgd-lab-08`; BH p150b sweep in [`report.md`](report.md)), 8 source cores, 8 tiles/source, 8 tiles/block, 5 warmup + 20 timed launches per point:

```text
 transaction  NoC reads   off NCRISC   on NCRISC   on BRISC  off device  on device   speedup
       32 B       4096     146303.2     74854.8    84739.8    147427.2    84767.1     1.74x
       64 B       2048      82415.9     43319.5    50895.2     83488.8    50925.7     1.64x
      128 B       1024      50434.9     29264.6    34809.9     51507.7    34837.6     1.48x
      256 B        512      34802.6     21928.8    26396.8     35836.3    26434.4     1.36x
      512 B        256      27276.9     18553.7    22523.0     28317.8    22563.5     1.26x
     1024 B        128      24350.0     17314.9    21121.6     25385.4    21163.8     1.20x
     2048 B         64      24051.2     17008.3    20740.8     25085.1    20787.0     1.21x
```

All times are ns/op. `off NCRISC` is the direct signal for the single-RISC read bottleneck: it
rises from 24.1 us to 146.3 us as the read count for the same 128 KiB payload grows from 64 to 4,096.
At 4,096 reads, split mode distributes that work across NCRISC and BRISC and reduces device time
from 147.4 us to 84.8 us. Per-RISC profiler values are kernel lifetimes, so they include NoC
barriers and CB waits rather than representing instruction-level utilization.

See [`report.md`](report.md) for the measurement stamp.

## When it helps / when it does not
**Rule:** split the reads between NCRISC and BRISC when one data-movement RISC-V is **issue-bound** — its kernel
lifetime grows with the NoC read count at fixed bytes (≤ 256 B per read here). The gain shrinks but **never goes
flat** in this example on either board: with ≥ 1 KiB per read it is ~1.3–1.4× on WH B0 n150 and ~1.6× on BH p150b.
8 source Tensix cores × 8 tiles (64 tiles = 128 KiB bf16), height-sharded L1 source, 8-tile blocks; only the NoC
read size changes. Baseline = `split_reader=False`; lever = `split_reader=True`.

| Regime (same definition on every board) | WH B0 n150 · 8×8 = 64 Tensix cores | BH p150b · 11×10 = 110 Tensix cores |
|---|---|---|
| **Helps:** NCRISC issue-bound — 32 B per NoC read, 4,096 reads/launch | 147 274 → 79 968 ns **1.84×** | 111 998 → 58 758 ns **1.91×** |
| Sweep: 64 B per read, 2,048 reads | 83 489 → 50 926 ns **1.64×** † | 64 442 → 34 750 ns **1.85×** |
| Sweep: 128 B per read, 1,024 reads | **1.48×** † | 40 671 → 22 879 ns **1.78×** |
| Sweep: 256 B per read, 512 reads | **1.50×** | 28 821 → 16 961 ns **1.70×** |
| Sweep: 512 B per read, 256 reads | **1.26×** † | 23 236 → 14 157 ns **1.64×** |
| Sweep: 1,024 B per read, 128 reads | **1.36×** | 20 604 → 12 838 ns **1.60×** |
| **Gain shrinks (no flat regime reachable):** 2,048 B per NoC read, 64 reads/launch | 25 041 → 18 182 ns **1.38×** | 19 415 → 11 997 ns **1.62×** |
| Issue-bound signal: baseline NCRISC lifetime, 32 B → 2,048 B per read | 146.3 → 24.1 µs (6.1×) | 111.5 → 18.9 µs (5.9×) |
| **Boundary** | issue-bound component gone from ~1 KiB per read; floor ~1.3–1.4× | same transition; floor ~1.6× |

† from the `bgd-lab-08` sweep on another WH B0 box (that box measured 1.20× at 1–2 KiB where the regimes board
measures 1.36–1.38×); other WH cells are from the regimes pass.

**Why the boards differ:** only the floor. At 2,048 B per read the baseline NCRISC lifetime is 18.9 µs on BH p150b
vs 24.1 µs on WH B0 n150, while the split's critical RISC-V (BRISC: half the reads + all DRAM writes) finishes in
12.0 µs vs 18.1 µs — BRISC's writer share costs relatively less on BH p150b, so more of the doubled reads-in-flight
gain survives (1.62× vs 1.38×). The issue-bound part of the curve has the same shape on both boards.

- **Helps:** at 32 B the baseline NCRISC lifetime is ~the whole device time and ~6× its 2,048 B value for the same
  bytes — it is spending its time issuing commands, so giving half the reads to BRISC nearly halves it (WH B0
  n150 on: NCRISC 73.7 µs, BRISC 79.9 µs; BH p150b on: NCRISC 55.8 µs, BRISC 58.7 µs).
- **Gain shrinks:** from ≥ 1 KiB per read the baseline NCRISC lifetime is flat in read size, so NCRISC is no
  longer issue-bound; what is left comes from the reader's `noc_async_read_barrier()` after every tile — one tile
  in flight per RISC-V, so a second issuing RISC-V doubles the tiles in flight — and BRISC becomes the critical
  RISC-V (on: BRISC ≈ device time on both boards). Batching reads before the barrier on one RISC-V (see
  `double_buffer`) addresses that latency case without splitting.
- **Limitation / correction:** no configuration reachable through `row_gather_copy`'s arguments is flat
  (≤ 1.05×) on WH B0 n150. Swept: 2–8 source Tensix cores, 1–32 tiles per source, 4/8/32-tile blocks, 16–2,048 B
  per read — the lowest gain seen was **1.29×** (8 × 8 tiles, 4-tile blocks, 2,048 B). BH p150b's lowest in its
  sweep is 1.60× (1,024 B).

*How measured:* `test_split_reader_regimes`, `DEVICE KERNEL DURATION [ns]` (plus per-RISC-V kernel lifetimes),
median of 12 trials per variant (a trial = mean of 5 launches), baseline/lever interleaved.
- **WH B0 n150:** regimes; sweep cells from the same session's
  `test_split_reader_device_perf` search (mean of 20 launches) or, marked †, the `bgd-lab-08` sweep ([`report.md`](report.md)).
- **BH p150b 11x10 = 110 Tensix cores:** the same regimes test (3 runs: ns = median of the per-run medians, speedup
  1.91× and 1.62× in every run); sweep from `test_split_reader_device_perf` with
  `SR_TRANSACTION_BYTES_LIST=32,64,128,256,512,1024,2048` (mean of 20 launches). The op uses 9 Tensix cores, so the
  grid size does not enter. `bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz.

Reproduce: `scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_split_reader.py::test_split_reader_regimes`
(same regimes on any board; needs 8 Tensix-core columns and 2 rows). Each regime carries
the speedup measured per architecture; the bound is derived from the number measured on the attached
architecture by `perf_test_utils.regime_bound` (helps: at least the lower of half the measured gain and the
measured number less a 10% noise margin; does not help: at most the measured high plus the margin), a missed
bound is re-measured once, an architecture with no measured number only logs, and `measure` regimes only log.

## Run it

```bash
python -m ttnn.operations.examples.split_reader \
  --cores 8 --tiles-per-core 8 --block-tiles 8 \
  --transaction-bytes 32 64 128 256 512 1024 2048 --iters 20
```

Pass one transaction size for a single comparison or several for a sweep. `--block-tiles` must be
even, at least four, and divide the total gathered tile count.

```bash
scripts/run_safe_pytest.sh --run-all \
  tests/ttnn/unit_tests/operations/examples/test_split_reader.py::test_split_reader_correctness

scripts/run_safe_pytest.sh --run-all \
  tests/ttnn/unit_tests/operations/examples/test_split_reader.py::test_split_reader_device_perf
```
