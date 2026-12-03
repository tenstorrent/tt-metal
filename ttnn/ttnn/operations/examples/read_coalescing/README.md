# Read coalescing

**Measured on:** BH p150b 11x10 = 110 Tensix cores (`bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz, 104 of the 110 Tensix cores used, 8 DRAM banks, [report.md](report.md); regimes: min–max of 3 runs) · WH B0 n150 (`bgd-lab-22-special-adamjanovic-for-reservation-180289`, 8×8 grid, 60 Tensix cores, 12 DRAM banks, [report_wh_n150.md](report_wh_n150.md); regimes: min–max of 3 runs)

**Difficulty:** T2. **Focus:** replace 32 small row reads with one wide read call
when the source bytes are physically contiguous. The example copies a bf16
ROW_MAJOR tensor from width-sharded DRAM to interleaved DRAM, preserving its
shape, layout, and values. Each input shard spans the full height and lives in
one DRAM bank.

The program has only a reader and writer, connected by one double-buffered
circular buffer. It compares two approaches to the same read bottleneck:
larger transactions through coalescing, and different core-to-bank assignments
through affinity. The four-way A/B measures them separately and together;
their benefits can overlap, compound, or interfere.

## Measured copy result

For bf16 **3328×512**, 128 B per shard row, on BH p150b with 104 active cores
(median of 5 trials × 10 launches):

| Baseline | Coalescing | Coalescing + affinity |
|---:|---:|---:|
| 88.545 µs | 27.288 µs | 22.720 µs |
| 1.00× | 3.24× | 3.90× |

On BH, coalescing is the primary win. Affinity adds **1.20×** here, but makes two longer
cases slower than coalescing alone. Measure both switches independently on your
shape. [report.md](report.md) lists all four arms across the complete sweep.

### WH B0 n150: bank affinity is the lever

WH B0 n150 runs 60 Tensix cores (5 per DRAM bank × 12 banks; the other 4 Tensix
cores of the 8×8 grid are unused), so the matching shape is bf16 **1920×768**:
128 B per shard row, twelve 1920×64 shards, 12 blocks (48 KiB) per Tensix core.
Median of 7 trials × 10 launches; all six shapes in [report_wh_n150.md](report_wh_n150.md).

| Baseline | Coalescing | Affinity | Coalescing + affinity |
|---:|---:|---:|---:|
| 69.142 µs | 62.588 µs | 47.601 µs | 42.754 µs |
| 1.00× | 1.11× | 1.45× | 1.62× |

**The verdict differs by board.** On BH the reader is issue-bound on small rows:
coalescing is the lever (128 B rows **3.24–3.67×**) and affinity is secondary.
On WH B0 n150 coalescing alone gains **1.10–1.21×** in the regimes (1.01× at
256 B rows, 1 block-row, in the sweep) and bank affinity is the lever
(**1.44–1.55×** on 128 B and 256 B rows); both together give **1.61–1.64×** on
128 B rows. Affinity added after coalescing pays on WH B0 n150
(**1.28–1.30×**, 128 B rows, 2 block-rows per Tensix core) where BH loses
(**0.90–0.91×**). Consistent with WH's cheaper small reads (32 B NoC flit, 32 B DRAM
alignment, and a 1000 MHz clock that makes the per-call issue cost a smaller
share); not isolated. Both switches together are the fastest arm in 5 of the 6
WH B0 n150 shapes (at 3840×1536, affinity alone is 1.46× vs both 1.44×).

## Independent compile-time switches

| Variant | `coalesce_reads` | `bank_affinity` |
|---|---|---|
| `none` | false | false |
| `coalesce` | true | false |
| `affinity` | false | true |
| `both` | true | true |

```python
from ttnn.operations.examples.read_coalescing import read_coalescing

# Width of each DRAM shard in elements, not tiles.
out = read_coalescing(x, shard_width=64, coalesce_reads=True)
out = read_coalescing(x, shard_width=64, coalesce_reads=True, bank_affinity=True)
```

## Concrete storage and work assignment

The headline **3328×512 bf16** input has eight **3328×64** width shards:

```text
DRAM bank 0: columns   0–63, all 3328 rows
DRAM bank 1: columns  64–127, all 3328 rows
...
DRAM bank 7: columns 448–511, all 3328 rows

Within each bank (no gaps):
[row 0: 128 B][row 1: 128 B][row 2: 128 B]...
                     32 rows = one contiguous 4 KiB block
```

The storage is identical for all four variants. With **104 active cores**:

| Assignment | Input work per core | Input bytes per core |
|---|---|---:|
| Affinity off | One 32-row band across all eight banks: 8 banks × 1 block | 32 KiB |
| Affinity on | Eight 32-row bands within one bank: 1 bank × 8 blocks; 13 cores per bank | 32 KiB |

Coalescing changes **each block** from 32 × 128 B read calls to one 4 KiB call.
Affinity changes **which bank successive blocks come from**. Neither requires
the other: a core can coalesce a block from bank 0, then one from bank 1; or it
can stay on bank 0 and issue every row separately. Thus both switches have a
meaningful independent A/B, with identical storage and total work. Their
measured benefits can overlap; this layout enables both but does not guarantee
that both help on every shape.

## Main lesson: coalesce contiguous reads

The reader's `constexpr bool coalesce_reads` combines all 32 consecutive shard
rows in a block into one wide `noc_async_read` call. With the switch off it
issues one call per row. The API splits transfers larger than the hardware
burst limit automatically; one API call does not imply one physical NoC packet.
Both arms reserve one block, issue the reads, barrier once, and publish it to
the writer. Coalescing changes neither barrier count nor buffer capacity.

This is legal because a block covers full shard rows with no alignment gaps,
and every read stays within one shard and one reserved CB slot. Interleaved
input is rejected: consecutive logical pages there are on different banks.
Supported shard widths are 32, 64, 128, 256, or 512 bf16 elements (64–1024 B
per row); H must be a positive multiple of 32.

The writer always sends 32 row slices into the row-major interleaved output.
It uses the same transfer sizes and counts in every arm. Each output byte has
exactly one owner. The copy's overall gain can be limited by this fixed write
stage even when the reader becomes faster.

## Alternative assignment to compare: bank affinity

Without affinity, cores receive contiguous ranges of the row-major
`(32-row block, bank)` work grid. With it, core `k` handles bank `k % banks`,
and cores assigned to that bank split its height. Reader and writer use the
same `constexpr bool bank_affinity` to choose a unit stride of one or `banks`;
the host supplies matching start/count arguments. The tensor's storage does
not change. Bank groups are interspersed across row-major core positions.

Unlike bank staggering, which changes when each core visits each bank,
affinity keeps each core with one source bank for the entire kernel.

### Opportunity: coalescing across blocks

Affinity can also enable larger coalesced reads by assigning a core consecutive
blocks within one bank. In the 3328×512 example above, without affinity a core
owns one 4 KiB block from each of eight banks. With affinity it owns eight
consecutive 4 KiB blocks in one bank: a contiguous 32 KiB source region that
could potentially be fetched with one read call. Staggering only reorders a
core's existing blocks, so it does not create this ownership opportunity.

This example does **not** coalesce across blocks: all four variants retain the
same 32-row block size and CB capacity, and coalescing combines only the reads
within each block. Exploiting the larger region would require enough reserved,
contiguous L1 space and a matching buffering and consumption schedule. Affinity
enables the opportunity through work ownership; physical source contiguity and
destination capacity are still required. A larger read call can still split
into multiple hardware bursts, and its performance benefit would need to be
measured separately.

## A/B controls

All four variants use the same active cores, CB capacity, bytes copied, output
layout, and NoC selection (reader NoC0, writer NoC1). The active core count is
rounded down to whole bank groups. Default performance shapes give exactly
equal work per core under both assignments. Ragged and short shapes are also
correctness-tested. With `G` groups of `B` banks and `R` row blocks, both splits
have the same maximum of `ceil(R / G)` blocks per core: the baseline divides
`R * B` blocks among `G * B` cores, while affinity divides `R` blocks among
`G` cores per bank.

The benchmark prints `affinity_ns / both_ns` to show what coalescing adds after
affinity, and `coalesce_ns / both_ns` to show what affinity adds after coalescing.
Values above 1 mean improvement. Do not multiply independent speedups.
See [report.md](report.md) (BH) and [report_wh_n150.md](report_wh_n150.md)
(WH B0 n150) for the measured copy results.

## When it helps / when it does not

`test_read_coalescing_regimes` defines each regime the same way on every board:
one width shard per DRAM bank, `(grid // banks) * banks` Tensix cores, and 1 or 2
block-rows (32-row blocks per bank) per Tensix core. So the shapes follow the board:
128 B rows are 3328×512 on BH and 1920×768 on WH B0 n150 at 1 block-row.
Speedup = baseline ns / lever ns.

| Regime (baseline → lever) | BH p150b 11×10 · 104 Tensix cores, 8 DRAM banks | WH B0 n150 · 60 Tensix cores, 12 DRAM banks |
|---|---:|---:|
| 128 B rows, 1 block-row: `none` → `coalesce` | **3.24–3.25×** | 1.10–1.11× |
| 128 B rows, 2 block-rows: `none` → `coalesce` | **3.65–3.67×** | 1.19× |
| 256 B rows, 1 / 2 block-rows: `none` → `coalesce` (sweep) | 2.05× / 2.19× | 1.01× / 1.18× |
| 1024 B rows, 1 block-row: `none` → `coalesce` | 1.11× (does not help) | **1.21× (helps)** |
| 128 B rows, 1 block-row: `none` → `affinity` | 1.46–1.47× | **1.44–1.46×** |
| 256 B rows, 1 block-row: `none` → `affinity` | 1.43–1.44× (sweep 1.48×) | **1.53–1.55×** |
| 128 B rows, 1 block-row: `none` → `both` | **3.90–3.91×** | **1.61–1.64×** |
| Affinity after coalescing, 128 B rows, 2 block-rows: `coalesce` → `both` | 0.90–0.91× (loses) | **1.28–1.30× (helps)** |

Two regimes flip verdict per board (`kind` is per architecture in the test):
1024 B-row coalescing and affinity added after coalescing. A measured gain
below ~1.12× is logged, not asserted (`perf_test_utils.regime_bound`). A board
whose Tensix-core count in use differs from the one its arch was measured on
(BH: 104 on the 11×10 grid; WH 8×7 → 48) runs the same per-core work at a DRAM
contention nobody measured, so there every regime is logged, not asserted.

```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_read_coalescing.py::test_read_coalescing_regimes
```

## Run

```bash
python -m ttnn.operations.examples.read_coalescing --trials 7 --launches 10
# H x W x shard_width; W must equal DRAM-bank-count * shard_width
python -m ttnn.operations.examples.read_coalescing --cases 3328x512x64 --report /tmp/coalescing.txt
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_read_coalescing.py
```

Each arm is checked bit-exact, then warmed up. Measurement order rotates between
trials; timings are reported, never asserted as performance thresholds.
`--kernel-iters` repeats the block walk inside a launch (default 1).

Timing uses raw profiler zones and the maximum within-timer-cluster span per
program. With a shared timer base this is the usual first-start to last-end
span. On boards with mismatched bases, it avoids subtracting unrelated clocks
but cannot recover the unknown relative start offset between clusters. The
report labels this limitation and counts affected programs.
