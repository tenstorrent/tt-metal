# noc_placement — placement × NoC × operation

**Measured on:** WH B0 n150 (device_perf matrix: `bgd-lab-t3002-special-dnijemcevic-for-reservation-33181`; regimes) · BH p150b 11x10 = 110 Tensix cores (`bh-50-special-adamjanovic-for-reservation-188663`, CHIP_FREQ 1350 MHz: device_perf matrix, regimes (min–max of 3 runs), write-split and `swap_columns` sweeps) · WH B0 n150 full-grid, write-split and `swap_columns` regimes (`bgd-lab-22-special-adamjanovic-for-reservation-180289`, 8×8 = 64 Tensix cores, min–max of 4 runs)

Two kernel-level decisions govern how interleaved DRAM traffic contends on the Network-on-Chip,
and this example lets you switch and measure both:

1. **Where you place the line of cores** — spreading it across the DRAM-facing axis (a **row** or
   **diagonal**) beats stacking it on one axis (a **column**): same kernel, same work, ~2.2–2.9× less time on both WH B0 n150 and BH p150b.
   A column line is exactly what `split_work_to_cores(..., row_wise=False)` (the default) hands you.
2. **Which NoC a stream uses** — **reads want NoC0, writes want NoC1** (the tt-metal default) for the
   spread placements you actually use. It is not that NoC0 is intrinsically faster: NoC0's routing
   *disperses* column-localized DRAM traffic while NoC1's *concentrates* it (mirror-image for writes).
3. **Splitting one stream across both NoCs** (`write_split=k`: every k-th output page written on the read
   NoC) — mostly **does not pay**. On a full-grid DRAM→DRAM copy, already at the DRAM ceiling on BH p150b,
   it is flat to a small loss (1/4: 1.01–1.02×, 1/2: 0.96–0.98×); it lifts a full-grid copy only while the
   DRAM write stream sits *below* the ceiling (L1→DRAM, 1/4: 1.10×); wherever the NoC, not DRAM, is the bound
   (a few Tensix cores, L1 destinations) it **loses** 3–39%, because the usual pairing already gives each NoC
   one stream. On WH B0 n150 it **loses on
   every full-grid copy measured** (0.66–0.89×; a row of 8 Tensix cores 0.47×).
4. **Swapping the pairing on the DRAM-adjacent columns only** (`swap_columns=N`: the Tensix cores in the N worker
   columns nearest DRAM read on NoC1 / write on NoC0, the rest keep reads NoC0 / writes NoC1) — the measured
   exception to rule 2. With 3 columns swapped it gains **1.06–1.11×** on BH p150b where the usual pairing is below the
   DRAM ceiling (a short full-grid stream, deep issue, DRAM→L1); it is **flat** (0.99–1.02×) on longer full-grid streams
   at the ceiling, when latency-bound, and on a 65-Tensix-core partial grid. Swap 3–4 columns; at 6 it loses
   (0.93–0.97× on the bandwidth-bound copies), all of them loses 0.61–0.77× (BH p150b).
   On WH B0 n150 `swap_columns=3` **loses on every full-grid copy measured** (0.82–0.87×), so there keep reads
   NoC0 / writes NoC1 on every Tensix core. Reads NoC1 → NoC0 on the whole grid gains 1.93–1.94× on WH B0 n150
   (BH p150b 1.35×).

**Op:** `noc_placement(t, *, op, noc, placement, num_cores=N, block=B, kernel_iters=K, memory_config=None, write_split=0, noc_mode=None, swap_columns=0, swap_anchor="first")` — interleaved DRAM
data movement over a line of `N` cores. The kernels are byte-identical across placements; only the
physical cores and the chosen NoC(s) move, so any measured difference is pure NoC routing.

## The switch space (cases are switchable)
```python
from ttnn.operations.examples.noc_placement import noc_placement, OPS, NOCS, PLACEMENTS
# OPS=("read","write","copy")  NOCS=("noc0","noc1")  PLACEMENTS=("column","row","diagonal")

noc_placement(t, op="read",  noc="noc0", placement="row")       # DRAM->L1 read bench on NoC0
noc_placement(t, op="write", noc="noc1", placement="diagonal")  # L1->DRAM write bench on NoC1
noc_placement(t, op="copy",  noc="noc0", placement="column")    # identity copy: reads NoC0, writes NoC1
noc_placement(t, op="copy",  noc="noc0", placement="grid", write_split=4)  # whole grid; every 4th page's write on NoC0
noc_placement(t, op="copy",  noc="noc0", placement="grid", noc_mode="dynamic")  # the control: dynamic mode, no split
noc_placement(t, op="copy",  noc="noc0", placement="grid", swap_columns=3)  # 3 DRAM-nearest columns: reads NoC1 / writes NoC0
```
- `op="read"` / `op="write"` isolate a **single stream** (one kernel, a fixed L1 scratch, no CB handshake
  and no partner kernel) so the NoC-for-reads vs NoC-for-writes question is answered without cross-contention.
- `op="copy"` is the realistic identity DRAM→DRAM copy: reads on `noc`, writes on the **other** NoC
  (so the two streams never share links). `noc="noc0"` = the canonical reader-NoC0 / writer-NoC1 pairing.
- Reads are issued in **blocks** (`block` pages per NoC barrier) so many transactions are in flight — this
  makes the movement **bandwidth-bound**, which is what exposes link *contention* (at `block=1` it is
  latency-bound and the effect nearly vanishes). `kernel_iters` repeats the range for steady-state throughput.
- `placement="grid"` = the first `num_cores` Tensix cores of the worker grid, row-major (default: all of them);
  `memory_config=ttnn.L1_MEMORY_CONFIG` puts the copy's output in Tensix-core L1 (an L1 input works too).
- `write_split=k` (copy only): every k-th output page is written on the **read** NoC instead of the write NoC —
  1/k of the write stream moves (k=1: all writes share the read NoC). Reads never change. One RISC-V issuing on
  both NoCs needs `NOC_MODE::DM_DYNAMIC_NOC` (both copy kernels switch; a Tensix core's DM kernels must share one
  mode), and the per-block barrier covers both NoCs. `noc_mode="dynamic"` with `write_split=0` is the control that
  isolates what the mode alone costs. At `write_split=0` the split code compiles out (`if constexpr`).
- `swap_columns=N` (copy only): the Tensix cores in the N logical worker columns nearest DRAM get the reversed
  pairing (reads on the other NoC, writes on `noc`); `"all"` = every column. The columns come from the device, not
  from constants: `dram_adjacent_columns(device, anchor)` takes the logical worker core the device names as closest to
  each DRAM bank (`ttnn.device.get_optimal_dram_bank_to_logical_worker_assignment`) and ranks columns by distance from
  the column next to bank 0 (`swap_anchor="first"`) or from the nearest such column (`"every"`). The two core groups
  run the same kernel sources with a different NoC config, in `NOC_MODE::DM_DEDICATED_NOC`.

## 1. Best placement (op="copy")
Wormhole B0, `shape=(1024,2048)` = 2048 tiles, 8 cores, `block=16` (see `report.md` for the stamp):

```
    placement          ns/op   vs column
    column          959160.9  (baseline)
    row             330068.6  -> 2.91x
    diagonal        327144.2  -> 2.93x
```
row/diagonal are ~2.2–2.8× faster than column, and the gap **grows with core count** — the contention
signature: a column line saturates its shared NoC links and stops scaling. **Row ≈ diagonal** on WH B0 n150
and on BH p150b too (BH p150b, same copy: column 383 436 → row 164 966 ns 2.32×, diagonal 165 927 ns 2.31×) — the
diagonal's edge over the row once expected on Blackhole's asymmetric grid does not show on BH p150b at 8 Tensix cores.
`split_work_to_cores(..., row_wise=True)` spreads across the DRAM-facing axis instead of the column trap.

## 2. Which NoC for reads vs writes (op="read"/"write")
DRAM is **column-localized** — on Wormhole DRAM lives only in NoC columns 0 and 5. The two NoCs route
[dimension-ordered on a torus](../../../../../METALIUM_GUIDE.md): **NoC0 = east→south**, **NoC1 = north→west**.

- **NoC0 (reads):** traffic fans east across columns first and only turns south at the reader's *own*
  column → spread the readers across columns and no link is shared.
- **NoC1 (writes):** the mirror — traffic climbs the *DRAM* column first (concentrating on cols 0/5), then
  runs along the consumer's row.

Measured 12-cell matrix (device ns/op; see `report.md` for the stamped block, `noc_placement_matrix.html`
for the per-cell NoC link-demand heatmaps):

```
    op     placement     noc0 ns    noc1 ns   faster
    read   row            ~202k      ~969k     NoC0 4.8x
    read   diagonal       ~204k      ~503k     NoC0 2.5x
    read   column         ~789k      ~514k     NoC1 1.5x   (column = the trap; never use it)
    write  row           ~1044k      ~244k     NoC1 4.3x
    write  diagonal       ~628k      ~246k     NoC1 2.5x
    write  column         ~626k      ~921k     NoC0 1.5x
```
- **Mirror symmetry:** `read·NoC0 ≈ write·NoC1` and `read·NoC1 ≈ write·NoC0` — each pair is the same
  physical links traversed in opposite directions (writes run a touch slower from store overhead).
- **The default pairing wins:** reads→NoC0 + writes→NoC1 gives the two fast cells for row/diagonal and
  keeps the two streams on separate physical networks. (`ReaderConfigDescriptor`/`WriterConfigDescriptor`
  default to exactly this.)
- The column exception (where the reverse NoC wins) is a property of the pathological column placement —
  not a reason to swap the default.
- **BH p150b** (DRAM in NoC columns 0 and 9; 8 Tensix cores, same shape, `block=16`, `kernel_iters=8`): the same
  winner in every row — read row NoC0 107k vs NoC1 351k ns (3.3×), read diagonal 106k vs 152k (1.4×), read column
  NoC1 153k vs NoC0 292k (1.9×); write row NoC1 104k vs NoC0 392k (3.8×), write diagonal 110k vs 194k (1.8×), write
  column NoC0 195k vs NoC1 372k (1.9×). Stamped block in [`report.md`](report.md).

## 3. Split one stream's writes across both NoCs (`write_split`)
Identity copy, reads NoC0 / writes NoC1 as the baseline (`NOC_MODE` dedicated). `dynamic` = same pairing in
`NOC_MODE::DM_DYNAMIC_NOC`, no split (the control); `1/4`, `1/2`, `all` = that fraction of the output pages written
on NoC0 instead of NoC1 (dynamic mode); `swapped` = reads NoC1 / writes NoC0 (dedicated). BH p150b
(`bh-50-special-adamjanovic-for-reservation-188663`, 11×10 = 110 Tensix cores, CHIP_FREQ 1350 MHz), `block=16`
unless stated, median of 5 rotated trials × 3 launches, `test_noc_placement_write_split_perf`. GB/s = (read +
write bytes) / device kernel duration. Speedup = baseline / variant (> 1 = faster).

| Copy (2 KB bf16 tile pages) | Tensix cores | baseline ns (GB/s) | dynamic | 1/4 | 1/2 | all | swapped |
|---|---:|---:|---:|---:|---:|---:|---:|
| DRAM→DRAM 32 MB, 148 tiles/core | 110 | 149 793 (448) | 0.99× | 1.01× (451) | 0.96× (432) | 0.67× | 0.74× |
| DRAM→DRAM 64 MB, 297 tiles/core | 110 | 298 038 (450) | 1.00× | 1.01× (453) | 0.98× (440) | 0.68× | 0.76× |
| DRAM→DRAM 128 MB, 595 tiles/core | 110 | 596 617 (450) | 1.00× | 1.02× (458) | 0.98× (441) | 0.68× | 0.76× |
| DRAM→DRAM 32 MB, 256 tiles/core | 64 | 155 010 (433) | 1.00× | 1.01× (438) | 0.98× (425) | 0.67× | 0.72× |
| L1→DRAM 16 MB (only the writes touch DRAM) | 110 | 61 493 (546) | 1.01× | **1.10×** (601) | 0.95× | 0.57× | 0.60× |
| DRAM→L1 16 MB (writes land in L1) | 110 | 41 588 (807) | 0.99× | 0.92× | 0.86× | 0.76× | 0.61× |
| L1→L1 16 MB (no DRAM) | 110 | 39 504 (849) | 1.12× | 0.84× | 0.77× | 0.69× | 1.08× |
| DRAM→DRAM 4 MB, row, `kernel_iters=2` | 8 | 43 728 (384) | 0.98× | 0.97× | 0.65× | 0.40× | 0.42× |
| DRAM→DRAM 4 MB, row, `kernel_iters=2` | 2 | 107 449 (156) | 0.88× | 0.79× | 0.77× | 0.69× | 0.74× |
| DRAM→DRAM 4 MB, `kernel_iters=2` | 1 | 211 877 (79) | 0.87× | 0.78× | 0.76× | 0.78× | 0.98× |
| same, `block=64` | 1 | 136 195 (123) | 0.73× | 0.63× | 0.61× | 0.70× | 1.00× |

The L1→L1 baseline is noisy (37.7–40.8 µs over the 5 trials), so its `dynamic` and `swapped` gains are not
read as real.

- **At the DRAM ceiling it is flat or a small loss.** Every full-grid DRAM→DRAM footprint already runs at
  ~450 GB/s unsplit on 110 Tensix cores (433 GB/s on 64), and no split takes it past ~458 GB/s: a quarter of the
  writes on NoC0 is 1.01–1.02×, a half 0.96–0.98×. Moving writes to the other NoC cannot add DRAM bandwidth.
- **Below the ceiling it lifts the copy.** The one DRAM write stream measured below the ceiling is the write-only
  L1→DRAM copy, which writes DRAM at only 273 GB/s on NoC1; a quarter on NoC0 lifts it to 301 GB/s (1.10×), a half
  overshoots (0.95×). Consistent with the NoC1 write path into the DRAM endpoints, not DRAM, limiting that case;
  not isolated.
- **Where the NoC is the bound it loses.** The usual pairing already spreads the copy as one stream per NoC; moving
  writes onto NoC0 piles them on the read stream (L1 destinations 0.77–0.92×, an 8-core row 0.65× at 1/2).
- **On 1–2 Tensix cores `NOC_MODE::DM_DYNAMIC_NOC` itself costs 12–27%** (`dynamic` column), before any split: the
  copy is RISC-V issue/latency-bound there, and dynamic mode's per-transaction bookkeeping is on that path. On
  ≥ 8 Tensix cores the mode is close to free (0.98–1.01×, the noisy L1→L1 case aside).
- **Swapping the pairing** (reads NoC1, writes NoC0) costs 0.74× on the full grid at 32 MB (0.76× at
  64–128 MB), 0.42× on an 8-core row, 0.60–0.61× when one side of a DRAM copy is L1, and 0.98–1.00× on one Tensix core.
- **WH B0 n150 (regimes only, 64 Tensix cores):** the split loses everywhere measured — 1/4 on the 16 MB
  L1→DRAM copy 0.87–0.89× (BH p150b 1.10–1.11×), 1/2 on the 32 MB DRAM→DRAM copy 0.66×, 1/2 on DRAM→L1
  0.72–0.73×, 1/2 on a row of 8 Tensix cores 0.47×. See *When it helps* below.

## 4. Swap the pairing on the DRAM-adjacent columns only (`swap_columns`)
Identity copy over the whole worker grid unless stated, interleaved DRAM in and out, `kernel_iters=1`. Baseline =
every Tensix core reads on NoC0 / writes on NoC1. On this BH p150b (11×10 = 110 Tensix cores) the device names
logical columns 0 and 6 as nearest DRAM, so `f3` = columns 0, 1, 2 (the three westmost) and `e4` = columns 0, 1, 5, 6.
Median of 5 rotated trials × 3 launches (`test_noc_placement_swap_columns_perf`); size = read + write bytes;
speedup = baseline / variant.

| Copy | pages per barrier | baseline ns (GB/s) | f1 | f2 | **f3** | f4 | f6 | e4 | all |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 8 MB, 18 tiles/core | 16 | 20 200 (415) | 1.04× | 1.06× | **1.09×** | 1.05× | 0.96× | 1.05× | 0.61× |
| 34 MB, 74 tiles/core | 1 | 83 187 (403) | 0.99× | 0.99× | **1.01×** | 1.06× | 1.01× | 1.04× | 0.77× |
| 34 MB | 16 | 76 270 (440) | 1.01× | 1.00× | **1.02×** | 1.03× | 0.94× | 1.04× | 0.72× |
| 67 MB, 148 tiles/core | 16 | 149 863 (448) | 1.00× | 0.99× | **1.00×** | 1.01× | 0.94× | 1.01× | 0.74× |
| 176 MB, 390 tiles/core | 4 | 397 124 (444) | 1.00× | 1.00× | **0.99×** | 1.00× | 0.97× | 1.02× | 0.76× |
| 176 MB | 16 | 391 618 (450) | 1.00× | 1.00× | **1.00×** | 1.01× | 0.94× | 1.01× | 0.76× |
| 176 MB | 32 | 392 091 (449) | 1.00× | 0.99× | **1.00×** | 1.01× | 0.94× | 1.01× | 0.77× |
| 65 Tensix cores, 67 MB | 16 | 153 435 (437) | 0.99× | 0.99× | **1.01×** | 1.03× | 0.93× | 1.03× | 0.72× |
| DRAM→L1 34 MB | 16 | 41 504 (809) | 1.05× | 1.08× | **1.11×** | 1.04× | 0.94× | 1.10× | 0.61× |

All cells (incl. `e2`/`e3`/`e6`) are in [`report.md`](report.md). The 34 MB copy at 64 pages per barrier is measured
only by the regimes test: 77 834 → 73 340 ns, **1.06×** with `f3`.

- **It helps where the usual pairing sits below the DRAM ceiling and the copy is bandwidth-bound:** a short full-grid
  stream (8 MB: 1.09×, regime 1.08×), deep issue (34 MB at 64 pages per barrier: 1.06×), and the NoC-bound DRAM→L1
  copy (1.10–1.11×). It lifts those copies to ~450 GB/s (DRAM→L1: ~895 GB/s), not past the ceiling.
- **It does not help** on longer full-grid streams already at the ceiling (34 MB at 16 pages per barrier 1.02×,
  67–176 MB 0.99–1.00× with `f3`), when latency-bound (1 page per barrier: 1.01×), or on the 65-Tensix-core partial
  grid (1.01×; on the 11×10 grid that is five full rows of 11 plus 10 Tensix cores of a sixth row). Pages per
  barrier matter: the 34 MB copy goes 1.01× → 1.02× → 1.06× at 1 → 16 → 64.
- **How many columns:** 3 from one DRAM column (`f3`, or `e3` = 0, 1, 6) is best on the short and NoC-bound copies;
  4 (`f4` / `e4`) is best everywhere else, but only 1.01–1.06× there. At 6 columns (55% of the grid) it loses on
  every bandwidth-bound copy (0.93–0.97×); swapping every column is the full reversed pairing and loses
  (0.61–0.77×). The rule "reads NoC0 / writes NoC1" still holds for most of the grid.
- **Mechanism: not isolated.** Consistent with the cores next to DRAM finishing last under the usual pairing on short
  streams, but the 65-Tensix-core partial grid, which also finishes unevenly, gains nothing here. Per-column times
  were not measured.
- **WH B0 n150 (regimes only, 64 Tensix cores): `swap_columns=3` loses on every full-grid copy** — 8 MB 0.86×,
  34 MB at 64 pages per barrier 0.82–0.83×, 176 MB 0.86×, 34 MB at 1 page per barrier 0.87×. The 65-Tensix-core
  regime does not fit the 8×8 grid. Per-column times were not measured on WH B0 n150 either.

## When it helps / when it does not
**Rule:** both levers pay once the line of Tensix cores is **bandwidth-bound** — on WH B0 n150 from ≳16 outstanding
2 KB reads (Tensix cores × `block`); at ≤ 8 they are within ~10%. Same verdicts on BH p150b, with smaller gains
(2.2–2.4× vs 2.9–3.3×). For a single Tensix core the NoC choice does not help on either board — WH B0 n150 even
loses 6% with the canonical pairing, BH p150b is flat. Identity copy (`op="copy"`), `shape=(1024, 2048)` = 2048
bf16 tiles (2 KB pages), interleaved DRAM (`TensorMemoryLayout::INTERLEAVED`); line length capped at 8 Tensix
cores so a diagonal fits. "Outstanding reads" = Tensix cores × `block` (2 KB pages in flight per barrier per
Tensix core).

| Regime (same definition on every board) | WH B0 n150 · 8×8 = 64 Tensix cores | BH p150b · 11×10 = 110 Tensix cores |
|---|---|---|
| **Placement helps:** column → row, 8 Tensix cores, `block=16` (128 outstanding reads) | 246 765 → 84 917 ns **2.91×** | 97 734 → 43 801 ns **2.22–2.23×** |
| **Placement does not help:** column → row, 2 Tensix cores, `block=1` (2 outstanding reads, latency-bound) | 1 106 889 → 1 077 065 ns **1.03×** | 852 423 → 829 269 ns **1.03×** |
| **NoC helps:** reads NoC1 → NoC0 (writes on the other NoC), row of 8 Tensix cores, `block=16` | 278 002 → 85 066 ns **3.27×** | 104 728 → 43 922 ns **2.38–2.39×** |
| **NoC does not help:** reads NoC1 → NoC0, 1 Tensix core at (0,0), `block=16` | 404 600 → 429 238 ns **0.94× (loses)** | 216 691 → 211 978 ns **1.02× — flat on BH, no loss** |
| Copy column → row, 8 Tensix cores, `block=16`, `kernel_iters=8` (device_perf) | 959 161 → 330 069 ns **2.91×** (diagonal 2.93×) | 383 436 → 164 966 ns **2.32×** (diagonal 2.31×) |
| Sweep: column → row, 4 Tensix cores × `block=1` (4 outstanding) | **1.04×** | not measured |
| Sweep: column → row, 8 Tensix cores × `block=1` (8 outstanding) | **1.09×** | not measured |
| Sweep: column → row, 8 Tensix cores × `block=2` (16 outstanding) | **1.40×** | not measured |
| Sweep: column → row, 2 Tensix cores × `block=16` (32 outstanding) | **1.31×** | not measured |
| Sweep: column → row, 4 Tensix cores × `block=16` (64 outstanding) | **2.20×** | not measured |
| **Boundary** | ≳16 outstanding 2 KB reads | between 2 (flat) and 128 (helps) outstanding reads; not swept |
| **NoC helps (full grid):** reads NoC1 → NoC0, whole grid (WH 64 / BH 110 Tensix cores), 32 MB DRAM→DRAM, `kernel_iters=1` | **1.93–1.94×** | 202 160 → 150 103 ns **1.35×** |
| **Write split helps on BH, loses on WH:** 1/4 of writes on NoC0, whole grid, 16 MB L1→DRAM (BH: DRAM write stream below the ceiling) | **0.87–0.89× (loses)** | 61 286 → 55 682 ns **1.10–1.11×** |
| **Write split does not help:** 1/2 of writes on NoC0, whole grid, 32 MB DRAM→DRAM (BH: at the DRAM ceiling, 448 GB/s) | **0.66× (loses)** | 150 124 → 155 747 ns **0.96× (loses)** |
| **Write split loses:** 1/2 on NoC0, whole grid, 16 MB DRAM→L1 (NoC-bound) | **0.72–0.73×** | 41 591 → 48 368 ns **0.86×** |
| **Write split loses:** 1/2 on NoC0, row of 8 Tensix cores, 4 MB DRAM→DRAM, `kernel_iters=2` | **0.47×** | 43 955 → 67 424 ns **0.65×** |
| **Column swap helps on BH, loses on WH:** `swap_columns=3`, whole grid, 8 MB DRAM→DRAM read+write, `block=16` | **0.86× (loses)** | 20 136 → 18 700 ns **1.08×** |
| **Column swap, partial grid:** `swap_columns=3`, 65 Tensix cores, 67 MB, `block=16` | skipped (needs 65 Tensix cores; 8×8 = 64) | 153 500 → 152 493 ns **1.01× — flat on BH p150b 11×10 (logged, not asserted)** |
| **Column swap helps on BH, loses on WH:** `swap_columns=3`, whole grid, 34 MB, `block=64` | **0.82–0.83× (loses)** | 77 834 → 73 340 ns **1.06×** |
| **Column swap does not help:** `swap_columns=3`, whole grid, 176 MB, `block=16` (BH: at the DRAM ceiling) | **0.86× (loses)** | 391 430 → 393 322 ns **0.99–1.00×** |
| **Column swap does not help:** `swap_columns=3`, whole grid, 34 MB, `block=1` (latency-bound) | **0.87× (loses)** | 83 044 → 82 175 ns **1.01×** |

BH ns are the medians of the three regime runs; the speedup is the min–max over those runs.

**Why the boards differ:**
- **Smaller gains on BH p150b.** BH's NoC flit is 64 B (WH 32 B), so each link carries twice the bytes and a
  column line's shared links saturate less; the column baseline is ~2.5× faster on BH p150b (97.7 vs 246.8 µs)
  while the row lever is ~1.9× faster (43.8 vs 84.9 µs). Consistent with the link-width difference, not isolated.
- **Single Tensix core:** WH B0 n150 loses 6% with reads on NoC0 at (0,0); BH p150b does not (1.02×). The DRAM
  cores sit in different NoC columns (WH 0 and 5, BH 0 and 9), so the one-core route differs; not investigated.
- **Full grid:** reads NoC1 → NoC0 gains 1.93–1.94× on WH B0 n150 (64 Tensix cores) vs 1.35× on BH p150b
  (110 Tensix cores), and the write split and `swap_columns=3` flip from helps/flat on BH p150b to losses on WH
  B0 n150 (0.66–0.89×). Mechanism not isolated; the DRAM columns, NoC flit width and Tensix-core count all differ.
- **The 65-Tensix-core column swap is flat on BH p150b 11×10** (1.01×), so `swap3_helps_grid65_64mb` is logged,
  not asserted, there (`kind` `"measure"`); the whole-grid 8 MB and deep-issue regimes still gain.

- **Placement helps** when the line's outstanding reads contend: a column funnels every Tensix core's DRAM traffic
  through the same column links, a row spreads it across columns, so the row moves the same bytes 2.2–2.9× faster.
- **Placement stops paying** when the line is latency-bound (one page per barrier, few Tensix cores): no link is
  saturated, so each read costs one round trip wherever the Tensix core sits.
- **NoC0 for reads helps** on a spread line because NoC0 (east→south) fans the traffic out across columns before
  turning toward DRAM, while NoC1 (north→west) concentrates it on the DRAM columns.
- **The NoC choice does not help** without a line to disperse: one Tensix core has nothing to spread — keep the
  default for multi-core lines, but do not expect it to help a single-Tensix-core kernel.
- **The column swap helps** (BH p150b only; on WH B0 n150 it loses on every full-grid copy, 0.82–0.87×) while the
  full-grid copy is below the DRAM ceiling and bandwidth-bound (short stream, deep issue, DRAM→L1)
  with 3–4 DRAM-adjacent columns swapped; **it does not help** at the ceiling or
  when latency-bound, and swapping most of the grid loses.
- **The write split helps** (BH p150b only; on WH B0 n150 it loses everywhere measured, 0.47–0.89×) only while the
  write stream into DRAM is below the DRAM ceiling on a full grid (a quarter of the pages on the read NoC); **it does not help** at the ceiling (flat to 0.96×) and **loses** wherever the NoC is
  the bound, because the usual pairing already gives each NoC one stream.

Small payloads still benefit on WH B0 n150 if the line is bandwidth-bound: 64 tiles (8 tiles per Tensix core,
`block=16`, `kernel_iters=1`) measured 2.65×, 16 tiles (2 tiles per Tensix core) 1.51×. The NoC choice for reads is
likewise flat when latency-bound (`block=1`: 1.04× at 2 Tensix cores, 1.07× at 8 Tensix cores; `op="read"`, row).

*How measured:* `test_noc_placement_regimes`, `DEVICE KERNEL DURATION [ns]`, baseline/lever interleaved
(A,B,A,B…), median of 12 trials × 3 launches, `kernel_iters=2` unless stated (the full-grid rows: `kernel_iters=1`).
- **WH B0 n150:** three runs agree within 0.01×; sweep rows from
  tt-probe (`kernel_iters=8`); device_perf row from the first WH B0 matrix in the report ([`report.md`](report.md)).
- **BH p150b 11×10:** every regime row is min–max of 3 runs of `test_noc_placement_regimes` (ns: medians of the
  runs); device_perf row from `test_noc_placement_device_perf` (20 launches averaged); write-split and column-swap
  tables from the `*_perf` sweeps. `bh-50-special-adamjanovic-for-reservation-188663`, 11×10 = 110 Tensix cores,
  CHIP_FREQ 1350 MHz.
- **WH B0 n150, full-grid, write-split and column-swap rows:** the same regimes test,
  `bgd-lab-22-special-adamjanovic-for-reservation-180289`, 8×8 = 64 Tensix cores, min–max of 4 runs.

Reproduce: `scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_noc_placement.py::test_noc_placement_regimes`
(same regimes on any board). Each regime carries the speedup measured per architecture; the bound is derived from
the number measured on the attached architecture by `perf_test_utils.regime_bound` (helps: at least the lower of
half the measured gain and the measured number less a 10% noise margin, logged instead when that falls below
1.02×; does not help: at most the measured high plus the margin), a missed bound is re-measured once, and an
architecture with no measured number only logs. Every regime that fits the 8×8 grid now carries a WH B0 n150 and a BH p150b number;
the write-split and column-swap regimes that help on BH p150b carry a per-architecture `kind`
(`{"bh": "helps", "wh": "does_not_help"}`), so on WH B0 n150 they assert no gain (speedup ≤ 1.0×). A regime with a fixed Tensix-core count skips on a grid that lacks it (a line of
8 Tensix cores needs an 8×8 grid; `swap3_helps_grid65_64mb` needs 65 Tensix cores).

## Measure your own shapes/params
```bash
python -m ttnn.operations.examples.noc_placement --shape 2048,2048 --cores 8 --block 32
#   --shape H,W   tile-aligned bf16 tensor      --cores  line length (<= min grid dim)
#   --block N     pages in flight per barrier   --kernel-iters N  in-kernel repeat   --iters N  profiled launches

# write split vs the usual pairing (+ the dynamic-mode control and the swapped pairing) on one copy
python -m ttnn.operations.examples.noc_placement --write-split --placement grid --shape 8192,4096 --in-mem dram --out-mem dram
#   --placement grid|row|column|diagonal  --cores N (default: whole grid)  --in-mem/--out-mem dram|l1  --trials N

# swap the pairing on the N DRAM-nearest columns (N = 1,2,3,4,6 from bank 0's column, 2,3,4,6 from every DRAM column, all)
python -m ttnn.operations.examples.noc_placement --swap-columns --shape 2048,4096 --block 64
#   same options as --write-split
```

## Regenerate the report (`noc_placement_matrix.html`)
Unlike the other examples, the matrix visual is **reconstructed from code + tt-npe** (not hand-written).
`noc_report.py` drives: device-ns pass → NoC-trace capture (`profile_this.py --collect-noc-traces`) →
tt-npe simulation → aggregate → HTML. It needs [tt-npe](https://github.com/tenstorrent/tt-npe) built and
reachable via `$TT_NPE_HOME` (or at `<tt-metal>/../tt-npe`):
```bash
python -m ttnn.operations.examples.noc_placement --report   # rewrites noc_placement_matrix.html + report.md
```

## Run the committed sweep
```bash
# correctness (every copy placement/NoC is the identical identity copy)
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_noc_placement.py::test_noc_placement_correctness
# device kernel duration for the 12-cell read/write × NoC × placement matrix
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_noc_placement.py::test_noc_placement_device_perf
# helps / does-not-help regimes (speedups asserted against bounds derived from the per-arch measured number)
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_noc_placement.py::test_noc_placement_regimes
# write split: bitwise identity copy on every split / pairing, then the measured sweep (section 3's table)
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_noc_placement.py::test_noc_placement_write_split_correctness
NP_SWEEPS=1 scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_noc_placement.py::test_noc_placement_write_split_perf
# column swap: bitwise identity copy for N in {1,3,6,all} x both anchors, then the measured sweep (section 4's table)
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_noc_placement.py::test_noc_placement_swap_columns_correctness
NP_SWEEPS=1 scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_noc_placement.py::test_noc_placement_swap_columns_perf
```
The two measurement sweeps (`*_write_split_perf`, `*_swap_columns_perf`) only log a table and are skipped unless
`NP_SWEEPS=1` or `EXAMPLES_SWEEPS=1`; the CLI's `--write-split` / `--swap-columns` set it.

## Code
`noc_placement.py` (op; `_ordered_cores()` placements incl. `grid`, `_dm_config()` NoC + `NOC_MODE`,
`dram_adjacent_columns()` / `_swapped_columns()` and the two kernel groups in `_copy()` for `swap_columns`),
`kernels/{copy_reader,copy_writer,read_bench,write_bench}.cpp` (`copy_writer.cpp` holds the `write_split` page
routing and the two-NoC barrier), `noc_report.py` (report pipeline). Numbers are single-box per arch (WH B0 n150, BH p150b) — illustrative of the mechanism, not a CI bound.
