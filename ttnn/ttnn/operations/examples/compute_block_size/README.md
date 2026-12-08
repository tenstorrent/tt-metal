# compute_block_size — how big a block each compute helper should chew per call

**Problem type:** compute-bound: fixed cost per call  ·  **Concept(s):** the fixed per-helper-call overhead of a multi-phase
compute chain (phase-boundary data-format reconfig + LLK init/uninit + unpack/math/pack pipeline
fill and drain), attacked two ways — (1) **block granularity**: amortize it over more tiles per
call; (2) **skip redundant reconfigs**: when the data format never changes, the per-phase reconfig
is pure waste, so turn it off (keeping the inits).
**First profiled on:** `bgd-lab-t3003-special-mstaletovic-for-reservation-40918` · WH B0 · 1000 MHz · 2026-07-13 · `d2cf2381bea`
**Measured on:** WH B0 n150 (sweeps, regimes) · BH p150b 11x10 = 110 Tensix cores (`bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz; block-size sweep, reconfig ablation and regimes)

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
You are computing `out = (A + B) @ C`, where `A`/`B` arrive **row-major** and the output must leave
**row-major**, so the compute kernel has five phases: tilize `A`, tilize `B`, add, matmul, untilize.
Every one of those phases is parallel over the M (row) dimension — so you get to choose *how much*
of M to push through the whole chain at once. The obvious, readable way is to loop over M a tile-row
at a time (`for row: tilize; tilize; add; matmul; untilize`), and it is correct. But each helper call
you make pays a fixed toll — it reconfigures the unpacker/packer data formats for its phase, runs the
LLK init/uninit, and fills then drains the three-stage compute pipeline. A tile-row-by-tile-row loop
pays that toll on **every** tile-row; doing the whole thing in one pass pays it **once**.

## What this isolates — and how
- **Concept:** the fixed per-call overhead of a compute helper (reconfig + init/uninit + pipeline
  fill/drain), and how processing a bigger block per call amortizes it. The **total work is identical
  across every variant** — same tiles tilized, same adds, same matmul MACs, same untilize — only the
  block granularity changes.
- **Isolation setup (pure compute):** everything lives in **sharded L1 on one Tensix core**. `A`, `B`,
  `C` are resident before the kernel runs and the output stays in L1 — there is **no DRAM movement**,
  and the kernel loops `--kernel-iters` times over the resident data for a steady-state number. So the
  measured delta is purely the on-core compute pipeline; nothing is waiting on data.
- **Why it's kernel-level:** how finely to chop a row-parallel chain into per-call blocks — and how
  large to size the intermediate CBs that hold each block — is entirely the kernel author's decision.
  It is not a model or dtype choice; the dtype (bf16), shape, math fidelity (HiFi2 + fp32 DEST accum),
  and matmul subblock shape are all held fixed.

Each variant runs the *same math* at a different block granularity, so a "win" means identical work,
fewer ns.

## The methods being compared
The knob is `block_rows` — how many tile-rows of M the whole five-phase chain processes per pass
(`num_blocks = M_tiles / block_rows`). All variants use one identical kernel; `block_rows` is a
compile-time arg.

| Variant | What it does | Why it should differ |
|---|---|---|
| `per_tile_row` *(baseline)* | `block_rows = 1` — one tile-row through all five phases, `M_tiles` times | pays every phase's fixed per-call overhead `M_tiles` times |
| `block2` | `block_rows = 2` | half as many passes → half the per-call overhead |
| `block4` | `block_rows = 4` | a quarter of the passes |
| `one_block` | `block_rows = M_tiles` — the whole M in a single pass through each phase | pays each phase's overhead exactly once |

(A variant is skipped when its block height does not evenly divide `M_tiles`.)

## CLI — measure your own shapes/params
This example is runnable on **any** shape you care about, not just the predefined sweep:

```bash
python -m ttnn.operations.examples.compute_block_size [options]
```

**Common flags:**

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--variant` | `{all,per_tile_row,block2,block4,one_block}` | `all` | which block granularities to run/compare |
| `--trials` | int | `5` | measured trials; report shows median ± std |
| `--kernel-iters` | int | `100` | in-kernel loop count — **1 = per-launch latency; large = steady-state throughput** |
| `--report` | path | *(print only)* | also write the report table to a file |

**Example-specific flags (the problem shape, in tiles of 32):**

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--m-tiles` | int | `8` | M height in tiles (the row axis being blocked) |
| `--k-tiles` | int | `4` | K inner dim in tiles |
| `--n-tiles` | int | `4` | N width in tiles |

```bash
# the full block-size spectrum on the default shape, steady-state
python -m ttnn.operations.examples.compute_block_size --kernel-iters 100

# just the two extremes, on a taller / wider problem
python -m ttnn.operations.examples.compute_block_size --variant per_tile_row one_block \
    --m-tiles 16 --k-tiles 4 --n-tiles 8
```

## Measured result
*Illustrative — see the **First profiled on** stamp above; re-run the CLI for your box. Full sweep in [`report.md`](report.md).*

```
compute_block_size  box=bgd-lab-...-40918  arch=WH_B0  cores=1  placement=single-core sharded-L1  N=5 (median)  kernel-iters=100 (steady-state)
problem: M=256 K=128 N=128  (M_tiles=8, K_tiles=4, N_tiles=4)  dtype=bf16  HiFi2 fp32_dest_acc
  block_rows=1  num_blocks=8  per_tile_row  28650.9 ns ±0.0%  ✓            (baseline)
  block_rows=2  num_blocks=4  block2        22487.7 ns ±0.0%  ✓  → 1.27×
  block_rows=4  num_blocks=2  block4        19009.1 ns ±0.0%  ✓  → 1.51×
  block_rows=8  num_blocks=1  one_block     17397.6 ns ±0.0%  ✓  → 1.65×
```

**Reading of the result:** doing the whole chain in one pass is **1.65×** faster than looping a
tile-row at a time, with the identical math (PCC 0.99999 for every variant). The curve is monotonic
with **diminishing returns** (+0.27×, then +0.24×, then +0.14× as the block doubles) — the signature
of amortizing a *fixed* per-pass cost: the first doublings remove the most passes. From the numbers,
each extra pass costs ≈ 1.6 µs of pure overhead (≈ 320 ns per phase across the five phases) that buys
no additional work.

Where it applies and where it doesn't:
- **The win grows with the number of phases and shrinks with the per-block payload.** This chain has
  five phase transitions, each with its own reconfig + init — lots of fixed cost to amortize. On a
  wider problem the same sweep gives a smaller win (e.g. `N=256`/`N_tiles=8`: `per_tile_row` → `one_block`
  is **1.40×**, not 1.65×), because each matmul/untilize call now does more real work, so the fixed
  overhead is a smaller fraction of it.
- **It costs L1.** Bigger blocks need bigger intermediate CBs — the tilized/added/matmul-output
  scratch scales with `block_rows`. `one_block` holds the full M worth of intermediates; `per_tile_row`
  holds one tile-row. On a single core here that is a non-issue, but on an L1-tight kernel the block
  size is a speed/space trade, not a free win.
- **No effect if there is only one block anyway** (a problem already small enough in M that
  `M_tiles == block_rows`), or if the chain is a single phase (nothing to reconfigure between).

## Second lever — skip the redundant data-format reconfigs
Part of that fixed per-phase overhead is the **data-format reconfig** each helper issues at its
boundary (`reconfig_data_format` on the unpacker / `pack_reconfig_data_format` on the packer). The
helpers do it by default because *in general* consecutive phases may read/write different formats.
But in this op **every CB is bf16** — the format never changes through the whole chain — so that
reconfig is pure wasted MMIO. We can turn it off (keeping the **inits**: each phase is still a
different op and must be init'd) and measure the cost directly.

*Illustrative — full sweep in [`report_reconfig_ablation.md`](report_reconfig_ablation.md).*

```
reconfig ON vs OFF   box=bgd-lab-...-40918  arch=WH_B0  cores=1  N=5 (median)  kernel-iters=100
  block_rows=1  num_blocks=8  per_tile_row   28592 →  24017 ns   → 1.19×   (PCC 0.99999 / 0.99999)
  block_rows=2  num_blocks=4  block2         22522 →  19420 ns   → 1.16×   (PCC 0.99999 / 0.99999)
  block_rows=4  num_blocks=2  block4         18985 →  17456 ns   → 1.09×   (PCC 0.99999 / 0.99999)
  block_rows=8  num_blocks=1  one_block      17386 →  16642 ns   → 1.04×   (PCC 0.99999 / 0.99999)
```

**Reading of the result:** turning off the reconfigs is **correct** (PCC unchanged — the format
really was constant) and **faster**, by up to **1.19×**. Crucially the win is *largest where there
are the most phase transitions* (`per_tile_row`, 40 helper calls → 1.19×) and shrinks to **1.04×**
at `one_block` (5 calls). That is the giveaway that **this is the same mechanism as block size**,
attacked from the other side: block size removes *passes* (fewer transitions); killing reconfig
makes each *transition* cheaper. The two therefore **compound** — slowest (`per_tile_row`, reconfig
ON) `28592 ns` → fastest (`one_block`, reconfig OFF) `16642 ns` = **1.72×** combined, vs 1.65× from
block size alone. The per-reconfig cost works out to ≈ 110–150 ns.

On BH p150b 11x10 the ablation has the same shape (full table in
[`report_reconfig_ablation.md`](report_reconfig_ablation.md)): reconfig OFF is **1.18× / 1.11× / 1.06× / 1.04×**
faster for `per_tile_row` / `block2` / `block4` / `one_block` (PCC unchanged), and slowest → fastest is 17 935 ns →
8 621 ns = **2.08×** combined vs 2.00× from block size alone. The reconfig cost per helper call is smaller there,
≈ 65–70 ns.

**When it is NOT safe:** only skip the reconfig when the data format is genuinely constant across
the phase boundary. If any phase changes dtype — a `bfloat8_b` intermediate, an fp32 result packed
to a CB, mixed-precision inputs — you must keep the reconfig for that boundary or the next op reads
the bytes in the wrong format (silent corruption). The **inits always stay on** regardless; only the
*format* reconfig is the optional part.

## Run the predefined sweeps (regenerate the reports)
```bash
# block-size sweep -> report.md
CBS_REPORT=ttnn/ttnn/operations/examples/compute_block_size/report.md \
scripts/run_safe_pytest.sh --run-all \
  tests/ttnn/unit_tests/operations/examples/test_compute_block_size.py::test_compute_block_size_device_perf

# reconfig ON-vs-OFF ablation (both modes correctness-gated) -> report_reconfig_ablation.md
CBS_ABLATION_REPORT=ttnn/ttnn/operations/examples/compute_block_size/report_reconfig_ablation.md \
scripts/run_safe_pytest.sh --run-all \
  tests/ttnn/unit_tests/operations/examples/test_compute_block_size.py::test_compute_block_size_reconfig_ablation
```
Both honor the shape/variant/trial env vars (`CBS_M_TILES`, `CBS_K_TILES`, `CBS_N_TILES`,
`CBS_VARIANTS`, `CBS_TRIALS`, `CBS_KERNEL_ITERS`). The block-size sweep is also driven by the
`python -m ttnn.operations.examples.compute_block_size` CLI above; the reconfig ablation is
currently pytest-only.

## Code
The one compute kernel (all five helper phases inside the `block_rows`-sized loop) is inline in
`program_descriptor_with_inline_kernels.py`; the `reconfig` compile-time flag (default on) flips
every helper between its default reconfig and `NoReconfigure`/`None`. The sharded-L1 single-core
harness, the correctness gate, and both perf tests live in
`../../../../../tests/ttnn/unit_tests/operations/examples/test_compute_block_size.py`. Committed
reports: `report.md` (block size) and `report_reconfig_ablation.md` (reconfig on/off).

## When it helps / when it does not
**Rule:** collapsing P passes (helper-call rounds over a `block_rows`-tile-row block) into one saves (P − 1) × the
per-pass fixed cost — ~1.5–1.7 µs on WH B0 n150, ~1.3 µs on BH p150b — so it pays when that is a visible share of the
total. On WH B0 n150 the win falls under 5 % once total ns / passes removed exceeds ~25–30 µs; on BH p150b no
single-core shape that fits L1 gets there (smallest gain 1.07×).

| Regime (same definition on every board; 1 Tensix core, sharded L1, bf16) | WH B0 n150 · 8×8 = 64 Tensix cores | BH p150b · 11×10 = 110 Tensix cores |
|---|---|---|
| **Helps:** 8 passes collapsed into 1, small per-pass payload — `per_tile_row → one_block`, M,K,N = 8,4,4 tiles | 29 064 → 17 271 ns **1.68×** | 17 964 → 8 978 ns **2.00×** |
| **Does not help:** only 2 passes collapsed into 1, large per-pass payload — M,K,N = 2,16,16 tiles | 37 202 → 35 634 ns **1.04×** | 19 879 → 18 620 ns **1.07× — small gain on BH** |
| Block sweep at 8,4,4 (`test_compute_block_size_device_perf`, kernel-iters 100): `block2` / `block4` / `one_block` vs `per_tile_row` | 1.27× / 1.50× / 1.64× | 1.40× / 1.77× / 2.00× |
| Other shapes, `per_tile_row → one_block` | 8,2,16 1.39×; 8,8,8 1.25×; 4,4,16 1.21×; 2,4,4 1.29×; 2,8,16 1.08×; 2,8,24 1.06×; 2,16,12 1.05× | 2,32,16 · 2,16,32 · 2,32,32 · 4,16,16 do not fit L1 |
| **Boundary** | ~5 % at total ns / passes removed ≈ 25–30 µs (2,16,16) | not reached — 2,16,16 is the largest shape that fits L1 and still gains 1.07× |

**Why the boards differ:** the per-pass fixed cost (five helper calls of reconfig + init/uninit + pipeline
fill/drain) shrinks only a little on BH p150b — (29 064 − 17 271) / 7 ≈ 1.7 µs per removed pass on WH B0 n150 vs
(17 964 − 8 978) / 7 ≈ 1.3 µs on BH p150b — while the payload roughly halves (1350 vs 1000 MHz AICLK and a faster
matmul: the 2,16,16 single pass is ~18.6 µs on BH p150b vs ~35.6 µs on WH B0 n150). The fixed cost is therefore a
bigger share of every pass on BH, so the same block-size change gains more, and the "too much payload to notice"
regime would need a shape larger than one Tensix core's L1 holds.

- **Helps** when many passes are removed and each pass carries little payload: each pass removed saves about
  1.5 us of fixed cost (five helper calls of reconfig + init/uninit + pipeline fill/drain), so 7 removed passes recover ~12 us.
- **Does not help** when the saving is (passes removed) x ~1.5 us but each pass already holds tens of microseconds of
  real work (here a 16x16-tile `C` with K=16 tiles: ~37 us total): the same ~1.5 us is ~4 percent. Rule of thumb on
  WH B0: expect the win to fall under ~5 percent once total time divided by passes removed exceeds ~25-30 us
  (matmul tiles per pass: M_block x K x N around 500+ MACs-in-tiles). Intermediate points on WH B0: M=8,K=8,N=8 is still 1.25x; M=4,K=4,N=16 is 1.21x.
  On BH p150b the same 2,16,16 shape is ~20 µs total with ~1.3 µs saved (1.07×), and every larger K or N shape
  runs out of L1 first — treat block size as always worth taking on BH p150b.

*How measured:* WH B0 n150 rows — `test_compute_block_size_regimes` (1 Tensix core, sharded L1, kernel-iters 20,
DEVICE KERNEL DURATION per `(A+B)@C` evaluation, 11 interleaved trials, median; spread 29019..29108 / 17231..17284 and
37178..37215 / 35624..35637 ns); block and shape sweeps from `test_compute_block_size_device_perf`.
BH p150b rows — BH p150b 11x10 = 110 Tensix cores, `bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz: the
same regimes test (3 passes; speedup 2.000–2.001× and 1.068× across passes) and device_perf sweep; the L1 fit of
2,32,16 · 2,16,32 · 2,32,32 · 4,16,16 was checked on the same board (details in `report.md`).
Reproduce: `scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_compute_block_size.py::test_compute_block_size_regimes`
(same regimes on any board; each regime is asserted against a bound derived from the speedup measured on that architecture by `perf_test_utils.regime_bound`, an architecture with no measured number logs only, and a missed bound is re-measured once).
