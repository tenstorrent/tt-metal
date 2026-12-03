# resident_shard_locality — split the work by the shard spec when the data is already in L1

**Problem type:** cross-core communication  ·  **Concept(s):** (1) work split = shard spec (every Tensix core works on the sticks it already holds); (2) CB aliased onto the shard (no staging copy at all)
**Measured on:** `bh-50-special-adamjanovic-for-reservation-188663` · BH p150b 11×10 = 110 Tensix cores (fw 19.7.0) · 1350 MHz ([`report.md`](report.md))
**Wormhole B0 numbers:** `bgd-lab-22-special-adamjanovic-for-reservation-165935` · WH B0 n150, 8×8 = 64 Tensix cores · 1000 MHz ([`report_wh_n150.md`](report_wh_n150.md))

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
An op receives an L1-sharded ROW_MAJOR tensor (sticks of W elements; HEIGHT_SHARDED shard = [sticks per
Tensix core, W], BLOCK_SHARDED shard = [sticks, W / shard columns]) and needs tiles: tilize, compute,
untilize, and write an L1-sharded output. The easy way to write it is the interleaved way: cut the tensor
into tile-rows of 32 sticks, deal them out evenly over the Tensix cores, and fetch each stick through a
sharded `TensorAccessor`. The work split then ignores who owns which sticks, so almost every stick crosses
the NoC twice (in and back out), and the gap to the owner-local version grows with the number of Tensix
cores. A common half-fix only takes the local path when shard heights are multiples of 32, which sends
most real shards (72, 311, 23 sticks…) down the slow path. Two more half-fixes do the same for other real
shards: taking the local path only for whole-tile shard widths (BLOCK [23, 848], [221, 400], [13, 632] fp32
are all partial-width), and only when the whole row fits in L1 staged several times (a 127-tile HEIGHT row
staged 2 deep in 3 CBs needs ~1.5 MB). Both are wrong: pad the last tile-column locally, and chunk W.

## What this isolates — and how
- **Concepts:** (1) *locality*: the work split is the shard spec, so every read and write stays on its own
  Tensix core; a shard height that is not a multiple of 32 pads the last tile-row locally (padding rows are
  tilized but never written back); a shard width that is not a multiple of 32 pads the last tile-column the
  same way; a wide stick is cut into balanced column chunks of ≤ 32 tiles (`chunk_plan`: chunks =
  ⌈width tiles / 32⌉, chunk = ⌈width tiles / chunks⌉) and only the current chunk is staged, so per-Tensix-core
  L1 is 6 × chunk tiles whatever the row width. (2) *aliasing*: when the shard is whole tile-rows and whole tiles wide,
  the input CB **is** the input shard and the output CB **is** the output shard, so the two copies vanish.
- **Isolation setup:** Tensix ↔ Tensix NoC — sharded L1 in and out, no DRAM anywhere, compute held trivial
  (tilize → untilize, a bit-exact copy through the tile format) and identical in every variant; same
  Tensix cores, same column chunks (≤ 32 tiles), same staging CB depth (2 chunks), same one NoC
  transaction per stick and one barrier per chunk. `resplit` vs `local` changes only the work split;
  `local` vs `local_alias` removes only the two copies.
- **Why it's kernel-level:** which Tensix core processes which sticks, and whether a CB is backed by the
  shard, are decisions inside the op's program — the tensor and its shard spec are fixed inputs.

## The methods being compared
| Variant | What it does | Why it should differ |
|---|---|---|
| `resplit` *(baseline)* | Work units = 32 sticks × one column chunk, dealt out in contiguous ranges over the shard grid's Tensix cores (row-major). Reader fetches each stick from its owner via the sharded `TensorAccessor` (NoC0), writer sends each untilized stick back to its owner (NoC1). | — |
| `local` | Each Tensix core walks its own shard: local NoC reads (base + row × stick bytes) into a 2-chunk-deep staging CB, tilize, untilize, local NoC writes into its own output shard. | No cross-core traffic, so no NoC contention; cheaper per-stick addressing. Pays a whole tile-row of tilize for a partial last tile-row. |
| `local_alias` | `local` with the input CB globally allocated on the input shard and the output CB on the output shard; the data-movement kernels only push / pop. Legal only for shard height % 32 == 0 and shard width % 32 == 0 (≤ 32 tiles). | Removes the read and write copies; the unpacker tilizes straight from the shard. |

## CLI — measure your own shapes/params
```bash
python -m ttnn.operations.examples.resident_shard_locality [options]
```

**Common flags (every perf-lab example):**

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--variant` | `{all,resplit,local,local_alias}` (one or more) | `all` | which method(s) to run and compare; `local_alias` is skipped (shown as n/a) when the shard is not whole tiles |
| `--trials` | int | `1` | measured passes (median); raise to 3 only if a number looks implausible |
| `--kernel-iters` | int | `1` | in-kernel loop count — **1 = per-launch latency; large = steady-state throughput** |
| `--report` | path | *(print only)* | also write the Markdown report to this path; without it nothing is written |

**Example-specific flags:**

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--memory-layout` | `{height,block}` | `height` | `TensorMemoryLayout` of the custom shard: `height` = `TensorMemoryLayout::HEIGHT_SHARDED`, `block` = `TensorMemoryLayout::BLOCK_SHARDED` |
| `--cores` | `grid` \| N \| `ROWS,COLS` | `grid` | Tensix cores: whole compute grid, N row-major (height), or a ROWS×COLS rectangle (block) |
| `--shard-rows` | int (sticks) | *(sweep)* | sticks per Tensix core (shard height) |
| `--shard-width` | int (elements) | *(sweep)* | elements per stick (shard width); bytes per stick = this × 2 (bf16) or × 4 (fp32) |
| `--dtype` | `{bf16,fp32}` | `bf16` | element type of the custom shard (fp32: lossless tilize, fp32 Dest) |
| `--suite` | `{all,base,wide}` | `all` | predefined sweep subset: everything, the original cases, or the wide-row / partial-width cases |
| `--swap-nocs` | flag | off | ablation: reader on NoC1, writer on NoC0 |

**Example invocations:**
```bash
# your own HEIGHT shard on the whole grid
python -m ttnn.operations.examples.resident_shard_locality --shard-rows 72 --shard-width 544

# a BLOCK_SHARDED 4x4 grid, median of 3
python -m ttnn.operations.examples.resident_shard_locality --memory-layout block --cores 4,4 --shard-rows 50 --shard-width 96 --trials 3

# a wide HEIGHT row (127 tiles per stick) and a partial-width fp32 BLOCK shard
python -m ttnn.operations.examples.resident_shard_locality --shard-rows 24 --shard-width 4064
python -m ttnn.operations.examples.resident_shard_locality --memory-layout block --shard-rows 13 --shard-width 632 --dtype fp32

# is the resplit penalty NoC direction? (ablation)
python -m ttnn.operations.examples.resident_shard_locality --cores 11 --shard-rows 72 --shard-width 544 --swap-nocs
```

## Measured result
*Illustrative — BH p150b, 11×10 grid, 1350 MHz, one sweep pass; re-run the CLI for your box. Full table: [`report.md`](report.md).*

```
resident_shard_locality   box=bh-50  arch=BH  grid=11x10  clock=1350MHz   N=1   kernel-iters=1 (per-launch latency)
  cores=110  HEIGHT [72, 544]   method=resplit (baseline)  51 476 ns  ✓
  cores=110  HEIGHT [72, 544]   method=local                5 312 ns  ✓  →  9.69×
  cores=110  BLOCK  [311, 320]  method=resplit (baseline)  47 747 ns  ✓
  cores=110  BLOCK  [311, 320]  method=local               11 154 ns  ✓  →  4.28×
  cores=110  HEIGHT [32, 1024]  method=local                4 242 ns  ✓
  cores=110  HEIGHT [32, 1024]  method=local_alias          2 706 ns  ✓  →  1.57× over local
  cores=96   HEIGHT [1, 8192]   method=resplit (baseline)   8 524 ns  ✓
  cores=96   HEIGHT [1, 8192]   method=local               17 308 ns  ✓  →  0.49× (resplit wins)

  wide rows / partial widths
  cores=110  HEIGHT [24, 4064]  bf16  resplit → local      61 001 → 10 190 ns  ✓  →  5.99×   (4 chunks × 32 tiles)
  cores=110  HEIGHT [17, 5120]  bf16  resplit → local     110 304 → 11 763 ns  ✓  →  9.38×   (5 chunks × 32 tiles)
  cores=110  BLOCK  [13, 632]   fp32  resplit → local      11 848 →  5 544 ns  ✓  →  2.14×
  cores=110  BLOCK  [221, 400]  bf16  resplit → local      42 279 →  9 608 ns  ✓  →  4.40×
  cores=110  BLOCK  [16, 848]   bf16  resplit → local      13 238 →  3 096 ns  ✓  →  4.28×
```

**Reading of the result:**
- **The resplit's cost is cross-core NoC reads under contention.** Stubbing the copies at HEIGHT [72, 544]
  on 110 Tensix cores (one-off ablation, `report.md`): no reads 21.0 µs, no writes 50.4 µs, neither 4.8 µs, of
  54.4 µs. The penalty grows with the number of Tensix cores until about two grid rows (`report.md`, mechanism
  table, 3 sweep passes): 1.04× on 1, 1.31–1.32× on 2, 4.26× on 11 (one grid row), 4.0–4.3× on 13, 10.2–10.3×
  on 26, then ~10× flat (10.0–10.1× on 65, 9.8–10.2× on 110). In the row-major deal-out every owner sits at or
  after its reader, so the NoC0 read responses run the long way round the torus; swapping the NoCs cuts one grid
  row to **1.30×** but still leaves **9.3–9.5×** on 110 Tensix cores, where flows span rows and wrap either way.
  `local` has no cross-core traffic, so its time is flat in Tensix cores (5.15–5.38 µs).
- **When the shard is whole tile-rows, `resplit` lands on the owners by accident** (one or more tile-rows per
  Tensix core, dealt out evenly): every read is local and the remaining 1.12–1.55× is per-stick addressing —
  sharded `TensorAccessor` lookup vs base + offset — largest for small sticks (256 B: 1.52–1.55×; 2048 B:
  1.12–1.13×), where the reader is issue-bound. Shift the shard height off a multiple of 32 and the 10× cliff
  returns.
- **Field evidence said 3–4.5× (HEIGHT) and 2–4× (BLOCK).** Measured here: HEIGHT 2.6–10.3×, BLOCK
  2.1–6.4×. The baseline's cost depends on route length and Tensix-core count (1.3× on one grid row with
  the read NoC along the owner direction, ~10× on the full grid), so a baseline that happens to read along
  the NoC direction, or on fewer Tensix cores, lands in the field's range. Measure your own placement.
- **Wide rows and partial widths need no fallback.** HEIGHT [24, 4064] (127 tiles per stick) and [17, 5120]
  (160) run `local` at 6.0× and 8.9–9.3× over `resplit` (regimes), with 384 KB of CBs per Tensix core (4 or 5
  chunks of 32 tiles, 2 deep, 3 CBs) where whole-row staging would need 1 524 KB and 1 920 KB — more than BH's
  L1. Partial-width BLOCK shards on the 10×11 grid win 2.1–6.4× (fp32 [13, 632] 2.15×: 13 sticks per Tensix
  core and a single 55-unit resplit — the smallest cross-core traffic of the set). Field evidence for these
  shapes: a reference that ran them locally with ≤ 32-tile chunks was 2.5–3.1× faster than the re-split in a
  real op (with real compute in both); this isolated copy shows the full gap.
- **The chunk rule matters.** Taking the widest divisor of the width in tiles that is ≤ 32 degrades a prime
  width to 1-tile chunks: [24, 4064] (127 tiles) then moves 64 B per NoC transaction and `local` takes 71.6 µs
  instead of 10.2 µs (2.0× over `resplit` instead of 6.1×; one-off probe, `report.md`). Balance the chunks and
  let the last one carry the padding.
- **Aliasing** removes the two copies: 1.53–1.67× over `local` at one tile-row per Tensix core (nothing to
  overlap the copies with), 1.19–1.27× at 2–3 tile-rows (the 2-chunk staging CB already hides most of the
  copy behind compute).

## When it helps / when it does not
Measured on device by `test_resident_shard_locality_regimes`: interleaved A/B, median of 7 trials per variant.
BH p150b rows: median over 3 passes of that median, min–max of the speedup in the test. WH B0 rows: the regime
test's median, median of 10 runs (min–max in the test). The test asserts the direction against a bound derived
from the number measured on the board it runs on (`perf_test_utils.regime_bound`: half the measured gain for
"helps", ≤ max(1.0, 1.10 × the measured value) for "does not help"), with one confirmation pass. `[1, 8192]`
runs on 96 Tensix cores and skips on a smaller grid, so it has no WH number. Conditions in portable units:
sticks per Tensix core, bytes per stick, Tensix cores.

| Regime | Condition | Shape(s) | Baseline ns | Lever ns | Speedup | Trials | Board |
|---|---|---|---|---|---|---|---|
| helps | ≥ 1 tile-row per Tensix core, shard height not a multiple of 32, whole grid | HEIGHT [72, 544], 110 Tensix cores | 54 199 (`resplit`) | 5 320 (`local`) | **10.04–10.24×** | 7 × 3 passes | BH p150b |
| helps | BLOCK_SHARDED, whole grid | BLOCK [311, 320], 10×11 | 48 796 (`resplit`) | 11 173 (`local`) | **4.29–4.37×** | 7 × 3 passes | BH p150b |
| helps | whole tile-rows, ≤ 32 tiles wide (aliasing legal) | HEIGHT [32, 1024], 110 Tensix cores | 4 223 (`local`) | 2 729 (`local_alias`) | **1.53–1.55×** | 7 × 3 passes | BH p150b |
| helps | wide rows, W chunked (127 tiles per stick) | HEIGHT [24, 4064], 110 Tensix cores | 61 381 (`resplit`) | 10 154 (`local`) | **6.01–6.05×** | 7 × 3 passes | BH p150b |
| helps | wide rows, W chunked (160 tiles per stick) | HEIGHT [17, 5120], 110 Tensix cores | 109 452 (`resplit`) | 11 732 (`local`) | **8.86–9.34×** | 7 × 3 passes | BH p150b |
| helps | partial-width BLOCK, fp32 | BLOCK [13, 632] fp32, 10×11 | 11 943 (`resplit`) | 5 524 (`local`) | **2.15–2.17×** | 7 × 3 passes | BH p150b |
| helps | partial-width BLOCK | BLOCK [221, 400], 10×11 | 39 490 (`resplit`) | 9 601 (`local`) | **4.06–4.19×** | 7 × 3 passes | BH p150b |
| helps | partial-width BLOCK | BLOCK [23, 848] / [16, 848], 10×11 | 21 667 / 13 094 (`resplit`) | 3 414 / 3 091 (`local`) | **6.29–6.36× / 4.23–4.27×** | 7 × 3 passes | BH p150b |
| does not help | 1 stick per Tensix core, 16 KB sticks | HEIGHT [1, 8192], 96 Tensix cores | 8 970 (`resplit`) | 17 143 (`local`) | **0.51–0.54×** | 7 × 3 passes | BH p150b |
| helps | ≥ 1 tile-row per Tensix core, shard height not a multiple of 32, whole grid | HEIGHT [72, 544], 64 Tensix cores | 88 918 (`resplit`) | 21 698 (`local`) | **4.10×** | 7 × 10 runs | WH B0 8×8 |
| helps | BLOCK_SHARDED, whole grid | BLOCK [311, 320], 8×8 | 86 847 (`resplit`) | 23 174 (`local`) | **3.75×** | 7 × 10 runs | WH B0 8×8 |
| helps | whole tile-rows, ≤ 32 tiles wide (aliasing legal) | HEIGHT [32, 1024], 64 Tensix cores | 10 536 (`local`) | 6 070 (`local_alias`) | **1.74×** | 7 × 10 runs | WH B0 8×8 |
| helps | wide rows, W chunked (127 tiles per stick) | HEIGHT [24, 4064], 64 Tensix cores | 32 978 (`resplit`) | 25 274 (`local`) | **1.31×** (1.29–1.56×) | 7 × 10 runs | WH B0 8×8 |
| helps | wide rows, W chunked (160 tiles per stick) | HEIGHT [17, 5120], 64 Tensix cores | 134 778 (`resplit`) | 29 604 (`local`) | **4.56×** | 7 × 10 runs | WH B0 8×8 |
| helps | partial-width BLOCK, fp32 | BLOCK [13, 632] fp32, 8×8 | 25 154 (`resplit`) | 10 846 (`local`) | **2.32×** | 7 × 10 runs | WH B0 8×8 |
| helps | partial-width BLOCK | BLOCK [221, 400], 8×8 | 47 077 (`resplit`) | 37 822 (`local`) | **1.25×** | 7 × 10 runs | WH B0 8×8 |
| helps | partial-width BLOCK | BLOCK [23, 848] / [16, 848], 8×8 | 39 960 / 20 206 (`resplit`) | 9 160 / 8 334 (`local`) | **4.36× / 2.43×** | 7 × 10 runs | WH B0 8×8 |

WH B0 n150: every "helps" regime holds, with smaller gains than on BH p150b — the `local` path itself takes ~4×
longer in absolute time on WH ([72, 544]: 21.7 µs vs 5.3 µs on BH) and the grid has 64, not 110, Tensix cores.
The widest gaps: [24, 4064] 1.31× (BH 6.0×) and [221, 400] 1.25× (BH 4.1×). The [24, 4064] `resplit` baseline is
bimodal on WH (32–43 µs inside one run), so that speedup ranged 1.29–1.56× over 10 runs. Whole-tile-row shards,
where `resplit` lands on the owners by accident, are flat on WH (`local` vs `resplit` 1.01–1.03× at [32, 1024],
[64, 544], [96, 544]; BH 1.12–1.26×); aliasing over `local` still pays (1.13–1.73×, BH 1.19–1.67×). Mechanism
table on WH ([72, 544] shards): `resplit` / `local` 1.00× on 1 Tensix core, 1.07× on 2, 2.96× on 13, 4.05× on 26.

Sub-tile-row crossover (sweep, 96 Tensix cores, min–max over 3 single passes): local costs one tile-row per
column chunk whatever the stick count (~68 ns per tile of tilize + untilize: [·, 8192] = 256 tiles ≈ 17.3 µs
flat for 1–8 sticks), while `resplit` packs full tile-rows onto fewer Tensix cores (24 of 96 at 1 stick).

| Sticks per Tensix core | 2 KB sticks (32 tiles) | 8 KB sticks (128 tiles) | 16 KB sticks (256 tiles) |
|---:|---:|---:|---:|
| 1 | 1.59–1.60× | **0.65×** | **0.49–0.50×** |
| 2 | 1.61–1.64× | **0.83–0.85×** | **0.79–0.81×** |
| 3 | — | 1.09–1.17× | 1.10–1.12× |
| 4 | 1.71–1.75× | — | 1.57–1.69× |
| 8 | — | — | 1.86–1.94× |

Local loses only for sub-tile-row shards of wide sticks: ≤ 2 sticks per Tensix core at ≥ 8 KB per stick
(crossover between 2 and 3 sticks; 3 sticks win only narrowly, 1.09–1.17×); at 2 KB sticks it wins even at 1
stick. The boundary is sticks per Tensix core, not tiles per stick or row width: at ≥ 3 sticks per core `local`
wins at every stick width measured once W is chunked (3 × 16 KB 1.10–1.12×, 17 × 10 KB 8.9–9.3×, 24 × 8 KB
6.0×). `local_alias` has no measured loss in its legal domain; its gain shrinks as tile-rows per Tensix core grow
(1.19× at 3).

## Run the predefined sweep (regenerates `report.md`)
The sweep is opt-in (`RSL_SWEEPS=1`; the CLI sets it) and writes a report only to the path in `RSL_REPORT`:
```bash
RSL_SWEEPS=1 RSL_REPORT=ttnn/ttnn/operations/examples/resident_shard_locality/report.md \
    scripts/run_safe_pytest.sh --run-all \
    tests/ttnn/unit_tests/operations/examples/test_resident_shard_locality.py::test_resident_shard_locality_device_perf
```
or `python -m ttnn.operations.examples.resident_shard_locality --report ttnn/ttnn/operations/examples/resident_shard_locality/report.md`.
Sweep cases on 96 Tensix cores (the sub-tile-row rows) are left out on a smaller grid (WH B0 8×8). The WH B0 n150 sweep is
[`report_wh_n150.md`](report_wh_n150.md) (same command, `RSL_REPORT=.../report_wh_n150.md`).

## Code
`program_descriptor_with_inline_kernels.py`: `chunk_plan()` (balanced ≤ 32-tile column chunks) and
`local_l1_bytes()` (CB bytes per Tensix core, chunked vs whole row); `_LOCAL_READER` / `_LOCAL_WRITER` (own shard, base + offset)
vs `_RESPLIT_READER` / `_RESPLIT_WRITER` (unit → tile-row, page column, chunk; `TensorAccessor` per stick),
the `resplit` unit deal-out in `create_program_descriptor()`, and the `local_alias` branch
(`cb_descriptor_from_sharded_tensor` with tile-sized pages + `_ALIAS_READER` / `_ALIAS_WRITER`). The compute
kernel `_COMPUTE` is shared by all three variants (fp32: lossless tilize with fp32 Dest and
UnpackToDestFp32, `_compute_config()`).
