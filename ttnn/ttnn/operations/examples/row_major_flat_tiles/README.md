# row_major_flat_tiles — skip tilize / untilize on ROW_MAJOR data when the math does not need tiles

**Problem type:** compute-bound: format conversion the math does not need  ·  **Concept(s):** (1) flat tiles: 1024 contiguous row-major elements in a CB page, used as a 32×32 tile with no tilize / untilize; (2) a per-row reduction on flat tiles — whole flat tiles per row (W % 1024 == 0), several narrow rows per flat tile (W divides 16, per-row sums by 0/1 matmuls), or zero-tailed flat tiles (any W, on L1 shards)
**Measured on:** BH p150b 11x10 = 110 Tensix cores, 1350 MHz (`bh-50-special-adamjanovic-for-reservation-188663`): **L1-sharded** [`report_l1_bh_p150b.md`](report_l1_bh_p150b.md), **interleaved DRAM** [`report_bh_p150b.md`](report_bh_p150b.md) · WH B0 n150, 8×8 grid: **L1-sharded** (`bgd-lab-22-special-adamjanovic-for-reservation-180289`, [`report_l1_wh_n150.md`](report_l1_wh_n150.md)), **interleaved DRAM** (`bgd-lab-22-special-adamjanovic-for-reservation-169096`, [`report_wh_n150.md`](report_wh_n150.md)).

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## Read this first — which regime are you in?
| Your op's input | Verdict | Where |
|---|---|---|
| **`ROW_MAJOR` sharded in L1 (HEIGHT / WIDTH / BLOCK), fewer than 32 sticks per Tensix core, or sticks narrower than 32 elements** | **Use flat tiles: the tilize path spends most of its time on zero padding.** Per-row reduce + apply, BH p150b / WH B0 n150: 1 stick per Tensix core **15–24× / 24–36×**, 4–8 sticks **4.1–7.5× / 5.2–10.4×**, 1–2k sticks of 8–16 elements **4.2–4.6× / 3.6–3.8×** | [L1-sharded section](#l1-sharded-reduce--the-regimes-where-the-baseline-is-mostly-padding) |
| `ROW_MAJOR` sharded in L1, ≥ 32 sticks per Tensix core and W ≥ 32 | Small gain (only the conversion is saved), BH p150b / WH B0 n150: 1.12–1.46× / 1.56–1.83× for W % 1024 == 0; zero-tailed flat tiles lose (0.30–0.59× / 0.29–0.87×) | same section |
| `ROW_MAJOR` interleaved DRAM, few tile-rows | 1.16–1.85× WH B0 n150, W % 1024 == 0 for a per-row reduction. BH p150b: eltwise 1.12–1.44×; per-row reduce 1.02–1.42× at W ≥ 4096, but 0.83–1.08× at W = 1024–2048 (a loss on one Tensix core) | [measured result](#measured-result) |
| `ROW_MAJOR` interleaved DRAM, full grid, DRAM-bound | No gain: 0.98–1.04× BH p150b, 1.00–1.03× WH B0 n150 | same |

The "W % 1024 == 0" condition and the "1.00× when DRAM-bound" verdict below describe the **interleaved DRAM**
case only. They are not reasons to defer flat tiles on a sharded input.

## The problem
An op takes a `Layout::ROW_MAJOR` tensor (one page = one stick of W elements) and returns one. The usual
kernel stages 32 stick pieces, tilizes them, computes on tiles, untilizes, and writes stick pieces back. When
the math does not depend on where an element sits inside a tile, the two conversions are pure overhead: an
elementwise op maps element i of a page to element i of the output page in any layout, and a sum over a
whole tile is the same sum in any order. So 1024 contiguous row-major elements copied into a CB page can be
used as a tile directly — a **flat tile**. On interleaved DRAM (one page = one stick) a per-row reduction here uses
whole flat tiles per row (W % 1024 == 0). On an L1 shard the S × W elements are contiguous, so narrow rows can
share a flat tile (W divides 16) or each row can take zero-tailed flat tiles (any W) — see the L1-sharded section.
And on a shard the bigger cost is usually not the conversion but the padding: a tilize path stages every shard
into 32-row × 32-column tiles whatever S and W are.

## What this isolates — and how (interleaved DRAM cases)
- **Concepts:** (1) drop tilize → compute → untilize for flat tiles; (2) the per-row reduction on flat tiles:
  per row, sum its Wf = W / 1024 flat tiles in DEST, collapse the tile to one scalar (REDUCE_SCALAR) × 1/W,
  subtract that scalar from the row's flat tiles (scalar broadcast).
- **Isolation setup:** interleaved DRAM ROW_MAJOR bf16 in and out, real but light compute, from one Tensix core
  up to the full grid. Held equal in both variants: the work split (whole tile-rows of 32 sticks per Tensix core,
  contiguous ranges, row-major cores), bytes moved, NoC transfer size and count (2 KB per transfer whenever
  W ≥ 1024), the compute config (reduce: HiFi4 + fp32 DEST in both). Eltwise: reader and writer are
  byte-identical — the same 32 stick pieces land in the same CB pages; only the compute kernel changes.
- **Why it's kernel-level:** whether the compute kernel converts layout, and how a row reduction walks its
  tiles, are decisions inside the op; the tensor and its layout are fixed inputs.

## The methods being compared
| Variant | What it does | Why it should differ |
|---|---|---|
| `tilize_untilize` *(baseline)* | Eltwise: per block of 32 stick pieces × CH ≤ 32 tile-columns: `tilize` → op → `untilize`. Reduce: tilize the tile-row chunk by chunk into a resident tiled block, REDUCE_ROW mean (one output per tile-row), subtract it broadcast down the columns chunk by chunk, untilize each chunk. | — |
| `flat_tiles` | Eltwise: op straight on the staged pages. Reduce: per block of RB whole sticks (RB × Wf ≤ 32 flat tiles), REDUCE_SCALAR mean per row (one output per row), `sub` with a scalar broadcast, pack straight to the writer's CB. Refuses a reduce with W % 1024 != 0 (`ValueError`, `flat_tiles_applicable`). | No tilize / untilize passes (~170 ns per tile WH B0 n150, ~65–76 ns BH p150b) and two fewer CBs; for the reduce, a block of a few sticks instead of a whole tiled tile-row (CBs 900 → 266–274 KB per Tensix core at W ≥ 4096). Costs: 32 reduce outputs per tile-row instead of 1. |

Two knobs the reduce lever needs, both chosen by measurement (ablation below), not by taste:
- **Datapath** (`--reduce-algo`, default `auto` = `resolve_reduce_algo`): `flat_tiles` finalizes one mean per
  *row*, so the per-output cost counts 32×. Rows of 1–2 flat tiles use the FPU `reduce_tile` path (cheap per
  output); from 4 flat tiles the pairwise `add_tiles` + SFPU collapse (`accumulate`) wins. The baseline uses
  `accumulate`, its fastest at every W measured.
- **Read / write order** (`--piece-order`, default `interleaved`): a block is RB whole sticks, and a stick lives in
  one DRAM bank. Issuing a stick's Wf transfers back to back (`row`) queues them on one bank; going flat-tile
  column by column across the block's sticks (`interleaved`) spreads consecutive transfers over RB banks.

## CLI — measure your own shapes/params
```bash
python -m ttnn.operations.examples.row_major_flat_tiles [options]
```

**Common flags (every perf-lab example):**

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--variant` | `{all,tilize_untilize,flat_tiles}` (one or more) | `all` | which method(s) to run and compare |
| `--trials` | int | `1` | measured passes (median); raise to 3 only if a number looks implausible |
| `--kernel-iters` | int | `1` | in-kernel loop count — **1 = per-launch latency; large = steady-state throughput** |
| `--report` | path | *(print only)* | also write the Markdown report to this path |

**Example-specific flags:**

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--case` | `{eltwise,reduce}` | *(predefined sweep)* | one case instead of the sweep |
| `--op` | `{relu,gelu}` | `relu` | eltwise op |
| `--reps` | int | `1` | eltwise: op passes in DEST per tile — the compute-per-element knob |
| `--rows` | ints, comma-separated | `32,512,2048,8192` | H values (sticks), multiples of 32; tile-rows = H / 32 = Tensix cores up to the grid |
| `--widths` | ints, comma-separated | per case | W values (elements), multiples of 32 |
| `--reduce-algo` | `{auto,accumulate,reduce_tile}` | `auto` | reduce datapath, both variants |
| `--piece-order` | `{interleaved,row}` | `interleaved` | reduce `flat_tiles` transfer order |

**Example invocations:**
```bash
# the whole predefined sweep + reduce ablation, median of 3, written to a file
python -m ttnn.operations.examples.row_major_flat_tiles --trials 3 --report /tmp/rmft.md

# your shape: eltwise gelu, 256 sticks of 2048 elements
python -m ttnn.operations.examples.row_major_flat_tiles --case eltwise --op gelu --rows 256 --widths 2048

# does the transfer order matter on a DRAM-bound reduce?
python -m ttnn.operations.examples.row_major_flat_tiles --case reduce --rows 8192 --widths 8192 --variant flat_tiles --piece-order row
```

## Measured result
*WH B0 n150, 8×8 grid, 1000 MHz, N = 3 (median), kernel-iters = 1. Full table: [`report_wh_n150.md`](report_wh_n150.md).*

```
row_major_flat_tiles   box=bgd-lab-22  arch=WH_B0  clock=1000MHz   N=3   kernel-iters=1 (per-launch latency)
  eltwise relu   [32, 4096]    cores=1   tilize_untilize   59 222 ns  ✓   flat_tiles   37 132 ns  ✓  → 1.59×
  eltwise relu   [512, 4096]   cores=16  tilize_untilize   65 822 ns  ✓   flat_tiles   46 270 ns  ✓  → 1.42×
  eltwise relu   [2048, 4096]  cores=64  tilize_untilize  177 552 ns  ✓   flat_tiles  177 787 ns  ✓  → 1.00×  (189 GB/s, DRAM)
  eltwise relu16 [32, 4096]    cores=1   tilize_untilize  444 277 ns  ✓   flat_tiles  422 972 ns  ✓  → 1.05×
  reduce         [32, 8192]    cores=1   tilize_untilize   83 321 ns  ✓   flat_tiles   45 006 ns  ✓  → 1.85×
  reduce         [32, 1024]    cores=1   tilize_untilize   15 421 ns  ✓   flat_tiles   14 331 ns  ✓  → 1.08×
  reduce         [8192, 8192]  cores=64  tilize_untilize 1 393 268 ns ✓   flat_tiles 1 388 814 ns ✓  → 1.00×  (193 GB/s, DRAM)
  reduce         [32, 1536]    cores=1   tilize_untilize   19 864 ns  ✓   flat_tiles  refused (1536 % 1024 != 0)
```

*BH p150b 11x10 = 110 Tensix cores, 1350 MHz, N = 1 (single pass), kernel-iters = 1. Full table:
[`report_bh_p150b.md`](report_bh_p150b.md).*

```
row_major_flat_tiles   box=bh-50  arch=BH  clock=1350MHz   N=1   kernel-iters=1 (per-launch latency)
  eltwise relu   [32, 4096]    cores=1    tilize_untilize   31 850 ns  ✓   flat_tiles   22 149 ns  ✓  → 1.44×
  eltwise relu   [512, 4096]   cores=16   tilize_untilize   35 729 ns  ✓   flat_tiles   26 150 ns  ✓  → 1.37×
  eltwise relu   [2048, 4096]  cores=64   tilize_untilize   81 732 ns  ✓   flat_tiles   80 796 ns  ✓  → 1.01×  (411 GB/s, DRAM)
  eltwise relu16 [32, 4096]    cores=1    tilize_untilize  285 055 ns  ✓   flat_tiles  275 590 ns  ✓  → 1.03×
  reduce         [32, 8192]    cores=1    tilize_untilize   32 607 ns  ✓   flat_tiles   22 899 ns  ✓  → 1.42×
  reduce         [32, 1024]    cores=1    tilize_untilize    6 299 ns  ✓   flat_tiles    7 582 ns  ✓  → 0.83×
  reduce         [8192, 8192]  cores=110  tilize_untilize  633 456 ns  ✓   flat_tiles  645 967 ns  ✓  → 0.98×  (424 GB/s, DRAM)
  reduce         [32, 1536]    cores=1    tilize_untilize    8 770 ns  ✓   flat_tiles  refused (1536 % 1024 != 0)
```

**Reading of the result:**
- **The saving is a fixed ~170 ns per tile on WH B0** — tilize + untilize of one tile, with their init and CB
  handshakes: (59 222 − 37 132) / 128 tiles = 173 ns at W = 4096, (19 021 − 13 682) / 32 = 167 ns at W = 1024
  (eltwise relu, 1 Tensix core). The speedup is therefore that cost over everything else the Tensix core does per
  tile: 1.18× at W = 64 (2-tile blocks, fixed costs dominate both), 1.39× at W = 1024, 1.59× at W = 4096; gelu
  1.35× / 1.52× (its SFPU work is only ~50 ns per tile more than relu). On BH p150b the same saving is ~65–76 ns
  per tile ((31 850 − 22 149) / 128 = 76 ns at W = 4096, (9 759 − 7 695) / 32 = 64 ns at W = 1024), and the
  speedups are smaller: 1.12× / 1.27× / 1.44× at W = 64 / 1024 / 4096, gelu 1.25× / 1.38×.
- **It vanishes when tilize / untilize is a small share.** Sixteen relu passes per tile (~200 ns each):
  1.04–1.09× at every row count. Full grid, DRAM-bound (186–199 GB/s read + write against a ~288 GB/s spec):
  1.00–1.03× — the Tensix cores were waiting on DRAM, not on the unpacker / packer. The gain is largest where
  few Tensix cores carry wide rows (1–16 tile-rows), i.e. where compute, not DRAM, sets the time. Narrow sticks
  on the full grid (W = 64, H = 8192: 128 B transfers, 137–141 GB/s) are flat too: relu 1.00×, gelu 0.96×.
  BH p150b: sixteen relu passes 1.03–1.05×; H = 8192 on 110 Tensix cores (397–431 GB/s at W ≥ 1024): 1.01–1.04×;
  W = 64 there (114–116 GB/s): relu 1.02×, gelu 1.01×.
- **The reduce gains with W, because the lever's extra cost is per row and its saving per tile.** One mean per
  row means 32 reduce outputs per tile-row; the baseline has 1. Rows of 1 flat tile: 32 outputs for 32 tiles,
  and the saving barely beats it — 1.08× (with `reduce_tile`; with `accumulate`, 0.60×: 25.8 vs 15.4 µs).
  8 flat tiles per row: 32 outputs for 256 tiles — 1.85×. Full grid: 0.99–1.07× (DRAM-bound). On BH p150b the
  per-tile saving is smaller (~65–76 ns), so the lever needs more flat tiles per row to pay: on one Tensix core
  0.83× at 1 flat tile per row (7 582 vs 6 299 ns, with `reduce_tile`), 0.89× at 2, 1.02× at 4, 1.42× at 8;
  64–110 Tensix cores: 0.96–1.06× (DRAM-bound).
- **Transfer order decides DRAM-bound reduces.** With `row` order, a block's Wf transfers per stick queue on
  one bank: WH B0 n150 [8192, 8192] 1 618 730 ns vs 1 386 175 ns `interleaved` (baseline 1 388 305), [2048, 4096]
  196 504 vs 176 448 (baseline 189 822); BH p150b [8192, 8192] 703 207 vs 644 810 (baseline 632 312), [2048, 4096]
  90 866 vs 80 940 (baseline 85 188). A different block shape than the baseline's needs its own transfer order —
  measure it.
- **20–30× is a padding effect, not this conversion.** On interleaved DRAM the isolated mechanism tops out at
  1.85× (WH B0 n150) / 1.44× (BH p150b). A much larger gain means the baseline also tilized rows or columns that
  hold no data: the L1-sharded section below measures exactly that (one stick per Tensix core: 15–24× BH p150b,
  24–36× WH B0 n150).

## When it helps / when it does not
Measured by `test_row_major_flat_tiles_regimes` (interleaved A/B, median of 7 trials per variant, 3 runs,
min–max in the test; asserted on BH p150b and WH B0 n150 against a bound derived from these numbers,
`perf_test_utils.check_regime`; logged only on any other board). BH p150b 11x10 = 110 Tensix cores, 1350 MHz; WH B0
n150 8×8. Same verdicts on both boards; the `measure` cell (1 flat tile per row) gains on WH B0 n150 and loses on
BH p150b.

| Regime | Condition | Shape [H, W] | Tensix cores | BH p150b baseline ns | BH p150b lever ns | BH p150b speedup | WH B0 n150 baseline ns | WH B0 n150 lever ns | WH B0 n150 speedup |
|---|---|---|---:|---:|---:|---|---:|---:|---|
| helps | eltwise, 1 tile-row, wide row | relu [32, 4096] | 1 | 31 858 | 22 149 | **1.44×** (1.44) | 59 252 | 37 143 | **1.60×** (1.595–1.597) |
| helps | eltwise, 16 tile-rows | relu [512, 4096] | 16 | 35 804 | 26 216 | **1.37×** (1.36–1.37) | 65 618 | 46 409 | **1.41×** (1.40–1.41) |
| does not help | eltwise, heavy compute per element | relu ×16 [32, 4096] | 1 | 284 990 | 275 595 | **1.03×** (1.03) | 444 208 | 422 956 | **1.05×** |
| does not help | eltwise, 64 Tensix cores, DRAM-bound | relu [2048, 4096] | 64 | 81 828 | 80 967 | **1.01×** (1.01) | 178 623 | 174 884 | **1.02×** (1.01–1.02) |
| helps | reduce, 8 flat tiles per row | [32, 8192] | 1 | 32 561 | 22 910 | **1.42×** (1.42) | 83 460 | 45 017 | **1.85×** |
| helps | reduce, 4 flat tiles per row, 16 tile-rows | [512, 4096] | 16 | 29 006 | 23 234 | **1.25×** (1.24–1.25) | 60 559 | 47 068 | **1.29×** (1.26–1.29) |
| measure | reduce, 1 flat tile per row | [32, 1024] | 1 | 6 297 | 7 593 | **0.83×** (0.83) | 15 470 | 14 292 | **1.08×** |
| does not help | reduce, full grid, DRAM-bound | [8192, 8192] | 110 BH / 64 WH | 633 672 | 644 546 | **0.98×** (0.98–0.99) | 1 380 275 | 1 380 107 | **1.00×** (1.00–1.01) |
| does not apply | reduce, W % 1024 != 0 | [·, 1536] | — | baseline only | refused | — | baseline only | refused | — |

WH B0 n150 reduce speedup by W and row count (sweep, N = 3): W = 1024: 1.08 / 1.05 / 1.02 / 0.99× at 1 / 16 / 64 / 64
(4 tile-rows each) Tensix cores; W = 2048: 1.16 / 1.20 / 1.02 / 1.01×; W = 4096: 1.39 / 1.30 / 1.07 / 1.02×;
W = 8192: 1.85 / 1.18 / 1.03 / 1.00×. Eltwise relu: W = 64: 1.18 / 1.16 / 1.12 / 1.00×; W = 1024: 1.39 / 1.29 /
1.13 / 1.03×; W = 4096: 1.59 / 1.42 / 1.00 / 1.02×.

BH p150b (sweep, N = 1, at 1 / 16 / 64 / 110 Tensix cores; H = 8192 is 2–3 tile-rows per Tensix core): reduce
W = 1024: 0.83 / 0.89 / 0.96 / 0.98×; W = 2048: 0.89 / 1.08 / 1.02 / 1.01×; W = 4096: 1.02 / 1.23 / 1.06 / 1.03×;
W = 8192: 1.42 / 1.18 / 0.99 / 0.98×. Eltwise relu: W = 64: 1.12 / 1.15 / 1.06 / 1.02×; W = 1024: 1.27 / 1.18 /
1.06 / 1.02×; W = 4096: 1.44 / 1.37 / 1.01 / 1.04×.

Reduce ablation, WH B0 n150 (sweep, N = 3, ns):

| [H, W] | Wf | baseline accumulate | baseline reduce_tile | flat accumulate row | flat accumulate interleaved | flat reduce_tile interleaved |
|---|---:|---:|---:|---:|---:|---:|
| [32, 1024] | 1 | 15 447 | 16 484 | 25 898 | 25 761 | **14 293** |
| [32, 2048] | 2 | 25 266 | 27 215 | 26 364 | 26 301 | **21 654** |
| [32, 4096] | 4 | 44 594 | 48 850 | 32 315 | **32 136** | 36 050 |
| [32, 8192] | 8 | 83 542 | 91 874 | 45 346 | **45 108** | 65 773 |
| [2048, 4096] | 4 | 189 822 | 186 930 | 196 504 | **176 448** | 176 676 |
| [8192, 8192] | 8 | 1 388 305 | 1 382 325 | 1 618 730 | **1 386 175** | 1 402 990 |

Reduce ablation, BH p150b (sweep, N = 3, ns; [8192, 8192] on 110 Tensix cores). Same datapath and read-order
choices win as on WH B0 n150; on one Tensix core `row` and `interleaved` are within 1%:

| [H, W] | Wf | baseline accumulate | baseline reduce_tile | flat accumulate row | flat accumulate interleaved | flat reduce_tile interleaved |
|---|---:|---:|---:|---:|---:|---:|
| [32, 1024] | 1 | 6 280 | 7 195 | 14 941 | 14 949 | **7 601** |
| [32, 2048] | 2 | 10 148 | 11 767 | 15 114 | 15 002 | **11 426** |
| [32, 4096] | 4 | 17 576 | 20 799 | **17 347** | 17 426 | 19 591 |
| [32, 8192] | 8 | 32 570 | 38 947 | **22 745** | 22 901 | 36 396 |
| [2048, 4096] | 4 | 85 188 | 86 101 | 90 866 | **80 940** | 81 263 |
| [8192, 8192] | 8 | 632 312 | 639 456 | 703 207 | **644 810** | 657 083 |

Not covered on interleaved DRAM: fp32 and W not a multiple of 32. L1-sharded inputs: next section.

## L1-sharded reduce — the regimes where the baseline is mostly padding

**Situation.** The input is `TensorMemoryLayout::HEIGHT_SHARDED` in L1, S sticks of W elements per Tensix core, and
each Tensix core normalizes its own shard (`y = x - mean_row(x)`; any per-row reduce + apply has the same structure).
A tilize path must stage the shard into 32-stick tile-rows: with **S < 32** most of a tile-row is zero rows, and
with **W < 32** most of every tile is zero columns. Every padded row or column is tilized, reduced, subtracted and
untilized like real data. A flat-tile path works on the S × W elements the shard actually holds.

**The three flat modes** (`flat_mode(W)`; the baseline is the same for all: copy the shard's sticks into the staging
tile-row, tilize, REDUCE_ROW mean, subtract, untilize, copy back):

| Mode | W | What `flat_tiles` does | Extra cost |
|---|---|---|---|
| `whole` | W % 1024 == 0 | The CBs **are** the shards (`cb_descriptor_from_sharded_tensor`, page = one flat tile): no copy, no staging. Per stick: sum its W / 1024 flat tiles, collapse to one scalar, subtract. | 32 reduce outputs per tile-row instead of 1 |
| `narrow` | divides 16 (8 or 16; a stick must be a multiple of 16 B) | The shard is S·W contiguous elements = S·W / 1024 flat tiles, read in place, each holding 1024 / W sticks. In a flat tile every stick lies in one row of the 32×32 tile, so `mean = Σ_j x_j @ S_j` (a 0/1 matrix with entries 1/W) puts the means of W flat tiles' 1024 sticks into one tile, and `x_j − mean @ E_j` (E_j = the 0/1 transpose) applies them. Needs S·W % 1024 == 0. | builds the 2W constant tiles S_j / E_j in L1 every launch (`flat_tiles` takes 6.6–7.1 µs at W = 8 and 11.4–12.5 µs at W = 16 up to 512 sticks per Tensix core on BH p150b, nearly flat in S; more on WH B0 n150, see below) |
| `padded` | anything else | Each stick is copied into ceil(W / 1024) flat-tile slots whose tail stays zero (zero-filled once; the same slots always hold the same position). No tilize, no 32-row padding. | (1024 · ceil(W / 1024)) / W times the elements per stick |

**Measured** (H / S Tensix cores on both boards, median, per-launch latency; BH p150b 11x10 = 110 Tensix cores,
1350 MHz, N = 3, [`report_l1_bh_p150b.md`](report_l1_bh_p150b.md); WH B0 n150 8×8 grid, 1000 MHz, N = 5,
[`report_l1_wh_n150.md`](report_l1_wh_n150.md); both reports hold more cells). † = asserted regime of
`test_row_major_flat_tiles_l1_regimes` (interleaved A/B, median of 7 trials per variant, both variants
correctness-checked first; the bound is derived from the value measured on the board the test runs on,
`perf_test_utils.check_regime`; [1024, 544] is `measure` on BH p150b, logged only). Parentheses: min–max of that
test's median over 3 runs, on each board.

| Regime | [H, W], S sticks per Tensix core | Tensix cores | BH p150b tilize_untilize ns | BH p150b flat_tiles ns | BH p150b speedup | WH B0 n150 tilize_untilize ns | WH B0 n150 flat_tiles ns | WH B0 n150 speedup |
|---|---|---:|---:|---:|---|---:|---:|---|
| helps: 1 stick per Tensix core, `whole` | [32, 4096], S = 1 † | 32 | 18 746 | 1 221 | **15.35×** (15.57–15.69) | 44 586 | 1 870 | **23.84×** (23.53–23.73) |
| helps | [64, 8192], S = 1 | 64 | 32 881 | 1 353 | **24.30×** | 82 243 | 2 281 | **36.06×** |
| helps | [256, 4096], S = 4 † | 64 | 18 967 | 2 537 | **7.48×** (7.47–7.49) | 45 127 | 4 340 | **10.40×** (10.39–10.44) |
| helps | [512, 2048], S = 8 | 64 | 12 119 | 2 959 | **4.10×** | 26 876 | 5 147 | **5.22×** |
| full tile-row: only the conversion is saved | [2048, 2048], S = 32 † | 64 | 13 428 | 9 194 | 1.46× (1.46) | 30 448 | 16 604 | 1.83× (1.83–1.84) |
| | [8192, 1024], S = 128 | 64 | 21 637 | 19 404 | 1.12× | 52 494 | 33 660 | 1.56× |
| helps: narrow sticks, many per Tensix core | [65536, 8], S = 1024 † | 64 | 35 419 | 7 719 | **4.59×** (4.60–4.61) | 63 045 | 16 692 | **3.78×** (3.78) |
| | [32768, 8], S = 512 | 64 | 18 621 | 7 099 | 2.62× | 32 512 | 15 692 | 2.07× |
| | [131072, 16], S = 2048 | 64 | 68 924 | 16 350 | **4.22×** | 124 890 | 34 632 | **3.61×** |
| | [32768, 16], S = 512 | 64 | 18 613 | 12 503 | 1.49× | 32 557 | 28 324 | 1.15× |
| does not help *here*: narrow, few sticks (the S_j / E_j build dominates this cheap baseline) | [8192, 8], S = 128 | 64 | 6 004 | 6 639 | **0.90×** | 9 655 | 14 959 | **0.65×** |
| | [8192, 16], S = 128 † | 64 | 6 020 | 11 628 | **0.52×** (0.51–0.52) | 9 688 | 26 838 | **0.36×** (0.36) |
| helps: `padded`, 1 stick per Tensix core | [64, 544], S = 1 † | 64 | 5 199 | 1 308 | **3.97×** (3.95–4.00) | 12 959 | 2 052 | **6.32×** (6.20–6.24) |
| | [64, 1056], S = 1 | 64 | 7 553 | 1 592 | **4.74×** | 21 112 | 2 515 | **8.39×** |
| | [64, 96], S = 1 | 64 | 2 249 | 1 284 | 1.75× | 3 509 | 1 992 | 1.76× |
| crossover on BH p150b; still helps on WH B0 n150 | [1024, 544], S = 16 † | 64 | 5 784 | 5 756 | 1.00× (0.99) | 13 979 | 9 539 | **1.47×** (1.46–1.47) |
| does not help: `padded`, W = 96, a quarter tile-row | [512, 96], S = 8 | 64 | 2 364 | 3 383 | 0.70× | 3 753 | 5 260 | 0.71× |
| does not help: `padded`, a full tile-row | [2048, 544], S = 32 | 64 | 6 217 | 10 483 | **0.59×** | 15 201 | 17 558 | **0.87×** |
| | [2048, 96], S = 32 † | 64 | 3 133 | 10 456 | **0.30×** (0.29–0.30) | 4 765 | 16 502 | **0.29×** (0.29) |

**Reading of the result** (same verdicts on both boards except [1024, 544]):
- **The win is the padding, not the conversion.** At S = 32 (no zero rows) the `whole` mode saves only the
  tilize / untilize (1.12–1.46× BH p150b, 1.56–1.83× WH B0 n150, the same size as the DRAM cases above). At S = 1
  the baseline does 32× the work the shard needs and the lever gains 15–24× (BH p150b) / 24–36× (WH B0 n150).
- **WH B0 n150's gains are larger where the baseline pads most.** Each padded tile's tilize / reduce / untilize
  costs more ns on WH B0 n150 (1000 MHz), so its baseline grows by more than its `flat_tiles` does (compare the
  ns columns at S = 1 and at W = 544 / 1056).
- **`padded` trades row padding for column padding.** A stick of W = 544 in a 1024-element flat tile wastes 47%;
  the baseline's tile-row wastes (32 − S) / 32. The crossover is near S = 16 at W = 544 and between S = 1 and 8 at
  W = 96 on BH p150b; on WH B0 n150 it lies between S = 16 and 32 at W = 544, and between S = 1 and 8 at W = 96.
- **`narrow` has a fixed cost per launch** (2W constant tiles built by the reader: one NoC zero-fill plus 32
  stores per tile) and then wins by 32 / W-fold less work per stick; it pays from ~150 sticks per Tensix core at
  W = 8 and ~300 at W = 16 on BH p150b **in this example**, whose baseline is a cheap single-step reduce. On WH
  B0 n150 that per-launch build costs more — `flat_tiles` takes 15.0–16.7 µs at W = 8 and 26.6–34.6 µs at W = 16,
  nearly flat in S — so it pays only from between 128 and 512 sticks per Tensix core at W = 8 and from ~512 at
  W = 16. That is not a threshold: in a per-row reduce + apply op on `WIDTH_SHARDED` / `BLOCK_SHARDED` shards, the
  tilize path also carries the padding through a cross-core combine, so its baseline costs more per stick and the
  crossover moves to fewer sticks. Measure on your op against its own tilize path.
  The same per-core step serves a `WIDTH_SHARDED` / `BLOCK_SHARDED` shard whose width divides 16, before the
  cross-core combine (see `tensix_all_reduce*` for the combine).
- **Zero-filling L1 with RISC-V word stores is slow**: a first version of this example zeroed its staging CBs that
  way and both variants were several times slower. `Noc::async_write_zeros` +
  `write_zeros_l1_barrier` (a NoC loopback) is what the numbers above use.

## Run the regimes and the predefined sweeps (regenerate the reports)
Interleaved DRAM regimes (asserted on BH p150b and WH B0 n150, logged on any other board):
```bash
scripts/run_safe_pytest.sh --run-all \
    tests/ttnn/unit_tests/operations/examples/test_row_major_flat_tiles.py::test_row_major_flat_tiles_regimes
```
L1-sharded regimes († above; asserted on BH p150b and WH B0 n150, logged on any other board):
```bash
scripts/run_safe_pytest.sh --run-all \
    tests/ttnn/unit_tests/operations/examples/test_row_major_flat_tiles.py::test_row_major_flat_tiles_l1_regimes
```
L1-sharded sweep (`RMFT_L1_CELLS="H:W:S,..."` replaces the cells). On WH B0 n150 this regenerates
`report_l1_wh_n150.md` (N = 5); on BH p150b, `report_l1_bh_p150b.md` was written with `RMFT_TRIALS=3` and that path:
```bash
RMFT_SWEEPS=1 RMFT_TRIALS=5 RMFT_L1_REPORT=ttnn/ttnn/operations/examples/row_major_flat_tiles/report_l1_wh_n150.md \
    scripts/run_safe_pytest.sh --run-all \
    tests/ttnn/unit_tests/operations/examples/test_row_major_flat_tiles.py::test_row_major_flat_tiles_l1_device_perf
```
Interleaved DRAM sweep:
The sweep is opt-in (`RMFT_SWEEPS=1`; the CLI sets it) and writes a report only to the path in `RMFT_REPORT`. On WH
B0 n150 this regenerates `report_wh_n150.md` (N = 3); on BH p150b, `report_bh_p150b.md` was written with the default
`RMFT_TRIALS=1` (the ablation always takes N = 3) and that path:
```bash
RMFT_SWEEPS=1 RMFT_TRIALS=3 RMFT_REPORT=ttnn/ttnn/operations/examples/row_major_flat_tiles/report_wh_n150.md \
    scripts/run_safe_pytest.sh --run-all \
    tests/ttnn/unit_tests/operations/examples/test_row_major_flat_tiles.py::test_row_major_flat_tiles_device_perf
```

## Code
`program_descriptor_with_inline_kernels.py`: `_ELTWISE_COMPUTE` (`if constexpr (flat)`: one `eltwise_chain` on the
staged pages vs `tilize` → chain → `untilize`); `_REDUCE_BASELINE_COMPUTE` (tilize, `reduce_mean` REDUCE_ROW, `sub`
COL broadcast, untilize) vs `_REDUCE_FLAT_COMPUTE` (`reduce_mean` / `reduce` REDUCE_SCALAR with
`ReduceInputBlockShape::of(1, Wf, RB)` — one batch per row — then `sub` with `BroadcastDim::Scalar` and
`InputTileMapping::Col` over `grid(RB, Wf)`); `_READER` / `_WRITER` mode 0 (32 stick pieces) vs mode 1 (RB whole
sticks, one 2 KB transfer per flat tile, `order`); `flat_tiles_applicable()`, `resolve_reduce_algo()`,
`rows_per_block()`, `cb_tiles()`.

L1-sharded: `_create_l1_program_descriptor()`; `_L1_READER` / `_L1_WRITER` mode 0 (stage into a zeroed tile-row),
mode 1 (the CB is the shard, `_tile_page_cb`), mode 2 (padded flat-tile slots); `_REDUCE_NARROW_COMPUTE`
(`matmul_tiles` with the S_j / E_j tiles the reader builds, then `sub_tiles`); `flat_mode()`,
`l1_sharded_memory_config()`, `narrow_matrices()` (the S_j / E_j layout, host side).
