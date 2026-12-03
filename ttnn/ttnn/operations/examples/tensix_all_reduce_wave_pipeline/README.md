# tensix_all_reduce_wave_pipeline — a reduce-scatter exchange between compute steps, one-shot vs pipelined in waves

**Problem type:** cross-core communication  ·  **Concept(s):** overlapping a cross-core exchange with the compute on either side of it (waves + a non-blocking poll loop)
**Blackhole numbers:** `bh-50-special-adamjanovic-for-reservation-188663` · BH p150b 11×10 = 110 Tensix cores · fw 19.7.0 · 1350 MHz
**Wormhole B0 numbers:** `bgd-lab-22-special-adamjanovic-for-reservation-165935` · WH B0 n150 · 1000 MHz ([`report_wh_n150.md`](report_wh_n150.md))

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
A group of Tensix cores each holds part of every tile-row. Each core reduces its part of a row, the group
combines the partials (reduce-scatter: the row's owner sums them, then all-gathers the total), and each core
applies the total back to its tiles. Written the obvious way, the block's compute finishes, then the whole
exchange runs, then the apply step starts: the NoC is idle during compute and compute is idle during the
exchange. When both take similar time, about half the kernel is waiting.

## What this isolates — and how
- **Concept:** the schedule of the exchange relative to compute — one exchange per block vs. one per wave of
  tile-rows, with every exchange step driven from a non-blocking poll loop.
- **Isolation setup:** Tensix ↔ Tensix NoC with real compute on both sides (the overlap IS the concept). Inputs
  and outputs are L1 shards (no DRAM); the arithmetic is eltwise adds (row partial = sum of the row's tiles,
  total = sum of the group's partials, y = x + total). Both variants run the same three kernels with the same
  arithmetic in the same order — their outputs are bit-identical — and differ only in the wave count.
- **Why it's kernel-level:** how the exchange is cut and sequenced against compute is the kernel author's choice.

## The methods being compared
| Variant | What it does | Why it should differ |
|---|---|---|
| `one_shot` *(baseline)* | All row partials → exchange the whole block → apply all rows. | — |
| `waves` | Rows split into `--waves` waves. Compute does all partials (wave order), then its owned sums, then applies wave by wave as totals land; the reader sends wave k while wave k+1 is summed. One semaphore pair per wave. | The exchange of early waves hides under the compute of later ones, on both sides of the exchange. Each extra wave costs a semaphore round, so tiny waves lose. |

## CLI — measure your own shapes/params
```bash
python -m ttnn.operations.examples.tensix_all_reduce_wave_pipeline [options]
```

| Flag | Type | Default | Meaning |
|---|---|---|---|
| `--waves` | int… | `1 2 4 8` | wave counts compared against `one_shot` (max 8); counts the geometry cannot split evenly are skipped |
| `--rows` | int | *(default cases)* | tile-rows per Tensix core |
| `--width-tiles` | int | `4` | tiles per tile-row per Tensix core |
| `--group-size` | int | `8` | Tensix cores per group, along a grid row |
| `--num-groups` | int | `8` | groups, one per grid row |
| `--trials` | int | `1` | measured launches per method; raise to 3 only if a number looks implausible |
| `--kernel-iters` | int | `1` | all-reduces inside one launch — **1 = per-launch latency; large = steady state** |
| `--report` | path | *(print only)* | also write the Markdown report |

```bash
# your geometry: 16 tile-rows x 8 tiles per Tensix core, 1 / 2 / 4 waves
python -m ttnn.operations.examples.tensix_all_reduce_wave_pipeline --rows 16 --width-tiles 8 --waves 2 4
```

## Measured result
*Illustrative — see the **Blackhole numbers** stamp; re-run the CLI for your box.* 8 groups × 8 Tensix cores =
64 Tensix cores, group = one grid row, N = 3 (median), kernel-iters = 1. Full table: `report.md`.

```
tensix_all_reduce_wave_pipeline   box=bh-50-...-188663  arch=BH  grid=11x10  clock=1350MHz  N=3  kernel-iters=1
  cores=64  tile-rows x tiles=32x4   method=one_shot  ...  22024 ns  ✓
  cores=64  tile-rows x tiles=32x4   method=waves=4   ...  16019 ns  ✓  → 1.37×
  cores=64  tile-rows x tiles=8x16   method=waves=4   ...  11896 ns  ✓  → 1.16× (one_shot 13801)
  cores=64  tile-rows x tiles=8x1    method=waves=4   ...   5916 ns  ✓  → 0.93× (one_shot 5476)
```

**Reading of the result:** with 128 tiles per Tensix core the exchange is a large fraction of the kernel, and
4 waves hide most of it (1.37×). The gain needs work inside each wave: at 2 tiles per wave the per-wave
semaphore round costs more than it hides, and at one tile-row per wave a single owner takes the whole wave's
incast.

## When it helps / when it does not
Measured by `test_tensix_all_reduce_wave_pipeline_regimes` (asserts the direction on each board it has a number
for) and the sweep. BH p150b 11×10 rows: the two regimes are the regime test's median over 3 passes (7
interleaved trials each; speedup = min–max of the passes); the rest come from the BH sweep
([`report.md`](report.md), N = 3). WH B0 rows: the two regimes are the regime test's median over 10 runs (7
interleaved trials each); the rest come from the WH sweep ([`report_wh_n150.md`](report_wh_n150.md), N = 3).

| Regime | Condition | Geometry per Tensix core | Baseline ns | Lever ns | Speedup | Trials | Board |
|---|---|---|---|---|---|---|---|
| helps | ≥ 16 tiles per wave | 32 tile-rows × 4 tiles, 4 waves | 21 928 | 16 184 | 1.35–1.36× | 7 × 3 passes | BH p150b 11×10 |
| helps | ≥ 16 tiles per wave, few rows | 8 × 16, 4 waves | 13 801 | 11 896 | 1.16× | 3 | BH p150b 11×10 |
| does not help | 2 tiles per wave | 8 × 1, 4 waves | 5 416 | 5 885 | 0.91–0.93× | 7 × 3 passes | BH p150b 11×10 |
| does not help | 1 tile per wave | 8 × 1, 8 waves | 5 476 | 8 326 | 0.66× | 3 | BH p150b 11×10 |
| does not help | 1 tile-row per wave | 8 × 16, 8 waves | 13 801 | 13 474 | 1.02× | 3 | BH p150b 11×10 |
| helps | ≥ 16 tiles per wave | 32 tile-rows × 4 tiles, 4 waves | 47 342 | 40 375 | 1.17× | 7 × 10 runs | WH B0 n150 |
| helps | ≥ 16 tiles per wave, few rows | 8 × 16, 4 waves | 25 856 | 21 732 | 1.19× | 3 | WH B0 n150 |
| does not help | 2 tiles per wave | 8 × 1, 4 waves | 10 527 | 11 791 | 0.89× | 7 × 10 runs | WH B0 n150 |
| does not help | 1 tile per wave | 8 × 1, 8 waves | 10 524 | 14 679 | 0.72× | 3 | WH B0 n150 |
| helps (WH) | 1 tile-row per wave | 8 × 16, 8 waves | 25 856 | 22 086 | 1.17× | 3 | WH B0 n150 |

Helps: each wave's exchange travels under the next wave's compute. Stops paying when a wave carries too
little compute to cover its semaphore round, or so few rows that one owner serializes the wave. WH B0 n150:
the same direction for every row except one tile-row per wave — 8 × 16 at 8 waves still gains 1.17× on WH
(1.19× at 4 waves), so the one-owner loss seen on BH does not appear there. At 32 × 4 the WH gain is smaller
(1.10× / 1.16× / 1.22× at 2 / 4 / 8 waves, BH 1.24× / 1.37× / 1.36×) and keeps growing to 8 waves.

## Run the predefined sweep (regenerates `report.md`)
```bash
EXAMPLES_SWEEPS=1 WP_TRIALS=3 WP_REPORT=ttnn/ttnn/operations/examples/tensix_all_reduce_wave_pipeline/report.md \
  scripts/run_safe_pytest.sh tests/ttnn/unit_tests/operations/examples/test_tensix_all_reduce_wave_pipeline.py
```
The WH B0 n150 sweep is [`report_wh_n150.md`](report_wh_n150.md) (same command, `WP_REPORT=.../report_wh_n150.md`).

## Code
`program_descriptor_with_inline_kernels.py`:
- `_EXCHANGE_KERNEL` (reader) — the poll loop. Four non-blocking steps in priority order: hand a wave's
  totals to compute (`try_push_result`), hand an owner's gathered partials to compute (`try_push_gather`), send
  a wave's partials to its owners (`try_send`), all-gather an owner's summed rows (`try_allgather`).
- `_COMPUTE_KERNEL` — the wave order: all partials, owned sums per wave, apply per wave.
- `wave_plan()` — tile-rows per wave and per owner; `one_shot` is the same kernels with one wave.
