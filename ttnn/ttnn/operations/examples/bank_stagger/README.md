# bank_stagger — bank-de-clustered issue order

**Problem type:** data movement below the ceiling: contention  ·  **Concept(s):** DRAM bank contention — per-core rotation of the issue order
**Measured on:** BH p150b 11x10 = 110 Tensix cores, 8 DRAM banks, 1350 MHz (`bh-50-special-adamjanovic-for-reservation-188663`, [`report.md`](report.md)) · WH B0 n150 (`bgd-lab-22-special-adamjanovic-for-reservation-180289`, [`report_wh_n150.md`](report_wh_n150.md))

> Reading order: [`../master.md`](../master.md) → **this file** → run the CLI, and read the code only if you need to.

## The problem
DRAM is split into banks (8 on Blackhole, 12 on Wormhole). If every core walks its data in the same
order and that data lines up on the banks, the whole grid reads one bank at a time while the others
wait. Across the op the load is spread evenly over the banks; at any one moment it sits on one.

The example uses a width-sharded DRAM source with one shard per bank, so each column block *is* one
bank. Every core walks its column blocks in the same order:

```
block step       0        1        2    ...
core 0 reads   shard 0  shard 1  shard 2
core 1 reads   shard 0  shard 1  shard 2
bank             0        1        2         <- the whole grid on one bank per block
```

## The fix — one compile-time switch
Each core starts its walk at a different block (`core % n_w`) and wraps around, so at every step the
cores are spread over all banks. Same transactions, sizes and L1 addresses; only the order changes.
`stagger_blocks` is a compile-time flag in the reader and writer — off compiles the plain in-order
loop, so you can flip it per call and check whether it pays on your shape.

```python
from ttnn.operations.examples.bank_stagger import bank_stagger
out = bank_stagger(x, stagger_blocks=True, chunk_wt=4)
```

The op is a real layout conversion (`ROW_MAJOR` width-sharded DRAM → `TILE` interleaved DRAM), work units of
32 rows × `chunk` tiles, one or two tile-rows per Tensix core (8 or 16 blocks with 8 DRAM banks on BH, 12 or 24 with 12 on
WH B0 n150).

## Measured result
*BH p150b 11x10 = 110 Tensix cores, one launch; median of 5 trials × 10 launches. Full table in
[`report.md`](report.md).*

```
  shape       read B  blocks/core   none ns  stagger ns  speedup   saved
  3520x1024      256       8         101138      77137    1.31x     24 µs
  7040x1024      256      16         193286     160399    1.21x     33 µs
  3520x4096     1024       8         185780     157211    1.18x     29 µs
  7040x4096     1024      16         355180     315957    1.12x     39 µs
```

The **relative gain decreases as blocks per core increase** in these measurements: doubling from
8 to 16 blocks reduces speedup from 1.31× to 1.21× at 256 B reads, and from 1.18× to 1.12× at
1024 B reads. Total time saved increases (24 → 33 µs and 29 → 39 µs), but the workload doubles,
so savings per unit of work decrease. The benefit is stronger for the shorter workloads tested;
do not extrapolate the 8-block speedups to workloads with many blocks per core. These measurements
do not establish why the relative gain weakens or whether it eventually disappears.

## Interleaved source — row stagger (`stagger_rows`)
Interleaved DRAM puts row `r` in bank `r % num_banks`. Two splits start every core on the same bank:

- **Width blocking:** cores read the same 32 rows at different width offsets.
- **Height blocking on Blackhole:** each core's rows start at `32·k`, and `32·k % 8 == 0`.

`stagger_rows` starts core k at row `k % 32` inside each block and wraps (`variant rows`).

```
  shape       split   read B  blocks/core  none ns  rows ns  speedup  saved
  32x7040     width     128       1          7372     7080   1.04x    0.3 µs
  32x56320    width    1024       1         18876    17959   1.05x    0.9 µs
  3520x512    height   1024       1         18305    17812   1.03x    0.5 µs
  128x56320   width    1024       4         66088    65530   1.01x    0.6 µs
```

The gain shrinks as the work per core grows: the time saved stays roughly flat (~0.3–0.9 µs)
while the total time grows. These measurements do not establish why. Full table in
[`report.md`](report.md).

## Where else it applies
The same fix — start each core at a different index — applies wherever the cores' data lines up on
the banks and they walk it in the same order:

- **Writes** into a width-sharded DRAM output, or of consecutive tile pages whose count is a multiple
  of the bank count: every core starts writing on the same bank. Rotate the write order.

## When it helps / when it does not
**Rule:** rotate each Tensix core's block order (`stagger_blocks`) when the source is width-sharded with one shard
per DRAM bank and every Tensix core walks the blocks in the same order: **~1.3× at 256 B reads and ~1.2× at
1024 B with one tile-row per Tensix core** (blocks per Tensix core = DRAM banks: 8 on BH, 12 on WH B0 n150),
shrinking as blocks per Tensix core grow (~1.1–1.2× at two tile-rows). On an interleaved source the row rotation
(`stagger_rows`) is worth only 1.03–1.05× with one block per Tensix core on BH (1.00–1.03× on WH B0 n150) and
~1.0× with several. Measured on BH p150b 11x10 = 110 Tensix cores (8 DRAM banks) and WH B0 n150 (12 DRAM banks)
with the same verdicts. bf16 layout conversion (`ROW_MAJOR` DRAM → `TILE` interleaved DRAM), full grid; baseline =
`none`, lever = `stagger` or `rows`. Each board's shapes come from the auto sizing (one shard per DRAM bank, one or
two tile-rows per Tensix core on its grid: 110 / 64 tile-rows); on WH B0 n150 (64 Tensix cores, 12 DRAM banks) that
gives `2048×1536`, `4096×1536`, `2048×6144` and `4096×6144`.

| Regime (same definition on every board) | WH B0 n150 · 8×8 = 64 Tensix cores | BH p150b · 11×10 = 110 Tensix cores |
|---|---|---|
| **Helps:** width-sharded source, 256 B reads, 1 tile-row per Tensix core (`stagger`) | `2048×1536` (12 blocks): 104 876 → 81 242 ns **1.29×** (regime test 1.28–1.29×) | `3520×1024` (8 blocks): 101 138 → 77 137 ns **1.31×** (regime test 1.33×) |
| **Helps:** width-sharded source, 1024 B reads, 1 tile-row per Tensix core (`stagger`) | `2048×6144` (12 blocks): 409 364 → 350 791 ns **1.17×** (regime test 1.15–1.16×) | `3520×4096` (8 blocks): 185 780 → 157 211 ns **1.18×** (regime test 1.18–1.19×) |
| **Gain shrinks:** width-sharded, 256 B reads, 2 tile-rows per Tensix core (`stagger`) | `4096×1536` (24 blocks): 202 630 → 172 244 ns **1.18×** (regime test 1.15–1.16×) | `7040×1024` (16 blocks): 193 286 → 160 399 ns **1.21×** (regime test 1.20–1.21×) |
| **Gain shrinks:** width-sharded, 1024 B reads, 2 tile-rows per Tensix core (`stagger`) | `4096×6144` (24 blocks): 766 042 → 685 434 ns **1.12×** | `7040×4096` (16 blocks): 355 180 → 315 957 ns **1.12×** |
| **Does not help:** width-sharded source, row rotation (`rows`) | all 4 shapes above: **0.99–1.01×** (regime test, 256 B: 0.98–0.99×) | all 4 shapes above: **0.99–1.00×** (regime test, 256 B: 0.99×) |
| **Small:** interleaved source, width blocking, 128 B reads, 1 block per Tensix core (`rows`) | `32×4096`: 5 050 → 5 034 ns **1.00×** | `32×7040`: 7 372 → 7 080 ns **1.04×** |
| **Small:** interleaved source, width blocking, 1024 B reads, 1 block (`rows`) | `32×32768`: 25 436 → 24 800 ns **1.03×** | `32×56320`: 18 876 → 17 959 ns **1.05×** |
| **Small:** interleaved source, height blocking, 1024 B reads, 1 block (`rows`) | `2048×512`: 24 504 → 24 334 ns **1.01×** | `3520×512`: 18 305 → 17 812 ns **1.03×** |
| **Does not help:** interleaved source, 4 blocks per Tensix core (`rows`) | not measured | `128×56320`: 66 088 → 65 530 ns **1.01×** |
| **Does not help:** interleaved source, block rotation (`stagger`) | the 3 shapes above: **1.00–1.01×** (regime test, height: 1.00–1.01×) | the 3 shapes above: **0.99–1.00×** (regime test, height: 0.99–1.00×) |
| **Boundary** | width-sharded: still 1.12× at 24 blocks per Tensix core; interleaved: ≤ 1.03× at 1 block | width-sharded: still 1.12× at 16 blocks per Tensix core; interleaved: 1.01× at 4 blocks |

**Why the boards differ:** the bank conflict is not an 8-DRAM-bank effect. WH B0 n150, with 12 DRAM banks
(12 shards, so 12 blocks per tile-row), gains about the same on width-sharded sources as BH p150b with 8 (regime
test: 1.28–1.29× vs 1.33× at 256 B reads, 1.15–1.16× vs 1.18–1.19× at 1024 B). The interleaved `rows` gains, already
small on BH (1.03–1.05×), are ~null there (1.00–1.03×); the height-blocking alignment argument (`32·k % 8 == 0`)
does not hold as stated with 12 DRAM banks.

- **Helps** when the source is width-sharded with one shard per DRAM bank and each Tensix core has few blocks:
  without the rotation the whole grid reads one DRAM bank per block step, and starting Tensix core k at block
  `k % n_w` spreads the same requests over all DRAM banks (8 on BH, 12 on WH B0 n150).
- **Gain shrinks** as blocks per Tensix core grow: doubling 8 → 16 blocks cuts the speedup from 1.31× to 1.21×
  (256 B) and 1.18× to 1.12× (1024 B) on BH p150b; total time saved grows (24 → 33 µs, 29 → 39 µs) but less than
  the work does; on WH B0 n150 (12 → 24 blocks) 1.29× → 1.18× and 1.17× → 1.12×. Do not extrapolate the
  one-tile-row speedups.
- **Does not help** on an interleaved source once each Tensix core has several blocks: `rows` saves only
  ~0.3–0.9 µs whatever the work, so at four blocks per Tensix core it is 1.01×. These measurements do not
  establish why the saving stays flat.

*How measured:* `DEVICE KERNEL DURATION [ns]`, variants interleaved per trial, median of trials; every variant
checked bit-exact first. Regimes: `test_bank_stagger_regimes` (shapes sized like the auto cases, 5 alternated
trials per variant), asserted against the number measured on each architecture, on the Tensix-core counts it
was measured on (BH 110, WH B0 64). The shapes scale with the grid, so on another count (a larger BH grid, WH
8×7) the regime runs a DRAM contention nobody measured and is logged, not asserted.
- **BH p150b 11x10:** `test_bank_stagger_device_perf` (auto-sized cases), 5 trials × 10 launches,
  `kernel-iters=1` ([`report.md`](report.md)); the 4-block interleaved row from the same test with
  `BS_CASES=128x56320x16il`; regime ranges = min–max of 3 runs of `test_bank_stagger_regimes`.
  `bh-50-special-adamjanovic-for-reservation-188663`, 1350 MHz.
- **WH B0 n150:** `test_bank_stagger_device_perf` (auto-sized cases), 5 trials × 10 launches, `kernel-iters=1`
  ([`report_wh_n150.md`](report_wh_n150.md)); regime ranges = min–max of 3 runs of `test_bank_stagger_regimes`.
  `bgd-lab-22-special-adamjanovic-for-reservation-180289`.

Reproduce: `scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_bank_stagger.py::test_bank_stagger_device_perf`
· regimes: `scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_bank_stagger.py::test_bank_stagger_regimes`

## Run it
```bash
# the four shapes above, sized to the grid
python -m ttnn.operations.examples.bank_stagger

# your shape: HxWxCHUNK, split into one shard per DRAM bank
python -m ttnn.operations.examples.bank_stagger --cases 14080x1024x4

# interleaved source: add the il suffix
python -m ttnn.operations.examples.bank_stagger --variant none,rows --cases 32x56320x16il,3520x512x16il
```

Other flags: `--variant` (`none`, `stagger`, `rows`), `--trials` (default 5, median reported), `--launches`
(10 per trial), `--kernel-iters K` (repeat the work K times inside one launch), `--report PATH`.

```bash
scripts/run_safe_pytest.sh --run-all tests/ttnn/unit_tests/operations/examples/test_bank_stagger.py
```
