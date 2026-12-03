# double_buffer — measured report

| stamp | value |
|---|---|
| box | `bgd-lab-t3003-special-mstaletovic-for-reservation-40918` |
| arch | Wormhole B0 (8×8 compute grid, DRAM grid 12×1) |
| commit | `bf5ebe7aacb` |
| date | 2026-07-09 |
| metric | `DEVICE KERNEL DURATION [ns]`, read **in-process** (`ttnn.ReadDeviceProfiler` + `ttnn.get_latest_programs_perf_data`) |
| method | 5 warmup + 20 timed launches per case, flush-bracketed, on-device duration averaged; whole matrix in one device session |
| GB/s | read+write DRAM traffic (`2 × tiles × tile_bytes`) ÷ device kernel time; `bytes/ns == GB/s`. `tile_bytes` is read back from the tensor (`buffer_aligned_page_size`), never hard-coded |

> Numbers are illustrative of the *effect*, not a CI bound — single-box, single-arch.
> Re-run `python -m ttnn.operations.examples.double_buffer` to measure your own params.
> A different arch (e.g. Blackhole) should be appended as a new block, not overwritten.

The theme is one thing: **how many bytes you keep in flight on the NoC** decides whether the
pipeline is latency-bound (NoC mostly idle) or bandwidth-bound (NoC saturated). Three kernel-level
levers move bytes-in-flight, all swept here with the eltwise compute held light (one relu):
- **`block`** — async reads/writes issued per barrier (more transactions in flight). `block=1` = trap.
- **`variant`** — CB depth: `single_buffered` (1×block) vs `double_buffered` (2×block); double lets the
  reader run ahead so the read (NoC0) and write (NoC1) streams overlap.
- **transfer size** — bytes per tile, set by dtype: bfloat8_b 1088 B, bfloat16 2048 B, float32 4096 B
  (more bytes per transaction). Kernels are byte-identical; only CT args + CB sizes change.
`vs trap` is relative to `block=1, single_buffered` at that dtype.

## Config A — 1 core, `shape=(512,512)`, **bfloat16** (256 tiles, 2048 B/tile, 1.05 MB traffic) — the block × depth curve

```
    block  variant             ns/op     GB/s   vs trap
        1  single_buffered   162383.5      6.5   (trap)
        1  double_buffered   131362.6      8.0   1.24x
        2  single_buffered   110781.6      9.5   1.47x
        2  double_buffered    81445.6     12.9   1.99x
        4  single_buffered    93567.5     11.2   1.74x
        4  double_buffered    58512.8     17.9   2.78x   <- best
        8  single_buffered    84773.6     12.4   1.92x
        8  double_buffered    59048.9     17.8   2.75x
       16  single_buffered    81337.6     12.9   2.00x
       16  double_buffered    60138.7     17.4   2.70x
       32  single_buffered    80793.8     13.0   2.01x
       32  double_buffered    62310.9     16.8   2.61x
```

## Config B — transfer size, 1 core, `shape=(512,512)` — bigger transactions hit higher bandwidth

**bfloat8_b** (256 tiles, 1088 B/tile, 0.56 MB traffic):
```
    block  variant             ns/op     GB/s   vs trap
        1  single_buffered   141666.8      3.9   (trap)
        1  double_buffered   121852.3      4.6   1.16x
        4  single_buffered    85090.4      6.5   1.66x
        4  double_buffered    56866.9      9.8   2.49x   <- best
        8  double_buffered    57191.7      9.7   2.48x
       32  single_buffered    70506.8      7.9   2.01x
       32  double_buffered    59221.0      9.4   2.39x
```

**float32** (256 tiles, 4096 B/tile, 2.10 MB traffic):
```
    block  variant             ns/op     GB/s   vs trap
        1  single_buffered   190214.4     11.0   (trap)
        1  double_buffered   162457.5     12.9   1.17x
        4  single_buffered   118128.5     17.8   1.61x
        4  double_buffered    82737.4     25.3   2.30x
        8  single_buffered   110800.5     18.9   1.72x
        8  double_buffered    66231.7     31.7   2.87x   <- best
       16  double_buffered    68405.8     30.7   2.78x
       32  double_buffered    72717.3     28.8   2.62x
```

Best achieved bandwidth scales with the transaction size: **9.8 (bfp8) → 17.9 (bf16) → 31.7 (fp32)
GB/s** — roughly linear in `tile_bytes`, because a larger transfer amortizes fixed per-transaction
NoC/DRAM latency. But best *wall time* goes the other way (56.9 → 58.5 → 66.2 µs): fp32 moves 2× the
bytes of bf16 for the same tiles, so it is slower despite the higher bandwidth. The fastest bytes are
the ones you don't move — a smaller dtype wins on latency, a bigger one on per-transaction efficiency.

## Config C — 64 cores, `shape=(2048,2048)`, bfloat16 (4096 tiles, 16.78 MB traffic) — bandwidth-bound

```
    block  variant             ns/op     GB/s   vs trap
        1  single_buffered    87915.8    190.8   (trap)
        1  double_buffered    88400.2    189.8   0.99x
        4  single_buffered    91532.0    183.3   0.96x
        4  double_buffered    90117.1    186.2   0.98x
        8  double_buffered    90778.7    184.8   0.97x
       32  single_buffered    95665.2    175.4   0.92x
       32  double_buffered    91686.1    183.0   0.96x
```

## Config D — extended block sweep, 1 core, `shape=(1024,1024)` (1024 tiles), double_buffered — the plateau

Batching past ~4 outstanding reads does **not** keep helping; each dtype hits a flat ceiling set by
its transfer size (block=256 double-buffered OOMs L1, so that is also the practical cap on `block`):

```
    block   bfloat8_b (1088 B)   bfloat16 (2048 B)   float32 (4096 B)
        4        10.0 GB/s            18.3 GB/s          25.8 GB/s
        8        10.0 GB/s            18.3 GB/s          32.9 GB/s   <- fp32 ceiling
       16        10.0 GB/s            18.2 GB/s          32.7 GB/s
       32         9.9 GB/s            18.0 GB/s          32.1 GB/s
       64         9.8 GB/s            17.7 GB/s            —  (L1)
```

Dividing GB/s by tile bytes gives a **near-constant ~8–9 M tile-transactions/s** at the ceiling
(bfp8 9.2 M/s, bf16 8.9 M/s, fp32 8.0 M/s ≈ 110–125 ns per completed transaction). So a single core
is **transaction-rate-limited**, and **achieved GB/s ≈ transaction-rate × bytes-per-transaction**.
bf16 caps near **18 GB/s** and bfp8 near **10** no matter how big the block; only fp32's 4096 B tile
reaches ~**33 GB/s**. To push bf16 to ~32 GB/s on one core you must make each NoC transaction bigger
(coalesce multiple bank-contiguous tiles per read), not issue more of them.

## Findings
- **`block=1` (one read, then a barrier) is the trap** — it pins the pipeline to DRAM *latency*.
  On one core, bf16: 6.5 GB/s, 162 µs — the worst cell in the matrix.
- **Batching reads helps only up to ~4 outstanding, then plateaus.** Verified flat from `block=4` to
  `block=64` (bf16 double: 18.3 → 17.7 GB/s). Past ~4 you are transaction-rate-bound, not
  latency-bound, so more outstanding reads buy nothing; a bigger block only spends more L1 and slightly
  coarsens the hand-off. Sweet spot ~4–8.
- **Double buffering compounds and raises the ceiling.** Best cell is `block=4, double_buffered`:
  **17.9 GB/s, 2.78× vs the trap** (bf16) — the single-core NoC limit for a 2 KB transaction.
- **The single-core ceiling is set by TRANSFER SIZE, not block count.** ~8–9 M tile-transactions/s
  regardless of size → GB/s scales with bytes/transaction: bfp8 ~10, bf16 ~18, fp32 ~33 GB/s. Same
  kernel; only the tile bytes differ. A smaller dtype moves less data (wins wall time); a bigger dtype
  moves more per transaction (wins GB/s). Higher bf16 single-core BW needs coalesced (multi-tile)
  transactions, not more/deeper buffers.
- **When DRAM-bandwidth-bound, none of it matters.** At 64 cores even the `block=1` single-buffered
  trap already hits **190.8 GB/s** (≈ this part's DRAM peak); every richer setting is within noise or
  a hair slower. Enough cores saturate DRAM on their own — the pipeline structure is no longer the
  bottleneck, and the only lever left is moving less data.
- **Scope / caveat:** compute is held light. If compute is the bottleneck, the compute engine's
  independent unpack/math/pack threads already hide the DRAM traffic at any block/depth, so these
  levers are moot — they pay off only while data movement is what stalls the pipeline.

## Helps / does-not-help calibration (Wormhole B0 n150)

| stamp | value |
|---|---|
| board | Wormhole B0 n150 (8×8 = 64 Tensix cores, 12 DRAM banks) |
| base commit | `adce58258c3` |
| test | `test_double_buffer_regimes` (bf16, 2048 B per tile, interleaved DRAM) |
| baseline / lever | `block=1, single_buffered` (trap) / `block=4, double_buffered` |
| method | 5 warmup launches per variant; then 12 trials per variant, interleaved trap/lever; a trial = mean `DEVICE KERNEL DURATION [ns]` over 5 launches; median compared |

Run 1 (min–max over the 12 trials; GB/s = read+write DRAM traffic ÷ median time):

| regime | shape | Tensix cores | tiles/core | trap median ns | lever median ns | speedup |
|---|---|--:|--:|---|---|--:|
| helps_1core_256tiles | 512×512 | 1 | 256 | 155932.9 (155409.4–156387.4), 6.7 GB/s | 59155.6 (59111.2–59187.4), 17.7 GB/s | 2.64× |
| helps_8cores_512tiles_per_core | 2048×2048 | 8 | 512 | 322467.7 (321181.8–324683.2), 52.0 GB/s | 118235.7 (117999.8–118480.4), 141.9 GB/s | 2.73× |
| does_not_help_64cores_64tiles_per_core | 2048×2048 | 64 | 64 | 87883.9 (87112.8–88587.4), 190.9 GB/s | 89424.8 (88530.2–91176.6), 187.6 GB/s | 0.98× |

Speedups over four runs: 1 core 2.64 / 2.63 / 2.63 / 2.64×; 8 cores 2.73 / 2.73 / 2.73 / 2.73×;
64 cores 0.98 / 0.98 / 0.97 / 0.97×.

Core-count sweep (`test_double_buffer_device_perf`, `DB_SHAPE=2048,2048 DB_BLOCKS=1,4,8`, 4096 tiles,
mean of 20 launches; trap vs `block=4, double_buffered`):

| Tensix cores | tiles/core | trap ns (GB/s) | block=4 double ns (GB/s) | speedup |
|--:|--:|---|---|--:|
| 1 | 4096 | 2584500 (6.5) | 917215 (18.3) | 2.82× |
| 8 | 512 | 327455 (51.2) | 118196 (141.9) | 2.77× |
| 16 | 256 | 181924 (92.2) | 92193 (182.0) | 1.97× |
| 32 | 128 | 101087 (166.0) | 90876 (184.6) | 1.11× |
| 64 | 64 | 87993 (190.7) | 89350 (187.8) | 0.98× |

Confirms the existing "no gain once DRAM-bandwidth-bound" claim on WH B0 n150 and locates the
crossover: the lever pays while `active Tensix cores × ~6.5 GB/s (trap rate per core)` is well below
the ~190 GB/s DRAM peak, and is flat from ≈32 Tensix cores up (bf16).

## Blackhole p150b 11x10 — bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores, 8 DRAM banks, AICLK 1350 MHz, firmware 19.7.0 |
| build | Release |
| metric / method | same as the WH blocks above: `test_double_buffer_device_perf` (mean of 20 launches per cell) and `test_double_buffer_regimes` (5 warmup launches; 12 trials per variant interleaved, a trial = mean `DEVICE KERNEL DURATION [ns]` over 5 launches; medians compared; 3 runs). GB/s = read+write DRAM traffic ÷ device time |

### Config A — 1 Tensix core, `shape=(512,512)`, bfloat16 (256 tiles, 2048 B per tile, 1.05 MB traffic) — `test_double_buffer_device_perf`

```
    block  variant                 ns/op     GB/s   vs trap
        1  single_buffered      118971.8      8.8  (trap)
        1  double_buffered      104176.4     10.1   1.14x
        2  single_buffered       83473.4     12.6   1.43x
        2  double_buffered       59273.6     17.7   2.01x
        4  single_buffered       65273.0     16.1   1.82x
        4  double_buffered       40317.6     26.0   2.95x   <- best
        8  single_buffered       56179.4     18.7   2.12x
        8  double_buffered       40527.2     25.9   2.94x
       16  single_buffered       51547.4     20.3   2.31x
       16  double_buffered       40960.9     25.6   2.90x
       32  single_buffered       49650.8     21.1   2.40x
       32  double_buffered       41803.7     25.1   2.85x
```

### Regimes (`test_double_buffer_regimes`) and core-count sweep — trap vs `block=4, double_buffered`

Regime ns = median of the 3 runs' medians; speedup = min–max over the 3 runs. Sweep rows: `test_double_buffer_device_perf`
with `DB_CORES` / `DB_SHAPE` / `DB_BLOCKS=1,4` (mean of 20 launches).

| regime / source | shape | Tensix cores | tiles per Tensix core | trap ns (GB/s) | lever ns (GB/s) | speedup | test asserts |
|---|---|--:|--:|---|---|--:|---|
| helps_1core_256tiles | 512×512 | 1 | 256 | 118815.0 (8.8) | 40348.7 (26.0) | 2.94–2.95× | helps, `measured` WH 2.63× / BH 2.94–2.95× (bound from `regime_bound`) |
| helps_8cores_512tiles_per_core | 2048×2048 | 8 | 512 | 238330.6 (70.4) | 85963.4 (195.2) | 2.77× | helps, `measured` WH 2.73× / BH 2.77× |
| sweep | 2048×2048 | 16 | 256 | 120385.8 (139.4) | 49331.9 (340.1) | 2.44× | — |
| sweep | 2048×2048 | 32 | 128 | 65937.8 (254.4) | 43513.8 (385.6) | 1.52× | — |
| small_64cores_64tiles_per_core | 2048×2048 | 64 | 64 | 44289.0 (378.8) | 40538.2 (413.9) | 1.09–1.10× | does_not_help, `measured` WH 0.98× / BH 1.09–1.10×; skips below 64 Tensix cores |
| sweep | 2048×2048 | 110 | ~37 | 42290.5 (396.7) | 40171.1 (417.6) | 1.05× | — |
| sweep | 4096×4096 | 110 | ~149 | 168132.3 (399.1) | 154245.6 (435.1) | 1.09× | — |

At 32 Tensix cores `block=4, single_buffered` (42016.1 ns, 399.3 GB/s) was a little faster than the double-buffered
lever (1.57× vs 1.52× over the trap): near the DRAM ceiling the deeper CB stops paying.

### Reading it
- **Single Tensix core: same curve, higher ceiling.** The trap is 8.8 GB/s (WH B0 n150: 6.5); `block=4,
  double_buffered` is the best cell again at 26.0 GB/s, **2.95×** (WH B0: 17.9 GB/s, 2.78×). Batching past
  `block=4` plateaus at ~25–26 GB/s, as on WH B0.
- **No clean flat on BH p150b.** The achievable read+write DRAM bandwidth is ~420–435 GB/s, ~2.2× the WH B0
  n150 ceiling (~190 GB/s). The trap reaches ~379 GB/s at 64 Tensix cores and ~397–399 GB/s on the full
  110-Tensix-core grid, so the lever still recovers **1.05–1.10×** there. On WH B0 n150 the trap hits the
  ceiling at ~32 Tensix cores and the lever is flat (0.98× at 64).
- **Where it shrinks:** 16 Tensix cores 2.44×, 32 → 1.52×, 64 → 1.09–1.10×, 110 → 1.05× (1.09× with 4× the tiles)
  (WH B0: 1.97×, 1.11×, 0.98×). The crossover moves from ≈32 Tensix cores (WH B0) to ≈64 (BH p150b) because the
  ceiling roughly doubles while the trap rate per Tensix core grows only ~1.35×.
- **Agent rule for BH p150b:** keep `block≈4` + CB depth 2 at any Tensix-core count; it costs only L1, and the
  "enough Tensix cores make it moot" shortcut from WH B0 does not hold on this board.
