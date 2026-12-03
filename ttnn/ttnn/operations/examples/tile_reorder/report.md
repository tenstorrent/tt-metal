# tile_reorder — measured report

WH B0 n150 numbers live in [`README.md`](README.md) (*When it helps / when it does not*).

## Blackhole p150b 11x10 — bh-50-special-adamjanovic-for-reservation-188663

| stamp | value |
|---|---|
| arch / board | Blackhole p150b, compute grid 11×10 = 110 Tensix cores (card 5, fw 19.7.0), 8 DRAM banks, AICLK 1350 MHz |
| build | Release, with the arch-agnostic regimes tests |
| metric / method | `test_tile_reorder_regimes` (3 passes) and a probe of the same A/B at `(2048, 1024)` (3 passes): `DEVICE KERNEL DURATION [ns]`, baseline `scatter` (4 × 512 B writes + 4 write barriers per tile) vs lever `relocate` (1 × 2 KB write + 1 barrier per tile), interleaved A,B,A,B, median of 12 trials × 3 launches; full grid; input DRAM interleaved (`TensorMemoryLayout::INTERLEAVED`), bf16 |

### Regimes and shape sweep

`(3520, 1024)` = 3520 tiles = 110 tile-rows → one tile-row (32 tiles) per Tensix core on 11×10, the shape the
regimes test sizes to this grid (the BH equivalent of the WH B0 `(2048, 1024)`). `(2048, 1024)` = 2048 tiles =
64 tile-rows → ~19 tiles per Tensix core on 11×10.

| case | shape | output | scatter ns (median, min-max over trials of all passes) | relocate ns (median, min-max) | speedup (min-max over 3 passes) | test verdict |
|---|---|---|---|---|--:|---|
| helps_l1_interleaved_out | (3520, 1024) | L1 interleaved | 37658 (37527–37761) | 23400 (23240–23669) | **1.61×** (1.61–1.61) | helps |
| flat_l1_local_shard_out | (3520, 1024) | L1 `HEIGHT_SHARDED`, 1 tile-row per Tensix core | 23413 (23250–23583) | 23209 (23104–23436) | 1.00–1.01× | does_not_help |
| measure_dram_out | (3520, 1024) | DRAM interleaved | 46719 (46320–47365) | 39703 (37563–41240) | 1.18× (1.18–1.18) | measure (logged only — verdict differs by arch and shape) |
| DRAM out at the WH shape | (2048, 1024) | DRAM interleaved | 23296 (23152–23727) | 22617 (21893–23435) | 1.02–1.04× | probe — not asserted |
| L1 interleaved at the WH shape | (2048, 1024) | L1 interleaved | 20574 (20509–20678) | 11059 (10947–11154) | 1.86× (1.86–1.86) | probe — not asserted |
| L1 sharded at the WH shape (shard not local) | (2048, 1024) | L1 `HEIGHT_SHARDED`, 64 tile-rows over 110 Tensix cores | 20974 (20936–21014) | 11065 (10985–11197) | 1.90× (1.89–1.90) | probe — not asserted |

### Reading it
- **DRAM output gains little (1.02–1.18×) vs WH B0 n150 1.58×.** With DRAM in and out, `(2048, 1024)` moves
  8.4 MB; `scatter` does it in ~23.3 µs (~360 GB/s) and `relocate` in ~22.6 µs (~370 GB/s), so the writer's
  4 barriers per tile are hidden behind DRAM bandwidth. At `(3520, 1024)` (14.4 MB) `scatter` falls to ~310 GB/s
  and `relocate` holds ~360 GB/s, a 1.18× gain that stops at the same DRAM-bound rate.
- **Remote L1 output helps (1.61–1.86×)**, as on WH B0 n150 (1.40×): the per-face write barrier, not DRAM
  bandwidth, is the cost whenever the destination is remote L1.
- **Local output is flat (1.00–1.01×) only when the shard really is local.** At the WH shape the 64 tile-rows do not
  map one per Tensix core on 11×10, the "local" shard becomes remote writes and coalescing gains 1.90×. Size
  shapes to the attached grid before reading a local-shard result.
