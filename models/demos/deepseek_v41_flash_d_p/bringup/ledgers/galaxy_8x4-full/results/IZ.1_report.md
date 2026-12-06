# IZ.1 (investigation): where the ring indexer score's time goes inside its kernels

**Result:** the score op runs at about 6,900-7,000 cycles a 32 x 32 score tile on every form. That is not the ~19.5k
cycles IS.1 inferred. The cost splits like this:

- The qk matmul is ~58 % of the tile. It sits at its HiFi2 FPU floor, about 31 cycles per tile-matmul.
- The gate MAC phase is ~19 %.
- The per-tile matmul <-> eltwise switch is ~7.4 %.
- The block max is ~7 %, at 1M only.

The reader keeps up. The ring is hidden.

The two largest levers are not in the per-tile overheads:

1. **Core count.** At 256 query rows a chip (the 8192-row chunk, the call that costs 22 ms a chunk at 1M) the schedule
   lights only 88 of the 110 score cores.
2. **Matmul fidelity.** The matmul's operands fit LoFi exactly if q goes in srcA (K-30). Today's operand order makes
   LoFi lossy.

The first is a config, measured bit-identical: -13.6 % a call at 1M. The second needs a kernel change. Its speed is
measured as an upper bound with plain LoFi.

No model change. The timers are behind a diagnostic define that is off by default.

## Method

- Probe: `tests/perf/test_iz1_score_zones.py`, op level. It makes the model's call (tt/indexer.py TtIndexer.scores):
  - q is [8, 4 x 32 heads, Sq, 128] bfloat4_b. The keys (gathered buffer + SP-local) are bfloat8_b. The gates are bf16.
  - HiFi2 + fp32 DEST, q chunk 32 x k chunk 32, head_group 0.
  - 11 x 10 matmul cap with ccl_beyond_grid, 2 links, Linear. SP ring on axis 0, TP query sub-shard on axis 1.
  - Block-cyclic keys, natural query blocks.
  - At 1M the block path (block_max_compute) runs, as use_block_select picks it.
  - Random data, a 1M slot's capacity.
- Device profiler on at the open, its own mesh, through the safe runner. The resident runner refuses a device-profiler
  variable (core/batch.py), so this could not run there.
- Timers: the fork's diagnostic phase timers (`kernels/indexer_score_zones.hpp`).
  - The factory adds the define `INDEXER_SCORE_ZONES` only with env `DS41_INDEXER_SCORE_ZONES=1` and only under the
    profiler.
  - Each RISC sums wall-clock cycles per phase and emits ~20 timestamped values at the end. Per-tile zones would
    overflow the profiler's 125-zone L1 buffer.
  - Timer cost: span +1.3..+1.8 % (on vs off).
- Forms:
  - 160 rows a chip: the 5120-token chunk. 5 query groups -> 5 rows x 2 row blocks = 110 cores.
  - 256 rows a chip: the packed / 8192-token chunk. 8 groups -> rows_for_groups(8, 10) = 8 rows, fill 1 = 88 cores.
- Positions 131072 and 1024000. 3 profiled calls after 2 warm-ups, median of the slowest chip's span. One call =
  every chip.
- ns a cycle: 0.7407 (1350 MHz).

## Spans (slowest chip, us a call, model config, timers off)

| form | 131072 | 1024000 | score tiles a core | cores |
|---|---|---|---|---|
| 160 rows (5120 chunk) | 534-535 | 3767-3800 | 96 / 731 | 110 |
| 256 rows (8192 / packed chunk) | 1024-1027 | 7353-7426 | 198 / 1466 | 88 |

The 256-row call is WD.1's "7.39 ms a call, 22.2 ms a chunk (3 calls)".

## Per phase, cycles a score tile (256 rows @ 1024000; timers on; median core; share of that thread's loop)

| phase | unpack (TRISC0) | math (TRISC1) | pack (TRISC2) |
|---|---|---|---|
| qk matmul passes (8 x acquire + 4 dim-tile matmul_block + commit) | 3867 | **3986 (57.9 %)** | 22 |
| relu pack (wait, 4 out-of-order packs to cb_qk, release) | 18 | 17 | **4022** |
| matmul mode set (reconfig, matmul init, pack relu on) | 92 | 92 | 160 |
| mul mode set (reconfig, bcast-col init, init again with acc_to_dest) | 116 | **418 (6.1 %)** | 10 |
| gate MAC (32 x bcast-col ELWMUL into DEST, acc pack) | 1769 | **1304 (18.9 %)** | 91 |
| causal mask stamps | 34 | 24 | 16 |
| block max (bf16 copy + row-max reduce; 1M block path only) | 442 | **504 (7.3 %)** | 1547 |
| untilize | 125 | 125 | 645 |
| wait for keys (k.wait_front) | 27 | 6 | 1 |
| wait for q / gates | 49 | 18 | 3 |
| loop | 6875 | 6880 | 6881 |

- Each thread times the same scopes from its own side. A thread's figure includes its waits on the other two, and the
  threads overlap (half-sync DEST, CBs). So the shares of different threads do not add.
- 131072 is the same per tile without the block max: math loop 7019-7025. At 131k the unpacker's key wait is 120-143.
- The 160-row form is the same per tile: math loop 7000 at 1M, 7412 at 131k.
- The math matmul at 3986 ≈ 128 tile-matmuls x ~31 cycles: the HiFi2 floor (2 fidelity phases). The gate MAC at
  1304 ≈ 32 tile ELWMULs x 2 phases: near the FPU eltwise floor.
- The packer's relu packs (32 fp32 tiles a score tile) take about as long as the HiFi2 matmul. This matters once the
  FPU gets faster (LoFi, below).

### Reader and writer (256 @ 1M, cycles a score tile, share of the reader / writer loop)

- **The reader keeps up at HiFi2:**
  - cb_k reserve_back (waiting for compute to free a slot): median core 3194-5089 (46-74 %).
  - The unpacker waits on keys only 6-143 cycles a tile (0.1-2 %).
- **The ring is hidden:**
  - All-gather arrival gate: median core 0. Worst sender core 43.8k cycles total in the call (32 us) at 1M; 5.7k-28.7k
    at 131k.
  - Fused-op start signal: 470 cycles.
- Writer: its own work (32 row writes of a strip + flush) is 1559-1734 cycles a tile (23-26 %). It is not on the
  critical path, and stays off it even if compute drops to ~4500 cycles a tile.
- No fixed cost a call to chase: the math loop is within 14-16 us of the call's span at both positions.

## Config candidates measured (timers off; scores of the last chip, which sees every key, vs the model's config)

| 256 rows | 131072 us | 1024000 us | cores | per tile (math loop) | bytes vs model config |
|---|---|---|---|---|---|
| model config (HiFi2, q 32) | 1024 | 7426 | 88 | 6880-7019 | - |
| q chunk 64 | 998 | 7160 | 88 | | identical (0 differing) |
| **q chunk 128** | **943** | **6414** | **110** | 7428-7589 | **identical** |
| LoFi (today's operand order) | 1254 (slower) | 7646 | 88 | 6471-8038 | rel L2 3.9e-2, top-512 overlap 0.96-0.97 (min 0.936) |
| LoFi + q chunk 128 | 836 | 5228 | 110 | 5681-6086 | as LoFi |
| 160 rows, LoFi | 389 (vs 534) | 2757 (vs 3767) | 110 | | rel L2 3.9e-2, overlap 0.96-0.97 |

Why each line looks as it does:

- **q chunk 128** gives 2 query groups x 5 row blocks = 10 rows, so 110 cores. It saves 14 % at 1M, not the 20 % that
  110/88 promises. The cost a tile rises 8 % (6880 -> 7428 math cycles) because the matmul <-> mul switch happens a
  query row: the packer's matmul-mode set 160 -> 912-984 cycles a tile, untilize 645 -> 1125-1314.
- **Plain LoFi is inexact.** In today's order the keys are in srcA. K-30: in1 (srcA) keeps 4 explicit mantissa bits at
  LoFi, 9 at HiFi2. The keys (bfp8 of e4m3 x a per-row fp32 scale) carry up to 6, so LoFi truncates them.
  - Result on random data: rel 3.9e-2 vs HiFi2, top-512 set overlap 0.96, min 0.936. IS.1's sfpu-vs-reference overlap
    was 0.991-0.994.
  - **Not shippable as is.**
- **LoFi at 88 cores (q chunk 32) is slower.** Each query group spans 8 grid rows, so a column's k multicast feeds 7
  receivers once a score tile. With LoFi's faster compute that chain becomes the bound:
  - At 131k the unpacker's key wait goes 120 -> 3409 cycles a tile.
  - Receivers' multicast wait goes 19 % -> 77 % of the reader loop.
  - A sender's ring gate rises to 0.46 ms.
- **LoFi does not halve the matmul phase.** On the math thread it goes only 3986 -> 3808-3967 cycles a tile, while the
  unpacker's matmul phase halves (3867 -> 2072). Math waits on DEST: the packer's 32 fp32 relu packs (~3000-3700
  cycles a tile) become the bound. So LoFi alone gains 18.5 % (q 128, 1M) to 27 % (160 rows).

## Ranked fixes (expected saving a chunk = 3 calls of the 256-row form; 131k / 1M)

1. **q chunk 128 for 256 rows a chip (110 score cores instead of 88).**
   - Measured: -0.08 ms a call at 131k (-0.24 ms a chunk), -1.01 at 1M (**-3.0 ms a chunk**).
   - Bit-identical: 0 differing bytes at both positions. It ran (L1 fits).
   - Rule 18: 110 matmul cores. Native, deterministic.
   - Model change: the q chunk of the 256-row score configs (tt/indexer.py score_cfg's Q_CHUNK cap of 64, DS41-117;
     the packed / glued paths' configs). Lane_ranges must stay whole q chunks: true for chip-aligned 256-row lanes
     (PB.9G); the 32-row ranges of PB.7C keep 32.
   - **2-4 agent-h.**
2. **The qk matmul at LoFi, exactly: q (bfp4) in srcA, the keys (bfp8) in srcB, and the relu tiles packed bf16.**
   - Why it is exact: by K-30's bit budget both operands then fit LoFi (srcA keeps 4 explicit bits, q has <= 2;
     srcB keeps 6, the keys have <= 6). The products equal today's HiFi2 products; the sums stay in fp32 DEST.
   - The bf16 relu tile is the reference's own width: official model.py computes the index einsum in bf16
     (reference/ds41_ref.py:999-1003). It halves the bytes of the packer, which is LoFi's next bound.
   - Changes needed:
     - Transposed score tiles: matmul_block(in0 = k, in1 = q, transpose); the gates as bcast-row tiles; transposed
       causal mask tiles.
     - One transpose_wh per score tile before the block max / untilize (~100-200 cycles a tile).
     - A cb_qk in bf16.
   - Expected, on top of fix 1:
     - Measured lower bound (plain LoFi + q 128): -0.11 ms a call at 131k, -1.19 at 1M. That is -0.32 / -3.6 ms a
       chunk.
     - With bf16 packs lifting the packer bound (estimate ~4700-5200 cycles a tile): -0.28 / -1.9 ms a call, i.e.
       about -0.85 / **-5.7 ms a chunk**.
   - Scores move within fp32 accumulation order: products exact, plus one bf16 rounding of relu(q.k) as the reference.
     Judge by the top-k overlap gates.
   - **20-30 agent-h**, a fork option with its own tests.
3. **The per-query-row overhead at q chunk > 32** (+8 % a tile at HiFi2, +19 % at LoFi vs q chunk 32).
   - The packer's matmul-mode set (pack reconfig / relu config, 912-984 vs 160 cycles a tile) and the 4-row untilize
     (1125 vs 645).
   - Batch the 4 rows' matmul phases before one mul phase (cb_qk 4 x 32 tiles: 256 KB fp32, 128 KB bf16), or set the
     pack relu / format once a unit.
   - Expected after fix 1: -0.55 ms a call at 1M (-1.6 ms a chunk), -0.06 at 131k (-0.2).
   - **6-10 agent-h.** The cause is inferred from the scopes, not isolated.
   - Alternative to fixes 1 + 3: keep q chunk 32 and spread 8 query groups over 10 rows in the schedule (uneven row
     blocks in rows_for_groups / band_row_blocks). That is -20 % with no per-row overhead, but it needs fix 4 before
     LoFi pays. **8-12 agent-h.**
4. **The reader's per-tile k multicast chain at 8-row groups.**
   - Saves nothing at HiFi2: the reader keeps up.
   - It is what kept LoFi from paying at q chunk 32 / 88 cores (above).
   - Fix: the sender issues the next unit's DRAM read before the current multicast completes (deeper cb_k), or
     multicasts several units at once.
   - Needed only if fix 2 is taken without fix 1. **8-12 agent-h.**
5. **The mul-mode set at q chunk 32: 418 math cycles a tile (6.1 %).**
   - set_mul_mode runs mul_bcast_cols_init and then llk_math_eltwise_binary_init again (acc_to_dest). That is one
     redundant eltwise init a score tile.
   - Expected -1..-3 %: -0.07..-0.2 ms a call at 1M (-0.2..-0.6 ms a chunk). **1-2 agent-h.**
6. **The block max (1M block path): 504 math / 1547 pack cycles a tile.**
   - Untilize from the bf16 copy (cb_bmax_tmp) instead of the fp32 accumulator. The bytes are the same by DS41-389's
     construction (the copy uses the untilize's unpack and packer conversion). That halves the untilize's unpack
     bytes and drops one fp32 read.
   - Expected -2..-4 % at 1M only: -0.45..-0.9 ms a chunk. **4-6 agent-h.**
7. **Not worth doing (measured):**
   - Skipping future tiles: the critical chip (the last SP x TP rank) has none; the others finish early.
   - Several heads a DEST acquire: already 4 (the fp32 half-DEST), and the math matmul is at the HiFi2 floor.
   - The reader / ring overlap at HiFi2: hidden.
   - The writer: 23-26 % own work, off the critical path.
   - Bigger k chunks: IS.1 measured +1.4..+1.8 ms a call at 1M.

Fixes 1 + 2 together are an estimated 7.4 -> ~4.5 ms a call at 1M (-8.7 ms a chunk) and 1.02 -> ~0.66 ms at 131k
(-1.1 ms a chunk). The 1M figure is a lower bound of -6.6 ms a chunk, measured with plain LoFi + q 128.

## Files

- Diagnostic timers in the fork, off by default:
  - `ttnn/ttnn/bringup/ds41/indexer_score/device/kernels/indexer_score_zones.hpp` (new).
  - IZ_SCOPE / IZ_EMIT_ONE in compute_indexer_score.cpp, reader_indexer_score.cpp, writer_indexer_score.cpp.
  - `ring_indexer_score_dsa_program_factory.cpp` adds the define on `DS41_INDEXER_SCORE_ZONES=1` (diagnostic).
  - The default program is unchanged in behaviour: the fork check below passed on the 8x4 held mesh, scores and block
    maxes exact vs torch on 32 chips, r2 + r1.
- Probe: `models/demos/deepseek_v41_flash_d_p/tests/perf/test_iz1_score_zones.py`. Fork check as a model test file:
  `tests/perf/test_iz1_fork_check.py`.

## Re-run

- Zones:
  `TT_METAL_DEVICE_PROFILER=1 IZ1_CASES=160@131072,160@1024000,256@131072,256@1024000 IZ1_VARIANTS=off,on scripts/run_safe_pytest.sh --run-all models/demos/deepseek_v41_flash_d_p/tests/perf/test_iz1_score_zones.py`
  (its own open, ~1 min).
- Configs: `IZ1_VARIANTS=off,lofi,qc64,qc128,lofi+qc128`. Phases of the configs: `IZ1_VARIANTS=on,on+lofi,on+qc128,on+lofi+qc128`.
- Fork check:
  `python -m models.demos.common.bringup.resident submit --spec $BRINGUP_SPEC --cmd "scripts/run_safe_pytest.sh --run-all --no-precompile models/demos/deepseek_v41_flash_d_p/tests/perf/test_iz1_fork_check.py"`.
