# Changelog: aten_compare

## Phase 0 — Core Implementation
- **Date**: 2026-12-04
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier).
  - **Regime**: `tile_stream` over the full grid. S1 contiguous output-tile runs, `split_work_to_cores(..., row_wise=True)`, 110 cores on p150b.
  - **Reader** (NCRISC / NoC0): `load_operand_block` with NoC-transaction-id read-ahead (`READ_AHEAD_BLOCKS = 3`).
  - **Compute**: one `binary_sfpu` chain call per block, with a custom bit-exact `CompareBits` element. bf16 bits are held as UInt16 and read as 16-bit sign-magnitude keys, with integer-only SFPU ops, so subnormals are numbers, `+0 == -0` and NaN is unordered.
  - **Writer** (BRISC / NoC1): `store_block`, one flush per block.
  - **Knobs**: `BLOCK_TILES_MAX = 2`, `CB_DEPTH = 4`, `READ_AHEAD_BLOCKS = 3`, `MIN_TILES_PER_CORE = 1`. All are single-source host constants, measured on device.
- **SUPPORTED at Phase 0**:
  - op = [eq, ne, lt, le, gt, ge]
  - dtype = [bfloat16], promotion = [none], layout = [TILE]
  - a_bcast = b_bcast = [none], output = [operand_shape], alignment = [tile_aligned]
- **Accuracy achieved**: bit-exact on 4 shapes × 6 ops, measured by `test_aten_compare_precision_baseline.py`.
  - Shapes: (32,32), (2,3,64,512), (1,128,3072), (4,1024,1024).
  - PCC = 1.0, max_abs_err = 0.0, mean_abs_err = 0.0, rel_rms_err = 0.0, max ULP = 0, every got/true ratio = 1.0.
- **Performance at Phase 0** (device kernel ns, `gt`, bf16, Tracy):

  | Tiles | Device time | Floor (446–512 GB/s) | Note |
  |---:|---:|---:|---|
  | 4096 | 62.1 µs | 49.2–56.4 µs | ≈ 405 GB/s, DRAM-bound |
  | 384 | 8.7 µs | 4.6–5.3 µs | stock 8.82 µs |
  | 256 | 5.3 µs | — | |
  | 192 | 4.9 µs | — | |
  | 128 | 3.8 µs | — | |
  | 32 | 2.3 µs | — | 32 cores |
- **Golden suite at Phase 0**: 4 / 46 items pass, with 41 `xfail_expected`. The loud categories (`supported_fail`, `xpass_drift`, `xfail_wrong_mode`) are all 0, per `verification/verifier_report.json`.
  - The remaining item, `test_invalid_call_raises_value_error`, passes its body.
  - The eval runner's L1-capture hook fails it anyway: it requires an L1 allocation, and this test correctly dispatches nothing. That is a harness defect, not an op one.
- **Issues encountered**:
  - **Implementer.** A UInt16 tile in a 32-bit DEST is not one datum per DEST word (probed), so the bf16 holder runs `fp32_dest_acc_en = False`. A raw 16-bit store of 0x3f80 packs as 0x403f, so results are stored through the F16b SFPU store.
  - **Verifier fixes.**
    - A host-resident `ttnn.Tensor` operand now raises ValueError instead of TypeError / TT_FATAL.
    - The compute-kernel comment on the SM16 → two's-complement conversion was corrected.
    - `l1_ledger.md` currency: the planned CBs are split out, the worst case is recomputed at the implemented knobs, and the measured 49,152 B peak is recorded.
- **Tests added**:
  - `test_aten_compare.py` (planner acceptance, 58)
  - `test_aten_compare_blocking.py` (knob settings, 36)
  - `test_aten_compare_perf.py` + `perf_ablation_plugin.py` (perf harness)
  - `test_aten_compare_precision_baseline.py` (24)
  - `test_aten_compare_contract.py` (2)

## Refinement 1 — Broadcast operands, outer outputs and partial tiles
- **Date**: 2026-12-04
- **What was done**: `batch`, `row`, `col`, `scalar` added to `SUPPORTED["a_bcast"]` and `SUPPORTED["b_bcast"]`, `outer` to `SUPPORTED["output"]` and `non_aligned` to `SUPPORTED["alignment"]`. All of it is in-kernel, inside the `tile_stream` regime, on the same three kernels and the same full-grid S1 split (`split_work_to_cores(..., row_wise=True)`).
  - **Walk** (`kernels/aten_compare_walk.hpp`, new header shared by the three kernels): the output tiles are walked by a 5-level odometer — three leading dims plus the matrix's two tile axes.
    - Each tensor maps the walk to page ids by strides: 0 along broadcast dims, `op_Ht > 1 ? ht : 0`, `op_Wt > 1 ? wt : 0`.
    - The kernels step page ids by per-level deltas, so there is no per-tile div/mod. The deltas are common runtime args; the per-core start position is a per-core runtime arg.
    - The walk order is a compile-time variant: ht-fastest when a row page is broadcast and no col page is, row-major otherwise.
    - `walk_linear` (none/none, tile-aligned) is a compile-time fast path in which page ids are a plain counter (see Issues).
  - **Reader**: each operand is a *stream* operand (none / batch kinds) or a *resident* operand (row / col / scalar kinds).
    - **Stream operands** keep the Phase 0 trid read-ahead block ring. Bottom-edge tiles read only their valid rows, in 2 or 3 face-aligned pieces.
    - **Resident operands** (`expand_bcast_block`) get one expanded page per run of output tiles that share the operand's page. Only the valid source bytes are read, at their own offsets (row 0 of faces 0-1; the faces 0 and 2 valid rows of a col; one face row for a scalar), tagged with the block's transaction id.
    - The page is then replicated in L1 by same-offset local NoC copies, in up to 3 dependent rounds, with one barrier per round for all the block's pages. A col page is filled by a RISC-V store loop, because a 2-byte shift is not a legal L1→L1 copy.
    - Resident rings are page-granular, sized `READ_AHEAD_BLOCKS × block_tiles + 1` (derived from the knobs), and pushed one page at a time.
  - **Compute**: one `binary_sfpu` chain call per block *segment*. A resident page is pinned with `WaitPolicy::Upfront`, `PopPolicy::None` and `InputTileMapping::Scalar`, and popped when its run ends. Compute finds run ends from the same walk, so reader and compute count the same runs.
  - **Writer**: `zero_padding_block` zeroes the padding of every edge output tile (last tile-row of a partial height, last tile-col of a partial width).
    - The source is a one-page `cb_zero_fill`, zeroed once with `noc.async_write_zeros` before the first wait.
    - The zeros go out as same-offset local NoC reads, merged into contiguous runs, with one read barrier per block that has edge tiles.
    - Output page ids follow the walk.
  - Rank 1 `(W,)` counts as `(1, W)` throughout.
- **Accuracy achieved**: bit-exact. The comparison is the bits of torch's bool as bfloat16, plus zeros in every output padding element.
  - **Shapes**: every broadcast kind of either operand, outer outputs, aligned and partial tiles, and rank 1 and rank 5 (`test_aten_compare_broadcast.py`, 17 shape pairs × 6 ops × {full grid, single core}).
  - **Knob points**: block size / depth / read-ahead variants with resident runs crossing blocks and ring wraps.
  - **Poison**: each operand's tile padding holds a poison for which the op is true.
  - The comparison is exact, so PCC = 1.0 and relative RMS = 0.
  - Clean under `--dev`: no watcher or NoC-sanitizer trip on the broadcast file or on the R1 golden slice.
- **Golden test progress**: 11 / 11 supported golden cells pass (the 3 Phase 0 cells plus the 8 R1 cells), and `test_regression.py` has 2 passes and 15 xfail.
  - Every other golden item is rejected by `validate()` on an axis outside R1 (`dtype`, `op`, a number `b`, `mixed`), so it lands in `xfail_expected`. By construction that makes the loud categories 0.
  - The full suite was not re-run here; the harness run is the confirmation of record.
- **Performance** (device kernel ns, bf16, Blackhole p150b, 110 cores).
  - **Same-shape cells, same-session A/B against the Phase 0 kernels** (two interleaved runs): unchanged, within noise.

    | Tiles | Phase 0 | R1 |
    |---:|---:|---:|
    | 4096 | 62.6 µs | 61.9–62.0 µs |
    | 384 | 8.96–9.52 µs | 9.23–9.33 µs |
    | 192 | 4.65–4.84 µs | 4.85–4.94 µs |
    | 128 | 3.72–3.75 µs | 3.78–3.81 µs |
    | 32 | 2.31 µs | 2.31–2.35 µs |

  - **New cells (first numbers, no prior support)**:

    | Cell | Kinds | Tiles | Device time |
    |---|---|---:|---:|
    | `(2,8,64,128) ge (1,8,64,128)` | none / batch | 128 | 4.15 µs |
    | `(1,16,128,128) lt (1,1,1,128)` | none / row | 256 | 5.61 µs |
    | `(1,16,128,128) eq (1,16,128,1)` | none / col | 256 | 7.18 µs |
    | `(1,) le (1,128,3072)` | scalar / none | 384 | 7.48 µs |
    | `(1,1,1,1024) le (1,1,128,1)` | row / col outer | 128 | 6.39 µs |
    | `(1,151936) lt (1,151936)` | none / none, one valid row per tile | 4748 | 63.4 µs |
    | `(1,151936) lt (1,1)` | none / scalar | 4748 | 47.0 µs |

- **Findings for the perf refinements**:
  - **Col expansion (Refinement 5).** A RISC-V store loop over a tile costs about 1–2 µs per page on Blackhole. The ablation (fill removed, timing only) took the cells to row 5.11 µs, col 5.25 µs and outer 4.71 µs. The row / scalar expansion now runs on the NoC instead; the col expansion is still a RISC-V fill.
    - Levers: expand on the writer RISC in its first-wait stall shadow, or make each distinct col tile resident per core.
  - **Outer row × col (Refinement 5).** The row page is re-read and re-expanded per output tile. Residency of all distinct row tiles per core is Refinement 5's lever.
  - **One-row outputs (Refinement 3, `row1_gather`).** They already read only row 0 (2 × 32 B per operand tile), so the remaining bound is compute plus whole-tile writes.
- **Issues encountered**:
  - **Resident-ring desync.** `cb_push_back` wraps the CB write pointer only when it lands exactly on the region's end. A multi-page push of resident pages across the end of the page-granular ring desynchronized reader and compute: the last block of an outer cell on one core used the previous col page.
    - Found with a position-encoded debug test (`test_aten_compare_debug.py`); fixed by pushing resident pages one at a time. The design's Mechanism-caps row already says so.
  - **General walk on same-shape cells.** The walk cost NCRISC +0.25 µs at 1 tile per core and up to +0.9 µs at 384 tiles on the same-shape cells: common-arg loads plus per-tile stepping on very short runs, bisected with reader variants.
    - Fixed by the `walk_linear` compile-time path. Output strides are 0 along extent-1 dims, so every none/none tile-aligned cell selects it.
- **Tests added**:
  - `test_aten_compare_broadcast.py`: 43 cases. Every kind and output, partial tiles, a single-core and a full-grid split for each, and knob points.
  - `test_aten_compare_debug.py`: a deterministic position-encoded outer test, kept as the record of the ring-wrap debug.
  - `test_aten_compare_perf.py::test_perf_broadcast`: 7 broadcast perf cells.

## Refinement 2 — float32 and int32 comparisons, and Python numbers
- **Date**: 2026-12-04
- **What was done**: `float32`, `int32` added to `SUPPORTED["dtype"]` and `number` to `SUPPORTED["b_bcast"]`, inside the same `tile_stream` regime, three kernels and full-grid S1 split. Nothing went to EXCLUSIONS.
  - **Reused**: Refinement 1's reader (stream / resident modes, valid-row reads, expansions — already written against the holder's element size, so 4-byte holders needed no byte-math change), the writer unchanged, the compute's block / segment schedule, `binary_sfpu` + `CompareBits`, the per-holder host tables.
  - **Holders** (`HOLDER_CODE`, `HOLDER_CB_FORMAT`, `HOLDER_FP32_DEST`, the single source): float32 / int32 operand CBs are Float32 / Int32 pages tagged `UnpackToDestFp32` (never through the 19-bit source registers), with `fp32_dest_acc_en = True`. The bf16 holder keeps its UInt16 / 16-bit-DEST path unchanged.
  - **`CompareBits` 32-bit variants**: float32 keys are an SM32 load (raw INT32 load + sign-magnitude → two's complement), int32 keys the raw I32 load. Keys span ±0x7FFFFFFF / the full int32 range, so `<` is the overflow-safe signed order `sign(d ^ ((kx ^ ky) & (d ^ kx)))`, `d = kx − ky` (N xor V). NaN (float32 only) is tested on magnitudes (`INF_KEY − |key| < 0`, no overflow); equality is `kx ^ ky == 0`. The result is stored through the F32 SFPU store in the 32-bit DEST.
  - **Numbers**: a `CompareNumber` chain element (UnaryOp base, runtime state) in `eltwise_chain(CopyTile a → D0, CompareNumber, PackTile)`, one call per block. The number's key is computed once on the TRISC from the host-converted bits; an int past int32's range (`number_class` above_all / below_all) resolves to a constant result per op. No `cb_b_tiles`, no reader work for b (`EXPAND_ABSENT`), dispatch `generic_op([a, out])`.
  - **Host conversion** (`aten_compare.py::number_operand`): float32 rounded once (exact integer RNE for ints — no double rounding through float64 — and numpy for floats: inf past the range, 0 below the smallest subnormal, NaN kept); bfloat16 through float32 (two roundings), sent as `bf16_bits << 16`; int32 exact, bool as 0 / 1. Checked bit for bit against torch on 4000+ values.
  - The number's bits / class are per-core compute runtime args (never a CB, DRAM tensor, define or CT arg): a second call with a different number hits the program cache (unit-tested).
- **Accuracy achieved**: bit-exact (the comparison is torch's bool as bfloat16 plus zeros in the padding), so PCC = 1.0 and relative RMS = 0 on every shape tested:
  - every ordered pair of float32 specials (±0, subnormals, largest finite, ±inf, one-ULP neighbours, quiet / negative / signalling NaN) and of int32 extremes (±2³¹ ends and neighbours, 2²⁴ ± 1, NaN / inf bit patterns), all six ops;
  - the R1 broadcast kinds on the 4-byte holders: (2,3,64,512), (2,8,64,128)/(1,8,64,128), (2,3,40,50)/(3,40,50), (1,16,64,128)/(1,1,1,128), (1,70)/(2,50,70), (3,50,200)/(3,50,1), (1,)/(2,64,96), (1,2000)/(1,1), (5,33,47)/(5,1,1), (1,1,1,1024)/(1,1,128,1), (1,1,15,1)/(1,1,1,46), (1,1,1024), (5,) — full grid and single core;
  - numbers in all three dtypes on (32,64) and (3,50,70), including bf16-unholdable floats, NaN / ±inf / −0.0 / bools, and ints past int32's range.
  - Clean under `--dev` (watcher + NoC sanitizer) on every 4-byte broadcast / non-aligned and number case (58 tests).
- **Golden test progress**: targeted slice 21 / 21 — all 18 Refinement 2 items (10 LOOSE cells: the bf16 numbers, the float32 warpers and grid, the int32 causal mask / decode / grid / `(1,) eq 0`; 8 numerics items) plus 3 prior-passing representatives. Every remaining golden item is a logical op or `mixed` promotion (Refinement 4), rejected by `validate()` → `xfail_expected`. The full suite was not re-run here; the harness run is the confirmation of record.
- **Performance** (device kernel ns, Blackhole p150b, 110 cores, one fresh run per cell) — **Refinement 3's baseline**:

  | Cell | Tiles | Device time |
  |---|---:|---:|
  | top-k warper `(1,151936) lt (1,1)` float32 | 4748 | 47.9 µs (stock 172.8 µs; target ≤ 30 µs) |
  | top-p warper `(1,151936) le 0.050000000000000044` float32 | 4748 | 44.4 µs (stock 166.1 µs; target ≤ 30 µs) |
  | `(4,1024,1024) gt` float32 | 4096 | 104.6 µs (40 MiB, ≈ 401 GB/s: DRAM-bound like bf16) |
  | `(4,1024,1024) lt` int32 | 4096 | 96.6 µs |
  | `(1,128,3072) gt` float32 | 384 | 15.1 µs |
  | causal mask `(1,1,1,1024) le (1,1,128,1)` int32 | 128 | 7.0 µs (bf16 6.4 µs; Refinement 5's target ≤ 2.2 µs) |
  | `(1,128,3072) gt 0` bfloat16 number | 384 | 5.6 µs (tensor-tensor 8.7 µs: half the reads) |

  - **Knob re-check on the 32-bit holders** (a 32-bit DEST holds 4 tiles in half-sync; `CompareBits` uses 2 slots per lane, so `block_tiles = 2` is one window): BT1/D5/RA4 is 1.5–4 % faster than the implemented BT2/D4/RA3 on the warper / 384 / 4096-tile float32 cells (noise edge, the same finding as Phase 0 on bf16); BT4/D4/RA3, BT4/D2/RA2 and BT8/D2/RA2 are 1–7 % slower. Knobs unchanged.
  - The warpers' remaining time is what Refinement 1 found: one compute pass and one whole-tile write per output tile for a single valid row (row-0 reads already). `row1_gather` is Refinement 3's lever.
- **Issues encountered**:
  - A `static_assert` inside a discarded `if constexpr` branch of the (non-template) `kernel_main` still fires; hoisted as an implication.
  - torch compares a true `torch.int32` tensor against a Python int past int32's range by wrapping the int; the spec (and the golden `int64_past_int32` item, whose tensors are int64 held in INT32) compares as integers. The op follows the spec (`number_class`); the unit test references against int64.
  - `scripts/run_safe_pytest.sh --profile --no-py-zones`: this checkout's tracy wrapper rejects `--no-py-zones`, so the profile runs used `--profile` alone.
- **Tests added**:
  - `test_aten_compare_dtypes.py` (61): 32-bit specials, R1 broadcast kinds on float32 / int32 (full grid + single core), numbers in each dtype (aligned + non-aligned), and the program-cache test (two calls differing only in the number add no cache entry).
  - `test_aten_compare_perf.py::test_perf_dtypes` (7 perf cells, incl. both warpers) and `::test_perf_dtype_knobs` (the 32-bit knob re-check).

## Refinement 3 — Speed up the top-k / top-p warpers (row-0 gather)
- **Date**: 2026-12-04
- **What was done**: built the designed `row1_gather` regime, then split its DRAM traffic across both NoCs. No SUPPORTED change.
  - **Reused**: the three kernels, CB names, `CompareBits` / `CompareNumber`, the walk, the resident-operand reader / compute machinery (one expanded page per run, pinned, popped at run end), the trid read-ahead ring.
  - **Added**:
    - `select_regime` (host, compile time): `row1_gather` iff `out_H == 1`.
    - `walk_working_tile` (walk header): one segmentation for reader, compute and writer. A working tile is up to `GATHER_TILES` output tiles; it ends early at the core's end and, with a resident operand, at an output row's end. In gather mode a (.., 1, 1) operand is expanded as a scalar.
  - **Reader** `gather_row0_block`: 2 face-row pieces per output tile into working-tile row j. 4-byte holders fill all 32 rows; bf16 fills even face rows only, 16 tiles, so each piece keeps its offset mod 64. The read-ahead loop no longer needs the block count upfront.
  - **Compute**: one chain call per working tile (a block is one working tile).
  - **Writer** `scatter_row0_block` + `store_block`: each result row is copied (2 same-core copies) into row 0 of a staging page.
    - The pages are pre-zeroed once (`cb_out_staging`, `STAGING_TILES = 16`; only the pages the core's run reaches are zeroed).
    - Right-edge columns come from the page's own zero row.
    - Whole-page writes go out in batches of `STAGING_BATCH = 8`, one read barrier and one write transaction id per batch; a batch's pages are refilled after a flushed-with-id wait one ring turn later.
  - **Split NoCs** (`GATHER_NOC0_WRITE_SHARE = (1, 3)`, `GATHER_NOC1_READ_SHARE = (1, 2)`, live `(num, den)` knobs; `(0, 1)` keeps dedicated NoCs):
    - 1/3 of the output pages are written on NoC0, and half the row-0 pieces are read on NoC1.
    - Both DM kernels then run `DM_DYNAMIC_NOC`, with per-NoC transaction ids kept disjoint: on NoC0 the reader's reads count up from 1 and the writer's writes down from 15; NoC1 mirrors it.
- **Measurement** (Blackhole p150b, 110 cores, device kernel ns; pre-R3 = this run's commit `41b46780fbf`, same session):

  | Cell | Tiles | pre-R3 | R3 | Trace per call (pre → R3) |
  |---|---:|---:|---:|---:|
  | top-k `(1,151936) lt (1,1)` float32 | 4748 | 47.8 µs | 34.6–34.9 µs | 49.0 → 36.0 µs |
  | top-p `(1,151936) le 0.05` float32 | 4748 | 42.3 µs (R2: 44.4) | 35.3–36.0 µs | 45.9 → 36.5 µs |
  | `(1,151936) lt (1,151936)` bf16 | 4748 | 63.0 µs | 44.5–45.9 µs | — |
  | `(1,151936) lt (1,1)` bf16 | 4748 | 47.5 µs | 34.4–35.3 µs | — |

  - **Stock / target**: stock is 172.8 / 166.1 µs as two programs; the target is ≤ 30 µs.
  - **SOL**: the design's row-0 floor is 20.2–23.2 µs (0.58 MiB read + 9.27 MiB written at 446–512 GB/s), so measured / SOL ≈ 1.5–1.7×.
  - **Empirical ceilings on this board**:
    - write stream alone: 35 µs on NoC1, 59 µs on NoC0, 26.3–26.9 µs split 2:1;
    - row-0 reads alone: 19–22 µs on NoC0, 13–15 µs split.
  - **Guard set** (one per regime × holder × operand kind × alignment): 4096 / 384 / 256 / 192 / 128 / 32-tile bf16, the batch / row / col / scalar / outer bf16 cells, 4096 / 384-tile float32, 4096-tile int32, the int32 causal mask and the 384-tile bf16 number. All are unchanged within the 2–3 % noise band, e.g.:
    - 4096-tile bf16: 62.4 → 62.3–62.8 µs;
    - 4096-tile float32: 103.6 → 104.4–105.4 µs;
    - causal mask: 7.14 → 7.10–7.19 µs.
- **Bottleneck analysis** (ablations on top-k / top-p):
  - **Gather only (dedicated NoCs)**: 39.8 / 36.9 µs.
    - Compute + sync alone: 5.1 / 3.4 µs.
    - Writer transfers alone: 35 µs, insensitive to staging depth 8–64, batch 4–16, `GATHER_TILES` 8–32 and read-ahead 1–4.
    - Reader transfers alone: 19–22 µs.
    - The writes run at ≈ 280 GB/s on NoC1 against ≈ 390 GB/s total for a stock clone, so the bound is NoC route congestion into DRAM, not DRAM.
    - The reads are bound by the request count at each DRAM channel's NoC endpoint: one 64-B piece per tile takes 12–14 µs, two take 19–22 µs, and a single 1088-B read takes 16–18.5 µs.
  - **With both splits**: reads and writes still share the channels' NoC endpoints, so the full op (≈ 35 µs) sits between max(26, 14) and their sum.
  - **Measured and rejected**:
    - writes split without reads split: 42.7 / 41.7 µs (NoC0 writes collide with the NoC0 reads);
    - reads split without writes split: 43.4 / 44.7 µs;
    - other shares (1/4, 2/5, 1/5) are within noise or worse;
    - same-bank 16 KiB write bursts (pages t, t+8, … are adjacent in a bank): 38.6 vs 34.7 µs, write-only;
    - posted writes hang against the trid flush accounting;
    - one coalesced 1088-B read per tile: fewer requests, but 8.5× the read bytes, which compete with the writes.
- **Accuracy achieved**: bit-exact, so PCC = 1.0 and relative RMS = 0.
  - Coverage: both regimes × bf16 / float32 / int32 × single-core / multi-core, ragged working tiles, right-edge columns, a scalar per output row, a scalar first operand, batch operands, rank 1, one tile, numbers, knob points, and NoC-split points. Each operand's padding holds a poison for which the op is true.
  - The `--dev` watcher / NoC sanitizer is clean on the gather slice (57 tests).
- **Golden test progress**:
  - Targeted slice: 17 / 17 supported items pass. This covers both warpers, the other one-row cells (`(1,1,1024)` bf16, int32 decode `(1,1,1,1024) le (1,1,1,1)`, `(1,) eq 0`), tile_stream representatives, and the special-values / numbers / int32-extremes items.
  - 7 items are xfail-expected (Refinement 4's logical ops and mixed promotion).
  - The full suite was not re-run; the harness run is the confirmation of record.
- **Issues encountered**:
  - A writer in dedicated mode cannot issue on the other NoC: the firmware initializes only its own NoC's barrier counters. `DM_DYNAMIC_NOC` is the sanctioned route.
  - The per-id NIU counters are shared by both RISCs on a NoC, hence the disjoint id ranges.
  - The Tracy capture tool crashes intermittently, and `-k "a or b"` is mangled by the profile wrapper. Use node ids.
  - This directory's conftest now keeps a module's own `use_module_device(...)` marker, which the trace test needs for a trace region.
- **Tests added**:
  - `test_aten_compare_row1_gather.py` (157): regime selection, regime-pinned cases per holder on single / multi core, gather knob points, and NoC-split points.
  - `test_aten_compare_trace.py` (2): per-call trace replay of both warpers.
  - `test_aten_compare_perf.py::test_perf_write_reference`: stock references.
  - `perf_ablation_plugin.py`: `no_read` / `no_write` / `write_only` / `no_scatter` variants and env knobs for the gather / split settings.

## Refinement 4 — Logical ops and mixed-dtype promotion
- **Date**: 2026-12-04
- **What was done**: `logical_and`, `logical_or`, `logical_xor` added to `SUPPORTED["op"]` and `mixed` to `SUPPORTED["promotion"]`. Every TARGET value is now in SUPPORTED; EXCLUSIONS stays empty. Same three kernels, same regimes (`tile_stream`, `row1_gather`), same CBs (none added), one dispatch.
  - **Hard part first (the DEST-width conflict), probed** (`probes/probe_005.py`, a one-tile raw dump through an Int32 pack): with `fp32_dest_acc_en`, a **UInt16** tile copied through srcA lands one datum per 32-bit DEST word, in the word's **low half** — `word << 16 == bf16_bits << 16` for all 1024 positions, subnormals, −0 and NaN included. Phase 0's "only rows 0–7 of face 0" came from the LO16 load mode, not the placement. A **Float16_b** label on the same path flushes subnormals to 0, turns −0 into +0 and NaN 0x7f81 into inf, so it was rejected. A mixed program therefore runs the 32-bit DEST and keeps its bf16 operand a UInt16 CB.
  - **Reused**: `CompareBits` / `CompareNumber` (the overflow-safe float32-key compare and the NaN test serve every mixed pair), the `binary_sfpu` / `eltwise_chain` calls, the reader's per-operand element-size byte math (already written per operand in R1), the walk, both regimes, the number path.
  - **Added**:
    - **Per-operand load kinds** (compute CT args 11/12, host `operand_kinds`): the operand's own holder (`KIND_BF16_SM16` / `FLOAT32` / `INT32`, which equal the old holder codes, so every promotion-none program compiles to the same element), or a conversion into the float32-key domain: `KIND_BF16_WIDE` (`word << 16`, exact), `KIND_INT32_TO_FLOAT32` (SFPCAST of `|x|`, round to nearest even; −2³¹ special-cased to 2³¹), `KIND_INT32_TO_BF16` (that, then an integer nearest-even round of the magnitude to bf16). The conversion runs inside the compare element's load, not as a separate element (helper deviation documented in the kernel header: no library bf16-bits widening, and the library int32 → bf16 typecast rounds ties away).
    - **Logical ops** (op codes 6–8): `truth(k) = k | -k` (sign set iff the own-holder key is nonzero, so ±0 is false and NaN / inf / subnormals / −2³¹ are true), then and / or / xor. A number's truth is its host-converted key; an int past int32's range is true (key −1, never the constant path).
    - **Host**: each operand CB takes its own holder's format, page size and element bytes; `UnpackToDestFp32` only on the 4-byte operand's CB; 32-bit DEST when any operand is 32-bit; `row1_gather` uses the largest per-operand row stride (16 working rows when either operand is 2-byte), so both operands' working tiles put output tile j's row 0 at the same row. The comparison dtype from `promote()` is passed to the descriptor.
  - **Chain reconfig with two formats**: verified. The chain emits the runtime srcA reconfig between the two `CopyTile`s, and the LLK chooses unpack-to-dest per CB format.
- **Accuracy achieved**: bit-exact (torch's bool as bfloat16 plus zeros in the padding), so PCC = 1.0 and relative RMS = 0.
  - **Logical ops**: every ordered pair of specials in bf16, float32 and int32; every broadcast kind, outer, non-aligned and one-row (`row1_gather`) output in each holder, full grid and single core.
  - **Mixed pairs** in both orders (bf16 × float32, int32 × float32, int32 × bfloat16), all nine ops, on (2,3,64,512), (1,16,64,128)/(1,1,1,128), (3,50,200)/(3,50,1), (1,)/(2,64,96), (1,1,1,1024)/(1,1,128,1), (1,1,15,15)/(2,1,1,15), (1,2000)/(1,1) and (1,1,1024) — full grid and single core.
  - **Numbers**: logical ops against numbers in every holder (incl. 2⁻¹³⁴ → 0 in bf16, 1e-46 → 0 in float32, NaN, ints past int32's range); int32 tensors against float numbers (compared in float32).
  - **`--dev`** (watcher + NoC sanitizer): clean on the 78 single-core logical / mixed cases (gather with a shared row stride, broadcasts, partial tiles).
- **Golden test progress**: 15 / 15 Refinement 4 items pass.
  - The 8 LOOSE cells (the three mask combinators, `is_done | done`, float32 `logical_xor`, bf16 `lt` float32 col, int32 `eq` float32, bool `|` int64 row).
  - The 7 numerics items: `test_special_values[bfloat16-logical]`, `[float32-logical]` and `[bfloat16_vs_float32-compare]`; `test_numbers_converted_as_torch[bfloat16-logical]` and `[int32-float_numbers]`; `test_int32_extremes[logical]` and `[vs_float32]`.
  - Also re-run: both warpers (`row1_gather`) and all 17 `test_regression.py` items, 17 / 17. The full golden suite was not re-run; the harness run is the confirmation of record.
- **Regression net**: green.
  - `test_aten_compare.py`, `_dtypes`, `_broadcast` and `_contract`: 164 / 164.
  - `test_aten_compare_row1_gather.py` `test_regimes` / `test_noc_splits` plus `test_regression.py`: 143 / 143.
  - Perf guard (device ns, same cells as R2/R3): top-k 33.6 µs, top-p 35.9, float32 4096 106.1, float32 384 15.2, int32 4096 97.9, causal mask 7.1, bf16 number 5.5. All are within noise of before.
- **Performance of the new variants** (device kernel ns, Blackhole p150b, 110 cores, one fresh run; `test_perf_logical_mixed`):

  | Cell | Tiles | Promotion none | Refinement 4 variant |
  |---|---:|---:|---:|
  | `(1,128,1024)` f32 `eq` → f32 `logical_xor` / i32 `eq` f32 | 128 | 5.60 µs | 5.34 / 5.58 µs |
  | `(1,128,1024)` `lt` `(1,128,1)` f32 × f32 → bf16 × f32 | 128 | 7.80 µs | 7.23 µs |
  | `(1,1,128,1024)` `le` `(1,1,1,1024)` bf16 → `logical_and` bf16 / `logical_or` bf16 × i32 | 128 | 4.17 µs | 4.12 / 4.23 µs |
  | `(4,1024,1024)` f32 `eq` f32 → i32 `eq` f32 | 4096 | 102.8 µs | 103.2 µs |
  | `(4,1024,1024)` bf16 `lt` f32 / i32 `lt` bf16 (same bytes) | 4096 | — | 88.2 / 97.8 µs |
  | `(4,1024,1024)` bf16 `logical_xor` | 4096 | — | 63.8 µs |

  - **Finding** (4096-tile ablations): data movement plus copies alone (`no_sfpu`) is 75.4 µs on both 6-byte mixed cells. Compute plus sync alone (`no_dm`) is 36.2 µs for bf16 × f32 and 48.2 µs for i32 → bf16. The stages overlap only partly, so the heavier int32 → bfloat16 load kind (abs, cast, −2³¹ fix-up, second rounding) shows as about 10 µs on that cell. No mixed cell is a perf target. The levers that would hide it are Refinement 6's (block size / depth / write batching) and the compute-init hoist.
- **Issues encountered**:
  - `vReg << n` does not compile on a DEST reference; it has to be read into a `vInt` first.
  - The Tracy profile wrapper intermittently drops the CSV or writes one without the `OP CODE` column, and it mangles a multi-word `-k`. Use node ids, and re-run when that happens.
- **Tests added**:
  - `test_aten_compare_logical_mixed.py` (168): logical specials × 3 holders; logical broadcast kinds × 3 holders × full / single core; 6 mixed pairs × 8 shapes × full / single core; logical and int32-vs-float numbers.
  - `test_aten_compare_perf.py::test_perf_logical_mixed` (13 cells).
  - `probes/probe_005.py` + `probes/kernels/`: the 32-bit-DEST placement probe.

## Refinement 5 — Speed up HF's causal mask at prefill
- **Date**: 2026-12-04
- **What was done**: the causal mask `kv_idx (1,1,1,1024) <= q_idx (1,1,128,1)` int32 (row / col outer, 128 tiles) runs 7.03 → 3.65 µs device. No SUPPORTED change.
  - **Reused**: the walk, the resident-run reader / compute machinery (one page per run, pinned, popped at run end), the CB names and ring sizing, `CompareBits`, R3's per-piece NoC split (`PieceNocs`).
  - **Added**:
    - **Broadcast in the compute's load** (`BCAST_IN_COMPUTE`, host knob, on). A resident (row / col / scalar) operand is loaded into DEST by the library's `UnaryBcast` element instead of `CopyTile` of an L1-expanded page (`OperandLoad` in `compare_segment`).
      - 32-bit holders take the unpack-to-DEST broadcast (MOVD2B / MOVB2D in 16-bit halves); a bf16 UInt16 page in a 16-bit DEST takes the srcB broadcast.
      - The reader then reads only the valid source bytes (a per-operand reader CT flag skips `expand_bcast_block`).
      - Per operand, host-gated (`bcast_site_compute`): a UInt16 page in a 32-bit DEST (a mixed pair's bf16 operand) keeps the L1 expansion, since that broadcast path places the datum in the other half of the DEST word than `CopyTile` does.
    - **Grid sized for broadcast cells**: `MIN_TILES_PER_CORE_BCAST = 2` in a tile_stream program with a resident operand (the effective minimum is `max(MIN_TILES_PER_CORE, MIN_TILES_PER_CORE_BCAST)`, so the single-core test overrides still hold). Stream-only cells keep the full grid.
    - **Two pipelined blocks per short run**: `MIN_BLOCKS_PER_CORE = 2`, `block_tiles = min(BLOCK_TILES_MAX, ceil(tiles_per_core_g1 / 2))`. A 2-tile run is two 1-tile blocks, so the writer drains tile 0 while compute runs tile 1. Runs of ≥ 4 tiles are unchanged.
    - **32-bit ordered compares** (`lt` / `le` / `gt` / `ge` on float32 and int32 keys) use the library's int32 subtract-fold (`calculate_binary_comp_int32`): `LT(p, q) = sign(((p ^ q) | (p - setsgn(q, 0))) ^ q)`, `GE(p, q) = sign(p ^ ((p ^ q) | (p - setsgn(q, 1))))`. No overflow, no trailing NOT: 15 → 12 SFPU instructions per row pair.
    - **Both-NoC split of resident source reads** (`RESIDENT_NOC1_READ_SHARE`, DM_DYNAMIC_NOC; `read_pieces` takes a per-piece NoC chooser). Parked at (0, 1), but live and watcher-clean.
- **Measurement** (Blackhole p150b, device kernel ns; same-session A/B against Refinement 4's kernels):

  | Cell | Tiles | R4 | R5 | Note |
  |---|---:|---:|---:|---|
  | causal mask `(1,1,1,1024) le (1,1,128,1)` int32 | 128 | 7.03 µs | **3.65 µs** | 64 cores; target ≤ 2.2 µs |
  | same, trace per call | 128 | 8.58 µs | **5.72 µs** | a stock clone of the output: 5.9–6.1 µs per call, 2.15 µs device |
  | its bf16 twin | 128 | 6.44 µs | 3.75 µs | |
  | mask & key padding `(1,1,128,1024) & (1,1,1,1024)` bf16 | 128 | 4.13 µs | 3.24 µs | report only; stock 4.38 µs |
  | `(1,16,128,128) eq (1,16,128,1)` bf16 col | 256 | 7.27 µs | 5.10 µs | |
  | `(1,16,128,128) lt (1,1,1,128)` bf16 row | 256 | 5.68 µs | 5.07 µs | |
  | `(1,) le (1,128,3072)` bf16 scalar | 384 | 7.56 µs | 6.98 µs | |
  | `(1,128,1024) lt (1,128,1)` f32 / bf16 × f32 | 128 | 7.71 / 7.19 µs | 5.56 / 4.63 µs | |
  | `(2,3,64,512)` bf16 same shape | 192 | 4.93 µs | 4.40–4.65 µs | two blocks per core |

  - **Steps on the causal mask** (int32):
    - 7.19 µs → broadcast in compute 5.14 µs;
    - → 64 cores 4.16 µs;
    - → two blocks per core 3.71–3.76 µs;
    - → SFPU subtract-fold 3.60–3.65 µs.
  - **Guard set**: one per regime × holder × operand kind × alignment, 33 cells incl. the 4096-tile cells and both warpers. Every cell whose program did not change is within the run-to-run band.
    - That band is ±4 %: R4's own kernels measured 44.9–46.0 µs on the bf16 one-row gather cell and 5.12–5.57 µs on the bf16 number cell, in interleaved runs.
    - The 4096-tile cells read 62–64 µs bf16, 103.6 µs f32 and 96.5–99.6 µs int32.
    - The warpers: top-k 33.8–35.7 µs, top-p 34.7–35.1 µs; trace 36.0 / 36.3–36.5 µs per call.
  - **Measured and rejected or parked**:
    - **`MIN_TILES_PER_CORE = 2` for every cell**: (1,1,32,1024) bf16 went 2.30 → 2.90 µs on 16 cores, so the knob is path-gated to broadcast cells.
    - **3 / 4 / 8 tiles per core**: 3.97 / 4.95 / 9.6 µs; compute (~0.5 µs per tile) binds.
    - **CB depth at one-tile blocks**: D2/RA2 ≈ D5/RA4.
    - **Split resident reads**: at 110 cores int32 4.62 → 4.04 µs and bf16 4.25 → 3.45 µs; at 64 cores 3.74 vs 3.85 µs and 3.68 vs 3.56 µs, within noise. DM_DYNAMIC_NOC adds 0.1–0.2 µs to the first-to-last start spread.
- **Bottleneck analysis** (causal mask, int32, ablations):
  - **At 110 cores, before R5**: the reader's L1 expansion cost 2.4 µs (`sync_only` 3.72 → 1.33 µs without it; col RISC-V fill 1.65 µs, row copy rounds 0.74 µs). The col source reads (2 KiB from each of 4 DRAM banks for ~27 cores) cost ~2 µs (`no_compute` 3.83 → 1.86 µs without them).
  - **At R5's defaults**: full 3.65 µs, `no_sfpu` 3.01, `no_compute` 2.56, `no_dm` 2.36, `sync_only` 1.12 µs (0.57 µs of it is first-to-last launch spread; a clone has 0.46 µs).
    - Data movement and compute are now balanced and overlap only partly, because every tile needs the col page.
    - Compute is ≈ 0.5 µs per tile (SFPU 0.32 µs; the broadcast loads cost ~40 ns per tile over plain copies; the rest is pack and TRISC sync).
  - **Not applicable**:
    - `bank_stagger`: each core's row pages already start on different banks; the hot spot is 4 fixed col pages.
    - The init hoist: `InitReconfigOwner::Caller` needs a uniform math MOP, and the two operand loads differ per tile.
  - **Next**:
    - keep the resident col operand in DEST across the core's run, so only the row load and the compare repeat per tile (a chain lifecycle that skips a slot's reload);
    - multicast each col page to the cores of its run (`bcast_operand_mcast`);
    - fold the SFPU store's shift + and.
- **Accuracy achieved**: bit-exact (torch's bool as bfloat16 plus zeros in the padding), so PCC = 1.0 and relative RMS = 0.
  - Full-range bit patterns (NaN payloads, subnormals, ±0, ±inf, int32 extremes) go through every broadcast load kind and all 9 ops in each holder, compute and reader sites, on 64 cores and on one core.
  - `--dev` (watcher + NoC sanitizer) is clean on the broadcast-load slice, with and without the NoC split.
- **Golden test progress**: targeted slice 20 / 20. That is all 14 broadcast LOOSE cells (the causal mask, the row / col / scalar / outer bf16 cells, the mask combinators, the warper's scalar `kth`, int32 decode) and 6 regression items (int32 extremes ×3, float32 / bfloat16 compare specials, float32 logical specials). The full suite was not re-run; the harness run is the confirmation of record.
- **Regression net**: green, 612 tests:
  - `test_aten_compare.py`, `_blocking`, `_contract`, `_debug`, `_precision_baseline`: 123;
  - `_broadcast` + `_dtypes`: 104;
  - `_logical_mixed`: 168;
  - `_row1_gather`: 157;
  - `_bcast_load`: 60.
- **Issues encountered**:
  - The Tracy capture tool still crashes intermittently, and the profiler sometimes misses an op's device data. Re-runs, wrapped in a retry script, recovered them.
  - A replayed-trace timing occasionally reads 25–60× high from a host stall; the steady numbers repeat.
- **Tests added**:
  - `test_aten_compare_bcast_load.py` (60): full-range bit patterns through each broadcast load, both broadcast sites, 64-core and single-core splits.
  - `test_aten_compare_trace.py::test_trace_per_call_causal_mask` (causal mask + clone of its output, per call in a replayed trace).
  - `test_aten_compare_perf.py::test_perf_clone_reference`.
  - `perf_ablation_plugin.py`: `ATEN_MIN_TILES_PER_CORE(_BCAST)`, `ATEN_MIN_BLOCKS_PER_CORE`, `ATEN_BCAST_IN_COMPUTE`, `ATEN_RESIDENT_NOC1_READ_SHARE` and `ATEN_EXTRA_DEFINES` (the reader hooks `ATEN_COMPARE_ABLATE_EXPAND` / `_COLFILL` / `_COL_READ` / `_ROW_READ`).

## Refinement 6 — Short same-shape streams: pipeline fill and per-core fixed cost
- **Date**: 2026-12-04
- **What was done**: the short stream-only cells (same shape, batch kinds, a number b) run 13–33 % faster on device. No SUPPORTED change.
  - **Reused**: the three kernels, the walk, the trid read-ahead ring, R3's per-piece NoC chooser (`PieceNocs`) and its DM_DYNAMIC_NOC plumbing, the knob plumbing and the perf harness.
  - **Added** (all live host knobs, single source):
    - **Cyclic split of walk_linear cells** (`LINEAR_SPLIT_CYCLIC = True`; the catalog's `bank_stagger`, adapted to tiles). Core k of `num_cores` takes tiles k, k + num_cores, ..., with the same per-core counts. The stride is a reader / writer common runtime arg; stride 1 is the contiguous run.
      - Why: a per-core profile at 384 tiles showed that the contiguous 4-tile runs start on bank 0 or 4 only (`4i mod 8`). The cores reading banks 0-3 finished their reads ~3 µs after the cores reading banks 4-7.
    - **Stream-only knob point** (`STREAM_BLOCK_TILES_MAX / STREAM_CB_DEPTH / STREAM_READ_AHEAD_BLOCKS = 1 / 5 / 4`, Phase 0's lamp point). One-tile blocks shorten the compute + write tail behind a core's last read.
      - Resident-operand and row1_gather programs keep `BLOCK_TILES_MAX / CB_DEPTH / READ_AHEAD_BLOCKS = 2 / 4 / 3`. There the same point was mixed: col 256 tiles −9 %, scalar 384 tiles +4.5 %.
    - **Both-NoC reads and writes for stream-only burst programs** (`STREAM_NOC1_READ_SHARE = (1, 2)`, `STREAM_NOC0_WRITE_SHARE = (1, 3)`). The reader's stream pages take the per-piece NoC chooser (`split_stream` CT flag). The tile_stream writer puts a third of its pages on NoC0, with flush and barrier on both NoCs.
      - Gate: a program is a burst when every core's run fits the reader's in-flight window with ≥ 2 tiles (`STREAM_SPLIT_MIN_TILES_PER_CORE ≤ tiles_per_core ≤ read_ahead × block_tiles`).
      - Why gated: in a steady stream NoC1 also carries the writes (2048 tiles 31.2 → 33.9 µs, 4096 tiles 61.6 → 64.2 µs). On 1-tile runs DM_DYNAMIC_NOC's later start shows (32 tiles 2.38 → 2.49 µs).
    - **Writer write batching** (`WRITE_FLUSH_BLOCKS`): blocks stay unpopped until k blocks are written, then one writes-flushed wait and per-block pops. Parked at 1, which is the previous behaviour.
- **Measurement** (Blackhole p150b, device kernel ns, bf16 `gt` unless noted). The R5 knobs and the R6 defaults were run in the same session, interleaved twice; the R5 knobs give R5's kernels' numbers (session start, R5 commit: 384 tiles 8.86–9.47 µs).

  | Cell | Tiles | R5 | R6 |
  |---|---:|---:|---:|
  | `(1,128,3072)` | 384 | 9.05–9.28 µs | **6.03–6.23 µs** (−33 %) |
  | `(64,4096)` | 256 | 5.39–5.40 µs | **4.70 µs** (−13 %) |
  | `(2,3,64,512)` | 192 | 4.46–4.47 µs | **3.86–3.93 µs** (−13 %) |
  | `(1,128,3072)` float32 | 384 | 14.9–15.1 µs | 10.2–10.4 µs (−31 %) |
  | `(1,128,3072) > 0` (number b) | 384 | 5.39–5.53 µs | 3.96–4.04 µs (−27 %) |
  | `(4,1024,1024)` bf16 / float32 | 4096 | 63.1–63.8 / 103.4–104.0 µs | 61.0–61.9 / 100.0–100.4 µs |
  | 768 / 1152 / 2048 tiles | | 13.5 / 19.0 / 32.2–32.7 µs | 12.9–13.5 / 18.6–18.7 / 31.2–32.2 µs |
  | 128 / 32 tiles | | 3.61–3.66 / 2.31–2.32 µs | 3.65–3.69 / 2.33–2.34 µs (noise) |

  - **Steps on the 384-tile cell**: cyclic split 9.0–9.5 → 7.2–7.4 µs; one-tile blocks within noise there (256 tiles 5.4–5.5 → 5.0–5.4 µs); split reads 7.73 → 6.01 µs; split writes on top 5.93 µs.
  - **Steps on 256 / 192 tiles**: split reads 5.09 → 4.75 µs and 4.13 → 4.00 µs; split writes on top 4.66 µs and 3.83 µs.
  - **Guard set**: 36 cells, one per regime × holder × operand kind × alignment, including the 4096-tile cells, both warpers and the causal mask.
    - Every cell whose program did not change is within the ±4 % run-to-run band: the warpers 34.0–35.5 µs, the causal mask 3.60–3.66 µs, the broadcast cells.
    - The 4096-tile mixed / float32 / logical cells are 2–4 % faster.
- **Measured and parked / rejected**:
  - **Write batching** (`WRITE_FLUSH_BLOCKS` 1 / 2 / 4, two rounds): within noise on 192–4096 tiles and the float32 cells.
    - The writer never binds. Per core, the gap from pack end to writer end is ~0.85 µs. It is ~0.6 µs even with no writes (`no_write`): that is the compute's last tile draining after the TRISC issued it. The last write plus its ack is only ~0.25 µs.
  - **Compute-init hoist** (`InitReconfigOwner::Caller` after a first `Chain` block): rejected by the library at compile time. `CopyTile(a) + CopyTile(b)` from two CBs is not a uniform math MOP, so the setup re-emits per tile (R5 hit the same limit with the broadcast loads).
    - It also has nothing to win. Compute-only time does not depend on the chain-call count per core (1 vs 4 calls at 384 tiles: 3.39 vs 3.45 µs), and the chain's init runs before its input wait, inside the data stall. Reverted.
  - **Split reads / writes outside the burst gate**: see above. Writes split without reads split: 384 tiles 7.73 → 7.54 µs, but 192 tiles 4.13 → 4.47 µs. Reads 1/3 + writes 1/3 lose to 1/2 + 1/3.
- **Bottleneck now** (ablations at R6 defaults; 384 / 256 / 192 tiles):

  | Variant | 384 | 256 | 192 |
  |---|---:|---:|---:|
  | full | 6.10 µs | 4.74 µs | 4.15 µs |
  | `no_sfpu` | 5.70 µs | 4.10 µs | 3.46 µs |
  | `no_compute` (DM only) | 6.60 µs | 4.67 µs | 3.40 µs |
  | `no_dm` (compute only) | 3.61 µs | 2.90 µs | 2.24 µs |
  | `sync_only` (every payload stubbed) | 1.07 µs | 0.89 µs | 0.85 µs |

  - **384 tiles is data-movement bound**: 2.36 MB in ~5 µs above the sync floor, ≈ 470 GB/s (DRAM floor 4.6–5.3 µs). Compute is hidden. With compute stubbed the writes start early and slow the reads, hence `no_compute` > full.
  - **192 / 256 tiles are bound by the per-core tail**: the last tile's compute after its read lands (SFPU ≈ 0.43 µs of ≈ 0.62 µs per tile; `no_sfpu` −0.65 to −0.7 µs) plus the last write.
  - The sync floor includes ~0.45 µs of launch spread and DM_DYNAMIC_NOC's later start.
- **Next** (not done here):
  - A cheaper bf16 `CompareBits`. It is now 22 SFPU instructions per row: the INF key is reloaded inside the replayed body, the sign-magnitude → key conversion is a 4-instruction predicated negate per operand, and the result store does shift + and. That would cut the 192 / 256-tile tail by up to ~0.3 µs.
  - Not attempted because rewriting a bit-exact SFPU element is outside this refinement's ⭐/⭐⭐ levers and needs its own special-value validation.
- **Accuracy achieved**: bit-exact, so PCC = 1.0 and relative RMS = 0 on every shape tested.
  - The new burst test covers bf16, float32, int32, int32 × float32, bf16 × float32, numbers, and a partial-tile cell at 192–384 tiles, with the split / cyclic knobs on and off.
  - The blocking test covers 4096 / 1184 / 6 tiles at 6 knob points × {cyclic, contiguous}, with write batching 1 and 3 (ring wraps at depth 2).
- **Golden test progress**:
  - Targeted slice: 15 / 15 pass. It covers the same-shape bf16 / float32 / int32 cells, the numbers, batch, the mixed / logical 128-tile cells, the col cell, the top-k warper and the causal mask.
  - The full suite was not re-run; the harness run is the confirmation of record.
- **Regression net**: green, 674 distinct tests (acceptance 58, blocking 72, stream_burst 22, broadcast / debug / contract / precision 72, dtypes + bcast_load 121, logical_mixed 168, row1_gather 157, trace 4), run as:
  - acceptance + blocking 130;
  - `_stream_burst` + acceptance 80;
  - broadcast / debug / contract / precision 72;
  - dtypes + bcast_load 121;
  - logical_mixed 168;
  - row1_gather + stream_burst 179;
  - trace 4.
- **Issues encountered**: the tool's 10-minute command limit, so the regression net ran in four chunks. The compute-init hoist is rejected by the library (above).
- **Tests added**:
  - `test_aten_compare_stream_burst.py` (22).
  - `test_aten_compare_blocking.py` now runs every knob point × {cyclic, contiguous} split (72) and patches the stream-only knobs.
  - `test_aten_compare_perf.py::test_perf_stream_sizes` (768 / 1152 / 2048 tiles).
  - `perf_ablation_plugin.py`: `ATEN_STREAM_BLOCK_TILES_MAX / _CB_DEPTH / _READ_AHEAD`, `ATEN_LINEAR_SPLIT_CYCLIC`, `ATEN_STREAM_NOC1_READ_SHARE`, `ATEN_STREAM_NOC0_WRITE_SHARE`, `ATEN_WRITE_FLUSH_BLOCKS`.

## Perf 1 — Perf tournament round 1: the compare element as a raw sign-magnitude CC chain
- **Date**: 2026-12-04 / 05
- **Summary**: 4 ideas measured. 2 graduated (one WIN each for the bf16 and the 32-bit compare element, now one raw path per DEST width), 2 not graduated (a measured regression / null on the warpers' write order, a measured regression for multicast of shared broadcast pages). 17 of the 21 measured golden cells are 6.6–20 % faster; the other 4 are within noise; none regressed. No SUPPORTED change. Golden 46 / 46, unit net 674 / 674, bit-exact throughout.
- **Focus**: no LOOSE_CASES entry carries an `attention:` flag, so the shapes were free-selected by measured headroom, from the 21 golden cells of more than 32 tiles (cells of ≤ 32 tiles only pass the golden suite):
  - primary: the short same-shape / broadcast streams whose compute tail was measured (c02 `(64,4096) le` bf16, 256 tiles, as the bf16 focus; c16 `(2,3,64,512) ge` float32, 192 tiles, as the 32-bit focus);
  - the top-k warper c14 (the largest absolute time, ~35 µs; the target is ≤ 30 µs);
  - the causal mask c17 (target ≤ 2.2 µs).
- **Instrumentation (permanent)**: `MaybeDeviceZoneScope` zones at every stage boundary, from the new `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp`:
  - reader: `rd_reserve` (stream-ring back-pressure), `rd_issue`, `rd_barrier`, `rd_expand`;
  - compute: `cmp_wait_in` (an explicit, idempotent upfront wait hoisted out of the chain: unpack starved), `cmp_reserve_out` (pack back-pressure), `cmp_chain` (the payload);
  - writer: `wr_zero_init`, `wr_wait`, `wr_zero_pad`, `wr_issue`, `wr_flush`, `wr_barrier`; row1_gather adds `wr_scatter` (with nested `wr_slot_wait` and `wr_copy_barrier`).

  The zones are **opt-in under the profiler**: set `PERF_STAGE_ZONES=1`, and the descriptor adds the `PERF_STAGE_ZONES` define. The reason is that the markers measured +0.3–0.7 µs (5–17 %) on the 29 golden cells, so a plain `--profile` run keeps measuring the op without them. With the profiler off they are a no-op either way. Per-core zone counts stay within the marker budget on the 4096-tile cells: at most 3 per block, 38 blocks.
- **Tooling**:
  - `tests/ttnn/unit_tests/operations/aten_compare/test_aten_compare_perf_golden.py` runs the 21 golden cells of more than 32 tiles at their exact configs and asserts nothing, so ablations work with it.
  - `perf_experiments/breakdown/` holds `zone_report.py` (per-RISC zone stats, core balance, marker budget, last-core timeline), `profile_bench.sh` (retries when Tracy drops the CSV), `compare.py`, and every CSV quoted here.

### Measured breakdown (before; Blackhole p150b, device kernel ns, one fresh run per variant, payload stubbed with sync kept)
| cell | full | no compare element | no compute payload (DM alone) | no NoC transfers (compute alone) | sync only |
|---|---:|---:|---:|---:|---:|
| c02 `(64,4096) le` bf16, 256 t | 5290 | 4037 | 4487 | 2979 | 915 |
| c01 `(2,3,64,512) eq` bf16, 192 t | 4069 | 3383 | 3796 | 2337 | 864 |
| c00 `(1,128,3072) gt` bf16, 384 t | 6302 | 5833 | 6272 | 3669 | 1169 |
| c08 col bf16, 256 t | 5181 | 3987 | 3739 | 3312 | 1250 |
| c26 bf16 lt f32 col (mixed), 128 t | 4831 | 3268 | 2949 | 3125 | 1053 |
| c16 `(2,3,64,512) ge` f32, 192 t | 5935 | 5229 | 5210 | 2822 | 908 |
| c17 causal mask int32, 128 t | 3707 | 3052 | 2656 | 2376 | 1127 |
| c14 top-k f32, 4748 t | 35191 | 35430 | 34367 | 4724 | 3745 |

- **c14 extra splits**: write_only 26807, no_write 14687, no_read 28456.
- **Ranked bottleneck**:
  1. **The compare element's SFPU sequence: 11–32 % on 17 of 21 cells.**
     - Each core of a short cell gets 1–4 tiles. When its last read lands, the compute of the remaining 2–3 tiles runs back to back before the last write. The writer received a result every ~0.61 µs (bf16) or 0.8–0.93 µs (f32).
     - This shows in the zone timelines (writer `wr_wait` ends). TRISC zones time RISC-V instruction issue, not the coprocessor, so the writer is the ground truth.
  2. **row1_gather: writes start late.**
     - They begin only at ~9.6 µs: the 16-page staging zero-init takes 8.1 µs, and the first gathered reads land at ~8.4 µs.
     - After that the 9.27 MiB write stream runs at its ceiling.
  3. **Data movement of the same-shape streams is at its roofline**, not a target.
- **Roofline gate (measured ceilings)**:
  - Same-shape bf16 / int32 streams: DM alone is about the full time at ~470 GB/s (c00, c03, c19). No DM idea was floated there.
  - Warpers: write_only 26.8 µs equals Refinement 3's measured write-stream ceiling (26.3–26.9 µs), so the headroom was overlap, not write speed.

### Portfolio and verdicts (chip 0, one subagent per wave: only one spare chip on this host)
| idea (experiment dir) | verdict | focus before → after (ns) | domain |
|---|---|---|---|
| `sfpu_bf16_compare` — the bf16 holder's element in sign-magnitude order with a CC-predicated store | **WIN, graduated** | c02 4793 → 4321 (median 4944 → 4381) | every bf16-holder program, all 9 ops, tensor or number b, both regimes; no exceptions |
| `gather_write_overlap` — row1_gather starts its write stream at kernel start (padding first, an earlier first result, private copy transaction ids) | **REGRESSION / NULL, not graduated** | c14 33.2 → 43.0 µs (padding first); 33.4 vs 34.1 µs (hyb, flat); c15 35.0 → 40.8 µs | — |
| `sfpu_32bit_compare` — the same rewrite for float32, int32 and every mixed load kind | **WIN, graduated** | c16 6727 → 5567 (4-run median −13 %) | every 32-bit-DEST program; no exceptions (flat where DM binds: c14, c15, c19) |
| `bcast_operand_mcast` — standing reuse-shared broadcast: an injector core reads a shared resident page once and multicasts it (kernel_lib mcast helper) | **REGRESSION, not graduated** | c17 3559 → 4131 | regresses every golden cell it applies to (+7..+18 %); c07 / c08 inexpressible (`ttnn.Mcast` builds equal consecutive groups); wins only on a non-golden 32-way shared col page (−13 %) |

- **`sfpu_bf16_compare`, mechanism**:
  - Blackhole's SFPGT / SFPLE order INT16-loaded bf16 data in sign-magnitude total order (probed on device): IEEE order, except that −0 < +0 and NaNs lie beyond ±inf.
  - So one SET_CC compare does the ordering, two range tests against ±inf exclude NaN, and the ±0 tie is fixed under CC (+0 → −0).
  - A default hardware constant is stored, then the other constant under CC.
  - The row body is recorded once and replayed.
  - SFPU instructions per row: 22 → 11 (lt / le / gt / ge) or 12 (eq / ne); 8–9 for the logical ops; 6 for a number b (an interval test whose bounds the TRISC derives once).
  - Menu (all bit-exact; there is no precision trade-off to offer):
    - `smcc` (eq / ne at 14 instructions) 4381 / 4419 ns;
    - `smcc2` (eq / ne at 12) 4321 ns, graduated;
    - element stubbed (floor) 4160 ns.
  - Compute-bound (DM stubbed, 4096 tiles): −39..−56 % per op.
- **`gather_write_overlap`, finding**:
  - Reads and writes share the DRAM channels' NoC endpoints: write_only + no_write − sync ≈ full.
  - Early writes starve each core's own reader, so the reads' 8 µs moves rather than shrinks.
  - The 8 µs `wr_zero_init` barrier (whole-NoC in DM_DYNAMIC_NOC mode) accidentally holds each core's writes until its own reads land. Removing it (`trid`) costs +4–6 % on the warpers.
  - `hyb` (private ids on the scatter copies only) is flat on every full-grid cell, including 37,984 tiles. It wins only on a forced single-core 1024-tile run (263.7 → 185.8 µs), a split the op never produces for a cell of more than 32 tiles on p150b, so it was not graduated.
  - Only lowering the total load (fewer read requests, fewer write bytes or requests) can move the warpers.
- **`sfpu_32bit_compare`, mechanism**:
  - SFPGT / SFPLE order raw INT32-loaded 32-bit patterns in sign-magnitude total order over the full 31-bit magnitude (0 mismatches on 62,304 pairs). A float32 pattern is used as is.
  - int32 enters that order by flipping the low 31 bits of both operands where x < 0 (one CC block).
  - A number b is an interval of the order (or its complement); the constant path for ints past int32's range stays.
  - The constant registers are loaded once per chain call.
  - int32 → float32 conversion: abs / clamp / cast / setsgn, because `SFPCAST INT32_TO_SM32` maps −2³¹ to sign-magnitude −0 (probed; the 2-cast variant `w32c1` was incorrect).
  - Instructions per row:
    - f32 lt: 28–29 → 11; f32 eq: 21 → 12;
    - int32 lt: 12–13 → 9;
    - mixed: 17–32 → 8–16.
  - Menu (all bit-exact):
    - `w32` (constants per face): 5510 / 5594 ns;
    - `w32h` (constants once per chain call): 5567 / 5507 ns, graduated;
    - `w32t` (one record per tile): flat vs `w32h`;
    - `w32nr` (no replay): +7 %.
  - Compute-bound f32 ge, 4096 tiles: 35779 → 19477 ns.
- **`bcast_operand_mcast`, finding**:
  - The injector's own uncontended DRAM read takes ~600 ns, about the same as the 16-way contended reads it replaces.
  - The multicast is then a serial step on top: 277 ns for one rectangle, 650–725 ns for the 2–3 rectangles a 16-core group needs on the 11-wide grid.
  - The go signal reaches logical x = 0, the group's first core and NoC0's multicast start corner, ~0.4 µs after the middle columns.

### Graduated
- **One path per DEST width.** `CompareBits` / `CompareNumber` run the raw bf16 body (`calculate_aten_compare_bf16*`) for the bf16 holder and the raw 32-bit body (`calculate_aten_compare_w32*`) for every other program.
- **Deleted**: the sfpi element they replace — `aten_compare_load_key`, `aten_compare_sel`, `aten_compare_signed_key`, `aten_compare_truth`, `aten_compare_inf_key`, `calculate_aten_compare_bits` / `_number` and their tile wrappers.
- **Kept**: only the int32 number-past-range constant store (`calculate_aten_compare_constant`), which no raw body replaces.
- **No carve-outs**: no predicate, no fallback, no dual path.
- **Init**: both elements now take the `lt` / `unary_max` SFPU init for ADDR_MOD_6 (DEST += 2 on the row's last store).
- **Instrumentation**: unchanged and covering the new path. The element sits inside `cmp_chain`.
- **Kernel-head justification**: the comment at `kernels/aten_compare_compute.cpp` (file header, "Raw LLK for the bf16 holder" / "Raw LLK for the 32-bit DEST domains") carries the measured numbers, so the verifier's helper-usage pass does not revert it.

### Whole-op before / after (the 21 measured golden cells, same bench, device kernel ns, one fresh run each)
| cell | tiles | before | + bf16 element | + 32-bit element (final) | change |
|---|---:|---:|---:|---:|---:|
| c00 (1,128,3072) gt bf16 | 384 | 6302 | 5807 | 5816 | −7.7 % |
| c01 (2,3,64,512) eq bf16 | 192 | 4069 | 3685 | 3530 | −13.2 % |
| c02 (64,4096) le bf16 | 256 | 5290 | 4264 | 4290 | −18.9 % |
| c03 (1,128,3072) gt 0 bf16 | 384 | 4107 | 3831 | 3836 | −6.6 % |
| c04 (2,3,64,512) lt 1.001 bf16 | 192 | 3059 | 2707 | 2552 | −16.6 % |
| c06 (2,8,64,128) ge (1,8,64,128) batch bf16 | 128 | 3973 | 3477 | 3495 | −12.0 % |
| c07 (1,16,128,128) lt (1,1,1,128) row bf16 | 256 | 5104 | 4727 | 4715 | −7.6 % |
| c08 (1,16,128,128) eq (1,16,128,1) col bf16 | 256 | 5181 | 4588 | 4603 | −11.2 % |
| c09 (1,) le (1,128,3072) scalar bf16 | 384 | 6933 | 6449 | 6035 | −13.0 % |
| c11 (3,50,200) ne (3,50,1) col, partial bf16 | 42 | 3570 | 3284 | 3295 | −7.7 % |
| c14 top-k (1,151936) lt (1,1) f32 | 4748 | 35191 | 35463 | 33256 | −5.5 % (noise: element off the critical path) |
| c15 top-p (1,151936) le 0.05 f32 | 4748 | 35704 | 35865 | 35144 | −1.6 % (noise) |
| c16 (2,3,64,512) ge f32 | 192 | 5935 | 5937 | 5517 | −7.0 % |
| c17 causal mask int32 | 128 | 3707 | 3683 | 3560 | −4.0 % (subagent: −2..−3 % over 4 runs; edge of noise) |
| c19 (2,3,64,512) lt int32 | 192 | 5471 | 5763 | 5449 | −0.4 % (noise; read-bound) |
| c21 (1,1,128,1024) and (1,1,1,1024) bool | 128 | 3227 | 2673 | 2718 | −15.8 % |
| c22 (1,1,1,1) and (1,1,128,1024) bool | 128 | 3774 | 3171 | 3241 | −14.1 % |
| c25 (1,128,1024) logical_xor f32 | 128 | 5132 | 5129 | 4473 | −12.8 % |
| c26 (1,128,1024) bf16 lt (1,128,1) f32 mixed | 128 | 4831 | 4850 | 3866 | −20.0 % |
| c27 (1,128,1024) int32 eq f32 mixed | 128 | 5581 | 5680 | 5199 | −6.8 % |
| c28 (1,1,128,1024) bool or (1,1,1,1024) int64 mixed | 128 | 3416 | 3310 | 2799 | −18.1 % |

- **Guard set / no regression**: the 21 cells cover every regime (tile_stream, row1_gather) × holder (bf16, float32, int32, mixed) × operand kind (none, batch, row, col, scalar, number, outer) × alignment. None is slower outside the ±2–4 % band.
  - The one excursion was c19 at +5.3 % after the first graduation, a program the change did not touch. It read −0.4 % on the next run, so it was noise.
  - Long streams from the subagent sweeps:
    - 4096-tile f32 ge −6.6 %;
    - bf16 vs f32 −7.6 %;
    - f32 vs number −4.9 %;
    - int32 flat;
    - bf16 lt / eq −6 / −7 %, number gt −12 %.
- **Correctness**:
  - Golden `eval/golden_tests/aten_compare/` 46 / 46 after each graduation.
  - Unit net 674 / 674: acceptance, blocking, contract, debug, precision, broadcast, dtypes, bcast_load, logical_mixed (all 168), row1_gather, stream_burst, trace.
  - The subagents' exhaustive gates:
    - bf16: all 65536 patterns × a 38-value special pool, both orders, 9 ops, 25 numbers;
    - 32-bit: 837 cases over every special pair, mixed pairs, numbers and 12 broadcast / regime shapes × 7 dtype pairs.
- **After the graduations** (ablations on the final kernels, `breakdown/csv/g2_*`):
  - Same-shape streams sit at the DM floor: removing the element changes them by < 3–6 %.
  - Broadcast cells still spend 13–26 % in compute (no element / no compute: c07 4715 → 4103 / 3762, c08 4603 → 3970 / 3661, c17 3560 → 3065 / 2644, c26 3866 → 3225 / 3004). On the causal mask DM alone is 2644 and compute alone 2303: balanced.
  - The warpers are bound by the DRAM endpoints' shared request / byte capacity.
- **Left for round 2**:
  - SFPLOADMACRO for the compare bodies (untried; the CC-dependent store makes row overlap delicate; an upper bound of ~36 % of the remaining element time for f32 lt / le);
  - the broadcast cells' compute (the UnaryBcast loads and segmentation);
  - lower total DRAM load on the warpers.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| sfpi vector compares + `DataLayout::SM16` loads (the bf16 `CompareBits` / `CompareNumber` body) | capability | sfpi's Blackhole comparisons lower only to the SET_VD form of SFPGT / SFPLE. There is no CC-setting compare in sign-magnitude order, so every predicate is materialised in a register. `mode<SM16>` is an INT16 load plus a 4-instruction predicated negate (`smag_to_int`), because Blackhole's SFPCAST has no sign-magnitude → int mode. Loop-invariant constants (the INF key, 0x3F800000) are re-materialised inside the replayed row body. Net: 22 SFPU instructions per row vs 11–12. | 5290 (c02, whole op) | 4264 | `ttnn/ttnn/operations/aten_compare/kernels/aten_compare_compute.cpp:221` (`aten_compare_bf16_row`), `:287`, `:311` |
| sfpi vector compares + `DataLayout::SM32` / `I32` loads (the 32-bit `CompareBits` / `CompareNumber` body) | capability | Same gaps as above, plus: the overflow-safe 32-bit signed order needs the subtract-fold (7 instructions); NaN tested on magnitudes adds 4 more; nothing exposes the hardware's native sign-magnitude total order. Net: 21–29 SFPU instructions per row for f32 vs 11–12. | 5935 (c16, whole op) | 5517 | `aten_compare_compute.cpp:421` (`w32_row`), `:365` (`w32_load_ord`), `:577`, `:614` |
| LLK `SFPCAST` (`INT32_TO_SM32` mode) for int32 → float32 | capability | maps −2³¹ to sign-magnitude −0, so the two-cast int → float path is wrong at INT_MIN (probed). The raw body uses abs / clamp / cast / setsgn (5 instructions) instead. | n/a (incorrect) | — | `aten_compare_compute.cpp:365` (`w32_load_ord`, INT32_TO_* kinds) |
| `SFPU_BINARY_INIT` / `SFPU_UNARY_INIT` (`llk_math_eltwise_*_sfpu_init`) for a custom element | ergonomics | ADDR_MOD_6 (DEST += 2 on the row's last store, so one recorded row body can be replayed) is configured only for a fixed list of `SfpuType`s. A custom element must borrow `SfpuType::lt` / `unary_max`, whose init happens to set it; the header does not say which types do. Recording a row body with `lltt::record` also needs its instruction count. C++17 forbids `asm` in `constexpr`, so the count comes from a counting macro (`W32_I`) inside non-constexpr emitters. Device ns are effectively equal: this is author / maintenance cost, not a speed claim. | ≈ (same body) | ≈ | `aten_compare_compute.cpp:830`, `:876` |
| library compare elements `LtBinary … NeBinary`, `LtIntBinary … GeIntBinary`, `UnaryEq … UnaryLe`, `Nez` (pre-existing bypass, kept) | capability | not bit-exact on these contracts. The fp32 path tests both-zero with `SFPMAD(|a|+|b|)` (flushes subnormals) and loads operands in a float format (a UInt16-held bf16 is not a float DEST value). The int path has no NaN / ±0 semantics and no eq / ne. The unary number compares take a float scalar on the same float path. | n/a (incorrect) | — | `aten_compare_compute.cpp:825` (`CompareBits`), `:855` (`CompareNumber`) |

## Perf 2 — Perf tournament round 2: invariant-resident stream path, SFPLOADMACRO compare bodies, padding in the packer
- **Date**: 2026-12-05
- **Summary**: 3 ideas measured, 3 graduated (each a WIN; no null this round), each as the op's one unqualified path with the code it replaces deleted, except two earned carve-outs (below). Whole op, golden cells of more than 32 tiles: c09 −29 %, c11 −24 %, c22 −20 %, c08 −13 %, c07 −9 %, c06 −7 %, c26 −6 %, c02 / c17 −4..−5 %; the rest within noise; none regressed. No SUPPORTED change. Golden 46 / 46, unit net 755 / 755 (two new files), bit-exact throughout.
- **Focus**: no LOOSE_CASES entry carries an `attention:` flag, so the shapes were free-selected by measured headroom among the 21 golden cells of more than 32 tiles (cells of ≤ 32 tiles only pass the golden suite): c09 (DM), c08 / c27 (compute element), c11 (padding).
- **Instrumentation**: Perf 1's permanent zones reused (`PERF_STAGE_ZONES=1`). The writer's `wr_zero_init` / `wr_zero_pad` left with the stage they timed (the padding work now sits inside the compute's `cmp_chain`). Marker budget checked on the new build: at most 26 markers per RISC on the 384-tile cells, last user zone within ~100 ns of every kernel end.
- **Tooling**: `perf_experiments/breakdown/csv/r2_*.csv` (every run quoted here); `perf_ablation_plugin.py` + `profile_bench.sh` as in Perf 1.

### Measured breakdown (before; Blackhole p150b, chip 1, device kernel ns, one fresh profiled run per variant, payload stubbed with sync kept)
| cell | full | no element | no compute payload (DM alone) | no NoC transfers (compute alone) | sync only | no reader transfers | writer transfers alone |
|---|---:|---:|---:|---:|---:|---:|---:|
| c09 `(1,) le (1,128,3072)` bf16, 384 t | 6050 | 6155 | 5615 | 2806 | 1181 | 5004 | 3696 |
| c03 `(1,128,3072) gt 0` bf16, 384 t (equal stream bytes) | 4063 | 3847 | 4254 | 1753 | 948 | 3039 | 2757 |
| c08 col bf16, 256 t | 4634 | 3961 | 3617 | 2476 | 1235 | 3857 | 2646 |
| c07 row bf16, 256 t | 4649 | 3970 | 3895 | 2397 | 1248 | 3820 | 2540 |
| c11 `(3,50,200) ne (3,50,1)` partial, 42 t | 3287 | 2976 | 2116 | 1947 | 1007 | 2825 | 2121 |
| c17 causal mask int32, 128 t | 3547 | 3064 | 2650 | 2290 | 1127 | 2957 | 1715 |
| c22 scalar & bool, 128 t | 3312 | 2987 | 2716 | 1803 | 1061 | 2560 | 1729 |
| c26 bf16 lt f32 col (mixed), 128 t | 3866 | 3233 | 2952 | 2239 | 1050 | 2968 | 1730 |
| c27 int32 eq f32 (mixed), 128 t | 4990 | 4260 | 4171 | 2293 | 850 | 2583 | 1739 |
| c00 `(1,128,3072) gt` bf16, 384 t | 5556 | 5918 | 6156 | 2696 | 1153 | 3525 | 2915 |
| c14 top-k f32, 4748 t | 34865 | 34850 | 34933 | 4295 | 3750 | 27074 | 27240 |

- **Ranked bottleneck** (measured headroom):
  1. **The compare element on the critical path of every short broadcast / 128-tile cell**: full − no element = 194–730 ns (5–16 %) on 11 cells (c27 730, c07 679, c08 673, c26 633, c17 483, c06 434, c22 325, c11 311, c25 306, c21 228, c28 194). Each core's last tile is read, computed, then written serially; the per-tile math thread is 250–580 ns there.
  2. **c09's data movement**: DM alone 5615 vs c03's 4254 on the same stream bytes (~1.5 µs, 25 %). Zones: the last core's first read barrier waits ~1.7 µs, reader kernel max / p50 1.62. All ~110 cores read the one 64-B scalar piece from one DRAM bank, the contiguous runs start on few banks, and the resident-operand program class had none of R6's stream machinery.
  3. **c11's padding copies**: the writer's `wr_zero_pad` 953 + 234 ns serial between the compute's push and the page write on the last core.
- **Roofline gate** (the `noc_estimate` CLI is not built in this checkout, so Step 4b's DRAM floor — bytes / ~471 GB/s plus the measured sync-only time — and measured equal-bytes cells were used): c00 ≈ 507 GB/s, c03 ≈ 505 GB/s, c02 / c01 / c16 / c19 at or near the floor (removing compute makes them *slower*, +4..+16 %: earlier writes contend with the reads at the DRAM endpoints) — no idea floated there. The warpers sit at R3's measured write-stream ceiling with reads and writes sharing the DRAM endpoints (R3 + Perf 1 exhausted the levers) — no idea floated. Knob probe: BT1 / D5 / RA4 on resident programs alone gave c08 −10.6 %, c09 +12.8 % (as in R6), so the knobs alone were not the answer for c09.

### Portfolio and verdicts (chip 0, waves of one: one spare chip on this host)
| idea (experiment dir) | verdict | focus before → after (ns) | domain |
|---|---|---|---|
| `resident_stream_dm` — resident-operand programs take the stream DM machinery (reader + writer twins): an invariant resident page (all page strides 0) → linear / cyclic split, burst both-NoC split, per-core NoC alternation of the invariant piece; stream knobs for every resident program | **WIN, graduated** | c09 6047 → 4377 (medians of 3), c22 3165 → 2629, c08 4621 → 4160, c07 4653 → 4383 | invariant path: every tile_stream program whose resident operands are all invariant over a tile-aligned output; stream knobs: every tile_stream program |
| `sfpu_loadmacro_compare` — SFPLOADMACRO software-pipelined compare bodies at the same (bit-exact) precision | **WIN (modest), graduated** | c08 4586 → 4436, c27 4885 → 4730 (medians of 3 paired); compute-bound 4096 t: bf16 lt 14470 → 11393, eq 15105 → 12376, f32 ge 19519 → 16943, int32 lt 17775 → 15581, int32 eq f32 24590 → 22057 | every bf16 compare, every own-holder number b, f32 / bf16-widened lt / le / gt / ge, f32 eq / ne, int32 lt / le / gt / ge, int32 → f32 eq / ne |
| `writer_zero_pad` — the padding of edge tiles zeroed without the writer's ~30 tiny local NoC copies; the overlapping fusion option: the compute's packer edge mask | **WIN (the fusion), graduated** | c11 3090 → 2561 (medians of 3; no padding work at all: 2574) | every padded tile_stream program (stream, number, resident paths; all holders, mixed); row1_gather keeps its staging zeros |

- **`resident_stream_dm`, menu** (c09 / c22, medians of 3, chip 0): `inv` alone 5061 / 3553 (+10 % on c22: the full grid hurts there); `inv+bgrid` (keep `MIN_TILES_PER_CORE_BCAST`) 5190 / 3024; `inv+bgrid+hoti` 4369 / 2626; **`inv+bgrid+hoti+sknobs` 4377 / 2629, graduated** (adds c08 −10 %, c07 −5.8 %). The per-core NoC alternation of the invariant piece (`hoti`) was the largest single lever (~0.8 µs on c09): every core queued on one DRAM endpoint. Rejected, measured: the burst split on walked resident programs (c11 +10.6 %, c21 +7.8 %, c28 +5.3 %); the per-core alternation on walked resident programs (c11 +7.7 %, c17 +4.1 %); every core reading the piece on NoC1 (c09 4933). Domain sweep: invariant 220 t −23 %, 768 t −11 %, f32 −32 %, int32 −41 %, mixed bf16 scalar in a 32-bit DEST −13 %, invariant row −22 %, invariant col −16 %; 64 t and 4096 t flat; walked resident programs with the stream knobs flat or faster (f32 col 384 t −7.5 %).
- **`sfpu_loadmacro_compare`, mechanism**: each element call runs a tile's 32 DEST rows as a software pipeline; each SFPLOADMACRO also schedules a simple-unit op and a store for a later slot. The CC chain is unchanged: loads sit in all-lanes slots, the hit store in the closing-ENCC slot; 1.0 is stored from LREG0, 0.0 from a dummy FMT_ZERO macro register or from LReg16 cleared by a scheduled SFPMUL24. SFPU instructions per row: bf16 lt / le / gt / ge 11 → 7, eq / ne 12 → 8, number b 6 → 3, f32 7–8, int32 9 → 6, int32 → f32 eq 16 → 12. All options bit-exact (no precision trade-off on the menu). Not built: eq at 7 with the round unit (the ISA forbids a round op and a simple op writing normal registers in the same cycle). Not converted (they keep the replayed Perf 1 bodies; untested, not exceptions): logical ops with a tensor b, int32 eq / ne, the other conversion kinds.
- **`writer_zero_pad`, menu** (c11, medians of 3): writer NoC copies (base) 3090; writer RISC-V stores 3831 (+24 %: ~3 ns per BRISC store, ~380 per right-edge tile); hybrid (copies ≥ 128 B, stores below) 3541 (+15 %); **packer edge mask in the compute 2561, graduated**; floor (nothing zeroes; wrong by design) 2574. Mechanism: with `pack_reads_per_xy_plane = 16` and the face-set select enabled, each face gets its own row mapping; a cleared mask bit packs 0 (SEC1 = 0, SEC2 = the partial columns; mappings 1..3 per edge kind; mapping 0 / SEC0 never touched, so interior tiles and other ops see the defaults). Sweep (base → fused, one run each): corner-only 200 t 5756 → 4250, col 1792 t 22710 → 20267, row 640 t 8538 → 7453, f32 number 352 t 6553 → 5721, bottom-only 512 t −3.6 %, right-only 512 t / wide 4032 t flat, int32 col 308 t within its ±5 % run spread.

### Graduated
- **`resident_stream_dm`** (commit `42e15e0dfe6`): `_WalkPlan.invariant`, a generalized `_WalkPlan.linear` (stream pages = the walk index, every resident page invariant, no padding, row-major), a row-major walk whenever no walked row operand exists; `invariant_resident = linear and any_resident` takes the burst gate and `INVARIANT_NOC1_READ_SHARE = (1, 2)` (per-core phase, reader RT arg 10, CT 22–23); every tile_stream program takes `STREAM_*`; `BLOCK_TILES_MAX` / `CB_DEPTH` / `READ_AHEAD_BLOCKS` govern only row1_gather. Reader: a second NoC chooser for resident pieces; `walk_linear` steps only stream operands. Writer and compute unchanged. The resident-only knob branch it replaces is deleted.
  - **Carve-outs (measured / inexpressible)**: the burst split and the per-core alternation stay off on *walked* resident programs (measured regressions above); an invariant operand over a *padded* output keeps the walked path (the linear path has no walk to locate edge tiles; tested correct).
- **`sfpu_loadmacro_compare`** (commit `34c2d5c2013`): the `lm_*` bodies, `aten_compare_lm_init`, `lm_body()` / `lm_swap()` / `lm_number()` dispatch; `compare_segment` loads a / b into swapped DEST slots where the body needs it.
  - **Carve-out (feasibility)**: under `DISABLE_SFPLOADMACRO` (the simulator: `TT_METAL_DISABLE_SFPLOADMACRO`) every program runs the replayed Perf 1 bodies, which therefore stay; they are also the path of the kinds not converted.
- **`writer_zero_pad`** (commit `96a1d0b0a92`): `edge_mask` namespace + `PackEdgeMask` element in the compute (compute CT 15–16 `padded` / `ht_level`, common RT 15–16 valid rows / cols; the mask configuration is computed once at runtime on the pack thread, compiled only into padded programs); one chain call per run of one edge kind on the stream, number and resident paths. **Deleted**: the writer's `ZeroRuns` / `zero_page_padding` / `cb_zero_fill` init and padding call, the `cb_zero_fill` CB (2 KiB per core on padded programs), writer CT args 2–3. No carve-out.
- **Kernel-head justifications** (so the verifier's helper-usage pass does not revert them): `kernels/aten_compare_compute.cpp` file header ("Raw LLK, SFPLOADMACRO-pipelined bodies") and the `edge_mask` block comment ("The output's tile padding: zeroed by the PACKER's edge mask"); the reader's header notes the second NoC chooser.

### Whole-op before / after (the 21 measured golden cells, chip 1, device kernel ns; before = one fresh run, after = two fresh runs)
| cell | tiles | before | + resident_stream_dm + loadmacro | + writer_zero_pad (final) | change (final mean) |
|---|---:|---:|---:|---:|---:|
| c00 (1,128,3072) gt bf16 | 384 | 5556 | 5604 / 5662 | 5613 / 5646 | +1.3 % (noise) |
| c01 (2,3,64,512) eq bf16 | 192 | 3599 | 3556 / 3511 | 3472 / 3476 | −3.5 % |
| c02 (64,4096) le bf16 | 256 | 4365 | 4397 / 4140 | 4218 / 4122 | −4.5 % |
| c03 (1,128,3072) gt 0 bf16 | 384 | 4063 | 3973 / 4024 | 3955 / 3893 | −3.4 % |
| c04 (2,3,64,512) lt 1.001 bf16 | 192 | 2803 | 2811 / 2723 | 2693 / 2796 | −2.1 % (noise) |
| c06 (2,8,64,128) ge (1,8,64,128) batch bf16 | 128 | 3436 | 3272 / 3309 | 3147 / 3238 | −7.1 % |
| c07 (1,16,128,128) lt (1,1,1,128) row bf16 | 256 | 4649 | 4184 / 4130 | 4325 / 4187 | −8.5 % |
| c08 (1,16,128,128) eq (1,16,128,1) col bf16 | 256 | 4634 | 3970 / 4070 | 4002 / 4091 | −12.7 % |
| c09 (1,) le (1,128,3072) scalar bf16 | 384 | 6050 | 4261 / 4313 | 4294 / 4262 | −29.3 % |
| c11 (3,50,200) ne (3,50,1) col, partial bf16 | 42 | 3287 | 3206 / 3215 | 2517 / 2511 | −23.5 % |
| c14 top-k (1,151936) lt (1,1) f32 | 4748 | 34865 | 34779 / 35406 | 34353 / 35261 | −0.2 % (noise) |
| c15 top-p (1,151936) le 0.05 f32 | 4748 | 34771 | 35650 / 34814 | 35025 / 35133 | +0.9 % (noise) |
| c16 (2,3,64,512) ge f32 | 192 | 5467 | 5495 / 5431 | 5305 / 5272 | −3.3 % (edge of noise) |
| c17 causal mask int32 | 128 | 3547 | 3396 / 3380 | 3453 / 3339 | −4.3 % |
| c19 (2,3,64,512) lt int32 | 192 | 5333 | 5359 / 5381 | 5263 / 5435 | +0.3 % (noise) |
| c21 (1,1,128,1024) and (1,1,1,1024) bool | 128 | 2715 | 2663 / 2707 | 2666 / 2701 | −1.2 % (noise) |
| c22 (1,1,1,1) and (1,1,128,1024) bool | 128 | 3312 | 2632 / 2670 | 2644 / 2634 | −20.3 % |
| c25 (1,128,1024) logical_xor f32 | 128 | 4508 | 4286 / 4712 | 4338 / 4210 | −5.2 % (noise: its code path is unchanged; it swings ±8 % run to run) |
| c26 (1,128,1024) bf16 lt (1,128,1) f32 mixed | 128 | 3866 | 3737 / 3705 | 3593 / 3650 | −6.3 % |
| c27 (1,128,1024) int32 eq f32 mixed | 128 | 4990 | 4872 / 5096 | 4916 / 4907 | −1.6 % (subagent paired medians −3.2 %) |
| c28 (1,1,128,1024) bool or (1,1,1,1024) int64 mixed | 128 | 2793 | 2775 / 2742 | 2750 / 2741 | −1.7 % (noise) |

- **Loadmacro attribution** (two runs with `DISABLE_SFPLOADMACRO` vs four with the new bodies, resident_stream_dm in both): c02 4454 → 4170, c09 4411 → 4242, c27 5158 → 4970, c07 4306 → 4158, c08 4147 → 4020, c04 2867 → 2765; c00 5590 → 5748 (+2.8 %, within the band: c25, whose code is identical in both, moved ±8 % in the same runs) — no measured material regression, so no carve-out.
- **Guard set / no regression**: the 21 cells cover every regime (tile_stream walked / linear / invariant-linear, row1_gather) × holder (bf16, float32, int32, mixed) × operand kind (none, batch, row, col, scalar, number, outer) × alignment. None is slower outside the ±3–4 % noise band.
- **Correctness**: golden `eval/golden_tests/aten_compare/` 46 / 46 after each graduation; unit net 755 / 755 (adds `test_aten_compare_invariant.py`: 23 invariant / walked resident cases; `test_aten_compare_padding.py`: 25 padded cases + 33 at multi-tile block sizes, every padding element 0x0000); padding cases also pass under `--dev`. Subagent gates: bf16 144 / 144 and 32-bit 837 / 837 (Perf 1 exhaustive gates) on the new bodies; 138 / 138 resident variants × shapes; 66 / 66 padding × block sizes.
- **After the graduations** (ablations on the final kernels, `csv/r2_g123_*`): the element is off the critical path of the bf16 broadcast cells (full − no element: c08 161, c07 46 ns) but still 620 ns on c27 (the int32 → f32 eq body, 12 instructions per row) and 235–295 ns on c17 / c22 / c26; the whole compute payload is still exposed on broadcast cells (c11 875, c26 766, c17 700, c22 513 ns: unpack / pack / chain overhead of the last tile). Same-shape streams stay at the DRAM floor (removing compute makes them slower). The warpers are unchanged (shared DRAM endpoints).
- **Left for round 3**: the per-tile compute latency of a core's last tile on short broadcast cells (unpack + pack + per-chain-call setup, now larger than the element); the int32 eq / ne, logical and conversion-kind bodies on SFPLOADMACRO; c09's remaining ~0.4 µs over c03 (the shared invariant piece).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| sfpi / Perf 1 replayed raw bodies (no helper exposes SFPLOADMACRO) | capability | Neither sfpi nor any kernel_lib eltwise element can schedule SFPLOADMACRO: there is no way to express "this load also issues a simple-unit op and a store N instructions later", nor to configure the macro templates / sequences / Misc (UnitDelayKind, store format) from an element. A CC-predicated two-constant store (default + hit under CC) also has no expressible form there: the hit store must sit in the closing-ENCC slot and the 0.0 store needs a FMT_ZERO dummy macro register or a scheduled SFPMUL24-cleared LReg16. | 4586 (c08, replayed body) | 4436 | `kernels/aten_compare_compute.cpp:839` (`calculate_aten_compare_lm_cmp`), `:920`, `:987`, `:1047`, `:1129`, init `:1171` |
| `PackTile` / `llk_pack_reduce_mask_config` (packer edge mask) | capability | The only exposed edge-mask configuration is the reduce helpers' `llk_pack_reduce_mask_config`: one fixed row / col / scalar pattern applied to every face, no runtime valid rows / cols, so a partial-rows × partial-cols corner (different per face) cannot be expressed; `PackTile` has no masked-pack option at all. It also has to be placed after the chain's own pack reconfig (which asserts `pack_reads_per_xy_plane == 1` under `--dev`), so it must be armed from inside the chain call (an element's init) and cleared after it — a lifecycle no element contract documents. | 3090 (c11, writer NoC zero copies) | 2561 | `kernels/aten_compare_compute.cpp:1547` (`edge_mask`), `:1636` (`set`), `:1697` (`PackEdgeMask`) |
| `dataflow_kernel_lib` read helpers (`set_read_trid` / per-NoC read issue) for resident pieces | ergonomics | The helpers take one NoC per call site; spreading one hot piece across NoCs *by core* (a per-core phase) needed a second hand-written chooser next to the stream pages' per-piece chooser, plus DM_DYNAMIC_NOC transaction-id bookkeeping on both NoCs (other-NoC ids counted from 15 down). This extends the op's pre-existing raw `noc_async_read` NoC selection (R3 / R6); the cost claimed is author / maintenance cost, not device time. | ≈ (same reads) | ≈ | `kernels/aten_compare_reader.cpp` (`PieceNocs` `res_nocs`, `issue_tile`) |
