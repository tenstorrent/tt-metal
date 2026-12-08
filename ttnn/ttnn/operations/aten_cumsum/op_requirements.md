# Operation Requirements: aten_cumsum

## Definition
- **Formula**: `out[i_0..i_{d-1}, k, i_{d+1}..] = ⊕_{j=0..k} cast_R(x[i_0..i_{d-1}, j, i_{d+1}..])` along `d = dim % rank`.
  - `⊕` is `+` for `op="sum"` (torch.cumsum) and `×` for `op="prod"` (torch.cumprod).
  - `cast_R` converts x to the result dtype `R = result_dtype(src, dtype)` **before** the scan, as torch does: float → int
    truncates toward zero, int → float rounds to nearest even, bool → 0 / 1, float32 → bfloat16 rounds to nearest
    even.
  - Float results accumulate in float32 on the SFPU. A float32 sum carries a compensated `(hi, lo)` pair, with
    `lo = 0` once the sum is not finite. A bfloat16 result is rounded once, to nearest even, from the float32 value.
  - Integer results are exact and wrap modulo 2^32; a narrow result (int16 / int8 / uint8) wraps to its width.
  - The output's tile padding is zeros.
- **PyTorch Reference**:
  ```python
  def pytorch_aten_cumsum(x, dim, op="sum", result="float32"):
      fn = torch.cumsum if op == "sum" else torch.cumprod
      return fn(x, dim, dtype=getattr(torch, result))  # held in the result's holder: int64 wrapped to int32
  ```
  (`eval/golden_tests/aten_cumsum/helpers.py`: `pytorch_aten_cumsum`, `to_holder`, `check_cumsum`.)
- **Import Path**: `from ttnn.operations.aten_cumsum import aten_cumsum`
- **Function Signature**:
  ```python
  aten_cumsum(x: ttnn.Tensor, dim: int, *, op: str = "sum", src: str = None, dtype: str = None,
              memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor
  ```
  - `x`: src's holder (float32 / bfloat16 / int32), TILE, interleaved.
  - Result: x's shape, in the result dtype's holder, TILE, `memory_config` placement (DRAM interleaved by default),
    always a new buffer.
  - One `generic_op` dispatch per call.
  - There is no `compute_kernel_config`: the contract fixes float32 accumulation (`fp32_dest_acc_en`, no approx).

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **Variant isolation (prompt rule, every refinement)**: each op, dtype pair and dim_kind is its own compile-time compute variant. Adding or speeding up one MUST NOT slow down the others. Re-measure (32, 32768) and (1, 32, 64, 256) (and, after Refinement 3, the row-split regime) before and after every refinement; a difference within ~2–3% is noise.
> **Numbering**: `op_design.md`, the prompt and the golden `feature_spec.py` comments number the generality rounds
> R1–R5. This queue interleaves perf slots, so prompt R1 → Refinement 1, R2 → 2, R3 (bfloat16) → 4,
> R4 (int / bool) → 5, R5 (prod) → 7. Refinements 3, 6 and 8 are perf.
> **Acceptance gate**: `helpers.check_cumsum`'s per-element rule is the gate for every float cell:
> - torch's value where every float32 order is exact;
> - elsewhere within `2·sqrt(n)·2^-23·M`;
> - NaN / ±inf exactly where torch has them;
> - zero output padding.
>
> PCC / RMS defaults are far looser.

### [x] Phase 0 — Core Implementation

- **SUPPORTED op**: [sum]
- **SUPPORTED dtype**: [float32]; **out_dtype**: [float32]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: dim_kind = [last]; alignment = [tile_aligned]
- **Regime**: `stream_rows` (op_design.md → Blocking Model).
  - Per tile: unpack-to-dest → 32-bit `transpose_dest` → compensated SFPU row scan (state in LREG4–7) → transpose
    back → pack.
  - Block: `block_row_tiles × block_w_tiles ≤ BLOCK_TILES_MAX = 16`, `CB_DEPTH = 2`.
- **Cores**: `row_tiles` (independent) is spread over the full grid (`split_work_to_cores(row_wise=True)`).
  - The scan axis `w_tiles` stays on one core, so one-row-of-tiles shapes run on 1 core.
  - This is by design: the dependent split is the deferred `row_split_exchange` regime, which is Refinement 3.
- **Compute config**: fixed HiFi4, `fp32_dest_acc_en=True`, `math_approx_mode=False`, `cb_input_tiles` tagged
  `UnpackToDestFp32`.
- **Golden baseline**: 5 / 42 passing, 37 xfail_expected, 0 supported_fail / xpass_drift / xfail_wrong_mode
  (`verifier_report.json`).
- **Precision baseline**: PCC ≥ 0.999999999, rel RMS ≤ 1.0e-7, worst element 0.39–0.58 units of `sqrt(n)·2^-23·M`
  (bound 2).
- **Device-kernel baseline**:

  | Shape | Device time | Cores |
  |---|---|---|
  | (32, 32768) | 478.5 µs | 1 |
  | (1, 32, 64, 256) | 12.7–13.1 µs | 64 |
  | (64, 2048) | 32.7 µs | 2 |
  | (32, 4096) | 62.3 µs | 1 |

### [x] Refinement 1 — Non-aligned shapes on the last-dim scan

**Goal**: add `"non_aligned"` to `SUPPORTED["alignment"]`, natively in-kernel on regime `stream_rows`
(dim_kind `last`, the only dim_kind supported at this point).
- x's tile padding must not reach any result. It comes after the valid data along the scan, and padding rows are
  their own SFPU lanes, so the carry restart per row of tiles already confines it. No input masking is needed.
- The output's tile padding is written as zeros **by selection or fill, never by a 0/1 multiply** (NaN × 0 = NaN):
  - padding columns (≥ `w_valid`) of each row's last tile;
  - padding rows (lanes ≥ `h_valid`) of every tile in a matrix's last row of tiles.
- Rank 1 `(W,)` is one row of `(1, W)`.

Cells moved to passing (5):
- `test_op_loose[1x151936_dim-1]` (**perf-flagged**)
- `test_op_loose[3x50x200_dim-1]`
- `test_op_loose[1000_dim0]` (sum)
- `test_poisoned_padding[3x40x70_dim-1]` (sum)
- `test_poisoned_padding[100_dim0]`

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **Anchor for Refinement 3 (perf 1).** The second perf-flagged case, (1, 151936) float32 sum along the last dim, is
  `non_aligned`. This refinement puts its whole contract in SUPPORTED so the first perf slot optimizes the real
  config.
- This is a knob-turn on the built scheme (op_design.md, "TARGET axes → refinements"). It adds no loop nest and no new
  CB. The host geometry (`tensor_row_tiles = lead × ceil(H/32)`, `H = 1` for rank 1) is already alignment-aware.
- **Mechanism caps (op_design.md, Blocking Model → Mechanism caps).** The padding-row zeroing runs on *every* tile of
  a matrix's last row of tiles, i.e. **between scan calls of the same row**. Any SFPU code there must use only
  LREG0–3, and must not run an SFPU init that reprograms constants through LREG0 mid-row: the carry lives in LREG4–7.
  Zeroing the H-padding lanes on the **input** tile instead also zeroes their results (a scan of zeros is +0); the
  W-padding columns still need output zeroing.
- **Build it performantly.** Edge handling must be a compile-time variant, or touch edge tiles only, so the
  tile-aligned cells do not slow down. On (1, 151936) every tile is an H-edge tile with 31 padding lanes. Zero them in
  DEST on the SFPU, not with RISC-V stores over 31/32 of every L1 tile. This shape will still run on one core (about
  2.2 ms); that is expected, and Refinements 3 and 6 are its perf work.
- **Tests.** Extend the acceptance test with:
  - a non-aligned W in a multi-row block (one ragged last tile per row);
  - several matrices with H % 32 ≠ 0 (padding lanes in the middle of the row-of-tiles sequence);
  - rank 1;
  - a W-segment block boundary inside a padded row.
  - The poisoned-padding upload is `pad_value=NaN, preserve_nan_values=True`.

**Done when**: the 5 named cells pass. supported_fail / xpass_drift / xfail_wrong_mode stay 0. Acceptance and precision
baseline are green. Device-ns of (32, 32768) and (1, 32, 64, 256) is unchanged within noise.

**Outcome**: the 5 named cells pass (golden slice). Device-ns unchanged: (32, 32768) 478.04 → 478.21 µs,
(1, 32, 64, 256) 12.31 → 12.33 µs (the aligned build carries no edge code). New: (1, 151936) 2412.9 µs on 1 core
(0.508 µs/tile vs 0.467 aligned; the per-tile H-padding pass is ~41 ns/tile), (3, 50, 200) 5.13 µs on 6 cores.

### [x] Refinement 2 — Scans down columns and over outer dims (regimes `stream_columns`, `stream_outer`)

**Goal**: add `"second_last"` and `"outer"` to `SUPPORTED["dim_kind"]` as two new compile-time regimes. Both must work
for both alignments, because SUPPORTED is a rectangle and Refinement 1 is in.

- **`stream_columns`** (dim = second-to-last):
  - Scan down tile columns. This is the SFPU's native direction, so there are no transposes.
  - A column's 32-lane compensated `(hi, lo)` carry is held in LREG4–7 from tile to tile. It restarts for every column
    of tiles of every matrix.
  - The independent axis `lead × w_tiles` (columns of tiles) is spread over the grid.
  - The block is `block_h_tiles × block_cols`, walked one column at a time. Tiles sit at page stride `tensor_w_tiles`.
- **`stream_outer`** (an earlier dim):
  - Whole tiles combine elementwise at stride `inner = prod(shape[d+1:-2]) × h_tiles × w_tiles` tiles.
  - Each element is its own scan: a compensated two-sum per element with a `(hi, lo)` carry per tile position, held in
    L1 (`cb_carry_state`, design) or DEST. There is no in-tile scan.
  - The independent axis `outer_lead × inner` (tile positions) is spread over the grid.
- **Non-aligned in both.** x's padding must never reach a result and the output padding must be zeros.
  - `second_last`: padding columns are their own lanes; padding rows come after the valid rows along the scan.
  - `outer`: padding positions scan among themselves into the output's padding, which must be zeroed.

Cells moved to passing (9):
- `test_op_loose[1x2x2x256x256_dim-2]`
- `test_op_loose[4x50x33_dim-2]`
- `test_op_loose[8x4x32x64_dim0]`
- `test_op_loose[5x3x20_dim0]`
- `test_nan_inf[64x40_dim0]`
- `test_nan_inf[6x32x64_dim0]`
- `test_poisoned_padding[3x45x33_dim-2]`
- `test_poisoned_padding[2x3x50x20_dim1]`
- `test_cancellation[2x1024x64_dim1]`

**Implementation skill**: /interleaved-parallel, /memory-layouts

**Verifier notes**:
- **Ordering.** This is the most structural generality item left: two new block schedules, page walks and compute
  variants. Landing it before the dtype and op refinements means R4, R5 and R7 extend three regimes once, instead of
  being rebuilt under them.
- **Blocking model.** These are new **independent-axis** regimes with no cross-core combine, so they are not a scheme
  change. The design's dependent splits for these dim_kinds (`column_split_exchange`) stay deferred and are out of
  scope.
  - `/interleaved-parallel` covers splitting the new independent axes over the full grid.
  - `/memory-layouts` covers the non-aligned edge rule in the new walks.
- **MUST (prompt Rules): float32 sums compensated, with the finite guard.**
  - Tile to tile for `second_last`.
  - Element by element for `outer`: a Kahan/two-sum step that holds `lo = 0` once the sum is not finite
    (`test_nan_inf[6x32x64_dim0]` checks it).
- **Build it performantly**, to the Phase 0 standard:
  - the full grid on the new independent axes;
  - one barrier per block on both dataflow halves (page-strided tile reads are still whole 4 KiB pages);
  - nominal push/pop counts on ragged blocks;
  - every CB sized from block knobs (never `h_tiles` or the scan length).
- **L1 ledger.** Move `cb_carry_state` (and any other new CB) from the deferred section of `l1_ledger.md` into the
  built table, with axis accounting and the per-regime traffic budget.
- **Regime selection** is extended in the program descriptor. The `last` path MUST NOT slow down (prompt).
- **Acceptance cases.** Add multi-batch columns (a carry not restarted per batch's column shows), more columns than
  cores, a ragged H block, and an outer dim over partial matrices.

**Done when**: the 9 named cells pass, with 0 in every loud category. The dim_kind=`last` device-ns is unchanged within
noise. `op_design.md` / `l1_ledger.md` mark both regimes built.

**Outcome**: the 9 named cells pass (golden slice, with 3 `stream_rows` representatives), and `SUPPORTED["dim_kind"]` is
`[last, second_last, outer]`. The cells inside SUPPORTED are exactly the 19 float32-sum golden cells.
- `last` device-ns is unchanged against Refinement 1 on the same machine: (32, 32768) 478.2 → 478.2 µs; (1, 32, 64, 256)
  median of 3 is 12.83 → 12.71 µs (that shape's noise band is 11.9–12.95); (64, 2048) 32.25 → 32.24 µs.
- New regimes: `stream_columns` (1, 2, 2, 256, 256) runs in 5.6 µs on 32 cores; 448 columns × 3 tiles in 35–36 µs on
  110 cores. That shape is dataflow-bound: 34.0 µs with all chain compute stubbed, against 30.8 µs for its
  `stream_rows` twin on the same bytes. The column walk is same-bank strided. An h-major issue-order probe moved it
  about 2%, inside noise, so it was not kept.
- `stream_outer` on 240 positions × D = 4 runs in 21–22 µs, dataflow-bound near its DRAM floor. D = 64 on 4 positions
  takes 57.1 µs and is compute-bound at about 0.9 µs per tile, because unpacking x, hi and lo is serialized with the
  ~24-instruction-per-vector SFPU two-sum.
- Next lever, not tried here because it is a perf-round restructure: keep the carry for several steps in one DEST
  window instead of 1 position × 1 step per window. That means a multi-tile SFPU pass, or full-sync DEST.

### [x] Refinement 3 — Split the perf-flagged top-p rows across the grid (`row_split_exchange`)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` marks both top-p cases as the perf shapes (the inline `: perf` notes). The prompt's
§ Performance gates them:

| Shape | Gate | Whole-tile DRAM floor | Today |
|---|---|---|---|
| (32, 32768) float32, dim −1 | ≤ 24.4 µs | 16.4–18.8 µs | 478.5 µs on 1 core |
| (1, 151936) float32, dim −1, non_aligned | ≤ 113 µs | 76.0–87.2 µs | ≈ 0.47 µs/tile × 4748 tiles on 1 core after Refinement 1 |

- Both are a single row of tiles, so `stream_rows` runs them on 1 of 110 cores.
- They are compute-bound on the math thread at ≈ 0.47 µs/tile (implementer's ablation). The headroom is occupancy.
- Build the design's deferred regime **`row_split_exchange`** (op_design.md → Regimes, and "Tensix-to-Tensix contract
  of `row_split_exchange`"):
  1. Split `w_tiles` into K resident chunks, one per core.
  2. Each core scans its chunk locally and exports its state band.
  3. A root gathers the K bands and multicasts the array once.
  4. Each core folds the bands before it into its own offset and adds it.
- Relevant catalog patterns in `ttnn/ttnn/operations/examples/master.md`:
  - `width_split`: split a one-tile-row-tall tensor along W;
  - `tensix_all_reduce`: for a 1-D line with a tiny payload, root gather + one multicast, every core working;
  - the multicast helper (`ttnn.Mcast` + `McastArgs`).
- This is a ⭐⭐⭐ T3 restructure, so it is the whole phase. No SUPPORTED change.

**Verifier notes**:
- **MUST (prompt Rules):** the float32 carry stays a compensated `(hi, lo)` pair **chunk to chunk and core to core**,
  with the finite guard. The design's step 4 folds the bands with the same two-sum.
- **No serial chain.** A chain where core i waits for core i−1 is the rejected `chain_carry` row.
- The padding zeroing from Refinement 1 must still apply after the offset add. On (1, 151936), lanes 1–31 of every
  band hold poison, which stays in its own lanes.
- Select the regime exactly by the design's predicate and add the regime-pinned tests it requires: one shape per
  regime on the 110-core grid, plus one that falls back to `stream_rows` because `chunks_per_row < 2`. (64, 2048)
  (2 rows × 64 tiles) also selects the split.
- Validate by building the variant and measuring device-ns. Do not infer the win from a remove-one-stage ablation.
- Record SOL / measured / gap per shape in `changelog.md` (prompt § Performance). Move the regime's CBs into the built
  part of `l1_ledger.md`.

**Done when**:
- Measured device-ns improves on both flagged shapes, toward ≤ 24.4 µs and ≤ 113 µs, with SOL / measured / gap
  recorded.
- The golden suite is green.
- No regression across the config-spanning guard set (one representative per kernel path × placement):
  - (1, 32, 64, 256), the `stream_rows` many-rows path;
  - (32, 4096), a `stream_rows` fallback or split, whichever the predicate picks;
  - one `second_last` and one `outer` cell from Refinement 2;
  - one L1-interleaved output.

**Outcome**: built and selected by the design's predicate; golden slice green, guard set unchanged.
- (32, 32768): 478.2 → 30.4–30.9 µs on 110 cores (SOL 16.4–18.8 µs, gate 24.4 µs).
- (1, 151936): 2413.1 → 121.2–122.5 µs on 110 cores (SOL 76.0–87.2 µs, gate 113 µs).
- (64, 2048) and (32, 4096): 32.2 → 8.0 µs and 61.9 → 8.2 µs.
- The bottleneck is now DRAM traffic serialized around the exchange: on (1, 151936) a ~52 µs read phase (~374 GB/s),
  then a ~70 µs write phase (~278 GB/s). The scans hide under them except at the phase boundary.
- Kept: a block cap of 8 inside a chunk (126.6 → 121.2 µs). Parked: the bank stagger (neutral, compiled out).
  Rejected: the writer on NoC0 (hangs in dedicated-NoC mode).
- Next, not done here:
  - overlap the read and write phases with a multi-round split, a scheme change (overlapped DRAM rate ~400 GB/s,
    i.e. ~97 µs on qwen);
  - `row0_compact` (Refinement 6) for the qwen reads;
  - K, the fold and the write rate (Refinement 8).

### [x] Refinement 4 — bfloat16 inputs and results

**Goal**: add `"bfloat16"` to `SUPPORTED["dtype"]` **and** `SUPPORTED["out_dtype"]`. It must work across all three
regimes, both alignments and op `sum`.
- bfloat16 x enters the float32 DEST exactly.
- Every float result accumulates in float32. A float32 result keeps the compensated carry.
- A bfloat16 result is rounded **once, to nearest even** (ties to even) from the float32 value, on the SFPU before
  packing.
- float32 x into a bfloat16 result (`dtype="bfloat16"`) rounds each x to bfloat16 (RNE) **first**, then sums in
  float32, as torch converts first.
- bfloat16 x into a float32 result takes the compensated float32 path.

Cells moved to passing (4):
- `test_op_loose[4096x64_dim-1]` (bf16 → bf16)
- `test_op_loose[3x50x200_dim1]` (bf16 → bf16, second_last, non_aligned)
- `test_op_loose[8x1000_dim-1]` (bf16 → float32)
- `test_cancellation[32x1000_dim-1]` (bf16 → bf16)

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Scope of the skill.** Apply its dtype / CB-format / unpack-to-dest parts only.
  - Do **not** expose `compute_kernel_config`: the contract fixes `fp32_dest_acc_en=True`, no approx.
  - Its "zero kernel changes" pass condition does not hold here: the RNE pass is a kernel change.
- **Init-ownership hazard. Read this before writing code.**
  - `stream_rows` emits `copy_init` and then `transpose_dest_init` **once per kernel**. That is correct only because
    a 32-bit unpack-to-dest `copy_tile` runs no math MOP.
  - A bfloat16 copy through srcA runs the datacopy MOP that `transpose_dest_init` overwrites.
  - The program descriptor asserts `x.dtype == float32` for exactly this reason. Relax it only together with one of:
    - unpack bfloat16 to DEST as well, after checking that the unpacker converts Float16_b → fp32 exactly;
    - re-own the inits for the bfloat16 variant.
  - The implementer's breadcrumb in `agent_logs/` documents the chain hoist-gate side.
- **Ties.** The stock pack of a float32 DEST into bfloat16 rounds ties **away from zero**, and the golden bfloat16
  cases hold ties on 1.0–2.3% of their outputs. Round on the SFPU before packing, structured like
  `calculate_typecast_fp32_to_fp16b`. Pin it to LREG0–3, and keep its init out of the middle of a row (mechanism
  cap).
- **Rectangle.** float32 → bfloat16 has no golden cell. Cover it in the acceptance test, or put it in EXCLUSIONS with
  a stated structural reason (it is not a precision escape hatch).
- **L1 ledger.** A bfloat16 input page is Float16_b (2048 B). Run the page-format-vs-DEST audit on every new CB
  format.
- The float32 variants MUST NOT slow down.

**Done when**: the 4 named cells pass and every loud category is 0. Every bfloat16-result output in the exact region
equals torch's (no tie rounded away or truncated). The float32 cells' device-ns is unchanged within noise.

**Outcome**: the 4 named cells pass (golden slice: 14 passed incl. float32 representatives of every edited path, 3
xfailed); `SUPPORTED["dtype"]` / `["out_dtype"]` are `[float32, bfloat16]` with no EXCLUSIONS (float32 → bfloat16 is
built and pinned in `test_aten_cumsum_bf16.py`).
- Exact region: every bfloat16-result output equals torch's on the golden inputs (261274 / 261274, 29891 / 29891,
  136 / 136; float32 → bf16 top-p 253290 / 253290); a deliberate ties row rounds every tie to even in all four paths, and
  fails on 1536 / 6144 outputs ("ties rounded away from zero") with the SFPU rounding disabled.
- Mechanism: bf16 x through srcA, with `stream_rows` / row-split pass A re-owning `transpose_dest_init` / the datacopy
  init per tile; an LREG0–3, init-free SFPU RNE pass before the pack (and before the scan for float32 x → bf16).
- float32 device-ns unchanged: the float32 compute builds are byte-identical (TRISC `.text` md5) before / after, and
  the measured spread (e.g. (32, 32768) 30.1 / 30.8 µs, (1, 151936) 119.9 / 122.2) is run noise.
- bf16 variants run at or below their float32 twins on every DRAM-bound full-grid shape measured (e.g. rows
  (4, 3584, 96) 16.8 µs bf16 → bf16 vs 30.3–31.8 float32).

### [x] Refinement 5 — Integer and bool inputs, integer results

**Goal**: add `"int32"` and `"bool"` to `SUPPORTED["dtype"]` and `"int32"` to `SUPPORTED["out_dtype"]`. It must work
across all three regimes, both alignments and op `sum`.
- Integer scans use **exact wrapping 32-bit integer arithmetic on the SFPU** (`SFPIADD`, structured like
  `add_int_sfpu.h`), never through float32. An int64 result held in int32 wraps modulo 2^32.
- A narrow result (`dtype="int16" / "int8" / "uint8"`) is wrapped to its width at the output: int16 / int8 are the
  low bits sign-extended, uint8 the low 8 bits.
- Conversions happen first:
  - bool (0.0 / 1.0 in bfloat16) → 0 / 1;
  - int → float rounds to nearest even (to bfloat16 through float32);
  - float → int truncates toward zero.
- int32 x is tagged unpack-to-dest.

Cells moved to passing (11):
- `test_op_loose[4x1000_dim-1]`
- `test_op_loose[2x25x34_dim1]` (bool → float32)
- `test_op_loose[8_dim0]`
- `test_op_loose[2x512x8_dim-2]`
- `test_op_loose[1x5_dim-1]` (bool → int32)
- `test_op_loose[2x25x34_dim2]` (int → float32)
- `test_int_wraparound[8x64_dim-1]`
- `test_int_wraparound[6x40x32_dim1]`
- `test_int_wraparound[4x100_dim-1]` (int16 → int8)
- `test_poisoned_padding[5x40x100_dim-1]`
- `test_poisoned_padding[2x33x47_dim1]`

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **What the skill does and does not cover.** It covers the dtype axis, CB data formats and unpack-to-dest tagging
  for int32. The integer scan cores and conversions are outside its float scope; the plan is op_design.md
  "TARGET axes → refinements", row R4:
  - `SFPIADD` wrapping adds;
  - `calculate_typecast_int32_to_fp32` and `calculate_typecast_fp32_to_int32` (saturating, which is fine: out-of-range
    truncation is undefined in torch and untested).
- **Typecast inits program constants through LREG0.** They must run before the first scan call of a row, never
  between scan calls (mechanism cap). The carry lives in LREG4–7.
- **Integer padding poison is `2^31 − 128`.** It is as poisonous as NaN: the carry must restart per row of tiles and
  per batch's column, and the output padding must be zeroed by selection.
- **EXCLUSIONS for hard corners.** The prompt allows a hard corner (float x into an int8 result, say) to go to
  EXCLUSIONS rather than be fought. That is a structural capability gap; name the cell and the reason in the
  changelog.
- The float variants MUST NOT slow down.

**Done when**: the 11 named cells pass (exact), with 0 in every loud category. Any EXCLUSIONS entry is named with its
reason. The float cells' device-ns is unchanged within noise.

**Outcome**: the 11 named cells pass exactly (golden slice: 19 passed incl. float32 / bf16 representatives of every
edited path, 3 prod xfailed); `SUPPORTED["dtype"]` = `[float32, bfloat16, int32, bool]`, `["out_dtype"]` =
`[float32, bfloat16, int32]`, **no EXCLUSIONS** (the whole rectangle, narrow int16 / int8 / uint8 results and the
conversion edges are pinned in `test_aten_cumsum_int.py`, 86 cases).
- Mechanism: `INT` branches of the existing SFPU passes (wrapping SFPIADD scan with the int32 carry in LREG4; int offset
  / fold / export; outer `hi += x`, no lo CB), init-free LREG0–3 conversions (int → fp32 RNE, float → int truncation)
  and narrow wrap, int data moved in SFPLOAD/STORE INT32 mode, intermediates in the accumulator dtype.
- Fixed on the way: the row split's SFPU-first band export could overtake the packer's in-flight `ZEROACC` (a band
  packed as zeros, 21 / 80 runs on bool → int64 at K = 110); now ordered behind a math-thread clear — 0 / 480 over 12
  row-split variants.
- Float device-ns unchanged: every non-row-split float build is byte-identical; measured (32, 32768) 30.2 µs,
  (1, 151936) 123.1, (1, 32, 64, 256) 12.6, all inside the Refinement 3–4 bands. Integer variants run at their float32
  twins on the DRAM-bound shapes.

### [x] Refinement 6 — Scope the Qwen3 top-p row to its one valid row (`row0_compact`)

**Type**: perf

**Goal**: the perf-flagged `(1, 151936)` float32 cumsum (prompt gate ≤ 113 µs) has **one valid row per tile**. After
Refinement 3 it is a row split over whole tiles:
- it reads 18.55 MiB, of which 0.58 MiB is valid;
- it scans 32 SFPU lanes, of which 1 matters.

Build the design's deferred regime **`row0_compact`** (op_design.md → Regimes, "Traffic ranking"):
1. The reader reads row 0 of faces 0 and 1 (2 × 64 B) of each tile.
2. Compute compacts 32 tiles' row-0 segments into one tile and scans it. The added step is a cross-lane exclusive
   prefix of the 32 segment totals, i.e. the down-rows step on a transposed totals band.
3. The writer writes whole tiles with zero padding.
4. The regime composes with `row_split_exchange`.

The prompt's row-0 floor for this shape is 39.2–45.0 µs (0.58 MiB in, 18.55 MiB out).

Relevant `master.md` patterns:
- `sfpu_tile_scope`: scope SFPU work to the axis that carries data;
- `double_buffer` / `trid_double_issue`: keep many small sub-tile reads in flight per barrier.

This is ⭐⭐–⭐⭐⭐. No SUPPORTED change.

**Verifier notes**: the predicate is `dim_kind == last`, `H == 1` and `tensor_w_tiles ≥ 32`. Rank-1 (1000,) / (100,)
fall below the tile threshold, and (3, 50, 200) has H > 1, so they keep the Refinement 1 path. The compensated carry
rules of Refinement 3 still hold, and padding must still be written as zeros.

**Done when**:
- Measured device-ns on (1, 151936) improves over Refinement 3's result. Record the gap to the 39.2–45.0 µs row-0
  floor and to the ≤ 113 µs gate.
- The golden suite is green, including `test_poisoned_padding[100_dim0]` and `test_op_loose[1000_dim0]`.
- No regression across the guard set: (32, 32768), (1, 32, 64, 256), (3, 50, 200), one `second_last` / `outer` cell
  and one non-float32 cell.

**Outcome**: (1, 151936) 122.1 / 122.2 µs (Refinement 3 path, same session) → 65.7–68.3 µs (median 66.9 µs, 4 runs) on
110 cores: 1.8×, under the ≤ 113 µs gate, 1.5–1.7× above the prompt's 39.2–45.0 µs row-0 floor. The op now sits on its
output write stream: the 18.55 MiB of zero padding alone (reads, exchange and row-0 writes stubbed) takes 62.8 µs (≈ 310
GB/s, ~60% of the BH DRAM spec peak); the padding's per-core finish times run 9 → 62 µs across the grid (NoC1 / DRAM
endpoint arbitration), the 9496 × 64 B reads 4 → 18 µs (served ~15 ns per request per bank) and 9 → 44 µs under the
write traffic, still off the critical path. Measured and parked as live knobs (correct, not winning): padding over both
NoCs in dynamic NoC mode (`ROW0_ZERO_WRITE_NOCS = 2`: 60.4 µs padding-only, but 79 µs whole op — the NoC0 padding slows
the reads); strided padding ownership (`ROW0_PADDING_STRIDED`: neutral, 67.3–67.7 µs); one 4 KiB zero write per tile
(65.9 µs padding-only: worse). Kept: row-0 writes issued between padding tiles as soon as compute packs them (−2–3 µs).
Next to try: writing the padding from cores placed next to the DRAM banks with per-writer VCs (the DRAM-saturation
recipe; the write stream is the whole remaining gap), not done here because it re-partitions the padding away from the
chunk cores — a work-distribution scheme of its own. Also: (1, 500000), past the whole-tile split's residency, 7935.8 µs
on 1 core → 218.3 µs on 110.

### [x] Refinement 7 — Cumulative products (`op="prod"`)

**Goal**: add `"prod"` to `SUPPORTED["op"]` for every dtype class × result class × regime × alignment in SUPPORTED by
then. The scans use multiplication with identity 1.
- **Float.** A plain float32 carry is enough: the prompt emulates 0.89 units at worst, so no compensation is needed.
  IEEE specials apply: 0 × inf = NaN. A result below 2^-126 may flush to 0.
- **Integer.** Exact wrapping low-32 multiply: 65536² → 0, 65537² → 131073, (−2^31)·(−1) → −2^31.
- **bool.** A running AND, as an int64 0 / 1 result.
- The output padding is zeroed by selection; a product over NaN padding is NaN.

Cells moved to passing (8):
- `test_op_loose[1000_dim0]` (prod)
- `test_op_loose[4096x64_dim-1]` (prod)
- `test_op_loose[2x256x64_dim1]`
- `test_op_loose[4x20_dim-1]`
- `test_op_loose[2x64_dim-1]` (bool prod)
- `test_nan_inf[32x128_dim-1]` (nan_prod)
- `test_int_wraparound[8x40_dim-1]`
- `test_poisoned_padding[3x40x70_dim-1]` (prod)

**Verifier notes**:
- **Why last.** prod is a new arithmetic core in every regime and every dtype class (op_design.md
  "TARGET axes → refinements", row R5). Landing it last means it is written once against the finished regime and
  dtype matrix.
- **No skill covers this.** The structural templates are `ckernel_sfpu_cumsum.h` (row scan) and `mul_int_sfpu.h` (int
  multiply).
  - The int multiply's LREG use must respect the LREG4–7 carry cap. Pin temporaries to LREG0–3, or spill the carry.
  - Every `op × dtype` pair is its own compile-time variant, and the sum variants MUST NOT slow down.
- **Coverage after this refinement.** With this refinement SUPPORTED equals TARGET, apart from any named EXCLUSIONS.

**Done when**: the 8 named cells pass and the golden suite reaches 42 / 42, minus only named EXCLUSIONS. Every loud
category is 0, and the sum cells' device-ns is unchanged within noise.

### [x] Refinement 8 — Close the remaining gap on the perf-flagged shapes (knob co-tune)

**Type**: perf

**Goal**: once `row_split_exchange` (Refinement 3) and `row0_compact` (Refinement 6) exist, co-tune the knobs they expose
on the two perf-flagged top-p shapes, toward the prompt gates: (32, 32768) ≤ 24.4 µs and (1, 151936) ≤ 113 µs. Several
⭐–⭐⭐ levers fit in one phase:

| Knob | Why it can matter | Reference |
|---|---|---|
| Chunk count K (`MIN_CHUNK_TILES`, and a core cap sized to the work) | Dispatch grows with the program's cores (≈ 5–5.6 µs at 96–110), and the two rendezvous scale with K. The design's grid-synchronization lamp: K = 110 vs 55. | op_design.md perf lamps |
| `CB_DEPTH` / block size inside a chunk | Read / scan / write overlap within a resident chunk. | `master.md` `double_buffer`, `compute_block_size` |
| Per-core start-bank stagger | All chunk cores read one row, so their first pages can collide on a DRAM bank. | `bank_stagger`, `noc_placement` |
| Transaction-id reads | Keep many small row-0 reads in flight. | `trid_double_issue` |

**Verifier notes**: gate on headroom first (`/perf-ceiling-dm`). If both shapes already sit within ~3% of their DRAM
floors after Refinement 6, record a measured null result rather than spend levers. Keep-or-revert each lever on
measured device-ns.

**Done when**:
- Measured device-ns improves on the flagged shape(s) and moves them toward their gates, or a null result with the
  roofline evidence is recorded in `changelog.md`.
- The golden suite is green.
- No regression across the config-spanning guard set (one representative per kernel path × layout × placement).

**Outcome**: (32, 32768) 30.33 → 23.0–23.8 µs, under its ≤ 24.4 µs gate; (1, 151936) unchanged at 66.4–67.8 µs (≤ 113
µs, met since Refinement 6). Golden slice (21 row-split cells) green; guard set unchanged within noise.
- Levers, measured on (32, 32768): block cap inside a chunk 8 → 1 (30.3 → 28.5 at 2); a both-NoC dataflow (every
  other block read by the writer on NoC1 and written by the reader on NoC0, reader and writer as a pair: 24.3 at
  block 2, 23.8 at block 1); K kept at 110 (with both NoCs, 78 / 93 / 64 are slower); the fold is off the critical path
  (not tuned); bank stagger parked (no-op at 1-tile blocks); trid reads not built (reads already ~87% of DRAM peak).
- Also a correctness fix found on the way: the band export now starts its DEST section with a copy. As an SFPU-first
  section it lost whole bands in 4 of 7 full int-file runs once the export ran back to back with the packer's clear;
  0 of 6 after the fix.
- Bottleneck now: the two DRAM phases, serialized around the exchange (reads ~9.4 µs ≈ 87% of DRAM peak, gap ~1.5 µs,
  writes ~10.5 µs ≈ 78%); this scheme's floor is ~20 µs.
- Next, not done here: overlapping the phases with a multi-round split (a scheme change), and a position-aware per-core
  NoC share for the write phase.
