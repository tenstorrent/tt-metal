# Operation Requirements: aten_where

## Definition
- **Formula**: `out[i] = A[map_a(i)] if (bits(C[map_c(i)]) & cmask) != 0 else B[map_b(i)]`, with `i` running over
  `broadcast_shape(cond, a, b)`. `map_x` is torch's broadcast index map (size-1 dims → index 0). A Python number is a
  constant converted to the result dtype as torch converts a scalar. `cmask` = `0x7FFF` (bfloat16 cond),
  `0x7FFFFFFF` (float32 cond), or all bits (int32 cond). Exact: every output element carries the bits of the element
  (or converted number) it selects. Zeros go in the output's tile padding.
- **PyTorch Reference**: `torch.where(cond != 0, a, b)` on CPU, with numbers converted by
  `eval/golden_tests/aten_where/helpers.py::to_number` (`pytorch_aten_where`). `x.masked_fill(mask, v)` is
  `aten_where(mask, v, x)`.
- **Import Path**: `from ttnn.operations.aten_where import aten_where`
- **Function Signature**: `aten_where(cond: ttnn.Tensor, a: ttnn.Tensor | bool | int | float, b: ttnn.Tensor | bool |
  int | float, *, dtype: str = None, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor`. `dtype` ∈ {"float32",
  "bfloat16", "int32", "bool"} or None. The signature is fixed by `eval/prompts/aten_where.txt`: no
  `compute_kernel_config` parameter.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **Known harness item (not an op failure — do not "fix" it in the op)**: `test_regression.py::test_invalid_call_raises_value_error` fails under `eval/eval_test_runner.sh` only. The runner's L1 graph capture (`EVAL_CAPTURE_L1=1`) requires a positive L1 peak, and that test dispatches no program by design: every call raises `ValueError` first. It passes under `scripts/run_safe_pytest.sh`. It was failing at Phase 0 already, so it is not a regression. Never allocate inside `validate()` to satisfy it. See `verification_report.md`.
> **SUPPORTED is a rectangle** (prompt): every new axis value must work with every value already supported, not only on the golden cells that name it.

**Gap coverage (`TARGET − SUPPORTED` → refinement).** No `INVALID` entries exist, and no TARGET value is omitted.

| Axis | Missing values | Refinement | Golden / numerics cells it turns on |
|------|----------------|------------|-------------------------------------|
| `cond_bcast` | batch, row, col, scalar | 1 | 14 (11 loose + 3 numerics) |
| `a_bcast`, `b_bcast` | batch, row, col, scalar, number | 1 | (same 14) |
| `dtype` | bfloat16, int32, bool | 2 | 21 (8 loose + 13 numerics) |
| `cond_dtype` | float32, int32 | 2 | (same 21) |
| `alignment` | non_aligned | 4 | 5 loose |
| `layout`, `output` | — (TARGET = Phase 0 already) | — | — |

40 `xfail_expected` cells in total = 14 + 21 + 5.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: ["float32"]; **cond_dtype**: ["bfloat16"] (a bool mask held as 1.0 / 0.0, read by its bits)
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: cond_bcast = a_bcast = b_bcast = "none"; output = "operand_shape"; alignment =
  "tile_aligned"
- **SUPPORTED op-specific axes**: none beyond the above; memory: DRAM or L1 interleaved (sharded → `ValueError`)
- **Cores**: the full grid. `num_cores = min(110, total_tiles)`, contiguous walk ranges with the remainder spread
  evenly along the core order, row-wise placement
- **Compute config**: compute path V32·C16. `fp32_dest_acc_en=True`, `UnpackToDestFp32` on the a/b CBs, UInt16
  raw-bits cond CB, `CondBitsMask<Int32, 0x7FFF>` → `Where<Float32>`. Exact (precision baseline: 0 bit mismatches,
  ULP 0)
- **Golden baseline**: 5 / 46 pass (5 `supported_pass`, 40 `xfail_expected`, 0 loud; plus the 1 harness item above)
- **Perf**: (1,128,3072) f32 13.83 µs (prompt target ≤ 16.0 µs met; floor 10.75-12.34 µs); (64,4096) 9.74 µs;
  (2,3,64,512) 7.85 µs

### [x] Refinement 1 — Operand broadcasts and Python numbers (masked_fill)

**Goal**: add `"batch"`, `"row"`, `"col"`, `"scalar"` to `SUPPORTED["cond_bcast"]`, `SUPPORTED["a_bcast"]` and
`SUPPORTED["b_bcast"]`, and `"number"` to `SUPPORTED["a_bcast"]` and `SUPPORTED["b_bcast"]`. Every broadcast kind of
every operand and a Python number in either or both positions must work in the Phase 0 dtype pair (float32 values,
bfloat16 cond). Build it natively in the reader, as op_design.md's regimes table specifies:
- **fetch-once-per-block broadcast** (`batch` / `row` / `col` / `scalar`, operand numel > 1): each distinct operand
  tile in a block is read once into the first slot that needs it, replicated in L1 (row 0 down / column 0 across /
  element (0,0) everywhere; read only the valid row / column / element, never the operand's padding), then copied
  locally into later slots.
- **persistent operand** (a number, or a one-element tensor): one CB page per core, filled from the number's RT bits
  or one 64-B read + replication, waited once and popped once by compute.
- the host-chosen reuse-first `walk_order` (`W_INNER` / `H_INNER` / `MAT_INNER`, op_design.md's exact scoring rule)
  and per-operand leading-dim index maps.

Cells this turns on (14):
- loose: `C2x1x128x128_A2x16x128x128_B2x16x128x128`, `C2x1x1x128_A2x1x128x128_B2x8x128x128`,
  `C1x16x128x1_A1x16x128x128_B1x16x128x128` (_safe_softmax rows),
  `C128x128_A1x1_B1x1`, `C1x1x128x128_A1x16x128x128_B1x1x1x1`, `C2x8x64x128_A2x8x64x1_B128`,
  `C1_A1024_B1x128x1024`, `C1x1x128x128_Anum_B1x16x128x128` (float32 masked_fill: a perf target),
  `C1x1x128x128_A1x1x1x1_Bnum`, `C128x128_Anum_Bnum`, `C1x1x1x128_A1x16x128x128_Bnum` (all float32)
- numerics: `test_exact_selection[float32-neg_zero_and_neg_inf]`, `[float32-nan_and_subnormal]`,
  `[float32-rounded_once]`

**Verifier notes**:
- **Why first.** Together with Refinement 2, this lands the full contract of the first perf slot (Refinement 3:
  masked_fill of the Qwen3 scores, a batch-broadcast mask + a `-inf` number, in float32 and bfloat16). It is also the
  structurally heaviest axis: the reader loop nest, CB lifecycles and walk order that R2 (formats) and R4 (padding)
  extend. **Knob-turn class:** the reader modes and `walk_order` were planned as CT choices on Phase 0's fixed loop
  nest. No cross-core topology is added. The read-once + multicast of a shared tile stays the design's deferred
  scheme-change, out of scope.
- **Performance bar.** R3 optimizes exactly this path, so build it at Phase 0's bar, not correct-only. Fill the grid,
  batch every block's reads before one barrier, and keep the per-tile handoff (`push_tiles`). Never re-read a mask
  tile per output tile (that is the rejected regime: 16× the mask traffic). Put the reuse axis innermost. Issue
  persistent fills inside block 0's read latency (the design's stall-shadow order).
- **Prompt rules that bind here.** A broadcast operand or a number is never materialized in DRAM, and no ttnn op is
  called from Python (no `ttnn.full` / `repeat` / `expand`). The number travels as a 32-bit RT arg, so **a second call
  with the same shapes and a different number must hit the program cache**: pin that in a unit test.
- **Blackhole 64-B DRAM read alignment** for sub-tile reads (op_design.md "Mechanism caps"): read row / col / scalar
  data only at 64-B-aligned page offsets, into the same offsets of the L1 slot.
- **Persistent-page bound.** The new persistent pages grow the push-group read bound automatically: `reads_per_tile`
  is now derived from the operand modes on both host and kernel (`stream_reads_per_tile`, `aten_where_walk.hpp`). Keep
  that the single source when adding modes. A broadcast mode's distinct-tile reads per block must also respect the
  255-per-trid counter.
- **Host cleanup to fold in.** `number_bits()` currently runs twice per number operand (in `validate()` for the
  `ValueError` contract, and again in the entry point). Compute it once.
- The L1 ledger's broadcast rows (`cb_*` persistent mode, the local-copy pages) and the data-movement budget's
  broadcast-cell rows must stay current with what is built.

**Done when**: the 14 cells above pass. The 5 Phase 0 cells and all unit tests stay green. A unit test shows a
same-shape call with a different number adds no program-cache entry. (1,128,3072) f32 device-ns does not regress
(13.8 µs ± noise).

### [x] Refinement 2 — Bit-exact data-format paths: bfloat16 / int32 / bool values, float32 / int32 conditions

**Goal**: add `"bfloat16"`, `"int32"`, `"bool"` to `SUPPORTED["dtype"]` and `"float32"`, `"int32"` to
`SUPPORTED["cond_dtype"]`. Build the remaining compute paths of op_design.md's data-format table (V16·C16, V32·C32,
V16·C32 next to Phase 0's V32·C16). The host selects them from the dtypes only. They are CT choices of CB formats,
`fp32_dest_acc_en`, `UnpackToDestFp32` tagging, the cond-mask value, the `CondBitsMask` / `Where` data formats, and the
V16·C32 half-swap store. The paths must hold across the whole Refinement 1 rectangle (every broadcast kind and number
position).

Cells this turns on (21):
- loose: `C1x1x128x128_Anum_B1x16x128x128` bfloat16 (masked_fill: a perf target),
  `C1x128x3072_A1x128x3072_B1x128x3072` bfloat16 (the large where: a perf target), `C1x1x128x128_A1x1x1x1_Bnum`
  bfloat16, `C2x3x64x512_A2x3x64x512_B1x3x64x512` int32, `C32x1024_Anum_B32x1024` int32,
  `C1x1x1x128_Anum_B1x1x128x128` bool, `C1x128x1024_A1x128x1024_B1x128x1024` float32 cond,
  `C1x1x128x128_A1x16x128x128_Bnum` bfloat16 values with an int32 cond
- numerics: `test_exact_selection[bfloat16-tensors]`, `[bfloat16-neg_zero_and_f32_min]`,
  `[bfloat16-two_roundings_and_subnormal]`, `[bfloat16-rounded]`, `[bool-half_and_neg_zero]`, `[bool-nan_and_zero]`;
  `test_non_bool_condition[bfloat16_cond-bfloat16]`, `[float32_cond-float32]`, `[int32_cond-int32]`;
  `test_int32_extremes[tensors]`, `[min_and_2pow24_plus_1]`, `[max_and_true]`, `[truncated]`

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Why second.** It completes the first perf slot's contract (the bfloat16 masked_fill), so Refinement 3 tunes both
  dtypes on one path. It must also precede Refinement 4: 3 of R4's 5 cells need bf16 / int32, and R4's padding epilogue
  needs this refinement's element widths. **Knob-turn:** formats and DEST width per path; no dataflow change.
- **How the skill applies here.** Use its per-dtype CB-format derivation, `fp32_dest_acc_en` selection and
  `UnpackToDestFp32` tagging. **Skip** its `compute_kernel_config` exposure: the public signature is fixed by the prompt.
  The DEST width and formats are forced by bit-exactness, not precision knobs.
- **Bit-exactness overrides the skill's float defaults.** bfloat16 (and bool) values move as **UInt16 raw bits, never
  Float16_b**. Through the float unpacker / packer, −0.0 becomes +0.0, subnormals flush and NaN becomes inf (measured,
  prompt). Conds move as raw UInt16 / Int32 bits, never a float format: a Float16_b cond in a 32-bit DEST flushes
  subnormals. int32 numbers are full 32-bit RT bits, never through float32. bool numbers are `0x3F80` / `0`.
- **No EXCLUSIONS are expected.** This op has no precision failures (`check_exact` is always `severity=bug`). A failing
  cell is a kernel bug to fix, not a cell to exclude.
- **V16·C32** (bf16 values, 4-byte cond) needs the half-swap store (op_design.md: `SwapHalves`, a second custom chain
  element) because the packer reads UInt16 from the high half of a 32-bit DEST word. Probe one tile first, the way
  Phase 0 probed V32·C16.
- **Performance bar.** V16·C16 halves the bytes per tile on the same dataflow. Ship it at Phase 0's bar (full grid,
  batched halves) so Refinements 3 and 5 tune it rather than rebuild it.
- Add a unit test across the 4 dtype × 3 cond_dtype grid on one broadcast + number shape. The rectangle rule makes the
  combinations the golden set does not name (e.g. int32 values with a float32 cond, bool with an int32 cond) part of
  the contract.

**Done when**: the 21 cells above pass, every Refinement 1 / Phase 0 cell and unit test stays green, and the
dtype × cond_dtype grid unit test is bit-exact.

**Outcome**: all 21 cells pass bit-exact (golden slice 30/30 with representatives). The grid test passes: 48 cells +
3 multi-block, `test_aten_where_formats.py`. The V16·C32 half-swap was measured unnecessary (moving the whole DEST
word is exact) and is not built. Baselines on the new path: bf16 large where 8.93 µs, bf16 masked_fill 3.95 µs. The
f32 cells are unchanged (14.15 µs at (1,128,3072)).

### [x] Refinement 3 — Speed up masked_fill of the prefill scores (broadcast mask + number), float32 and bfloat16

**Type**: perf

**Goal**: no case in `feature_spec.LOOSE_CASES` carries an `attention:` flag, so this slot takes the prompt's gated
perf targets (`eval/prompts/aten_where.txt` § Performance, > 32 tiles) for the regime Refinements 1 + 2 built: Qwen3's
`scores.masked_fill(mask, -inf)`, i.e. `aten_where(mask (1,1,128,128) bool, -inf, scores (1,16,128,128))`, 256 output
tiles.
- **float32** (golden cell `C1x1x128x128_Anum_B1x16x128x128`, float32): target **≤ 6.4 µs**. Floor 4.16-4.78 µs
  (2.03 MiB). Stock: typecast + where, 11.40 µs.
- **bfloat16** (same shape, bfloat16): target **≤ 3.5 µs**. Floor 2.11-2.42 µs (1.03 MiB). Stock ttnn.where, not
  bit-exact: 5.95 µs.
- Report, no gate: `_safe_softmax`'s `where(rows (1,16,128,1), zeros, out)` float32 (col cond, 256 tiles). Floor
  6.40-7.35 µs; stock 17.71 µs.

Optimize these exact configs. The relevant levers are in `ttnn/ttnn/operations/examples/master.md`:
- `trid_double_issue` / `double_buffer`: keeping bytes in flight across the broadcast-first barrier.
- `bank_stagger` and the Phase 0 remainder-spread finding: range starts clustering on DRAM banks.
- `noc_placement`: diagonal placement for sub-grid core counts.
- `sfpu_tile_scope` / `compute_fusion`: the per-tile select.

op_design.md's perf lamps name the candidates:
- reuse-aligned run boundaries / the operand-tile-major split;
- grid synchronization (`MIN_TILES_PER_CORE`; dispatch to 110 cores at 2-3 tiles each);
- the number held in an SFPU register instead of unpacked per tile;
- one fused masked-select SFPU pass instead of AND + `where_tile`;
- resident indexing (pop-on-change) instead of local copies.

No SUPPORTED change.

**Verifier notes**:
- **Ledger finding folded here.** `l1_ledger.md` defers the cheapest-traffic split for these cells (operand-tile-major:
  the mask crosses DRAM once instead of ≈ 7.9×, −220 KiB at float32) mostly on occupancy (16 vs 110 cores). Settle it
  by measurement: run the reuse-aligned point (e.g. 96 cores at ≤ 3 tiles, 96 mask reads) and the operand-tile-major
  point, record device-ns, and update the ledger's regime row with the result.
- Classify the bound first (ablation per /perf-measure) before spending a lever. At 2-3 tiles per core, fixed per-core
  costs (dispatch, the persistent fill, chain inits) may dominate over DRAM.
- Phase 0's stream regime is the reference for what already works. Its remainder-spread split and per-tile handoff
  carry over; re-measure them here rather than assume them.

**Done when**: measured device-ns improves on both masked_fill shapes, meeting ≤ 6.4 µs (float32) and ≤ 3.5 µs
(bfloat16), or else recording SOL / measured / gap in `changelog.md` with the bound classified. The `_safe_softmax`
row is measured and recorded. The golden suite stays green. There is no regression across the config-spanning guard
set, one representative per distinct kernel path × placement: stream f32 (1,128,3072) at 13.8 µs, stream bf16
(1,128,3072), a row / scalar broadcast cell, a two-number cell, and one L1-interleaved placement.

**Outcome**: both targets met with a host-only change, the bank-affine reuse-aligned split (`_affine_split`).
- **Measured** (device ns, Blackhole p150b): masked_fill f32 6.79-6.87 → **5.41-5.49 µs** (≤ 6.4 µs; floor
  4.16-4.78 µs, gap 1.13-1.32×); bf16 3.85-4.02 → **3.28-3.34 µs** (≤ 3.5 µs; floor 2.11-2.42 µs, gap 1.36-1.58×).
  `_safe_softmax` col f32 9.5-10.3 µs (unchanged path; floor 6.40-7.35 µs).
- **Bound** (ablation): the wall was a position-dependent NoC1 write tail (writer end max / p50 = 1.36). Each core's
  pages all sit on one DRAM bank, and the row-wise placement put many cores far from theirs.
- **Lever:** cut the walk at the bank-pure segments (one mask tile's 16 heads: 6 cores each, 96 cores, one mask read
  per core) and place each segment's cores nearest its bank's NoC0 / NoC1 anchors.
- **Ledger question settled:** operand-tile-major (16 cores) 11.38 / 8.47 µs; 64 cores × 4 tiles 5.93 / 3.73 µs;
  adding the 14 leftover cores 5.93 / 3.77 µs.
- **Gate:** the split runs only for bank-pure walks that keep the plain split's per-core maximum, on DRAM tensors.
  Every other cell runs the identical program, and the guard set is within noise.
- **Binds now:** the per-core serial read → compute → write chain. Compute is byte-bound (~0.29-0.45 µs/tile), but
  removing it entirely is slower (compute paces the writes).
- **Next, not built** (targets met; gain uncertain given the pacing): the number from an SFPU register plus one fused
  masked-select pass (dropping the mask pass alone: −0.2 µs bf16); a gate that accepts a bounded per-core-max
  increase; NoC-side col replication for `_safe_softmax` (sync-only floor 4.3 µs).
- `dest_block` (tiles per DEST window) measured no win and is parked at 1.

### [x] Refinement 4 — Non-tile-aligned outputs (zeros in the tile padding)

**Goal**: add `"non_aligned"` to `SUPPORTED["alignment"]`. Outputs whose last two dims are not multiples of 32 (rank 1
counts as `(1, W)`) get zeros in their tile padding, and no operand's padding reaches the output (logical part or
padding). Build it in-kernel, as op_design.md's **edge-tile zeroing epilogue** regime specifies. The writer zeroes rows
≥ `valid_rows_last` in last-tile-row tiles and columns ≥ `valid_cols_last` in last-tile-column tiles, in L1, before
each write (CT mode; off for tile-aligned outputs). Broadcast `row` / `col` operands whose length ends mid-tile
replicate only their valid elements (Refinement 1's reader already reads only row 0 / column 0; confirm it holds at a
partial length).

Cells this turns on (5): `C1x1x1x46_Anum_B1x16x1x46` float32 (decode masked_fill), `C1x1x1x46_A1x1x1x1_Bnum` bfloat16
(decode eager_mask), `C1x1x15x15_Anum_B1x16x15x15` float32 (partial tiles along both dims), `C1x128_Anum_B1x128` int32
(position ids), `C3x50x200_A3x50x200_B3x50x1` bfloat16 (a col value ending mid-tile).

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **After Refinement 2** (a true dependency for the gate): 3 of the 5 cells are bf16 / int32, and the epilogue's
  element width (2 or 4 bytes) comes from R2's formats.
- **Only the skill's non-aligned rule applies** (last-tile H/W zero / mask in the reader or writer). `layout` stays TILE.
  The prompt forbids the tensor-manipulation fallback outright: no `ttnn.fill_implicit_tile_padding` / `to_layout` or
  any other ttnn op from Python. There is no partial-tick escape hatch for this refinement.
- **Golden poison.** a/b padding is NaN (int32: a nonzero integer), and cond padding is 0. A selection computed over
  the padding writes b's poison, and a cond read past its broadcast row / column picks b where it should pick a.
  `check_exact` labels these `leaked` / `branch`.
- All 5 cells are ≤ 32 tiles, so they are golden-only (`perf_rules.txt`: no perf measurement of them).

**Done when**: the 5 cells above pass. Every prior cell and unit test stays green. Tile-aligned cells show no device-ns
regression (the epilogue is compiled out for them).

**Outcome**: the 5 cells pass bit-exact with zero padding (golden `-k non_aligned` 5/5), and the unit directory is
169/169 green, including the new `test_aten_where_non_aligned.py` (46 cases: 4 compute paths, every operand mode ending
mid-tile, multi-block, L1). The writer-only epilogue zeroes padding face rows and whole faces by NoC loopback, and the
cut-face column segments with short RISC-V stores. It compiles out at `valid_* == 32`, and the tile-aligned guard set
is within noise of its R3 numbers. The reader needed no change.

### [x] Refinement 5 — Speed up the stream regime: the bfloat16 large where

**Type**: perf

**Goal**: the prompt's remaining gated perf target, `where(cond, x, y)` at (1,128,3072) in **bfloat16** (golden cell
`C1x128x3072_A1x128x3072_B1x128x3072` bfloat16, Refinement 2's V16·C16 stream path, 384 tiles). Target **≤ 9.2 µs**:
floor 6.14-7.05 µs (3 MiB); stock ttnn.where (not bit-exact) 12.03 µs. Also tighten the float32 large where (13.83 µs
vs 10.75-12.34 µs floor, target already met) if the same lever moves it.

Levers: halving the bytes per tile makes fixed per-tile and per-core costs relatively larger. Co-tune the block-size /
`push_tiles` / `cb_depth` knobs. Re-check the DRAM-bank spread of range starts, including exact divisions whose range
lengths share a factor with the 8 banks (e.g. 440 tiles = 4 per core, no remainder to spread; the implementer's open
item). Measure a `STAGGER_BANKS` variant that keeps slot 0 first. Relevant `ttnn/ttnn/operations/examples/master.md`
entries: `bank_stagger`, `trid_double_issue`, `double_buffer`, `noc_placement`, `compute_block_size`. No SUPPORTED
change.

**Verifier notes**: this is a separate perf phase from Refinement 3 because its levers differ. This is the stream
regime (every operand `none`, minimum DRAM traffic already); R3 was the broadcast / persistent regime. Gate on
headroom first (/perf-ceiling-dm): if the bf16 cell already sits within ~1.3× of its floor after R2, record that and
spend the pass on the float32 residual or the exact-division clustering case instead.

**Done when**: measured device-ns improves on the bfloat16 (1,128,3072) cell, meeting ≤ 9.2 µs or else recording SOL /
measured / gap in `changelog.md`. The golden suite stays green. There is no regression across the config-spanning
guard set: stream f32 (1,128,3072), the masked_fill f32 / bf16 cells at their R3 numbers, a row / col broadcast cell,
a non-aligned cell, and one L1-interleaved placement.

**Outcome**: bf16 (1,128,3072) 8.6-8.9 → **7.8-8.1 µs** (≤ 9.2 µs ✓; floor 6.14-7.05 µs, gap 1.11-1.32×). f32
14.0-14.4 → 13.0-13.5 µs.
- **Bound** (ablation): the NoC0 read stream (reads alone ~369 GB/s, a row-ordered service gradient).
- **Built, two live host knobs:**
  - the **split reader** (`SPLIT_READS`): the writer reads host-chosen stream operands on NoC1, by a per-tile byte
    balance in the pure stream regime;
  - **start de-clustering** (`DECLUSTER_STARTS`): exact divisions such as 440 tiles move to 109 cores (440t bf16
    11.9 → 9.3-9.7, f32 20.0 → 15.2-15.9 µs).
- **L1-interleaved where** f32 6.8 → 5.0 µs. The guard cells are within noise; the rule is gated off for them.
- **Binds now:** bf16 data movement runs at ~443 GB/s (the floor's rate) plus a ~0.7 µs compute tail on the
  last-served cores. f32 is data-movement bound.
- **Next, not built:** the fused masked-select SFPU pass, worth ≤ 0.2-0.3 µs, within this cell's ±4-5% session drift.
- **Measured and parked:** `PUSH_TILES` = 4 (helps 440t, regresses masked_fill), `STAGGER_BANKS`, and position-aware
  placement.
