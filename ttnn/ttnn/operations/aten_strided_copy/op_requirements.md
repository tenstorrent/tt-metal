# Operation Requirements: aten_strided_copy

## Definition
- **Formula**: `out[i_0, …, i_{n-1}] = flat(src)[storage_offset + Σ_k i_k · stride[k]]`, bit for bit in every dtype.
  `flat(src)` runs over src's logical elements; src's tile padding is not storage. Every element of the output's tile
  padding is `+0` bits.
- **PyTorch Reference**:
  ```python
  def pytorch_aten_strided_copy(storage, size, stride, storage_offset=0):
      return torch.as_strided(storage.reshape(-1), size, stride, storage_offset).contiguous()
  ```
- **Import Path**: `from ttnn.operations.aten_strided_copy import aten_strided_copy`
- **Function Signature**:
  ```python
  aten_strided_copy(
      src: ttnn.Tensor,                 # bfloat16 | float32 | int32, TILE, DRAM interleaved: the storage
      size: Sequence[int],              # 1..8 dims, each >= 1
      stride: Sequence[int],            # each >= 0, in elements of flat(src)
      storage_offset: int = 0,
      *,
      memory_config: ttnn.MemoryConfig = None,  # interleaved output placement (default DRAM)
  ) -> ttnn.Tensor                      # shape `size`, src's dtype, TILE, zero tile padding
  ```

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: An XPASS-strict failure means the implementer added support but forgot to update SUPPORTED. The implementer fixes it by updating SUPPORTED.
> **Checkbox protocol**: The implementer marks `[x]` when the refinement is complete and all tests pass. Mark `[~]` when real work landed but at least one named axis value is deferred; the queue treats that as completed and surfaces it as partial. Leave `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up that the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, …. Never use `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number. Put follow-ups immediately after their parent, so the queue picks up a partial's remaining-blocker follow-up next instead of leapfrogging it. The runner's parser matches exactly `Refinement \d+[a-z]?`; it silently skips any other shape.
> **Op-wide invariants every refinement keeps** (prompt `## Rules`):
> - **Bit-exact.** No float conversion anywhere: bfloat16 through a compute engine as UInt16, float32 never through the 19-bit source registers.
> - **Zeros in the output tile padding.**
> - **src tile padding never reaches the output.**
> - **One `generic_op` dispatch per call, no ttnn op chain.**
> - **One program variant per regime.** A new regime MUST NOT slow down the existing ones.
> - **Program-cache hit on a repeated call.** Keep runtime-arg counts fixed per kernel: generic_op hashes counts, not values.
> - **Perf measurement.** Measure only cells of more than 32 tiles (`eval/prompts/perf_rules.txt`).

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: view_kind ∈ {rows}, alignment ∈ {tile_aligned}
- **SUPPORTED op-specific axes**: none (no index or mode kwargs; `memory_config` is placement, interleaved DRAM or L1)
- **Regime**: `tile_copy`. Reader (NCRISC/NoC0) reads valid face-row bands plus `MEM_ZEROS` zero fills into `cb_tile_block`; writer (BRISC/NoC1) writes whole tiles. No compute kernel.
- **Cores**: dst-major split of the flattened output-tile walk. `min(grid, ceil(tiles / MIN_TILES_PER_CORE = 4))` cores, `split_work_to_cores(row_wise=True)`, all 110 for large views. `block_tiles = min(core share, 32)`; CB depth 2 when a core holds 2 or more blocks.
- **Compute config**: none (pure data movement)
- **Golden baseline**: 4 / 4 supported cells passing; 28 xfail_expected; 0 supported_fail / xpass_drift / xfail_wrong_mode (per verifier CLI). `test_malformed_view_raises_value_error` passes; the eval runner's L1 capture flags it as a harness artifact (see `verification_report.md`).

### [x] Refinement 1 — alignment h_non_aligned: the `row_gather` regime

**Goal**: add `"h_non_aligned"` to `SUPPORTED["alignment"]` by building the deferred `row_gather` regime (`op_design.md` → Blocking Model → Regimes, row `row_gather`; "What each deferred regime adds" → R1).

- **What it does.** A separate reader variant, selected by `select_regime`, assembles each output tile in its `cb_tile_block` slot from up to 32 row pieces (32 elements each) taken from several source tiles.
- **Staging.** Each needed source band is read once per core into a new `cb_src_staging` window, at its own in-tile offset (Blackhole 64-B DRAM rule). Pieces then move into the slot by local L1→L1 copies (mod-16 rule).
- **Padding.** Zeroed exactly as `tile_copy` does it.
- **Unchanged.** `cb_tile_block`, the writer, the dst-major work split and the `tile_copy` path are untouched.

Cells moved from xfail to pass (bfloat16, rows / h_non_aligned):
- `test_op[qwen3_head_split]`
- `test_op_loose[qwen3_head_split_decode]`
- `test_op_loose[head_merge]`

**Verifier notes**:
- **This refinement alone lands the full contract of perf Refinement 3** (bfloat16, TILE, rows, h_non_aligned, DRAM interleaved: the Qwen3 decode and prefill head splits). Build it performant, not correct-only:
  - Batch both dataflow halves: one read barrier per block, plus one for the local-copy stage.
  - Share staged bands across the output tiles of a core that use them (the design's `gather_group_extent` knob).
  - Fill the grid exactly as `tile_copy` does.
- **Settle the piece-move mechanism by measurement before building it out** (see the "R1 mechanism risk" recommendation in `verification_report.md`). A prefill output tile gathers 64 face-row pieces, and per-piece NoC issue cost alone can exceed the prompt's ≤ 4.6 µs prefill target. Measure the alternatives:
  - local NoC copies;
  - RISC word copies;
  - the design's `row_gather_untilize_tilize` row: compute untilize/tilize with UInt16 CBs, bit-exact;
  - `split_reader` (master.md), issuing across both RISCs.
- **Dtype-generic from day one.** Derive every size from the `tile_bytes` / `face_row_bytes` CT args, never bfloat16 literals, so Refinement 7 is a SUPPORTED flip.
- **Fixed arg counts.** The piece walk's runtime args must have a fixed count (pad as `MAX_WALK_RANK` does).
- **Ledger.** Add `cb_src_staging` to `l1_ledger.md` with its axis accounting and traffic budget, including the cross-core re-read factor of the head split.
- No implementation skill covers a new gather regime.

**Done when**: the three cells above pass, every Phase 0 cell and test still passes (acceptance, edges, precision baseline, golden), and the regime is pinned by a test asserting the new cells tag `h_non_aligned` and dispatch `row_gather`.

**As built** (see `changelog.md` → Refinement 1):
- **Cells**: the three cells pass bit-exact; every Phase 0 cell and test still passes. The regime is pinned by
  `test_aten_strided_copy_row_gather.py::test_row_gather_regime_pinned`.
- **Kernels**: a row_gather reader **and writer** variant plus `row_gather_common.hpp`. The `tile_copy` kernels are
  unchanged.
- **Gather group**: walk reordered so the shared-source dim is innermost (`GATHER_GROUP_EXTENT`).
- **Band plan**: one uniform-rows plan per block, with merged both-face-column band reads (`GATHER_MERGE_ROWS`) and
  trid row chunks (`GATHER_CHUNK_ROWS`).
- **Split**: the rows are split between NCRISC / NoC0 and BRISC / NoC1 (`GATHER_SPLIT_ROWS`, catalog `split_reader`).
- **Grid**: filled as `tile_copy` fills it.
- **Piece-move mechanism**, measured: local NoC reads (RISC word copies were 1.6× slower). `row_gather_untilize_tilize`
  was not built: the binding limits are DRAM request rate and bytes plus NoC issue.
- **Perf** (Blackhole kernel time):
  - Qwen3 prefill head split: 18.2 → 10.0 µs.
  - Head merge: 14.8 → 8.9 µs (stock 12.23 µs).
  - Qwen3 decode: 3.4 µs, fixed-cost bound. This is Refinement 3's starting point.
  - Remaining prefill headroom (merged-band gap and the cross-core re-read of source bands) is Refinement 6's.

### [x] Refinement 2 — view_kind expand + slice: the `tile_copy_repeat` regime and offset / narrowed views

**Goal**: add `"expand"` and `"slice"` to `SUPPORTED["view_kind"]`.

- **Expand: build the deferred `tile_copy_repeat` regime** (design R2).
  - In each core's walk, stride-0 dims move innermost.
  - The reader reads each distinct source tile (or row piece) once per core.
  - The writer writes that slot to every output position it repeats to, with per-dim dst page strides and a repeat loop per CB tile.
  - A source tile is never re-read from DRAM per copy. The prompt's R2 case: `repeat_kv` reads 128 KiB once and writes 256 KiB.
  - A row repeated inside a tile (`bias_rows`, which tags expand / h_non_aligned) goes through Refinement 1's `row_gather` with a stride-0 row walk.
- **Slice: offsets and narrowed dims ride the existing regimes.**
  - tile_aligned slices use `tile_copy`: base tile plus narrowed extents, which `_derive_tile_walk` already derives.
  - Narrowed expands (`kv_window_repeat`; slice wins over expand) use `tile_copy_repeat`.
  - A row picked mid-tile (`last_token`, slice / h_non_aligned) uses `row_gather`.

Cells moved from xfail to pass (bfloat16):
- expand:
  - `test_op[repeat_kv]`
  - `test_op_loose[repeat_kv_gqa4]`
  - `test_op_loose[bias_rows]`
- slice:
  - `test_op[rotary_half_hi]`
  - `test_op_loose[rotary_half_lo_decode]`
  - `test_op_loose[kv_window_repeat]`
  - `test_op_loose[last_token]`

**Verifier notes**:
- **Hard dependency on Refinement 1.** `bias_rows` and `last_token` select `row_gather`.
- **Slice and expand are bundled because they cannot be split.** Slice is a knob-turn (a SUPPORTED addition on existing regimes). But `kv_window_repeat` tags `slice` and carries a stride-0 dim, so adding `slice` without `tile_copy_repeat` would land it in a regime that does not exist. Routing it through `tile_copy`'s plain stride-0 walk is the design's rejected dead end (one DRAM re-read per repeat), which the prompt forbids.
- **Keep repeat groups core-local.** With `MIN_TILES_PER_CORE = 4`, `repeat_kv_gqa4` has repeat extent 4 on 4-tile cores. Align core-range starts to repeat-group boundaries, or count the one re-read per cut boundary as the design allows. `mcast_repeat` stays deferred: repeat extent never exceeds a core's share in the suite.
- **Writer arg counts.** The writer gains a walk; give it fixed-count args (`MAX_WALK_RANK` slots) for the program cache.
- **Batch the repeat writes.** Keep one `noc_async_writes_flushed` per block even with repeat writes. Perf Refinement 6 measures `repeat_kv` against the prompt's ≤ 2 µs target.
- **Deferred cells.** `cols_from_16` (slice / w_non_aligned) waits for Refinement 5. The float32 / int32 cells wait for Refinement 7.
- No implementation skill covers a view-kind regime.

**Done when**: the seven cells above pass. Refinement 1 and Phase 0 cells still pass. A test pins `repeat_kv` to `tile_copy_repeat` and shows each source tile is read once per core: count reads, or show device-ns below the re-read variant.

**As built** (see `changelog.md` → Refinement 2):
- **Cells**: the seven cells pass bit-exact; Phase 0 and Refinement 1 cells and tests still pass. Pinned by
  `test_aten_strided_copy_repeat.py::test_repeat_kv_reads_each_source_tile_once` (replays every core's reader runtime
  args: 64 reads for 128 output tiles, each source tile exactly once).
- **tile_copy_repeat**: the `tile_copy` reader, unchanged, over the walk without the repeat dims; the `tile_copy`
  writer's CT-gated `REPEAT_WALK` branch writes each slot to its repeat group's dst pages (per-dim dst page strides,
  repeat dims innermost, `MAX_WALK_RANK` fixed-count args, one `noc_async_writes_flushed` per block). The split hands
  out whole repeat groups when there are at least as many groups as cores (every suite view), else output tiles.
- **Slice**: tile_aligned slices run `tile_copy` from the narrowed walk; `bias_rows` / `last_token` run `row_gather`
  (its stride-0 row path and offset start state). No kernel change for either.
- **Perf** (Blackhole kernel time): `repeat_kv` 2.22 µs vs 2.40 µs for the re-read variant (`tile_copy` on the stride-0
  walk); `kv_window_repeat` 2.29 vs 2.30 µs. Fixed-cost bound: `MIN_TILES_PER_CORE = 2` (64 cores) measured 2.02 µs,
  left to Refinement 6, because the shared grid knob was tuned on trace time per call.

### [x] Refinement 3 — Speed up the decode head splits (fixed-cost bound)

**Type**: perf

**Goal**: speed up the decode head splits, which are the prompt's decode perf shape. No SUPPORTED change.

**Target shapes**: both decode views share the same output, 64 output tiles of one valid row each (more than 32 tiles, so measurable).
- Qwen3 `[1, 1, 16, 128] → [1, 16, 1, 128]`: rows / h_non_aligned, `row_gather`.
- Llama `[1, 1, 2048] → [1, 16, 1, 128]`: rows / tile_aligned, `tile_copy`.

**Where they stand**:
- DRAM time is about 0.3 µs, so the fixed cost per call is the whole cost.
- Llama today: 2.35 µs kernel, about 2.9 µs per call in a trace. NCRISC issues about 6 NoC transactions per one-row tile (2 data reads, 4 zero pieces from the 512-B `MEM_ZEROS`).
- Prompt targets: **≤ 1.5 µs kernel and ≤ 3 µs per call in a trace**.

**Levers**: use the relevant patterns in `ttnn/ttnn/operations/examples/master.md` and the design's perf lamps (`op_design.md` → Perf lamps):
- **Zero-fill placement.** The writer writes each tile's padding range straight to DRAM from a resident zeroed tile, issued before it waits on the reader, so zero bytes are never assembled in the slot. Mind same-offset alignment.
- **A 2-KiB zero source** in place of 512-B `MEM_ZEROS` pieces.
- **`split_reader`**, when one RISC is issue-bound.
- **Grid sizing.** Re-tune `MIN_TILES_PER_CORE` on trace time per call, which grows with core count.
- **`bank_stagger`**.

These are several cheap T1/T2 levers in one phase.

**Verifier notes**:
- Trace time per call needs a device opened with `trace_region_size`. The op test dir's conftest forces `use_module_device`, so measure trace time with `scripts/tt-probe.sh`, as the implementer did in Phase 0.
- Whatever lever lands in the shared partial-tile path must keep `row_gather`, `tile_copy` and `tile_copy_repeat` in step.

**Done when**:
- Measured device-ns (kernel time, and trace time per call) improves on both decode shapes, moving them toward the prompt targets.
- The golden suite is green.
- There is no regression across the config-spanning guard set: one representative per distinct kernel path (`tile_copy` full and partial tiles, `row_gather`, `tile_copy_repeat`) × placement (DRAM output, L1 output).

**Outcome**: Blackhole, 3-run medians vs the pre-R3 code: Llama decode 2350 -> 1649 ns kernel, 2.77 -> 2.01 us/call in a trace; Qwen3 decode 3379 -> 2335 ns, 3.62 -> 2.46 us/call (the <= 3 us/call target is met, the <= 1.5 us kernel target is not); guard set within noise (head_merge -3%). Landed: writer-side zero fill (`ZERO_FILL_IN_WRITER`), no per-core runtime args for light views (`CORE_START_FROM_INDEX`; per-core args made the trace dispatch-bound: an empty program costs 2.70 us/call on 16 cores with them, 2.08 without), one tile per core for one-row views on whole grid rows (`MIN_TILES_PER_CORE_LIGHT`, `LIGHT_VIEW_FULL_ROWS`: one core range dispatches ~0.5 us cheaper than a ragged one); the row_gather plan in local memory measured flat. What binds now, per core at one tile: launch / timer skew ~600 cycles across the rows, reader prologue + start derivation 320 (tile_copy) / 530 (row_gather) cycles, DRAM read latency ~360, write ack 280-640, and row_gather's per-block bookkeeping (walk, plan, hoist, issue: ~1000 cycles for one tile). Next: a lean one-row-tile path through row_gather (even source rows already land directly; odd rows pay the staging move), and packing the split args to cut the derivation's L1 loads. Not done here: both are per-block code restructures of the R1 gather machinery with ~100-300 ns at stake, beyond this refinement's cheap-lever scope. The 2-KiB zero source, bank_stagger and split_reader cannot move these shapes (the writer's fill already ends ~480 cycles before the push; one tile per core leaves nothing to rotate or split).

### [x] Refinement 4 — view_kind transpose: the `tile_transpose` regime

**Goal**: add `"transpose"` to `SUPPORTED["view_kind"]` by building the deferred `tile_transpose` regime (design R4). It is the op's first compute stage.

- **Pipeline.** Reader → compute → writer. The compute kernel calls `compute_kernel_hw_startup` before `transpose_init` / `transpose_tile`. A new `cb_src_tiles` (reader → compute) feeds it, and `cb_tile_block` becomes compute → writer. Whole tiles transpose in L1, never through DRAM.
- **Padding.** The reader zero-fills in pre-transpose coordinates; zero is a fixed point of the permutation.
- **Windows that start mid-tile** (`k_transpose_window`, transpose / h_non_aligned) assemble the pre-transpose tile as `row_gather` does, then transpose.
- **Bit-exact.** bfloat16 CBs are declared UInt16, the integer path. Never use the float path: measured on this board, it turns NaN into ±inf, −0.0 into +0.0 and flushes subnormals.

Cells moved from xfail to pass (bfloat16):
- `test_op[k_transpose]`
- `test_op_loose[k_transpose_46]`
- `test_op_loose[k_transpose_window]`
- `test_regression.py::test_bfloat16_special_values[k_transpose]`: the prompt's R4 gate, covering NaN payloads, ±inf, −0.0 and subnormals.

**Verifier notes**:
- **Hard dependency on Refinement 1** (`k_transpose_window`).
- **Order.** It lands after the perf slot, as the prompt orders it (R4). It is the hardest remaining structural change, so it precedes the element-gather kernels and the dtype flip that later extends it.
- **Build the CB-format derivation per dtype now.** Refinement 7's float32 / int32 transpose needs the 32-bit unpack-to-DEST path with `fp32_dest_acc_en` (`transpose.h:51-58`; never the 19-bit SrcA path). Laying out that derivation now makes Refinement 7 a SUPPORTED flip plus that path.
- **Ledger.** Add `cb_src_tiles` to `l1_ledger.md`. A compute → writer CB is now a real pipelining edge: state its depth knob.
- **Perf.** The prompt's K^T target (≤ 1.6 µs kernel, bit-exact) is measured in perf Refinement 8.
- No implementation skill covers a tile-transpose regime.

**Done when**: the four cells above pass bit-exact, and every earlier cell still passes. The h_non_aligned windows and the special-value gate are both exercised.

**As built** (see `changelog.md` → Refinement 4):
- **Cells**: the four cells pass bit-exact; every earlier cell and the 128-case unit regression net still pass. Pinned
  by `test_aten_strided_copy_transpose.py` (19 cases: tags + inner regime per view, special bit patterns on every inner
  regime, the reader → compute → writer pipeline, L1 output, cache hit).
- **Structure**: `tile_transpose` = the regime of the pre-transpose view (the output's last two dims swapped back:
  `tile_copy`, `tile_copy_repeat`, or `row_gather` for `k_transpose_window`) + a compute stage. The readers are
  byte-identical (output CB → `cb_src_tiles`, padding zeroed in pre-transpose coordinates, row_gather gathering alone);
  the new `aten_strided_copy_transpose_compute.cpp` transposes per block into `cb_tile_block`; the existing writers walk
  dst pages with the tile column / row page strides swapped.
- **Formats**: bfloat16 CBs UInt16. `_transpose_compute_format` already maps float32 / int32 to the 32-bit
  unpack-to-DEST path (`fp32_dest_acc_en` + `UnpackToDestFp32`); a probe found both bit-exact on special patterns, so
  Refinement 7's transpose half is a SUPPORTED flip plus validation.
- **Knobs**: `SRC_TILES_CB_DEPTH = 2`; `TRANSPOSE_BLOCKS_PER_CORE = 1` (measured 1 / 2 / 4 on K^T: 2070 / 2291 / 3046 ns).
- **Perf** (Blackhole kernel time, Refinement 8's starting point): K^T `[1,8,64,128]` 2070 ns (its tile_copy twin
  1770 ns; ~220 ns of the gap is the third kernel's launch skew); K^T over 1024 slots 11346 ns, writer-bound like its
  twin (11324 ns).

### [x] Refinement 5 — alignment w_non_aligned + view_kind general: the element-gather regimes

**Goal**: add `"w_non_aligned"` to `SUPPORTED["alignment"]` and `"general"` to `SUPPORTED["view_kind"]` by building the two element-granular regimes from the design:

- **`element_gather_tile`** (R5): runs that start mid-tile (head dim 80, `x[..., 16:]`), for every view kind.
  - Source face rows are staged once per core.
  - Elements shift into the output slot by RISC copies.
  - Shifts that are multiples of 16 B may use NoC copies.
- **`element_gather_general`** (R7): a per-element gather for `general` views (a step along the last dim, a channels-last permute). It is its own kernel, selected only for general views (prompt MUST: the tile paths MUST NOT slow down for it).

Cells moved from xfail to pass (bfloat16):
- `test_op_loose[head_split_dim80]` (rows / w_non_aligned)
- `test_op_loose[cols_from_16]` (slice / w_non_aligned)
- `test_op_loose[step_cols]` (general)

**Verifier notes**:
- **Bundled because both regimes share the same machinery and neither is a perf target.** Both move single elements from staged source bands into output-tile slots with RISC copies. They differ only in the source walk: runs vs per-element strides. Both are scheme-changes, but they share that machinery.
- **Do not fold `w_non_aligned` into the general per-element kernel.** Its views are contiguous runs, and the design rejects `per_element_universal` as a dead end.
- **Dependency.** `cols_from_16` is a slice, so this needs Refinement 2.
- **Build both 4-byte-ready** (element size from a CT arg). Refinement 7's `cols_from_16` float32 and `nhwc_to_nchw` int32 cells run these kernels.
- **Fixed arg counts per kernel**, for the program cache.
- No implementation skill covers element-gather regimes.

**Done when**: the three cells above pass, every earlier cell still passes, and a guard measurement shows no `tile_copy` / `row_gather` / `tile_transpose` regression from the new dispatch branches.

**As built** (see `changelog.md` → Refinement 5):
- **Cells**: the three cells pass bit-exact; every earlier cell and the 147-case regression net still pass; the guard
  set (12 views over every existing kernel path × DRAM / L1 output) is within −1.1 .. +2.4 % of the pre-R5 code (5-run
  medians, noise) with argument-identical descriptors. Pinned by `test_aten_strided_copy_element_gather.py` (105 cases).
- **One reader, two mechanisms** (`aten_strided_copy_element_gather_reader.cpp`, CT `face_mode`), the `tile_copy`
  writer, row_gather's element walk (`element_walk_common.hpp`, now shared):
  - **FACE** (element_gather_tile on views aligned at face granularity — a 16-element shift: both golden w cells):
    every output face is one source face, read from DRAM straight into its slot face (no staging; face offsets keep the
    64-B rule).
  - **SEGMENT** (any other shift; element_gather_general always): whole source tiles staged in a cache
    (`cb_src_staging`, 64 KiB), RISC copies in segments of constant step (runs: word copies, funnel-shifted for odd
    shifts; steps: per stretch inside a source face).
  - w_non_aligned transposes: element_gather_tile on the pre-transpose view + the transpose stage. Repeat dims: the
    `tile_copy_repeat` writer walk.
- **4-byte ready**: a probe through the descriptor finds `cols_from_16` float32 / int32, `nhwc_to_nchw` int32 / float32,
  `cols_from_3`, `step_cols` and a w_non_aligned transpose bit-exact with special patterns, so Refinement 7's
  element-gather half is a SUPPORTED flip.
- **Grid**: element views run one tile per core with the light views' dispatch policy (no per-core args, whole grid
  rows; `MIN_TILES_PER_CORE_ELEMENT = 1`).
- **Perf** (Blackhole, kernel ns / trace µs per call, first build → as committed): head_split_dim80 2702 → 2053 /
  3.16 → 2.49; cols_from_16 2956 → 2090 / 3.37 → 2.39 (its tile_copy twin 1944 ns / 2.72 µs); SEGMENT views over 32
  tiles ~28 µs (cols_from_3, step_cols 512×256), RISC-copy and segment-bookkeeping bound (ablation in the changelog).

### [x] Refinement 6 — Speed up the bandwidth-bound prefill views and repeat_kv

**Type**: perf

**Goal**: speed up the supported views that are DRAM- or transaction-bound, using the relevant patterns in `ttnn/ttnn/operations/examples/master.md`. No SUPPORTED change.

**Target shapes**:

| View | Regime | Size | Current | Target / reference |
|------|--------|------|---------|--------------------|
| Qwen3 prefill head split `[1, 128, 16, 128] → [1, 16, 128, 128]` | `row_gather` | 256 tiles | — | prompt target ≤ 4.6 µs, 1.3× the whole-tile floor |
| Head merge `[1, 16, 128, 128] → [1, 128, 16, 128]` | `row_gather` | 512 tiles | — | stock 12.23 µs |
| Llama prefill head split | `tile_copy` | — | 3.12 µs | SOL 2.05–2.35 µs |
| `repeat_kv` `[1, 8, 1, 64, 128] → [1, 8, 2, 64, 128]` | `tile_copy_repeat` | 128 tiles | — | prompt target ≤ 2 µs |

**Levers**: all T2:
- **`bank_stagger`.** This is the design's untried lamp: every core's range starts on a page multiple of 4, so cores walk the DRAM banks in lockstep.
- **`double_buffer` block / depth co-tune** (`TARGET_BLOCKS_PER_CORE`, `BLOCK_TILES_CAP`, `TILE_CB_DEPTH`).
  - Today a core holding more than 32 tiles splits as 32 + remainder: `many_blocks` cuts 38 tiles as 32 + 6, so the second block barely overlaps.
  - Balanced blocks (19 + 19) are the knob-turn to try.
  - The chunk-granularity floor holds: whole tiles minimum, and coarser amortizes.
- **`row_gather`'s staging-reuse window** (`gather_group_extent`).
- **`trid_double_issue`**.

**Verifier notes**: take the most-impacted shape first. The four shapes share the bandwidth regime, so a lever should be judged on all of them.

**Done when**:
- Measured device-ns improves on the most-impacted of these shapes, moving them toward the prompt targets.
- The golden suite is green.
- There is no regression across the config-spanning guard set: one representative per kernel path (`tile_copy`, `row_gather`, `tile_copy_repeat`, `tile_transpose`, `element_gather_tile`, `element_gather_general`) × placement (DRAM output, L1 output).

**Outcome**: Blackhole, pre-R6 → now, interleaved A/B, 3-run medians. Guard set: 22 views × DRAM / L1 output, bit-exact,
within noise elsewhere.

| View | Kernel time | Trace time per call |
|------|-------------|---------------------|
| Qwen3 prefill head split | 9953 → 9106 ns (−8.5 %) | — |
| ... L1 output | 9559 → 8124 ns (−15 %) | — |
| `repeat_kv` | 2265 → 2116 ns | 3.66 → 2.51 µs |
| `kv_window_repeat` | 2296 → 2155 ns | 3.67 → 2.52 µs |
| Head merge | 8.7–8.8 µs, unchanged | — |
| Llama prefill | 3.3–3.5 µs, unchanged | — |

- **Landed**:
  - row_gather **shared staging** (`GATHER_SHARE_STAGING`): each 1-KiB source band is staged once per share group, a
    semaphore handshake follows, and pieces move by remote L1 reads. With reader-only staging and a one-pass group
    plan, the Qwen3 prefill reads 512 KiB instead of 1.25 MiB of merged bands.
  - The repeat views' **grid knob** (`MIN_TILES_PER_CORE_REPEAT = 2`, with the derived start state and whole grid
    rows).
- **Parked at their no-op default, measured null**:
  - `BANK_STAGGER`: −1.9 % / flat / +2.9 %.
  - `BALANCED_BLOCKS` and the cap / depth co-tune: `many_blocks` is at the ≈ 430 GB/s DRAM ceiling.
- **Dropped, measured worse**:
  - The staging-reuse window: CB blocks of a shared window under trids, +0.3–0.7 µs. The writer RISC issues both its
    moves and the writes.
  - A batched issue counter in the move loop.
- **What binds now**:
  - **Qwen3 prefill**: the 16 384 32-B piece moves, NoC command-buffer bound at ~30 cycles each, ~3.8 k cycles per RISC
    on 64 cores, then ~2 k cycles of writes. The stages were balanced before: ablation gave the DRAM path 13.3 k cycles
    alone, the moves 9.2 k alone, and a 4.7 k floor. The 4.6 µs target needs the moves spread or removed.
  - **Llama prefill and `repeat_kv`**: fixed-cost bound. Each core pays launch skew plus one DRAM read trip plus one
    write trip.
- **Next, not done here**:
  - Share groups that cut gather groups unevenly, so the shared path (and head merge) can use all 110 cores. That is a
    new group protocol.
  - The design's `row_gather_untilize_tilize`, which takes the row shuffle off the NoC. That is a new regime with a
    UInt16 bit-exactness risk.
  - Trid double issue across tile_copy blocks, which the overlap lamp needs.
  - All three are scheme-changes beyond this refinement's T2 levers.

### [x] Refinement 7 — dtype float32 + int32 across every regime

**Goal**: add `ttnn.float32` and `ttnn.int32` to `SUPPORTED["dtype"]` for every built regime. These are 4-byte elements: 4-KiB tiles, 64-B face rows, 128-B row pieces.

- **Bit-exact.** float32 never passes through the 19-bit source registers: the transpose uses the 32-bit unpack-to-DEST path with `fp32_dest_acc_en`. int32 must work over its full range.
- **Data-movement regimes.** `tile_copy`, `row_gather`, `tile_copy_repeat` and the element gathers derive every size from the `tile_bytes` / `face_row_bytes` / element-size CT args, so for them this is a SUPPORTED flip plus validation.
- **Where the real work is.** `tile_transpose`'s 32-bit CB formats and unpack-to-DEST path, and confirming the element-gather kernels on 4-byte elements.

Cells moved from xfail to pass (11 cells):
- **float32 and int32 (8 cells):**
  - `test_op[qwen3_head_split]`
  - `test_op[repeat_kv]`
  - `test_op[rotary_half_hi]`
  - `test_op[k_transpose]`
- **float32 only:**
  - `test_op_loose[cols_from_16]`
  - `test_regression.py::test_float32_special_values[k_transpose]` (the prompt's R6 gate)
- **int32 only:** `test_op_loose[nhwc_to_nchw]`

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Dtype comes last on purpose.** It is the lightest axis and it extends every kernel built in Refinements 1–5, so it is done once, against final structures.
- **Which parts of the skill apply.** Use the dtype set, the per-dtype CB data formats and the unpack-to-DEST tagging. Do **not** expose `compute_kernel_config`: the prompt fixes the signature, and a bit-exact copy has no precision knob.
- **No EXCLUSIONS for float32 / int32 failures.** Every failure here is a bit mismatch (`severity=bug`), so fix it rather than excluding it. This op has no `bfloat8_b` / non-aligned carve-out.
- **Ledger.** `l1_ledger.md`'s 4-byte footprint bound (≤ 256 KiB for `cb_tile_block`) must be re-checked with the staging and compute CBs added in Refinements 1 and 4.

**Done when**: the 11 cells above pass bit-exact and every bfloat16 cell still passes. After this refinement SUPPORTED equals `feature_spec.TARGET` on every axis, `EXCLUSIONS` is empty, and the verifier CLI reports `xfail_expected = 0`.

**Outcome**: done.
- `SUPPORTED["dtype"]` now covers bfloat16, float32 and int32, so SUPPORTED equals TARGET on every axis and EXCLUSIONS is empty.
- No kernel or descriptor logic changed: every kernel already derived its sizes from `tile_bytes`, and `_transpose_compute_format` already selected the 32-bit unpack-to-DEST path.
- All 11 cells pass bit-exact, and the golden run is 33 of 33 (29 cells + 4 regression tests). All 29 golden cases now sit inside SUPPORTED.
- `test_aten_strided_copy_4byte.py` (144 cases) pins 44 views in float32 and int32 across every regime and mechanism.
- The largest measured 4-byte L1 footprint is 576 KiB per core (`l1_ledger.md`).

### [x] Refinement 8 — Speed up K^T and the 4-byte copies

**Type**: perf

**Goal**: speed up K^T and the 4-byte copies, using the relevant patterns in `ttnn/ttnn/operations/examples/master.md`. No SUPPORTED change.

**Target shapes**:
- K^T of `[1, 8, 64, 128]` (`tile_transpose`, bfloat16, 64 tiles).
  - SOL: 0.51–0.59 µs.
  - Stock: 1.63 µs kernel, 4.48 µs per call in a trace on 64 cores, and not bit-exact.
  - Prompt target: **≤ 1.6 µs kernel, bit-exact**.
- The float32 K^T cell, and the float32 Qwen3 prefill head split. 4-KiB pages change the transaction mix (the `double_buffer` transfer-size lever) and the 64-B face-row alignment.

**Levers**:
- Reader → compute → writer block and CB-depth co-tune (`double_buffer`, `compute_block_size`).
- One `transpose_init` per kernel.
- Grid sizing on trace time per call (K^T is a decode-layer op).
- `bank_stagger`.

**Verifier notes**: this is the last refinement in the queue; the generality candidates are exhausted. Further perf phases continue as trailing perf passes until `/perf-ceiling-dm` shows no headroom on the prompt's shapes.

**Done when**:
- Measured device-ns improves on K^T (moving it toward ≤ 1.6 µs kernel, still bit-exact) and on the float32 shapes.
- The golden suite is green, including `test_float32_special_values` and `test_bfloat16_special_values`.
- There is no regression across the config-spanning guard set: one representative per kernel path × dtype width (2-byte, 4-byte) × placement.

**Outcome**: Blackhole, pre-R8 (df3e26dc3bb) → now, interleaved A/B, 3-run medians (5-run where near the noise band),
every case bit-exact. K^T `[1,8,64,128]` kernel 2126 → **1755 ns** bfloat16 (−17.5 %), 3344 → **2369 ns** float32
(−29 %); trace per call 2.70 → 2.06 µs / 3.76 → 2.66 µs (stock 4.48). Other transposes: `k_transpose_46` 2510 → 1761 /
3736 → 2304, `k_transpose_window` 21361 → 4978 / 21496 → 5294, K^T over 1024 slots 11359 → 10824 / 22753 → 22034.
4-byte copies: Llama prefill head split 6004 → 5893 ns (L1 output 4770 → 3846), `rotary_half_hi` 4327 → 4211,
Qwen3 prefill head split 11929 → 11821 (flat). The guard set (25 views × bfloat16 / float32 × DRAM / L1 output) is within
noise elsewhere.
- **Landed**: transposes one tile per core with the light views' dispatch policy (`MIN_TILES_PER_CORE_TRANSPOSE = 1`);
  streaming push for transposes (`STREAM_PUSH_TILES_TRANSPOSE = 1`: a transaction id per sub-block, cumulative waits);
  plain copies at 3 tiles per core (`MIN_TILES_PER_CORE_COPY = 3`); the writer's first address before its wait; no
  second divide in the walk derivation. One `transpose_init` per kernel was already in place.
- **Parked, measured**: streaming for copies (`STREAM_PUSH_TILES = 0`: the DRAM-bound Llama prefill +5–10 %, its writes
  then mix with the grid's reads); `BANK_STAGGER` (+4–14 % on the copies).
- **What binds now**: K^T is a one-tile chain per core: ~450 ns of launch skew, then (cycles, bfloat16) a reader
  prologue of ~370 (the derivation of the core's start ~270: L1 loads and divides), a 2-KiB DRAM read ~460, the
  transpose stage ~220 (float32 ~410: the 32-bit unpack-to-DEST transpose), the write issue ~100 and its ack ~280.
  The float32 Qwen3 prefill is bound by the shared path's piece moves, as in bfloat16; the per-core direct path (every
  64-B face row is DRAM-aligned) measured slower, 14.2–17.5 µs.
- **Next, not done here**: a linear-walk reader fast path (K^T's pre-transpose walk is the identity: `src = base + pos`,
  no digits, ~5 loads and 2 divides fewer, an estimated ~75 ns) and fewer split-arg words, toward the ≤ 1.6 µs K^T
  target. The row_gather grid split by path and dtype: head merge float32 runs 13.2 µs per-core on 64 cores vs 15.0 µs on
  110, but the same knob value costs the Qwen3 prefill its shared staging. Neither was done: the first is a new
  reader path for ~4 % on one shape; the second needs a per-path grid policy outside the target shapes.

### [x] Refinement 9 — Fix the row_gather shared-staging hang (found after the run, by the by-hand sweep under --dev)

**Type**: correctness

**Goal**: the `row_gather` shared-staging path must never hang. Found after the run by the lead's by-hand sweep
(`tests/sweeps/test_aten_strided_copy_sweep2.py`): under `scripts/run_safe_pytest.sh --dev` the Qwen3 prefill head
split at a 40-token prompt, `torch_view((1, 40, 16, 128), lambda q: q.transpose(1, 2))` in bfloat16, hung on its very
first call ("TIMEOUT: device timeout, potential hang detected"; "waiting for physical cores to finish: 14-3, 14-2"),
and every later test on that device failed. Perf 2 already reported the same path hanging intermittently under `--dev`
(`merge_w17` bfloat16, `merge_h40` float32: the reader core sits in firmware waiting for writes to drain after the
kernel returns). Without `--dev` the same views pass (207/207 in the sweep), so the defect is timing-dependent, and in
production it takes the whole chip down. Every head split or merge whose token count is not a multiple of 16 takes this
path (`_share_group_shape`), i.e. most Qwen3 prompts.

**Golden cell added**: `test_op_loose[qwen3_head_split_t40-...]` (bfloat16; `feature_spec.py`, now 30 cases).

**Done when**:
- The root cause is found and fixed, not hidden: no delays, no routing the views away from the path unless the path is
  removed with no perf loss on the prompt's shapes. The symptom (a core waiting in firmware for its writes to drain after
  the kernel returned) points at NoC write accounting: every posted write and every write on the other NoC acknowledged
  before the kernel ends, on the NoC whose counters the firmware checks; check the reader's staging writes and the
  per-core table writes.
- Under `--dev`: `qwen3_head_split_t40` bfloat16, `merge_w17` bfloat16 and `merge_h40` float32 pass 20 consecutive calls
  each, and the whole golden suite passes under `--dev`.
- `tests/sweeps/test_aten_strided_copy_sweep2.py` (the head splits and merges at 15, 17, 40, 46 and 100 tokens, the
  other paths golden does not reach, three dtypes) passes with and without `--dev`, and the golden suite is green.
- No perf regression above 3% on the prompt's perf shapes (Qwen3 prefill head split, repeat_kv, K^T, rotary half).
**Resolved**: root cause = the shared-staging reader returned right after `share_done` (n non-posted semaphore atomics)
without waiting for their acks; the firmware's exit `ASSERT(ncrisc_noc_nonposted_atomics_flushed)` (`ncrisck.cc:87`,
compiled in only under `--dev`) halted the core. Fix: `row_gather::share_signals_acked()` (`noc_async_atomic_barrier`)
as the last NoC action of both RISCs. The reader does no NoC writes (staging is reads; the per-core tables are
host-written common args), so the atomics were the only outstanding class. All Done-when gates pass; perf ±1 % (noise).
