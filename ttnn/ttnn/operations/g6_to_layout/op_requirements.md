# Operation Requirements: g6_to_layout

## Definition
- **Formula**: `y[n, h, w] = x[n, h, w]` for `n < N, h < H, w < W` (`N` = product of the leading dims). Only the storage order changes: TILE (32×32 tiles, faces 0–3, padded to whole tiles per image) ↔ ROW_MAJOR (page `n·H + h` holds row `h` of image `n`). A bfloat16 output is bit-identical to a bfloat16 input, or exactly equal to the value of a bfloat8_b input. A bfloat8_b output is within one quantization step of the host's bfloat8_b rendering.
- **PyTorch Reference**:
  ```python
  def pytorch_g6_to_layout(input_tensor, layout, *, dtype=None, memory_config=None):
      return input_tensor.clone()   # layout / dtype / memory_config select storage only
  ```
- **Import Path**: `from ttnn.operations.g6_to_layout import g6_to_layout`
- **Function Signature** (fixed by the spec: no `compute_kernel_config`, ever):
  ```python
  g6_to_layout(input_tensor: ttnn.Tensor, layout: ttnn.Layout, *,
               dtype: ttnn.DataType = None, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor
  ```

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue shape**: the mandatory perf target (LOOSE_CASES[0], case 308: bf16 TILE DRAM-interleaved → RM bf16 DRAM) is fully inside Phase 0 SUPPORTED already. So Refinements 1–2 carry no perf-anchor duty. They are ordered by difficulty and true dependency, and they cover every `TARGET − SUPPORTED` value. Generality is exhausted after Refinement 2, so every later slot is perf. Every perf slot targets case 308, the only `attention:`-flagged case.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE] (input; output is ROW_MAJOR)
- **SUPPORTED output_dtype**: [bfloat16]
- **SUPPORTED memory_layout**: [INTERLEAVED] (input in DRAM or L1; output interleaved DRAM or L1)
- **SUPPORTED shape-derived axes**: alignment ∈ {tile_aligned, w_non_aligned, h_non_aligned}, rank ∈ {2, 3, 4}
- **Regimes**: R1 `staged_reorder`, R2 `face_direct` (`tensor_cols_tiles == 1 ∧ W ≤ 16`). Dataflow-only, so bit-exact by construction.
- **Cores**: full grid, `split_work_to_cores(grid, tensor_tiles, row_wise=True)` over the flattened tile space (110 cores on every large shape)
- **Compute config**: none (no compute kernel)
- **Golden baseline**: 58 / 89 registry cells passing (49/73 INPUTS + 9/16 LOOSE_CASES), 31 `xfail_expected`, 0 loud; 2/2 regression tests

### [x] Refinement 1 — bfloat8_b TILE input and sharded inputs (HEIGHT / BLOCK)

**Goal**: add `ttnn.bfloat8_b` to `SUPPORTED["dtype"]` and `ttnn.TensorMemoryLayout.HEIGHT_SHARDED`, `ttnn.TensorMemoryLayout.BLOCK_SHARDED` to `SUPPORTED["memory_layout"]`. Use the two deferred regimes of `op_design.md`:

- **`packer_untilize`**: a compute stage between the tile window and the row block. It unpacks the bfp8 tiles and pack-untilizes them to bf16 rows, a real value conversion, not a byte copy. `store_block` stays as it is.
- **`sharded_in_place`**: the input is consumed in place from a CB backed on the resident shard (`ttnn.cb_descriptor_from_sharded_tensor`, zero-copy). That CB replaces `load_block`. The block is the shard's live tile-rows. Core assignment is the caller's shard grid.

Cells moved from `xfail_expected` to passing (8):
- c29 `[1,32,64,256]` and c43 `[1,128,256,32]`: bf8b TILE, L1-interleaved input, L1 output.
- loose c29 `bf16_specials` (exact gate).
- c20 `[1,1,1,256]`, BLOCK_SHARDED, 8×1 grid, one tile per core.
- c37 `[1,64,128,256]` and c48 `[1,64,128,128]`, HEIGHT_SHARDED on grid 11×7 + 9×1, shard 96 rows.
- loose c37 / c48 with the 1347776-B L1 guard.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Order: first.** Sharding is the hardest structural change in the queue. The HEIGHT shards sit on an irregular two-range grid, and their last shard holds 32 live rows of 96. The BLOCK shard has 8 cores, each writing a 64-B segment of the one shared output page. Every production sharded input is also bf8b, a true dependency, so the conversion and the placement land together. The sharding itself is local: no axis it cuts is dependent, so there is no cross-core combine.
- **Fixed signature.** Do **not** add `compute_kernel_config`; the spec's signature is fixed. Use the skill for the dtype-driven CB formats (bfp8 tile pages are 1088 B, so the reader takes whole tiles) and the compute wiring only. Hard-code the compute config.
- **Bit identity.** The output must equal the host's rendering of the bf8b input bit-for-bit, and the specials loose case grades exactly that. The design records that the unpack → SrcA → MOVA2D path zero-substitutes exponent-0 datums under the default Src zero flag (-0.0 → +0, subnormals → +0). Probe loose c29 first. If any bit differs, route the datacopy through a preserve-zero path (`copy_tile_init` sets it) or unpack to DEST. Never EXCLUDE the cell.
- **Native sharding.** Native means the CB is placed on the shard. A `TensorAccessor` re-read of a core's own local shard does not count as implemented. "Touches no L1 beyond live shard rows" (spec rule): the last shard runs only its live tile-row. The L1-interleaved output's per-core share stays inside 1347776 B (`out_l1_share`).
- **Cache key and plan report.** Add the input's shard spec (grid, shard shape, orientation) to the program-cache key (BB-07) and to `select_plan` (BB-08).
- **bf16 × sharded.** These combinations are not production cells and cannot get a production test (BB-22). List them in `EXCLUSIONS` unless the resident-CB path demonstrably covers them; the EXCLUSIONS rule forbids only production cells.
- **Interleaved split.** bf8b × interleaved keeps Phase 0's full-grid tile-range split with batched reads. Ship it at the performance-conformance bar, not as a single-core stub.

**Done when**: the 8 cells above pass (loose c29 specials bit-exact), the golden suite shows no Phase-0 regression, and `l1_ledger.md` / `op_design.md` carry the new regime rows and CBs.

### [x] Refinement 2 — ROW_MAJOR input → TILE output (bfloat16 and bfloat8_b)

**Goal**: add `ttnn.ROW_MAJOR_LAYOUT` to `SUPPORTED["layout"]` and `ttnn.bfloat8_b` to `SUPPORTED["output_dtype"]` via the design's `row_major_to_tile` regime, natively in-kernel, on the full grid:

- **bf16 output, dataflow-only** (bit-exact by construction). The reader reads each live row segment of a block into a row stage, the reorder does the inverse 32-B face-row permutation into tile slots, and the writer writes whole tiles.
- **bf8b output.** A compute tilize stage packs bfp8, with zero-filled padding inside any 16-value group that holds a live value.

Cells moved from `xfail_expected` to passing (23):
- 18 golden RM bf16 → TILE bf16 cells: c1989, c1991, c2022, c2024, c270, c272, c277, c289, c291, c296, c301, c310, c312, and the L1-input cases c21, c30, c38, c45 (`dtype=bf16`), c49.
- Loose c1989 `bf16_specials`, and loose c38 / c49 with the L1 guard.
- c16 `[1,1,1,256]` and loose Q3 `[1,1,32,256]` (RM bf16 → TILE bf8b, `block_step` gate).

**Implementation skill**: /memory-layouts, /numeric-formats-metal, /interleaved-parallel

**Verifier notes**:
- **No wrapper fallback.** In-kernel only. The prompt forbids `ttnn.tilize` / `ttnn.to_layout` / `ttnn.pad` at the entry point outright, so this refinement has **no** partial-tick wrapper escape hatch.
- **bf16 stays dataflow-only.** A compute tilize path carries the same MOVA2D hazard as Refinement 1 for bf16 values, and loose c1989 specials grades it bit-for-bit. The compute stage is for bf8b output only. After Refinement 1, reuse its dtype-driven CB-format derivation for bf8b.
- **H = 1 multi-image shapes** (c1989 `[16,1,1536]`, c1991, c2022, c2024): every image is its own tile-row, with one live row and 31 padding rows. Output tile padding is free for bf16. Each image's tile-row is padded independently, so pages are `n·H + h`, never `floor(N·H/32)`.
- **L1 placement.** L1-input cases with `memory_config=L1_INTERLEAVED` put the TILE output's per-core pages inside the 1347776-B budget (loose c38/c49 guards).
- **Perf bar.** Ship at the performance-conformance bar: full-grid split, reads batched per block, whole-tile writes. Catalog `tile_reorder`: move whole pages; don't scatter faces.
- **Order: second.** "Different layouts" ranks below the sharding of Refinement 1. Neither refinement depends on the other.

**Done when**: the 23 cells above pass, with the specials bit-exact and Q3 within `block_step`. No regression on Phase 0 or Refinement 1. Ledger and design carry the new regime.

### [x] Refinement 3 — Speed up the perf-flagged profile: DRAM write transactions on case 308

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` flags case 308 `[1,2048,2048,3]` (bf16 TILE, DRAM interleaved → RM bf16 DRAM, regime R2 `face_direct`) as the mandatory perf target. The lead's goal is ≤ 147.46 µs; today it runs at **3331–3432 µs**.

Measured (verification_report.md § Performance):
- Its 4.19 M 6-B DRAM writes cost 2167 µs on their own.
- Its reads alone take 517 µs.
- Together, the write storm congests the reads: per-core reader time grades from 0.40 ms (core row y = 11) to 2.57 ms (y = 2).

Cut the DRAM write transactions. The design's deferred **`same_bank_slot_writes`** regime does it: write each bank's run of consecutive 64-B page slots in one NoC write. The run is pages `p, p+B, p+2B, …`, which `TensorAccessor::contiguous_page_stride()` / `num_contiguous_pages()` give. That turns ~38 k writes per core into one write per DRAM bank per block. The slot image is built with 32-B local face-row copies. If those copies make one RISC issue-bound, split them across both DM RISCs (catalog `split_reader`). Relevant catalog entries in `ttnn/ttnn/operations/examples/master.md`: `tile_reorder` (move whole pages), `split_reader`, `noc_placement`. No SUPPORTED change.

**Verifier notes**:
- **Floor, not target.** The 147 µs goal is below this case's physical floor. Reads are at least 128 MiB (a 32-B face row is the read quantum for 3 live values). Writes are either the measured 2.17 ms of sub-slot transactions or 256 MiB of slot runs. That puts the floor near 0.8–1.0 ms. Measure progress toward the floor.
- **Bound regime.** Writing a slot's alignment gap is writing the output buffer's own memory, which is allowed. The regime is selected by shape (`2·W < out_aligned_page_bytes`).
- **Plan report.** Report it from `select_plan`, and update `test_regime_selection`'s pinned regime for 308/286 if the name changes (BB-08).
- **Ledger.** `cb_left_faces` gains a slot-image CB or changes consumer. Update its ledger row and the data-movement budget, since output bytes rise from 24 MiB to 256 MiB.

**Done when**:
- Device-ns improves on 308, measured.
- The loose 308 specials and poisoned-padding cases stay bit-exact, and the golden suite is green.
- No regression across the config-spanning guard set, one representative per kernel path × layout × placement:
  - R2: c286 (DRAM).
  - R1: c304 (full-row blocks), c294 (column-chunked), c2038 (L1).
  - One cell per path Refinements 1–2 added.

**Outcome**: same-session device kernel time (BH, 110 cores): 308 went from 3394.7 to 1119.8 µs (3.03×) and 286 from 797.1 to 273.0 µs (2.92×). The other guard paths are unchanged, and the golden slice is 20/20 bit-exact.
- R7 `same_bank_slot_writes` cut 308's writes from 4.19 M to 105 600 bank-run writes. The image build is split: reader RISC copies (5/8 of the rows) and writer NoC copies (3/8). Blocks are 128 per core.
- **What binds now** is the scheme's DRAM traffic. On 308, the slot-run writes alone take 866 µs (256 MiB at ≈310 GB/s), the reads alone 520 µs, and both together without the copies 1034 µs. The copies add ≈80 µs.
- The wall is set by the core rows whose read issue stalls on NoC0 back-pressure (reader load 66–690 µs, graded by core row).
- **Next**: the read-side levers of Refinement 4 (bank stagger, read batches across blocks). They aim at that row gradient and belong to that refinement's scope, so they were not tried here.
- The 866-µs write floor only moves with fewer output bytes, and the 64-B page slot forbids that for a contiguous write.

### [x] Refinement 4 — Speed up the perf-flagged profile: read overlap and block co-tune on case 308

**Type**: perf

**Goal**: same flagged case 308 and the same 147 µs lead goal, on the topology Refinement 3 leaves. Today the R2 reader drains every block with one full `noc_async_read_barrier()`, so no read stays in flight across blocks. Reads alone run at 517 µs for 128 MiB (~260 GB/s with no writes competing).

Several cheap levers from `ttnn/ttnn/operations/examples/master.md` fit in one phase:
- trid-pipelined read batches across blocks (`trid_double_issue`; R1's reader already does this);
- `bank_stagger`, since per-core read time grades by core row;
- a co-tune of `pipeline_blocks_per_core` / `ROW_DEPTH` against the new writer (block size trades L1 for fewer handshakes; depth trades L1 for overlap). Whole-tile blocks minimum; coarser amortizes.

No SUPPORTED change.

**Verifier notes**: first re-profile 308 on Refinement 3's result. If the profile shows the reader off the critical path (writer/DRAM-bound with the reader idle), that measurement is the outcome. Record it in the changelog, and say which stage now bounds 308.

**Done when**: device-ns improves on 308 (measured), golden suite green, and no regression across the same guard set as Refinement 3. Alternatively, the post-Refinement-3 profile shows the read side off 308's critical path, recorded with numbers in the changelog.

**Outcome**: no lever moved 308. Every one is built, bit-exact and parked at its no-op default: 1095–1130 µs before, 1109–1113 µs after (BH, 110 cores); 286 is 269–273 µs both times.
- **The reader is on the critical path, but not for want of overlap.** Kernel time grades by core row with equal work per core: 400 µs on row y = 11, 1120 µs on y = 2. The top rows wait up to 725 µs for their read responses. The writer's flush wait is 1.6 µs in total; the rest of its time waits for the reader.
- **Read-ring depth makes it worse.** At `SLOT_READ_DEPTH` 2/3/4, 308 runs 1144/1152/1151 µs.
- **Adaptive read-ahead makes it worse.** At `SLOT_READ_DEPTH_MAX` 2/4: 1147/1173 µs.
- **Read `bank_stagger` is noise.** `SLOT_READ_STAGGER`: 1110 vs 1109 µs.
- **The co-tune is flat.** 64 or 256 blocks per core, with read depth 1 or 2: 1109–1128 µs.
- **What binds is the DRAM, not the distribution.**
  - A probe-only split, weighted by measured row speed, gives 1075 µs: the top rows still finish at ~1066 µs with 40% less work.
  - 308's 402.6 MB of DRAM traffic runs at ≈368 GB/s. c304 (363 GB/s) and c1978 (375 GB/s) reach the same combined read + write rate through different kernels. So the op sits at this board's DRAM ceiling for mixed reads and writes.
- **Next**: only fewer DRAM bytes would move 308. The 128 MiB of reads is already the face-row minimum, and the 64-B page slot fixes the bytes of a run write. A block queue claimed by NoC atomic fetch-and-add would let fast cores take more blocks, but the weighted-split probe bounds its gain at ≈2–5%, so it was not built.

### [x] Refinement 5 — Close the gap on the biggest-time to_layout cases (Qwen prefill) and the decode-size cases

**Type**: perf

**Goal**: in the Every-case table to_layout has the largest summed gap to the roofline of the four ops under work (about 77 ms over the passes). Device kernel ns, BH, 110 cores, stock ttnn is the baseline:
- Q2031 `[1, 4096, 2560]` bfloat16 TILE DRAM -> ROW_MAJOR: 97.0 us against 91.0 us, 5 376 calls (about 32 ms of the gap on its own). Q1978 `[16, 4096, 2560]`: 1 475 us against 1 456 us; Q1981 `[8, 4096, 2560]`: 736 us against 728 us. These are DRAM-bound; look for the last few percent (transaction size, bank order, number of cores, read/write overlap).
- Decode-size cases: Q2025 2.0 us against 0.1 us (1 920 calls), Q2040 4.2 us against 2.8 us (2 448 calls), Q2022 5.0 us against 1.8 us (960 calls). Remove fixed per-launch cost (core range count, runtime arguments, kernel groups).
- FLUX large cases F283 `[1, 512, 1024, 64]` 300.4 us against 291.3 us and F305 `[1, 1024, 2048, 64]` 1 186 us against 1 165 us are already within 3 % of the roofline: do not regress them.
No SUPPORTED change.

**Done when**: Q2031 and the decode-size cases listed above are faster than now, the golden suite is green, every case is still faster than stock ttnn, and no other case gets slower by more than 3 %.

**Outcome**:
- **Lever**: per-program NoC split patterns. Device kernel ns, same process, before → after:
  - Q2031 96,135 → ~92,900 (stock ~106,800).
  - Q2022 4,617 → ~2,980 (stock 14,250).
  - Q2040 3,928 → ~3,720 (stock 4,730).
  - Q2025 is 16 tiles (guard only): 1,670 → 1,656.
  - F283 / F305 unchanged (300.4 / 1,182.5 µs).
- **Bottlenecks now**:
  - Q2031: DRAM-bound throughout (flat grid throughput while active cores drop 110 → 16), within ~2% of the 91 µs roofline.
  - Q2040: a serial read burst then a burst of 192-B row writes.
  - Q2022: a 786 KB whole-tile write burst.
- **Next**: wider write segments for Q2040 (column-band ownership) and per-destination NoC choice in the to-tile writer for Q2022 (dynamic NoC). Not tried: both change the dataflow scheme of all three kernels, beyond this refinement's layout-of-the-grid lever.

### [x] Refinement 6 — Same-layout target and the Panoptic ROW_MAJOR -> TILE mismatch

**Type**: perf

**Goal**: two ways in which g6_to_layout is narrower or different from ttnn:
- A call whose target layout is the input's layout: g6_to_layout raises (`target layout ... equals the input's layout`): 8 Qwen3.8-27B calls and 3 FLUX.2-dev calls per pass. Native returns the input unchanged with no program: do the same.
- Panoptic-DeepLab input `[1, 1, 1, 256]` bfloat16 ROW_MAJOR DRAM interleaved -> TILE: the shim's verification run (`/localdev/pmilojevic/e2e/results/pdl_verify_stats.json`, key `mismatches`, why "values differ") found our output differs from native's, so the shim keeps stock for this form. Find the difference (padding bytes, tile padding value, shape or padded shape), make the output equal native's and re-enable the op for it; the page of the group-6 tracker lists to_layout as "narrower" because of this form.

Rules for every form this refinement adds: the output must equal native ttnn's output exactly (values, shape, padded shape, dtype, layout, memory config, tensor topology). Where native serves the call with no device program (it returns its input or a view of its buffer), return the same tensor or view and launch no program: a tie with stock is the best a no-op can do, list those forms in the changelog. Where native launches a program, our program must be faster than stock on every form (device kernel ns, BH, 110 cores, same profiler session). Do not change what the models compute: a form that the models call must give the bytes native gives. Evidence of the refused forms: the shim refusal counts of the three model runs (`/localdev/pmilojevic/e2e/results/pdl_dev_on_r6_stats.json`, `r6_dev_on_stats.json`, `qwen_dt3_on_stats.json`, key `refusals`) and the model call forms in `/localdev/pmilojevic/e2e/probe_data/{qwen,flux}_scen.json` and `/Users/pmilojevic/tt/campaigns/group6/scenarios_panoptic_stock_110.json` (copy on bh-qb-15: `/localdev/pmilojevic/campaign/group6/bundles/<op>/sources/local/scenarios.json`). The golden suite must stay green, the cells of the suite that are refused today (xfail_expected) must pass after the change, a form that the suite does not contain gets a unit test under tests/ttnn/unit_tests/operations/<op>/ (not in the suite), and no case that is faster than stock today may become slower than stock.

**Outcome**: same-layout calls return the input with no program (a tie with stock, the most a no-op can do). The Panoptic mismatch was the bfp8 rounding: stock rounds once, half up, for rows wider than one tile, and ours double-rounded. It is fixed with `bfp8_pack_precise` for those rows (`bfp8_pack_precise_for`), the SFPU mantissa pass removed (R6 back on the tilize helper), and the tile padding zeroed like stock's. The output is bit-identical to stock, padding included, on every row of 1..32 tiles tried. Device ns g6 / stock, before → after: c16 1,101 → 1,176 / 10,334; Q3 1,741 → 1,552 / 2,287; [1,2,70,208] 1,956 → 2,442 / 8,436; [1,1024,512] 7,514 → 6,873 / 6,536 (was already slower than stock, not a model form). The ragged forms are now bound by the padding zeros (26 rows plus per-live-row 32-B column tails). Next lever: zero a stage slot's padding once and re-zero only what a later block's live rows overwrote. Not done because every model form is already ≥ 2× under stock. Stock's lone double-rounded tile on some 33+-tile rows and R5's unwritten bf16 padding are recorded in the changelog.

### [x] Refinement 7 — g6_to_layout answers every ttnn.to_layout call itself (no native fallback)

**Type**: feature

**Goal**: `g6_to_layout` must take every call that ttnn's own unit tests make to `ttnn.to_layout` and return what `ttnn.to_layout` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology), with its own program(s), and never by running `ttnn.to_layout` or another native ttnn op. The first measurement (run r19, native fallback switched off) found 940 of 2688 calls refused, in 24 different reasons; they are listed with their counts in `ttnn_unit_test_refusals.md` in this op's folder. Today the public `g6_to_layout` entry point only looks complete because it falls back to `ttnn.to_layout` when its strict entry point (`_g6_to_layout_strict`) refuses.

**Task**: read `ttnn_unit_test_refusals.md` and ttnn's tests for the op (`tests/ttnn/unit_tests/operations/**/test_*to_layout*.py` and every other test that calls `ttnn.to_layout`), then widen the op until none of those calls is refused: every dtype, layout, rank, shape, memory placement (interleaved, sharded, DRAM, L1), argument and keyword form that ttnn's tests use. Widen SUPPORTED in the contract and the golden suite (cases that are expected refusals today become supported cases with bit-exact or tolerance checks as ttnn's tests do). Where ttnn returns a view or the input itself (no device program), return the same. Keep every case that is faster than stock faster than stock; a new path must be as fast as stock or faster on the production scenarios of the models, and the flagged perf case must not regress. Then remove the native fallback: the public `g6_to_layout` is the strict entry point (delete `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.to_layout` call).

**Done when**:
- A new unit test `test_g6_to_layout_ttnn_calls.py` replays every call form of `ttnn_unit_test_refusals.md` (shape, dtype, layout, memory config, arguments) and compares with `ttnn.to_layout` run on the same input; it fails before the change and passes after.
- The golden suite and the unit tests of `g6_to_layout` pass on healthy chips (reset the chips first).
- The module has no fallback: `grep -n "ttnn\.to_layout(" ttnn/ttnn/operations/g6_to_layout/*.py` finds no call of the native op, and `NATIVE_FALLBACK` is gone.
- ttnn's own unit tests that call `ttnn.to_layout` pass with the shim that switches `ttnn.to_layout` to `g6_to_layout` and every call is answered by `g6_to_layout` (the shim counts refusals; zero allowed).
- The A/B against stock on the production scenarios shows no case that was faster before and is slower now; list the cases that tie or lose in the changelog.

**Outcome**: no fallback left; every device call outside R1–R7 runs generic_relayout (any 1/2/4-byte dtype, rank, sharded / ND placement, pad value, sub_core_grids, dtype change via a compute copy), host tensors are converted on the host, and R5 now writes stock's zero tile padding. ttnn's 1950 to_layout tests through the shim: 1942 pass + 8 xfail(strict) like stock, 5346 calls answered, 0 refusals; golden 91/91. The nine ragged production RM→TILE forms stay 4–18× under stock (e.g. c1989 5,475 vs 27,104 ns). generic_relayout itself is RISC-copy bound and slower than stock on the unit-test forms (width-sharded [1,1,256,32768] 407 vs 8.4 µs); next lever: Tensix tilize/untilize for its reorder (no model form reaches it).
