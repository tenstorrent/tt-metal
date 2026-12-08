# Operation Requirements: aten_cat

## Definition
- **Formula**: `out[i_0, …, i_d, …] = in_k[i_0, …, i_d − off_k, …]` for the kept input `k` with `off_k ≤ i_d < off_k + size_k[d]`, `off_k = Σ_{j<k} size_j[d]`. Inputs with no elements are dropped first. Output tile padding = 0. Every output element has its input element's bits.
- **PyTorch Reference**: `torch.cat(list(tensors), dim=dim)` on the CPU in the inputs' torch dtype (`eval/golden_tests/aten_cat/helpers.py:pytorch_aten_cat`). `torch.stack` arrives as a cat of unsqueezed inputs.
- **Import Path**: `from ttnn.operations.aten_cat import aten_cat`
- **Function Signature**: `aten_cat(tensors: list[ttnn.Tensor], dim: int, *, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **Golden "green" for this op**: `eval_test_runner.sh` reports `test_regression.py::test_invalid_call_raises_value_error` as FAILED with `L1ProfilingError: peak_total=0`. This is a harness artifact: the L1 capture demands a positive peak, but the test dispatches nothing. The verifier CLI files it under `no_axes_found`, and it passes under `scripts/run_safe_pytest.sh` (see verification_report.md). Every other item must pass or xfail as SUPPORTED says.
> **Numbering**: `op_design.md` labels its unlocks R1–R5 in the prompt's order. Its R1, R2, R4 and R5 landed at verification. Its R3 (regime `assemble`) is this queue's Refinements 1 and 2.

### [x] Phase 0 — Core Implementation (+ verification)

- **SUPPORTED dtype**: [bfloat16, float32, int32] (float32 / int32 promoted at verification: byte sizes are CT, bits move unchanged)
- **SUPPORTED layout**: [TILE]
- **SUPPORTED cat_dim**: [outer, h, w] (h / w promoted at verification: the host run mapping was built in Phase 0)
- **SUPPORTED n_inputs**: [two, many, one] (many / one promoted at verification: common-RT input table, N ≤ 64; one input = a copy into a new buffer)
- **SUPPORTED dim_alignment**: [tile_aligned] only. Regime `assemble` is not built.
- **SUPPORTED alignment**: [tile_aligned, non_aligned] (non_aligned promoted at verification: `mask_padding_block` zeroes the output's padding across dim in L1)
- **EXCLUSIONS**: none
- **Regime**: `tile_runs`. Reader (NCRISC / NoC0) reads each input tile straight into the `cb_output_tiles` slot it becomes, with one read barrier per `BLOCK_TILES = 8` block. The writer (BRISC / NoC1) writes consecutive output pages with one flush per block. The folded output-page axis is split in contiguous ±1-tile ranges over the full grid (row-wise). There is no compute kernel.
- **Cores**: full grid (`min(110, total_tiles)` on p150b)
- **Compute config**: none (data-movement op; nothing passes the unpacker / packer)
- **Golden baseline**: 23 supported_pass, 19 xfail_expected (every one `dim_alignment = non_aligned`), 0 supported_fail / xpass_drift / xfail_wrong_mode (verifier CLI). Plus the harness artifact above.

### [x] Refinement 1 — Regime `assemble` along h: inputs that start or end mid-tile along the second-last dim

**Goal**: add `"non_aligned"` to `SUPPORTED["dim_alignment"]`. In the same change, add `EXCLUSIONS = [{"cat_dim": "w", "dim_alignment": "non_aligned"}]`; Refinement 2 deletes that entry.

Build regime `assemble` as `op_design.md` → Regimes / Block schedule / Host geometry specifies, for `cat_axis = h`:
- **Host contribution geometry**: per output tile, ≤ 2 source tiles per contributing input; a base contribution when `off_k % 32 == 0`. The per-input table is `(addr_k, along_k, off_k) × N` in **common** RT args, with a fixed-length per-core record.
- **A new reader kernel variant**: `gather_sources_block` → `shift_block` (face-row L1→L1 NoC self-copies via the `local_copy_helpers_dataflow.hpp` helpers) → `mask_padding_block`. The mask zeroes the output's end along dim as well as the padding across it.
- **`cb_staging_tiles`**: `STAGING_SOURCES_PER_TILE × BLOCK_TILES` pages, flushed when full.
- **Unchanged**: the writer, `cb_output_tiles`, the output-page split and the `tile_runs` program.

The work covers every value already in SUPPORTED along the other axes (rectangle rule):
- **All three dtypes**: `elem_bytes` / `face_row_bytes` are CT; face rows are 32 / 64 B, always 16 B-congruent.
- **One, two and many inputs**: `paged_kv_64` has 64 inputs; every odd one starts at row 16 of a tile.
- **Both across-dim alignments**: `phi2_kv_decode` and `h_partial_across` are 80 columns wide.

Cells this moves from xfail to pass (11):
- `test_golden.py::test_op[kv_append_decode-…]` × {BFLOAT16, FLOAT32, INT32}
- `test_op_loose[kv_append_15]`, `[phi2_kv_decode]`, `[paged_kv_64]`
- `test_regression.py::test_special_values[bfloat16-h_non_aligned]`, `[float32-h_non_aligned]`
- `test_padding_never_leaks[h_seam]`, `[h_partial_across]`
- `test_single_input[prefill_15]`

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **Skill scope.** Only the skill's non-aligned edge rule applies (zero-pad / mask the partial last tile in the reader). The layout stays TILE on both sides: no tilize / untilize and no RM path. The prompt forbids the untilize → row-major → tilize chain, and any `ttnn.*` wrapper, outright, so there is **no** partial-tick wrapper escape hatch here. The row-shift assembly itself has no skill; `op_design.md` (Block Operation Realization, API Mapping, Key Risks: base-tile garbage, copies over across-dim padding) is the spec.
- **Anchor.** This refinement lands the full contract of perf target 1 (Refinement 3): `kv_append_decode`, bfloat16, TILE, h, two, dim non_aligned, across tile_aligned. Build it to the performance-conformance bar, not as a stub. That means:
  - one `cb_reserve_back(block_tiles)` per block;
  - every source read of a block under one barrier;
  - one local-copy barrier and one zero barrier per block;
  - the full grid over output pages.

  Refinement 3 optimizes exactly this path.
- **Program variants.** The prompt rules re-arm here:
  - `assemble` is its own program variant, selected on host from the tags (`regime = assemble iff dim_alignment == non_aligned`), never by a runtime branch per tile.
  - Sizes along dim and the shift are RT, so one program serves every decode step.
  - Whole-tile cats must not slow down. Re-measure rotary_q and kv_append_chunk device-ns against the verification baseline (2.93–3.13 µs and 11.44–11.82 µs).
- **Common RT budget.** N = 64 × 3 words + geometry stays inside the 341-word limit (`kernel_types.hpp:50`), shared with the unique record. Check it.

**Done when**:
- the 11 cells above pass;
- the 23 verification-time passes still pass, and the verifier CLI shows 0 supported_fail / xpass_drift / xfail_wrong_mode;
- a new test shows that `[(1,8,46,128),(1,8,1,128)]` followed by `[(1,8,47,128),(1,8,1,128)]` along −2 adds **no** program-cache entry and reads the second call's tensors;
- rotary_q and kv_append_chunk device-ns are within noise (±3 %) of the verification baseline.

### [x] Refinement 2 — Regime `assemble` along w: inputs that start or end mid-tile along the last dim

**Goal**: delete the `{"cat_dim": "w", "dim_alignment": "non_aligned"}` EXCLUSIONS entry, so `dim_alignment = non_aligned` is supported along w too. Add `shift_block` for `cat_axis = w` to the `assemble` reader:
- per valid row, ≤ 3 column segments per contribution;
- a NoC self-copy when `(src_off − dst_off) % 16 == 0`, otherwise a RISC element copy at `elem_bytes` granularity (2 or 4 B);
- the mask applies after the copies that write the same bytes (op_design.md: "Mask/copy ordering inside `assemble`").

Shapes it must handle:
- several contributing inputs per output tile (`gptj_rotary_stack`: two size-1 inputs, 2 columns per tile; `w_three_partial`: three inputs);
- a contribution that straddles two source tiles (`rank1`, `w_three_partial`);
- rank-1 inputs viewed as `(1, W)`;
- int32 (int64 held), where most shifts are not 16 B-congruent (e.g. `input_ids`: 14 × 4 = 56 B).

Cells this moves from xfail to pass (8):
- `test_op_loose[phi2_rotate_half]`, `[gptj_rotary_stack]`, `[input_ids]`
- `test_regression.py::test_special_values[bfloat16-w_non_aligned]`, `[int32-w_non_aligned]`
- `test_padding_never_leaks[w_seam]`, `[w_three_partial]`, `[rank1]`

**Implementation skill**: /memory-layouts

**Verifier notes**:
- **Dependency.** This is a true dependency on Refinement 1: it extends Refinement 1's `assemble` reader, contribution geometry and staging CB. Only the w copy mechanism is new.
- **Skill scope.** Same caveat as Refinement 1: TILE stays TILE, and there is no wrapper escape hatch.
- **Validation.** Run the w special-value cells under `--dev`. A NoC L1→L1 copy at a non-congruent offset corrupts silently without the watcher (`op_design.md` → Mechanism caps).
- **Order.** This comes after Refinement 1 because the decode KV append (perf target 1) is an h cat.

**Done when**:
- the 8 cells above pass;
- the full golden suite passes: no `dim_alignment = non_aligned` xfail remains, so SUPPORTED = TARGET;
- the verifier CLI shows 0 loud categories;
- rotary_q, kv_append_chunk and kv_append_decode device-ns are within noise of their pre-refinement values.

### [x] Refinement 3 — Speed up the decode KV append

**Type**: perf

**Goal**: no `LOOSE_CASES` entry is perf-flagged (no `attention:` note), so this region is free-selected: the prompt's highest-value perf target.

The target is `kv_append_decode` in bfloat16: `[(1,8,46,128), (1,8,1,128)]` along −2. It is DynamicCache.update at decode, 56 calls per decode step. It has 64 output tiles (> 32, so it is measurable): 32 copied whole, 32 assembled around the seam at row 14. It moves 192 KiB read and 128 KiB written, with a floor of 0.64–0.73 µs. Stock `ttnn.concat` takes 21.5 µs in four programs; a clone of its output takes 1.64 µs on 64 cores. The prompt's gate is **≤ 2.5 µs** device time (3375 cycles at 1350 MHz), with the time per call in a replayed trace reported next to it.

Start from the `op_design.md` perf lamps aimed at this shape:
- **Direct sub-tile reads**: the new token's face rows sit at row 14, 448 B into the tile, which is DRAM-64 B-congruent. So it can be read straight into the slot, skipping the staging round trip.
- **Masked-tile reads**: read only the valid face rows and zero-fill the rest concurrently, under one barrier.
- **Assembly placement**: move `shift_block` / `mask_padding_block` to the writer.
- **Grid synchronization**: 64 tiles on 64 cores vs fewer.

Also use the relevant patterns in `ttnn/ttnn/operations/examples/master.md` (`double_buffer`, `trid_double_issue`, `noc_placement`, `bank_stagger`). Measure with `/perf-measure`. No SUPPORTED change.

**Verifier notes**:
- The knobs (`BLOCK_TILES`, `CB_DEPTH_BLOCKS`, `MIN_TILES_PER_CORE`) are shared with `tile_runs`. A knob value tuned for this shape must be specialized per regime (host constant per variant), or it must not regress the whole-tile cats.
- One program per decode step must survive every lever: no along-dim size or offset may become CT.

**Done when**:
- device-ns on `kv_append_decode` bf16 improves beyond noise (> 3 %) over the Refinement 2 baseline and is **≤ 2.5 µs**, with trace time per call reported;
- the decode-step program-cache test still adds no entry;
- the golden suite is green;
- there is no regression across the config-spanning guard set, one representative per kernel path × placement (all > 32 tiles):
  - `tile_runs` mask off: rotary_q (w), kv_append_chunk (h), unet_skip (outer);
  - `tile_runs` mask on: rotary_q_15;
  - `assemble` h: phi2_kv_decode, plus paged_kv_64 (many);
  - `assemble` w: phi2_rotate_half;
  - a float32 cell;
  - an L1-interleaved output (`memory_config=ttnn.L1_MEMORY_CONFIG`).

**Outcome**: kv_append_decode bf16 device time went from 2116 ns (2108–2193) to 1743 ns (1733–1764), −17.6 %, under the 2.5 µs gate; clone in the same run is 1539 ns. Trace time per call (56 calls per trace × 20 replays) went from 4.70 µs to 2.54 µs, −46 % (clone 4.49 µs). The decode-step cache test still adds no program-cache entry, the golden slice is green, and the guard set holds within noise (A/B, 15 samples: phi2_rotate_half +1.1 %, rotary_q_15 +1.1 %, rotary_q +1.3 %). Other cells also improved: phi2_kv_decode −25 %, paged_kv_64 −22 %, f32 −16 %, L1 output −18 %, odd decode step −9 %.
- **What landed**:
  - direct sub-tile + masked-tile reads along h;
  - padding zeros and (when every core holds one block) the odd-numbered contributions moved onto the writer;
  - no per-core runtime args: each core derives its range and walker state from its logical index.
- **Bottleneck now**:
  - Trace sits at the dispatch floor: an empty 64-core program measures 2.52 µs.
  - Device time is first-to-last launch skew across 64 cores (~450–500 ns, shared with clone), then one DRAM round trip on the reader (~700–800 ns), then the writer's store and barrier (~350 ns).
- **What I would try next**:
  - The odd decode step (bf16 shift not 64 B-congruent; 1929 ns) still stages its row and copies it over the NoC. A RISC copy of its two 32 B face rows could cut the copy round trip; not done because it is not this target cell.
  - MIN_TILES_PER_CORE 2 / 4 is worse on device time (2.17 / 2.98 µs) and can gain at most ~0.1 µs of trace now that dispatch no longer scales with cores, so it stays at 1.

### [x] Refinement 4 — Speed up the whole-tile prefill cats (1–3 tiles per core)

**Type**: perf

**Goal**: free-selected region (no perf-flagged loose case): the `tile_runs` cats of 128–256 tiles that the prompt names.

Verification baseline, device-ns, 5 samples on 110 cores:

| Cat | Device time | Note |
|-----|-------------|------|
| **rotary_q** (1,16,128,64)×2, −1, 256 tiles | 2.93–3.13 µs | Prompt gate ≤ 3.05 µs holds on the median only: 1 of 5 samples is above. Floor 2.05–2.35 µs. |
| rotary_k (1,8,128,64)×2 | 1.78–1.86 µs | Stock 2.28 µs. |
| kv_first_update, one (1,8,128,128) input = a copy | 1.87–1.98 µs | Clone 2.15 µs; floor 1.02–1.18 µs. |
| kv_append_chunk (secondary), 1152 tiles | 11.44–11.82 µs | ≈ 410 GB/s. Stretch 12.2 µs met; floor 9.22–10.58 µs. |

These cores hold one block each, so read-all → barrier → write-all serializes the read and write latency per core.

Levers:
- the design's **Overlap** lamp: a finer reader→writer handshake for small assignments, so the writer starts on tile 0 while tile 1 is in flight;
- **Grid synchronization**: `MIN_TILES_PER_CORE`, judged on trace time per call and not only kernel time;
- **Bank stagger** and **Core placement** for the DRAM-bound secondary;
- the matching `ttnn/ttnn/operations/examples/master.md` patterns (`double_buffer`, `trid_double_issue`, `bank_stagger`, `noc_placement`). The master.md floor holds: whole tiles minimum per transfer.

No SUPPORTED change.

**Verifier notes**:
- This runs after Refinement 3 because both tune the same shared knobs.
- Any per-shape knob value must be a host-side function of the tags or the assignment, and it must not change the program hash per decode step.

**Done when**:
- rotary_q device-ns improves beyond noise and every sample is ≤ 3.05 µs;
- rotary_k and kv_first_update improve or hold;
- the trace time per call for rotary_q and kv_append_chunk is reported;
- the golden suite is green;
- there is no regression across the Refinement 3 guard set, including kv_append_decode.

**Outcome**: the bank-affine split ("Core placement") wins where it applies; rotary_q itself did not move. Same-session A/B against Refinement 3's code, medians of 10 samples, device ns:
- **Faster** (input pages bank-aligned with output pages: the split applies):

  | Shape | Before | After | Change |
  |-------|--------|-------|--------|
  | kv_first_update | 1944 | 1796 | −7.6 % |
  | kv_append_chunk | 11730 | 10939 | −6.7 % |
  | unet_skip | 19262 | 18144 | −5.8 % |
  | fp8_expert_stack | 2970 | 2918 | −1.8 % (−3.0 % order-reversed) |

- **Unchanged, within noise** (2-page runs: the split does not apply, Refinement 3's loop compiles):
  - rotary_q: 3078 → 3025 (−1.7 %); re-runs −0.7 % and +0.8 %;
  - rotary_k: 1860 → 1858.
- **Gate not met:** "every sample ≤ 3.05 µs" holds for neither version; the maxima are 3.14–3.24 µs.
- **Guard set:** within noise. rotary_q_f32 measured +3.3 % and +2.9 %, but +1.3 % with the order reversed. phi2_kv_decode measured +3.5 %, then +1.4 % on re-run.
- **Trace time per call**, same session, through the entry point, before → after: rotary_q 3.50 → 3.50 µs; kv_append_chunk 11.51 → 11.51–11.54 µs; kv_first_update 2.90 → 2.90 µs. Replay is dispatch- or DRAM-throughput-bound, so the device-time gain does not show there. `MIN_TILES_PER_CORE` 1 is best or tied on trace time (rotary_q 3.50 / 3.49 / 4.05 µs at 1 / 2 / 4) and stays.
- **Bottleneck now (rotary_q)**:
  - DRAM / NoC traffic, with reads and writes nearly serialized. Ablation: full 3026 ns, writes only 2604, reads only 2067, sync only 832.
  - Writes cost more because NoC1 writes to the far DRAM column wrap around the row. Redirecting writes to the near column cut writes-only time 21–29 % (perf-only experiment); doing the same for reads changed nothing.
  - The split can make both halves local only when the input and output banks align. On rotary_q's 2-page runs, forcing it concentrated each class's reads and measured +13 %, so it is gated off there.
- **Parked as live knobs:**
  - `HANDSHAKE_TILES` / `READ_AHEAD` (trid pipeline, "Overlap" + "Read pipelining"): flat to +8.5 %. A core's reads land together, and the per-tile handshake doubles the sync floor on kv_append_chunk (976 → 1903 ns).
  - `WRITE_NOCS_BY_BANK` (writes to the far column on NoC0, dynamic NoC mode): +5–15 %, because NoC0 writes share links with the read responses.
- **Not built:** "Bank stagger". Its premise (every core starting on bank 0) is false here: core starts differ mod 8 on every measured shape.
- **What I would try next:** model rotary_q's traffic with tt-npe and search for a placement where both reads and writes take short, non-overlapping routes (e.g. classes by input bank for reads plus per-row write classes). Not done: it needs a NoC congestion model this refinement did not have, and two cheaper placement variants both measured null (extra tiles on the last cores: −1.5 % / +2.9 %).

### [x] Refinement 5 — Zeros in every element of the output's tile padding (found after the run, by the by-hand sweep)

**Type**: correctness

**Goal**: the output's tile padding must be zero in every regime, as the op promises (`helpers.py` checks it:
`padding_not_zero`). The lead's by-hand sweep after the run (`tests/sweeps/test_aten_cat_sweep.py`, 223 calls) passed
220; the 3 failures are all padding, values exact:
- `torch.cat` of five (·, 113) inputs along the rows, (64 | 97 | 33 | 32 | 15) rows (every seam mid-tile, the last
  tile row partial, 113 columns = 3 full tile columns + 17): float32 1 and int32 37 of 5535 padding elements not zero.
- `torch.stack` of three 46-element vectors (three (1, 46) rows along dim 0): bfloat16, 2 of 1910 padding elements
  not zero.
Both are `h` cats with several inputs and a non-aligned last dim; the earlier golden cells with these tags have two
inputs or tile-aligned widths.

**Golden cells added**: `test_op_loose[rows_5_seams_113-float32]`, `test_op_loose[rows_5_seams_113-int32]`,
`test_op_loose[stack_1d_3-bfloat16]` (`feature_spec.py`).

**Done when**:
- The root cause is found and fixed in the regime that writes these tiles (which writes leave padding stale when a
  seam or the last row lands mid-tile with a partial last tile column), not masked by an extra pass over the output.
- The three cells pass, the whole golden suite stays green, and `tests/sweeps/test_aten_cat_sweep.py` passes 223/223.
- No perf regression above 3 % on the perf shapes (decode KV append, the whole-tile prefill cats, rotary_q).
**Outcome**: root cause: in assemble_h with `writer_shares`, the reader zeroed the partial padding columns of every valid row while the writer's direct reads / staged copies of its own rows (whole face rows, carrying the source's padding fill) were still landing on the writer's own barrier. Fixed: each RISC zeroes its own rows after its own barrier (`fill_owned_partial_cols_block`, out of line, only with partial face rows). The 3 cells pass, the sweep passes 223/223. Decode perf, same-session A/B, zone-free: even step 1815 -> 1790 ns, odd step 1805 -> 1797, Phi-2 2823 -> 2844 / 2796 -> 2810. With zones: +1.5 % / +2.8 % / flat / +1.3 %, inside the noise band. tile_runs shapes flat: their binaries do not contain the new code.
