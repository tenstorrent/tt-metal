# aten_cat changelog

## Phase 0 — tile_runs, cat_dim outer, two bf16 inputs (ttnn-implementer)

**Built** (op_design.md → Blocking Model, regime `tile_runs`):
- Op file: INPUT_TAGGERS (verbatim from the prompt), SUPPORTED = Phase 0 rectangle with an entry for every TARGET
  axis, EXCLUSIONS empty, validate() = ValueError contract (6 checks, design order) → UnsupportedAxisValue /
  ExcludedCell (+ the shared-accessor buffer-type cap).
- Work split: the folded `out_page` axis in contiguous ranges over the full compute grid, row-wise, ±1 tile.
  Knobs `BLOCK_TILES = 8`, `CB_DEPTH_BLOCKS = 2`, `MIN_TILES_PER_CORE = 1` defined once in
  `aten_cat_program_descriptor.py`; `cb_output_tiles` capacity, block counts and grid size derive from them.
- Reader (NCRISC / NoC0): `gather_block` → `mask_padding_block` (CT `mask_padding`) → push. Run walker (g, k, i)
  from a fixed-length per-core record; per-input table `(addr_k, run_k) × N` in common RT args. Each input tile is
  read straight into the output slot it becomes; one read barrier per block.
- Writer (BRISC / NoC1): `store_block` — consecutive output pages, one flush per block, one barrier per kernel.
- No compute kernel (bits never pass the unpacker / packer). `kernels/aten_cat_compute.cpp` is a documented
  placeholder that is not dispatched.
- Beyond the Phase 0 rectangle (built, NOT in SUPPORTED — evidence for refinements, in
  `tests/.../aten_cat/test_aten_cat_debug.py`, all bit-exact with zero padding under `--dev`): the h / w host mapping
  (R1), N inputs (R4's table), and `mask_padding_block` (R2): NoC zeros from MEM_ZEROS for whole face rows,
  `fill_l1_range` for partial face rows, checked at rows < / = / > 16 and cols < / = / > 16, rank 1, the decode
  rotary halves (1 valid row).

**Gate**: acceptance test 11/11 (`--dev` and non-dev); golden suite 5 passed (unet_skip, bool_mask_stack,
fp8_expert_stack, special_values[bfloat16-outer], invalid_call_raises_value_error), 38 xfailed (strict), 0 XPASS.

**Perf** (Blackhole p150b, 11×10 grid, device kernel duration, one fresh run per variant; `ttnn.clone` of the same
output in the same run as the reference). Floor = whole-tile bytes read + written at 446–512 GB/s.

| Shape | Tiles | aten_cat | clone (same run) | Floor | Gap to floor |
|-------|-------|----------|------------------|-------|--------------|
| unet_skip (2,640,32,32)+(2,320,32,32), dim 1 | 1920 | 19.2–19.7 us (≈ 400–410 GB/s) | 20.0–20.5 us | 15.4–17.6 us | 1.09–1.28× |
| fp8_expert_stack (1,256,512)×2, dim 0 | 256 | 2.89–2.98 us | 3.27–3.56 us | 2.05–2.35 us | 1.23–1.45× |
| bool_mask_stack (1,128,128)×2, dim 0 | 32 | 1.28–1.30 us | 1.14–1.16 us | 0.26–0.29 us | launch / latency bound |
| rotary_q (R1 perf shape, validate bypassed) | 256 | 2.80 us | — | 2.05–2.35 us | target ≤ 3.05 us: met |
| kv_append_chunk (R1 perf shape, validate bypassed) | 1152 | 11.5–12.0 us | — | 9.22–10.58 us | target ≤ 13.15 us: met (stretch 12.2) |

Knob sweep (perf lamps "Overlap" and "Grid synchronization"; `test_aten_cat_knob_sweep.py`), kernel ns:
- `BLOCK_TILES ∈ {4, 8, 16}` at depth 2 and `(4, depth 3)`: every shape within ±4 % of the default; no setting wins
  on all shapes (B4 −4 % on kv_append_chunk, +7 % on rotary_q). Default 8 kept.
- `MIN_TILES_PER_CORE ∈ {1, 2, 4, 8}`: 1 is best or tied on every shape over 32 tiles (fp8 / rotary_q: 4 and 8 are
  10–26 % slower); on the 32-tile bool mask fewer cores lower the FW duration (2.20 → 1.87 us) but raise the
  kernel duration (1.29 → 1.44 us). Default 1 kept; the trace-time-per-call side of this lamp is unmeasured.
- unet_skip is flat across every knob (DRAM-bound at ≈ 400 GB/s); its per-core durations span 5.2–19.4 us under an
  equal tile split, i.e. the slowest cores hold the wall while the aggregate is near the DRAM rate. Remaining lamps
  for later perf rounds: read pipelining across barriers (trids), bank stagger, core placement.

## Phase 0 — Core Implementation: verification (ttnn-verifier)
- **Date**: 2026-12-04
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). The verifier reviewed the code against `op_design.md`, the prompt's Rules and the L1 ledger, then ran the acceptance tests, the golden suite and the verifier CLI. It measured precision and perf baselines and wrote `op_requirements.md`.
- **SUPPORTED at Phase 0 (after verification)**: dtype=[bfloat16, float32, int32], layout=[TILE], cat_dim=[outer, h, w], n_inputs=[two, many, one], dim_alignment=[tile_aligned], alignment=[tile_aligned, non_aligned]; EXCLUSIONS=[]
- **Accuracy achieved**: bit-exact. PCC=1.0, max_abs_err=0, rms_err=0, max ULP=0, got/true ratio ≡ 1.0. Measured on 4 shapes × 3 dtypes via `test_aten_cat_precision_baseline.py`. Special values (NaN payloads, ±inf, -0.0, subnormals) are covered bitwise by the golden `check_exact`.
- **Golden suite at Phase 0**: 23 / 43 pass (23 supported_pass, 19 xfail_expected, all `dim_alignment = non_aligned`, 0 supported_fail / xpass_drift / xfail_wrong_mode, per `verifier_report.json`). The remaining item, `test_invalid_call_raises_value_error`, fails only under the eval runner's L1 capture (`peak_total=0`: a contract test that dispatches nothing). It is a harness artifact and passes under `run_safe_pytest.sh`.
- **Issues encountered**:
  - Drift fix: SUPPORTED under-claimed seven axis values that Phase 0's `tile_runs` kernels already served bit-exact: float32, int32, h, w, many, one, and alignment non_aligned. A validate-widened probe passed 54/54 golden cells × dtypes. All seven were promoted without a kernel change (golden 4 → 23 supported_pass).
  - Coverage gap: no test masked a tile in a core's 2nd+ block (the CB write pointer past its first lap). Added two multi-block masked cases; both pass bit-exact under `--dev`.
  - Ledger: `cb_staging_tiles` is marked planned / not allocated. The capacity-vs-live-set reason for `cb_output_tiles` on small assignments is recorded (a shape-independent CB size is required by the program-cache contract).
  - `op_design.md` got a status note mapping the design's R-numbers to the queue.
- **Perf baseline** (device kernel ns, public entry point, 110 cores):

  | Shape | Time (µs) | Gate / reference |
  |-------|-----------|------------------|
  | rotary_q | 2.93–3.13 | gate ≤ 3.05: median only |
  | rotary_k | 1.78–1.86 | stock 2.28 |
  | kv_append_chunk | 11.44–11.82 | gate ≤ 13.15, stretch 12.2 met |
  | kv_first_update | 1.87–1.98 | clone 2.15 |
  | unet_skip | 19.0–20.2 | clone 20.3 |
- **Tests added**: `test_aten_cat_precision_baseline.py` (12 items). Two multi-block masked cases in `test_aten_cat_debug.py`. `test_aten_cat_perf.py` now covers the prompt's prefill perf shapes through the public entry point, 5 calls each. (Pre-existing: `test_aten_cat.py`, `test_aten_cat_debug.py`, `test_aten_cat_knob_sweep.py`, `test_aten_cat_perf.py`.)
- **Queue**:
  1. Refinement 1 — `assemble` along h, 11 cells.
  2. Refinement 2 — `assemble` along w, 8 cells.
  3. Refinement 3 — perf: decode KV append, gate ≤ 2.5 µs.
  4. Refinement 4 — perf: whole-tile prefill cats.

## Refinement 1 — Regime `assemble` along h: inputs that start or end mid-tile along the second-last dim
- Date: 2026-12-04
- What was done:
  - **Op file**: `SUPPORTED["dim_alignment"]` is now `[tile_aligned, non_aligned]`, and `EXCLUSIONS = [{"cat_dim": "w", "dim_alignment": "non_aligned"}]`. Refinement 2 deletes that entry.
  - **Program variant**: `assemble` is selected on host from the tags (`dim_alignment == non_aligned` → reader CT `regime = 1`), never by a runtime branch per tile.
  - **Reused**: the reader file and its block loop (nominal `block_tiles` reserve / push), `MaskWalker`, `zero_tile_padding`, `mask_padding_block`, the writer, `cb_output_tiles`, the output-page split and the `tile_runs` program. The `tile_runs` path is the same code behind `if constexpr (regime == 0)`; only its CT list gained `[regime, cb_staging_tiles, staging_tiles]` ahead of the accessor args.
  - **Added, in the reader** (`assemble_h`), per block:
    - `gather_sources_block`: for each output tile, the base contribution (`off_k % 32 == 0`) is read as a whole tile into its output slot. Every other contribution's source tiles (≤ 2) are read into `cb_staging_tiles`, with a packed copy record per staged tile. All of a block's DRAM reads share one barrier; the staging region is flushed only when full.
    - `shift_block`: face-row L1→L1 NoC self-reads (`dataflow_kernel_lib::local_addr`), 2 per segment (left and right face), with one copy barrier.
    - `mask_padding_block` (always on): zeroes the output's end along dim and the padding across it, after the copy barrier.
  - **Added, on the host**: `_assemble_geometry` / `_assemble_start`.
    - Common RT: `[n, Ht, Wt, valid_rows_last, valid_cols_last, out_along_tiles, inner, total_along, (addr_k, along_k, off_k) × N]`.
    - Fixed-length per-core record: `[tiles, g0, k0, t0, ht0, wt0, j0]`.
    - RT budget asserted against 341 words: N = 64 uses 207.
  - **Added, CB**: `cb_staging_tiles`, `STAGING_SOURCES_PER_TILE × BLOCK_TILES` pages, derived in the descriptor from the knobs (64 KiB bf16 / 128 KiB 4-byte total footprint, as the ledger planned).
  - **Conformance bar met** on the perf-target path: one `cb_reserve_back(block_tiles)` per block, every source read of a block under one barrier, one local-copy barrier and one zero barrier per block, and the full grid over output pages (kv_append_decode: 64 tiles on 64 cores).
- Accuracy achieved: bit-exact. Every element carries torch.cat's bits and the output padding is zero (golden `check_exact`, poisoned input padding, dirty output DRAM). Shapes: kv_append_decode × {bf16, f32, i32}, kv_append_15, phi2_kv_decode, paged_kv_64 (64 inputs), h_seam, h_partial_across, prefill_15, special values bf16 / f32. Unit cases: a contribution straddling two source tiles, a tile row with no base, 4 blocks per core, mid-block staging flushes (40 one-row inputs), int32 at 80 columns. PCC = 1.0 and relative RMS = 0 by construction.
- Golden test progress: all 11 target cells pass. Targeted slice: 22 passed and 2 xfailed (the w non_aligned cells, through the new EXCLUSIONS entry). It covers the 11 cells plus the tile_runs representatives unet_skip and rotary_q × 3 dtypes, kv_append_chunk, rotary_q_decode, rotary_q_15, kv_first_update and outer_partial. Expected full suite: 34 supported_pass and 8 xfail_expected (Refinement 2's w cells), plus the known `test_invalid_call_raises_value_error` L1-capture harness artifact. Unit dir: 50 / 50 pass (plain mode); the new assemble file also passes under `--dev`.
- Perf (device kernel ns, p150b, one fresh run, 5 dispatches each):

  | Shape | Regime | Time (µs) | Reference |
  |-------|--------|-----------|-----------|
  | rotary_q | tile_runs | 2.87–2.95 | baseline 2.93–3.13: no regression |
  | kv_append_chunk | tile_runs | 11.48–11.81 | baseline 11.44–11.82: no regression |
  | kv_append_decode | assemble h, 64 cores | 2.09–2.22 | clone 1.49; already under Refinement 3's ≤ 2.5 µs gate (Refinement 3 measures its own baseline) |
  | phi2_kv_decode | assemble h | 3.51–3.78 | clone 3.11 |
  | paged_kv_64 | assemble h, 64 inputs | 14.7–14.9 | clone 11.3 |

  Findings for Refinement 3 (not done here):
  - The copy barrier and zero barrier could be shared when the block has no across-dim column zeros, because row zeros never overlap copied bytes (op_design.md "Mask/copy ordering").
  - The design's direct sub-tile read / masked-tile read lamps remain open.
- Issues encountered:
  - This checkout's `scripts/run_safe_pytest.sh --profile` rejects `--no-py-zones`, because the flag is forwarded to pytest.
  - Under the Tracy wrapper a `-k "a or b"` expression is split on spaces. Profile with explicit node IDs instead.
  - The chip-mapping helper intermittently failed reading sysfs `tt_serial` (ENODATA). Retrying cleared it. This is an environment issue, not the op.
- Tests added:
  - `tests/ttnn/unit_tests/operations/aten_cat/test_aten_cat_assemble.py`:
    - 10 assemble h cases through the golden checker;
    - `test_decode_step_reuses_program`: `[(1,8,46,128),(1,8,1,128)]` then `[(1,8,47,128),(1,8,1,128)]` along −2 adds no program-cache entry and reads the second call's tensors.
  - `test_aten_cat_perf.py` gained the assemble perf shapes kv_append_decode, phi2_kv_decode and paged_kv_64.

## Refinement 2 — Regime `assemble` along w: inputs that start or end mid-tile along the last dim
- Date: 2026-12-04
- What was done:
  - **Op file**: `EXCLUSIONS = []` (the `{"cat_dim": "w", "dim_alignment": "non_aligned"}` entry is deleted). SUPPORTED is unchanged and now equals TARGET.
  - **Program variant**: `assemble` along w is reader CT `regime = 2` (`REGIME_ASSEMBLE_W`), selected on host from the tags (`dim_alignment == non_aligned` and `cat_dim == w`), never by a runtime branch per tile. Sizes along dim, offsets and the shift stay RT.
  - **Reused** from Refinement 1, unchanged:
    - `gather_sources_block` (base contribution into the slot when `off_k % 32 == 0`, other source tiles into `cb_staging_tiles`, one read barrier per block, flush when full);
    - `AssembleWalker`, `mask_padding_block`, `cb_staging_tiles`, `cb_output_tiles`, the writer and the output-page split;
    - the common-RT table `(addr_k, along_k, off_k) × N` and the fixed-length per-core record.
  - **Generalized**: `_assemble_geometry` now covers w (group = one tile row `matrix·Ht + ht`, `inner = 1`, `out_along_tiles = Wt`; a rank-1 `(W,)` is viewed as `(1, W)`). The per-core mask coordinate `(ht0, wt0)` uses the generic page formula (the same values along h).
  - **Bug fixed** in the shared host code: common RT `total_along` was `out_h`, which is correct only along h. It is now `sum(along)`.
  - **Added, in the reader**:
    - The staging record is now a 5-byte `StagedCopy` struct (`dst_tile, src_pos, dst_pos, count, rows`) instead of a packed `uint32`. Along w it carries the output tile's valid rows, taken from a copy of the mask walker.
    - `copy_tile_cols` splits each contribution's column range at the 16-column face boundary on both sides (≤ 3 segments). A whole-face-row segment is one NoC self-read per face half; a 16 B-congruent segment is one NoC self-read per row; any other segment is a RISC element copy at `elem_bytes` (2 / 4 B).
    - `shift_block<along_w>` issues every NoC segment, then the copy barrier, then the RISC pass. A NoC copy and a RISC store therefore never write the same 16 B word in flight.
    - Copies write only valid positions (valid rows × the contribution's columns). The mask (after the copy barrier) zeroes the rest, as op_design.md "Mask/copy ordering" requires.
- Accuracy achieved: bit-exact. Every element carries torch.cat's bits, and the output padding is zero (golden `check_exact` with poisoned input padding and a dirty output DRAM). PCC = 1.0 and relative RMS = 0 by construction. Shapes:
  - golden: phi2_rotate_half, gptj_rotary_stack (rank 5, size-1 inputs), input_ids (int32), special values w_non_aligned in bf16 / int32, w_seam, w_three_partial, rank1;
  - unit: 10 w cases (below).
- Golden test progress:
  - All 8 target cells pass, under `--dev` (watcher on, per the verifier note) and in plain mode.
  - Targeted slices: 16 / 16 (the 8 cells plus the h representatives kv_append_decode × 3 dtypes, kv_append_15, paged_kv_64, h special values, rotary_q_15) and 16 / 16 (the 8 cells plus rotary_q × 3 dtypes, rotary_q_decode, rotary_q_15, unet_skip).
  - Expected full suite: 42 / 42 supported_pass, 0 xfail, plus the known `test_invalid_call_raises_value_error` L1-capture harness artifact.
  - Unit dir (test_aten_cat, _debug, _assemble, _precision_baseline): 60 / 60 in plain mode; `test_aten_cat_assemble.py` 21 / 21 under `--dev`.
- Perf (device kernel ns, p150b, one fresh run, 5 dispatches each):

  | Shape | Regime | Time (µs) | Reference |
  |-------|--------|-----------|-----------|
  | rotary_q | tile_runs | 2.92–3.04 | Refinement 1: 2.87–2.95; verification baseline 2.93–3.13. Within noise (tile_runs code unchanged). |
  | kv_append_chunk | tile_runs | 11.48–11.79 | Refinement 1: 11.48–11.81 |
  | kv_append_decode | assemble h | 2.12–2.23 | Refinement 1: 2.09–2.22 |
  | phi2_kv_decode | assemble h | 3.51–3.64 | Refinement 1: 3.51–3.78 |
  | phi2_rotate_half | assemble w, NoC face copies | 2.80–2.94 | clone 2.12; it reads 2× the output's tiles (the minimum) |
  | gptj_rotary_stack | assemble w, RISC copies | 9.32–9.45 | clone 3.29 |

  Finding for Refinement 3 (measured, not acted on here): gptj_rotary_stack is bound by RISC stores in the reader. Ablation:

  | Variant | Time (µs) |
  |---------|-----------|
  | full kernel | 9.4 |
  | RISC copies stubbed | 7.85 |
  | RISC copies and `mask_padding_block` stubbed | 4.5 |

  So about 3.4 µs is the existing mask zeroing columns 2–15 of 32 rows by `fill_l1_range` per tile, and about 1.5 µs is the new one-column RISC copies. Removing per-row offset math from the RISC loop was flat (9.35 µs): L1 access latency dominates, not the loop.

  What would move it: the "Assembly placement" lamp (move the shift and mask to the idle writer), or zeroing the 16 B-aligned part of each partial face row over the NoC. Neither is on this refinement's gate; gptj is a regression shape, not a perf target.
- Issues encountered:
  - The first w run produced garbage in every output tile past column 32. Probe `probes/probe_001.py` (column-encoded input) showed those slots were never written. The cause was the host passing `total_along = out_h` (an h-only value) in common RT. Fixed as `sum(along)`; the h path is unaffected because out_h == sum(along) there.
  - Under the 2-minute tool timeout a long golden slice was cut off once and re-run. This is an environment issue, not the op.
- Tests added:
  - `test_aten_cat_assemble.py::test_assemble_w`, 10 cases, one per mechanism:
    - rotate_half_16: whole-face NoC copies;
    - congruent_bf16 / congruent_i32: per-row 16 B NoC copies;
    - stack_pairs: 1-column RISC copies;
    - mixed_noc_risc: NoC and RISC segments in one tile, plus a straddle;
    - three_partial_f32;
    - append_one_i32;
    - rank1_i32;
    - flush_w: 40 one-column inputs force mid-block staging flushes;
    - multi_block_w: 2 blocks per core.
  - `test_aten_cat_perf.py` gained the assemble w perf shapes phi2_rotate_half and gptj_rotary_stack.
  - Debug probe `probes/probe_001.py`: the column-position probe that located the `total_along` bug.

## Refinement 3 — Speed up the decode KV append
- Date: 2026-12-04
- What was done (perf refinement, no SUPPORTED change; the op file is untouched):
  - **Direct sub-tile + masked-tile reads** (perf lamps "Direct sub-tile reads", "Masked-tile reads"), `assemble` h:
    - Every contribution whose row shift keeps source and slot congruent mod 64 B is read straight from DRAM into its rows of the output slot (`rows_congruent` / `read_tile_rows`). This covers every shift for 4-byte dtypes, even shifts for bf16, and the shift-0 base.
    - Only valid face rows are read, and faces 1 / 3 only when they hold valid columns.
    - Non-congruent contributions (odd bf16 shifts) still stage, but read only their rows.
    - The decode KV append's new-token row now lands with no staging round trip. A block has one read barrier (plus a copy barrier only when it stages).
  - **Assembly placement** (two host knobs, both on):
    - `ASSEMBLE_ZEROS_ON_WRITER`: the writer issues the whole-face-row padding zeros of the front block's slots while the reader reads. The bytes are disjoint, and the zeros are retired after its `cb_wait_front`.
    - `ASSEMBLE_SPLIT_READS`: the writer also reads each output tile's odd-numbered direct contributions, splitting the read issue over both RISCs (catalog `split_reader`). It applies only when every core holds one block. On streaming cores the writer is busy writing, and paged_kv_64 measured +3.6 % with it.
    - The CB's pointers stay single-producer / single-consumer; the writer writes bytes, never pointers.
  - **No per-core runtime args**: each core derives its output-page range, mask coordinate and walker state from its logical index plus common args (`core_assignment`, `from_start`). The writer's common args are `[out_addr] + reader's`.
    - This applies to every regime.
    - Measured reason: an empty two-kernel program on 64 cores traces at 4.66 µs/call with 8 per-core args per kernel, and 2.52 µs with none.
  - **Grid synchronization**: `MIN_TILES_PER_CORE` is now a per-variant dict, measured and kept at 1 for every variant.
  - **Reused**:
    - unchanged: `cb_output_tiles`, `cb_staging_tiles`, `shift_block`, the w path's copy logic, `mask_padding_block`, `store_block` and the output-page split;
    - the reader's contribution loop became `AssembleWalker::for_each_segment`, shared by both kernels.
  - **Added**:
    - `kernels/aten_cat_common.hpp`, shared by the reader and writer: arg layout, MaskWalker, zero helpers, AssembleWalker + visitor, direct-read helpers, core derivation;
    - the writer's `split_reads_block` and `zero_padding_block`;
    - the reader's `mask_partial_cols_block`.
- Accuracy achieved: bit-exact. PCC = 1.0 and relative RMS = 0 (golden `check_exact` with poisoned input padding and dirty output). Shapes: all 21 assemble unit cases (h and w), the decode-step cache test, and the golden slice (33 cells: every non_aligned cell, special values, padding-never-leaks, single input, unet_skip, kv_append_chunk, fused_qkv, hidden_states). The assemble / core / debug files also pass under `--dev` (watcher NoC sanitizer: 48 / 48).
- Golden test progress: targeted slice 33 / 33. Unit directory 135 / 135. Expected full suite unchanged at 42 / 42 supported_pass, plus the known `test_invalid_call_raises_value_error` L1-capture harness artifact.
- Perf (device kernel ns, p150b, median of 5 dispatches):

  | Shape | Path | Before (Refinement 2) | After | Change |
  |-------|------|-----------------------|-------|--------|
  | **kv_append_decode** bf16 (target) | assemble h, 64 cores | 2116 (2108–2193) | **1743** (1733–1764) | −17.6 %; gate ≤ 2.5 µs |
  | kv_append_decode, next step (47 + 1, odd shift) | assemble h, staged | 2120 | 1929 | −9 % |
  | kv_append_decode float32 | assemble h | 2685 | 2250 | −16 % |
  | kv_append_decode, L1 output | assemble h | 2120 | 1734 | −18 % |
  | phi2_kv_decode | assemble h | 3681 | 2750 | −25 % |
  | paged_kv_64 | assemble h, 64 inputs | 14756 | 11573 | −22 % |
  | phi2_rotate_half | assemble w | A/B 2839 (n = 15) | 2870 (n = 15) | +1.1 % (noise) |
  | rotary_q_15 | tile_runs, mask on | A/B 1799 (n = 15) | 1819 (n = 15) | +1.1 % (noise) |
  | rotary_q | tile_runs w | A/B 2987 / 3006 | 3013 / 3057 | +1.3 % (noise; ±5 % run-to-run) |
  | kv_append_chunk | tile_runs h | 11744 | 11796 | noise |
  | unet_skip | tile_runs outer | 19313 | 19183 | noise |

  Trace time per call (`tt-probe`, 56 calls per trace for the decode shapes, 20 replays):

  | Shape | Before | After | Clone |
  |-------|--------|-------|-------|
  | kv_append_decode | 4.70 µs | 2.54 µs | 4.49 µs |
  | kv_append_decode, odd step | 4.71 µs | 2.53 µs | 4.49 µs |
  | phi2_kv_decode | — | 3.14 µs | 5.29 µs |
  | rotary_q | — | 3.76 µs | 5.83 µs |
  | kv_append_chunk | — | 12.59 µs | 17.58 µs |

  Lever sweep (`test_knob_sweep_assemble`, kv_append_decode medians):

  | Setting | Device time |
  |---------|-------------|
  | zeros on writer + split reads | 1730 |
  | zeros on writer only | 1775 |
  | zeros on reader + split reads | 1833 |
  | zeros on reader only | 1858 |
  | MIN_TILES_PER_CORE 2 | 2166 |
  | MIN_TILES_PER_CORE 4 | 2976 |

  Before the per-core args were removed, fewer cores lowered trace time (32 cores 3.62 µs, 16 cores 3.38 µs). That was dispatch cost; with no per-core args 64 cores are best on both metrics.

  Breakdown (device zones, decode):
  - Before: an assembled tile's reader was issue-bound. Each NoC issue costs ~50–60 cycles and each contribution's walker / accessor work ~130 cycles, so the reader spent ~700 ns issuing 4 reads + 4 zeros, against ~280 ns for a whole-tile core.
  - Now: the reader issues ≤ 1 contribution. The wall is launch skew (~450–500 ns, shared with clone) + one DRAM round trip (~700–800 ns) + the writer's store and barrier (~350 ns).
- Issues encountered:
  - `--profile` intermittently fails because the Tracy capture tool exits with code 3. It is capture-side (the tests pass), and re-running clears it.
  - One run printed another chip's CSV path; the data was discarded and the run repeated.
  - The `test_aten_cat_perf` parametrization ids now come from the case names, because the conftest's plugin otherwise renders them as `name=...`.
  - The visitor's lambda had to be `always_inline`: at `-O2` it stayed out of line and cost the w path ~3 %.
  - Remaining finding, not a follow-up: the odd decode step (bf16 shift not 64 B-congruent) still stages its row and copies it over the NoC. A RISC copy of its two 32 B face rows is the next lever for it.
- Tests added:
  - `test_aten_cat_perf.py`: guard-set cases `kv_append_decode_odd`, `rotary_q_15`, `kv_append_decode_f32`, `kv_append_decode_l1`, with dtype / `memory_config` variants;
  - `test_aten_cat_knob_sweep.py::test_knob_sweep_assemble`: 24 items covering MIN_TILES_PER_CORE × zeros placement × split reads on 4 assemble h shapes, all bit-exact; the tile_runs sweep now patches the per-variant dict;
  - helper scripts `perf_summary.py`, `perf_cores.py` (per-core / per-zone timing from the device log) and `sweep_summary.py`;
  - trace-time and dispatch probes `probes/probe_003..007.py` (probe_006: empty-program dispatch cost vs per-core args).

## Refinement 4 — Speed up the whole-tile prefill cats (1–3 tiles per core)
- Date: 2026-12-04
- What was done (perf refinement, no SUPPORTED change; the op file is untouched; regime `tile_runs` only):
  - **Bank-affine split** (perf lamp "Core placement", host knob `AFFINE_SPLIT`, on):
    - With a DRAM-interleaved output on a device with two DRAM columns, the output pages are split by the DRAM column that holds them (page p is in bank p mod banks).
    - Each column's pages go to the logical worker columns just east of it, taken from `device.get_optimal_dram_bank_to_logical_worker_assignment` (on this p150b: banks 0–3 → columns 0–5, banks 4–7 → columns 6–10).
    - Every NoC1 write then goes a few hops west instead of wrapping around the row to the far column.
    - It is chosen on host only when every input page sits in its output page's bank: every run length a multiple of the bank count, or one group with bank-multiple prefixes. Copies, h cats of 8-tile-multiple runs and most outer stacks qualify; reads then stay local too.
    - It is a CT variant (reader / writer `bank_split`). The classes and per-class `(base, extra)` are common args, still with no per-core args.
    - The core set is per-class rows: the full grid when every class has ≥ one tile per core.
  - **Trid pipeline** (perf lamps "Overlap" + "Read pipelining across barriers", host knobs `HANDSHAKE_TILES` / `READ_AHEAD`, parked empty):
    - Each sub-block's reads carry their own transaction id, and up to `READ_AHEAD` sub-blocks are in flight across block boundaries.
    - Each sub-block is pushed when its id retires. The CB is reserved ahead with the in-flight pages, retiring the oldest when not reservable, so there is no deadlock for any depth.
    - The writer drains at the same granularity.
    - At the default (`BLOCK_TILES`, 1) the reader compiles Refinement 3's one-barrier-per-block loop (`tile_runs_blocks`).
  - **Per-page write NoC** (host knob `WRITE_NOCS_BY_BANK`, parked off): the writer writes far-column pages on NoC0 (east) and near ones on NoC1, with both kernels in dynamic NoC mode.
  - **Reused**:
    - `cb_output_tiles` (same capacity), the writer's `store_block` (now takes the core's page walker), `mask_padding_block` (now takes a gap provider so the mask walker skips the other class's pages; slots addressed through `CoreLocalMem`), `RunWalker` (+ `step`), and the assemble paths unchanged.
  - **Added**:
    - `OutPages<split, track>` and `out_pages()` in `aten_cat_common.hpp`, plus the bank-class common args;
    - the host's `_bank_classes` / `_affine_split`;
    - the reader's `tile_runs_blocks` / `tile_runs_pipeline`.
- Accuracy achieved: bit-exact, PCC = 1.0, relative RMS = 0. Golden `check_exact` with distinct input-padding fills and a dirty output DRAM, under every knob setting (`test_aten_cat_placement.py`, 40 cells), also under `--dev` with the watcher's NoC sanitizer (43 / 43). Shapes:
  - copy, h cat (runs 32 + 16), masked outer stack, a 9-page masked copy (not a bank multiple), a 2048-tile copy (3 blocks per core, CB ring wraps), float32, int32, rotary_q (control).
- Golden test progress: targeted slice 36 / 36 (every tile_runs cell, assemble h / w representatives, special values, padding-never-leaks, single input). Unit directory 226 / 226. The full suite is expected unchanged at 42 / 42 supported_pass, plus the known `test_invalid_call_raises_value_error` L1-capture harness artifact.
- Perf (device kernel ns, p150b, 110 cores). Same-session A/B against Refinement 3's code: a temporary copy of commit 62f1e36416b's kernels and descriptor, alternated per item, 2 rounds × 5 dispatches.

  Targets:

  | Shape | Bank-affine split | Refinement 3 | Now | Change |
  |-------|-------------------|--------------|-----|--------|
  | rotary_q | no (2-page runs) | 3078 | 3025 | −1.7 % (noise; re-runs −0.7 %, +0.8 %) |
  | rotary_k | no | 1860 | 1858 | −0.1 % |
  | kv_first_update | yes | 1944 | 1796 | **−7.6 %** |
  | kv_append_chunk | yes | 11730 | 10939 | **−6.7 %** |

  Rest of the guard set:

  | Shape | Bank-affine split | Refinement 3 | Now | Change |
  |-------|-------------------|--------------|-----|--------|
  | unet_skip | yes | 19262 | 18144 | **−5.8 %** |
  | fp8_expert_stack | yes | 2970 | 2918 | −1.8 % (order-reversed −3.0 %) |
  | rotary_q_15 (mask on) | no | 1815 | 1810 | noise |
  | rotary_q float32 | no | 5630 | 5816 | +3.3 %; re-run +2.9 %, order-reversed +1.3 % (same reader loop: noise) |
  | rotary_q, L1 output | no (L1) | 2367 | 2362 | noise |
  | kv_append_decode | assemble h | 1763 | 1770 | noise |
  | kv_append_decode, odd step | assemble h | 1958 | 1948 | noise |
  | kv_append_decode float32 / L1 | assemble h | 2244 / 1744 | 2266 / 1738 | noise (re-run 2217 → 2210) |
  | phi2_kv_decode | assemble h | 2740 | 2836 | +3.5 %, re-run +1.4 % (noise) |
  | paged_kv_64 | assemble h | 11835 | 11712 | −1.0 % |
  | phi2_rotate_half | assemble w | 2914 | 2888 | −0.9 % |

  Trace time per call (`probes/probe_009.py`, `probe_011.py`; 20 calls per trace × 20 replays, through the entry point, same session):

  | Shape | Refinement 3 | Now | MIN_TILES_PER_CORE 1 / 2 / 4 | Clone |
  |-------|--------------|-----|------------------------------|-------|
  | rotary_q | 3.50 µs | 3.50 µs | 3.50 / 3.49 / 4.05 | 5.41 µs |
  | rotary_k | — | 2.42 µs | 2.42 / 2.69 / 2.76 | 5.35 µs |
  | kv_first_update | 2.90 µs | 2.90 µs | 2.90 / 5.30 / 5.09 | 5.44 µs |
  | kv_append_chunk | 11.51 µs | 11.51 µs | 11.52 / 11.51 / 11.53 | 13.39 µs |

  - **Bottleneck classification** (rotary_q, ablation; reads or writes stubbed with their syncs kept):

    | Variant | Time (ns) |
    |---------|-----------|
    | full | 3026 |
    | writes only | 2604 |
    | reads only | 2067 |
    | sync only | 832 |

    The other two shapes show the same pattern:

    | Shape | full | writes only | reads only | sync only |
    |-------|------|-------------|------------|-----------|
    | kv_append_chunk | 11780 | 8441 | 6588 | 976 |
    | kv_first_update | 1978 | 1590 | 1461 | 738 |

    - Both halves are DRAM / NoC transfers, nearly serialized across the grid; the writes cost more.
    - Per core (rotary_q), launch skew is 0–450 ns by column, reads complete at 0.7–2.5 µs, and the write tail is 0.3–1.6 µs. The 3-tile cores in the top rows hold the wall.
    - Perf-only experiment (each transfer redirected to a bank in the core's own DRAM column):
      - writes only: rotary_q 2626 → 1920, kv_first_update 1618 → 1280, kv_append_chunk 8575 → 6122 (−21 to −29 %);
      - reads only: flat (2064 → 2086).
    - So the cost is NoC1 writes wrapping to the far column. That is what the bank-affine split removes where it can.
  - **Levers measured and not kept on:**
    - **Bank-affine split forced onto rotary_q** (not bank-aligned): +13 %. Each class then reads a fixed subset of banks, read completion rises from max 2319 to 3125 ns, and the write tail falls (p50 685 → 475 ns). Hence the alignment gate.
    - **Trid pipeline**, (1, 8) vs (`BLOCK_TILES`, 1) with the split on, same session:

      | Shape | Change |
      |-------|--------|
      | rotary_q | +1.4 % |
      | rotary_k | +1.1 % |
      | kv_first_update | −0.7 % |
      | kv_append_chunk | +1.5 % |
      | unet_skip | +8.5 % |
      | rotary_q_15 | +3.5 % |

      (1, 3) is similar. A core's 1–3 reads land together, so there is little to overlap, and the per-tile handshake doubles the sync floor on kv_append_chunk (976 → 1903 ns). Running the pipeline at the trivial setting instead of Refinement 3's loop also cost +0.5 to +3.3 %, which is why the default compiles the original loop.
    - **Per-page write NoC**: rotary_q +15 %, rotary_k +7 %, kv_first_update +3.4 %, kv_append_chunk +4.7 %. NoC0 writes share links with the read responses.
    - **Extra tiles on the last (bottom-row) cores** instead of the first: rotary_q −1.5 %, rotary_k +2.9 %. A temporary hardcoded experiment, not kept.
    - **`MIN_TILES_PER_CORE` 2 / 4:** no trace or device win (table above); stays 1.
    - **Bank stagger:** not built. Its premise (core starts ≡ 0 mod 8, so the grid walks the banks in lockstep) is false on every measured shape: starts are 2c + min(c, 36), 10c + min(c, 52), and class starts 9 / 11 apart.
- Issues encountered:
  - Run-to-run drift between sessions is ±4 % (the stock clone moved +4 % between two runs), so every comparison is a same-session interleaved A/B (rounds over all variants).
  - Tracy's capture tool exited with code 3 once (capture-side); re-running cleared it.
  - A trace A/B that allocated the output inside the traced `generic_op` call was erratic (5.8 / 24 µs for one program, `probes/probe_010.py`). Swapping the descriptor behind the public entry point (`probe_011.py`) is stable to ±0.3 %.
  - A `static_assert` in an `if constexpr` branch of the (non-template) `kernel_main` is still evaluated; it was moved to the top level.
- Tests added:
  - `test_aten_cat_placement.py`:
    - `test_tile_runs_levers`: 8 cases × 5 knob settings, golden checker;
    - `test_affine_split_selection`: the CT `bank_split` follows the host's alignment rule, and is off for an L1 output.
  - `test_aten_cat_knob_sweep.py::test_knob_sweep_overlap`: interleaved A/B rounds over (handshake, read-ahead, min tiles, write NoCs, split) on the four target shapes; `sweep_summary.py ... overlap` pools the rounds.
  - Probes `probe_008.py` (the DRAM bank → worker column map), `probe_009.py` (trace time vs `MIN_TILES_PER_CORE`), `probe_010.py` / `probe_011.py` (trace A/B; `probe_011` needs the temporary Refinement 3 copy, see its header).

## Perf 1
- Date: 2026-12-04. Perf tournament round 1 (perf-coordinator + 4 perf-part-optimizer subagents). No SUPPORTED change.
- Commits: a53592fd082 (stage zones + ablation hooks), 6798defe455 (graduations 1 + 2), 8fff91e0474 (graduation 3).
- Machine: p150b Blackhole, 110 cores, 1350 MHz. Times are DEVICE KERNEL DURATION in ns: the median of 5 dispatches in
  one fresh-cache `--profile` run, with the permanent stage zones compiled in for both arms. The same-run
  `ttnn.clone` of the output is the empirical DM reference.
- Scope: only cells over 32 tiles were measured (the size of the largest input or output). Smaller cells only have to
  pass golden. No LOOSE_CASE carries an `attention:` perf flag, so the targets were chosen by measured headroom.

### Instrumentation (permanent)
- `ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp` was missing on this branch and was restored from a0eb0c5ea51.
- `MaybeDeviceZoneScope` zones are placed per block, never per tile, to stay inside the profiler's 250-marker budget:
  - reader: `reader_reserve`, `reader_read_issue`, `reader_read_barrier`, `reader_shift_noc`, `reader_mask`;
  - writer: `writer_assist_issue`, `writer_wait`, `writer_assist_barrier`, `writer_write_issue`, `writer_flush`,
    `writer_final_barrier`;
  - assemble_w, on both RISCs: `w_read_issue`, `w_read_barrier`, `w_shift_noc`, `w_shift_risc`;
  - the parked trid pipeline: one `reader_pipeline` zone.
- Ablation hook `ATEN_CAT_ABLATE`: an environment variable that becomes a kernel define, set on perf runs only. Its bits
  stub the mask, the RISC copies, the NoC copies, the DRAM reads or the writes. Every loop, walker, CB handshake and
  barrier still runs.
- `tests/.../aten_cat/perf_zones.py` reports per-stage occupancy (p50 / max across cores) and the critical core's
  timeline from a report dir.

### Measured breakdown (before; cumulative ablation, ns)

| step | gptj_rotary_stack | phi2_rotate_half | rotary_q_15 | paged_kv_64 | kv_append_decode_odd |
|---|---|---|---|---|---|
| full | 9766 | 3223 | 2006 | 12194 | 2277 |
| − mask | 5989 | 3187 | 1712 | 12161 | 2223 |
| − RISC copies | 4680 | 3036 | 1727 | 12235 | 2205 |
| − NoC copies | 4896 | 2799 | 1687 | 12136 | 2139 |
| − DRAM reads | 3208 | 2070 | 1316 | 9484 | 1579 |
| sync-only (everything stubbed) | 1557 | 1357 | 946 | 3479 | 1346 |
| clone | 3341 | 2150 | 1560 | 10953 | 1522 |

Ranked by measured headroom, gated by the DRAM-byte floor (446–512 GB/s; the noc_estimate binary is not built here):
1. **gptj_rotary_stack** (assemble_w): RISC-bound. The RISC mask (`fill_l1_range` on columns 2–15 of every row) costs
   3.8 µs and the 1-element RISC copies 1.3 µs. `reader_mask` is 2743 / 4007 ns (p50 / max) while the writer sits
   starved in `writer_wait` (6.2 µs). The byte floor is ~2–3.4 µs.
2. **phi2_rotate_half** (assemble_w): whole-tile staging reads twice the bytes it needs, plus a 237 ns serial NoC shift
   with its own barrier.
3. **rotary_q_15 / rotary_q_decode** (tile_runs, mask on): the zeros after the barrier cost 294 ns of 2006.
4. **paged_kv_64** (assemble_h): `reader_read_issue` takes 3.0 µs p50, and the sync-only floor is 3.5 µs.

Gated out:
- The whole-tile tile_runs cells already run within 3–15 % of the floor and beat clone: unet_skip 18.2 µs vs a
  15.4–17.6 µs floor, kv_append_chunk 11.2 vs 9.2–10.6, rotary_q 3.15 vs clone 3.52. Refinement 4 already spent the
  placement levers on them.
- kv_append_decode_odd: its sync floor (1346) is above what its staged copy (~70 ns) could save.

### Portfolio and verdicts
Only chip 7 was spare (CHIPS = 6,7), so the subagents ran in waves of one. Each wave was graduated before the next was
briefed, so later waves were measured against the integrated op.

| idea (artifact dir `perf_experiments/<slug>`) | target | verdict | focus before → after | domain |
|---|---|---|---|---|
| `assemble_w_risc_compose` | gptj_rotary_stack | **WIN** | 9849 → 5115 | every assemble_w cell, no exceptions |
| `tile_runs_masked_reads` | rotary_q_15 / _decode | **WIN** | 1987 → 1788 / 2037 → 1836 | every tile_runs mask-on cell, except the parked pipeline (inexpressible) |
| `assemble_issue_diet` | paged_kv_64 | NULL | 11956 → 11828 (diet, −1.1 %, noise) | — |
| `assemble_w_direct_face_reads` | phi2_rotate_half | **WIN** | 2848 → 2662 (graduation form 2914 → 2687) | every assemble_w cell, no exceptions |

**`assemble_w_risc_compose`**: no RISC store writes padding.
- How it works:
  - Padding and RISC-target face rows are zeroed over the NoC from a scratch tile, concurrently with the reads.
  - The base is read straight into its fully valid face halves.
  - The staged segments move by NoC, or by a RISC "column engine": word or halfword columns, 4 rows per step, loads
    before stores.
  - With one block per core, the writer assembles tile rows 16..31 and writes each tile as soon as it is done.
- Menu on gptj (bf16): element copies 8473, word plan 6861, faces staged 6261, column engine 6027, + scratch 6007,
  + writer split 5375, + per-tile writes 5021 (recommended).
- Sweep (before → after):

  | cell | before | after |
  |---|---|---|
  | gptj f32 | 13849 | 7383 |
  | gptj i32 | 13673 | 7329 |
  | phi2_rotate_half | 3299 | 2927 |
  | multi_block_w | 57556 | 25271 |
  | mixed_noc_risc (128 tiles) | 15589 | 7847 |
  | three_partial_f32 (128 tiles) | 9450 | 6144 |
  | gptj multi-block | 29945 | 18095 |
  | phi2_long multi-block | 16065 | 15681 (flat) |

- Measured and not kept: a per-tile word plan that packs adjacent contributions into one store. Building the plan
  costs more than the stores it saves.

**`tile_runs_masked_reads`** (writer_zero variant): a tile with whole-face-row padding is read only on its valid face
rows. The writer zeroes the rest into the slot before it waits, with its mask walker following the bank-split gaps.
Only the partial-face-row RISC fills remain after the read barrier.
- Menu (rotary_q_15 / rotary_q_decode):

  | variant | rotary_q_15 | rotary_q_decode |
  |---|---|---|
  | writer_zero (graduated) | 1788 | 1836 |
  | pre_zero (zeros issued by the reader) | 1818 | 1787 |
  | rows_only (fewer bytes only; mechanism check) | +4.4 % | +1.1 % |
  | scratch-zero | no gain | no gain |

- Sweep: f32 / i32 −11.5 to −17.5 %; multi-block masked −14.6 %; bank-split multi-block with partial columns −12.3 %;
  bank-split stack −5.2 %; 80-column h −11.2 %; rotary_q (mask off) flat.
- One synthetic cell regressed: an h cat with 18 valid columns and all rows valid went 2768 → 2854 (+3.1 %, median
  of 3). It has no whole-row padding, so there is nothing to overlap. That sits at the noise edge, so the single path
  was kept (see carve-outs).

**`assemble_issue_diet`** — NULL. paged_kv_64 is DRAM-bound: block 1's reads land at ~475 GB/s.
- A row plan cut `reader_read_issue` from 2994 to 2489 ns, but `reader_read_barrier` grew from 2640 to 4003 ns, so the
  kernel time was flat.
- Primitive costs measured: `noc_async_read` issue 35 cycles, `get_noc_addr` 18, an L1 load ~10. Divides were not the
  cost (early-out divider).
- Upper bound: a hard-coded decode walk takes kv_append_decode 2014 → 1852 (−8 %).
- Option `lean` (not graduated):
  - Flat on 9 of 10 cells; kv_append_decode with an L1 output went 2055 → 1909 (−7.1 %, re-run −5.7 %).
  - It needs a walker rewrite (measured flat everywhere else) and a raw `MEM_ZEROS` bypass of
    `Noc::async_write_zeros`, which does not port to Quasar's iDMA zero device.
  - A gain on one variant cell does not pay for a non-portable raw path. Kept as an option with that cost.

**`assemble_w_direct_face_reads`**: a whole-face-row segment (16 columns, both ends on face boundaries) is read
straight from DRAM into its destination face. Its in-tile offsets differ by whole faces (multiples of 64 B), so the
read is DRAM-congruent. That removes the staging read, the self-copy and the shift barrier, and tiles with nothing
staged are pushed or written right after the read barrier.
- Correctness fix found in the experiment: the base reads the whole tile only when it holds column 16. Otherwise its
  read raced the direct read into faces 1/3, which failed on multi-block cells. A `W_CHECK` race detector confirms the
  fix, and 4 permanent unit cases now cover it.
- Sweep (before → after):

  | cell | before | after |
  |---|---|---|
  | phi2_rotate_half f32 | 4210 | 4007 |
  | (1,32,1024,16) × 2, 2 blocks | 15680 | 14142 |
  | same, f32 | 25772 | 21544 |
  | 16 + 48 cols | 4316 | 3947 |
  | 16 + 40 cols | 4856 | 4413 |
  | 48 + 16 cols | 4184 | 4090 |

  gptj (all dtypes) and every partial-segment cell stayed flat.
- Measured and parked, with these exceptions:
  - Same-column partial segments read directly, one DRAM read per row: 33–53 % slower (measured regression).
  - 16 B-congruent segments: inexpressible (Blackhole DRAM reads need 64 B congruence).
  - Partial segments landing in the last, partly valid face half: incorrect (they race the pre-zero).

### What graduated, and how widely
- **assemble_w** (`kernels/aten_cat_w_compose.hpp`, new): the one path for every assemble_w cell.
  - Deleted: the old along-w code (`copy_tile_cols`, `risc_copy_face_rows`, the along-w branches of
    `gather_sources_block` / `shift_block`, `StagedCopy::rows`, the reader's along-w `mask_padding_block` call).
  - The third graduation then deleted the staged whole-face NoC-copy branches, which direct reads make unreachable.
  - The writer's row split follows the existing one-block-per-core rule (host knob `ASSEMBLE_W_SPLIT`), the same rule
    `ASSEMBLE_SPLIT_READS` uses. On a streaming core the writer is busy writing the previous block, so this is a
    feasibility condition, not a measured fence.
  - `cb_staging_tiles` grows by one scratch tile for assemble_w: +2 KiB (bf16) / +4 KiB (4-byte dtypes) per core.
- **tile_runs, mask on**: masked reads plus writer zeros replace the whole-tile read → barrier → `mask_padding_block`
  sequence for every mask-on cell on the default schedule.
  - The writer's `zero_padding` CT now serves tile_runs too, and its mask walker follows the bank-affine gaps.
  - Writer CT args gained `regime`, `cb_staging_tiles` and `staging_tiles`; CT `split_reads` became `writer_shares`.
- **Carve-outs**:
  - One, earned by correctness: the parked trid pipeline (`HANDSHAKE_TILES` / `READ_AHEAD`, not used by default) still
    reads masked tiles whole, so writer zeros would race it. The host sets writer zeros only on the default schedule,
    and the reader static_asserts the pairing.
  - The +3.1 % synthetic cell above is at the noise edge, so it earned no carve-out.

### Whole-op before → after (focus + guard set; one fresh run each, same chip)

| cell (tiles) | before | after | Δ | clone |
|---|---|---|---|---|
| gptj_rotary_stack (256) | 9773 | **5004** | **−48.8 %** | 3264 |
| phi2_rotate_half (128) | 3258 | **2684** | **−17.6 %** | 2156 |
| rotary_q_15 (64) | 2015 | **1791** | **−11.1 %** | 1515 |
| rotary_q_decode (64) | 2016 | **1813** | **−10.1 %** | 1574 |
| rotary_q / rotary_k / kv_append_chunk / kv_first_update | 3150 / 2033 / 11193 / 2002 | 3150 / 2015 / 11128 / 1982 | flat | |
| unet_skip bf16 / f32 / i32 | 18219 / 36496 / 36359 | 18276 / 36838 / 36740 | +0.3 / +0.9 / +1.0 % | |
| fp8_expert_stack / hidden_states_stack / rows_wide / mla_q / fused_qkv | 3141 / 9281 / 4359 / 4615 / 5356 | 3043 / 9405 / 4321 / 4582 / 5370 | −3.1 … +1.3 % | |
| kv_append_decode bf16 / odd / f32 / i32 / L1 | 2041 / 2261 / 2418 / 2482 / 1999 | 2024 / 2297 / 2375 / 2362 / 2010 | −4.8 … +1.6 % | |
| phi2_kv_decode / paged_kv_64 | 3136 / 12187 | 3123 / 11960 | flat | |
| rotary_q f32 / i32 | 5953 / 5868 | 6036 / 5865 | +1.4 / −0.1 % | |

- Guard set: no cell is slower beyond the ±3 % noise band.
- Re-checks on doubt: rotary_q (+2.3 %) and rows_wide (+3.0 %) after the first graduation were re-run and straddle
  their baselines (3224 / 3024 vs 3150; 4490 / 4319 vs 4359).
- Correctness:
  - golden 43/43 after each graduation;
  - unit tests 95/95 (test_aten_cat, _debug, _assemble with 4 new whole-face cases, _placement);
  - `--dev` with the watcher NoC sanitizer: assemble + placement 64/64, then assemble 25/25 after the third graduation.
- Environment: other agents on this host run Tracy concurrently. One capture held a foreign op and was discarded, and
  some CSVs lack the host columns (`perf_zones.py` / `perf_summary.py` fall back to dispatch order).

### Remaining headroom (for round 2)
- gptj is still 1.5× clone. On both RISCs, `w_read_issue` takes ~1 µs for 2–3 tiles and the RISC pass ~0.9 µs, followed
  by a DRAM write tail.
- tile_runs partial-column RISC fills cost ~1150 ns per 32-row bf16 tile with 18 valid columns. The assemble_w column
  engine pattern (NoC pre-zero plus copying only the valid columns) would apply.
- The decode appends sit at 1.3–1.5× clone, bounded by walk/issue latency (upper bound −8 %).

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (dataflow read family: `read_page_range(accessor, page, offset, l1, size)`) | capability | No kernel-lib read can take a byte range of an interleaved page at an offset and land it at an offset of an L1 tile (face halves, valid rows only, or a different destination face for direct whole-face segments). | n/a (inexpressible) | gptj 5004, phi2_rotate_half 2684 | aten_cat_w_compose.hpp:123 (`read_faces`), :263 (`read_direct`) |
| no helper covers this (same family, the existing `read_tile_rows`, now used by tile_runs) | capability | Same gap: there is no sub-tile page read, so masked tiles cannot be read on their valid face rows only. | n/a (inexpressible) | rotary_q_15 1791, rotary_q_decode 1813 | aten_cat_reader.cpp:433 → aten_cat_common.hpp:412 |
| `Noc::async_write_zeros` | capability | It can only zero from MEM_ZEROS, one NoC command per 512 B chunk; no larger or caller-provided zero source. assemble_w zeroes each merged range with one loopback read from a scratch tile zeroed once. | 8170 (gptj f32, column engine + writer split, MEM_ZEROS) | 7645 (+ scratch) | aten_cat_w_compose.hpp:169 |
| `dataflow_kernel_lib::local_addr` + `Noc::async_read` (L1 → L1 self-read) | ergonomics | The destination endpoint is a `CircularBuffer` addressed through the caller's own write pointer, but the writer RISC writes into the reader-owned output slots (it has no CB write pointer over them). So one copy function shared by both RISCs cannot use it; a `CoreLocalMem` destination overload would fix this. | ≈ equal (same NoC command sequence, not measured separately) | — | aten_cat_w_compose.hpp:230 (`self_read`) |
| no helper covers this (l1_helpers: L1 → L1 strided gather) | capability | `l1_helpers` offers fills only. There is no strided element/word copy between two L1 tiles (column segments at face-row stride, 4 rows per step, word columns where 4 B-aligned). | n/a (inexpressible) | gptj 5004 (element-copy + RISC fill path before: 9773) | aten_cat_w_compose.hpp:279 / :307 / :337 |

## Perf 2
- Date: 2026-12-04. Perf tournament round 2 (perf-coordinator + 4 perf-part-optimizer subagents). No SUPPORTED change.
- Commits: c98fef9df8b (graduation 1 + `ATEN_CAT_NO_ZONES` + `multi_block_w` perf guard), f9b1ba43aea (graduation 2),
  a137ae1e3d8 (graduation 3 + `phi2_kv_decode_odd` guard), and this entry's commit (carve-out record, two more guards,
  op_design / l1_ledger notes, the unmerged wave-4 experiment).
- Machine: p150b Blackhole, 110 cores, 1350 MHz. Coordinator numbers are on chip 6, subagent benches on chip 7. Times are
  DEVICE KERNEL DURATION in ns, the median of 5 dispatches in one fresh-cache `--profile` run. A/B claims are the median
  of 3 alternated runs per arm in one session. "Zone-free" means `ATEN_CAT_NO_ZONES=1` in both arms.
- Scope: only cells over 32 tiles were measured. No LOOSE_CASE carries an `attention:` perf flag, so the targets were
  chosen by measured headroom against the same-run `ttnn.clone` of the output (`noc_estimate` is not built here; the
  DRAM-byte floor is the other gate).
- Tooling found on the way:
  - `run_safe_pytest.sh --profile --no-py-zones` silently produces no CSV in this tree: pytest rejects the flag, yet the
    wrapper reports PASS.
  - A `-k "a or b"` expression is split by the tracy wrapper; use node IDs.
  - Concurrent Tracy users on the host crash or truncate some captures; the A/B script re-ran any run whose CSV row
    count was short.

### Instrumentation
- New calibration hook `ATEN_CAT_NO_ZONES`: an env variable that pre-defines `MaybeDeviceZoneScope(name)` as empty, so a
  profiled run reports zone-free device time. The zones stay in every build; the hook exists so the op can be set
  against a stock op that carries none.
  - Measured zone cost: 10–15 % of a one-tile-per-core dispatch (kv_append_decode 2017 → 1757, rotary_q_15 1810 → 1539),
    ≤ 3 % of multi-tile ones (gptj 4986 → 4884, unet_skip 18208 → 18129).
  - Consequence: zone-free, the tile_runs mask-on cells sit at clone parity (rotary_q_15 1.03×, rotary_q_decode 0.99×).
    Round 1 ranked them against a clone without zones.
- assemble_w zones, re-cut for the per-tile pipeline:
  - per block: `w_read_issue`, `w_consume` (replaces `w_read_barrier`);
  - per tile, gated to the block's FIRST tile (device-zone-scope-attribution.md §7): `w_tile_wait`, `w_shift_noc`,
    `w_shift_risc`. Zoning every tile cost +210 ns on gptj under the profiler — most of graduation 1's measured win —
    and 4–6 markers per tile;
  - the mid-issue flush keeps `w_shift_noc` / `w_shift_risc`.
- assemble_h writer: new per-block zone `writer_stage_copy`. On cores that stage, `writer_assist_barrier` now precedes
  `writer_wait`.
- Perf guards added to `test_aten_cat_perf.py`: `multi_block_w` (assemble_w, 2 blocks per core), `phi2_kv_decode_odd`,
  `kv_append_chunk15_odd` and `kv15_wide` (multi-row odd shifts, which stay on the reader's staged path).

### Measured breakdown (before; HEAD 1865b281aae, zones on; cumulative ablation, ns)

| step | gptj_rotary_stack | phi2_rotate_half | kv_append_decode | kv_append_decode_odd | kv_append_decode_l1 | rotary_q_15 | paged_kv_64 |
|---|---|---|---|---|---|---|---|
| full | 4986 | 2696 | 2017 | 2281 | 1997 | 1810 | 12203 |
| − mask | 4820 | 2546 | 1948 | 2184 | 1937 | 1753 | 12057 |
| − RISC copies | 4250 | 2596 | 1982 | 2203 | 1916 | 1776 | 12153 |
| − NoC copies | 4220 | 2531 | 1977 | 2133 | 1923 | 1787 | 12056 |
| − DRAM reads | 3647 | 2174 | 1561 | 1580 | 1525 | 1393 | 9508 |
| sync-only (everything stubbed) | 2082 | 1535 | 1324 | 1359 | 1311 | 1056 | 3459 |
| writes alone removed | 4379 | 2176 | 1814 | 2076 | 1791 | 1497 | 7400 |
| clone | 3216 | 2160 | 1511 | 1499 | 1262 | 1535 | 11246 |
| zone-free vs clone | 4884 / 3331 | 2618 / 2110 | 1757 / 1479 | 1941 / 1491 | 1724 / 1271 | 1539 / 1498 | 11464 / 11127 |

- Sync-only floors: every assemble cell sits well above tile_runs' 840–1050 ns (gptj 2082, phi2 1535, decode
  1311–1359). That gap is per-tile RISC bookkeeping. On tile_runs, ~450 ns of the floor is launch skew across the grid
  and ~390 ns is kernel.
- Hypothesis tested and rejected: code size / I-cache. Kernels built at -Os and -O3 are flat on every cell (±4 %),
  although assemble_w kernels are 7–10 KiB of text vs ~1 KiB for tile_runs.

Ranked by zone-free headroom over the clone:
1. **gptj_rotary_stack** (assemble_w, 1-column contributions), 1.47×. Per RISC the phases run in series: issue 1.1–1.25 µs
   (sync-only 650 ns of it), then the read barrier 0.5–0.6 µs, the RISC column pass 0.85–0.95 µs, and a 1.5 µs write tail
   (all 110 cores burst at once). The DRAM byte floor (1 MiB) is ~2.0–2.3 µs.
2. **Decode KV append, bf16** (assemble_h, one tile per core): odd step 1.30×, L1 output 1.36×, even step 1.19×.
   - Even step: the writer's assist issue (2 reads + 4 MEM_ZEROS commands) is the critical path, 692 ns on the
     critical core (sync-only 233–299).
   - Odd step: the reader's staged read + NoC self-copy + second barrier is the critical path, and the writer waits
     454 ns.
3. **phi2_rotate_half** (assemble_w, direct whole-face reads only), 1.24×: issue p50 520–570 ns (sync-only 330).

Gated out:
- tile_runs mask-on: at clone parity zone-free.
- tile_runs whole-tile: 0.64–0.92× clone and 80–85 % of DRAM peak on the large cells; Refinement 4 already spent the
  placement and pipeline levers there.
- paged_kv_64: 1.03× (DRAM-bound; round 1 null).
- phi2_kv_decode: 0.99×.
- decode float32 / int32: 1.04 / 1.08× (any row shift is DRAM-congruent there).

### Portfolio and verdicts
Only chip 7 was spare (CHIPS = 6,7), so the subagents ran in waves of one. Each wave was graduated before the next was
briefed, and the breakdown was re-measured before waves 2 and 4 (the critical path had moved).

| idea (`perf_experiments/<slug>`) | target | verdict | subagent bench, focus | in op (coordinator A/B, zone-free) | domain |
|---|---|---|---|---|---|
| `assemble_w_tile_pipeline` | gptj | **WIN** (modest) | 5067 → 4713 | gptj 4945 → 4741 (−4.1 %), multi_block_w 24430 → 22255 (−8.9 %), phi2 2607 → 2679 (+2.8 %, inside the band) | every assemble_w cell |
| `assemble_w_column_engine` | gptj, multi_block_w | **WIN** | 5096 → 4709 (zones on), 22634 → 19717 | gptj 4757 → 4359 (−8.4 %), multi_block_w 22259 → 19614 (−11.9 %) | every assemble_w cell |
| `decode_critical_issue` | decode odd / even / L1 | **WIN** (odd steps) | odd 1856 → 1749 | odd 1909 → 1745 (−8.6 %), phi2_kv_decode_odd 3039 → 2797 (−8.0 %), even / L1 / f32 / i32 / paged flat | every assemble_h cell; carve-out below |
| `assemble_w_issue_diet` | gptj, phi2 | WIN in the bench, **not graduated** | 4479 → 4299, phi2 2647 → 2550 | gptj 4329 → 4209 (−2.8 %, inside the band), phi2 2502 → 2393 (−4.4 %), multi_block_w flat | — |

**`assemble_w_tile_pipeline`**: each tile's zeros, direct reads and staged reads carry their own read transaction id
(2 + t). `consume_tile` copies tile t (its NoC segments under the same id, then the RISC pass) and calls `done(t)` (push /
write) as soon as that id retires, while later tiles' reads are still in flight. There is no block-wide barrier.
- Menu (gptj, zone-free):

  | variant | result |
  |---|---|
  | issue all, then consume per id (graduated) | −7 % |
  | consume t−1 / t−2 after issuing t | flat |
  | issue and consume each tile in turn | +17 % (read latency exposed per tile) |
  | poll for any landed tile | +2 % |
  | split whole tiles, not rows, between the RISCs | flat on top |

- Sweep (subagent): gptj f32 −4.2 %, i32 −3.0 %, mixed_noc_risc_128 −2.8 %, stack3_64 −2.7 %, w16_10_6 −2.7 %; phi2,
  its f32 and long cells, and three_partial_f32_128 flat.
- Limit: ≤ 14 tiles per block (ids 2..15), static_asserted. BLOCK_TILES is 8.

**`assemble_w_column_engine`**: the RISC pass was control-bound, not L1-bound.
- Single-core micro-bench (`micro/col_micro.cpp`): one gptj tile's pass is 484 cycles warm, of which straight-line copies
  of the same 32 elements need 190–250. An L1 load/store is ~4–6 cycles; a load's value arrives ~10 cycles after issue.
- Graduated form (LEAN3):
  - 16-row face runs copied straight-line per column, 8 loads before their stores;
  - a 1-column record copied without the segment walk;
  - each segment is one run (a leading halfword, word or pair columns, a trailing halfword);
  - halfword-misaligned bf16 interiors move as pair columns (2 halfword loads → 1 word store);
  - empty-asm pins keep gcc from scheduling a shift/or right behind the load it consumes.
- Sweep (subagent): mixed_noc_risc_128 −15.2 %, stack3_64 −8.6 %, three_partial_f32_128 −5.2 %; gptj f32 / i32,
  w16_10_6, phi2 (+ f32, long) flat.
- Menu:

  | variant | result |
  |---|---|
  | lean16 | gptj flat, multi −12 % |
  | issue-time op list | net −4 %: halves the copy, but +280–320 ns of issue |
  | pairing adjacent 1-column records | flat |
  | row-major funnel shift | +30–75 % |
  | BH L1 data cache on | flat to worse |

**`decode_critical_issue`**: on a one-block assemble_h core, the writer stages the odd-numbered non-DRAM-congruent
contribution of ≤ 2 rows (the odd step's new row) into the never-reserved second block of `cb_output_tiles`. It
RISC-copies that row into the slot (8 batched loads, then 8 stores, per face row) before it waits for the reader. The
reader's staged read, NoC self-copy and second barrier leave the critical path. At exactly 16 valid rows, faces 2–3 are
zeroed with one call.
- Menu:

  | variant | result |
  |---|---|
  | staging code inlined | even step +2–4 % |
  | each RISC assembles its own faces (no handoff) | wins only with zones on; zone-free NULL (issue grew to 620–675 ns) |
  | reader keeps the row, copies it by RISC | odd +2.6–3.6 % |
  | RISC zeroing of row 15 | +1.7–5 % |
  | zero trim alone | NULL |

- Mechanism data: `noc_async_read` issue ~35 cycles; a cold `Noc::async_write_zeros` call ~110–150 ns (zones on); a
  16-word row copy 151 cycles with each store waiting on its load vs 42 batched.

**`assemble_w_issue_diet`** — not graduated. Along w with Wt == 1 every tile of a core has the same contributions, so the
first tile's issue was recorded into a plan and replayed on later tiles with the same valid rows: per-tile issue went
from ~520 to ~245 ns per RISC.
- Why it was not graduated:
  - In the op the focus gain (gptj −2.8 %) is inside the noise band; only phi2 (−4.4 %, ~110 ns) clears it.
  - It is a second issue path (record / replay; +355 / −142 lines, ~0.5 KiB of stack per RISC) with its own
    correctness surface (the valid-rows key, Wt == 1, overflow and flush fallbacks), and it measures +2.8 % on
    multi_block_w with zones on.
  - The subagent's own finding explains the gap: the last-finishing gptj cores are write-bound (`writer_flush` 2.8–4.4 µs),
    so issue savings reach the wall at only 30–50 %.
- Findings worth keeping:
  - a warm tile's issue is ~340 ns of RISC control plus ~175 ns for its 3 NoC commands (~78 cycles each in place);
  - the scratch-ready wait is only ~30 ns;
  - straight-line code runs at 1.27 CPI cold, 1.03 warm.
- Kept as a measured option in its dir (`graduate_vs_a137ae1e3d8.patch`).

### What graduated, and how widely
- **Graduation 1 — assemble_w tile pipeline**: the one path for every assemble_w cell. Deleted: `shift_w` (block-wide
  barrier + copy pass), replaced by `consume_tile` / `copy_noc` / `copy_risc`. The rare mid-issue staging flush (`flush_w`)
  keeps one global barrier. No carve-out: phi2 +2.8 % is inside the band.
- **Graduation 2 — column engine**: the one RISC copy path. Replaced: `risc_segment`'s per-column dispatch and the 4-row
  `word_rows` / `half_rows` as the general path; they remain only for row counts other than 16. No carve-out.
- **Graduation 3 — writer staging for the odd decode step**: applies wherever a one-block assemble_h core has an
  odd-numbered non-congruent contribution. Nothing is deleted: the reader's staged path still serves streaming cores
  (the writer is busy writing the previous block there — the existing one-block-per-core feasibility rule of
  `ASSEMBLE_SPLIT_READS`) and the carve-out below. No new L1: it uses the second block of `cb_output_tiles`, and the host
  asserts `CB_DEPTH_BLOCKS >= 2` (l1_ledger.md updated).
- **Carve-out, earned by a measured regression**: `WRITER_STAGED_ROWS = 2`. Contributions of more rows stay on the
  reader's NoC self-copy (`if rows > 2 → legacy`). The same code with every such contribution on the writer
  (WRITER_STAGED_ROWS = 32), zone-free, 2 runs each, was +28–39 % slower: the RISC copy grows ~42 cycles per bf16 face
  row while the NoC copy is one command per face-row run.

  | cell | ≤ 2 rows on the writer | all on the writer |
  |---|---|---|
  | (1,8,47,128) + (1,8,15,128) | 2013 | 2571 (+28 %) |
  | (1,32,15,128) × 2 | 2687 | 3748 (+39 %) |
  | kv_append_decode_odd | 1790 | 1780 |
- Raw paths admitted with their measured justification in kernel-head comments (`aten_cat_w_compose.hpp` file head and
  column-engine block; `aten_cat_writer.cpp` head).

### Whole-op before → after (round-2 start 1865b281aae vs HEAD; same chip and session, 3 alternated runs per arm)

| cell (tiles) | zones on: before → after | Δ | zone-free: before → after | Δ | zone-free / clone |
|---|---|---|---|---|---|
| gptj_rotary_stack (256) | 5123 → **4604** | **−10.1 %** | 4993 → **4341** | **−13.1 %** | 1.31 |
| multi_block_w (1536) | 24656 → **19987** | **−18.9 %** | 24554 → **19507** | **−20.6 %** | 1.18 |
| phi2_rotate_half (128) | 2718 → **2514** | **−7.5 %** | 2683 → **2499** | **−6.9 %** | 1.16 |
| kv_append_decode_odd (64) | 2272 → **2041** | **−10.2 %** | 1934 → **1790** | **−7.4 %** | 1.20 |
| phi2_kv_decode_odd (192) | 3279 → **3064** | **−6.6 %** | 3052 → **2841** | **−6.9 %** | 0.97 |
| kv_append_decode / _l1 / _f32 / _i32 (64) | 2007 / 1993 / 2450 / 2436 → 2007 / 1990 / 2462 / 2476 | 0.0 … +1.6 % | 1757 / 1719 / 2216 / 2210 → 1770 / 1737 / 2234 / 2248 | +0.7 … +1.7 % | 1.17 / 1.35 / 1.12 / 1.11 |
| phi2_kv_decode / paged_kv_64 | 3090 / 12084 → 3066 / 12054 | flat | 2800 / 11641 → 2817 / 11581 | flat | 1.03 / 1.05 |
| rotary_q / rotary_k / kv_append_chunk / kv_first_update | 3161 / 2010 / 11192 / 1995 → 3131 / 2011 / 11147 / 1975 | −1.0 … 0.0 % | 3032 / 1876 / 11001 / 1803 → 2967 / 1830 / 10932 / 1811 | −2.5 … +0.4 % | 0.83–0.86 |
| unet_skip bf16 / f32 / i32 | 18173 / 36379 / 36520 → 18195 / 36520 / 36438 | −0.2 … +0.4 % | 18001 / 36336 / 36491 → 18159 / 36533 / 36215 | −0.8 … +0.9 % | 0.87–0.89 |
| fp8_expert_stack / hidden_states_stack / rows_wide / mla_q / fused_qkv | 3077 / 9355 / 4440 / 4556 / 5441 → 3098 / 9303 / 4480 / 4609 / 5447 | −0.6 … +1.2 % | 2933 / 9187 / 4407 / 4521 / 5288 → 2921 / 9150 / 4293 / 4484 / 5282 | −2.6 … −0.1 % | 0.66–0.87 |
| rotary_q_15 / rotary_q_decode | 1799 / 1756 → 1818 / 1760 | +1.1 / +0.2 % | 1553 / 1541 → 1550 / 1572 | −0.2 / +2.0 % | 1.03 |
| rotary_q f32 / i32 | 6064 / 5801 → 6005 / 5921 | −1.0 / +2.1 % | 5762 / 5654 → 5806 / 5787 | +0.8 / +2.4 % | 0.95–0.96 |

- Guard set: no cell is slower beyond the ±2–3 % noise band. The largest positive delta, rotary_q_i32 +2.4 %, is a
  tile_runs cell whose kernel code is the same in both arms: that is the session's noise.
- Correctness:
  - golden 43/43 after each graduation and on the final HEAD;
  - unit 95/95 (test_aten_cat, _debug, _placement, _assemble) after each graduation;
  - `--dev` with the watcher NoC sanitizer: assemble 25/25 after each graduation, plus placement 43/43 after graduation 3.

### Remaining headroom (for a later round)
- gptj is 1.31× clone zone-free. Per RISC: issue ~1.1–1.2 µs, then consume (mostly the RISC pass, now ~330 ns per
  half-tile). The last-finishing cores (column x = 14) are write-bound: `writer_flush` 2.8–4.4 µs. An issue diet that
  doesn't reach those cores' wall stays inside the noise (wave 4).
- Even decode step, 1.17× clone: a latency chain of launch skew (235–450 ns), prologue, issue, read latency and DRAM
  write ack. No variant this round moved it zone-free.
- multi_block_w, 1.18×: the reader still assembles every row of 2 blocks while the writer only writes.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| no helper covers this (`l1_helpers` family: RISC L1 → L1 strided column copy) | capability | `l1_helpers` offers fills only. The column engine needs a copy of one column (word, halfword, or a halfword pair merged into one word for 2 B-misaligned bf16) at face-row stride over a run of rows, with each step's loads issued before its stores (8 rows per step), and the loaded values pinned so gcc does not schedule the shift/or behind the load it reads. A helper would have to own that batching to be faster than the raw form. | n/a (inexpressible); the previous raw engine (Perf 1): gptj 4757, multi_block_w 22259 zone-free | gptj 4359, multi_block_w 19614 zone-free | aten_cat_w_compose.hpp:340 (`word16`), :367 (`half16`), :394 (`pair16`), :595 (`risc_segment`) |
| `dataflow_kernel_lib::local_addr` + `Noc::async_read` (L1 → L1 NoC self-copy), replaced by a RISC row copy | capability | There is no RISC-side L1 → L1 tile-row copy in the kernel library (`l1_helpers`: fills only). The NoC self-copy helper path costs its own read barrier per copy batch, a second round trip on the odd decode step's critical path. The RISC copy needs batched loads before stores per face row. | kv_append_decode_odd 1909, phi2_kv_decode_odd 3039 (zone-free, reader's NoC self-copy path) | 1745, 2797 | aten_cat_writer.cpp:128 (`copy_face_row`), :153 (`copy_staged_rows`) |

- Round 1's rows still stand, unchanged in kind; their sites moved: `read_faces` aten_cat_w_compose.hpp:163,
  `read_direct` :303, the scratch zero range :209, `self_read` :270.
- Graduation 1 uses the kernel-library `set_read_trid` / `async_read_barrier_with_trid` and bypasses nothing.
- Feedback from wave 1's parked poll variant (`pipe_greedy`): the kernel library has no non-blocking "has this
  transaction id retired?" query, so that variant read `ncrisc_noc_read_with_transaction_id_flushed` directly. It is not
  graduated and not in the table above.

## Refinement 5 — Zeros in every element of the output's tile padding (found after the run, by the by-hand sweep)
- Date: 2026-12-04
- What was done (correctness fix; no SUPPORTED / EXCLUSIONS change; the op file and the descriptor are untouched):
  - **Root cause** (regime `assemble` along h, `writer_shares` = every core holds one block):
    - A direct sub-tile read (`read_tile_rows`) or a face-row copy (`copy_staged_rows`, `copy_tile_rows`) writes whole
      face rows. When the tile's last face half is only partly valid (valid_cols not a multiple of 16), those rows carry
      the source's own padding columns, i.e. the inputs' padding fill (golden: NaN / -2^30), into the output slot.
    - The partial-column zeros (`fill_tile_partial_cols`, RISC stores) must follow those writes. The reader zeroed
      every valid row after its own barriers, but the writer reads (odd congruent contributions) or stages and
      RISC-copies (odd non-congruent ones of <= 2 rows) its rows on its own barrier, which is not ordered with the
      reader.
    - Whenever a writer row landed after the reader's fill, the fill was undone. It was a race: 1–49 non-zero padding
      elements per call, varying run to run (baseline of the 3 cells: 29 / 1 / 2).
    - The old writer-header claim "the reader's RISC partial-column fills are inside valid rows of other columns" was
      wrong: they are in the same face rows.
  - **Fix: each RISC zeroes the partial columns of the rows it wrote, after its own barrier.**
    - `aten_cat_common.hpp`:
      - `writer_rows_of_tile` re-derives a tile's writer-owned rows as a 32-bit mask. It applies the same predicates
        both kernels already use (`writer_reads_contribution`, `rows_congruent`, `writer_stages_contribution`).
      - `fill_owned_partial_cols_block` (noinline) fills the owned rows' partial columns for the block's tiles with
        partial face rows.
      - `fill_rows_partial_cols` is the row-mask form of the fill. `fill_tile_partial_cols` now delegates to it (all
        valid rows). `rows_below` / `rows_at` are the row-mask helpers. `tile_row_offset` moved up to be shared.
    - Reader: with `writer_shares` and an output with partial face rows, it fills only its own rows (every valid row
      the writer does not own). Otherwise it uses `mask_partial_cols_block` as before.
    - Writer: with partial face rows, a new unlikely block runs before its wait: its read barrier (if not already
      retired), then the fill of its own rows. That keeps the fill off the reader's path, as the Perf 2 staged copies
      are.
    - The visitors' hot loops (`gather_sources_block`, `split_reads_block`) and the staged-copy block are unchanged.
  - **Measured and rejected first**: recording the row masks inline in both visitors (one OR per segment) cost the even
    decode step +11 % with zones (A ~2020 vs B ~2230 ns), +4.4 % zone-free. The writer is cold on a one-tile-per-core
    dispatch and pays for every instruction it fetches. Making only the writer's fill noinline did not recover it.
    Hence the out-of-line re-derivation, which costs nothing unless the output has partial face rows.
  - Other regimes were checked: tile_runs and multi-block assemble_h (the reader writes every row) and assemble_w (rows
    split by face half, valid positions only) already had one owner per row.
  - **Reused**: the shared ownership predicates, `fill_l1_range`, the mask walker, `AssembleWalker::from_start` (the
    fill re-walks from the block's first page), the writer's existing pre-wait barrier pattern (Perf 2).
    **Added**: `writer_rows_of_tile`, `fill_owned_partial_cols_block`, `fill_rows_partial_cols`, `rows_below`,
    `rows_at`, one reader branch, one writer block.
- Accuracy achieved: bit-exact (PCC = 1.0, relative RMS = 0). Golden `check_exact` with poisoned / distinct input
  padding and a dirty output buffer. Shapes: rows_5_seams_113 (float32, int32: (64 | 97 | 33 | 32 | 15, 113) along
  rows), stack_1d_3 (bfloat16: three (1, 46) rows), (1,4,47,113) + (1,4,1,113) and (1,4,47,40) + (1,4,1,40) (odd decode
  steps whose new row the writer stages, face 1 / face 0 partial), (2,33,70) + (2,7,70) + (2,40,70) float32, each 8×
  with different seeds.
- Golden test progress: the 3 Refinement 5 cells pass (they failed before: 29 / 1 / 2 padding elements not zero).
  `test_golden.py` + `test_regression.py` all pass under `scripts/run_safe_pytest.sh` (31 golden items).
  `tests/sweeps/test_aten_cat_sweep.py`: 223 / 223 (in 3 chunks, on the final kernels). Unit regression net
  (`test_aten_cat.py`, `_assemble`, `_placement`, `_debug`, `_knob_sweep`): all pass.
- Perf (device kernel ns, p150b). Same-session A/B against the pre-fix kernels (stashed), alternated runs, median of
  per-run medians of 5 dispatches:

  | Shape | A (before) | B (after), zones on | A, zone-free | B, zone-free |
  |---|---|---|---|---|
  | kv_append_decode | 2019 (11 runs) | 2050 (+1.5 %) | 1815 | 1790 (−1.4 %) |
  | kv_append_decode_odd | 2057 (9) | 2114 (+2.8 %) | 1805 | 1797 (−0.4 %) |
  | phi2_kv_decode | 3064 (9) | 3062 (flat) | 2823 | 2844 (+0.7 %) |
  | phi2_kv_decode_odd | 3055 (9) | 3094 (+1.3 %) | 2796 | 2810 (+0.5 %) |

  - The zones-on spread is dispatch skew: in single-case zone breakdowns the writer's per-core BRISC p50 is
    1441 -> 1427 ns on the odd step, 1470 -> 1469 on the even one.
  - tile_runs shapes do not instantiate the new code; measured flat: kv_append_chunk 11276 -> 11227,
    kv_first_update 1998 -> 1986, unet_skip 18239 -> 18333 (+0.5 %), rotary_q 3209 -> 3150, rotary_q_15 1801 -> 1785,
    rotary_q_decode 1768 -> 1759. paged_kv_64 12107 -> 11864, kv_append_chunk15_odd 2319 -> 2328 (assemble_h, no
    partial columns).
- Issues encountered:
  - The first form of the fix regressed the even decode step (see "Measured and rejected first").
  - Tracy's capture tool crashed intermittently (exit 3, no .tracy): re-run.
  - The 223-case sweep does not fit one 10-minute tool call: run in chunks of test ids.
- Tests added: `test_aten_cat_assemble.py::test_assemble_h_partial_cols_owned_rows`, 6 cases × 8 seeds: the 3 sweep
  failures, two odd decode steps with partial face rows (writer-staged row in face 1 / face 0), and a float32
  three-input cat with writer direct reads in face 0. On the pre-fix kernels it fails 3 of 6 (40 / 49 / 2 padding
  elements); on the fix all pass.
