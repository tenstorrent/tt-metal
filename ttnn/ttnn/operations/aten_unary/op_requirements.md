# Operation Requirements: aten_unary

## Definition
- **Formula**: `y[i] = f_op(x[i])` for every logical element, with torch's definitions (neg −x, abs |x|, relu max(x,0),
  square x·x, rsqrt 1/√x, sqrt, reciprocal 1/x, exp, log, sigmoid 1/(1+e^−x), silu x·sigmoid(x), tanh,
  gelu 0.5x(1+erf(x/√2)), gelu_tanh 0.5x(1+tanh(√(2/π)(x+0.044715x³))), erf, cos, sin). bfloat16: float32 math
  rounded once to nearest even. int32 (neg, abs, relu, square only): exact two's-complement wraparound. Output
  tile padding = 0.
- **PyTorch Reference**: `eval.golden_tests.aten_unary.helpers.TORCH_FN[op](x)` (torch on the CPU, in x's dtype),
  e.g. `torch.square(x)`, `F.gelu(x, approximate="tanh")`.
- **Import Path**: `from ttnn.operations.aten_unary import aten_unary`
- **Function Signature**:
  `aten_unary(x: ttnn.Tensor, *, op: str, memory_config: ttnn.MemoryConfig = None) -> ttnn.Tensor`. No
  `compute_kernel_config`: the config is fixed (fp32_dest_acc_en, HiFi4, math_approx_mode off) because torch's
  results are the contract.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **Golden harness note**: `test_regression.py::test_invalid_call_raises_value_error` reports `no_axes_found` (an `L1ProfilingError: peak_total=0` from `eval/l1_profiling.py`) under `eval_test_runner.sh` in every phase. Every call in that test correctly raises `ValueError` before allocating anything. The test passes on its own under `scripts/run_safe_pytest.sh`. It is a harness artifact, not a regression (see `verification_report.md`).
> **Perf measurement rule** (`eval/prompts/perf_rules.txt`): measure only cells of more than 32 tiles. A device-ns difference within ~2–3% is noise. Cycles are quoted at 1350 MHz, as in the prompt.

### [x] Phase 0 — Core Implementation

- **SUPPORTED op**: [neg, abs, relu, square]
- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: alignment = tile_aligned only
- **Cores**: full grid (110 cores on p150b). The folded tile index is split in contiguous ranges
  (`split_work_to_cores(..., row_wise=True)`). Block = the whole per-core assignment, capped at `MAX_BLOCK_TILES = 8`.
  CB depth is `min(BUFFER_DEPTH = 2, blocks per core)`. The reader releases tiles per NoC transaction id
  (`READ_RELEASE_TILES = 1`).
- **Compute config**: fixed HiFi4 + fp32_dest_acc_en + math_approx_mode off; `UnpackToDestFp32` on the input CB for
  f32/int32 (already wired). bf16 results that need rounding go through the SFPU round-to-nearest-even in DEST
  (`Typecast<Float32, Float16_b>`) before pack.
- **Golden baseline**: 5 supported cells pass, 44 xfail_expected, 0 supported_fail / xpass_drift / xfail_wrong_mode
  (per `verifier_report.json`), plus the contract test (harness note above). Acceptance 346/346. Precision: all 16
  supported cells bit-exact.

### [x] Refinement 1 — dtype float32 + int32 for the exact family

**Goal**: add `ttnn.float32` and `ttnn.int32` to `SUPPORTED["dtype"]` (op stays neg / abs / relu / square, alignment
tile_aligned), with every int32 result exact and wrapping like torch.
- **float32** already passes on the current kernels (probe at verification: neg/abs/relu/square at (1,128,1024) and
  `test_round_half_to_even[square-float32]`). The f32 CB formats come from the tensors, and `UnpackToDestFp32` on
  `cb_input_tiles` is already set. Claim it and keep it covered.
- **int32** needs integer compute variants, picked at compile time from the input CB's format (`dfb_l1_format`) or
  a host define. That gives one variant per (op, dtype class); see `op_design.md` → "`apply_f_block` compute
  variants", int32 rows:
  - `negative_tile_int32`, `abs_tile_int32`, `relu_tile_int32`;
  - square via `CopyDest<D0, D1, Int32> → MulIntBinary<Int32>` (`mul_int_tile`): an exact 32-bit wraparound product,
    never a float32 product.
  - Required values: `neg(-2^31) = -2^31`, `abs(-2^31) = -2^31`, `46341² = -2147479015`, `65536² = 0`.
- Probe at verification: the float SFPU path on int32 data gives `severity=bug` results for neg / abs / square.
  relu passes only by coincidence; give it the explicit int variant anyway.
- Cells moved xfail → pass (8):
  - `test_op_loose[1x128x1024-…-FLOAT32-…-square]`, `test_op_loose[2x3x64x512-…-INT32-…-neg]`,
    `test_op_loose[1x128x1024-…-INT32-…-square]`;
  - `test_round_half_to_even[square-float32]`;
  - `test_int32_wraparound[neg|abs|relu|square-int32]`;
  - plus the acceptance test's f32/int32 cells for these four ops on the tile-aligned shapes.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- This is the first half of the perf-1 contract (`square (1,128,16,128)` **float32**). R2 lands the other half.
- int32 is bundled here rather than last (the prompt's R7) for two reasons. float32 on its own is a SUPPORTED
  widening with no kernel change, far too small for a refinement. And int32 × the other 13 ops is INVALID, so adding
  int32 now creates no rectangle obligations for R4/R5.
- Skill conflicts:
  - Do **not** apply the skill's "expose `compute_kernel_config`" step. The prompt fixes the signature and config
    (no `compute_kernel_config`; fp32 DEST, HiFi4, approx off).
  - The skill covers float formats only. The int32 integer SFPU variants follow `op_design.md`'s variant table.
- Keep the bf16 variants' instruction stream unchanged: each op is its own variant, and adding int32 must not slow
  the bf16/f32 paths.

**Done when**:
- the 8 cells above pass, and `test_aten_unary.py` is green for every f32/int32 cell of neg/abs/relu/square on the
  tile-aligned shapes;
- every Phase-0 cell is still green and bit-exact;
- `verify_supported` shows 0 supported_fail / xpass_drift / xfail_wrong_mode.

### [x] Refinement 2 — alignment non_aligned (edge_tile_stream), face-granular

**Goal**: add `"non_aligned"` to `SUPPORTED["alignment"]` for every supported op × dtype (bf16, f32, int32), built as
the design's `edge_tile_stream` regime inside the same program and loop nest:
- Host computes per-core `start_row` / `start_col`. Reader and writer advance edge position by counters, with no
  device division.
- The reader reads only the non-empty face runs of an edge tile: faces {0,1}, {2,3} or {0..3}, and faces 0 and 2
  for column-only edges.
- The writer zero-fills every padding element of every edge tile **in place** in `cb_output_tiles`, before that
  tile's DRAM write (`zero_padding_block`):
  - whole empty faces and row tails by NoC loopback zero / MEM_ZEROS (≤ 512 B per transaction, 16 B-aligned spans);
  - column tails by `fill_l1_range`;
  - one zero barrier per edge tile.
- x's tile padding (NaN, 12345, anything) must never reach the output, neither its logical part nor its padding.
  Interior tiles stay on the whole-tile path.
- Cells moved xfail → pass (4):
  - `test_op_loose[1x1x1024-…-FLOAT32-…-square]`, `test_op_loose[1x1x16x128-…-FLOAT32-…-square]`,
    `test_op_loose[1x128x16x128-…-FLOAT32-…-square]`, `test_op_loose[1x16x1x64-…-BFLOAT16-…-neg]`;
  - plus the acceptance test's non-aligned shapes (`one_row`, `column`, `both_dims`, `rank1`) for every supported
    (op, dtype), the precision baseline's `nonaligned_512tiles` shape, and the rank-0/rank-1 geometry (`H = W = 1`
    defaults).

**Implementation skill**: /memory-layouts

**Verifier notes**:
- This lands the second half of the perf-1 contract. Together with R1, `square (1,128,16,128) f32 non_aligned` is
  fully supported before R3 runs.
- **Build it performantly.** Every tile of R3's target shape is an edge tile with 16 valid rows (faces 0–1 only).
  Measured at verification on the current whole-tile path (padding not zeroed): 11.69 µs, with a compute-stubbed
  floor of 10.85 µs. The gate is ≤ 9.17 µs. Whole-tile reads plus masking cannot reach it, so the face-granular reads
  are part of this refinement, not a later perf item.
- **Native in-kernel support only.** No `ttnn.fill_implicit_tile_padding` / `to_layout` / extra dispatch: the
  one-dispatch rule forbids any wrapper, so there is no partial-tick wrapper fallback for this refinement.
- Where `/memory-layouts` §4's generic padding patterns conflict with the design, the design wins (binding regime
  table):
  - `input_padding_zeroed_by_reader` is rejected because `f(0) ≠ 0` for exp, cos, sigmoid, rsqrt and log.
  - `compute_mask_padding` is rejected.
  - Writer-side zero-fill is the pattern that serves every later op (R4/R5).
- Mechanism caps to respect (op_design "Mechanism caps"): loopback destinations must be 16 B-aligned; MEM_ZEROS is
  512 B; face reads must be whole faces (DRAM-aligned). The CB ring-wrap rule still holds: the ragged last block is
  the last handshake.
- Lands after R1 so the zero-fill handles 2- and 4-byte elements (bf16 / f32 / int32) in one pass.
- The `(1,128,16,128)` and `(1,128,16,1)` shapes are where a persistent zero page would pay. The ledger currently
  rejects it, and R3 re-measures that decision. If R2 adds any CB, add its `l1_ledger.md` row with the sharing
  justification.

**Done when**:
- the 4 cells above pass, and `test_aten_unary.py` is green on every non-aligned shape for every supported
  (op, dtype), with zeros in the output padding;
- R1 and Phase-0 cells are still green;
- reading `square (1,128,16,128) f32` shows 2 KiB read per tile (faces 0–1), not 4 KiB;
- `verify_supported` is clean.

### [x] Refinement 3 — Speed up square (1,128,16,128) float32 (perf target 1)

**Type**: perf

**Goal**: the prompt's first perf target is q_norm's `pow(2)` in a Qwen3-0.6B prefill (28 per forward, the largest
unary call of a prefill): `square`, `(1, 128, 16, 128)`, float32, non_aligned, DRAM interleaved, the fixed HiFi4 +
fp32-DEST config. 512 tiles, each half padding (16 rows in faces 0–1).
- **Gate:** ≤ 12380 cycles (9.17 µs @ 1350 MHz) = 1.3× the 3 MiB floor (faces 0–1 read, whole tiles written) at
  446 GB/s.
- **References:** stock `ttnn.square` 15554 cycles (11.52 µs). Before R2, the whole-tile path measured 11.69 µs and
  the compute-stubbed floor 10.85 µs (387 GB/s).
- **The region:** DRAM-bound streaming with a writer that zero-fills 2 KiB per tile on the critical path. Relevant
  levers from `ttnn/ttnn/operations/examples/master.md` (several ⭐⭐ T2 / T1 knobs in one phase):
  - confirm the face-granular reads from R2 are engaged (2 KiB read per tile);
  - the writer zero-fill mechanism (op_design perf lamp: loopback per edge tile vs `fill_l1_range` vs a persistent
    zero page, i.e. whole-page writes per `tile_reorder`);
  - `bank_stagger` (each core starts on a different bank; 4–5 tiles/core);
  - co-tuning `MAX_BLOCK_TILES` / `BUFFER_DEPTH` / `READ_RELEASE_TILES` (knob-turns per the Blocking Model, using
    the catalog's `double_buffer` / `trid_double_issue` entries);
  - `sfpu_tile_scope` (`VectorMode::R` on tiles whose rows_valid ≤ 16) only if ablation shows compute exposed.
- No SUPPORTED change.

**Verifier notes**:
- Depends on R1 + R2 (the target's full contract: f32 + non_aligned). Optimize that exact cell, never a
  tile-aligned or bf16 stand-in.
- L1 ledger fold-in: a persistent zero page would be a new CB. Re-justify the ledger's "zero source — not a CB"
  decision with the measurement, and add the row.
- The prompt rule "speeding up one op MUST NOT slow the others" makes the other ops' variants part of the guard set.

**Done when**:
- measured device-ns on `square (1,128,16,128) f32` improves toward ≤ 12380 cycles (record SOL / measured / gap in
  `changelog.md`);
- the golden suite is green;
- there is no regression (> ~3%) across the config-spanning guard set: one representative > 32 tiles per kernel path
  × dtype × alignment. For example: neg bf16 (1,16,128,64) [exact `unary<>` path]; square bf16 (1,128,3072) [round
  chain]; square bf16 (4,8,128,256) [2 blocks, cb_depth 2]; square f32 (1,128,1024) [aligned f32]; neg int32
  (2,3,64,512) [int path]; a non-aligned bf16 shape such as neg (3,50,200).

**Outcome**: target `square (1,128,16,128)` f32 went from 9856–10043 ns (13306–13558 cycles) after R2 to a median of
8664 ns (11696 cycles; runs 8622–8861 ns). That is under the 12380-cycle gate and 1.23× the 3 MiB / 446 GB/s floor
(7.05 µs). Stock `ttnn.square` measured 11656 ns in the same session. Two levers made the difference:
- `EMPTY_FACES_FROM_ZERO_PAGE`: each edge tile's empty faces are written straight to DRAM from a persistent zero page,
  at the head of each block, so the writer streams from t ≈ 0. This removed the in-place zero and its barrier. Target
  9385 → 8642 ns in a same-session A/B, and −3 to −18% on every other non-aligned shape.
- `BANK_STAGGER`: neutral on the target, because 5 tiles per core already spread the start banks. It is kept on
  because it gives −4 to −11% at 3–4 tiles per core.

Now bound by the DRAM write stream. Cumulative ablation (ns): full 8664, writes-only 7495, reads-only 3348, sync-only
floor 0.67–0.83 µs. Compute is not exposed (within noise), so `sfpu_tile_scope` was not built. `MAX_BLOCK_TILES`,
`BUFFER_DEPTH` and `READ_RELEASE_TILES` are flat (±3%), so they stay at 8 / 2 / 1. The op moves 3 MiB at
≈ 400 GB/s, the same rate the reads-only stream reaches on its own. 2 MiB of writes alone run at only ≈ 300 GB/s on
NoC1. The next lever would put part of the write traffic on NoC0, which idles once reads land (≈ 3 µs): for example,
the reader issues the empty-face writes. I did not try it: the catalog's `noc_placement` measures writes on NoC0 at
2.5–4.8× slower, and it would give the reader a second NoC role.

### [x] Refinement 4 — op rsqrt, sqrt, reciprocal, exp, sigmoid, silu

**Goal**: add `rsqrt`, `sqrt`, `reciprocal`, `exp`, `sigmoid`, `silu` to `SUPPORTED["op"]`: every cell at once
(bfloat16 and float32 × tile_aligned and non_aligned; int32 × these is INVALID).
- **Compute variants** (one define each, per `op_design.md`'s variant table): `Rsqrt<Approx::Exact>`,
  `Sqrt<Approx::Exact>`, `Recip<>`, `Exp<Approx::Exact>`, `Sigmoid<>` (`sigmoid_tile` with
  `fast_and_approx = false`), and a thin struct over `silu_tile` / `silu_tile_init`. All in fp32 DEST with approx off.
- **bf16** goes through the existing round-once chain: `result_exact_in_input_format = false` for all six.
- **Tolerances:** float32 results within `helpers.TOLERANCES` (2^-22 relative for rsqrt / sqrt / reciprocal / exp;
  2^-21 for sigmoid / silu). bf16 is torch's value or the rounding of such a value.
- **Special values** in float32: `rsqrt(0) = inf`, `rsqrt(inf) = 0`, `reciprocal(0) = inf`, `exp(-inf) = 0`,
  `exp(100) = inf`, `exp(-120) = 0`, `sigmoid(±inf) = 0/1`, NaN for `sqrt(-1)` / `rsqrt(-1)`. bf16 leaves out the
  NaN cases.
- Cells moved xfail → pass (19):
  - LOOSE_CASES: rsqrt bf16 `_GRID`, sqrt bf16 (64,4096), reciprocal bf16 (1,128,1024), rsqrt f32 (1,128,16,1)
    [non_aligned], exp bf16 and f32 (1,16,128,128), sigmoid bf16 `_GRID`, silu bf16 (1,128,3072), silu bf16
    (1,1,3072) [non_aligned];
  - `test_special_values[rsqrt|sqrt|reciprocal|exp|sigmoid-float32|bfloat16]` (10);
  - plus the acceptance test's cells for these ops on all 9 shapes × 2 dtypes.

**Verifier notes**:
- No skill in the inventory covers new SFPU compute variants. Work from `op_design.md` (variant table, Key Risks:
  approximate helper defaults) and the prompt's precision table.
- Ordered before R5 for two reasons. It follows the prompt's Qwen3 order (rsqrt 113 calls per forward, silu 28).
  And R6 / R7's perf targets (rsqrt, exp, silu) can only run once these ops are supported, which is a true
  dependency for those perf slots.
- Depends on R2: two of its cells (rsqrt `(1,128,16,1)` f32, silu `(1,1,3072)` bf16) are non_aligned.
- silu / sigmoid / exp in bf16 are compute-bound (stock f32 silu ≈ 1850 cycles/tile vs ≈ 1190–1360 cycles of DRAM
  share per bf16 tile). Build them on the chain without extra per-tile work. R7 tunes silu; this refinement only has
  to be correct and not slower than the shared chain structure.
- Adding these variants must not change the instruction stream of neg / abs / relu / square.

**Done when**:
- the 19 cells pass, and `test_aten_unary.py` is green for every (op, dtype) of these six ops on all shapes;
- prior cells are still green;
- `verify_supported` is clean.

### [x] Refinement 5 — op cos, sin, tanh, gelu_tanh, gelu, erf, log

**Goal**: add `cos`, `sin`, `tanh`, `gelu_tanh`, `gelu`, `erf`, `log` to `SUPPORTED["op"]`: every cell at once
(bfloat16 and float32 × tile_aligned and non_aligned).
- **cos / sin:** an fp32 Cody–Waite range reduction ahead of `Cos<>` / `Sin<>`, valid to at least 40959 rad (Qwen3
  decode rotary angles; the stock fp32 sin/cos hold 1.19e-7 only up to |x| = 32000). Tolerance 2^-22 relative +
  2^-22 absolute.
- **gelu_tanh:** torch's tanh form in fp32 DEST (prompt MUST rule; never ttnn's FastLut gelu).
- **gelu:** the exact `gelu_tile<false>` via a thin struct. `Gelu<>` calls the fast/approx variant.
- **erf:** `Erf<Approx::Exact>` (the struct defaults to `Approx::Fast`).
- **tanh:** `Tanh<>`.
- **log:** `Log<Approx::Exact>`.
- **Special values:** `log(0) = -inf`, `log(inf) = inf`, `log(-1) = NaN` (f32), `log(1) = 0`, `tanh(±inf) = ±1`.
- **Cancellation tail:** gelu / gelu_tanh for x < -5 is bounded by xtol.
- Cells moved xfail → pass (13):
  - LOOSE_CASES: cos f32 (1,128,128) rotary, sin bf16 `_GRID`, sin f32 (1,1,128) rotary @ position 4095
    [non_aligned], tanh bf16 `_GRID`, gelu_tanh bf16 (1,128,3072), gelu_tanh f32 `_GRID`, gelu bf16 (3,50,200)
    [non_aligned], erf bf16 `_GRID`, log bf16 (1,16,128,128);
  - `test_special_values[log|tanh-float32|bfloat16]` (4);
  - plus the acceptance test's cells for these ops on all shapes.

**Verifier notes**:
- No skill in the inventory covers new SFPU compute variants or the range reduction. Work from `op_design.md`
  (variant table; Key Risks rows on approximate helper defaults and cos/sin range) and the prompt's precision table.
- This is the hardest generality refinement (range reduction, torch-form gelu_tanh). It still follows R4, because
  every op is an independent compute variant (no shared structure for it to build first) and R4 unblocks the perf
  slots.
- Depends on R2 (two non_aligned cells).
- Prompt rule re-arms: the gelu_tanh MUST rule. The verifier of this refinement checks the variant is the fp32 tanh
  form.
- gelu, erf and gelu_tanh in f32 come close to compute-bound (2080–2990 cycles/tile stock). Keep each op's variant
  isolated, so a heavy op never adds per-tile work to the light ones.

**Done when**:
- the 13 cells pass, and `test_aten_unary.py` is green for every (op, dtype) of these seven ops on all shapes;
- prior cells are still green;
- `verify_supported` shows 0 supported_fail / xpass_drift / xfail_wrong_mode, with SUPPORTED equal to TARGET on
  every axis.

### [x] Refinement 6 — Speed up the DRAM-bound float32 targets: exp (1,16,128,128) and rsqrt (1,128,16,1)

**Type**: perf

**Goal**: two of the prompt's gated perf targets. Both are data-movement bound at ≤ 3 tiles/core.
- **exp `(1,16,128,128)` f32** (attention scores): 256 tiles, 2 MiB.
  - Gate ≤ 8250 cycles (6.11 µs) = 1.3× the 446 GB/s floor. Stock `ttnn.exp` 9368 cycles.
  - About 1520 cycles/tile of exp vs ~2380–2730 of DRAM share; 3 tiles on the busiest core.
- **rsqrt `(1,128,16,1)` f32** (q_norm's column): 128 tiles of 16 values each.
  - Gate ≤ 4130 cycles (3.06 µs) = 1.3× the whole-tile floor. Stock `ttnn.rsqrt` 5498 cycles.
  - The values sit in face 0 (rows 0–15, column 0). Reading only that face lowers the floor to 1.28–1.47 µs.
  - Every tile is an edge tile, so the writer zero-fills 3 faces plus 15 column-tail elements × 16 rows per tile.
- Relevant levers from `ttnn/ttnn/operations/examples/master.md` (several ⭐ T1 / ⭐⭐ T2 knobs; no restructure):
  - the grid-synchronization lamp (at ≤ 2–3 tiles/core use `ceil(T / ceil(T / cores))` cores: same busiest-core
    load, less launch and setup);
  - face-0-only reads on the column shape (from R2's face-run machinery);
  - the writer zero-fill mechanism for mostly-padding tiles (the persistent zero page R3 measured);
  - `sfpu_tile_scope` (`c_skip` / `VectorMode` scoping to the meaningful face, only if compute shows up exposed);
  - `bank_stagger`.
- No SUPPORTED change.

**Verifier notes**:
- Depends on R4 (rsqrt and exp must be supported). Optimize the exact cells (f32, non_aligned / tile_aligned as
  stated), not proxies.
- Both targets are float32 in Qwen3 (HF upcasts), so the cells are the real config.
- Report also, with no gate: exp `(1,16,128,128)` bf16 (floor 2.05–2.35 µs; stock 5075 cycles) and cos
  `(1,1024,128)` f32 (128 tiles; stock 5469 cycles).
- Prompt rule: speeding up one op MUST NOT slow the others, so the guard set includes the other ops' variants.

**Done when**:
- measured device-ns improves on both target cells toward their gates (record SOL / measured / gap in
  `changelog.md`);
- the golden suite is green;
- there is no regression (> ~3%) across the config-spanning guard set: one representative > 32 tiles per kernel path
  × dtype × alignment, including R3's square f32 target and one cell of a compute-heavy R5 op.

**Outcome**: both targets are under their gates. Interleaved A/B medians, R5 knobs → R6 defaults:
- exp f32 `(1,16,128,128)`: 6668 → 5938 ns (8016 cycles; gate 8250; 1.26× the 4.70 µs SOL; stock 6215).
- rsqrt f32 `(1,128,16,1)`: 4063 → 2868 ns (3872 cycles; gate 4130; 1.22× the whole-tile floor; stock 3761).
- Report cells: exp bf16 −8.9% (5597 ns); cos f32 flat (3921).
- Guard set: within ±3% everywhere.

Levers kept:
- `SFPU_TILE_SCOPE`: rsqrt runs on face 0 only.
- `COLUMN_TAIL_STAGING`: ≤ 2 valid columns are staged instead of zeroed in place.
- `READ_LEAD_TILES` + `HEAVY_CORES_BOTTOM_WEST`: compute-heavy cells only.

Measured and parked: `GRID_SYNC_CORES` (cos +18%) and `EMPTY_FACES_BY_READER` (+5 to +37%).

What binds now:
- exp: its DM floor (compute stubbed 5.35 µs) plus ~0.5 µs of exp on the 3-tile cores. Next lever: `half_tile_units`
  (3 → 2.5 tile-equivalents). Not built: a deferred scheme-change, R7's lever.
- rsqrt: the NoC1 write stream (writes only ≈ full; 3 of every 4 KiB are zero-page faces). Next lever: one 4 KiB write
  per tile from a full-page staging template. Not tried: it gives up the empty faces' early issue for half the
  transactions, and the gate is already met.

### [x] Refinement 7 — Speed up compute-bound silu (1,128,3072) bfloat16

**Type**: perf

**Goal**: the prompt's silu target: Qwen3's MLP gate, `silu (1, 128, 3072)` bfloat16, 384 tiles (busiest core
4 tiles).
- **Gate:** ≤ 9326 cycles (6.91 µs) **with torch's rounding**, against stock `ttnn.silu` (which lacks the rounding).
  Also report the compute floor of this silu.
- **Why it is compute-bound:** float32 silu ≈ 1850 cycles/tile on one core, so the busiest core's 4 tiles take
  ≈ 7400 cycles before the rounding step and pipeline tail. The DRAM floor is only 4150–4760 cycles.
- **Region:** the compute kernel's per-tile SFPU work. Relevant levers from
  `ttnn/ttnn/operations/examples/master.md`:
  - Fuse the bf16 round-to-nearest-even into the op's own SFPU loop, so one SFPU element's init can be hoisted out
    of the per-tile loop. Phase 0 measured the two-element chain re-issuing both inits per tile (both program
    ADDR_MOD_6) plus a second SFPU pass.
  - The `half_tile_units` regime (op_design `deferred` row: the busiest core goes from 4 tiles to 3.5
    tile-equivalents, −12.5%; the unit refinement changes no CB, loop nest or helper call shape).
  - The `compute_fusion` / `compute_block_size` entries: multi-tile DEST windows, init once per kernel.
- One ⭐⭐⭐ T3-sized phase. Do not pack unrelated knobs in.
- No SUPPORTED change.

**Verifier notes**:
- Depends on R4 (silu supported).
- The bf16 MUST rule (one rounding to nearest even from float32) still holds. Any fused rounding must keep
  `test_round_half_to_even` and the golden silu cells green.
- Report also, with no gate:
  - decode silu `(1, 1, 3072)` bf16: 96 tiles of one row each; stock 4009 cycles. `sfpu_tile_scope`
    (`VectorMode::R` on edge tiles with rows_valid ≤ 16) halves its SFPU work.
  - gelu_tanh bf16 `(1, 128, 3072)`: today an 11-op, 139 µs composite in torch-tt. The same fused-rounding lever
    applies.

**Done when**:
- measured device-ns on `silu (1,128,3072) bf16` improves toward ≤ 9326 cycles, with the compute floor reported in
  `changelog.md`;
- the golden suite is green, with silu bf16 still torch-exact under the per-element rule;
- there is no regression (> ~3%) across the config-spanning guard set: one representative > 32 tiles per kernel path
  × dtype × alignment, and every other op's variant.

**Outcome**: target silu `(1,128,3072)` bf16 went from 8436–8538 to 6287–6381 ns. The median of ~6320 ns is 8530
cycles, under the 9326-cycle gate. Stock `ttnn.silu` measured 6560 ns in the same session, without torch's rounding.
Three levers did it:
- `FUSED_BF16_ROUND`: silu and the RNE in one SFPU loop. One element, so the init runs once per launch; no second
  pass; Cody–Waite constants in registers; a guard-free reciprocal via a finite overflow stand-in. Bit-identical to the
  chain on all 65536 bf16 inputs. −7.5%, then −2.2%.
- `HALF_TILE_UNITS`: the deferred `half_tile_units` regime, now built. The busiest core goes from 4 tiles to 7 halves.
- `READ_WINDOW_TILES = 2`: at most two units in flight per core. Without it, the grid-wide read burst after the lead
  landed each core's second unit 1.7 µs after its first, and compute starved ~0.9 µs. Halves alone gave −5%; halves
  with the window −19%.

Also measured: f32 silu −15%, decode silu −10% (silu joined `SCOPED_SFPU_OPS`), and exp bf16 `(4,8,128,256)` −17%. The
guard set is within ±3% noise.

Compute floor: the compute-only run is 5627 ns (7596 cycles), of which the SFPU work is ≈ 7 halves × 16 rows × ~58
cycles ≈ 4.8 µs. The op is now bound by the busiest core's silu dependency chain plus ~0.7 µs of fill and drain.

Next, not built:
- shorten the chain. Estrin polynomial, or a quotient-corrected division that could pay for a lower-degree exp. These
  change the arithmetic, so they need re-proving against 2^-21; this phase kept every change bit-identical.
- a 2-face datacopy/pack for half units.
- the same fused rounding for gelu_tanh bf16 (report cell, 9109 ns vs stock 8407). Out of this heading's silu scope.
