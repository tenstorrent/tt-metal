# Operation Requirements: aten_typecast

## Definition
- **Formula**: `out[i] = holder(dst)( torch.to(src → dst)(x[i]) )` for every element. The rules:
  - float → float rounds to nearest even;
  - float → integer truncates toward zero;
  - integer → float rounds to nearest even, and to bfloat16 it goes through float32 (two roundings);
  - integer → narrower integer wraps in two's complement;
  - anything → bool is `x != 0`, written as 1.0 / 0.0 in bfloat16.

  Holders: float32 in FLOAT32; bfloat16, bool and float8_e4m3fn in BFLOAT16; int32, int64, int16, int8 and uint8 in
  INT32. The result must be exact: equal values, any NaN matching any NaN, and −0.0 equal to +0.0.
- **PyTorch Reference**:
  ```python
  def pytorch_aten_typecast(x: torch.Tensor, dst: str) -> torch.Tensor:
      # x has torch dtype src; the result is torch's x.to(dst), held in dst's holder
      return x.to(TORCH_DTYPE[dst]).to(HOLDER_TORCH[dst])  # eval/golden_tests/aten_typecast/helpers.py
  ```
- **Import Path**: `from ttnn.operations.aten_typecast import aten_typecast`
- **Function Signature**:
  ```python
  aten_typecast(
      x: ttnn.Tensor,                           # src's holder (float32 | bfloat16 | int32), TILE, DRAM interleaved
      *,
      src: str,                                 # "float32" | "bfloat16" | "float8_e4m3fn" | "bool" | "int64" |
                                                #   "int32" | "int16" | "int8" | "uint8"
      dst: str,                                 # the same nine names
      memory_config: ttnn.MemoryConfig = None,  # output placement, default DRAM interleaved
  ) -> ttnn.Tensor                              # x's shape, dst's holder, TILE, always a new buffer
  ```

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.
> **Per-axis SUPPORTED claims the whole square**: adding a value to `SUPPORTED["src"]` and `SUPPORTED["dst"]` claims every `(src, dst)` pair it forms with the values already there, not only the pairs the golden suite samples (25 of 81). A refinement is done only when every pair it newly claims is exact in the acceptance test. The checklist is the recipe table in `op_design.md` → "convert_block recipes".

### [x] Phase 0 — Core Implementation

- **SUPPORTED src**: [float32, bfloat16]
- **SUPPORTED dst**: [float32, bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: alignment ∈ {tile_aligned, non_aligned}
- **SUPPORTED op-specific axes**: none beyond src / dst
- **Recipes**:
  - `copy` (`compute_kernel_lib::copy<>`) for f32→f32, bf16→bf16 and bf16→f32;
  - `rne_bf16` (`compute_kernel_lib::typecast<>` → `Typecast<Float32, Float16_b>`) for f32→bf16.
- **Cores**: full grid. Contiguous ranges of the flattened tile axis go over the fewest cores that reach the
  full-grid makespan (96 cores at 384 tiles, 108 at 4096). There is one kernel binary per RISC, and every per-core value
  is a runtime arg.
- **Blocking knobs**: `MIN_TILES_PER_CORE = 1`, `BLOCK_TILES_CAP = 32`, `BUFFER_DEPTH_BLOCKS = 2`. Each is a single
  host source in `aten_typecast_program_descriptor.py`.
- **Compute config**: hard-coded HiFi4 with `fp32_dest_acc_en=True`, and `UnpackToDestFp32` on `cb_input_tiles` for
  Float32 / Int32 input. The signature has no `compute_kernel_config`, by contract.
- **Golden baseline**: 8 / 35 cells passing (`supported_pass` 8, `xfail_expected` 27; 0 loud), per
  `verifier_results/verifier_report.json`. Exact (0 ULP) on every supported pair.

### [x] Refinement 1 — int32 source and destination

**Goal**: add `"int32"` to `SUPPORTED["src"]` and to `SUPPORTED["dst"]`. That claims the {float32, bfloat16, int32}²
square, with these new recipes on the existing `convert_block` slot:

| Pair | Recipe |
|------|--------|
| float32 / bfloat16 → int32 | `trunc`: toward zero, via `Typecast<Float32, Int32>` on the fp32 DEST value |
| int32 → float32 | `i2f`: round to nearest even, via `Typecast<Int32, Float32>` |
| int32 → bfloat16 | `i2f` + `rne_bf16`: two chain elements, torch's two roundings |
| int32 → int32 | `copy`: raw Int32 bits straight to DEST through `UnpackToDestFp32`, already wired for Int32 input |

This moves these cells from `xfail_expected` to passing:

- golden `test_op_loose` at `(2, 3, 64, 512)` for float32→int32, bfloat16→int32, int32→float32 and int32→bfloat16;
- golden `test_op_loose` at `(3, 50, 200)` for int32→bfloat16;
- `test_regression.py::test_round_half_to_even[int32-bfloat16]` and `[int32-float32]`;
- `test_regression.py::test_to_integer[float32-int32]` and `[bfloat16-int32]`.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- **Skill scope.** The skill covers the Int32 holder's CB format and the `UnpackToDestFp32` decision: Int32 input must
  reach DEST with raw bits, checked at ±2^31.
- **Kernel work beyond the skill.** The recipes are new chain elements in the compute kernel. The skill's "zero kernel
  changes" pass condition does not apply here.
- **Order.** This refinement goes first because R2 and R4 reuse `trunc` and `i2f` (a true dependency).
- **Recipe ids.** They live only in the host table `_RECIPE_IDS`, and the kernel reads them as named CT args. Add each
  recipe there, then add one `if constexpr` branch.
- **Two SFPU typecasts in one chain.** In `i2f`+`rne_bf16`, both inits program LREG12–14
  (`ckernel_sfpu_typecast.h:599-605`), so each element's init must be re-emitted per DEST group. Check this on
  `(3, 50, 200)` and on the tie cases.
- **MUST rule.** Never use `Typecast<Int32, Float16_b>`: it rounds once, ties away from zero (257 → 258), which breaks
  the prompt's MUST rule.
- **Block structure.** Keep one chain call per block. A recipe never adds a CB or a per-tile handshake.

**Done when**:
- every cell listed above passes;
- all 9 pairs of {f32, bf16, int32}² are exact in the acceptance test, on aligned, non-aligned, rank-1 and multi-block
  shapes;
- `verify_supported` shows 0 `supported_fail`, `xpass_drift` and `xfail_wrong_mode`.

### [x] Refinement 2 — int64, int16, int8, uint8 and bool

**Goal**: add `"int64"`, `"int16"`, `"int8"`, `"uint8"` and `"bool"` to `SUPPORTED["src"]` and to
`SUPPORTED["dst"]`. That claims the 64-pair square over {float32, bfloat16, int32, int64, int16, int8, uint8, bool}.
The recipes follow `op_design.md`'s table:

| Recipe | Element map | Used for |
|--------|-------------|----------|
| `wrap16` | `(v << 16) >>arith 16` | conversions to int16 |
| `wrap8` | `(v << 24) >>arith 24` | conversions to int8 |
| `wrapu8` | `v & 0xFF` | conversions to uint8 |
| `trunc` + `wrap*` | truncate, then wrap | float → narrow integer |
| `nonzero_f` | integer test on the magnitude bits, so NaN → 1 and −0.0 → 0; written as Float16_b 1.0 / 0.0 | float → bool |
| `nonzero_i` | `v != 0`, written as Float16_b 1.0 / 0.0 | integer → bool |
| `i2f` (+ `rne_bf16`) | integer → float32 (then → bfloat16) | narrow integer → float |
| `copy` | identity | same-holder pairs that keep every value (int64 ↔ int32, int8 → int16, bool → bfloat16, …) |
| `trunc` | truncate toward zero | bool → integer |

This moves these cells from `xfail_expected` to passing:

- golden `test_op_loose` at `(2, 3, 64, 512)` for int32→int16, int16→int8, int8→uint8, uint8→int8, int64→bool,
  bool→float32, bfloat16→int64 and int64→int32;
- golden `test_op_loose` at `(1,)` for int64→float32;
- `test_regression.py::test_to_integer[int32-int8]` and `[int32-uint8]`;
- `test_regression.py::test_bool_and_float8_edges[float32-bool]` and `[bfloat16-bool]`.

**Verifier notes**:
- **Verifier-authored.** No skill in the inventory covers custom SFPU integer chain elements.
- **Dependency.** This refinement depends on R1: float → narrow int needs `trunc`, and narrow int → float needs `i2f`.
- **Building the elements.** Build the wraps and nonzero tests as DEST-only chain elements (derive
  `UnaryOp<Derived, Slot>`, `chain.inl:634-649`), or wrap the existing LLK APIs in `api/compute/eltwise_unary/shift.h`
  and `bitwise.h`. They compose in DEST after `trunc`, with no intermediate CB.
- **Do not use `Nez<>` for `nonzero_f`.** The design rejected it: its float compare does not guarantee torch's NaN and
  −0.0 rule.
- **`src` only selects a shortcut.** It may pick a cheaper recipe (int8 → int16 is a `copy`), but it never changes a
  result.
- **No new holders.** Every R2 value sits in a holder R1 already handles (INT32, or BFLOAT16 for bool). This is
  recipe-only work.
- **Why this is not bundled into R1.** The prompt and `feature_spec.py` gate R1 and R2 separately (by cell labels and
  numerics items). R2's five custom elements are a full pass of work on their own.

**Done when**:
- every cell listed above passes;
- all 64 pairs of the square are exact in the acceptance test on at least one aligned and one non-aligned shape;
- `verify_supported` is clean.

### [x] Refinement 3 — Speed up the Qwen3 prefill casts (bfloat16 ↔ float32)

**Type**: perf

**Goal**: meet the prompt's Performance targets for torch-tt on ttnn's Qwen3-0.6B prefill casts, bfloat16 → float32
and float32 → bfloat16.

| Shape | Tiles | Target | Phase 0 (bf16→f32 / f32→bf16) |
|-------|-------|--------|-------------------------------|
| (1, 128, 3072) | 384 | ≤ 6.9 µs both ways (within 1.3× of the 446 GB/s floor) | 8.32 / 7.63 µs |
| (1, 128, 1024) | 128 | below stock: 3.11 µs bf16→f32, 3.19 µs f32→bf16 | 3.21 / 3.17 µs |

Both shapes are golden LOOSE_CASES with more than 32 tiles. No `LOOSE_CASES` entry carries an `attention:` perf flag,
so the region comes from the prompt's Performance section.

**Diagnosis** (measured, `verification_report.md` → Performance):
- Each core owns one block of 4 or 2 tiles, so read → convert → write run in sequence on every core.
- The writer is the long pole. At (1, 128, 3072) bf16→f32, BRISC takes 8.30 µs against 3.28 µs for NCRISC and 3.50 µs
  for TRISC2.
- Knob-only turns do not reach the target. With the Phase 0 reader (one read barrier per block before the next
  reserve), finer blocks are 6–60% slower, and fewer cores (`MIN_TILES_PER_CORE` 4 / 8) are slower at 128 tiles.

**Lever**: overlap inside a core's assignment, in the kernels:
1. Issue all of the core's reads up front, and retire them per block with transaction-id barriers, so compute starts
   on the first block while the rest are in flight.
2. Have compute publish its output per DEST group, so the writer starts after the first group.
3. Then co-tune `BLOCK_TILES_CAP`, `BUFFER_DEPTH_BLOCKS` and `MIN_TILES_PER_CORE` on the new pipeline. Blocks stay
   whole tiles at minimum.

Use the relevant patterns in `ttnn/ttnn/operations/examples/master.md`:
- `trid_double_issue` and `double_buffer` are the main ones;
- `bank_stagger` (1.04–1.07× at one block per core) is secondary;
- the grid-synchronization lamp (core count against launch skew and trace dispatch) is in `op_design.md` → Perf lamps.

No SUPPORTED change.

**Done when**:
- **Speed.** Measured device kernel time (Tracy `DEVICE KERNEL DURATION`, production mode, at least 2 runs) is
  ≤ 6.9 µs at (1, 128, 3072) in both directions, and below 3.11 / 3.19 µs at (1, 128, 1024).
- **Correctness.** The golden suite stays green and exact.
- **No regression beyond the ~5% noise** on the config-spanning guard set. That is one representative per kernel path
  × alignment × placement:
  - the `copy` recipe (f32→f32), the widening `copy` (bf16→f32) and `rne_bf16`;
  - one R1 and one R2 recipe at `(2, 3, 64, 512)`;
  - non_aligned `(3, 50, 200)`;
  - multi-block `(1, 1, 2048, 2048)`;
  - an L1-interleaved output.
- **Reporting.** The trace-replay time per call is reported next to the device time, and changelog.md records SOL /
  measured / gap, as the prompt asks.

**Outcome**:
- **Measured** (device kernel µs, BH p150b, two runs each):
  - (1, 128, 3072): 8.48 → 5.79 / 6.04 bf16 → f32, and 7.89 → 6.24 / 6.59 f32 → bf16. Target ≤ 6.9 met;
    1.09–1.24× of the 446 GB/s floor.
  - (1, 128, 1024): 3.16 → 2.31 / 2.33 and 3.19 → 2.62 / 2.73, below stock.
  - Trace replay per call: 8.71 / 7.93 → 6.68 / 6.81 at 3072, and 4.76 / 4.75 → 4.78 / 4.77 at 1024 (flat,
    dispatch-bound).
  - Guard set: no regression beyond noise. R1 / R2 recipes are 10–35% faster, and L1 output 20–34% faster.
- **Levers.** A trid reader with all reads up front, one chain call per core with per-block (DEST-group) sync, bank
  stagger, and a bank-affinity permutation of ranges inside the row-major core set. The last two are the big wins.
- **Bound now.**
  - bf16 → f32: the fp32 write stream.
  - f32 → bf16: the fp32 read stream plus the `rne_bf16` SFPU tail (~1.3 µs per 4 tiles).
  - 1024 in trace: dispatch for 64 cores.
- **Next.**
  - The packer-rounding lever for f32 → bf16. Not taken: targets are met, and the design forbids relying on the packer
    until the tie-to-±inf case is proven.
  - A core count that depends on recipe cost: `MIN_TILES_PER_CORE = 4` measured −22–31% per traced call, but +7–69%
    device time at (3, 50, 200).
  - Dual-NoC splitting (`DM_DYNAMIC_NOC`) was measured +50% and rejected.

**Verifier notes**:
- **Cadence and dependencies.** This is the third slot on the 2:1 cadence. Its whole config contract (bf16 ↔ f32, TILE,
  DRAM interleaved, the fixed fp32-DEST config) has been in SUPPORTED since Phase 0, so R1 and R2 do not gate it.
- **Keep R1/R2 exact.** It runs after them and must keep their recipes exact. The restructure belongs in `load_block`,
  `store_block` and the chain's push policy; the recipe slot stays untouched.
- **Drivers.** Use `test_aten_typecast_perf.py`, and `test_aten_typecast_knob_sweep.py` (opt-in:
  `ATEN_TYPECAST_KNOB_SWEEP=1 scripts/run_safe_pytest.sh --profile …`). The sweep also checks every knob setting for
  exactness.
- **CB ring closure.** A per-DEST-group push changes the push quantum. CB capacity must stay a multiple of it
  (`op_design.md` → Mechanism caps, CB ring closure).
- **Trid pitfall.** Read the `trid_double_issue` README before writing the trid reader: the CB write pointer lags the
  blocks in flight.
- **Packer-rounding lever (last resort).** Dropping the SFPU `rne_bf16` in favor of the packer's Float32 → Float16_b
  rounding is allowed only if `test_round_half_to_even[float32-bfloat16]` stays exact, including the tie to ±inf. The
  design's risk table forbids relying on the packer, so try this lever last.

### [x] Refinement 4 — float8_e4m3fn source and destination

**Goal**: add `"float8_e4m3fn"` to `SUPPORTED["src"]` and to `SUPPORTED["dst"]`, completing all 81 pairs.

The new recipe is `e4m3`: f32 → the float8_e4m3fn grid, round to nearest even, held as fp32 and then packed exactly to
Float16_b. It is integer arithmetic only (`op_design.md` → `e4m3`). Its rules:
- normals keep 3 mantissa bits;
- the subnormal grid below 2^-6 is multiples of 2^-9;
- magnitudes of 2^-10 or less give 0;
- 464 gives 448.

It also composes as `i2f`+`e4m3` for integer sources. Float8 sources sit in BFLOAT16, so float8 → anything reuses the
bf16-holder recipes: `copy`, `trunc`(+`wrap*`) and `nonzero_f`.

This moves these cells from `xfail_expected` to passing:
- golden `test_op_loose` at `(2, 3, 64, 512)` for float32→float8_e4m3fn, bfloat16→float8_e4m3fn,
  int32→float8_e4m3fn and float8_e4m3fn→float32;
- `test_regression.py::test_bool_and_float8_edges[float32-float8_e4m3fn]`.

**Verifier notes**:
- **Verifier-authored.** No skill covers a custom rounding element.
- **Dependencies.** This refinement depends on R1 (`i2f` for int32 → float8) and R2 (`wrap*` for float8 → narrow int,
  and `nonzero_f` for float8 → bool). With per-axis SUPPORTED, adding float8 claims those pairs too.
- **Integer arithmetic only.** Do not use a float magic-number add, whose rounding depends on the SFPU adder mode and
  drops sticky bits.
- **Regression list as acceptance.** The design's list is: 2^-10 → 0, 3·2^-10 → 2^-8, 248 → 256, 464 → 448, plus the
  ties at 400 → 384 and 432 → 448.
- **Untested inputs.** Inputs above 464 (torch gives NaN) are not tested.

**Done when**:
- every cell listed above passes;
- every pair with float8_e4m3fn on either side is exact in the acceptance test;
- `verify_supported` shows SUPPORTED == TARGET with no loud category.

### [x] Refinement 5 — Speed up large tensors (multi-block cores)

**Type**: perf

**Goal**: the multi-block regime, where cores hold more than 32 tiles each on the full grid. The measured shape is
`(1, 1, 2048, 2048)`: 4096 tiles, 38 per core over 108 cores. A longer-sequence prefill cast such as `(1, 2048, 3072)`
lands in the same regime.

| Direction | Phase 0 | SOL (25.2 MB at 446–512 GB/s) | Gap |
|-----------|---------|-------------------------------|-----|
| bf16 → f32 | 71.0 µs | 49–56 µs | 1.27–1.45× |
| f32 → bf16 | 60.7 µs | 49–56 µs | 1.08–1.24× |

**Diagnosis**:
- The block knobs are swept and give no real win. `BLOCK_TILES_CAP` 8–64 × `BUFFER_DEPTH_BLOCKS` 2–3 are all within
  ±5% of Phase 0, except cap 64, which is about 7% slower for f32 → bf16.
- In bf16 → f32 the writer is the long pole: BRISC 71.0 µs against NCRISC 30.1 µs. Float32 output is written at about
  236 GB/s, against bf16 reads at about 280 GB/s.
- In f32 → bf16 the reader is the long pole (NCRISC 53.7 µs).

So the lever is the DRAM transfer pattern, not the block size. Relevant entries in
`ttnn/ttnn/operations/examples/master.md`:
- `bank_stagger`: contiguous ranges walked in the same order line up on the banks; rotate each core's starting page,
  for both the write and the read stream.
- `trid_double_issue`: keep transfers in flight across the per-block wait. The writer's per-block
  `noc_async_writes_flushed` is the write-side analogue.
- `split_reader`: only if a data-movement RISC is shown to be issue-bound.
- `noc_placement`.

No SUPPORTED change.

**Done when**:
- **Speed, or a recorded ceiling.** Either measured device kernel time at `(1, 1, 2048, 2048)` improves beyond noise
  (more than 5%) in the direction the lever targets without regressing the other direction, or `/perf-ceiling-dm`
  shows both directions already at the data-movement ceiling and changelog.md records that measurement as "no
  headroom".
- **Correctness.** The golden suite stays green and exact.
- **No regression** across the config-spanning guard set, including R3's prefill targets and one representative of
  each recipe family.

**Outcome**:
- **Measured** at `(1, 1, 2048, 2048)` (device kernel µs, BH p150b, R4 ↔ R5 alternated in one session):
  - bf16 → f32: 69.5 → 59.3 (median of 3), −14.6%.
  - f32 → bf16: 60.2 → 60.2, unchanged.
  - Equal-page pairs: −8 to −9% (f32 → f32 85.3 → 77.3).
  - `(1, 2048, 3072)` bf16 → f32: 102.5 → 87.8.
  - Guard set within noise.
- **Lever.** Ranges are cut from the pages grouped by DRAM column (`RANGE_ORDER = "dram_column"`, multi-block regime
  only), so a core's NoC routes no longer cross between the DRAM columns. The write stream alone went 55.9 → 39.2 µs.
- **Bound now.** DRAM, in both directions. The full time is about reads alone plus writes alone, at ~416–430 GB/s
  (81–84% of spec), which is 1.04–1.24× of the 49–56 µs SOL.
- **Next.**
  - Dynamic chunk claiming, to even out the 3–5× per-core finish spread from unfair NoC arbitration. It needs a NoC
    fetch-and-add, which the dataflow API does not expose.
  - Bank-dedicated DRAM reader / writer cores feeding compute cores, the tech report's 92% recipe.
  - Both are scheme changes, so neither was taken here. A writer trid ring was not built: the write stream alone is
    already at the DRAM rate.

**Verifier notes**:
- **Cadence.** This is the fifth slot on the 2:1 cadence. After R4 no generality candidates remain, so any later
  phases are perf only.
- **Baseline.** R3's pipeline, whatever it ships, is this refinement's baseline.
- **Confirm headroom first.** Run `/perf-ceiling-dm` at this shape before choosing a lever. If it shows the write (or
  read) stream already at the ceiling, record "no headroom" in changelog.md and close this refinement rather than
  forcing a lever.
