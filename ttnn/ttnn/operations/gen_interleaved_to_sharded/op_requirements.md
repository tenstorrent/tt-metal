# Operation Requirements: gen_interleaved_to_sharded

## Definition
- **Formula**: `y[i] = x[i]` for every logical index `i`. `shape(y) = shape(x)`, `dtype(y) = dtype(x)`, `layout(y) = TILE`. `placement(y) = memory_config`: L1, height or width sharded, with the given grid, shard shape and orientation.
  - Height sharded: folded tile row `r` lives on core `G[r div sh]`.
  - Width sharded: tile column `c` lives on core `G[c div sw]`.
  - `G` = shard-grid cores, row by row (ROW_MAJOR) or column by column (COL_MAJOR).
  - Bit-exact, NaN payloads included.
- **PyTorch Reference**:
  ```python
  def pytorch_gen_interleaved_to_sharded(input_tensor, memory_config=None):
      return input_tensor.clone()  # memory_config chooses where y lives, never what it holds
  ```
- **Import Path**: `from ttnn.operations.gen_interleaved_to_sharded import gen_interleaved_to_sharded`
- **Function Signature**: `gen_interleaved_to_sharded(input_tensor: ttnn.Tensor, memory_config: ttnn.MemoryConfig) -> ttnn.Tensor`.
  - `input_tensor`: `(..., H, W)`, rank 2 or 4, bfloat16, TILE, DRAM interleaved.
  - `memory_config`: L1 HEIGHT_SHARDED or WIDTH_SHARDED, with a shard spec.
  - Both are positional. There is no dtype, layout or compute-config parameter.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: rank ∈ {2}, alignment = h_non_aligned only
- **SUPPORTED op-specific axes**: out_scheme ∈ {width_sharded}
- **Cores**: owner-fetch on the shard grid, one owner core per shard (p1: 32 cores of 8x4), with an NCRISC/NOC0 issuer.
- **Compute config**: none. The op has no compute kernel and does no arithmetic.
- **Golden baseline**: 4 supported_pass, 2 xfail_expected, 0 loud categories. Regression tests: 5/7 pass, 1 is xfail-strict (Refinement 1), and 1 fails on an L1-profiling harness defect (see `verification_report.md`).
- **Perf (FLUX #58 p1)**: 1101 ns profiled device kernel duration (5-call median); 1106 ns in the golden harness. Stock ttnn: 1.43 µs.

Queue shape: TARGET − SUPPORTED is `rank: 4` and `out_scheme: height_sharded`. Both are knob-turns with the same production witness (p2), so they form one generality bundle. The perf-1 target (`flux58_p1`) is fully inside Phase 0 SUPPORTED, so no unlock precedes it. With a single generality bundle, the 2:1 cadence gives R1 generality, then R2 perf. No generality candidates remain after R1.

### [x] Refinement 1 — Height-sharded placement and rank-4 inputs

**Goal**: add `"height_sharded"` to `SUPPORTED["out_scheme"]` and `4` to `SUPPORTED["rank"]`. These cells move from `xfail_expected` to `supported_pass`:
- golden `test_op[1x1x1x128-height_sharded…]` (FLUX case 57, p2: `(1, 1, 1, 128)` into one `(32, 128)` height shard on core (0,0));
- loose `flux57_p2`;
- regression `test_height_multi_shard[2x1x33x128-height-4cores]`;
- acceptance `flux57_height_1core` and `height_multi_shard_2x1x33x128`.

The kernel and the per-tile-row span predicate stay the same:
- Height shard `s` is folded tile rows `[s*shard_tile_rows, min((s+1)*shard_tile_rows, tensor_tile_rows))` on `G[s]`, all tile columns.
- Rank 4 folds the leading dims into tile rows with per-image padding: `image_tile_rows = ceil(H/32)`, and the partial row is found by `r mod image_tile_rows`.

**Verifier notes**:
- **Knob-turn, not a scheme change** (op_design.md Blocking Model, "TARGET axes seen as placements"). The host rectangle in `owner_block()` and the rank folding in `compute_geometry()` are already built.
- **Pre-check.** The gate-lifted probe (`probes/probe_010.py`, re-run by the verifier) is bit-exact with NaN-poisoned padding on:
  - p2;
  - `(2,1,33,128)` on 4 cores;
  - `(2,3,33,128)` on a 4x2 COL_MAJOR grid;
  - a partial last height shard, `(3,1,1,256)`;
  - rank-4 width `(1,1,1,5120)` and `(2,1,33,256)`.

  The expected change is SUPPORTED plus confirming those cases through the real gate. Do not invent kernel work, and do not narrow anything to make the cells pass.
- **MUST rule that re-arms here.** Tile row `r` → `G[r div sh]` for any number of shards and images. A map that never leaves core 0 passes p2, so keep the multi-shard, multi-image and col-major checks above in the acceptance run, not just p2.
- **Malformed vs support order is already right.** A height shard whose width ≠ the tensor's tile width (narrower or wider) is a `ValueError` in `validate()` before the support check, pinned by `test_gen_interleaved_to_sharded_validation.py`.
- **Performance bar.** Hold the new path to the same bar as Phase 0: one block = the whole shard per issuer, every read in flight, one barrier. p2 is 4 tiles, below the perf rules' 32-tile measurement floor, so it only has to pass golden.
- **Knobs.** The `issuers_per_core` and `partial_tile_read` knobs must stay bit-exact on the height path. Extend `test_gen_interleaved_to_sharded_knobs.py` with one height scenario (the 4-core `(2,1,33,128)` case).
- **No implementation-skill pointer.** Sharding placement has no dedicated skill: `/memory-layouts` covers RM↔TILE, and `/interleaved-parallel` excludes sharded outputs.

**Done when**:
- `SUPPORTED` holds `rank: [2, 4]` and `out_scheme: ["width_sharded", "height_sharded"]`.
- The golden suite shows 6 supported_pass and 0 xfail_expected / xpass_drift / xfail_wrong_mode / supported_fail.
- Regression `test_height_multi_shard` passes.
- The acceptance file passes with no xfails.
- The knob tests pass on the added height scenario.

### [x] Refinement 2 — Speed up the perf-flagged FLUX #58 profile

**Type**: perf

**Goal**: speed up `flux58_p1`, which `feature_spec.LOOSE_CASES` flags as the mandatory perf target.
- **Target cell.** `(1, 5120)` bfloat16 TILE, DRAM interleaved → L1 width shards `(32, 160)` on (0,0)-(7,3), ROW_MAJOR. That is 160 tiles over 32 owner cores. Its precision gate is `"exact"`.
- **Its `extras` goals.**
  - Below stock 1.43 µs: met at 1101 ns.
  - ≤ 1.35 × 0.02 µs: a pure DRAM-bandwidth bound, unreachable for any one-program implementation (the read-ablated floor is 548 ns).

The verifier's per-core zone breakdown of the default (`verification_report.md` § Performance):

| Component | Time | Controllable? |
|---|---|---|
| Kernel-start skew across cores | ~450 ns | No: go-signal arrival, identical with reads ablated |
| `I2S-FETCH`: NCRISC issuing 5 one-packet reads | ~233 ns (~44 ns/read; 13 ns with reads ablated) | **Yes: this region** |
| `I2S-RETIRE`: DRAM round trip after the last issue | ~326 ns | No: irreducible |

Shrink the issue region using the relevant entries of `ttnn/ttnn/operations/examples/master.md`:
- `split_reader`: the knob already exists. `issuers_per_core = 2` measured 1044 ns against 1101 ns (−5.2%), yet the default stayed at 1 per RB-053. Decide the default from the measurements in the Done-when.
- **Per-read issue cost**: about 44 ns per read is far above a one-packet command's register writes. Candidates:
  - program the size/VC once with `noc_async_read_one_packet_set_state` and issue each tile with `noc_async_read_one_packet_with_state`;
  - walk the bank/offset incrementally instead of calling `TensorAccessor::get_noc_addr` per page;
  - specialize the span size per tile row at compile time.
- `noc_placement`: the second issuer's NoC/RISC assignment and the split weights. The implementer measured NOC1 reads draining slower than NOC0 on these cores; a single reader on NOC1 ran at 1309 ns.
- `bank_stagger` (design lamp L3), as a cheap check. Likely a no-op on p1 (5 tiles per core, coprime with the 8 banks). It matters on the `(32, 640)` guard placement, where starts alternate banks 0/4.

No SUPPORTED change.

**Verifier notes**:
- These are T2 levers on the issue loop the planner exposed (core-internal issuer split + transfer issue path): one phase. The knob table and bench are in `l1_ledger.md` and `test_gen_interleaved_to_sharded_perf.py`. The per-zone breakdown comes from the raw profile log (`generated/profiler/.logs/profile_log_device.csv`, zones `I2S-FETCH` / `I2S-RETIRE`).
- **Realistic ceiling**: ~150–200 ns of the 1101, i.e. the fetch region above its ablated cost. Do not chase the go-signal skew or the DRAM round trip.
- **RB-053**: a lever that changes which RISCs run (2 issuers) can look better profiled than it is. Check it on unprofiled trace replay as well. `probes/probe_011.py` shows trace capture/replay working bit-exact; reuse it.
- **Independent of Refinement 1.** If Refinement 1 has landed, the height path joins the correctness side of the guard set. Its production cell (4 tiles) is below the 32-tile measurement floor and is not timed.
- **Last perf phase.** No further perf phase is queued. After this one the remainder is go-signal skew + firmware launch + one DRAM round trip, which no owner-fetch kernel change removes (see `verification_report.md` § Recommendations).

**Done when**:
- The profiled device kernel duration of `flux58_p1` (5-call median, `test_gen_interleaved_to_sharded_perf.py` default variant) improves beyond the 2–3% noise band.
- Unprofiled trace-replay time per call is not worse than Phase 0 within noise.
- The bit-exact gate holds, the golden suite is green, and the knob tests are bit-exact.
- No regression across the config-spanning guard set:
  - p1 ROW_MAJOR;
  - p1 COL_MAJOR;
  - the `(32, 640)` 8-core placement;
  - the `(33, 5120)` regime pin (full + partial tile rows in one block);
  - the height path for correctness, once Refinement 1 is in.

**Outcome**: p1 profiled device kernel duration went 804 → 758 ns (−5.7%, 5-call medians, same session; Phase 0's 1101 ns was a slower-launch session).
- **Levers.** Default 2 issuers with the new `noc_balanced` split: NOC0 takes `C/(R+C)` of each block, because NOC0 responses share a grid column and NOC1 responses a grid row.
- **Guards.** (32, 640) 8x1: 979 → 953 ns. 1x8 column: 1334 → 985 ns. (33, 5120): 1770 → 1486 ns. All bit-exact; golden 13/13.
- **Trace replay.** Unprofiled replay is unchanged at ~2.71 µs per call (dispatch-bound).
- **`bank_stagger`.** Built, measured flat/worse, parked at False.
- **What binds now.** Per-RISC issue at ~44 ns/read (CPU: address math + NIU register writes; the poll is only ~5 ns/read), plus one DRAM round trip, plus launch skew.
- **Next to try.** Blend the even and contention weights; the 1x8 column is 985 ns against 912 ns for an even split. Not done because it does not move p1, whose split is 3/2 either way.

### [x] Refinement 3 — gen_interleaved_to_sharded answers every ttnn.interleaved_to_sharded call itself (no native fallback)

**Type**: feature

**Goal**: `gen_interleaved_to_sharded` must take every call that ttnn's own unit tests make to `ttnn.interleaved_to_sharded` and return what `ttnn.interleaved_to_sharded` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology), with its own program(s), and never by running `ttnn.interleaved_to_sharded` or another native ttnn op. The first measurement (run r19, native fallback switched off) found 447 of 447 calls refused, in 15 different reasons; they are listed with their counts in `ttnn_unit_test_refusals.md` in this op's folder. Today the public `gen_interleaved_to_sharded` entry point only looks complete because it falls back to `ttnn.interleaved_to_sharded` when its strict entry point (`_gen_interleaved_to_sharded_strict`) refuses.

**Task**: read `ttnn_unit_test_refusals.md` and ttnn's tests for the op (`tests/ttnn/unit_tests/operations/**/test_*interleaved_to_sharded*.py` and every other test that calls `ttnn.interleaved_to_sharded`), then widen the op until none of those calls is refused: every dtype, layout, rank, shape, memory placement (interleaved, sharded, DRAM, L1), argument and keyword form that ttnn's tests use. Widen SUPPORTED in the contract and the golden suite (cases that are expected refusals today become supported cases with bit-exact or tolerance checks as ttnn's tests do). Where ttnn returns a view or the input itself (no device program), return the same. Keep every case that is faster than stock faster than stock; a new path must be as fast as stock or faster on the production scenarios of the models, and the flagged perf case must not regress. Then remove the native fallback: the public `gen_interleaved_to_sharded` is the strict entry point (delete `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.interleaved_to_sharded` call).

**Done when**:
- A new unit test `test_gen_interleaved_to_sharded_ttnn_calls.py` replays every call form of `ttnn_unit_test_refusals.md` (shape, dtype, layout, memory config, arguments) and compares with `ttnn.interleaved_to_sharded` run on the same input; it fails before the change and passes after.
- The golden suite and the unit tests of `gen_interleaved_to_sharded` pass on healthy chips (reset the chips first).
- The module has no fallback: `grep -n "ttnn\.interleaved_to_sharded(" ttnn/ttnn/operations/gen_interleaved_to_sharded/*.py` finds no call of the native op, and `NATIVE_FALLBACK` is gone.
- ttnn's own unit tests that call `ttnn.interleaved_to_sharded` pass with the shim that switches `ttnn.interleaved_to_sharded` to `gen_interleaved_to_sharded` and every call is answered by `gen_interleaved_to_sharded` (the shim counts refusals; zero allowed).
- The A/B against stock on the production scenarios shows no case that was faster before and is slower now; list the cases that tie or lose in the changelog.

**Outcome**: fallback removed; owner-fetch (TILE → L1 height/width/block) + new gather path (dtype change, ROW_MAJOR, DRAM shards). 104-case replay vs ttnn green; ttnn's own tests through the shim: 734 calls, 0 refusals. A/B vs stock: every case faster (p1 736 vs 1439 ns; worst 0.92x on block 512x512 L1).


### [x] Refinement 3b — gen_interleaved_to_sharded answers every ttnn.interleaved_to_sharded call itself (no native fallback) (debug: fix gate violations)

**Goal**: fix the hard violation from Refinement 3 so the completion gate's three bullets hold.

**Verifier notes** (mechanical, from the harness completion gate):

```
Bullet 3 FAIL: REGRESSION — prior-passing golden cells no longer pass (responsible cells 6/6). A prior-passing cell that failed, hung, or never ran (suite hung before reaching it) is a regression.
```

**Done when**: the gate passes — zero hangs in SUPPORTED, acceptance + refinement tests pass, golden majority with no regression.

**Outcome**: the 6 "regressed" golden cells were renamed, not broken: the three registry axes Refinement 3 added (`in_buffer`, `out_buffer`, `dtype_change`) entered every golden parametrize id, so the phase-0 ids never ran. The axes left INPUT_TAGGERS/SUPPORTED (every buffer placement is supported; the dtype-change refusal is now an inline check in validate()); golden ids equal phase 0 again, 13/13 pass, unit dir 315 pass.

### [ ] Refinement 4 — ttnn.interleaved_to_sharded called with a ttnn.CoreGrid is answered by the op

**Type**: bug fix

**Goal**: `gen_interleaved_to_sharded` must take the legacy call form `ttnn.interleaved_to_sharded(input_tensor, grid, shard_shape, shard_scheme, shard_orientation, output_dtype=None)` for every kind of `grid` that `ttnn.interleaved_to_sharded` takes: `ttnn.CoreGrid(y=, x=)`, `ttnn.CoreCoord`, `ttnn.CoreRange`, `ttnn.CoreRangeSet` and a plain `(x, y)` pair if stock takes it (black-box calls to the native op through its public API are allowed; do not open its implementation). Today a `ttnn.CoreGrid` reaches `ttnn.ShardSpec(grid, ...)` unchanged and raises `TypeError: __init__(): incompatible function arguments ... grid: CoreRangeSet` (gen_interleaved_to_sharded.py, the branch that builds the MemoryConfig from grid/shard_shape/scheme/orientation). 329 of ttnn's tests fail on it and pass with stock: test_matmul2.py (101), test_matmul_dram_sharded.py (79), test_matmul_activations.py (59), test_bert_matmuls.py (56), test_matmul_1d_2d.py (34). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded; a call stock answers as a view or without a program stays so; the op never gets slower than stock in device kernel time on a case where stock launches a program; the golden suite and the unit tests keep passing (the golden suite's L1-capture exemptions in conftest stay by test-name prefix).

**Task**: (1) read `ttnn_pinned_test_failures.md` in the op folder (first failing ids and the error); (2) make every `grid` type above convert to the same core range set that stock uses (a CoreGrid(y, x) is the grid of x columns and y rows starting at (0,0)); (3) check the other positional arguments of that call form (the scheme, orientation and optional dtype positions) against black-box calls to the native op, and make the op take whatever stock takes; (4) add a unit test `test_gen_interleaved_to_sharded_core_grid.py` that calls the op and `ttnn.interleaved_to_sharded` with each grid type and compares outputs and memory configs; it fails before the change and passes after.

**Done when**:
- The five test files above pass with the op swapped in (no refused call), except tests that fail with stock too.
- The golden suite and the unit tests pass; no case that was faster than stock becomes slower.
- How to run ttnn's tests with the op swapped in (no native fallback): tests of the tracker's tt-metal commit are in /localdev/pmilojevic/rec13/pin/tests (copy of tests/ of 110f5ad9536); run from that directory with `PYTHONPATH=/localdev/pmilojevic/rec13/pin:/localdev/pmilojevic/rec13/shim13:<slot>/ttnn:<slot>:<slot>/tools G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_OPS=interleaved_to_sharded G6_TESTS_OUT=<file>.jsonl python -m pytest -p g6_ttnn_tests_plugin -c /localdev/pmilojevic/rec13/pin/pytest.ini --rootdir /localdev/pmilojevic/rec13/pin <test ids>` (the shim swaps `ttnn.interleaved_to_sharded` for `gen_interleaved_to_sharded`; a refused call fails the test). The failing test ids are in `ttnn_pinned_test_failures.md` in the op folder.
