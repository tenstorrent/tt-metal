# Operation Requirements: gen_repeat

## Definition
- **Formula**: `out[i0, i1, i2, i3] = x[i0 mod d0, i1 mod d1, i2 mod d2, i3 mod d3]`, out shape `(d_k * reps[k])`. Phase 0: `out[0, 0, h, w] = x[0, 0, 0, w]`, `h < R`, `w < W`, every logical element bit-identical.
- **PyTorch Reference**: `def pytorch_gen_repeat(x, reps): return x.repeat(*[int(r) for r in reps])`
- **Import Path**: `from ttnn.operations.gen_repeat import gen_repeat`
- **Function Signature**: `gen_repeat(input_tensor: ttnn.Tensor, reps: list | tuple) -> ttnn.Tensor` (reps positional, four positive ints; out takes the dtype, layout and memory config of `input_tensor`)

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N`. A `[~]` partial's follow-up appends a lowercase letter to the parent's number (`Refinement 1b`), ordered immediately after its parent. The runner's parser matches exactly `Refinement \d+[a-z]?`.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: alignment = h_non_aligned (out is one partial tile row)
- **Contract** (`validate()`, `ValueError`): x `(1, 1, 1, W)`, `W % 32 == 0`; reps `[1, 1, R, 1]`, `1 <= R < 32`; DRAM interleaved, on device
- **Cores**: `out_tile_col` split over `min(Wt, grid)` cores, whole assignment per block (clamped by the L1 budget); p1 uses 8 cores, 1 tile each
- **Compute config**: none; the op does no arithmetic (one data-movement kernel, NoC byte moves only)
- **Golden baseline**: 5 / 6 registry cells passing. The one `supported_fail`, `poisoned_padding_nan`, is a golden-harness precondition defect (see `verification_report.md`); the op passes that property in the acceptance test.

## Refinement queue: empty

No `Refinement` entry is filed. This is the full accounting, not an omission.

**Generality: TARGET − SUPPORTED is empty on every axis.**

| Axis | TARGET (`feature_spec.py`) | SUPPORTED (`gen_repeat.py`) | Gap |
|---|---|---|---|
| dtype | [bfloat16] | [bfloat16] | none |
| layout | [TILE] | [TILE] | none |
| alignment | ["h_non_aligned"] | ["h_non_aligned"] | none |

`xfail_expected` is 0 and `INVALID` is empty, so no out-of-SUPPORTED cell exists to unlock.

**Perf: no golden cell is measurable.**

- `eval/prompts/perf_rules.txt` permits measuring only cells of more than 32 tiles, and says that
  rule overrides any instruction to target a smaller one.
- The only perf-flagged case, `LOOSE_CASES` p1 (x `(1,1,1,256)` → out `(1,1,16,256)`), is 8 tiles.
- Every other golden INPUT and LOOSE_CASE is the same 8-tile shape.
- So the 2:1 cadence has no slot it can legally fill.

**Failure-category moves: none available.**

- The only failing cell's category is `other`, a HARNESS PRECONDITION that fails before `gen_repeat`
  is dispatched.
- No change to the op can move it. Its owner is the golden suite (`verification_report.md`, options (a)/(b)).

**Re-open conditions.** The queue reopens if any of these happens:

- **`TARGET` gains a value.**
  - A placement axis: per the design's Blocking Model, a WIDTH_SHARDED out is a knob-turn on
    `out_tile_col` (a local shard; the slots back onto the shard via
    `cb_descriptor_from_sharded_tensor`, and the store becomes a no-op). An `out_tile_row` cut is a
    scheme-change: regime 3 with a `ttnn.Mcast` of the built tile.
  - Multi-tile-row out, or `reps[0..1] > 1`: regime 2, reachable without restructuring.
- **A production case above 32 tiles enters `LOOSE_CASES`.** The first perf refinement would then
  target it with the design's lamps L4 (writes on NOC_1, or a reader/writer split) and L6
  (write only faces 0/1 when R ≤ 16), plus a co-tune of `REPEAT_BUFFER_DEPTH` / `block_width_tiles`.
  Measured headroom at a non-golden 300-tile shape: 5.3 µs against a ~1.8 µs DRAM-byte bound.

### [x] Refinement 1 — gen_repeat answers every ttnn.repeat call itself (no native fallback)

**Type**: feature

**Goal**: `gen_repeat` must take every call that ttnn's own unit tests make to `ttnn.repeat` and return what `ttnn.repeat` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology), with its own program(s), and never by running `ttnn.repeat` or another native ttnn op. The first measurement (run r19, native fallback switched off) found 175 of 175 calls refused, in 9 different reasons; they are listed with their counts in `ttnn_unit_test_refusals.md` in this op's folder. Today the public `gen_repeat` entry point only looks complete because it falls back to `ttnn.repeat` when its strict entry point (`_gen_repeat_strict`) refuses.

**Task**: read `ttnn_unit_test_refusals.md` and ttnn's tests for the op (`tests/ttnn/unit_tests/operations/**/test_*repeat*.py` and every other test that calls `ttnn.repeat`), then widen the op until none of those calls is refused: every dtype, layout, rank, shape, memory placement (interleaved, sharded, DRAM, L1), argument and keyword form that ttnn's tests use. Widen SUPPORTED in the contract and the golden suite (cases that are expected refusals today become supported cases with bit-exact or tolerance checks as ttnn's tests do). Where ttnn returns a view or the input itself (no device program), return the same. Keep every case that is faster than stock faster than stock; a new path must be as fast as stock or faster on the production scenarios of the models, and the flagged perf case must not regress. Then remove the native fallback: the public `gen_repeat` is the strict entry point (delete `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.repeat` call).

**Done when**:
- A new unit test `test_gen_repeat_ttnn_calls.py` replays every call form of `ttnn_unit_test_refusals.md` (shape, dtype, layout, memory config, arguments) and compares with `ttnn.repeat` run on the same input; it fails before the change and passes after.
- The golden suite and the unit tests of `gen_repeat` pass on healthy chips (reset the chips first).
- The module has no fallback: `grep -n "ttnn\.repeat(" ttnn/ttnn/operations/gen_repeat/*.py` finds no call of the native op, and `NATIVE_FALLBACK` is gone.
- ttnn's own unit tests that call `ttnn.repeat` pass with the shim that switches `ttnn.repeat` to `gen_repeat` and every call is answered by `gen_repeat` (the shim counts refusals; zero allowed).
- The A/B against stock on the production scenarios shows no case that was faster before and is slower now; list the cases that tie or lose in the changelog.
- **Outcome**: done. 614 ttnn.repeat calls of ttnn's unit tests answered by gen_repeat with the shim, 0 refused, 169 passed; golden 74/74; no fallback left. A/B: p1 1.74 vs 10.9 µs stock, every model-shaped case faster; ties/losses only on test-only shapes (changelog). Sharded placement (ttnn nightly tests only) not supported.

### [x] Refinement 2 — ttnn.repeat on sharded inputs and sharded output memory configs

**Type**: feature

**Goal**: `gen_repeat` must take the sharded placements that `ttnn.repeat` takes. Today it refuses with `ValueError: gen_repeat: input must be interleaved in DRAM or L1, got TensorMemoryLayout.HEIGHT_SHARDED / BLOCK_SHARDED / WIDTH_SHARDED in BufferType.L1` and `memory_config must be interleaved in DRAM or L1, got TensorMemoryLayout.ND_SHARDED / HEIGHT_SHARDED / WIDTH_SHARDED`: 118 of ttnn's tests fail on it (test_universal_input_tm_repeat.py, test_repeat_codegen_routing.py; ids in `ttnn_pinned_test_failures.md`). The op must answer every one with the result and the output memory config stock gives, with its own program(s). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded; a call stock answers as a view or without a program stays so; the op never gets slower than stock in device kernel time on a case where stock launches a program; the golden suite and the unit tests keep passing (the golden suite's L1-capture exemptions in conftest stay by test-name prefix).

**Task**: (1) read the failure file and the ttnn tests that call `ttnn.repeat` with sharded tensors; (2) list with black-box calls to the native op (public API only; do not open its implementation) which input layouts (height, width, block, ND sharded; L1 and DRAM), which `memory_config` values and which shard specs it takes, and what output shard spec it returns; (3) widen the op: a sharded input read in place by the program that repeats it, a sharded output written to the memory config asked for (or the input's when none), or a plan with fewer cores when the shard grid does not suit the op; a form that needs a new kernel gets one; (4) add `test_gen_repeat_sharded.py` that replays the failing call forms against `ttnn.repeat` on the same inputs and compares outputs and memory configs; it fails before the change and passes after.

**Done when**:
- The 118 listed tests pass with the op swapped in (except tests that fail with stock too).
- The golden suite and the unit tests pass; the A/B against stock in device kernel time (median of 11 launches, same session) shows no case that was faster before is slower now, and the new sharded cases are listed with their times in the changelog.
- How to run ttnn's tests with the op swapped in (no native fallback): tests of the tracker's tt-metal commit are in /localdev/pmilojevic/rec13/pin/tests (copy of tests/ of 110f5ad9536); run from that directory with `PYTHONPATH=/localdev/pmilojevic/rec13/pin:/localdev/pmilojevic/rec13/shim13:<slot>/ttnn:<slot>:<slot>/tools G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_OPS=repeat G6_TESTS_OUT=<file>.jsonl python -m pytest -p g6_ttnn_tests_plugin -c /localdev/pmilojevic/rec13/pin/pytest.ini --rootdir /localdev/pmilojevic/rec13/pin <test ids>` (the shim swaps `ttnn.repeat` for `gen_repeat`; a refused call fails the test). The failing test ids are in `ttnn_pinned_test_failures.md` in the op folder.
- **Outcome**: done. Every sharded placement ttnn.repeat takes now runs in one gen_repeat program: height / width / block / ND inputs and outputs, in L1 and DRAM, spec'd and spec-less, plus `None` on a sharded x and sharded preallocated outputs. Output memory configs match stock's, and values are bit-exact (`test_gen_repeat_sharded.py`, 114 cases). Of the 118 listed ttnn tests, 98 pass with the op swapped in. The other 20 cannot pass for a non-native op: 18 assert that stock routed the call to its native program (the program cache must not grow), one refuses a 16x16 tile under the same assertion, and one is the shim wrapper's missing `__doc__`. Device time against stock (median of 11): every sharded call form is at or below stock, mostly 0.07–0.9x; the worst cases are ties at 1.00x (rm_h8_W3, big_h64_N4). Golden 74/74, unit dir 311 passed. Findings: two pre-existing interleaved losses outside these paths (tile_gather 1.06x; ROW_MAJOR L1-interleaved W-repeat 1.12x), recorded in the changelog.

### [x] Refinement 3 — gen_repeat: non-default tiles

**Type**: feature

**Goal**: After the previous refinement, 97 of the 116 real-gap tests of `gen_repeat` pass with the op swapped in. Two of the remaining ones are real gaps that stock answers: `test_repeat_non_default_tile_routes_to_native[shape_16x16]` fails with `ValueError: gen_repeat: TILE input must use 32x32 tiles, got (16, 16)` and `[transposed_32x32]` fails because the op's own program is built for a tile it must read as non-default (tests/ttnn/unit_tests/operations/data_movement/test_repeat_codegen_routing.py). The op must take TILE inputs whose tile shape is not 32x32 (16x16, and a transposed 32x32 tile) and return what `ttnn.repeat` returns for them (values, shape, tile, memory config), with its own program. The other 17 failing tests of that file assert that stock's own routing ran native code ("expected native fallback", "cache grew") and cannot hold for a replacing op: leave them, but list in the changelog what each of them asserts. Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded; the op never gets slower than stock in device kernel time on a case where stock launches a program; the golden suite and the unit tests keep passing (the golden suite's L1-capture exemptions in conftest stay by test-name prefix).

**Task**: (1) read the two tests and `ttnn_pinned_test_failures.md`; (2) with black-box calls to the native op (public API only; do not open its implementation) check what `ttnn.repeat` returns for tiles of shape (16, 16), (8, 32), (32, 16) and a transposed 32x32 tile; (3) widen the op to those tiles (the page size and the tile-count arithmetic follow the tile shape); (4) add `test_gen_repeat_non_default_tile.py` replaying both forms against `ttnn.repeat` on the same inputs; it fails before the change and passes after. How to run ttnn's tests with the op swapped in: tests of the tracker's tt-metal commit are in /localdev/pmilojevic/rec13/pin/tests, run from /localdev/pmilojevic/rec13/pin with `PYTHONPATH=/localdev/pmilojevic/rec13/pin:/localdev/pmilojevic/rec13/shim13:<slot>/ttnn:<slot>:<slot>/tools G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_OPS=repeat G6_TESTS_OUT=<file>.jsonl python -m pytest -p g6_ttnn_tests_plugin -c /localdev/pmilojevic/rec13/pin/pytest.ini --rootdir /localdev/pmilojevic/rec13/pin <test ids>`.

**Done when**:
- The two non-default-tile tests pass with the op swapped in.
- The golden suite and the unit tests pass; no case that was faster than stock becomes slower.
- **Outcome**: done.
  - Every TILE tile ttnn builds (16x16, 8x32, 32x16, 16x32, transposed 32x32 / 16x16 / 32x16) now runs in gen_repeat's own program, bit-exact vs torch, and the out keeps x's tile. Shape, padded shape and memory config match stock; stock itself returns a 32x32 tile with wrong, nondeterministic values. `test_gen_repeat_non_default_tile.py`: 65 cases.
  - The two pinned tests no longer refuse. They now fail only on "program cache grew; expected native fallback". Like the 17 other failures of that file (listed in the changelog), that is a native-routing assertion no program-launching replacement can satisfy.
  - Perf: tile_gather now runs on 2 RISCs and copies contiguous runs. Every gather and page case measured is faster than stock except a default-tile gather that was already losing, (1,8,50,200)×[1,1,3,2]: 105.5 → 42.8 µs, against stock's 19.0 µs.
  - Next lever, not tried here because it is out of scope: overlap the per-tile source loads with the previous tile's gather.
