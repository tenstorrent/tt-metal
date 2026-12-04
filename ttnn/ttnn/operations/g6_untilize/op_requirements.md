# Operation Requirements: g6_untilize

## Definition
- **Formula**: `out[b, r, w] = x[b, r, w]`, bit-identical for every uint32 pattern. `x` is TILE (32×32 tiles,
  faces TL, TR, BL, BR, row-major inside a face); `out` is a new ROW_MAJOR tensor of the same shape, dtype
  and placement (DRAM interleaved), with one page per row `(b, r)`.
- **PyTorch Reference**:
  ```python
  def pytorch_g6_untilize(input_tensor, *, use_multicore=True, sub_core_grids=None):
      return input_tensor.clone()
  ```
- **Import Path**: `from ttnn.operations.g6_untilize import g6_untilize`
- **Function Signature**:
  `g6_untilize(input_tensor: ttnn.Tensor, *, use_multicore: bool = True, sub_core_grids: ttnn.CoreRangeSet | None = None) -> ttnn.Tensor`.
  `use_multicore` must be `True` and `sub_core_grids` must be `None`; any other value raises `ValueError`.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N`. A partial's follow-up appends a lowercase letter to the parent's number (`Refinement 1b`) and is ordered immediately after its parent. The runner's parser matches exactly `Refinement \d+[a-z]?` in a `### [ ] … — …` heading.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [uint32]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: none. The spec forbids alignment, rank and size axes. Every rank-4
  uint32 TILE (32×32) DRAM-interleaved shape is handled; a probe of 15 ragged, large and multi-block
  configurations was bit-exact.
- **SUPPORTED op-specific axes**: none (`use_multicore=True` and `sub_core_grids=None` are fixed by the spec)
- **Cores**: one rectangle from `choose_core_rectangle(B·H, grid, CORE_LIMIT)`; production 8×4 = 32 cores,
  1 row each
- **Compute config**: none (data movement only, no compute kernel)
- **Golden baseline**: 6 / 6 passing. Verifier CLI: 2 supported_pass, 0 supported_fail, 0 xpass_drift,
  0 xfail_wrong_mode, 0 xfail_expected, 4 untagged regression tests (passed).

## Queue

No refinement entries are filed. Both halves of the queue are empty for a structural reason, not for
lack of review:

- **Generality.** `TARGET − SUPPORTED = ∅`: dtype {uint32} and layout {TILE} are both supported, and the
  golden suite has no `xfail_expected` cell.
- **Perf.** The only golden cell is the perf-flagged `LOOSE_CASES[0]` `(1,1,32,128)`, which is 4 tiles.
  `eval/prompts/perf_rules.txt` (injected into every perf refinement) limits measurement to cells of more
  than 32 tiles and overrides any instruction to target a smaller one. BB-22 forbids adding test shapes,
  and `feature_spec.py` is read-only. A perf entry on the flagged case would therefore have an unmeetable
  device-ns gate. A perf entry on any other shape would break both the flagged-case rule and BB-22.

The perf position and the unexplored levers from `op_design.md`'s perf lamps are recorded in
`verification_report.md` (Recommendations and Findings). They become queue material only if the tile
threshold is lifted for this op or the model trace becomes the measurement:

- `CORE_LIMIT` grid-sync sweep (knob-turn)
- `rows × tile_cols` split (knob-turn)
- fused single-kernel gather+store
- rectangle aspect / origin (`noc_placement`)

### [x] Refinement 1 — g6_untilize answers every ttnn.untilize call itself (no native fallback)

**Type**: feature

**Goal**: `g6_untilize` must take every call that ttnn's own unit tests make to `ttnn.untilize` and return what `ttnn.untilize` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology), with its own program(s), and never by running `ttnn.untilize` or another native ttnn op. The first measurement (run r19, native fallback switched off) found 981 of 981 calls refused, in 96 different reasons; they are listed with their counts in `ttnn_unit_test_refusals.md` in this op's folder. Today the public `g6_untilize` entry point only looks complete because it falls back to `ttnn.untilize` when its strict entry point (`_g6_untilize_strict`) refuses.

**Task**: read `ttnn_unit_test_refusals.md` and ttnn's tests for the op (`tests/ttnn/unit_tests/operations/**/test_*untilize*.py` and every other test that calls `ttnn.untilize`), then widen the op until none of those calls is refused: every dtype, layout, rank, shape, memory placement (interleaved, sharded, DRAM, L1), argument and keyword form that ttnn's tests use. Widen SUPPORTED in the contract and the golden suite (cases that are expected refusals today become supported cases with bit-exact or tolerance checks as ttnn's tests do). Where ttnn returns a view or the input itself (no device program), return the same. Keep every case that is faster than stock faster than stock; a new path must be as fast as stock or faster on the production scenarios of the models, and the flagged perf case must not regress. Then remove the native fallback: the public `g6_untilize` is the strict entry point (delete `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.untilize` call).

**Done when**:
- A new unit test `test_g6_untilize_ttnn_calls.py` replays every call form of `ttnn_unit_test_refusals.md` (shape, dtype, layout, memory config, arguments) and compares with `ttnn.untilize` run on the same input; it fails before the change and passes after.
- The golden suite and the unit tests of `g6_untilize` pass on healthy chips (reset the chips first).
- The module has no fallback: `grep -n "ttnn\.untilize(" ttnn/ttnn/operations/g6_untilize/*.py` finds no call of the native op, and `NATIVE_FALLBACK` is gone.
- ttnn's own unit tests that call `ttnn.untilize` pass with the shim that switches `ttnn.untilize` to `g6_untilize` and every call is answered by `g6_untilize` (the shim counts refusals; zero allowed).
- The A/B against stock on the production scenarios shows no case that was faster before and is slower now; list the cases that tie or lose in the changelog.
- **Outcome**: done. 1141 ttnn test calls are answered, 0 refused (2017 ttnn tests pass with the shim), and all
  966 recorded forms replay bit-exact against `ttnn.untilize`, except the padded shape of 2 ND→interleaved forms
  (see changelog). SUPPORTED dtype now holds uint32, int32, float32, bfloat16, bfloat8_b, uint16 and uint8.
  The fallback is gone. Regimes: `row_gather` (≤ 16 tiles, 4-byte), `tile_untilize`, and zero-copy `local_shard`.
  Production case `[1,1,32,128]` uint32: 1393 ns vs stock 2170 ns (Phase 0: 1601 ns). Remaining losses vs stock
  (non-production): bf16 `[1,1,32,8192]` 1.15×, local-shard bf16 hs×8 1.06× and ws×8 1.11×. Next levers, not
  tried here: a fused single-kernel local-shard path to find the ~160 ns fixed gap, and a width split of a single
  tile row that keeps ≥ 4-tile blocks.
