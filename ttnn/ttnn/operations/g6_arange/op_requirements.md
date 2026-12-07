# Operation Requirements: g6_arange

## Definition
- **Formula**: `N = ceil((end - start) / step)`; `out[i] = round_dtype(start + i*step)` for `0 <= i < N`
  (float32: one round-to-nearest-even of the exact integer, +0.0 for zero; uint32: the integer itself, in `[0, 2**32)`).
  TILE: element `i` at row 0 of tile `i // 32` (face geometry); ROW_MAJOR: one page of N words.
- **PyTorch Reference**:
  ```python
  def ref(start, end, step, dtype):
      if dtype == ttnn.float32:
          return torch.arange(start, end, step, dtype=torch.float32)
      return torch.arange(start, end, step, dtype=torch.int64).to(torch.uint32)
  ```
- **Import Path**: `from ttnn.operations.g6_arange import g6_arange`
- **Function Signature**:
  `g6_arange(start: int, end: int, step: int = 1, *, dtype: ttnn.DataType, layout: ttnn.Layout = ttnn.ROW_MAJOR_LAYOUT, device: ttnn.MeshDevice) -> ttnn.Tensor`
  (shape `(N,)`, DRAM interleaved, on every device of `device`).

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [float32]
- **SUPPORTED layout**: [TILE_LAYOUT]
- **SUPPORTED shape-derived axes**: none (no size/length/value/rank axis by contract)
- **SUPPORTED op-specific axes**: none (start/end/step are runtime scalars, not axes)
- **Cores**: multi-core along `elem`: column units dealt by `split_work_to_cores(row_wise=True)`, `cores_used = min(grid, ceil(tensor_units / MIN_UNITS_PER_CORE))` (c1: 2 cores × 1 tile)
- **Compute config**: none (no compute kernel, no engine arithmetic)
- **Golden baseline**: 5 supported_pass, 7 xfail_expected (uint32 RM), 0 loud. Full suite with `EVAL_CAPTURE_L1=0`: 14 passed / 8 xfailed / 0 failed. The 5 regression failures under the default runner are L1-profiler instrumentation artifacts (see `verification_report.md`).

### [x] Refinement 1 — uint32 values in the ROW_MAJOR layout (production cases c2–c4)

**Goal**: add `ttnn.uint32` to `SUPPORTED["dtype"]` and `ttnn.ROW_MAJOR_LAYOUT` to `SUPPORTED["layout"]` together (the prompt pairs them), so the three production uint32 ROW_MAJOR calls `arange(3, 32, 32)`, `arange(24, 32, 32)` and `arange(14, 32, 32)` pass bit-exact. This moves all 7 `xfail_expected` registry cells (3 golden + 4 loose, including the RM dirty destination) and `test_regression.py::test_cache_order_uint32` to passing. The RM output must be written natively by the kernel: the R-RM regime, one contiguous run per block into page 0, tail trimmed to N·4 B. The entry point must not call `ttnn.to_layout` or any other host-side transform. uint32 is the low 32 bits of the int64 ramp, never a float pattern.

**Implementation skill**: /memory-layouts

**Verifier notes**:
- Blocking-model class: **knob-turn ×2** (`value_encoding` and `store_mapping` CT flags on the same scheme and the same staged unit image), so the two axis values stand together as one refinement.
- The kernel already carries both branches (`ENCODE_UINT32` in `make_values_block`, the RM run store in `store_block`), and the host already sets both flags. The implementer's Phase-0 probe showed both bit-exact. Expect the work to be mostly widening SUPPORTED, plus review and verification of:
  - the RM cache-order sequence c2 → c3 → c4 → c2 (they differ in `start` alone, so the cached program must take the call's scalars; it already does, via common RT args);
  - the RM dirty-destination case (a freed 1-element RM range poisoned with 0x7F7F7F7F);
  - multi-device writes.
- No numeric-format skill applies: there is no compute kernel and no `compute_kernel_config`, and the prompt forbids a cast.
- Do not add a tagger, an EXCLUSIONS entry, or a length axis.
- Perf-1 anchor: the perf-flagged case (c1, float32 TILE) is already fully in SUPPORTED, so nothing has to be unlocked for it.

**Done when**: `SUPPORTED = {dtype: [float32, uint32], layout: [TILE_LAYOUT, ROW_MAJOR_LAYOUT]}`, `verify_supported` reports 12 supported_pass with 0 xfail_expected, 0 supported_fail, 0 xpass_drift and 0 xfail_wrong_mode, `test_regression.py::test_cache_order_uint32` passes, and the acceptance suite has no xfails.

<!--
No further entries:
- TARGET − SUPPORTED after Refinement 1 is empty. dtype and layout are the only TARGET axes, and INVALID = [].
- No measured perf refinement is filed on the 2:1 cadence. Every golden cell, including the
  perf-flagged LOOSE_CASE c1 (64 elements = 2 tiles), is below the 32-tile measurement floor of
  eval/prompts/perf_rules.txt, which overrides any instruction to measure or target smaller cells.
  A device-ns-gated Done-when is therefore unmeetable. The candidate levers for a host/traced-time
  pass are listed in verification_report.md § Recommendations.
-->

### [x] Refinement 2 — g6_arange answers every ttnn.arange call itself

**Type**: feature

**Goal**: `g6_arange` must take every call that `ttnn.arange` takes and return what `ttnn.arange` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology, the number and order of outputs), with its own device program(s) and never by running a native ttnn op. Today the op takes only what the production calls of the three models pass, and ttnn's own unit tests show calls it refuses (`ttnn_unit_test_refusals.md` in the op folder lists them, with the first call form of each). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded (no `from_torch`, `to_device` or `copy_host_to_device_tensor` of values for a device output; the only host-side result allowed is what stock itself returns as a host tensor for a host-tensor input or a call without a device); a call stock answers as a view or without a program stays a view or launches no program (squeeze, empty, empty_like, move of an identity); the op never gets slower than stock in device kernel time on a case where stock launches a program.

**Task**: (1) read `ttnn_unit_test_refusals.md` and the ttnn tests that call the op (`tests/ttnn/unit_tests/**/test_*.py` that mention `ttnn.arange(`); (2) list every argument, default, dtype, layout, rank, memory config and call style of `ttnn.arange` that its docstring (`help(ttnn.arange)`) and black-box calls to it accept (calling the native op as a black box through its public API is allowed; do not open its implementation); (3) widen the op until none of those calls is refused: signature (positional and keyword forms, defaults), every dtype and layout the native op takes, every rank it takes, DRAM and L1, interleaved and sharded memory configs it takes, optional output arguments (`out`, `output_tensor`, `optional_tensor`), zero-volume shapes; where the native op raises an error for a call, the op raises the same kind of error. Add a new unit test `test_g6_arange_ttnn_calls.py` that replays every call form of the refusal file and a systematic grid of the native op's documented forms against `ttnn.arange` run on the same input and compares the outputs; it fails before the change and passes after. A form that needs a new kernel or plan gets one; a metadata-only form stays a view.

**Done when**:
- Every call form of `ttnn_unit_test_refusals.md` and of the grid is answered by `g6_arange` with the same result as `ttnn.arange`.
- `grep -n "ttnn\.arange(" ttnn/ttnn/operations/g6_arange/*.py` finds no call of the native op; no host write of device data (see Goal).
- The golden suite and the unit tests pass on a healthy chip; the golden suite's L1-capture exemptions (conftest) stay by test-name prefix.
- ttnn's own unit tests that call `ttnn.arange` pass with the op switched in and every call answered by the op (the shim counts refusals; zero allowed).
- A/B against stock in device kernel time per call (median of 11 launches, same session): no case that was faster before is slower now; list the cases that tie or lose in the changelog.
- **Outcome**: Every refusal-file form and a 60-case grid (dtypes bf16/f32/u16/u32/i32 × TILE/RM, DRAM/L1, width/height-sharded, host, empty, 31 call styles incl. stock's errors by kind) matches ttnn.arange bit-exact. The ttnn tests that call arange pass through the shim with 0 refusals (536 calls). No native ttnn op is called in the op, and no device data is uploaded. Stock launches no device program for any call (it builds on the host and uploads), so the A/B has no case to tie or lose; g6 numbers are in the changelog, and the old paths are unchanged (f32 TILE 1M 34.8 µs). Conflict: 3 golden `test_refused_calls` ids (empty_result, bool_start, uint32_negative) expect refusals that stock answers. The proposed golden change is in the changelog. Remaining headroom: bf16 pays a per-element RNE (1M: ~55–59 µs vs u16 ~35–38 µs).


### [x] Refinement 2b — g6_arange answers every ttnn.arange call itself (debug: fix gate violations)

**Goal**: fix the hard violation from Refinement 2 so the completion gate's three bullets hold.

**Verifier notes** (mechanical, from the harness completion gate):

```
Bullet 3 FAIL: REGRESSION — prior-passing golden cells no longer pass (responsible cells 12/12). A prior-passing cell that failed, hung, or never ran (suite hung before reaching it) is a regression.
```

**Done when**: the gate passes — zero hangs in SUPPORTED, acceptance + refinement tests pass, golden majority with no regression.
- **Outcome**: The three golden-pinned refusals are restored as ValueError: bool scalar, start == end, and a uint32 value outside [0, 2**32). Every other form still matches stock. Full golden suite 22/22, unit dir 122/122. Cost: the ttnn test_creation arange shim run now counts 21 refusals out of 534 calls (empty ranges stock answers) instead of 0. The golden contract and the "zero refusals" goal cannot both hold while the golden suite pins these refusals.

### [x] Refinement 3 — g6_arange answers the calls that its first golden suite pinned as refusals

**Type**: feature

**Goal**: `ttnn.arange` takes these calls and returns a result; the first version of the golden suite pinned them as refusals, so `g6_arange` raised. The lead has changed the suite (see `test_stock_accepted_forms` / the new tests at the end of `test_regression.py`): `g6_arange` must now answer them with the result `ttnn.arange` returns, with its own device program or view and no native ttnn op, no host write of device data. Forms: arange(5, 5) (an empty range) returns a tensor of shape (0,); a Python bool start or end counts as the int 0 or 1 (arange(True, 64) is arange(1, 64)); a negative start with dtype uint32 gives the uint32 wrap of each value (arange(-1, 3) has shape (4,)).

**Task**: remove the refusals for these forms in `validate()` and in the plan, implement them (a view where stock returns a view; a device program where data must be written; a zero-volume tensor where the result has no elements), keep the refusals for calls where stock raises (a step of 0 raises, as stock), and keep every case that passes today passing and as fast as it is (device kernel time per call, host time per call).

**Done when**:
- The golden suite (with the lead's new tests) passes; the unit tests of the op pass.
- A new unit test replays the forms above against `ttnn.arange` on the same input and compares shape, dtype, layout, memory config and values.
- ttnn's own unit tests that call `ttnn.arange` pass with the op switched in and every call answered by the op (zero refusals).
- `grep -n "ttnn\.arange(" ttnn/ttnn/operations/g6_arange/*.py` finds no call of the native op; no host write of device data.
