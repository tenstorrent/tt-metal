# Operation Requirements: gen_fill

## Definition
- **Formula**: `e = cast_T(v)`; `out[i] = e` for every logical position `i` of `input_tensor` (rank 1, `[N]`). float32: rounded once from the exact value, ties to even. int32: exact. No input value is read.
- **PyTorch Reference**: `torch.full_like(x, v)` (in place: `x.fill_(v)`); oracle `eval/golden_tests/gen_fill/helpers.py:pytorch_gen_fill`
- **Import Path**: `from ttnn.operations.gen_fill import gen_fill`
- **Function Signature**: `gen_fill(input_tensor: ttnn.Tensor, fill_value: float | int, *, output_tensor: ttnn.Tensor) -> ttnn.Tensor` (returns `output_tensor`)

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [float32]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: alignment ∈ {w_non_aligned, h_non_aligned} (both values a rank-1 tensor can produce)
- **SUPPORTED op-specific axes**: none
- **Regime**: R1 tile row-0 segment scatter. One writer kernel (BRISC), two 64-B writes per tile, one barrier per core. The fill row is built in `cb_fill_row` (64 B), the default because the graded L1 capture refuses a zero peak.
- **Cores**: `w_tiles` split across `min(ceil(N/32), grid)` cores, row-wise (16 / 8 / 7 / 7 / 6 cores on the production shapes)
- **Compute config**: none (no compute kernel; the contract forbids `compute_kernel_config`)
- **Golden baseline**: graded run 15 supported_pass + 3 xfail_expected + 1 supported_fail. The fail is the trace case `loose6`, caused by the harness: L1 capture disables the program cache (verification_report.md, H1). With `EVAL_CAPTURE_L1=0`: 16 / 16 supported pass.

### [x] Refinement 1 — int32 and ROW_MAJOR (regime R2, row-major chunk scatter)

**Goal**: add `ttnn.int32` to `SUPPORTED["dtype"]` and `ttnn.ROW_MAJOR_LAYOUT` to `SUPPORTED["layout"]` by building regime R2 of `op_design.md` natively in the existing writer kernel.
- A ROW_MAJOR `[N]` tensor is one page of `4N` bytes.
- The scatter unit is a chunk of `rm_chunk_bytes = min(align_up(4N, 16), RM_CHUNK_CAP_BYTES = 2048)` bytes at offset `k * rm_chunk_bytes` of page 0. The last chunk's length is ragged.
- The chunks are split row-wise across `min(num_rm_chunks, max_fill_cores)` cores by the same `split_work_to_cores` plumbing R1 uses.
- `cb_fill_row` is one page of `rm_chunk_bytes`, in the output dtype. The regime predicate is `layout == ROW_MAJOR`, exact and host-side. `gen_fill_plan()` must report `R2_rm_chunks` with `chunks_per_core` (BB-08).
- R1 already moves 32-bit patterns, so `int32 + TILE` runs on R1 unchanged.
- R2 writes the RM page directly: no tilize stage, no `ttnn.to_layout`, `tilize`, `untilize`, `pad` or `slice` anywhere (the prompt rule forbids them).

**Implementation skill**: /memory-layouts, /interleaved-parallel

**Verifier notes**:
- This is the only TARGET − SUPPORTED gap, so it is the whole generality queue.
- Do **not** pull in `/numeric-formats-metal`. Here int32 is a 32-bit dataflow payload, and the contract forbids exposing `compute_kernel_config`.
- SUPPORTED is per-axis, so this also admits `int32 + TILE` (R1) and `float32 + ROW_MAJOR` (R2), which are off-production pairs that never become golden cells. Check each once with a `tt-probe.sh` probe (bit-exact, 1/3, -0.0 and NaN for float32), not with new test files (BB-22).
- Keep `FILL_ROW_SOURCE = "cb"` as the default. With `"common_args"` the op allocates no L1, and every graded cell fails `peak_total=0` (verification_report.md, H2). Do not offer `"common_args"` for R2 unless its common-args length (`rm_chunk_bytes / 4` words) is capped against the kernel-config region (BB-04).
- Route `RM_CHUNK_CAP_BYTES` through the existing `Knobs` / plan path as one host constant. Derive the CT arg `rm_chunk_bytes`, the CB size and the chunk split from it once (DRY), and assert `rm_chunk_bytes <= NOC_MAX_BURST_SIZE` on the host.
- The production `[1]` cell is a 4-B DRAM write from a 16-B-aligned CB base to a page start, which satisfies the Blackhole mod-16 congruence rule. Only the length is ragged. Run the acceptance test once under `--dev` (NoC sanitizer) to confirm.

**Done when**:
- The three graded `xfail_expected` cells pass: `test_op[1-…-INT32-ROW_MAJOR]`, `loose5` (`16777217`, `-2^31` bit-exact) and `loose10` (`1.5`, `2^31` refused with ValueError after one admitted call).
- `test_fill_int32_row_major` and `test_fill_int32_value_bits` in `test_gen_fill.py` pass instead of xfail.
- All Phase 0 cells and `test_gen_fill_knobs.py` stay green.
- `verify_supported` shows `xpass_drift = 0`, `xfail_wrong_mode = 0`, and no `supported_fail` other than the harness-caused `loose6` (H1).

## Perf refinements — none filed

The 2:1 cadence would put a perf refinement after the generality refinements. None is filed, because none can be measured:

- `eval/prompts/perf_rules.txt` says to "measure only cells of more than 32 tiles … this overrides any other instruction". Every gen_fill cell is at most 16 tiles, the PERF FOCUS `[512]` (`LOOSE_CASES[0]`) included.
- A perf refinement without a measurable device-ns gate is not a refinement.
- verification_report.md (H3, Recommendations) records the conflict with the PERF FOCUS flag and the levers that are ready to file if the eval owners exempt this op from the threshold.

### [x] Refinement 2 — gen_fill answers every ttnn.fill call itself (no native fallback)

**Type**: feature

**Goal**: `gen_fill` must take every call that ttnn's own unit tests make to `ttnn.fill` and return what `ttnn.fill` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology), with its own program(s), and never by running `ttnn.fill` or another native ttnn op. The first measurement (run r19, native fallback switched off) found 26 of 26 calls refused, in 1 different reasons; they are listed with their counts in `ttnn_unit_test_refusals.md` in this op's folder. Today the public `gen_fill` entry point only looks complete because it falls back to `ttnn.fill` when its strict entry point (`_gen_fill_strict`) refuses.

**Task**: read `ttnn_unit_test_refusals.md` and ttnn's tests for the op (`tests/ttnn/unit_tests/operations/**/test_*fill*.py` and every other test that calls `ttnn.fill`), then widen the op until none of those calls is refused: every dtype, layout, rank, shape, memory placement (interleaved, sharded, DRAM, L1), argument and keyword form that ttnn's tests use. Widen SUPPORTED in the contract and the golden suite (cases that are expected refusals today become supported cases with bit-exact or tolerance checks as ttnn's tests do). Where ttnn returns a view or the input itself (no device program), return the same. Keep every case that is faster than stock faster than stock; a new path must be as fast as stock or faster on the production scenarios of the models, and the flagged perf case must not regress. Then remove the native fallback: the public `gen_fill` is the strict entry point (delete `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.fill` call).

**Done when**:
- A new unit test `test_gen_fill_ttnn_calls.py` replays every call form of `ttnn_unit_test_refusals.md` (shape, dtype, layout, memory config, arguments) and compares with `ttnn.fill` run on the same input; it fails before the change and passes after.
- The golden suite and the unit tests of `gen_fill` pass on healthy chips (reset the chips first).
- The module has no fallback: `grep -n "ttnn\.fill(" ttnn/ttnn/operations/gen_fill/*.py` finds no call of the native op, and `NATIVE_FALLBACK` is gone.
- ttnn's own unit tests that call `ttnn.fill` pass with the shim that switches `ttnn.fill` to `gen_fill` and every call is answered by `gen_fill` (the shim counts refusals; zero allowed).
- The A/B against stock on the production scenarios shows no case that was faster before and is slower now; list the cases that tie or lose in the changelog.

**Outcome**: landed. SUPPORTED widened to dtype {float32, int32, bfloat16, uint32, uint16}, alignment += tile_aligned, new placement axis {dram_interleaved, l1_interleaved}, any rank; output_tensor optional, memory_config accepted. New regime R3 (whole tiles) and multi-page R2 in the same writer kernel. `test_gen_fill_ttnn_calls.py` 85/85 bit-equal with ttnn.fill (values, shape, padded shape, dtype, layout, memory config, topology); ttnn's own fill tests under a ttnn.fill -> gen_fill shim: 69/69 pass, 142 calls, 0 refused; golden 19/19; unit dir green. Fallback deleted. A/B (device kernel ns, g6 vs stock): every case faster than stock, none tie or lose; production [512] 574 vs 1337 (576 before this change). Sharded placements are not taken (no ttnn fill test uses them) and are refused as UnsupportedAxisValue.


### [x] Refinement 2b — gen_fill answers every ttnn.fill call itself (no native fallback) (debug: fix gate violations)

**Goal**: fix the hard violation from Refinement 2 so the completion gate's three bullets hold.

**Verifier notes** (mechanical, from the harness completion gate):

```
Bullet 3 FAIL: REGRESSION — prior-passing golden cells no longer pass (responsible cells 18/19). A prior-passing cell that failed, hung, or never ran (suite hung before reaching it) is a regression.
```

**Done when**: the gate passes — zero hangs in SUPPORTED, acceptance + refinement tests pass, golden majority with no regression.

**Outcome**: root cause was the new `placement` INPUT_TAGGERS axis. It appended `-placement=dram_interleaved` to every golden test id, so the golden conftest's `_NO_EVAL_CAPTURE_TESTS` entry for `loose6` (keyed by the old id) stopped matching. Under the harness's `EVAL_CAPTURE_L1=1`, the program cache was then cleared and the test's trace capture hit `Cannot load new binaries during trace capture`. Placement is not a TARGET axis, so it is now gated in `validate()` against `SUPPORTED_PLACEMENTS` (same UnsupportedAxisValue refusal) instead of being a tagger axis. Golden ids are back to the phase-0 form. Full golden suite 19/19 under plain pytest with `EVAL_CAPTURE_L1=1` + `eval.metrics_plugin`; unit dir 175 passed.

### [x] Refinement 3 — ttnn.fill: sub-tile shapes, neighbouring data, int8 error text and L1 height-sharded placement

**Type**: bug fix

**Goal**: `gen_fill` must answer these calls of ttnn's own tests that stock answers (the failing test ids and their errors are in `ttnn_pinned_test_failures.md`): (a) 3 tests in test_fill.py fail with `AssertionError: gen_fill: tile shape (16, 32), expected (32, 32)` (tensors whose tile is smaller than 32x32); (b) 3 tests in test_fill.py fail with `a neighboring tensor was overwritten` (the op writes outside the tensor it fills when the tensor has a padded or sub-tile shape or sits next to other allocations: the fill must write exactly the logical tensor's pages and never beyond); (c) in test_unary.py `test_unary_rejects_int8_input[ttnn_op=ttnn.fill-...]` expects an error whose message matches `does not support integer input dtype` (the op raises its own message today; the message of the error stock raises for an integer-dtype input must be matched in text and kind); (d) 6 tests in test_fill.py fail with `UnsupportedAxisValue: gen_fill: placement='l1_height_sharded' not in SUPPORTED`: take sharded L1 placements (height, width, block, ND) that stock takes. Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded; a call stock answers as a view or without a program stays so; the op never gets slower than stock in device kernel time on a case where stock launches a program; the golden suite and the unit tests keep passing (the golden suite's L1-capture exemptions in conftest stay by test-name prefix).

**Task**: read the failure file; for each of (a)-(d) find the cause in the op and fix it; widen only as far as stock goes (black-box calls to the native op through its public API are allowed; do not open its implementation); add a unit test `test_gen_fill_pinned_failures.py` that replays each failing call against `ttnn.fill` run on the same input and compares the outputs (and, for (b), checks that tensors allocated next to the filled one are untouched); it fails before the change and passes after.

**Done when**:
- The 7 tests of (a)-(c) and the 6 of (d) pass with the op swapped in (except any that fail with stock too).
- The golden suite and the unit tests pass; no case that was faster than stock becomes slower.
- How to run ttnn's tests with the op swapped in (no native fallback): tests of the tracker's tt-metal commit are in /localdev/pmilojevic/rec13/pin/tests (copy of tests/ of 110f5ad9536); run from that directory with `PYTHONPATH=/localdev/pmilojevic/rec13/pin:/localdev/pmilojevic/rec13/shim13:<slot>/ttnn:<slot>:<slot>/tools G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_OPS=fill G6_TESTS_OUT=<file>.jsonl python -m pytest -p g6_ttnn_tests_plugin -c /localdev/pmilojevic/rec13/pin/pytest.ini --rootdir /localdev/pmilojevic/rec13/pin <test ids>` (the shim swaps `ttnn.fill` for `gen_fill`; a refused call fails the test). The failing test ids are in `ttnn_pinned_test_failures.md` in the op folder.

### [x] Refinement 4 — gen_fill: the three zeros_like tests that still overwrite a neighbouring tensor

**Type**: bug fix

**Goal**: After the previous refinement, 4 of the 7 real gaps of `gen_fill` pass with the op swapped in. Three still fail, all in `tests/ttnn/unit_tests/operations/eltwise/test_fill.py`: `test_zeros_like_non_default_tile_keeps_neighbors[l1-tile_16x32]`, `[l1-tile_32x16]` and `[l1-tile_8x32]`, each with `AssertionError: a neighboring tensor was overwritten` (the tensors allocated next to the filled one hold values that differ from what the test wrote). They pass with stock. Read the test: find which call writes beyond the tensor it should write (the test may reach the op through `ttnn.zeros_like`, through `ttnn.fill`, or through both; say in the changelog which), and fix `gen_fill` so that it writes exactly the pages of the logical tensor for tensors with a non-default tile (16x32, 32x16, 8x32) in L1, and never touches the memory next to it. Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded; the op never gets slower than stock in device kernel time on a case where stock launches a program; the golden suite and the unit tests keep passing (the golden suite's L1-capture exemptions in conftest stay by test-name prefix).

**Task**: (1) read `ttnn_pinned_test_failures.md` and the three tests; (2) reproduce one failure with the op swapped in (the failing ids are listed in the op folder; how to run ttnn's tests with the op swapped in: tests of the tracker's tt-metal commit are in /localdev/pmilojevic/rec13/pin/tests, run from /localdev/pmilojevic/rec13/pin with `PYTHONPATH=/localdev/pmilojevic/rec13/pin:/localdev/pmilojevic/rec13/shim13:<slot>/ttnn:<slot>:<slot>/tools G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_OPS=fill G6_TESTS_OUT=<file>.jsonl python -m pytest -p g6_ttnn_tests_plugin -c /localdev/pmilojevic/rec13/pin/pytest.ini --rootdir /localdev/pmilojevic/rec13/pin <test ids>`); (3) fix the cause; (4) extend `test_gen_fill_pinned_failures.py` with the three forms and a check that neighbouring tensors are untouched; it fails before the change and passes after.

**Done when**:
- The 7 real-gap tests of `ttnn_pinned_test_failures.md` pass with the op swapped in (the 4 from before still pass and the 3 above now pass).
- The golden suite and the unit tests pass; no case that was faster than stock becomes slower.

**Outcome**: There is nothing in gen_fill to fix. The three tests call `ttnn.zeros_like(target, optional_tensor=target)`, which is ttnn's C++ op: it never reaches `ttnn.fill` or `gen_fill`. The shim records 0 fill calls for them (`"ops": {}`). They fail the same way with no shim at all, on all 6 ids (dram and l1), in this slot's ttnn build. In the stock full-file run, `l1-tile_8x32` passed and the other two l1 ids failed, so the stock outcome depends on allocator state (how earlier tests left L1). The tracker's "passes with stock" was luck of where the overrun landed. With the op swapped in, `gen_fill` passes all 41 fill tests of `test_fill.py`, including every non-default-tile neighbour test, which stock fails in this build. The fill these tests stand for (an in-place zero fill, 96x128, bf16, L1, tile 16x32 / 32x16 / 8x32) is pinned for both call forms, with guards on both sides in the default tile and in the target's tile; it passes. Done-when bullet 1 can only be met outside gen_fill: by fixing stock C++ `zeros_like`, or by routing `zeros_like` through the shim (G6_SHIM_OPS) to a generated op. No kernel or host code changed, so perf is unchanged.

### [x] Refinement 5 — gen_fill: what the op leaves behind that breaks the zeros_like tests that follow it

**Type**: bug fix

**Goal**: Three tests still fail after two rounds: `tests/ttnn/unit_tests/operations/eltwise/test_fill.py::test_zeros_like_non_default_tile_keeps_neighbors[l1-tile_16x32]`, `[l1-tile_32x16]` and `[l1-tile_8x32]` (error `a neighboring tensor was overwritten`). They pass with stock. New facts: (1) these tests call only `ttnn.zeros_like(target, optional_tensor=target)` and never `ttnn.fill`: a probe showed that `ttnn.zeros_like` does not call the swapped-in `gen_fill` at all, so the failure cannot come from the op running inside the test; (2) the failure appears only in a run where `gen_fill` was called by earlier tests of the same process (the four `test_fill_non_default_tile_keeps_neighbors` cases that now pass run first); a run of the three tests alone with the op swapped in but not called is the control to make. So the op leaves something behind that corrupts L1 or the allocator for the tests that follow: find it. Candidates: a circular buffer or L1 region of a program that is still allocated or that a cached program still points at after the tensor it was built for is gone (a cached program whose buffer addresses were patched for the last call and are used again by the device after the first test has freed its tensors), a write that is still in flight when the test ends (a non-blocking enqueue whose data lands after the tensors were freed and re-allocated), a core-range or semaphore state, or the knob/cache-key state of the op. Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded; the op never gets slower than stock in device kernel time on a case where stock launches a program; the golden suite and the unit tests keep passing (the golden suite's L1-capture exemptions in conftest stay by test-name prefix).

**Task**: (1) reproduce: run `test_fill.py::test_fill_non_default_tile_keeps_neighbors[...]` (all its cases) followed by the three `test_zeros_like_non_default_tile_keeps_neighbors[l1-...]` in one process with the op swapped in, and the three alone as the control; (2) find what the op leaves behind (bisect by the fill case that precedes, by L1 versus DRAM, by tile shape, by program cache entries, by clearing the cache between tests); (3) fix it in the op; (4) extend `test_gen_fill_pinned_failures.py` with this sequence (fill on a non-default tile, free the tensors, allocate neighbours, run a different op, check the neighbours); it fails before the change and passes after. How to run ttnn's tests with the op swapped in: tests of the tracker's tt-metal commit are in /localdev/pmilojevic/rec13/pin/tests, run from /localdev/pmilojevic/rec13/pin with `PYTHONPATH=/localdev/pmilojevic/rec13/pin:/localdev/pmilojevic/rec13/shim13:<slot>/ttnn:<slot>:<slot>/tools G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_OPS=fill G6_TESTS_OUT=<file>.jsonl python -m pytest -p g6_ttnn_tests_plugin -c /localdev/pmilojevic/rec13/pin/pytest.ini --rootdir /localdev/pmilojevic/rec13/pin <test ids>`.

**Done when**:
- The 7 real-gap tests of `ttnn_pinned_test_failures.md` pass in one process, in the order of the file, with the op swapped in.
- The golden suite and the unit tests pass; no case that was faster than stock becomes slower.

**Outcome**: gen_fill leaves nothing behind. The premise is inverted: the leftover belongs to stock. Measured with an observer plugin, at the start of the zeros_like tests in the tracker's id-list run: stock run (base build) has 42,496 B/bank of L1 still allocated in 16 buffers; gen run has 0 B. These are the targets and guards of 4 failed stock `ttnn.fill` neighbour tests. Reference cycles through their tracebacks keep them alive as uncollected garbage. That garbage leaves a free hole above the zeros_like target, and stock `zeros_like`'s overrun for non-default tiles lands in the hole. So the three l1 ids "pass with stock" only while it is there. Proof: a single `gc.collect()` before the zeros_like tests makes base stock fail all three, and so does `-s`. Base and slot stock fail them alone (the control), in the full file and in the id list without the plugin; the dram ids fail in every run, stock included. gen_fill passes the fill tests, so there is no garbage, and stock zeros_like overruns into guard 0 (L1 is allocated top-down), as it does on a clean allocator. After every gen_fill call form (L1, DRAM, sharded, in place, new output) the L1 allocator is a single free block again. The next allocations get the addresses of a process that never called gen_fill. In DRAM, only the cached programs' kernel binaries stay, at the top. No gen_fill code changed. Done-when bullet 1 cannot be met from gen_fill: it needs stock C++ `zeros_like` fixed for non-default tiles, or `zeros_like` routed to a generated op by the shim. These three ids are not gen_fill gaps and should leave the real-gap list.

### [x] Refinement 6 — gen_fill: bit-equal with ttnn.fill for denormal fill values

**Type**: bug fix (accuracy)

**Goal**: The op's output must be bit-equal with `ttnn.fill`'s for every fill value. A probe of 10 Dec 2026 (bfloat16 and float32, TILE and ROW_MAJOR, `[1,1,32,64]`, same input for both) found one class of difference: for a fill value that is a float32 denormal (absolute value below 1.17549435e-38), stock writes zero and the op writes the denormal. Stock: float32 `1e-40` -> `0.0`, `-1e-40` -> `-0.0`, `1e-39` -> `0.0`, `1e-38` -> `0.0`; bfloat16 the same values -> `0.0` (the sign is dropped for the negative value in bfloat16, check this with `.view(torch.int16)`); the op: float32 `1e-40` -> `9.99994610111476e-41`, `1e-38` -> `9.999999350456404e-39`, bfloat16 `1e-40` -> `9.18e-41`, `1e-38` -> `9.9e-39`. Equal for `0.0`, `-0.0`, `1.0`, `inf`, `-inf`, `nan`, `3.4e38`, `5e-324`. The tracker's accuracy column for fill reads "1 of 5 accuracy cases differs (denormal fill value)". Make the op's result the same bits as stock's for every fill value (compare with the integer view), for every dtype stock fills, including int dtypes (a float fill value given to an int tensor: truncation and range as stock does) and the sharded and non-default-tile forms. State in the changelog the rule you found (the flush threshold, the sign rule per dtype), measured by black-box calls to the native op (public API only; do not open its implementation). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded; the op never gets slower than stock in device kernel time on a case where stock launches a program; the golden suite and the unit tests keep passing (the golden suite's L1-capture exemptions in conftest stay by test-name prefix).

**Task**: (1) measure stock's rule over a dense list of fill values (denormals of both signs at several magnitudes, the min normal, values just above and below it, the largest denormal, bfloat16 rounding edges) for float32 and bfloat16 and the int dtypes; (2) apply the same rule where the op turns the fill value into the bit pattern its kernel writes (host side, at no cost in the kernel); (3) add `test_gen_fill_bit_equal_values.py` that fills with the whole list through the op and through `ttnn.fill` and compares the integer views; it fails before the change and passes after.

**Done when**:
- Every value of the list gives the same bits as stock.
- The golden suite and the unit tests pass; no device-time case that was faster than stock becomes slower.

**Outcome**: host-side only (`fill_bits` / `_check_fill_value`); the kernel, the descriptor and the program cache are unchanged, so device time is unchanged. Every value of the 50-value float list (float32, bfloat16; TILE, ROW_MAJOR, L1 height-sharded, 16x32 tile) and the 56-value int list (int32, uint32, uint16; TILE, ROW_MAJOR) now gives stock's bits or stock's refusal (`test_gen_fill_bit_equal_values.py`, 14/14; 12/14 failed before the change). The rule is in the changelog.
