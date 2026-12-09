# Operation Requirements: gen_empty

## Definition
- **Formula**: `shape(out)=shape, dtype(out)=dtype, layout(out)=layout, placement(out)=memory_config` on every device of `device`; `out` is new storage on every call; `out[i]` is unspecified for every logical index `i`.
- **PyTorch Reference**: `torch.empty(tuple(shape), dtype=torch.bfloat16)` (shape and dtype only; no value is compared)
- **Import Path**: `from ttnn.operations.gen_empty import gen_empty`
- **Function Signature**: `gen_empty(shape, *, dtype: ttnn.DataType, layout: ttnn.Layout, device: ttnn.MeshDevice, memory_config: ttnn.MemoryConfig) -> ttnn.Tensor`

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED out_scheme**: [interleaved, width_sharded] (`width_sharded` added at verification as a drift fix: the same allocation call, verified on device for c3)
- **Cores**: none, by design. The op launches zero device programs (spec rule 1); the allocation replicates over every device of the mesh.
- **Compute config**: none (no arithmetic)
- **Golden baseline**: 19 / 19 axis-tagged cells `supported_pass`, 22/22 tests pass (with `EVAL_CAPTURE_L1=0`; see verification_report.md for the harness L1-capture issue)

TARGET − SUPPORTED is empty on every axis, so there are no generality refinements. The queue
holds only perf work. Cost here means host-visible cost per call: device-ns is 0 by
construction, because no program runs.

### [x] Refinement 1 — Cut host cost per call on the perf-flagged cases (c1, c3)

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES` flags c1 `(1,1,1,5120)` (DRAM interleaved, 160 tiles, called 64× per model setup) as the mandatory perf target. It also flags c3 `(1,1,32,20480)` (L1 width-sharded on (0,0)-(9,3), shard [32,512], 640 tiles). Both need the same lever. The perf goal for both is to be faster than the incumbent (stock `ttnn.empty`) and within 1.35× of the hardware bound. For this op the bound is the bare `ttnn.allocate_tensor_on_device(...)` call. No value is graded, and the gate is metadata only. Measured baseline (`test_gen_empty_precision_baseline.py`, µs/call including deallocate):

| Case | gen_empty | bare alloc (bound) | ttnn.empty (stock) | op/bound |
|------|---------:|-------------------:|-------------------:|---------:|
| c1 | 12.51 | 8.90 | 9.25 | 1.41× |
| c3 | 28.24 | 23.31 | 23.78 | 1.21× |
| c2 | 12.25 | 9.03 | 9.22 | 1.36× |
| c8 | 12.20 | 8.92 | 9.22 | 1.37× |

The whole gap (about 3.3 µs on DRAM, about 5 µs on c3) is host Python before the allocation:
- `_check_request`
- building the scenario dict
- the tagger loop
- the SUPPORTED/EXCLUSIONS loops
- repeated nanobind enum and attribute lookups: `ttnn.BufferType.*`, `ttnn.TensorMemoryLayout.*`, `memory_config.shard_spec`, `spec.grid.num_cores()`
- `ttnn.Shape(list(shape))`

The design's Perf lamps name exactly this region. They also suggest timing the `TensorSpec` overload of
`allocate_tensor_on_device` against the shape+dtype overload. Possible levers include:
- caching enum constants at module scope
- a fast path that skips the generic tagger loop when the memory config is DRAM interleaved
- reading each attribute only once

Any lever must keep the validation order and semantics (a ValueError before the support refusal, and
the same refusal classes), the registry declarations, and new storage on every call.

**Verifier notes**: this is the only queue entry, because generality is exhausted. The cadence is all perf. The zero-program, no-write, no-cache and no-delegation MUST rules stay binding: a result cache or a rotated buffer pool would be fast and forbidden (rule 3), and `ttnn.empty` delegation is forbidden (rule 2). `validate()` must stay the first statement and must still raise the registry refusals. Optimize it; do not bypass it.

**Done when**:
- On a quiet run of the baseline test, gen_empty's host µs/call is below stock `ttnn.empty` on every baseline shape (c2, c1, c8, c3), and at most 1.35× the bare-allocation bound on c1 and c3.
- Zero programs remain: `num_program_cache_entries()` is unchanged.
- The acceptance suite and the golden suite stay green (22/22, verify_supported loud categories all 0).
- No regression in metadata or validation behaviour on the guard set: c1 for DRAM interleaved and c3 for L1 width-sharded, plus every malformed-request case.

**Outcome**: Host µs/call (quiet runs of `test_gen_empty_precision_baseline.py`, 3 runs) went from c1 12.2 to 8.8–9.0 (bound 8.8–9.1, stock 9.1–9.5), c2 12.1 to 8.8–9.0, c8 12.3 to 8.9–9.0 (one 9.44 outlier), and c3 28.6 to 22.5–23.3 (bound 22.6–23.4, stock 23.5–23.6). That is 0.97–1.02× the bare-allocation bound and 0.94–0.99× stock. Three levers did it:
- an inlined, accept-only fast path in `validate()` that falls through to the unchanged generic gate, so every error is raised by the same code;
- a value-keyed memo of accepted requests that returns the derived TensorSpec. It is metadata only: storage is still new on every call, and the memo is keyed on a private copy of the MemoryConfig;
- calling the raw nanobind `allocate_tensor_on_device` (TensorSpec overload), skipping the Python FastOperation wrapper unless graph IO recording, the slow, comparison or logging runtime, or trace-allocation tracking is on.

The op now beats the "bound" because the bound itself pays the wrapper and the TensorSpec build. What remains is the C++ `create_device_tensor` (~7 µs DRAM, ~21 µs c3 sharded) plus ~0.5 µs of Python call and guard plumbing, so no Python lever is left. The next step would be C++ work in the allocator (sharded buffer page mapping), which is outside this op's scope. Gate note: under `eval/eval_test_runner.sh` (EVAL_CAPTURE_L1=1) the 19 DRAM rows fail with `L1ProfilingError: peak_total=0`. This is identical at Phase 0 and is a harness limitation: a DRAM-interleaved empty touches 0 L1 bytes by spec. It is not an op defect, and the only op-side "fix" would be to allocate unneeded L1, which the spec forbids as pure cost.

### [x] Refinement 2 — gen_empty answers every ttnn.empty call itself

**Type**: feature

**Goal**: `gen_empty` must take every call that `ttnn.empty` takes and return what `ttnn.empty` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology, the number and order of outputs), with its own device program(s) and never by running a native ttnn op. Today the op takes only what the production calls of the three models pass, and ttnn's own unit tests show calls it refuses (`ttnn_unit_test_refusals.md` in the op folder lists them, with the first call form of each). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded (no `from_torch`, `to_device` or `copy_host_to_device_tensor` of values for a device output; the only host-side result allowed is what stock itself returns as a host tensor for a host-tensor input or a call without a device); a call stock answers as a view or without a program stays a view or launches no program (squeeze, empty, empty_like, move of an identity); the op never gets slower than stock in device kernel time on a case where stock launches a program.

**Task**: (1) read `ttnn_unit_test_refusals.md` and the ttnn tests that call the op (`tests/ttnn/unit_tests/**/test_*.py` that mention `ttnn.empty(`); (2) list every argument, default, dtype, layout, rank, memory config and call style of `ttnn.empty` that its docstring (`help(ttnn.empty)`) and black-box calls to it accept (calling the native op as a black box through its public API is allowed; do not open its implementation); (3) widen the op until none of those calls is refused: signature (positional and keyword forms, defaults), every dtype and layout the native op takes, every rank it takes, DRAM and L1, interleaved and sharded memory configs it takes, optional output arguments (`out`, `output_tensor`, `optional_tensor`), zero-volume shapes; where the native op raises an error for a call, the op raises the same kind of error. Add a new unit test `test_gen_empty_ttnn_calls.py` that replays every call form of the refusal file and a systematic grid of the native op's documented forms against `ttnn.empty` run on the same input and compares the outputs; it fails before the change and passes after. A form that needs a new kernel or plan gets one; a metadata-only form stays a view.

**Done when**:
- Every call form of `ttnn_unit_test_refusals.md` and of the grid is answered by `gen_empty` with the same result as `ttnn.empty`.
- `grep -n "ttnn\.empty(" ttnn/ttnn/operations/gen_empty/*.py` finds no call of the native op; no host write of device data (see Goal).
- The golden suite and the unit tests pass on a healthy chip; the golden suite's L1-capture exemptions (conftest) stay by test-name prefix.
- ttnn's own unit tests that call `ttnn.empty` pass with the op switched in and every call answered by the op (the shim counts refusals; zero allowed).
- A/B against stock in device kernel time per call (median of 11 launches, same session): no case that was faster before is slower now; list the cases that tie or lose in the changelog.

**Outcome**: The signature is now ttnn.empty's: `gen_empty(shape, dtype=bfloat16, layout=ROW_MAJOR, device, memory_config=DRAM)`, positional or keyword. SUPPORTED widens to all 9 dtypes, both layouts, and out_scheme interleaved/height/width/block/nd-sharded. Black-box calls show stock's result is exactly an allocation of `TensorSpec(tuple(shape), dtype, layout, memory_config)`, so the op still runs zero programs and needs no kernel, and every case ties stock at 0 device-ns.
- `test_gen_empty_ttnn_calls.py` passes 107 call forms against `ttnn.empty` (plus 3 spec-form checks): the 4 refusal forms, the 7 call forms from the 9 `ttnn.empty(` call sites in ttnn unit tests, and a grid of ranks 0–8, zero-volume shapes, sequence types, DRAM/L1 × interleaved/height/width/block sharded, 9 dtypes × 2 layouts in 3 spellings, and 18 error forms. Results match on spec, padded shape, memory config, storage and topology; errors match on kind.
- With `ttnn_empty_shim.py`, ttnn's own unit tests answer 68 calls through gen_empty with 0 refusals (34 passed, 1 skipped).
- **Spec conflict:** for the spec spelling (shape + all four keywords), the spec's Validation ValueErrors stay: rank ≠ 4, a zero dim, and a placement other than DRAM interleaved / L1 width-sharded. Stock answers these calls, but the immutable acceptance test (`test_gen_empty_malformed_refused`) and the golden refusal loose cases (rank3, l1_interleaved) pin the ValueError. Every other spelling of the same request matches stock. Aligning the spec form fully needs a human edit to the spec, golden suite and acceptance test (a finding, not a follow-up).
- Host µs/call on the spec form stays ≤ stock (c1 9.35 vs 9.40, c3 23.40 vs 23.88).

### [x] Refinement 3 — ttnn.empty: every call style with a ttnn.Shape, every rank, mesh devices

**Type**: bug fix

**Goal**: `gen_empty` must answer every call that `ttnn.empty` answers. A probe on 9 Dec 2026 found this refusal: `gen_empty(ttnn.Shape([1, 2, 3, 50]), dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=dev, memory_config=ttnn.DRAM_MEMORY_CONFIG)` raises `ValueError: gen_empty: shape must be a list/tuple of 4 ints, got Shape([1, 2, 3, 50])` while stock returns the tensor; the same Shape given with `device=` alone, or as a list or tuple, works (two entry paths with different shape checks: the check at the start of the op, `shape: list/tuple of exactly 4 ints`, is left from Phase 0 and the keyword path reaches it). ttnn's own tests that call `ttnn.empty` fail 53 times on calls like this in the tracker's run (error text of one: `gen_empty: shape must be a list/tuple of 4 ints, got Shape([50])`). Make the op take every call style, argument order and shape type that `ttnn.empty` takes: shape as `ttnn.Shape`, list or tuple, of any rank stock takes (rank 1 to 6 or more, zero-volume dims), dtype/layout/device/memory_config as keywords and as positionals in every order stock accepts, `device` as a Device or a MeshDevice (a tensor on every chip of the mesh, with the mesh's topology as stock sets it), every dtype and layout, interleaved and sharded memory configs, and the error stock raises for a call it refuses (same error kind). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded; a call stock answers without a device program stays without one (an allocation only); the golden suite and the unit tests keep passing (the golden suite's L1-capture exemptions in conftest stay by test-name prefix).

**Task**: (1) read the ttnn tests that call `ttnn.empty` (grep `ttnn.empty(` under /localdev/pmilojevic/rec13/pin/tests) and the ttnn docstring (`help(ttnn.empty)`); (2) with black-box calls to the native op (public API only; do not open its implementation) build a grid of call styles x shape types x ranks x dtypes x layouts x memory configs and compare outputs (shape, padded shape, dtype, layout, memory config, storage type, tensor topology) with `ttnn.empty`; (3) remove every refusal the grid finds; one shape normalisation for all entry paths; (4) add `test_gen_empty_call_styles.py` that replays the grid against `ttnn.empty`; it fails before the change and passes after.

**Done when**:
- The grid passes: no call that stock answers is refused.
- The golden suite and the unit tests pass; the op still launches no program.
- How to run ttnn's tests with the op swapped in: tests of the tracker's tt-metal commit are in /localdev/pmilojevic/rec13/pin/tests; run from /localdev/pmilojevic/rec13/pin with `PYTHONPATH=/localdev/pmilojevic/rec13/pin:/localdev/pmilojevic/rec13/shim13:<slot>/ttnn:<slot>:<slot>/tools G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_OPS=empty G6_TESTS_OUT=<file>.jsonl python -m pytest -p g6_ttnn_tests_plugin -c /localdev/pmilojevic/rec13/pin/pytest.ini --rootdir /localdev/pmilojevic/rec13/pin <test ids>` (a refused call fails the test).

**Outcome**: Fixed. The refusal came from the all-keyword spelling: every call with shape plus `dtype=`, `layout=`, `device=` and `memory_config=` went to the Phase 0 gate (`shape: list/tuple of 4 ints`), whatever the shape type, dtype or layout. That spec form now applies only to the spec's own cell: a plain `list`/`tuple` shape with bfloat16 and TILE (`_is_ttnn_form`, inlined in the entry point). Every other all-keyword call goes to the ttnn.empty contract (`_shape_dims`, the single shape normalisation, then the registry walk and the TensorSpec). That includes a ttnn.Shape or torch.Size shape, any keyword order, shape passed as `shape=`, and any other dtype or layout.
- `test_gen_empty_call_styles.py` checks 7 call styles × 4 shape types × 9 shapes (ranks 1–6, zero volume) × 4 dtypes × 2 layouts × DRAM/L1, plus sharded ttnn.Shape calls, against `ttnn.empty`. It fails 14/30 before the change and passes 30/30 after.
- The device is a MeshDevice (`ttnn.Device` is the same class), and the result topology equals stock's.
- With the shim on (flock, chip 2), ttnn tests answered 35 `empty` calls through gen_empty with 0 refusals. The tests run were the docs `test_empty`, test_creation `test_empty` and `test_empty_multi_device`, test_squeeze, test_losses and test_fusion_deferred_bindings. The 15 test_losses failures are binary_ng TT_FATALs and "DID NOT RAISE" inside the loss op; the tracker's native run shows the same errors.
- Unit dir 197/197, golden 22/22, 0 programs. Host µs/call is still at or below stock: c1 9.10 vs 9.34, c3 22.94 vs 23.47.
- **Remaining spec conflict (finding, needs a human edit):** in the spec cell (list/tuple, bf16, TILE, all four keywords), rank ≠ 4, a zero dim, L1 interleaved and a non-covering width shard still raise the spec's ValueError, where stock answers. `test_gen_empty_malformed_refused` and the golden refusal loose cases (rank3, l1_interleaved, shard_not_covering) pin that ValueError. That is 102 of the 3024 probe calls. None of the ttnn tests runnable on this board uses that spelling. Closing it needs the spec, `feature_spec.LOOSE_CASES` and the acceptance test changed together.
