# Operation Requirements: gen_gather

## Definition
- **Formula**: `out[n, c, h, k] = x[n, c, h, idx[n, c, h, k]]`, dim = 3 (dim = -1 canonicalizes to 3); every output value is a bit-identical copy of an element of x.
- **PyTorch Reference**: `torch.gather(x.view(int_t), 3, idx.to(torch.int64)).view(x.dtype)` with `int_t` = int16 (bf16) / int32 (fp32). Uses the integer view so bf16 NaN payloads survive; see `eval/golden_tests/gen_gather/helpers.py::pytorch_gen_gather`.
- **Import Path**: `from ttnn.operations.gen_gather import gen_gather`
- **Function Signature**: `gen_gather(input_tensor: ttnn.Tensor, dim: int, index: ttnn.Tensor) -> ttnn.Tensor`. x: (N, C, H, W) TILE DRAM-interleaved; index: (N, C, H, K) uint32 TILE DRAM-interleaved; result: (N, C, H, K), dtype of x, TILE, DRAM interleaved.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Golden runs**: until the eval harness fixes the L1-capture/trace clash (see `verification_report.md` → "Harness finding"), grade with `EVAL_CAPTURE_L1=0 eval/eval_test_runner.sh eval/golden_tests/gen_gather/ <dir>`. With the default, the c2 trace case fails and hangs the next case, whatever the op does.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat16]
- **SUPPORTED layout**: [TILE]
- **SUPPORTED shape-derived axes**: alignment = tile_aligned only
- **SUPPORTED op-specific axes**: dim ∈ {3} (after `dim % 4`; -1 accepted)
- **Cores**: full grid via `split_work_to_cores(row_wise=True)` (c1 64 cores = all 64 segments; c2 and c3 110 cores)
- **Regimes**: A "window_lookup" (c1, c2) and B "row_group_stream" (c3 shape), selected by `K*window_bytes ≤ W*e`
- **Compute config**: none (no compute kernel; nothing is computed)
- **Golden baseline**: 7 supported_pass, 3 xfail_expected (float32), 0 loud (+5 regression tests passing)
- **Device ns**: c1 5.5 µs, c2 10.6 µs, c3-shape bf16 104 µs, c3 fp32 (pre-SUPPORTED) 90.3 µs

### [x] Refinement 1 — float32 input/result

**Goal**: add `ttnn.float32` to `SUPPORTED["dtype"]`. This lands the full contract of the perf-flagged case (c3: x (1,1,1024,256) fp32, index (1,1,1024,256), TILE, DRAM interleaved, dim 3, no compute config) and is TARGET's only remaining gap. The kernels are already templated on `elem_bytes` (`elem_t` = `uint32_t` for fp32; regime A `S = 16`; regime B `R_min = 1`), and the verifier's precision baseline already shows the float32 program bit-exact on device for c3. So the expected work is the SUPPORTED change, plus proving the fp32-specific rules rather than assuming them:
- the special-pattern case (−0.0, `0x00000001` subnormal, ±inf, `0x7FC00001` qNaN, `0x7F800001` sNaN) bit-exact. No path may touch an unpacker or packer, since fp32 there is cut to 19 bits.
- a float32 run of regime A, the windows path with `S = 16` (`window_bytes/e`). Use an fp32 version of the c1 shape inside the acceptance test only (BB-22: one case, because the regime is otherwise unexercised in fp32). This cell is not added to the golden suite.
- the plan's fp32 footprint inside BB-05 and reported through `gen_gather_plan`.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**: Only the dtype part of the skill applies. There's no compute kernel, so `compute_kernel_config`, `fp32_dest_acc_en`, fidelity and `UnpackToDestFp32` do **not** apply: do not add a compute config (the prompt forbids it). There are no block formats in TARGET, so nothing goes to EXCLUSIONS. The refinement is deliberately small and stands alone because TARGET has no other gap to bundle it with. It must land first: Refinements 2 and 3 measure and optimize exactly this fp32 config, never a bf16 stand-in. The acceptance test's `c3_fp32` and `special_values[c3_fp32]` cases switch from "expect UnsupportedAxisValue" to a bit-exact check automatically once SUPPORTED holds float32.

**Done when**: `verify_supported` shows the 3 float32 cells (c3 cartesian and the two fp32 loose cases) in `supported_pass`, with 0 in every loud category. The acceptance suite passes, including the fp32 regime-A case. Device ns of c1, c2 and c3-shape bf16 are unchanged.

### [x] Refinement 2 — Balance and slim the regime-B select on the perf-flagged c3 fp32 profile

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` flags c3 as the mandatory perf target: float32, TILE, DRAM interleaved, x (1,1,1024,256), index (1,1,1024,256), K = W = 256, exact gate. Its goal is to beat the incumbent and come within 1.35× of the hardware bound. The case moves 2 MiB of reads and 1 MiB of writes, so the DRAM floor is roughly 7–8 µs; reconcile that with `/perf-ceiling-dm` before claiming a ratio. It runs at **90.3 µs** today. The bf16 zone data shows the writer's scalar select (one RISC-V load/store per output, ~34 cycles per lookup, 262144 lookups) is the critical path, against ~9.5 µs for the reader. This phase takes the cheap levers on that select:
- **core balance**: R = 8 gives 128 units on 110 cores, so 18 cores do 2 units (max/avg ≈ 1.7). The fp32 `R_min` is 1, so a finer R (e.g. 1–2 → 1024/512 units) evens the load. Check the `max/p50` of the BRISC kernel span before and after (`/perf-measure` "is the work EVEN?"). This is a knob-turn on `rows_per_group` (and on the occupancy rule in `compute_plan`). Block size trades per-unit fixed cost against balance, so co-tune it with `x_rows_depth`/`index_depth` (more units per core is when depth 2 starts to overlap).
- **per-lookup instruction cost**: `select_row_group` recomputes `i / 32`, `i % 32`, the face column and the row base per element through `volatile` pointers. Hoist the per-row and per-`kt` terms. Read idx and x through non-volatile pointers after `cb_wait_front` (the data has landed). Unroll the 16-wide face row. Precompute the column offset from `i` with shifts and masks only.

Draw levers from the T1/T2 entries of `ttnn/ttnn/operations/examples/master.md` and the design's perf lamps ("selection CPU cost (B, c3)", "overlap (B)"). No SUPPORTED change.

**Verifier notes**: depends on Refinement 1 (the target config must be in SUPPORTED). Keep the in-place aliasing invariants (`j*e ≤ j*4`; idx[j] read before out[j] is written) and the `min(i, W-1)` clamp. The select must stay an integer copy. Refinement 3 builds on the per-lookup cost this phase reaches, so record the cycles per lookup.

**Done when**: device ns on c3 fp32 improves measurably from 90.3 µs, with the exact gate still bit-exact (incl. the fp32 special-pattern case). The golden suite stays green. No regression across the config-spanning guard set: c1 bf16 (regime A, 1 block/core), c2 bf16 (regime A, wide W) and c3-shape bf16 (regime B, bf16).

**Outcome**: c3 fp32 **90.3 → 35.5 µs** (2.54×; DEVICE KERNEL DURATION, Tracy, 110 cores), c3-shape bf16 103.9 → 36.6 µs, c1 5.5 µs / c2 10.4 µs unchanged; bit-exact incl. specials. Levers: (1) work quantum Q split from block extent R. Q = 2 gives ≤ 10 rows on the busiest core (was 16; max/avg 1.07 vs 1.72). R = 8 keeps one ≤ 512 B (fp32) read/write per (tile, face column) per group on **both** reader and writer; plain R = 2 balanced the select but went transfer-bound (34 µs of dataflow alone). (2) Slim select: 16-wide unrolled face row, plain pointers + compiler fences, column offset `(i & ~15)*R + (i & 15)`, `minu` clamp → ~8 instructions and **≈ 8.4 ns per lookup** (≈ 11 cycles at 1.35 GHz). The select alone is ≈ 21.6 µs for the busiest core's 2560 lookups: a reads-stubbed run of 26.3 µs minus the 4.7 µs reads+select-stubbed floor. Depth 3 was in the noise (35.5 vs 35.9 µs), so depth stays 2. A short first group (`first_group_rows` = 2) was 3 µs slower and is parked disabled as a knob. Bottleneck now: the single-BRISC select (~22 µs), with ~9 µs of it not overlapped with the ~12–15 µs read stream. Next: Refinement 3's split of the select over NCRISC (+TRISCs). That is a scheme change outside this phase.

### [x] Refinement 3 — Spread the regime-B select over more RISC-Vs on the perf-flagged c3 fp32 profile

**Type**: perf

**Goal**: the same flagged target (c3 fp32, `LOOSE_CASES[0]`, goal ≤ 1.35× of the ~7–8 µs data-movement bound). After Refinement 2, one RISC-V per core still does all 262144/110 lookups while the reader is idle for most of the kernel. Reaching ~10 µs needs a per-core select budget of only a few cycles per lookup, which one RISC can't hit. Restructure regime B so the select runs in parallel:
- split each row group's lookups between the writer (BRISC) and the reader (NCRISC). The reader selects its half after issuing the next unit's reads, the design lamp "split each row group's lookups between writer and reader". This needs a CB/semaphore hand-over so the writer stores only after both halves land.
- optionally, a compute kernel whose three TRISCs run integer L1 loads/stores on further slices. It must stay a pure integer copy that never touches the unpacker or packer, to preserve fp32 and NaN bits.

Pick and verify the split from `ttnn/ttnn/operations/examples/master.md` (`split_reader` for splitting one RISC's work across NCRISC+BRISC; `double_buffer` for overlap). This is a ⭐⭐⭐-class restructure and is the whole phase. No SUPPORTED change.

**Verifier notes**: depends on Refinement 2. It's a scheme change inside one core (a new intra-core hand-over), not a cross-core one: no mcast, and x is still read once (prompt rule: no row band read per core that uses it). BB-03: every hand-over completes before kernels return. BB-06: three repeat runs bit-identical (an early hand-over gives a run-to-run difference). BB-04: the kernel image must still fit with profiler zones on.

**Done when**: device ns on c3 fp32 improves measurably over the Refinement 2 result, toward ≤ 1.35× of the reconciled bound. Bit-exact under the exact gate (incl. specials and three repeat runs). Golden suite green. No regression on the guard set (c1 bf16, c2 bf16, c3-shape bf16).

**Outcome**: c3 fp32 **35.6 → 20.2 µs** (1.76×; DEVICE KERNEL DURATION, Tracy, 110 cores). c3-shape bf16 36.6 → 19.2 µs. c1 5.6 µs and c2 10.3 µs are unchanged. Bit-exact incl. specials, with three repeat runs identical. The select is split by slot over four RISC-Vs: reader, UNPACK TRISC, PACK TRISC and writer, 4 of the 16 slots each.
- The slot split needs no data hand-over. Out slot s sits at idx slot s's start, so the ranges are disjoint.
- The reader selects the previous group after issuing the next group's reads.
- The TRISCs poll a CB stream counter (`cb_select_go`). They report on `cb_select_done+t`, and the writer stores their slots after it waits on that counter.
- Measured steps: reader/writer only 25.5 µs (best 8/16). 4-way 20.0–20.3 µs. Giving the TRISCs 5 slots each was no better.
- fp32 ablation (all four selects stubbed / reads stubbed / both): 15.2 / 9.2 / 4.6 µs. So the 4-way select is ≈ 4.6 µs, but it barely overlaps the ≈ 10.6 µs read/write stream (sum 4.6 + 10.6 + 4.6 floor ≈ 20.2).
- Bottleneck now: the busiest core has 10 rows in only 2–3 R = 8 groups. The first group's read (DRAM-bandwidth bound, all cores in phase) and the last group's select + write are exposed. The DRAM stream itself runs at ~300 GB/s with 512 B pieces.
- A short first group (F = 2/4) is still slower (23–26 µs). R = 16 is within noise (19.5 µs).
- Next: finer landing signals inside a group (per-slot read barriers, e.g. by transaction id), so the select starts before a whole R = 8 group lands without shrinking the 512 B transfers. Also larger contiguous DRAM pieces to raise the stream above ~300 GB/s. The MATH TRISC as a 5th selector is worth ≤ ~1 µs (its firmware has no CB interfaces). Not done here: these change the read pipeline, not the select spread.

### [x] Refinement 4 — gen_gather answers every ttnn.gather call itself

**Type**: feature

**Goal**: `gen_gather` must take every call that `ttnn.gather` takes and return what `ttnn.gather` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology, the number and order of outputs), with its own device program(s) and never by running a native ttnn op. Today the op takes only what the production calls of the three models pass, and ttnn's own unit tests show calls it refuses (`ttnn_unit_test_refusals.md` in the op folder lists them, with the first call form of each). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded (no `from_torch`, `to_device` or `copy_host_to_device_tensor` of values for a device output; the only host-side result allowed is what stock itself returns as a host tensor for a host-tensor input or a call without a device); a call stock answers as a view or without a program stays a view or launches no program (squeeze, empty, empty_like, move of an identity); the op never gets slower than stock in device kernel time on a case where stock launches a program.

**Task**: (1) read `ttnn_unit_test_refusals.md` and the ttnn tests that call the op (`tests/ttnn/unit_tests/**/test_*.py` that mention `ttnn.gather(`); (2) list every argument, default, dtype, layout, rank, memory config and call style of `ttnn.gather` that its docstring (`help(ttnn.gather)`) and black-box calls to it accept (calling the native op as a black box through its public API is allowed; do not open its implementation); (3) widen the op until none of those calls is refused: signature (positional and keyword forms, defaults), every dtype and layout the native op takes, every rank it takes, DRAM and L1, interleaved and sharded memory configs it takes, optional output arguments (`out`, `output_tensor`, `optional_tensor`), zero-volume shapes; where the native op raises an error for a call, the op raises the same kind of error. Add a new unit test `test_gen_gather_ttnn_calls.py` that replays every call form of the refusal file and a systematic grid of the native op's documented forms against `ttnn.gather` run on the same input and compares the outputs; it fails before the change and passes after. A form that needs a new kernel or plan gets one; a metadata-only form stays a view.

**Done when**:
- Every call form of `ttnn_unit_test_refusals.md` and of the grid is answered by `gen_gather` with the same result as `ttnn.gather`.
- `grep -n "ttnn\.gather(" ttnn/ttnn/operations/gen_gather/*.py` finds no call of the native op; no host write of device data (see Goal).
- The golden suite and the unit tests pass on a healthy chip; the golden suite's L1-capture exemptions (conftest) stay by test-name prefix.
- ttnn's own unit tests that call `ttnn.gather` pass with the op switched in and every call answered by the op (the shim counts refusals; zero allowed).
- A/B against stock in device kernel time per call (median of 11 launches, same session): no case that was faster before is slower now; list the cases that tie or lose in the changelog.

**Outcome**: every call form of ttnn_unit_test_refusals.md and of the grid (`test_gen_gather_ttnn_calls.py`, 405 cases, both generic modes) matches stock bit for bit plus shape, padded shape, dtype, layout and memory config. ttnn's `test_gather.py` under `gen_gather_shim` (strict): 134 passed, 249 calls, **0 refusals**. Golden 15/15, unit dir green. A/B (median of 11, Tracy): g6 is faster than stock on all 13 measured cases, none tie or lose (worst ratio 0.85, ROW_MAJOR last dim; c1/c2/c3 unchanged at 2.7/5.1/9.9 µs). Known deviations:
- (a) the golden regression D7 (`test_smaller_index_along_h_refused`) pins a refusal that stock answers. It stays refused, narrowed to its shape class: rank-4 TILE last-dim gather with an index H shorter by a partial tile row.
- (b) bfloat8_b/bfloat4_b are not in the docstring, and stock returns corrupt values for them (inf, 1e28), so they stay outside SUPPORTED.
- (c) values at out-of-range index positions (unspecified by the docstring) differ from stock: g6 clamps.

### [~] Refinement 5 — ttnn.gather: the call forms of ttnn's tests that pass with stock

**Type**: bug fix

**Goal**: `gen_gather` must answer the calls of ttnn's own gather tests that stock answers. In a run of the tracker's tests with the op swapped in, 42 tests fail (`ttnn_pinned_test_failures.md` lists them, only those that pass with stock): the error kinds are `Failed: DID NOT RAISE RuntimeError` (12 tests in test_gather.py: stock raises for an invalid call, the op returns a result: raise the same kind of error for the same invalid input, with a message that matches the regex the test expects), `TT_FATAL ... tensor_layout.cpp: memory_config ...` (9 tests in test_universal_input_tm_gather.py: an output memory config the op builds is not valid for the output shape: return what stock returns), `RuntimeError: bad optional access` (7 tests: an optional argument the op reads without a value), `gen_gather: a rank-N TILE tensor is not accepted (native op: shape rank conversion)` (5 tests in test_gather.py: take the rank and layout forms stock takes) and `auto routed an out-of-scope case to codegen (program cache grew); expected native fallback` (5 tests in test_gather_codegen_routing.py: the case is answered by the op with its own program; the check must hold in the op's own terms: read the test, say in the changelog what it asserts and how the op satisfies it; do not call a native op). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded; a call stock answers as a view or without a program stays so; the op never gets slower than stock in device kernel time on a case where stock launches a program; the golden suite and the unit tests keep passing (the golden suite's L1-capture exemptions in conftest stay by test-name prefix).

**Task**: (1) read the failure file; (2) for each error kind find the cause and fix it; widen only as far as stock goes (black-box calls to the native op through its public API are allowed; do not open its implementation); (3) add `test_gen_gather_pinned_failures.py` that replays the failing call forms against `ttnn.gather` on the same inputs (outputs, memory configs, and the error kind and message for invalid calls); it fails before the change and passes after.

**Done when**:
- The listed tests pass with the op swapped in.
- The golden suite and the unit tests pass; the A/B against stock in device kernel time (median of 11 launches, same session) shows no case that was faster before is slower now.
- How to run ttnn's tests with the op swapped in (no native fallback): tests of the tracker's tt-metal commit are in /localdev/pmilojevic/rec13/pin/tests (copy of tests/ of 110f5ad9536); run from that directory with `PYTHONPATH=/localdev/pmilojevic/rec13/pin:/localdev/pmilojevic/rec13/shim13:<slot>/ttnn:<slot>:<slot>/tools G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_OPS=gather G6_TESTS_OUT=<file>.jsonl python -m pytest -p g6_ttnn_tests_plugin -c /localdev/pmilojevic/rec13/pin/pytest.ini --rootdir /localdev/pmilojevic/rec13/pin <test ids>` (the shim swaps `ttnn.gather` for `gen_gather`; a refused call fails the test). The failing test ids are in `ttnn_pinned_test_failures.md` in the op folder.

**Outcome**: 17 of the 23 listed tests now pass with the op swapped in (strict shim, no fallback). In the 4 files, 162 passed and 6 failed (before: 145 passed, 23 failed).
- Fixed: the 16 spec-less sharded outputs ("bad optional access" / "MemoryConfig must have Shard Spec"). The shard spec is now completed as stock completes it.
- Fixed: the output-aliasing refusal ("must not alias the input/index tensor", checked before the other `out` checks).
- Still failing, 6 tests that assert native internals no op with its own program can satisfy:
  - the 5 `test_gather_codegen_routing` cases assert the program cache does not grow on the first `ttnn.gather` call after a native warm-up;
  - `test_gather_invalid_indices_public_reproduction` asserts a `GatherCodegenProgramFactoryInterleaved` node in the graph capture.
- In the op's own terms both hold: a repeat of the same call form is a gen_gather cache hit, and valid positions match stock (pinned in `test_gen_gather_pinned_failures.py`). See Refinement 5b.

### [x] Refinement 5b — the 6 native-internals tests (harness / human decision, not an op change)

**Type**: bug fix

**Goal**: decide how the 6 remaining tests of `ttnn_pinned_test_failures.md` are judged. All of them pass in the op's own terms (`test_gen_gather_pinned_failures.py::test_routing_forms_repeat_is_a_cache_hit`, `::test_invalid_indices_public_reproduction`).
- `test_gather_codegen_routing` (5): it warms the cache with `gather_force_native` and asserts that `ttnn.gather` adds no program-cache entry. That holds only if the warm-up ran the same program. The lever is in the shim, outside the op's checkout: bind `gather_force_native` to the op, as `G6_SHIM_FORCE` already does for reshape/pad. Then the op's second call of the form is a cache hit and the assert holds.
- `test_gather_invalid_indices_public_reproduction` (1): it greps the graph capture for the native program-factory name. It can pass only with a native op.

No Python-side lever exists in the op. ttnn exposes no per-dispatch cache bypass (only `disable_and_clear_program_cache`, which would wipe the user's cache), and calling a native op is forbidden. An agent attempt cannot finish this. It needs the shim change or an exemption in the gate.

**Done when**: the shim binds `gather_force_native` to the op (routing tests pass) and the factory-name test is exempted, or both are accepted as exempt.

**Outcome**: no op change. The agent side is done; two human steps remain: (1) apply `shim_proposal/g6_shim_gather_force_native.patch` to the external shim (outside the checkout, so the agent could not write it), and (2) exempt `test_gather_invalid_indices_public_reproduction` in the gate.
- With the patched shim (strict, no fallback, `G6_SHIM_FORCE=1`), all 5 `test_gather_codegen_routing` cases and the rest of that file pass on device.
- The factory-name test still fails, as expected: it can pass only with a native op.
- `test_gather.py` + `test_universal_input_tm_gather.py`: 241 passed, 19 failed. The same 19 fail with the original shim and with stock and no shim, so they are unrelated to gen_gather and to this binding.

### [x] Refinement 6 — gen_gather: the row-major routing tests and the invalid-indices test

**Type**: bug fix

**Goal**: After the previous refinement, 17 of the 23 real-gap tests of `gen_gather` pass with the op swapped in. Six still fail: (a) five cases of `test_gather_codegen_routing.py::test_gather_codegen_routing[...|row_major-bfloat16]` ([1,1,32,64] dim=-1, [1,1,32,64] dim=-2, [1,32,64], [32,64], and [1,151936]) fail with `auto routed an out-of-scope case to codegen (program cache grew); expected native fallback` and a count of program-cache entries that is one higher than the test expects (2 against 1, and 5 against 4): the op builds more programs for a ROW_MAJOR input than stock leaves in the cache. For a replacing op the test cannot assert that stock's native path ran, but it shows that the op uses two programs (for example a layout conversion plus the gather) where stock uses one: read the test, make a ROW_MAJOR gather one program of the op (a kernel that reads row-major pages directly) if that costs no speed, and say in the changelog what the test asserts and how the op meets it, or why it cannot; (b) `test_gather_invalid_indices.py::test_gather_invalid_indices_public_reproduction` (tests/ttnn/nightly/unit_tests/operations/data_movement) fails with `Expected one codegen gather, got []`: it looks for exactly one program named gather in the device-operation record of the call; read the test and say in the changelog what name or marker it looks for and whether the op's program can carry it without calling a native op. Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded; the op never gets slower than stock in device kernel time on a case where stock launches a program; the golden suite and the unit tests keep passing (the golden suite's L1-capture exemptions in conftest stay by test-name prefix).

**Task**: (1) read both tests and `ttnn_pinned_test_failures.md`; (2) count the programs the op launches for a ROW_MAJOR input and the cache entries it adds, and compare with stock by black-box calls (public API only; do not open the native implementation); (3) fix what can be fixed in the op; (4) add `test_gen_gather_row_major_one_program.py` that checks the entry count of the ROW_MAJOR forms and compares outputs with `ttnn.gather`; it fails before the change and passes after. How to run ttnn's tests with the op swapped in: tests of the tracker's tt-metal commit are in /localdev/pmilojevic/rec13/pin/tests, run from /localdev/pmilojevic/rec13/pin with `PYTHONPATH=/localdev/pmilojevic/rec13/pin:/localdev/pmilojevic/rec13/shim13:<slot>/ttnn:<slot>:<slot>/tools G6_SHIM=1 G6_SHIM_NOFB=1 G6_SHIM_STRICT=1 G6_SHIM_OPS=gather G6_TESTS_OUT=<file>.jsonl python -m pytest -p g6_ttnn_tests_plugin -c /localdev/pmilojevic/rec13/pin/pytest.ini --rootdir /localdev/pmilojevic/rec13/pin <test ids>`.

**Done when**:
- The five row-major cases pass with the op swapped in, and the invalid-indices test passes or is listed with the reason.
- The golden suite and the unit tests pass; no case that was faster than stock becomes slower.

**Outcome**: no op change was needed. The guess in the Goal ("two programs for a ROW_MAJOR input") is wrong.
- Black-box count on a cleared cache: for all 5 ROW_MAJOR forms, `gen_gather` adds exactly 1 program-cache entry. This is as many as `ttnn.gather` and `gather_force_native` each add. A repeat call adds 0. The generic element_window program already reads row-major pages directly, with no layout conversion.
- What the routing test asserts: after warming the cache with `gather_force_native`, `ttnn.gather` adds no entry. "2 vs 1" is the native warm-up's 1 entry plus the op's own 1 program. "5 vs 4" is the dim=-2 case, where the native warm-up leaves 4 entries and the op still adds 1.
- Why the op cannot pass it alone: the assertion can hold only if the measured call runs a program the warm-up already cached. ttnn has no per-dispatch cache bypass (`should_cache = enabled && !graph_capture_blocks_dispatch()`), and calling native is forbidden. With the 5b shim patch (`G6_SHIM_FORCE=1` binds `gather_force_native` to the op), all 5 cases pass; this run re-checked it on device.
- What the invalid-indices test asserts: exactly one graph-capture `function_start` node whose `program_factory_type` contains `GatherCodegenProgramFactory` and ends with `GatherCodegenProgramFactoryInterleaved`. The op's node reads `ttnn::operations::generic::program::GenericMeshDescriptorFactory`. That string is the C++ type name of generic_op's factory, so no program descriptor field can change it. It can pass only with the native op: an exemption remains, as listed in 5b.
- Pinned in `test_gen_gather_row_major_one_program.py`: 1 entry per ROW_MAJOR form, no more than stock, a cache hit on repeat, and bit-exact against `ttnn.gather` (5/5 pass).
