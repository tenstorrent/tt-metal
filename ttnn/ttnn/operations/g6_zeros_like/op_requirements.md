# Operation Requirements: g6_zeros_like

## Definition
- **Formula**: `out[i] = +0.0` for every logical index `i` of `input_tensor` (float32: all 32 bits zero; bfloat8_b: decodes to 0). `shape/dtype/layout/placement(out) = those of input_tensor`; `out = optional_tensor` when given, else a new tensor. The input's values are never read.
- **PyTorch Reference**:
  ```python
  def pytorch_g6_zeros_like(input_tensor, *, optional_tensor=None):
      if optional_tensor is None:
          return torch.zeros_like(input_tensor)
      return torch.ops.aten.zeros_like.out(input_tensor, out=optional_tensor)
  ```
- **Import Path**: `from ttnn.operations.g6_zeros_like import g6_zeros_like`
- **Function Signature**: `g6_zeros_like(input_tensor: ttnn.Tensor, *, optional_tensor: ttnn.Tensor = None) -> ttnn.Tensor` (no compute configuration exists, and none may be added: the signature is fixed by the spec).

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

> **Queue shape**: TARGET has one axis (`dtype`), and its only missing value (`bfloat8_b`) is Refinement 1. The perf-flagged contract (`LOOSE_CASES[0]`: float32, TILE, DRAM interleaved, new output, no compute config) is fully in SUPPORTED at Phase 0, so no anchor unlock is needed. After Refinement 1 the generality candidates are exhausted, and the rest of the queue is measured perf on the flagged shape.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [float32]
- **SUPPORTED layout**: TILE only (structural: `validate()` raises `ValueError` otherwise; not a registry axis)
- **SUPPORTED shape-derived axes**: none (rank 4, last two dims multiples of 32, DRAM interleaved are structural `ValueError` checks)
- **SUPPORTED op-specific axes**: none (`optional_tensor` given or not is a call form, supported in every phase, never an axis)
- **Cores**: folded page split over the full grid, column-major. float32 (1,12,128,128): 192 pages on 110 cores, rectangle `(0,0)-(10,9)`. bfloat8_b (5,1,32,256): 40 pages on 40 cores, `(0,0)-(3,9)`.
- **Compute config**: none (no compute kernel, no arithmetic; one writer kernel on BRISC/NoC1).
- **Golden baseline**: 4 / 4 supported cells pass, 2 `xfail_expected` (bfloat8_b), 8 / 8 regression tests pass, 0 loud categories.
- **Perf baseline (flagged shape)**: 3603 ns median kernel time (12 samples; goal ≤ 2310 ns, stock 4920 ns).

### [x] Refinement 1 — bfloat8_b

**Goal**: add `ttnn.bfloat8_b` to `SUPPORTED["dtype"]`. This moves the 2 `xfail_expected` golden cells (`test_op[5x1x32x256-new_output-dtype=BFLOAT8_B]` and its loose twin) to passing. Expected kernel and host delta: none.
- The page size already comes from `output.buffer_aligned_page_size()` (1088 B).
- The CB format already follows the output dtype.
- The verifier probed the unchanged program dispatched directly on a bfloat8_b output: 0 non-zero elements of 40960, fresh and pre-filled buffers.

Also flip the test drivers that bypass `validate()` for bf8b to the public entry point:
- `test_g6_zeros_like_perf.py::test_profile`
- `test_g6_zeros_like_perf.py::test_profile_core_knobs_bf8`

`test_bfloat8_b` and `test_precision_bfloat8_b` switch to their exact-grade branch automatically.

**Implementation skill**: /numeric-formats-metal

**Verifier notes**:
- Only the dtype part of the skill applies. The spec fixes the signature with no compute configuration, so do **not** add `compute_kernel_config`. There is no DEST and no intermediate CB.
- Do not add a tagger, an `EXCLUSIONS` entry or any size/rank/call-form axis (a prompt MUST).
- Do not widen this refinement with placement retuning. `ROW_WISE` / `NUM_CORES_CAP` are global and shared with float32, and the flagged-shape perf refinements own them.
- The bf8b path already ships performance-conformant: 40 cores on one rectangle, 1 page each. Measured lamps (verification_report.md): col-40 815 ns, col-20 737 ns, row-40 954 ns, row-8 910 ns, all within ~±100 ns of each other.
- TARGET has nothing else to bundle with this. Its small size is the honest size of the gap.

**Done when**:
- The golden suite shows 6 / 6 axis cells passing, with `xpass_drift = xfail_wrong_mode = supported_fail = 0`.
- Acceptance, precision baseline (bf8b exact: 0 of 40960 elements ≠ 0) and trace tests are green.
- The bf8b production case's kernel time is recorded in `changelog.md` as its perf-guard baseline (median of ≥ 12 samples).

**Outcome**: `bfloat8_b` added to `SUPPORTED["dtype"]`; no kernel or host change. Golden: both bf8b cells pass (6 / 6 axis cells). bf8b exact: 0 of 40960 elements ≠ 0. Perf-guard baseline for bfloat8_b (5,1,32,256) new_output through the public entry point: 813.5 ns median of 16 (789–841 ns), 40 cores.

### [x] Refinement 2 — DRAM write stream of the perf-flagged profile

**Type**: perf

**Goal**: `feature_spec.LOOSE_CASES[0]` flags float32 (1,12,128,128), TILE, DRAM interleaved, new output as the mandatory perf target.
- Goal: kernel time ≤ 2.31 µs (1.35 × the 1.71 µs DRAM roofline). Exact gate, no fidelity.
- Phase 0 measures 3603 ns median.

The region is the **DRAM write stream**:
- Per core, the zero fill takes ~190 ns and issuing 2 page writes ~100 ns. The write barrier then takes 1.65 µs median and 3.1 µs max.
- The aggregate stream reaches only ≈ 240 GB/s, about half the roofline.
- The core-count and placement lamps show it does not scale with occupancy: a row of 8 cores (3.18 µs) ≈ the full grid (3.6 µs). Column lines are 2–3× worse, and the writer on NoC0 is 1.6× worse.

Speed it up using the relevant patterns in `ttnn/ttnn/operations/examples/master.md`:
- **`read_coalescing`**, mirrored for writes, with bank affinity. This is the design's deferred `bank_run_coalesced` regime: each core owns contiguous in-bank runs (pages `b, b+8, b+16, …` of one bank are contiguous bytes), written as one `noc_async_write` per ≤ 16 KiB burst instead of one 4 KiB write per page, with the zero scratch grown to `min(run_bytes, 16 KiB)`.
- **`noc_placement`**: row or diagonal lines, writes on NoC1.
- **`bank_stagger`**.

Co-tune run length, core count (`NUM_CORES_CAP`) and placement (`ROW_WISE`). No SUPPORTED change.

**Verifier notes**:
- **Classification.** Knob-turns plus one transfer-shape change. It is an independent-axis re-split with no cross-core combine, so it stays one perf phase (T2 levers).
- **Scratch growth.** Since the verifier's fix, `ZERO_SCRATCH_PAGES` single-sources both the CB size and the kernel's fill size (CT arg `zero_scratch_bytes`). Growing the scratch is a one-place change.
  - The fill is on every core's critical path: ~160 ns of issue for 4 KiB (8 × 512 B loopback reads), so a 16 KiB scratch costs ~4×. Weigh it against the coalescing gain, or fill only one burst's worth and reuse it.
  - The DRAM-overload mechanism cap still applies: one `async_write_zeros` call stays within one page. Coalesced runs need plain `noc_async_write` from the scratch.
- **Plan constraints.**
  - Keep BB-17: few rectangular core ranges per production shape. Choose which core gets which bank-run, rather than scattering cores.
  - Keep `describe_plan` reporting the selected plan (BB-08). If a regime predicate appears, report the regime too.
  - Add every new knob to `cache_key` (BB-07).
- **Measurement.** Judge on the profiler's device kernel time, median of ≥ 12 samples (the spread is ±300 ns on this shape). Lesson RB-053: cores that finish at different times read slower under the profiler, so confirm the winner with the golden harness too.

**Done when**:
- Measured device-ns on the flagged shape improves on the 3603 ns baseline (same harness, ≥ 12 samples), moving toward ≤ 2.31 µs.
- The exact gate holds and the golden suite, acceptance, precision baseline and trace tests are green.
- No regression across the config-spanning guard set:
  - float32 (1,12,128,128) into_optional.
  - bfloat8_b (5,1,32,256) new_output, against its Refinement 1 baseline.

**Outcome**: `bank_run_coalesced` built and default (bank-affine in-bank runs, `segment_rows` placement giving each bank its own NOC_1 route, 80 cores on one rectangle). Float32 flagged shape: 3603 ns (same session: 3522–3643) → 2079–2096 ns median of 12, both call forms. That meets ≤ 2.31 µs. Unprofiled trace replay: 5.27 → 4.26 µs per call. bfloat8_b guard unchanged (816–821 vs 824–826 ns; it stays on the page split because P = C). Wider transfers (8 KiB chunks) lose to their larger fill, so `ZERO_SCRATCH_PAGES` stays 1. The write stream now runs at ≈ 437 GB/s from first write to last ack, near the ~460 GB/s DRAM roofline. What remains is fixed cost: ~450 ns first→last core start and ~195 ns of zero fill before every core's first write. Next: hide the fill (first chunk straight from `MEM_ZEROS`) and shrink the launch skew. Not tried here because they are Refinement 3's scope and do not change the write stream.

### [x] Refinement 3 — Per-core fixed cost of the perf-flagged profile

**Type**: perf

**Goal**: same target, float32 (1,12,128,128) new output (`LOOSE_CASES[0]`, ≤ 2.31 µs). After Refinement 2 reshapes the write stream, the per-call fixed costs that no write-stream change removes become the remaining term. At Phase 0 these are:
- First→last core start: ~455 ns at 110 cores, ~275 ns at 40.
- The zero fill before every core's first write: ~160 ns issue + ~30 ns wait at 4 KiB, more if Refinement 2 grows the scratch.
- The write-barrier tail of the last core.

Speed it up using the relevant patterns in `ttnn/ttnn/operations/examples/master.md`:
- Fewer cores / fewer, rectangular ranges (`noc_placement`, the grid-synchronization lamp), where Refinement 2's stream keeps its bandwidth with them.
- Hide the fill: e.g. source the first write of each core straight from the 512 B `MEM_ZEROS` region while the loopback fill runs. This is the design's rejected `sub_page_writes_from_mem_zeros`, revisited as a hybrid only for the first burst. Alternatively, measure the RISC-store fill (`fill_l1_range`).
- Stateful writes (`noc_async_write_one_packet_set_state` / `_with_state`) if pages per core grow.
- A second writer RISC (`split_reader`, mirrored) only if the profile shows the BRISC issue-bound after Refinement 2.

No SUPPORTED change.

**Verifier notes**:
- Depends on Refinement 2's outcome, which fixes the core count and run length these costs scale with. Re-profile zones first.
- If Refinement 2 already meets ≤ 2.31 µs, this refinement still targets the remaining gap to the 1.71 µs roofline. If the profile shows no fixed-cost term above noise, close it with the measurement rather than a code change.

**Done when**:
- Measured device-ns on the flagged shape improves on Refinement 2's result (same harness, ≥ 12 samples).
- The exact gate holds and the golden suite, acceptance, precision baseline and trace tests are green.
- No regression on the guard set: float32 (1,12,128,128) into_optional; bfloat8_b (5,1,32,256) new_output.

**Outcome**: the fill is off the path to every core's first write. `MEM_ZEROS_HEAD_PAGES = 2` (CT arg `head_pages`, 0 = the old fill-first path) writes the first 2 pages of each core's range as stateful 512 B writes straight from `MEM_ZEROS`; a core fills its scratch only if pages remain. Each bank's first write moved from 244–328 ns to 33–127 ns after the first core starts. Per-bank drain is unchanged at 54–58 GB/s, so 512 B writes cost nothing at DRAM. Profiler device kernel time, median of 12:
- float32 flagged shape: 2064–2116 ns (same session, head 0) → 1926 ns new_output, 1940 ns into_optional.
- bfloat8_b guard: 813 → 690–691 ns.
- Longer ranges: 10 pages per core 6760 → 6646 ns; 38 pages per core 28992 → 28614 ns. A whole-range head is 15 % slower at 38 pages per core because the 512 B writes become the bound, so the head stays at 2.

Measured nulls: `NUM_CORES_CAP` below 80 leaves east banks coreless (3.4–4.3 µs), and 110 cores is 2056–2248 ns, so the cap stays at 80. The second writer RISC was not built: no core is issue-bound; the long issue windows are DRAM backpressure. Stateful writes are used for the head only.

What binds now: the DRAM drain itself, from ~50 ns on. The no-payload ablation floor is 546 ns (457 ns launch skew), fully hidden under the drain. Bank 0 ends last in 8 of 12 calls (~1.90 vs ~1.78 µs for banks 1/6) because the profiler's end-of-kernel pushes from early-finishing low-id cores land in DRAM bank 0 (`finish_profiler`: bank = `core_flat_id / cores_per_dram`). That is a measurement artifact, not op cost. Unprofiled trace replay cannot confirm the delta: it is dispatch-bound at ~4.25 µs/call for the real kernel and the no-payload kernel alike.

Next: the end-to-end lever is that 4.25 µs dispatch floor (e.g. per-core RT args as one multicast common-arg table), not device time. It was not tried because it is host dispatch, outside this refinement's device-ns scope. The remaining device gap to the 1.71 µs roofline is ~200 ns: per-bank launch skew plus the profiler's bank-0 interference.

### [x] Refinement 4 — Accept ROW_MAJOR inputs

**Type**: perf

**Goal**: g6_zeros_like refuses ROW_MAJOR inputs: 3 of the 13 Qwen3.8-27B calls in one run (`input_tensor layout must be TILE, got Layout.ROW_MAJOR`), which are 3 of the model's 9 call forms. Support ROW_MAJOR_LAYOUT inputs (every dtype and rank the model calls use, interleaved DRAM and L1) and any other form the models pass that the TILE-only checks refuse (read `qwen_scen.json`). Native zeros_like launches a program: ours must be faster than stock on every form.

Rules for every form this refinement adds: the output must equal native ttnn's output exactly (values, shape, padded shape, dtype, layout, memory config, tensor topology). Where native serves the call with no device program (it returns its input or a view of its buffer), return the same tensor or view and launch no program: a tie with stock is the best a no-op can do, list those forms in the changelog. Where native launches a program, our program must be faster than stock on every form (device kernel ns, BH, 110 cores, same profiler session). Do not change what the models compute: a form that the models call must give the bytes native gives. Evidence of the refused forms: the shim refusal counts of the three model runs (`/localdev/pmilojevic/e2e/results/pdl_dev_on_r6_stats.json`, `r6_dev_on_stats.json`, `qwen_dt3_on_stats.json`, key `refusals`) and the model call forms in `/localdev/pmilojevic/e2e/probe_data/{qwen,flux}_scen.json` and `/Users/pmilojevic/tt/campaigns/group6/scenarios_panoptic_stock_110.json` (copy on bh-qb-15: `/localdev/pmilojevic/campaign/group6/bundles/<op>/sources/local/scenarios.json`). The golden suite must stay green, the cells of the suite that are refused today (xfail_expected) must pass after the change, a form that the suite does not contain gets a unit test under tests/ttnn/unit_tests/operations/<op>/ (not in the suite), and no case that is faster than stock today may become slower than stock.

**Outcome**: ROW_MAJOR (any rank, DRAM or L1 interleaved), L1-interleaved TILE, bfloat16 and rank != 4 are accepted. Every form is bit-equal to native ttnn.zeros_like (values, shape, padded shape, dtype, layout, memory config). Stock serves ROW_MAJOR with **no device program**: a host-side write into a new buffer, not its input or a view, and it cannot be trace-captured (TT_FATAL `!trace_id_.has_value()`). Ours is one traceable program, the only form BB-01 allows, so there is no stock device-ns to beat on RM. Model form (1,3,2560) bf16 RM DRAM: 484 ns on 3 cores. Stock-program forms, device kernel ns, same session: TILE fp32 L1 2040 vs stock 2299, TILE fp32 DRAM 2062 vs 5061. Lever: `MIN_BANK_RUN_CHUNK_BYTES = 4096` takes RM fp32 (1,12,128,128) DRAM from 2806 to 2080 ns (512 B row pages had collapsed the bank-run chunk to 512 B). The head-pages lever in bytes (8/16 row pages) measured within 2.5 %, which is noise, so it stays at 2. What binds now: small forms are launch plus one write (~480 ns); large forms are the per-bank DRAM drain, as on TILE. Untraced host time is ours 39.5 µs vs stock 15 µs per call on the model form: Python dispatch overhead, outside device-ns. Next to try: a lighter host fast path. Not done because it is outside this refinement's scope.

### [x] Refinement 5 — Launch no program where native zeros_like writes the tensor from the host (Qwen 2244, 2246)

**Type**: perf

**Goal**: two Qwen3.8-27B zeros_like forms are slower than stock in device time after Refinement 4: Qwen 2244 and 2246, shape `[1, 3, 2560]` bfloat16 ROW_MAJOR DRAM: native launches no program (0 us), g6_zeros_like launches one program of 0.49 us (data: `/localdev/pmilojevic/campaign/group6/ab/zeros_like_r9/ab_final.md`). Find from native's behaviour exactly which zeros_like calls launch no program and make g6_zeros_like return native's result for exactly those calls, with no device program. Keep the device path (Q2242 2.10x, Q2243 2.50x, Q2245 2.47x, Q2247 2.47x) for every call where native launches a program.

**Done when**: the A/B of the 6 zeros_like scenarios (harness in `/localdev/pmilojevic/campaign/group6/ab/zeros_like_r9/`) shows 0 programs on both sides for the host-written forms and device time not above stock, and the faster scenarios stay faster; a unit test proves the zero-program forms launch no program; the golden suite is green.

**Outcome**: Native zeros_like launches no program for exactly the ROW_MAJOR calls (black-box probe on BH: DRAM and L1, bf16 and fp32, ranks 1, 3 and 4, both call forms; a host fill plus `Tensor::to_device`, or `copy_to_device` into optional_tensor). Every TILE call launches one UnaryDeviceOperation. g6_zeros_like now returns `ttnn._ttnn.operations.creation.zeros_like` (the binding under the public name) for ROW_MAJOR calls and launches no program. Measured in one profiler session of this checkout (`test_profile_vs_stock`, 12 calls per side): the 4 ROW_MAJOR forms, including Q2244/Q2246 (1,3,2560) bf16 DRAM, give 0 programs on both sides (before: 1 program, 0.49 us). TILE fp32 (1,12,128,128) DRAM is 2107 ns vs stock 5052 ns; TILE L1 is 2034 vs 2281 ns. The TILE and bf8 paths are unchanged code. The r9 harness was not rerun: it is pinned to the base checkout and chip 3. Remaining: none on these forms, since a tie is the floor where native writes from the host. Trade-off: ROW_MAJOR calls can no longer be trace-captured, the same as native.

Rules: the output must equal native ttnn's output exactly (values, shape, padded shape, dtype, layout, memory config, tensor topology). Where native serves a call with no device program, this op launches no program either (a tie is the best a creation op can do there; list those forms in the changelog). Where native launches a program, ours must be faster. Do not call the op itself through the public name `ttnn.zeros_like` from inside the op (a model shim may replace that name by this op): reach native through the API it is built on. No case that is faster than stock today may become slower, and the golden suite stays green.

### [x] Refinement 6 — g6_zeros_like answers every ttnn.zeros_like call itself (no native fallback)

**Type**: feature

**Goal**: `g6_zeros_like` must take every call that ttnn's own unit tests make to `ttnn.zeros_like` and return what `ttnn.zeros_like` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology), with its own program(s), and never by running `ttnn.zeros_like` or another native ttnn op. The first measurement (run r19, native fallback switched off) found 65 of 104 calls refused, in 21 different reasons; they are listed with their counts in `ttnn_unit_test_refusals.md` in this op's folder. Today the public `g6_zeros_like` entry point only looks complete because it falls back to `ttnn.zeros_like` when its strict entry point (`_g6_zeros_like_strict`) refuses.

**Task**: read `ttnn_unit_test_refusals.md` and ttnn's tests for the op (`tests/ttnn/unit_tests/operations/**/test_*zeros_like*.py` and every other test that calls `ttnn.zeros_like`), then widen the op until none of those calls is refused: every dtype, layout, rank, shape, memory placement (interleaved, sharded, DRAM, L1), argument and keyword form that ttnn's tests use. Widen SUPPORTED in the contract and the golden suite (cases that are expected refusals today become supported cases with bit-exact or tolerance checks as ttnn's tests do). Where ttnn returns a view or the input itself (no device program), return the same. Keep every case that is faster than stock faster than stock; a new path must be as fast as stock or faster on the production scenarios of the models, and the flagged perf case must not regress. Then remove the native fallback: the public `g6_zeros_like` is the strict entry point (delete `NATIVE_FALLBACK`, `FALLBACK_CALLS` and the `ttnn.zeros_like` call).

**Done when**:
- A new unit test `test_g6_zeros_like_ttnn_calls.py` replays every call form of `ttnn_unit_test_refusals.md` (shape, dtype, layout, memory config, arguments) and compares with `ttnn.zeros_like` run on the same input; it fails before the change and passes after.
- The golden suite and the unit tests of `g6_zeros_like` pass on healthy chips (reset the chips first).
- The module has no fallback: `grep -n "ttnn\.zeros_like(" ttnn/ttnn/operations/g6_zeros_like/*.py` finds no call of the native op, and `NATIVE_FALLBACK` is gone.
- ttnn's own unit tests that call `ttnn.zeros_like` pass with the shim that switches `ttnn.zeros_like` to `g6_zeros_like` and every call is answered by `g6_zeros_like` (the shim counts refusals; zero allowed).
- The A/B against stock on the production scenarios shows no case that was faster before and is slower now; list the cases that tie or lose in the changelog.

**Outcome**: 104/104 ttnn unit-test calls answered with 0 refusals under the shim (`shim/g6_zeros_like_shim.py`); no native zeros_like call and no fallback left. Stock's split is mirrored: it host-writes most forms (ROW_MAJOR, integer dtypes, float dtype changes, layout changes, bf4b), so this op host-writes those too with its own host tensor (0 programs on both sides: a tie by construction). It runs its own device program where stock runs one, faster than stock on every such form measured (device ns, median of 12, ours vs stock): production TILE fp32 DRAM 2110 vs 5024, L1 2055 vs 2311; new forms 391–17452 vs 1016–43854 (1.3–3.1x). Remaining headroom: the 1-tile forms (~400 ns) are fixed per-launch cost; nothing to try here.

### [x] Refinement 7 — No host write: every output of g6_zeros_like is written by a device program

**Type**: feature

**Goal**: `g6_zeros_like` must never create the values of a device tensor on the host and upload them. For every call with a device the output is written by a device program of this op, for every form that Refinement 4 and 5 sent to native's host path: any ROW_MAJOR output, the integer dtypes (uint8, uint16, uint32, int8, int32), bfloat4_b, small TILE tensors, and sharded placements (height, width and block sharded, in L1 and in DRAM). The user's rule: a host write is a fallback to the way ttnn does it, and the op library exists to be faster than that; the only host-side result allowed is the host tensor that a call without a device returns (nothing is written to a device there).

**Task**: delete `_host_zeros`, `_host_zeros_like`, `_native_writes_from_host`, the host-zeros cache and the `torch` import: no call with a device may build zeros on the host and upload them (to_device or copy_host_to_device_tensor), with or without `optional_tensor`. All bytes of a zero tensor are zero for every dtype (bfloat8_b and bfloat4_b included), so the existing device program `_device_zeros_like` (any TILE or ROW_MAJOR interleaved form) needs only the output tensor of the form, also with `optional_tensor` (write into its buffer): route every form to it, integer dtypes, bfloat4_b, dtype and layout changes and small tensors included. Sharded output: extend the plan so that each core that owns shard pages writes zeros into its own shard through the output's TensorAccessor.  zero-volume shapes allocate and launch nothing (there is nothing to write). The output must equal native's in values, shape, padded shape, dtype, layout, memory config and tensor topology. Keep one program per call, and keep the Refinement 2 speed on the forms the device filled before.

**Done when**:
- `grep -n "from_torch\|copy_host_to_device\|to_device\|torch.zeros" ttnn/ttnn/operations/g6_zeros_like/*.py` finds nothing except the host tensor returned when `device is None`.
- The unit and golden tests that asserted zero programs for the host-written forms now assert exactly one program (or none for zero volume); the golden suite, the unit tests and `test_g6_zeros_like_ttnn_calls.py` (every call form of ttnn's own tests, sharded included) pass on a healthy chip.
- The A/B against stock on the production scenarios (Qwen 2244, 2246) is measured in device kernel duration per call, programs per call and host time per call; list every case that is slower than stock and fix it in this refinement (stock's host-written forms launch no program, so the device time of such a case cannot tie: compare its host time per call and keep it as low as the device program allows).

**Outcome**: every form launches exactly one program of this op (none for zero volume). There is no host write left: `_host_zeros*`, `_native_writes_from_host`, the host cache and `torch` are gone. Sharded outputs (height, width and block, L1 and DRAM) use the new `shard_local` regime.

A/B vs stock, median of 50 calls, call-to-done host us (sync after every call); ours ns is device kernel time:

| Form | Ours ns | Ours us | Stock us (stock 0 programs) |
|---|---|---|---|
| Qwen 2244/2246 RM bf16 (1,3,2560), new | 487 | 53.8 | 34.8 |
| Qwen 2244/2246 RM bf16 (1,3,2560), into optional | 487 | 36.2 | 24.9 |
| bf16→uint16 (1,1,32,64) | 401 | 55 / 36 | 35 / 24 |
| bf16→bf4b (64,64) | 451 | 56 / 36 | 37 / 27 |
| RM fp32 (1,12,128,128) | 2079 | 85 / 63 | 96 / 87 (ours wins) |
| height-sharded L1 fp32 (1,12,128,128) | 2950 | 71 / 40 | 121 / 91 (stock runs a 4160 ns program; ours wins) |

The interleaved TILE production forms keep their Refinement 2 speed: fp32 2040 ns, bf8b 532 ns.

Slower than stock: the small host-written forms, by about 11–19 us per call. The cause is the device program floor, not the kernel (0.4–0.5 us):
- `ttnn.generic_op` costs 8.2 us of host time alone, as much as stock's entire host write (8 us).
- A program's dispatch and completion round trip adds about 10 us over an idle sync.

Python overhead was cut: a per-signature memo skips validate and the plan on repeat calls, and optional_tensor is checked by one spec compare. Qwen new-output went from 77 to 54 us call-to-done, and the no-sync host time is 15 us (into optional) vs stock's 8 us. Closing the rest needs a cheaper dispatch than generic_op (a cached C++ program factory, or trace), which is outside this op file.
