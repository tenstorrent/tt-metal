# Operation Requirements: gen_move

## Definition
- **Formula**: `bits(out[i]) = bits(x[i])` for every logical index `i`. The storage of `x` is released
  and `out` is allocated afterwards with `x`'s spec. Per core this is `L1[dst + k] ← L1[src + k]` for
  `k ∈ [0, S)`, with memmove semantics, `d = dst − src`.
- **PyTorch Reference**: `def pytorch_gen_move(x): return x.clone()`
- **Import Path**: `from ttnn.operations.gen_move import gen_move`
- **Function Signature**: `gen_move(input_tensor: ttnn.Tensor) -> ttnn.Tensor`. `input_tensor` is rank 4,
  bfloat8_b, TILE, L1 BLOCK_SHARDED, and is consumed (released). The output has the same shape,
  dtype, layout and memory configuration.

## Phases

> **Non-regression rule**: Every refinement must pass all tests from prior phases.
> **Drift signal**: XPASS-strict failures mean the implementer added support but forgot to update SUPPORTED. The implementer fixes by updating SUPPORTED.
> **Checkbox protocol**: Implementer marks `[x]` when the refinement is complete and all tests pass, `[~]` when real work landed but at least one named axis value is deferred (treated as completed by the queue, surfaced as partial), `[ ]` only when nothing usable was produced.
> **Refinement ID + follow-up naming (mandatory — the runner parses this)**: Primary refinements are `Refinement N` (e.g. `Refinement 1`, `Refinement 2`). When you ship `[~]` partial and file the sharper follow-up the partial-tick protocol requires, name it by appending a lowercase letter to the parent's number: `Refinement 1b`, `Refinement 1c`, … (never `Refinement 1.5`, `Refinement 1 (follow-up)`, or a fresh number). Order follow-ups immediately after their parent so the queue runs them before later refinements — a partial's remaining-blocker follow-up must be picked next, not leapfrogged. The runner's parser matches exactly `Refinement \d+[a-z]?`; any other shape is invisible to the queue and silently skipped.

### [x] Phase 0 — Core Implementation

- **SUPPORTED dtype**: [bfloat8_b]  (== TARGET)
- **SUPPORTED layout**: [TILE_LAYOUT]  (== TARGET)
- **SUPPORTED shape-derived axes**: none (`INPUT_TAGGERS = {}`)
- **SUPPORTED op-specific axes**: none; placement is an argument, not an axis
- **Cores**: the input's shard grid. Production is 64 cores, (0,0)–(7,7), one rectangle, and every
  core moves its own resident shard.
- **Compute config**: none (the op does no arithmetic, and the contract forbids a compute config)
- **Regimes**: `no_program` (d = 0, host), `disjoint_copy` (|d| ≥ S), `ordered_copy` (0 < |d| < S,
  chunk = |d|, barrier per chunk). The two copy regimes are selected in-kernel from the common RT
  addresses, so one cached program serves every d.
- **Golden baseline**: 9 / 9 cells passing (`supported_pass` 9; every other bucket 0)
- **Device time, perf-flagged case** (c1, `above_half`, d = +4352): ≈ 873 ns median.
  The 64-core launch floor is 728 ns and the disjoint copy is 790 ns (`verification_report.md`).

### Generality gap

`TARGET − SUPPORTED = ∅` on every axis (`dtype`: {bfloat8_b}, `layout`: {TILE}). `INVALID = []`
and `xfail_expected = 0`. **No generality refinement exists to file.** The lead's contract (BB-22,
feature_spec docstring) fixes TARGET to the single production dtype and layout. Other placements
(grids, orientations, shard shapes) are not axes: the same per-shard scheme already accepts them
(`validate()` refuses none of them), so there is nothing to unlock. Under the 2:1 cadence, an
exhausted generality list leaves perf-only phases. The queue below is one perf refinement on the
perf-flagged loose case. The verifier's measurement shows that after it the op sits on the
launch floor, so no further device-side headroom exists to queue.

### [x] Refinement 1 — Speed up the perf-flagged production move (overlap from above, d = +4352)

**Type**: perf

**Goal**:
- **Target**: `feature_spec.LOOSE_CASES[0]` (`attention: PERF FOCUS`). That is c1 (1, 1, 2048, 256)
  bfloat8_b TILE, L1 BLOCK_SHARDED grid (0,0)–(7,7), shard (256, 32), ROW_MAJOR, setup
  `hole="above_half"` → d = +4352 B per core (`ordered_copy`). Its goal is to be within 1.35× of the
  case's hardware bound and faster than the incumbent; the gate is `exact`.
- **Where the time goes**: the measured ~873 ns breaks down into a ~728 ns launch floor, ~62 ns of
  copy, and ~85 ns spent in the overlap regime's hazard chain. The hazard chain is two chunks of
  |d|, each a full NoC-read round trip drained by a full `async_read_barrier()` before the next is
  issued.
- **Primary lever — pipeline the hazard chain with transaction ids**: see
  `ttnn/ttnn/operations/examples/master.md` → `trid_double_issue` (⭐⭐ T2) and the design's perf lamp
  "Barrier-per-chunk in ordered_copy".
  - Cut the overlapping range into sub-chunks `c = |d| / m`.
  - Keep `m` reads outstanding, tagged with rotating trids (`dataflow_kernel_lib::set_read_trid` /
    `async_read_barrier_with_trid`, `local_copy_helpers_dataflow.hpp`).
  - In the copy order, sub-chunk `j`'s destination intersects only the source of sub-chunk `j − m`,
    so retire exactly that trid before issuing `j`, never the whole queue.
  - `m` (the in-flight depth) becomes a new block knob next to `MAX_CHUNK_BYTES`. Give it one host
    source, make it a CT arg, and add it to the Python cache key.
  - `c` must stay a multiple of `L1_ALIGNMENT` and the effective chunk is still derived in-kernel
    from the RT addresses, because rule 7 requires one program for every d.
- **Secondary lever, only if the primary leaves measurable copy time**: split the per-core range
  over both DM RISCs (NCRISC/NoC0 + BRISC/NoC1). See `master.md` → `split_reader` (⭐⭐ T2), which
  pays only if one RISC is issue-bound.
  - For `disjoint_copy` the two halves are independent.
  - For `ordered_copy` the two RISCs must take ranges that respect the hazard order.
  - Measure before keeping it.
- No SUPPORTED change.

**Verifier notes**:
- **Correctness is the binding constraint.** The contract MUSTs (no output byte written before the
  source bytes it covers are read, for every d of either sign) are what the `test_gen_move_kernel_regimes.py`
  pinned-address test checks: d < 0, small |d| and the chunk knob. The allocator never produces
  those cases.
- Extend that test with the new depth knob, at least `m ∈ {1, 2, 4}`, with d = +4352, −4352 and
  +1088. Re-run its mutation-style sanity check (an inverted order must fail).
- Measure with `tests/ttnn/unit_tests/operations/gen_move/perf/test_gen_move_perf_bench.py` through
  `eval/eval_test_runner.sh` (it prints `device_kernel_ns`). The baseline medians are the table in
  `verification_report.md`.
- The practical floor for this case is about the disjoint time (~790 ns). The launch floor
  (~728 ns) is not the op's to remove.
- Do not add a CB or scratch buffer to get overlap: R2 (released source under the CB region) and
  the zero-CB ledger forbid it.
- Keep the BB-21 zones covering every new wait: each trid barrier sits in its own zone.

**Done when**:
- The measured device-ns on the flagged case (golden L0 / bench `up_half`, d = +4352) improves
  beyond noise (> 3 %) and stays bit-exact.
- The guard set does not regress (> 3 %): bench `up_full` (d = +8704, disjoint), `down_half`
  (d = −4352), `up_tile` (d = +1088), and the d = 0 no-program path (golden L1, still zero
  programs).
- The golden suite is 9/9 and the unit suite (acceptance + kernel regimes + precision) is green.
- If the secondary lever measures within noise, it is left out and recorded in the changelog.
**Outcome**: Bench medians (Blackhole, 5 reps, same session A/B) Phase 0 → now: up_half (flagged, d=+4352) 847–868 → 809–817 ns (≈ −5 %, golden L0 825 ns vs 859–903 before); down_half 905 → 826–843; up_full 782 → 768–769; up_tile 1208 → 1156–1201; d = 0 still zero programs; bit-exact. The win is the *secondary* lever, `NUM_MOVERS = 2` (default): mover 1 on BRISC/NoC1 takes half the bytes — halves when disjoint, residue-mod-|d| segments when ordered, so every hazard chain stays on one RISC with no cross-RISC sync. The *primary* lever, trid pipelining (`INFLIGHT_DEPTH` m), is correct (60-case pinned test m∈{1,2,4} × R∈{1,2}, inverted-order mutation fails 42/60) but slower at every m > 1 (up_half m=2: +60 ns, m=4: +300 ns; up_tile m=8: 5.1 µs), so it is parked at m = 1 (untagged, Phase 0 schedule). Ablation: the chain is RISC-issue-bound, not NoC-latency-bound — each extra read costs ~25 ns to issue, set_read_trid ~15–20 ns, each trid wait ~25 ns, more than the round trip it hides (tagged-but-unwaited and untagged-unwaited stubs both stay above the per-read cost). Remaining: ~80 ns above the ~730 ns 64-core launch floor on the flagged case, of which ~40 ns is the disjoint copy itself and ~40 ns the one remaining per-mover barrier round trip. Next would be removing that barrier by proving NoC self-read request ordering (request j+1 served after request j's source reads), not done because the contract forbids relying on unproven ordering.

### [x] Refinement 2 — gen_move answers every ttnn.move call itself

**Type**: feature

**Goal**: `gen_move` must take every call that `ttnn.move` takes and return what `ttnn.move` returns (values, shape, padded shape, dtype, layout, memory config, tensor topology, the number and order of outputs), with its own device program(s) and never by running a native ttnn op. Today the op takes only what the production calls of the three models pass, and ttnn's own unit tests show calls it refuses (`ttnn_unit_test_refusals.md` in the op folder lists them, with the first call form of each). Rules that stay: no native ttnn op is called inside the op; no data of a device tensor is built on the host and uploaded (no `from_torch`, `to_device` or `copy_host_to_device_tensor` of values for a device output; the only host-side result allowed is what stock itself returns as a host tensor for a host-tensor input or a call without a device); a call stock answers as a view or without a program stays a view or launches no program (squeeze, empty, empty_like, move of an identity); the op never gets slower than stock in device kernel time on a case where stock launches a program.

**Task**: (1) read `ttnn_unit_test_refusals.md` and the ttnn tests that call the op (`tests/ttnn/unit_tests/**/test_*.py` that mention `ttnn.move(`); (2) list every argument, default, dtype, layout, rank, memory config and call style of `ttnn.move` that its docstring (`help(ttnn.move)`) and black-box calls to it accept (calling the native op as a black box through its public API is allowed; do not open its implementation); (3) widen the op until none of those calls is refused: signature (positional and keyword forms, defaults), every dtype and layout the native op takes, every rank it takes, DRAM and L1, interleaved and sharded memory configs it takes, optional output arguments (`out`, `output_tensor`, `optional_tensor`), zero-volume shapes; where the native op raises an error for a call, the op raises the same kind of error. Add a new unit test `test_gen_move_ttnn_calls.py` that replays every call form of the refusal file and a systematic grid of the native op's documented forms against `ttnn.move` run on the same input and compares the outputs; it fails before the change and passes after. A form that needs a new kernel or plan gets one; a metadata-only form stays a view.

**Done when**:
- Every call form of `ttnn_unit_test_refusals.md` and of the grid is answered by `gen_move` with the same result as `ttnn.move`.
- `grep -n "ttnn\.move(" ttnn/ttnn/operations/gen_move/*.py` finds no call of the native op; no host write of device data (see Goal).
- The golden suite and the unit tests pass on a healthy chip; the golden suite's L1-capture exemptions (conftest) stay by test-name prefix.
- ttnn's own unit tests that call `ttnn.move` pass with the op switched in and every call answered by the op (the shim counts refusals; zero allowed).
- A/B against stock in device kernel time per call (median of 11 launches, same session): no case that was faster before is slower now; list the cases that tie or lose in the changelog.
**Outcome**: Every refusal-file form and the 202-case grid of test_gen_move_ttnn_calls.py are answered by gen_move with stock's result (values bit-exact; shape, padded shape, dtype, layout, memory config, topology, input released, program count; same error kind where stock raises). The two forms where stock returns unrelated bytes are the only exceptions: there gen_move returns the input's values. The shim run of test_intimg.py: 12 calls, 0 refusals. A/B (device ns, median of 11): no losses. Ties within noise only on DRAM-bandwidth-bound disjoint DRAM moves (0.99–1.03). Every other case wins, 0.10–0.94; c1 went from 1.29× stock to 0.86×. Details are in changelog.md.
