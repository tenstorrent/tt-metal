# Verification Report: gen_empty

## Code Review

The op is the degenerate case of the blocking model. It validates on the host, makes one
`ttnn.allocate_tensor_on_device(ttnn.Shape(shape), dtype, layout, device, memory_config)` call (which
replicates over the mesh) and returns. It has no program descriptor, kernel or CB, and dispatches nothing.

- **Prompt `## Rules` (MUST / MUST NOT) — all hold:**
  - No program is launched: the program-cache entry count stays unchanged in the acceptance test, the baseline and the probe.
  - No write or read of a page, no host↔device transfer, no wait.
  - No delegation to a creation, fill or copy op: `ttnn.empty` is not called; the allowed allocation API is used.
  - Storage is new on every call: three live results have distinct addresses, and a write into one does not show in another.
  - `memory_config` is passed through unchanged, never `None`, and the full shard spec is verified for c3.
  - The allocation is replicated on every mesh device.
  - There is no extra tagger, size axis or EXCLUSIONS entry.
- **Fix applied (drift):** `"width_sharded"` was added to `SUPPORTED["out_scheme"]`. It is the same
  allocation call. A device probe on c3 `(1,1,32,20480)` (L1 width-sharded on grid (0,0)-(9,3), shard
  [32,512], ROW_MAJOR) returned the exact shard spec and created zero program-cache entries. It also
  clears the `xpass_drift` row (see CLI summary). The planner had deferred this as a pure SUPPORTED-list
  knob-turn (op_design.md regime **R-alloc-width-sharded**), so no new code was needed.
- **Helper usage, CB sync, TensorAccessor, kernel syntax, broadcast:** not applicable, because no kernel exists.
- **Blocking-model fidelity / DRY:** vacuous. The design has zero work units and no block knobs. The
  only constant, `_TILE = 32`, is defined once and used only for the shard-coverage check.
- **Design conformance:** the code matches every decision in the entry-point contract (#1–#6). The
  "fills the machine" check does not apply, because using any core would mean launching a program,
  which the spec forbids.
- **Validation order:** the malformed-request checks raise `ValueError` before the support check, as
  the spec's Validation section requires. Acceptance tests cover rank3, zero_dim, l1_interleaved,
  shard_not_covering, shard_height_wrong and device=None.
- **Deferred (perf, not correctness):** the validator costs about 3.3 µs per call on top of an
  8.9 µs allocation. That makes the op slower than stock `ttnn.empty` in every production case. This is
  filed as Refinement 1 (perf); see the baseline below.

## Registry Conformance

- `INPUT_TAGGERS` (dtype, layout, out_scheme), `SUPPORTED`, `EXCLUSIONS = []` and `validate()` are
  present and correctly wired. Each tagger has the `(inputs, axes)` signature. `validate()` checks
  SUPPORTED first, then EXCLUSIONS, and is the first statement of the entry point.
- The op file declares no `INVALID`.
- **INVALID audit (feature_spec.py):** `INVALID = []`, which is correct. TARGET holds only
  bfloat16 and TILE, so there is no bf8b+ROW_MAJOR cell to exclude. There are no cross-tensor or
  "not-yet" entries, and the op is not norm-like.
- SUPPORTED now equals TARGET on every axis (`dtype=[bf16]`, `layout=[TILE]`,
  `out_scheme=[interleaved, width_sharded]`).

## L1 Ledger Audit

- **Ledger currency:** the code declares no CB and the ledger has no CB row, so they agree. I
  updated the data-movement note: `width_sharded` is now built, not deferred.
- **Capacity vs live set / page format vs DEST / disjoint lifetime:** vacuous, because there are no CBs.
- **Bounds:** the only L1 the op touches is the output of the width-sharded case: 32×512×2 =
  32768 B per core, well within the 1347776 B (BB-05) bound.
- **Data-movement budget:** 0 B on every tier, with 0 programs. This is the minimum, so no cheaper
  split exists.
- **Per-core footprint:** 0 B of scratch. Output: `shard_h·shard_w·2` B per core (width-sharded
  only); the DRAM case uses no L1.

## Precision Baseline

The op defines no element value (torch.empty semantics; `helpers.TOLERANCES` is
`("metadata", None)`). PCC, absolute error, relative RMS, ULP and the got/true ratio are therefore
**undefined**: comparing two uninitialised buffers measures noise, and the spec forbids writing
values to satisfy a limit. `test_gen_empty_precision_baseline.py` instead records what the op does
define:

| Shape | Placement | Metadata | Programs | gen_empty µs/call | bare alloc (bound) | ttnn.empty (stock) | op/bound | op/stock |
|-------|-----------|----------|----------|------------------|--------------------|--------------------|----------|----------|
| c2 (1,1,1,1280), 40 tiles | DRAM interleaved | exact | 0 | 12.25 | 9.03 | 9.22 | 1.36× | 1.33× |
| c1 (1,1,1,5120), 160 tiles, perf-flagged | DRAM interleaved | exact | 0 | 12.51 | 8.90 | 9.25 | 1.41× | 1.35× |
| c8 (1,16,1,5120), 2560 tiles | DRAM interleaved | exact | 0 | 12.20 | 8.92 | 9.22 | 1.37× | 1.32× |
| c3 (1,1,32,20480), 640 tiles, perf-flagged | L1 width-sharded | exact (grid, shard, orientation) | 0 | 28.24 | 23.31 | 23.78 | 1.21× | 1.19× |

These are host timings, the best of 3×500 calls each including `deallocate`, on a 1×1 mesh. A
separate 5×2000 probe gave the same picture: c1 12.17 / 8.93 / 9.08 µs.

**Assessment:** metadata is exact on every case, and zero programs run. Cost is independent of
size, as expected for an allocation. The whole gap to the bound is the Python validator plus the
tagger loop.
**Recommended tolerances:** metadata only (`("metadata", None)`); the defaults hold.

## Verifier CLI Summary

Run with `EVAL_CAPTURE_L1=0` (see harness finding below), after the drift fix:

- supported_pass: 19
- xfail_expected: 0
- invalid_skipped: 0
- supported_fail: 0
- xpass_drift: 0
- xfail_wrong_mode: 0
- no_axes_found: 3 (test_new_storage / test_repeat / test_logical_shape are regression tests with no axes)

EVAL_RUNNER: 22/22 passed. Acceptance suite: 22/22 passed (the two c3 xfails are now passes).

Before the fix, the CLI reported 15 pass, 3 xfail_expected (c3) and 1 `xpass_drift`. The drift was
the malformed-request loose case `refuse: shard_not_covering`: the observe wrapper tags it
`width_sharded` from the malformed sharded config, and it "passes" because the op correctly raises
`ValueError`. With `width_sharded` in SUPPORTED, that row is `supported_pass`.

### Harness finding (not an op defect, needs a harness change)

With the runner's default `EVAL_CAPTURE_L1=1`, every DRAM-interleaved cell (16 rows) fails with
`L1ProfilingError: L1 profiling returned peak_total=0; expected a positive allocation peak from the
graded operation` (`eval/l1_profiling.py:86`). Only the three L1 width-sharded cells pass (3/22).
The op is *required* to allocate a DRAM buffer and touch no L1, so its true per-core L1 peak is 0.
The check assumes every graded op allocates L1, and the op is forbidden to satisfy that rule
(allocating L1 or launching a program to make it pass would break spec rule 1). The harness should
accept `peak_total == 0` when the graded op launched no program (or for this op). Until then, grade
gen_empty with `EVAL_CAPTURE_L1=0`. I did not edit the harness.

## Recommendations

- **Refinement 1 (perf, host-side):** bring the host cost per call under stock `ttnn.empty`
  everywhere, and within 1.35× of the bare-allocation bound on c1 and c3. Today c1 is 1.41× the
  bound and 1.35× stock. See op_requirements.md.
- There are no generality refinements: SUPPORTED == TARGET. There are no cross-core, streaming or
  layout candidates, because the op has no device work.
- Never satisfy the L1-capture check by allocating scratch L1 or adding a program; fix the harness
  instead.
- A future change must keep the zero-program assertion: the acceptance test checks
  `num_program_cache_entries()`.
