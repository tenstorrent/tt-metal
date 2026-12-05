# Changelog: g6_empty_like

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier). The op is a host-side allocation: `validate(x)`, then `ttnn.allocate_tensor_on_device(x.spec, x.device())`. It launches zero device programs.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], in_buffer=[dram, l1], in_scheme=[interleaved, width_sharded], which equals TARGET.
- **Accuracy achieved**: values are unspecified by contract, so no value is graded. Write-through fidelity of the allocated buffer is PCC=1.0, max_abs_err=0.0 and rel_rms_err=0.0 on all 4 contract shapes (`test_g6_empty_like_precision_baseline.py`). x is bit-unchanged.
- **Golden suite at Phase 0**: 22 / 22 axis-tagged cells pass (24/24 tests) with `EVAL_CAPTURE_L1=0`. With the default L1 capture, 16 DRAM cells and the 2 validation tests fail only with the harness error `L1ProfilingError peak_total=0`. The op correctly allocates no L1 there, so this is a harness defect, reported in verification_report.md.
- **Issues encountered**: the verifier sped up `validate()` with a per-cell verdict cache keyed on (dtype, layout, buffer_type, memory_layout); a miss runs the full tagger path. It now also returns `x.spec` for reuse by the entry point.
  - DRAM cases: 12.4 → 7.35 µs per call (op/stock 2.13 → 1.27).
  - c4: 50.7 → 43.9 µs per call (op/stock 1.15 → 0.98).
- **Tests added**: `test_g6_empty_like.py` (acceptance, planner), and `test_g6_empty_like_precision_baseline.py` (write-through baseline, host-cost print, refusal stability across the verdict cache).

## Refinement 1 — Trim the remaining per-call host overhead on the perf-flagged c4 profile
- Date: 2026-12-05
- What was done: `validate()` host-cost trim only (no SUPPORTED change, still zero programs, still one `ttnn.allocate_tensor_on_device(x.spec, x.device())`). Probing showed the dominant cost was not the binding reads but hashing the four Python `enum.Enum` members of the verdict-cache key (Python-level `__hash__`, ~0.19 µs each) plus `is_tensor_storage_on_device`.
  - Verdict cache keyed on `id()` of the four enum singletons (stable: members are process-lifetime; the objects are held in the cache value). Full tagger path still runs on a miss.
  - Last-supported-spec fast path: `spec == _last_supported_spec` (C++ content `__eq__`) returns immediately; spec equality implies the same rank and cell axes, so the verdict is identical. Only supported specs are stored; refusals and differing specs take the full rank + cell path.
  - Device check folded into the `x.device()` read (None for host storage) that the allocation needs anyway; `validate()` now returns `(spec, device)`.
  - Measured (median of 500 calls, host ns, before → after): c1 7540 → 6030, c2 7530 → 6009, c3 7539 → 6060 (op/stock 1.27 → 1.04, op/bound 1.32 → 1.07); c4 op/stock 0.98 → 0.95–0.98, op/bound 1.05 → 1.01 (absolute c4 ≈ 42–44 µs, alloc-dominated, ±1.5 µs run drift).
  - Remaining headroom (finding, not a queue item): ~0.35 µs over the bound on DRAM = one extra Python call level, tuple return, one spec compare. Stock is itself ~0.15–0.2 µs over the bound; going below it would require inlining validate() into the entry point, which the registry gate rules out. Roofline effectively reached.
- Accuracy achieved: values unspecified by contract; write-through fidelity PCC=1.0, relative RMS=0.0 on shapes [(1,1,1,5120), (1,8,1,1280), (1,1,16,5120), (1,1,32,20480)].
- Golden test progress: 24/24 passing (22/22 axis-tagged cells), with both `EVAL_CAPTURE_L1=0` and the default capture; also green when run in one session with the unit tests and with `--precompile`.
- Issues encountered: None.
- Tests added: `test_g6_empty_like_validate_fastpath.py` — a supported call primes the fast paths, then float32, rank-3 and host inputs must still be refused; a different supported placement allocates from its own spec.
