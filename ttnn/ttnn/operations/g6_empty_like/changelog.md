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
