# Changelog: g6_empty

## Phase 0 — Core Implementation
- **Date**: 2026-12-05
- **What was done**: Initial implementation via the incremental pipeline (planner → implementer → verifier). The op is host-only: validation followed by one `ttnn.allocate_tensor_on_device` call, replicated over the mesh. No program descriptor, kernel or CB exists, and zero device programs run.
  - Op file `g6_empty.py` declares INPUT_TAGGERS (dtype, layout, out_scheme), SUPPORTED, `EXCLUSIONS = []` and `validate()`.
  - `validate()` raises ValueError for malformed requests (shape, device, memory_config, shard coverage) before the support check.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], layout=[TILE], out_scheme=[interleaved, width_sharded]. The verifier added `width_sharded` as a drift fix: it is the same allocation, and c3 was verified on device.
- **Accuracy achieved**: not applicable. The content is unspecified, so PCC, abs error and RMS are undefined; the gate is metadata only. Metadata (shape, dtype, layout, memory config incl. shard spec, device storage) is exact on 4 shapes (c2, c1, c8, c3) via `test_g6_empty_precision_baseline.py`, with 0 programs. Host cost per call: c1 12.5 µs against the 8.9 µs bare-allocation bound and 9.25 µs for stock `ttnn.empty`.
- **Golden suite at Phase 0**: 22/22 pass and 19 supported_pass, with no failure in any loud category (`verifier_report.json`, run with `EVAL_CAPTURE_L1=0`). With the default L1 capture on, the 16 DRAM rows fail in the harness because it requires an L1 peak above 0. That is a harness limitation for an op that touches no L1, and is reported in verification_report.md.
- **Issues encountered**:
  - The verifier added `width_sharded` to SUPPORTED. Besides covering c3, this cleared an `xpass_drift` row from the `shard_not_covering` refusal loose case.
  - The ledger note was updated to match: width_sharded is now built.
- **Tests added**: test_g6_empty.py (planner), test_g6_empty_precision_baseline.py (verifier)
