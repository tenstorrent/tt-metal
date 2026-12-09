# Changelog: matmul_reduce_scatter

## Phase 0 — Core Implementation
- **Date**: 2026-12-09
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier). One
  `ttnn.generic_op` (one MeshProgramDescriptor): 2D-multicast matmul on two 50-core halves, bidirectional Ring /
  Line reduce-scatter over the fabric through 2·L port cores, each piece sent as soon as its partial is finished,
  cross-chip adds in fp32 DEST.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], weight_dtype=[bfloat16, bfloat8_b], layout=[TILE],
  alignment=[tile_aligned], cluster_axis=[0, 1], scatter_dim=[-2, -1], topology=[Linear, Ring], num_links=[1, 2]
- **Accuracy achieved**: PCC=0.999991, max_abs_err=0.0625, mean_abs_err=0.0071, rel_rms_err=0.0051 (worst device,
  identical on 5 shapes × 2 weight dtypes incl. 8 / 22 / 32 K-block spill paths, via
  test_matmul_reduce_scatter_precision_baseline.py)
- **Golden suite at Phase 0**: 485 / 1260 cells passing (supported_pass), 769 xfail_expected, 0 supported_fail,
  0 xpass_drift, 0 xfail_wrong_mode (per `verifier_report.json`)
- **Perf at Phase 0** (eval/ccl_perf harness, LoudBox 2×4): flagged shape in its Linear G=4 stand-in 242.7 µs fastest /
  263.7 µs slowest chip, SOL 61.8 µs (3.93×); per-stage breakdown in `perf/verifier/breakdown.md`
- **Issues encountered** (verifier fixes):
  - fp32 K-block spill reloaded through SrcA (TF32 truncation per K-block, a K-dependent scale error: rel-RMS 0.054
    on 2560×8448×7168) → `cb_partial_spill` tagged `UnpackToDestFp32`
  - spill CB overrun (subblock push straddling the FIFO end when a core's extent is below nominal; found by `--dev`
    LLK asserts) → `spill_pages` sized to the lcm of subblock sizes + per-piece FIFO realignment
  - slot scratch deallocated / re-allocated inside a call (330 golden cells failed the L1 capture; trace hazard) →
    per-call slot scratch + persistent per-(mesh, grid, L) mailbox; output allocated before the plan
  - DRY (`MBOX_STRIDE` literal in the port reader), port core ranges merged, duplicate caller check removed,
    deprecated `noc_async_{read,write}_tile` migrated, stage-ablation switches added (`TT_MRS_ABLATE`)
- **Tests added**: test_matmul_reduce_scatter.py (planner), test_matmul_reduce_scatter_precision_baseline.py
  (verifier)
