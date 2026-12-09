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

## Refinement 1 — Numerical configurability: bfloat8_b activations, bfloat4_b weights
- Date: 2026-12-09
- What was done: `SUPPORTED["dtype"]` += bfloat8_b, `SUPPORTED["weight_dtype"]` += bfloat4_b, natively and with no
  kernel change. The pre-existing path was already dtype-driven: `cb_act_window` / `cb_weight_window` page formats and
  sizes come from the tensors' dtypes (`ttnn.tile_size`: bf8b 1088 B, bf4b 576 B), the reader takes the per-dtype tile
  sizes as CT args, the compute's reconfigs around the in-DEST arrival add track the CB ids (SrcA/SrcB go W/A →
  landing/zero → W/A, so the format follows each CB), and `make_plan` sizes residency / kb / C from the per-dtype tile
  bytes (e.g. 640×8448×7168 re-derives kb 33 → 44 (bf8b A), 132 (bf8b A + bf4b W)). Output stays bf16; the
  landing / finished / spill CBs keep their formats (bf16 wire, fp32 spill) since they are not input-dtype pages.
  `compute_kernel_config` is now wired honestly through an exported `default_compute_kernel_config()` (HiFi2, fp32
  DEST, no approx, half sync — the prior hard-coded values): math_fidelity as given; fp32_dest_acc_en is a floor (fp32
  DEST always: the cross-chip adds accumulate in the matmul's DEST; False is accepted and runs fp32); math_approx_mode
  is passed to the descriptor (no SFPU op in the kernel: no effect); dst_full_sync_en is passed through (SB_LIMIT = 4
  fits both DEST modes). Both flags enter the program-cache hash.
- Reused: the whole dtype-driven CB / reader / plan path. Added: SUPPORTED values, config pass-through + default
  factory, test parametrization. No EXCLUSIONS needed.
- Accuracy achieved (worst device, test_matmul_reduce_scatter_precision_baseline.py, HiFi2, Linear, 2 links):
  bf8b A × {bf16, bf8b, bf4b} W: PCC=0.999995–0.999996, relative RMS=0.0030, mean got/true 1.0000–1.0001;
  bf16 A × bf4b W: PCC=0.999991, relative RMS=0.0051 — on shapes [256×512×512, 512×1024×2048, 640×2048×7168 (kb 2
  and 64), 640×8448×7168]. (Reference uses the device-quantized inputs.)
- Golden test progress: targeted slice 102/102 passing (all runnable LOOSE_CASES incl. the bf8b-activation
  deepseek_v3_o_proj / glm53_o_proj / kimi_k3_o_proj / kimi_k31_o_proj where runnable, every cell of 1×1×2560×8448 ×
  8448×7168 (STREAM regime) and 1×1×640×1536 × 1536×2048). Full suite is the harness's run.
- Perf (no-regression, stand-in 640×2048×7168 bf16 A / bf8b W, Linear G=4): fastest 242.70 → 242.68 µs, slowest
  263.74 → 263.85 µs — `eval.ccl_perf compare` verdict null (within noise). SOL 61.8 µs (3.93×, −180.9 µs), unchanged.
- Issues encountered: None.
- Tests added: test_matmul_reduce_scatter.py::test_block_float_dtypes (bf8b A × {bf16, bf8b, bf4b} W, bf16 A × bf4b
  W, two shapes, both scatter dims); precision baseline parametrized over a_dtype and bf4b weights.
