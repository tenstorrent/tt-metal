# Changelog: indexer_fused

## Phase 0 — Core Implementation
- **Date**: 2026-11-27
- **What was done**: Initial implementation via incremental pipeline (planner → implementer → verifier): regime R0 of
  `op_design.md`, one `ttnn.generic_op` on a `MeshProgramDescriptor` per call (Q stream on 64 cores with qr multicast;
  A row bands with [wk|wp] multicast; rows-scattered fabric relay chains; key LayerNorm and in-place cache write on the
  stripe owner). Implementer perf pass 1: 66.6 → 44.6 µs fastest chip on the perf-flagged case.
- **SUPPORTED at Phase 0**: dtype=[bfloat16], weight_dtype=[bfloat8_b, bfloat16], layout=[TILE], variant=[nope],
  fp32_dest_acc_en=[False, True], sp_axis=[0, 1], topology=[Linear, Ring], num_links=[1, 2]
- **Accuracy achieved** (Kimi S=640, all devices, three chunks): q PCC=0.999965, max_abs_err=0.051, rel_rms_err=0.0083;
  weights PCC=0.999994, max_abs_err=0.037, rel_rms_err=0.0045; cache PCC=0.999951, max_abs_err=0.079,
  rel_rms_err=0.0101 (measured on 4 shapes via test_indexer_fused_precision_baseline.py)
- **Golden suite at Phase 0**: 137 / 259 registry cells passing, 122 xfail (rope_hadamard), 0 loud (`verifier_report.json`)
- **Perf (perf-flagged Kimi case, 1×4 ring, 2 links)**: fastest chip 44.67 µs, slowest 47.66 µs (target 27.5, roofline 20.6)
- **Issues encountered (verifier fixes)**:
  - 61 golden cells failed under the eval's L1 capture: persistent exchange resources keyed by call shape were freed
    by a later call. Split into per-mesh `MeshResources` (never freed by a call) and a per-call `Exchange` scratch.
  - Program hash extended (cache shape / memory config, qr / weights_proj / affine dtypes, position page size).
  - Q / A CB sizes moved to one source (`_q_cbs`, `_a_cbs`) shared by the L1 budget and the program.
  - `cb_k_sq` merged into `cb_k_sum`; `cb_ln_stat` sized 3·R (indexed rstd read must not wrap).
  - Q compute accumulates in fp32 DEST (`Q_FP32_ACCUMULATE`): removed a +1.5% q magnitude bias under bf16 DEST at no
    measurable cost.
  - `weight_dtype=bfloat16` declared (drift: it already passed).
- **Tests added**: test_indexer_fused.py (acceptance), test_indexer_fused_perf.py (profiling driver),
  test_indexer_fused_precision_baseline.py

## Refinement 1 — `rope_hadamard` variant (RoPE + Hadamard on keys and queries)
- Date: 2026-11-27
- What was done: regime R1 inside the existing device program (one dispatch).
  - Math: RoPE is folded into the rotation matmul. cos / sin are constant within each channel pair and the pair swap T
    (`trans_matrix`) only mixes within pairs, so `rope(x) @ Rot = [x0·s, x1·s, x0·c, x1·c, x2, x3] @ [T@Rot(0,:);
    T@Rot(1,:); Rot]` — one K = 6 matmul per row (`kernels/indexer_fused_rope.hpp`: `build_rot_ext` builds the 6 x 4
    in1 once per core with `matmul_block` + `copy`; `rope_rotate_block` packs the K = 6 row with three strided
    `eltwise_chain`s and runs `matmul_block` into the bf8 output). Precision: the fp32 LayerNorm / q matmul output is
    the rope input; the only bf8 cast is the final pack.
  - Keys (A cells): LayerNorm + β now packs fp32 into a new `cb_k_norm`, then the rope stage packs the bf8 cache rows.
    cos / sin rows of the fin-k rows are read on device at `update_rows(kv)/32 + m` (shared helper in
    `indexer_fused_roles.hpp`, the same on-device position path as the cache write); the rotation and trans_matrix
    ride the [wk|wp] multicast channel after the weights (read at the injector's start).
  - Queries (Q cores): whole heads per core (`q_cols_per_core % 4 == 0`: H = 32 → 32 Q cores x 4, H = 64 → 64 x 4; nope
    keeps 64 x 2). The Q matmul leaves its fp32 block in `cb_q_interm` (tile-row major); the rope stage runs per chunk
    of `rope_rows` rows. The rotation, trans_matrix and the TP rank's cos / sin rows (positions read on device by the
    qr injector) are read once per chip and multicast on the qr channel after the qr blocks; cos / sin stream in
    `rope_rows` chunks (double-buffered) and the bf8 q output streams to the writer per chunk (flush per chunk).
  - Host: `Plan(rope=...)` picks the Q grid (whole Q rows, whole heads) and `(kb_q, rope_rows)` jointly by L1 fit; new
    knobs `ROPE_ROWS_MAX` (2) and `DEPTH_ROPE` (2) in the hash; validate() checks the rope tensors (bf16 TILE DRAM).
  - Reused: the A LayerNorm chain, both multicast channels, `matmul_block` / `eltwise_chain`, the role/position
    helpers, the Q writer (now chunk-generic; nope = one chunk, unchanged behavior).
- Accuracy achieved (bf8 weights, Linear sp_axis 0, 2x2 mesh, all devices x 3 chunks; identical for bf16 / fp32 DEST
  because A and Q accumulate in fp32 either way): GLM S=640 q PCC=0.999957 rel-RMS=0.0102, cache PCC=0.999943
  rel-RMS=0.0122, weights PCC=0.999994 rel-RMS=0.0045; DeepSeek S=640 and Kimi S=2560 the same to 3 digits.
- Golden test progress: rope slice 114/114 passing (all rope cells this 2x2 cluster can build; previously xfail),
  `test_ring_mock.py` + `test_regression.py` 33/33, LOOSE_CASES 3/3 (Kimi nope, GLM rope, DeepSeek rope).
- Perf (eval harness, 5 experiments, 1x4 ring 2 links): Kimi nope (PERF FOCUS) 44.78 → 44.73 µs fastest, 47.84 → 47.79
  slowest (`compare`: null, no regression). GLM rope 58.14 fastest / 60.33 slowest; DeepSeek rope 68.76 / 72.64.
  Measured variants of the rope Q stage: (a) constants multicast after the qr stream, whole-block rope (Rb rows):
  GLM 58.81, DeepSeek 71.26; (b) constants ahead of the qr stream: +2.3 / +3.1 µs (reject: the 74 KiB upfront multicast
  took 5.6 µs and delayed the stream more than it shortened `q_rope` 5.9 → 4.8 µs); (c) constants prefetched from
  DRAM at the start, sent after: +0.2 µs (noise/regression, reverted); (d) = (a) with 1-row rope chunks (writes overlap
  the rope compute): −0.67 / −2.50 µs (win, kept as `ROPE_ROWS_MAX` = 2 → 1 row at Rb = 5).
  GLM zone breakdown: qr stream ends 50-53 µs on 32 Q cores (vs 64 for nope), last K-block compute ~3.5 µs, rope stage
  ~4.8 µs, writes ~2.5 µs. Remaining rope headroom is the Q tail and the halved Q core count (Refinement 4 territory).
- Issues encountered: Kimi S=2560 on the 2x2 mesh (Rb = 40) overflowed Q L1 with whole-block cos / sin and output
  (1.51 MB > the ~1.30 MB Q budget left after the exchange scratch); fixed by streaming both per `rope_rows` chunk and choosing `kb_q` / `rope_rows` jointly by fit.
- Tests added: `test_indexer_fused.py::test_indexer_fused_rope_hadamard` (Kimi S128, GLM, DeepSeek, Kimi S2560 x DEST
  width); `test_indexer_fused_precision_baseline.py` gains a variant axis (rope on GLM, DeepSeek, Kimi S2560);
  `test_indexer_fused_perf.py` profiles Kimi nope, GLM rope and GLM nope; new `q_rope` device zone.
