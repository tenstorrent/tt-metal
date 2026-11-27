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

## Refinement 2 — Unstarve the shared-operand reads (both injectors) on the perf-flagged case
- Date: 2026-11-27
- What was done:
  - Calculator prediction (written before building; `estimate.py estimate`, phase "Refinement 2" in `dm_estimates.json`):
    DRAM read of the shared operands, current single injectors vs rotating front-loaded senders: qr 8.37 → 1.72 µs
    (1 core vs 6 cores), wk 7.21 → 1.84 µs, weights_proj 2.85 → 0.74 µs (1 vs 4 cores). Rank only; it models neither
    contention with the 64 wq_b readers nor the multicast.
  - Built three levers as host knobs (`indexer_fused_program_descriptor.py`), measured each with the eval harness
    (5 experiments, fastest / slowest chip, Kimi S640 PERF FOCUS, baseline 44.60 / 48.04 µs):
    1. Rotating front-loaded senders (`QR_SENDERS_MAX`, `KW_SENDERS_MAX`; `indexer_fused_injector.hpp` `RoundClass`:
       round r sent by sender r % n on cores outside every group, each sender reads all its rounds at the start into its
       own staging slots and refills a slot after each send). Measured alone (NoC0): 45.75 / 52.38 (worse). Zones:
       the qr stream still ended at ~37 µs; the DRAM read was not what paced it.
    2. Both multicasts on NoC1 (`QR_MCAST_NOC`, `KW_MCAST_NOC`; sender kernels on NoC1): the receivers' own DRAM
       reads (wq_b into the Q cores, hidden into the A cells) arrive on NoC0 and shared the links with the multicast
       trees. Single senders: **37.69 / 40.66** (kept). qr alone on NoC1: 41.81; [wk|wp] alone on NoC1: 41.45.
       With rotating senders on top: qr 8 senders 38.89, [wk|wp] 4 senders 39.31, both 39.66 (all slower than single).
    3. wq_b streamed by the Q writer (BRISC / NoC1, `WQB_ON_WRITER`, `DEPTH_WQB` blocks in flight with per-slot NoC
       transaction ids, `indexer_fused_q.hpp`) so the Q reader acks qr rounds without waiting on its wq_b barrier:
       depth 3 47.37, depth 2 46.00, depth 1 40.73 (with rotating senders); single senders depth 1 44.80 (qr NoC0) /
       45.56 (qr NoC1). Slower: more wq_b traffic in flight delays the A cells' hidden reads, and the A exchange tail
       ends the op.
  - Shipped: levers 1 and 3 parked at byte-identical defaults (`QR_SENDERS_MAX = KW_SENDERS_MAX = 1` = one fixed
    sender, now on the free row below the Q rectangle for qr; `WQB_ON_WRITER = False`), lever 2 on.
  - Ablations (one profiled call, chip 3): with the Q matmul stubbed the qr stream still ended at 34.5 µs; with wq_b
    reads also stubbed it ended at 20.5 µs (the multicast alone, ~2.8 µs per 80 KB round, matching the planner's
    16.9 µs isolated estimate); with the qr multicast and the matmul stubbed, the wq_b read alone (NoC1, one block in
    flight) took 33 µs (~200 GB/s). The Q stream is bound by the wq_b read and the multicast together, not by the qr
    DRAM read.
  - Final zones (one call, chip 3): wk stream ends 17.5 µs (was ~22), weights_proj 24.5 (~31), A matmuls 25.0 (33-35),
    qr stream 32.7 (37-42), Q writes end 38.1, A writer (exchange tail) ends 38.3.
  - Reused: both injector kernels (now generic rotating senders), both Mcast channels, the Q reader's wq_b loop
    (factored into `issue_wqb_block`). Added: `RoundClass`, `indexer_fused_q.hpp`, six knobs.
- Perf (eval harness, 5 experiments, `eval.ccl_perf compare`): Kimi nope PERF FOCUS 44.60 → **37.89 µs** fastest, 48.04 →
  **40.78 µs** slowest (verdict: win). GLM-5.3 rope 58.14 → 50.26 / 60.33 → 51.99; DeepSeek-V3.2 rope 68.76 → 62.81 /
  72.64 → 66.10.
- Accuracy achieved: unchanged math path (data movement only); all unit and golden tolerance checks pass (PCC ≥ 0.9999
  on q / cache / weights per helpers.TOLERANCES).
- Golden test progress: targeted slice 31/31 (all `fp32_dest_acc_en=False`, bf8, `num_links=2` cells, both variants,
  both topologies, plus the 3 LOOSE_CASES); `test_regression.py` 17/17; unit `test_indexer_fused.py` 36/36.
- Issues encountered: the refinement's premise (the qr / [wk|wp] DRAM reads starved by the wq_b readers) did not hold.
  Distributing and front-loading those reads moved nothing; NoC link sharing between the multicast trees and the
  receivers' DRAM reads did. The calculator's 10x read ranking was right about the read and did not apply to the
  bottleneck.
- Tests added: none (the existing unit / golden / perf-driver suites cover the touched paths; the rotating-sender path was
  checked on kimi S640 ring, S128 linear and GLM rope before being parked).
