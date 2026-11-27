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

## Refinement 3 — OVERLAP: hide the k/w exchange tail behind local work
- Date: 2026-11-27
- What was done:
  - Calculator prediction (before building; `opgraph.py perf_calc/r3_chain.json perf_calc/r3_chain.py`, one even row's
    2-hop FWD + 1-hop BWD chain on the 4-chip ring, matmul ends taken from the zones as `assumed`, chips in step):
    A chain end 25.99 us (relay after the w matmul) -> 24.76 us (`early_k_relay=1`), after which the critical path is
    the FIN cell's own w matmul -> LayerNorm (2.9 us modelled, 3.3-3.8 us measured) -> writes. Rank only.
  - Landing credits moved from the A reader to the A writer: the reader sits in the [wk | wp] multicast rounds until
    ~21 us, so an arrival that landed earlier was not visible to compute before then. The writer now runs one
    non-blocking loop over (next entry post, any landing class whose arrivals are all in, next cache row).
    Reader / writer CT and common args changed accordingly. Measured alone: 37.90 / 40.79 us (neutral).
  - `EARLY_K_RELAY` (host knob, on): k RELAYs run right after the k STARTs, before the w partial; send order
    k STARTs, k RELAYs, w STARTs, w RELAYs (`for_each_send(..., early_k_relay)`, shared by compute, A writer and
    port reader). `DEPTH_WP_MAX` = 4: `cb_wp_block` deepens to the whole weights_proj pass as L1 allows (Kimi: 4
    K-blocks, +56 KiB) so a relay cell waiting for its k arrival does not hold up the multicast for every cell.
  - Injector fix found on the way: with the deeper wp CB the [wk | wp] injector prefetched all 4 wp blocks at the
    start and every wk send's read barrier waited for them (wk stream +2.4 us, chips 0/1 qr stream +1.2 us, harness
    +1.3 us). `RoundClass::prefetch(mc, limit)` now prefetches wp only as deep as wk (`DEPTH_A`) and `send()` keeps
    every slot filled afterwards (byte-identical schedule when the prefetch fills every slot, as for qr / wk).
  - Measured, rejected: the key LayerNorm fused from 9 helper phases to 5 (x−mean and its square in one chain,
    ·rstd·γ+β in one chain, all on the SFPU in fp32 with `UnaryBcast`): `a_ln` 3.31 -> 5.87 us; the fp32 SFPU
    binaries and broadcasts cost more than the FPU phases they replace, and `DestReuseBinary` has no broadcast
    form to fuse them on the FPU. Reverted.
  - Reused: the role table, all landing CBs / counters, the A compute helpers, both injector kernels. Added: the
    writer's event loop, the send-order flag, `depth_wp`, the prefetch limit, `a_ln` / `p_pull` / `p_pkt` zones.
- Measurements (eval harness, 5 experiments; base = Refinement 2 head re-measured 37.87 / 40.79 us):
  | variant | fastest | slowest |
  |---|---|---|
  | writer-side landing only (`EARLY_K_RELAY` off, depth 2) | 37.90 | 40.79 |
  | early relay, depth 2 | 37.92 | 40.67 |
  | depth 4 only | 37.92 | 40.60 |
  | early relay, depth 4, unlimited wp prefetch | 39.22-39.26 | 41.65-41.71 |
  | early relay, depth 3, unlimited wp prefetch | 38.78 | 41.58 |
  | **final** (early relay, depth 4, limited prefetch) | 37.98, 38.09 | 40.68, 40.64 |
  `eval.ccl_perf compare` base -> final: fastest +0.22 (noise 0.27), slowest −0.15 (noise 0.26): **null**.
  GLM-5.3 rope 50.47 / 52.22 (R2: 50.26 / 51.99), DeepSeek-V3.2 rope 62.46 / 65.63 (R2: 62.81 / 66.10).
- Why null — ablations (same protocol, `test_indexer_fused_perf.py::test_perf_focus_ablation`, no golden check;
  calibrated: 37.91 / 40.70 against the harness 37.90 / 40.79):
  - compute never waits on the exchange (landing credits pushed at start, arrivals awaited at the end): 37.59 /
    40.66. The exchange wait is worth at most 0.3 us on the fastest chip today.
  - wq_b DRAM reads stubbed: 30.56 / 34.42 — the Q stream (wq_b read + qr multicast) binds the fastest chip by ~7 us.
  - wq_b stubbed (the regime with headroom): depth 2 / no early relay 30.71 / 34.82 -> early relay + depth 4
    **29.14 / 34.41** (−1.57 us fastest), depth 3 29.93. The lever works once Q stops binding.
  - port-reader pulls stubbed, cache / weights writes stubbed: no change (not the cause of the injector regression).
  - combination check: the parked `WQB_ON_WRITER` (Refinement 2) on top of the final state: 44.09 / 48.11 us, still
    far slower; it stays parked.
- Zones (synced profile: spin + 5 traced calls, steady state, relative to the Q start): on chips 0/1 (Q-bound, their
  peers ahead of them) the A tail now ends 29.7-29.9 us (was 33.1-33.3); exposed tail after the last wp multicast round
  12.1-12.3 -> 8.1-8.8 us. Chips 2/3 start ~5 us earlier than 0/1 (0/1's Q stream is 3-4 us slower, qr stream ends
  33 vs 30 us) and wait for 0/1's k STARTs: their A tail is unchanged (37.4-38.6 us), set by that skew. Q streams
  unchanged (chip 0 q_wr 38.9 -> 39.0).
- Accuracy achieved: unchanged math (same sums in the same order, same LayerNorm); all unit / golden tolerance checks
  pass (PCC ≥ 0.9999 on q / cache / weights per helpers.TOLERANCES).
- Golden test progress: targeted slice 83/83 (every Ring cell, S=2560 with 3 rows per A cell, S=128, the 3
  LOOSE_CASES); `test_regression.py` 17/17; unit `test_indexer_fused.py` 36/36.
- Issues encountered: chips are not in step even after the spin (port fences wait up to 6-8 us in the profile), so
  single-call zones mislead about cross-chip arrival times; the 5-call synced profile and the harness are the
  reference.
- Tests added: `test_indexer_fused_perf.py::test_perf_focus_synced` (spin + traced calls under `--profile`) and
  `::test_perf_focus_ablation` (harness protocol without the golden check, skipped unless `IF_PERF_ABLATION` is set).

## Refinement 4 — Q-stream knob co-tune on the perf-flagged case
- Date: 2026-11-27
- Calculator prediction (written before building; Kimi 5 x 48 x 128 tiles, op model with the built placement:
  64 Q cores on the 8 x 8 rectangle at (0, 1), qr sender (0, 9), qr on NoC1, wq_b on NoC0, handshake per round;
  `perf_calc/r4_wqb_sweep.json` for the wq_b read schedule, phase "Refinement 4" in `dm_estimates.json`, id 98a4efba):
  | candidate | op model µs (depth 1 / depth 2) | DM sweep wq_b read alone |
  |---|---|---|
  | built: kb_q 8, contiguous, qr NoC1, 64 cores | **29.95** / 21.20 | 15.66 µs (rank 1, NoC0-link bound) |
  | `bank_stride` columns (2 KiB coalesced reads) | — / 22.16 | 17.70 µs (+13%) |
  | kb_q 4 | 33.87 / 23.34 | — |
  | kb_q 16 | 31.47 / 24.50 | — |
  | qr multicast on NoC0 | 32.99 / 25.63 | — |
  | 32 Q cores (op design curve) | — / 28.9 | — |
  The built Q reader issues one wq_b block and acks the qr round, then waits that block's barrier before issuing the
  next: one block in flight, which the model describes as depth 1 (29.95 µs, matching the measured ~30-33 µs Q stream).
  Two wq_b blocks in flight with the qr ack decoupled from the wq_b barrier is depth 2: **21.20 µs (-29%)**, the only
  candidate the model ranks ahead of the built design. Every listed knob value ranks behind the built one at either
  depth. Plan: build the read-ahead (`WQB_READ_AHEAD`), then measure kb_q 4 (within 15%) and recheck the others on top.
  Not built: `bank_stride` (behind on both tools; DM sweep 13% behind, no candidate beats the current schedule),
  32 Q cores (>15% behind); 48 / 101 Q cores do not split 128 columns over whole Q rows (only 8 / 16 / 32 / 64 do).
- What was done:
  - `WQB_READ_AHEAD` (new knob, `indexer_fused_q.hpp` `WqbStream`: wq_b blocks in flight on the Q reader with one NoC
    transaction id per slot, exact slot reservations, the qr round acked before the wq_b barrier; the writer-side
    `stream_wqb` now uses the same struct). Measured slower at every depth and parked at 1 (the built loop):
    kb_q 8: 38.17 -> 39.66 µs; kb_q 4: 36.27 -> 37.14; final map: 33.03 -> 33.99 (depth 2), 35.56 (depth 3).
    Zones (kb_q 8): the Q stream does not end earlier (chips 0/1 q_rd 38.4-39.0 -> 40.1 µs), the [wk | wp] injector
    ends 2.4 µs later. The model's depth-2 gain does not exist on device.
  - `KB_Q_MAX` 8 -> **4** (fastest / slowest µs, contiguous map: 2: 42.38 / 44.13, 3: 36.34 / 38.74, **4: 36.27 /
    38.81**, 6: 38.02 / 40.28, 8: 38.17 / 40.64, 16: 39.98 / 42.32). Zones: Q read on chips 0/1 ends 36.8 µs (was
    38.4-39.0), the last-K-block compute tail 2.8 -> 1.8 µs.
  - `Q_COL_MAP` (new knob, nope only; rope_hadamard keeps whole heads contiguous): `bank_stride` = core i owns columns
    n0 + 8j in one DRAM bank at adjacent slots, read as one C-tile request per k-row (`issue_wqb_block<col_stride>`);
    the Q writer maps column j to n0 + j·col_stride; the bank count comes from the DRAM memory view. **33.03 / 35.63 µs**
    at kb_q 4 (contiguous 36.27 / 38.81). `bank_spread` (consecutive cores on consecutive banks) 34.14 / 36.98. kb_q
    re-swept on `bank_stride`: 3: 35.38 / 37.97, **4: 33.03 / 35.63**, 6: 31.96 / 38.03 (slowest +2.4: rejected by the
    compare rule), 8: 33.89 / 40.14, 12: 38.47 / 43.46. Zones: the chip 0/1 vs 2/3 skew of the Q stream is gone (Q
    read ends ~33 µs on all four chips; was 33-35 vs 36.8).
  - Re-checked on top: qr multicast on NoC0 39.97 (kb_q 4 contiguous) and 38.60 (final) — NoC1 stays;
    `Q_FP32_ACCUMULATE` off 36.33 vs 36.27 (noise) — fp32 Q DEST stays. Q core count: only 8 / 16 / 32 / 64 cores split
    128 columns over whole rows; 32 is >15% behind in the op model and was not built.
  - Ablation (kb_q 8, contiguous): qr multicast stubbed (receivers skip the round, sender idle) makes the op slower,
    40.97 / 44.39 µs: the wq_b read alone takes 25.2 µs on chips 2/3 and 32 µs on chips 0/1 (estimate 15.66 µs,
    `estimate.py measure` -37.9%), and the unpaced stream starves the [wk | wp] injector (wk 10 -> 24 µs). The Q stream
    is DRAM-service bound, shared with the A side, not per-core latency bound: more requests in flight do not help;
    fewer, larger requests (bank_stride) and smaller K-blocks (kb_q 4) do.
  - Reused: `issue_wqb_block` (templated on the column stride), the Q reader / writer loops, the CT / RT arg wiring
    (`q_rt` now carries the per-core n0 from the map). Added: `WqbStream`, `wqb_depth()`, `Q_COL_MAP`, `WQB_READ_AHEAD`,
    `IF_PERF_MODEL` / `IF_PERF_VARIANT` on `test_perf_focus_ablation` (time GLM / DeepSeek S=640 cells).
- Calculator vs device: the op model ranked the built design first and read-ahead as the only win (-29%); on device
  read-ahead lost and both knobs it ranked behind won (kb_q 4: model +10%, device -5%; bank_stride: model +4.5% / DM
  sweep +13%, device -9%). The model does not see the DRAM service contention between the Q and A streams, nor the
  per-chip skew.
- Perf (eval harness, 5 experiments, `eval.ccl_perf compare`): Kimi nope PERF FOCUS 38.17 -> **33.04 µs** fastest,
  40.64 -> **35.59 µs** slowest (verdict: win; noise 0.20 / 0.38). GLM-5.3 rope 50.49 / 51.48 (R3: 50.47 / 52.22),
  DeepSeek-V3.2 rope 62.48 / 65.65 (R3: 62.46 / 65.63): unchanged (rope keeps the contiguous map; kb_q 8 on GLM rope
  50.54 / 52.27). Non-perf S=640 nope cells, same protocol without the golden check: GLM dims 47.01 -> 41.39,
  DeepSeek dims (H = 64, C = 4) 60.08 -> 53.47.
- Final zones (synced, Kimi): Q read ends 32.9-33.6 µs, Q writes 37.4-38.0, A writer (exchange tail) 36.7-38.1 on
  every chip: the Q stream and the A tail now end together.
- Accuracy achieved: same sums (kb_q changes only the K-block grouping of the fp32 DEST accumulation); golden
  tolerance checks pass on every cell run (PCC ≥ 0.9999 on q / cache / weights per helpers.TOLERANCES).
- Golden test progress: targeted slice 131/131 (every `variant=nope` cell = the bank_stride path, both weight dtypes and
  topologies, S=2560; rope at S=2560 for the kb_q clamp; the 3 LOOSE_CASES); `test_regression.py` + `test_ring_mock.py`
  33/33; unit `test_indexer_fused.py` 36/36.
- Issues encountered: single unsynced calls (`--profile` unit tests) showed GLM nope 59-64 -> 64.7 µs, a skew artefact;
  the synced protocol shows a 5.6 µs win.
- Tests added: `test_perf_focus_ablation` takes `IF_PERF_MODEL` / `IF_PERF_VARIANT`.

## Perf 1
- Date: 2026-11-27. Focus case: Kimi S640 nope (bf16 / bf8 weights, HiFi2, fp32_dest_acc_en False, 1x4 ring, 2 links).
- Instrumentation (permanent): every kernel zone is now `MaybeDeviceZoneScope` (`ttnn/cpp/ttnn/kernel_lib/perf_instrumentation.hpp`,
  added to this branch); new zones `q_wr_wait` (Q writer starved vs writing) and `q_out` (final fp32 -> bf8 pass).
  Stubbed-payload ablation hooks: host knob `ABLATE` (`"q"`, `"a"`, `"wqb"`, `"qr"`, `"qmm"`, `"qwr"`, `"hidden"`,
  `"kw"`; kernel defines `IF_ABL_*`, in the program hash), set by `IF_ABLATE` in `test_indexer_fused_perf.py`.
  Zone parser: `perf_experiments/_coordinator/zones.py`.

### Measured breakdown (eval-harness protocol, fastest / slowest chip, µs)
| run | fastest | slowest |
|---|---|---|
| full op | 33.04 | 35.51 |
| Q side alone (`a`) | 30.83 | 31.32 |
| Q alone, wq_b stubbed (`a,wqb`) | 28.84 | 28.98 |
| Q compute + writes (`a,wqb,qr`) | 19.56 | 19.77 |
| Q writes only (`a,wqb,qr,qmm`) | 3.35 | 3.56 |
| qr multicast + writes (`a,wqb,qmm`) | 25.20 | 25.31 |
| wq_b + compute + writes (`a,qr`) | 20.53 | 24.48 |
| launch floor (`a,q`) | 1.08 | 1.21 |
| A side alone (`q`) | 29.36 | 31.89 |
| A alone, hidden stubbed (`q,hidden`) | 28.98 | 31.05 |
| A compute + exchange + LN + writes (`q,hidden,kw`) | 21.17 | 23.43 |

Parts against their speed of light (per chip; SOL from `references/speed-of-light.md`):
| part | measured | part SOL | note |
|---|---|---|---|
| qr multicast (480 KB to 64 cores) | 21.8 | 5.7 (one NoC link) | paces the Q side: Q alone 30.8 vs Q compute 19.6 (overlap loss 11) |
| k exchange chain (k partial -> FIN LN start) | ~9.6 | ~2 (two hops) | A tail; ~5.2 of it is relay / FIN combine compute |
| [wk\|wp] multicast + hidden | +8.2 over A compute | 4.1 | injector's first send at 4.5 µs, wk stream 10 µs |
| Q matmul (480 tile-mults HiFi2 / core) | 16.2 | 11.4 | 45 cycles / tile |
| key LayerNorm (4 fp32 tiles) | 3.3-3.9 | < 0.5 | on the A tail |
| A k matmul | 5.8 | 5.3 | at SOL; not floated |
| Q writes (696 KB) | ~2.3 + 1.6 last-block tail | 1.4 | at the op's end on every chip |

Ranked: qr multicast, the A chain (exchange, kw multicast, LN), Q matmul efficiency, Q tail. Both sides ended together at
~33 µs (synced zones: Q reads end 28.5, Q writes 33.2; A writer 33.1).
DM sweep (`estimate.py`, phase "Perf 1", `af036cc9`): pure 480 KB multicast best 16.2 µs (batch 6 x 16 KiB, NoC0),
built schedule `f95e30a7` estimated 25.0 µs, measured 21.85 µs in the op (post-hoc), 20.48 µs with trid in the bench.
No shortlist entry was built as-is: the estimates model neither the per-round handshake nor the sender's DRAM read,
which the bench found to be the cost (see I1).

### Portfolio and verdicts
| idea | kind | verdict | measured |
|---|---|---|---|
| I1 multicast injectors (`mcast_injector_stream`) | Q / A data movement | **WIN** | one NoC read transaction id per staging slot in `RoundClass`: qr stream bench 24.63 -> 20.48 µs; in op 33.14 / 35.82 -> 31.47 / 34.55 |
| I1 nulls | | NULL / REGRESSION | stage all rounds on the sender 27.35 (slower); split injector + ack-ahead (raw pipe) 12.97 alone but +0.4 to +1.1 µs in the op (qr reads on NoC0 against wq_b); resident receiver CB inexpressible at S=2560 on 2x2 (3.8 MB / core) and slower than the paced stream |
| I2 Q matmul (`q_matmul_efficiency`) | Q compute | **WIN** (null on the full op today) | isolated 16462 -> 13207 ns (1.25x); in op `a,wqb,qr` 19.56 -> 16.04; full op 33.04 -> 32.90 (Q is paced by qr) |
| I2 option | precision trade | not graduated | bf16 DEST 16211 ns, q rel-RMS 0.0145 vs 0.0081 |
| I3 key LayerNorm (`key_layernorm`) | A compute | **WIN** | eps + rsqrt in the variance reduce's post-op on column faces: LN 3142 -> 2539 ns; `fin_add3` (3-input SFPU add, FIN 2392 -> 2011 ns) superseded by I4 |
| I3 nulls | | NULL | dest-reuse broadcast affine (raw, unpack-bound) 3132-3207; five-phase 2409-2707 (within noise, +4R fp32 tiles); FPU FIN add (fp32 sum through SrcA: 2e-3 error) |
| I4 k exchange chain (`k_exchange_chain`) | OVERLAP | **WIN** (null on the full op alone) | relay / FIN sums by packer L1 accumulation per landed arrival (`CB_RELAY_ACC`, `fin_hops`): A-exposed 21.0 / 23.5 -> 18.9 / 20.8; A alone 29.5 / 31.7 -> 27.0 / 30.0; full op +0.04 (null) |
| I4 nulls | TRANSPORT | NULL / REGRESSION | fabric packets capped at 4 KiB null; 2 KiB +2 µs |
| I5 Q output tail (`q_output_tail`) | Q tail | **WIN** | nope writer drains `cb_q_out` per output row group: 33.05 / 35.40 -> 31.69 / 35.00 |

### Graduated (all unconditional, no carve-outs, replaced code deleted)
- I1: `RoundClass` gives each staging slot its own read transaction id (ids 1..15 per kernel, asserted) and a send waits
  only for its own slot (`noc_async_read_barrier_with_trid`); both injectors, nope and rope_hadamard.
- I2: nope Q matmul is raw `matmul_block_init` / `matmul_block_k` on the Blackhole row MOP per K-block and row, fp32
  partials L1-accumulated in `cb_q_interm` to the end, then one fp32 -> bf8 pass pushed per output row group (kernel-head
  justification in `q_compute.cpp`). The `ckl::matmul_block` Out call is deleted; rope_hadamard keeps its helper call.
- I3: the variance reduce applies eps + rsqrt in its post-op (`VectorMode::C`); the separate chain phase is deleted.
- I4: `fastcomb` as built by the subagent (helper-only; `CB_RELAY_ACC` adds 4 fp32 tiles = 16 KiB per A cell).
- I5: nope Q writer chunk = `q_sb_h` rows (the subagent's `Q_OUT_STREAM` knob was not kept: one path).
- Whole op (eval harness, 5 experiments, `eval.ccl_perf compare`):
  | case | before | after | verdict |
  |---|---|---|---|
  | Kimi nope (PERF FOCUS) | 33.04 / 35.75 | **29.76 / 33.38** | win (-3.28 / -2.38) |
  | GLM-5.3 rope_hadamard | 50.50 / 51.37 | 50.01 / 52.14 | fastest -0.49; slowest +0.77 (+1.5%, inside the 2-3% noise band; compare's own noise 0.29 flags it) |
  | DeepSeek-V3.2 rope_hadamard | 62.23 / 65.50 | 61.56 / 64.98 | win |
  The GLM slowest-chip delta is not a material regression by the round's noise rule, so it earns no carve-out; I1
  measured the [wk\|wp] trid alone at +1.1 µs (2.2%) on that chip, the likeliest source.
- Synced zones after (Kimi): qr stream ends 26.4-27.4 µs (was 28.5), Q writes end 30.4-31.7 (33.2), A writer 28.0-30.3
  (33.1), `a_ln` 2.86 µs (3.3-3.9), wk stream still 10 µs. Next hottest: the qr multicast (still ~2 µs per round), the
  [wk\|wp] injector's DRAM read, the q write rate (~250 GB/s from 64 cores).
- Guard set: the three perf cases above (nope + rope_hadamard paths, ring placement); the subagents' domain runs
  (Linear, 1 link, S=128, S=2560, bf16 weights, DeepSeek dims) showed wins or flat for each graduated piece.
- Golden: 260 / 260 (`eval/golden_tests/indexer_fused/`, run in 8 chunks); unit `test_indexer_fused.py` 36 / 36.
- Accuracy: I1, I4, I5 move data or keep bit-identical sums (I4: cache bit-identical); I2 q PCC 0.999968 / rel-RMS
  0.00807 vs 0.999967 / 0.00811 (no fp32 partial reload through SrcA); I3 same as before on the bench datasets.

### estimate.py report (Perf 1)
- `af036cc9` (sweep, qr multicast): 17 evaluated, 4 shortlisted, 0 built as configured; predicted best batch 6 x 16 KiB NoC0.
- `f95e30a7` (built qr schedule): estimate 24.99 µs; measured 21.85 µs in the op (handshake + DRAM read included) and
  20.48 µs with trid on the bench, both post-hoc.

### Helper bypasses
| helper | kind | what was missing / hard | helper ns | raw ns | site |
|---|---|---|---|---|---|
| `ckl::matmul_block` (LastBlockTarget::Out) | capability | the Out path waits for and pops its interm spill at every K-block end (block k+1's unpack waits for every pack of block k) and reloads partials into DEST on the last block; no option to L1-accumulate to the end and finish with a copy pass, and it does not expose `matmul_block_k` / the Blackhole row MOP | 16462 | 13207 | `kernels/q_compute.cpp:71-83` |
