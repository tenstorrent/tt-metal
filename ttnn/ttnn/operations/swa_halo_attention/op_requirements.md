# swa_halo_attention — refinement queue

TARGET = SUPPORTED after Phase 0 (one cell: dtype bfloat16, ring_dtype bfloat8_b, fp32_dest_acc_en True), so there is
no generality gap: every refinement below is a **measured perf refinement** on the perf-focus case
(`LOOSE_CASES[0]`: slot 1, start 5120, end 10240; `sol_ns_blackhole` = 57,940 ns per chip). Phase 0 measures
**~274-278 us per chip** (device kernel duration, 5 warm calls, all 8 chips; composite it replaces: 315-335 us).
Measure with `tests/ttnn/unit_tests/operations/swa_halo_attention/test_swa_halo_attention_perf.py` under
`scripts/run_safe_pytest.sh --profile` (max over chips of DEVICE KERNEL DURATION). The guard set for "no regression"
is the golden suite (one kernel path, one layout, one placement) plus the acceptance chunks (first, partial,
SP-wrapped, short first run, under-window).

### [x] Phase 0 — fused halo exchange + window attention + ring update

Built: 4 streams (kv group × head half) × 29 worker cores, a ring core, 2 fabric cores; one generic_op dispatch;
golden 8/8 under `run_safe_pytest.sh` (the trace regression fails only under `eval_test_runner.sh`, whose L1 profiler
disables the program cache — see verification_report.md).

### [x] Refinement 1 — Head-blocked window attention compute

**Type**: perf

**Goal**: the perf-focus case is compute-overhead-bound: each worker runs 12 (query tile, head) items at ~23 us each
(~31k cycles), against ~6.7k cycles of tile math, because every item issues ~10 helper calls (5 one-tile QK matmuls,
two mask chains, two reduces, the exp chain, the PV matmul, the norm chain), each with its own init / reconfig / DST
handshake. Block the items over the core's 4 heads, which share the K/V window: QK as one `matmul_block` with
M = 4 heads (in0 = the 4 heads' Q tile-rows, in1 = the window K rows, N = 5), mask / max / exp / sum / norm on
[4 × 6] blocks, PV with M = 4 — the per-call costs then amortize over 4 heads (master.md "compute_block_size",
"compute_fusion"). Also fold the scale into the QK pack and drop the separate sink copy chain where possible. The
`HEADS_PER_CORE` / block knobs stay single-source.

**Calculator**: `opgraph.py perf/opgraph_problem.json perf/opgraph_builder.py --opt kv_reads=5` → 97.8 us for the
Phase 0 split with tile math only (the measured 275 us is per-call overhead the graph does not model); roofline of
this pipeline ~84 us (kv_reads=1). Rank: the lever does not change the split or the data movement.

**Done when**: measured device-ns on the perf-focus case improves (target ≤ 150 us per chip), golden suite green under
`run_safe_pytest.sh`, acceptance test green, no regression on the guard set.

**Outcome**: 278.4 → 197.6 us per chip (max over chips, 5 warm calls). Per-kernel profiler zones showed the real
binder was the ring core (277 us: the bf8 row merge ran on every ring tile with volatile byte copies); full ring tiles
are now written straight from the packed tile and only the ≤ 2 partial tiles merge (ring core 30 us). The head blocking
itself (one QK / PV matmul per query tile with M = 4 heads, softmax on [4 × 6] blocks, the P copy removed) measured
flat: per-phase zones per call per core are exp chain ~66 us, QK ~39 us (mostly waiting for the reader's K / V / Q),
PV ~11, sum ~7, max ~6.5, mask ~5, norm ~5. Next: the exact fp32 exp (~1240 cycles per tile, Refinement 2) and the
reader feeding the first query tile of each band (Refinements 3-4).

### [x] Refinement 2 — Cheaper softmax passes

**Type**: perf

**Goal**: after Refinement 1 the exp chain (Sub bcast-col → MulUnary → Exp on 6 fp32 tiles per head) and the two
row reduces are the largest remaining compute terms (~25-30 us of SFPU work over 110 cores per feature_spec). Cut
passes: apply the -inf masks only on the two edge key tiles (the middle three never need one), fold the 1/scale into
the max instead of every element, skip the sink tile's exp on 31 masked columns, and measure an fp32-exact vs
`Approx::Fast` exp only if the PCC gate (0.99999) still holds (master.md "sfpu_tile_scope", "compute_fusion").

**Done when**: measured device-ns improves on the perf-focus case with PCC ≥ 0.99999 and the golden suite green; no
regression on the guard set.

**Outcome**: measured null, nothing kept. `Exp<Approx::Fast>`: 197.6 → 160.0 us but PCC 0.99978 (gate 0.99999) —
rejected. Scale folded into the mask chain (no multiply on the 4 sink tiles per query tile): 197.6 → 194.2 us (-1.7%,
inside the noise band) with PCC 0.9999979 / rel-RMS 0.0026 (from 0.9999980 / 0.0024) — reverted. Per-phase zones put
the exact fp32 exp at ~66 us per call per core (72 tiles, ~1240 cycles per tile incl. the bcast sub): inherent at the
precision contract. The masks cannot be skipped on the middle tiles without moving S into cb_sm another way (the
add is the copy). Remaining compute headroom is the exp; the next measurable lever is the reader feeding the first
query tile (QK zone ~39 us per call, ~30 us of it waiting for K / V / Q at startup).

### [x] Refinement 3 — Read each kv row once per kv group

**Type**: perf

**Goal**: Phase 0 re-reads kv from DRAM ~5× (each core loads its band + 4 halo rows, and both head halves of a kv
group load the same rows): ~16 MB of kv reads per chip against 3.3 MB minimum, which makes DRAM the binding resource
once compute is fixed (Phase 0 opgraph: 97.8 us at kv ×5 vs 85.8 us at kv ×2). Share the band rows L1-to-L1: pair the
two head-half cores of a band (one reads, the other reads from its L1 after a semaphore), and let a core take its 4
halo rows from the previous band's core instead of DRAM (master.md "shared_input_reuse", "mcast_topology").
cb_k / cb_v are already resident, never-wrapped regions so a neighbour can read them in place.

**Calculator**: `opgraph.py perf/opgraph_problem.json perf/opgraph_builder.py --opt kv_reads=5` = 97.8 us vs
`--opt kv_reads=2` = 85.8 us (rank 1 vs current; -12%, near the ~15% tie band); roofline ~84 us.

**Done when**: measured device-ns improves on the perf-focus case, golden suite green, no regression on the guard set.

**Outcome**: lever kept, measured flat: 197.6 → 198.0 us (median of max over 5 calls; min chip 188.9 us). The head-half
cores of each band now pair: the leader reads the band's rows from DRAM (kv / scratch) and bumps the follower's ROWS
semaphore per query tile; the follower copies them from the leader's L1 (kv DRAM reads ×5 → ×2.5, -8 MB per chip),
and K + q are fed before V. The op is compute-bound, so the DRAM saving does not show: per query tile of 4 heads the
exact exp chain is ~22 us and the QK matmul ~13 us (its [4 × 1] subblocks reuse operands poorly: ~146 cycles per tile
product vs ~61 for PV's [1 × 4]). Next: split QK into an N = 4 call with [1 × 4] subblocks plus an N = 1 call (needs a
shared pack target across the two calls), and take the halo neighbours' last 4 rows from the previous band's core.

### [x] Refinement 4 — Hide the halo wait

**Type**: perf

**Goal**: the cores whose band starts a run (≤ 8 of 116) cannot start their first query tile until the fabric halo
lands (ready handshake + up to 13 kv tile-rows over 2 links, ~10-20 us), and the ring core's write waits for the same
data. Process halo-dependent query tiles last within the band, send the halo rows before the ring rows on each link,
and double-buffer the fabric staging (master.md "double_buffer"). Measure the slowest-core timeline (per-core kernel
duration) before and after.

**Done when**: measured device-ns improves on the perf-focus case, golden suite green, no regression on the guard set.

**Outcome**: 198.0 → 192.8 us (median of max over 5 calls; -2.6%, at the noise edge). Kept: the shorter (2-tile) bands
go to the first cores of each stream, where a steady-state chunk's runs start and the halo wait lands. Measured and
dropped (flat, extra code): q double-buffering (193.5 us) and a QK split into an N = 4 call with [1 × 4] subblocks +
an N = 1 call (193.2 us). The whole-op ablation (every eltwise chain and matmul stubbed, CB traffic kept) gives a
data-movement floor of 116 us (reader p95 ~100 us, writer ~109 us) against 193 us with compute: the op is
compute-bound, and the exact fp32 exp (~66 us per call per core) is the largest term. Not done: double-buffered
fabric staging (the fabric cores finish in ~25 us median; the long fabric zones are waits for the peer chip's launch).
Next levers for a perf round: exp work (a cheaper exact exp formulation, or overlapping the SFPU exp with the next
block's FPU matmul), then the reader (deeper batching of the per-row DRAM reads toward the ~68 us DRAM floor of this
traffic).
