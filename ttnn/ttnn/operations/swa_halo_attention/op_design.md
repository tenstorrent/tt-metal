# Operation Design: swa_halo_attention

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (CCL halo exchange + sliding-window attention + in-place KV-ring update) |
| Goal | One `generic_op` dispatch over a `MeshProgramDescriptor` replacing ring_send + SP all_gather + ring_recv + window attention (~315-335 us/chip) |
| Math | `out[i,128h:+128] = Σ_k e^{s_k-m} v_k / (Σ_k e^{s_k-m} + e^{sink_h-m})`, `s_k = scale·q[h,i]·k_k`, `k ∈ (p_i-128, p_i]`, `m = max(max s, sink_h)`; ring rows of `[max(start,end-128), end)` rewritten (bf8) |
| References | `eval/golden_tests/swa_halo_attention/{feature_spec,reference,helpers}.py`; fabric pattern from the a2a_wkv_b2 solo run (branch `dstoiljkovic/a2a-wkv-b2-solo-fused-run`); `ttnn/cpp/ttnn/kernel_lib/ccl/ccl_helpers_dataflow.hpp` |

## Structure: `pipeline_spec.json`

| Perf case / regime | File | Sweep command |
|--------------------|------|---------------|
| LOOSE_CASES[0] (slot 1, start 5120, end 10240) | `pipeline_spec.json` (spec + pipeline) | `pipeline_spec.py pipeline_spec.json --sweep` → **refused**: "tensor key_ring: only interleaved tensors are supported yet" (also a 2D split and a data-dependent key gather). Estimated instead with `perf/opgraph_builder.py` (`opgraph.py perf/opgraph_problem.json perf/opgraph_builder.py --opt kv_reads=F`) |

## Bounds

| Bound | Value ns | Binding resource | Built by |
|-------|----------|------------------|----------|
| Speed of light | 57,940 | DRAM: q 15.7 MB + kv 3.3 MB + out 10.5 MB + ring 0.17 MB at 512 GB/s | feature_spec LOOSE_CASES |
| Roofline (this pipeline, kv read once) | ~84,000 | compute: matmul 64,000 tile-products HiFi4 / 116 cores ≈ 27 us + exp (SFPU, 7,680 tiles) ≈ 29 us + reduce/sub/mul ≈ 11 us, serialised per item on one TRISC set | opgraph `--opt kv_reads=1` |
| Calculator estimate of the chosen design | ~97,800 | DRAM (kv re-read ×5: each core re-reads its band + 4 halo rows, two head-half streams per kv group) | opgraph `--opt kv_reads=5 --opt cores=116` |

Ranking (opgraph, per chip, rank only): kv_reads=1 → 84.2 us (compute 80% busy); kv_reads=2 → 85.8 us; kv_reads=5 → 97.8 us (DRAM 87% busy). Phase 0 builds kv_reads≈5 (each core loads its own band); the lever to ~85 us is sharing kv between the two head-half cores of a band and between neighbouring bands (refinement). Beyond that the pipeline is compute-bound (exp is the largest single term): SOL 58 us needs the softmax cheaper (approx exp, fewer FPU passes), not data movement.

| Measured | ns per chip |
|---|---|
| Phase 0 | ~278,400 |
| after Refinements 1-4 (head blocks, ring RMW only on partial tiles, band sharing, short halo bands first) | ~192,800 |
| data-movement floor (all compute stubbed) | ~116,000 |
| after Perf 1 (critical-first reads + push band sharing + local constants; sink in key tile 0's dead column; one-pass fp32 exp) | ~151,500 |
| after Perf 2 (writer reads the first q block on NoC 1; half-K cross-push; short bands deferred; constants built in waits; SFPLOADMACRO-pipelined exp; K/V dead row zeroed, in-place mask, no C-ZERO) | ~118,000 |

The calculator's compute term (tile math only) underestimates the device by ~2×: the exact fp32 exp (~1240 cycles
per tile) and the per-phase fp32 pack / unpack passes are not modelled.

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| num_q_heads / num_kv_heads / head_dim / v_head_dim | int | no | 16 / 2 / 192 / 128 (contract-checked against the tensors) | same | CT (host) |
| scale | float | no | any | 192^-0.5 | CT (packed fp32 bits) |
| window | int | no | 128 (= ring rows) | 128 | host check |
| chunk | int | no | R × SP | 5120 | host check |
| cluster_axis | int | no | an axis of length 2 | 0 | host (mesh coords) |
| num_links | int | no | 1..2 | 2 | host (fabric cores) |
| compute_kernel_config | ComputeConfigDescriptor | no | fp32_dest_acc_en=True | `default_compute_kernel_config()` = HiFi4, fp32 DEST, exact | CT |
| slot / start / end | device uint32 scalars | yes | start % 32 == 0 | — | **device data**, read by every kernel at start |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | q [1,16,2560,192]; kv [1,2,2560,320]; key_ring [slots,2,128,192]; value_ring [slots,2,128,128]; sink [1,16,1,1]; slot/start/end [1,1,1,1] |
| Dtype | q, kv bf16; rings bf8_b; sink fp32; scalars uint32 |
| Layout | TILE (scalars ROW_MAJOR) |
| Memory | DRAM interleaved; rings DRAM ND-sharded (TensorAccessor) |

### Output

| Property | Value |
|----------|-------|
| Shape | [1, 1, 2560, 2048] |
| Dtype | bf16 |
| Layout | TILE |
| Memory | DRAM interleaved |

Persistent (per mesh device, allocated on the first call, reused by every call and by traces): `scratch` [1, 2, 17·32, 320] bf16 DRAM interleaved (halo / ring rows); a GlobalSemaphore `ready` on the fabric cores. (Perf 1 removed the `masks` DRAM tensor: every worker builds its constant tiles in L1.)

## Blocking Model

### Axes

| Axis | Character (+ reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|---------------------|-------------|---------------|-------------|-----------------|--------------|
| query tile-row m (80) | independent (each row's softmax is its own) | `band` (query tiles per core) | ceil/floor(80 / cores_per_stream) = 3 or 2 | host `_split_bands()` | contiguous bands over the cores of a stream | knob-turn |
| q head h (16) | independent per head; **reuse-shared** for kv (8 q heads share one kv head) | `HEADS_PER_CORE` | 4 (4 streams = 2 kv groups × 2 head halves) | host constant | stream = (kv group, head half) | knob-turn (8 → one stream per kv group, kv read once per band) |
| key window n (5 tiles per query tile) | dependent (softmax over it) | whole (5 tiles = 160 keys + the sink column) | 5 | fixed by window/32 + 1 | never split (fits one block) | — |
| qk dim d (6 tiles) | dependent (matmul K) | whole | 6 | head_dim/32 | in DEST, one K block | — |
| v dim (4 tiles) | independent | whole | 4 | v_head_dim/32 | one DEST block (4 fp32 tiles) | — |
| kv rows of a band | reuse-shared along m (a kv tile-row serves 5 query tiles) | band + 4 (+4 at a run boundary) rows resident | Bmax + 8 | host `R_MAX` | per core (re-read by neighbouring bands and by the other head half) | scheme-change (L1-to-L1 sharing) |

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| cb_q | `Q_DEPTH` | 2 items (12 tiles) | next head's Q read under this head's compute |
| cb_mask | `MASK_DEPTH` | 2 query tiles | next query tile's masks ahead |
| cb_out | `OUT_DEPTH` | 2 items | write of item i under compute of i+1 |
| cb_k / cb_v | resident | R_MAX rows | whole band window, never popped mid-band (no CB wrap inside a window) |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| DEST with fp32 accumulation (DEST_AUTO_LIMIT = 4 in half-sync) | PV output block width | v tiles = 4 | overflow → corrupt tiles |
| matmul in1 window addressed by base offset: no CB wrap | kv band region | CB sized to R_MAX rows, pushed once per call, popped at the end | a window straddling the wrap reads garbage |
| fabric packet payload | per packet | one 2 KB tile | — |
| compute cannot read DRAM scalars | per-query-tile window base | reader computes it, compute reads it once with `read_tile_value` before `compute_kernel_hw_startup` | — |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| Banded window attention, kv band per core, halo/ring rows via a persistent DRAM scratch | built | every chunk (start % 32 == 0, SP = 2); all chunk-dependent choices are made on device from (slot, start, end) | 1 query tile × 4 heads × 5 key tiles | q once, out once; kv ≈5× (band + 4 halo rows per core, 2 head halves) → 3.3 MB becomes ~16 MB; halo ≤ 13 kv tile-rows over the fabric | — (one regime; the data is window-local, so no other split moves less q/out) |
| kv shared L1-to-L1 (head halves pair, neighbouring bands forward their last 4 rows) | deferred: needs a cross-core semaphore protocol per band; Phase 0 keeps kv band rows in a resident CB so a neighbour can read them in place | — | same | kv ×1-1.3 | DRAM 98 → ~85 us (opgraph) |
| Halo straight into worker L1 (no DRAM scratch) | deferred: needs the sender to know which worker owns which query tile on the peer (device-derived) | — | — | removes ~1 MB scratch r/w | small |

### Traffic ranking

| Split | DRAM bytes / chip | Fan-out | Verdict |
|-------|-------------------|---------|---------|
| (m-band, head half) per core, kv band re-read | 26.2 MB + 3.3 × ~5 | none | **chosen Phase 0**: fills 116 cores, ≤ 12 items/core |
| (m-band, all 8 heads of a kv group) per core | 26.2 + 3.3 × ~4 | none | 16 items on the busiest core (compute-bound, 33% longer) |
| (m-band) per core, all 16 heads | 26.2 + 3.3 × ~3 | none | only ~80 useful cores; 32+ items per core |
| split the key window (dependent) + combine | more (partial max/sum/out exchange) | cross-core | rejected: the window is only 5 tiles |

### Block schedule

```cpp
// Perf 1 schedule (one head block = 4 heads per query tile)
build_constants_in_L1();                // cb_col0 = [E0, Z, FIRST0, FULL0], mask table (zero / diag / full): no DRAM
for (qt in band) {
    read K rows + q block, one barrier;  // critical-first; leader pushes the rows into the follower's L1 (push model)
    masks of key tiles 1..4;  V rows;    // V only needed at PV
    qk_block();                         // S[4x5] = Q K_w^T  (one matmul_block, M = 4 heads)
    mask_block();                       // S[:,1..4] += M ; S[:,0] = S*Z + msink[type][h] (sink in key tile 0's dead col 0)
    max_block();                        // m = rowmax(S[0..4])  (includes the sink)
    exp_block();                        // P = exp(scale (S - m)): Sub(bcast col) + ONE SFPU pass (swa_exp_nonpos.hpp)
    sum_block();                        // r = 1 / rowsum(P)  (includes the sink term)
    zero P[:,0] column 0;               // the sink weight must not reach PV
    pv_block();                         // O[4x4] = P V_w
    norm_block();                       // O *= r  -> bf16 ; store 16 tiles
}
```
Side programs on the same dispatch: `ring core` (old ring → bf16 scratch rows 0-3, then the ring write), `fabric cores` (ready handshake, peer halo/ring rows → peer scratch, arrived inc, local HALO incs).

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| grid synchronization | cores whose band starts a run wait for the fabric halo (~10-20 us) before any compute | process halo-dependent query tiles last in the band |
| overlap | kv band region pushed row by row; compute waits on the cumulative count | none needed at Phase 0 |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| scalars | uint32 | `TensorAccessor` read of the 1-element RM pages | every kernel that branches on the chunk |
| ready / arrived | — | GlobalSemaphore `ready` (fabric cores, reset after wait) + program sem `arrived` | `FabricStreamSender` from `kernel_lib/ccl` |
| halo / ring-new send | bf16 tiles | fabric unicast write, one tile per packet, into the peer's scratch pages | up to 13 tile-rows × 2 kv heads × 10 tiles, split over `num_links` |
| ring-old copy | bf8 → bf16 | ring core: reader (ring, TensorAccessor ND-sharded) → compute copy → writer to scratch rows 0-3 | then RING_OLD inc on every worker |
| ring write | bf16 → bf8 | ring core: reader (local kv / scratch) → compute pack bf8 → writer row-merges into the ring tile (read-modify-write) | after the ring-old read (same core, program order) |
| worker read | bf16 | `TensorAccessor` q / kv / scratch | sem waits only before scratch rows |
| worker compute | fp32 intermediates | `matmul_block`, `eltwise_chain`, `reduce` helpers | — |
| worker write | bf16 | `TensorAccessor` out | — |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | (query tile, head) item; a core owns (stream, band) |
| Grid | `compute_with_storage_grid_size()`; `num_links` fabric cores + 1 ring core taken from the end; the rest are workers |
| Per-core work | streams = 16 / HEADS_PER_CORE = 4; cores_per_stream = workers // 4 (29 on 12×10); bands = 80 split as `split_work_to_cores` (first 80 % cps cores one more) |
| Remainder | cores beyond 4 × cps idle |

## Circular Buffers

Workers:

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---|---|---|---|---|---|---|---|---|
| cb_q | 0 | 2048 | 6·Q_DEPTH | one head's q tile-row, double-buffered | bf16 | reader | compute | per item |
| cb_k | 1 | 2048 | 6·R_MAX | band kv rows (k part), resident | bf16 | reader | compute | call |
| cb_v | 2 | 2048 | 4·R_MAX | band kv rows (v part), resident | bf16 | reader | compute | call |
| cb_mask | 3 | 2048 | 5·MASK_DEPTH | per query tile | bf16 | reader | compute | per qt |
| cb_col0 | 4 | 2048 | 4 | [E0, Z, FIRST0, FULL0]: key tile 0's mask + sink column (built in L1) | bf16 | reader | compute | call |
| cb_sink_in | 5 | 4096 | HEADS_PER_CORE | this core's sink tiles | fp32 | reader | compute | start |
| cb_scaler | 6 | 2048 | 1 | reduce scaler 1.0 | bf16 | reader | compute | call |
| cb_meta | 7 | 64·k | 1 | per-qt window base rows | uint32 | reader | compute | start |
| cb_sinkt | 8 | 4096 | HEADS_PER_CORE | sink / scale at col 0, 0 elsewhere | fp32 | compute | compute | call |
| cb_s | 9 | 4096 | 5 | raw scores | fp32 | compute | compute | item |
| cb_sm | 10 | 4096 | 5·HB | masked scores (sink in key tile 0, column 0) | fp32 | compute | compute | item |
| cb_max | 11 | 4096 | 1 | row max | fp32 | compute | compute | item |
| cb_p | 12 | 4096 | 5·HB | probabilities (column 0 of key tile 0 zeroed in place before PV) | fp32 | compute | compute | item |
| cb_psink | 18 | 4096 | 2·HEADS_PER_CORE | msink[FIRST0 / FULL0][head] = key tile 0's additive term | fp32 | compute | compute | call |
| cb_rsum | 13 | 4096 | 1 | 1 / row sum | fp32 | compute | compute | item |
| cb_o | 14 | 4096 | 4 | unnormalised P V | fp32 | compute | compute | item |
| cb_out | 15 | 2048 | 4·OUT_DEPTH | output tiles | bf16 | compute | writer | item |
| cb_scalar_rd | 16 | 64 | 3 | reader-private slot/start/end landing | uint32 | reader | reader | start |
| cb_mask_tbl | 17 | 2048 | 3 | reader-private constant masks (zero / diag / full, built in L1; local copies into cb_mask) | bf16 | reader | reader | call |

Ring core: cb_rin (bf8, 20 tiles), cb_rout (bf16, 20), cb_nin (bf16, 20), cb_nout (bf8, 20), cb_rmw (bf8, 2, writer-private), cb_scalar (64 B ×3). Fabric cores: cb_stage (bf16, 20 tiles = one kv tile-row of both heads), cb_scalar.

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB | Output CB | CB state after |
|---|---|---|---|---|---|---|
| 1 | qk_block | 1×6 · (1×6)^T, ×5 | matmul_block (transpose, in1 NoWaitNoPop + base offset) | cb_q (retained), cb_k (resident) | cb_s (5) | cb_q popped by compute after the 5th call |
| 2 | mask_block | 5 tiles + 1 | eltwise_chain BinaryFpu Add; CopyTile | cb_s, cb_mask (held), cb_sinkt (held) | cb_sm (6) | cb_mask popped after 4 heads |
| 3 | max_block | 1×6 → 1 | reduce MAX ROW, WaitUpfrontNoPop | cb_sm | cb_max | cb_sm still fronted |
| 4 | exp_block | 6 tiles | eltwise_chain BinaryFpu Sub (bcast col) → MulUnary(scale) → Exp | cb_sm, cb_max | cb_p (6) | cb_sm, cb_max popped |
| 5 | sum_block | 1×6 → 1 | reduce SUM ROW, WaitUpfrontNoPop, post-op Recip | cb_p | cb_rsum | cb_p fronted |
| 6 | pv_block | 1×5 · 5×4 | matmul_block (in1 NoWaitNoPop, base = row·4) | cb_p (pops 5), cb_v | cb_o (4) | compute pops cb_p's 6th (sink) tile |
| 7 | norm_block | 4 tiles | eltwise_chain BinaryFpu Mul (bcast col) | cb_o, cb_rsum | cb_out | — |

## API Mapping

| Block operation | Type | Function | File:Line | Params / block knobs |
|---|---|---|---|---|
| qk_block / pv_block | helper | `compute_kernel_lib::matmul_block` | `ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp:358` | in1 policy `NoWaitNoPop`, `In1BaseOffsetFn` = window row base, `in1_per_core_w` |
| mask / exp / norm / sink tile | helper | `compute_kernel_lib::eltwise_chain` | `ttnn/cpp/ttnn/kernel_lib/eltwise/api/chain.hpp:620` | `BinaryFpu`, `MulUnary`, `Exp`, `CopyTile`, `PackTile` |
| max / sum | helper | `compute_kernel_lib::reduce` | `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_compute.hpp:673` | `ReduceInputBlockShape::row(6)` |
| scaler tile | helper | `dataflow_kernel_lib::prepare_reduce_scaler` | `ttnn/cpp/ttnn/kernel_lib/reduce_helpers_dataflow.hpp:70` | 1.0 |
| ring convert | helper | `eltwise_chain(CopyTile, PackTile)` | chain.hpp | — |
| fabric send / inc | helper | `dataflow_kernel_lib::ccl::FabricStreamSender` | `ttnn/cpp/ttnn/kernel_lib/ccl/ccl_helpers_dataflow.hpp` | unicast write 2048 B, arm_inc |
| compute reads meta | raw_api | `ckernel::read_tile_value` | `tt_metal/hw/inc/api/compute/cb_api.h:202` | Helpers considered and rejected: none of the kernel_lib helpers expose a scalar read from a CB; the per-qt window base is device-derived (depends on `start`) so it cannot be a runtime arg |
| ring row merge | raw (dataflow byte copy) | — | — | no helper merges rows of a bfp8 tile; the packer cannot write a sub-tile |

## Broadcast Verification

| Phase | Op | CB_A Valid Region | CB_B Valid Region | Broadcast Dim |
|---|---|---|---|---|
| sink tile | Add | cb_col0: All | cb_sink_in: element [0,0] | Scalar |
| exp_block | Sub | cb_sm: All | cb_max: Col0 (REDUCE_ROW out) | Col |
| norm_block | Mul | cb_o: All | cb_rsum: Col0 | Col |
| mask_block | Add | cb_s: All | cb_mask: All | None |

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation |
|---|---|---|
| Chunk geometry on device | trace replays with new start/end; host must not decide | every kernel reads start/end; host builds a chunk-independent program |
| Ring rows read before overwritten | a full chunk rewrites all 128 rows the halo reads | ring core copies the old rows to scratch first, ring write runs after (same core); workers read only the copy |
| Partial ring tiles | end not 32-aligned: up to 2 position tiles land in one ring tile | per-row byte merge (bfp8: 64 B exponents [face][row], 4 × 256 B mantissas); write barrier between position tiles |
| Persistent scratch reuse across calls | peer of call N+1 could overwrite rows call N still reads | fabric `ready` handshake first: a peer sends only after this chip's fabric core runs call N+1 (all of call N finished) |
| Global `ready` semaphore across calls | stale counts hang or race | reset right after its wait; the peer's next inc can only come after this chip's data reached it |
| -inf masks | exp(-inf) = 0, m always finite (sink column) | full-mask tiles for negative positions; sink column guarantees a finite max |
| compute reads meta | `read_tile_value` after hw startup returns garbage (sdpa note) | read before `compute_kernel_hw_startup` |
