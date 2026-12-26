# Operation Design: matmul_reduce_scatter

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (2D-multicast matmul + line/ring reduce-scatter over Fabric 2D) |
| Goal | One dispatch: every chip computes its partial `A[g] @ W[g]` (fp32), the group sums the partials with the **stock line chain** (bit-exact with `ttnn.linear(fp32)` + `ttnn.reduce_scatter(Linear)`) while scattering slice p to chip p. |
| Math | `P_g = A_g @ W_g` (fp32, K ascending in fp32 DEST). Line, slice j at chip j: `F = P_0; F = add(P_k, F), k=1..j-1`; `B = P_{G-1}; B = add(P_k, B), k=G-2..j+1`; `out = P_j; out = add(out, F) if j>0; out = add(out, B) if j<G-1`. `add` = one FPU `add_tiles` of two fp32 CB tiles (operands truncated to tf32 by the unpacker), packed fp32. |
| References | `eval/prompts/matmul_reduce_scatter_m5f.txt` (task), `eval/prompts/matmul.txt` (2D mcast blocking), `ttnn/ttnn/operations/examples/fabric_reduce_scatter/` (relay transport, ready fence, arrival counters), `ttnn/ttnn/operations/examples/fabric_all_gather/` (groups, links, fabric connections), `reduce_scatter_minimal_async/.../line_reduction.cpp:91` (stock add chain), `kernel_lib/matmul_block_helpers.hpp`, `kernel_lib/eltwise/api/convenience.hpp`, `kernel_lib/mcast/` |

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| cluster_axis | int | yes | 0, 1 (size ≥ 2) | — | host (selects groups) |
| scatter_dim | int | no | -2, -1 | -2 | host (slice geometry) |
| topology | Topology | no | Linear, Ring | Linear | host (schedule tables) |
| num_links | int/None | no | 1..discovered | all discovered | host (port count) |
| compute_kernel_config | ComputeConfigDescriptor | no | any; fp32 DEST always on (precision floor) | HiFi2, fp32_dest_acc_en=True | CT |
| memory_config | MemoryConfig | no | interleaved (DRAM/L1) | DRAM interleaved | host |
| output_dtype | DataType | no | bfloat16, float32 | bfloat16 | CT (cb_out format) |

## Tensors

### Input

| Property | Requirement |
|----------|-------------|
| Shape | A `(..., M, K)` rank 2–4, leading dims 1; W `(K, N)`; identical on every device |
| Dtype | A bf16 (bf8b TARGET); W bf16 / bf8b (bf4b TARGET) |
| Layout | TILE |
| Memory | DRAM interleaved |

### Output

| Property | Value |
|----------|-------|
| Shape | `(..., M/G, N)` (scatter -2) or `(..., M, N/G)` (scatter -1) |
| Dtype | `output_dtype` (bf16 default, float32 for the model) |
| Layout | TILE |
| Memory | `memory_config` (DRAM interleaved default) |

## Bounds (perf focus: 640×1792 · 1792×5632, bf16 × bf8b, HiFi4, G=4 line, 2 links, scatter -1, fp32 out)

| Bound | ns | Source |
|-------|----|--------|
| Speed of light (fp32 wire) | 85 0xx (matmul) / eth 72 090 at 50 GB/s | feature_spec `sol_terms_fp32_wire`; matmul 84 954 (HiFi4, 110 cores) binds |
| Roofline, link at measured rate | ≈ 235 000 | end chip's outgoing link carries the 3 fp32 slices it starts: 3 × 640×1408×4 B = 10.81 MB over 2 links × 23 GB/s (prompt: links measured 22.5–24 GB/s/direction on this Galaxy). No design can avoid this: P_0's contribution to slices 1..3 must cross link 0→1, and the add semantics need fp32 (tf32-significant) operands. |
| Calculator estimate (rank 1) | 275 952 | `pipeline_spec.py pipeline_spec.json --sweep` (below) |
| Measured (final, after Perf 2) | 271 897 fastest / 284 864 slowest (K=1792); 251 652 / 258 659 (K=640) | same protocol |
| Measured (Phase 0) | 320 230 fastest / 333 342 slowest (K=1792); 256 208 / 262 871 (K=640) | perf_focus_measure.py, ccl_perf protocol, fp32 out, 5×500 calls. Stage zones: matmul 117 µs (SOL 85), end-chip link active ~222 µs at ~24 GB/s/link + 52 µs idle waiting for staged data |

Calculator record:
- `python3 .claude/tools/perf_calculator/pipeline_spec.py ttnn/ttnn/operations/matmul_reduce_scatter/pipeline_spec.json --sweep` (relay pattern, line, bh_galaxy, 2 links, 23 GB/s): rank 1 `cores=110 rounds=concurrent block=4` 275.95 µs (3.25× SOL), tie with `cores=96` and `crossing_first`; `block=11` 306.6 µs (+11%), `local_first` 326.5 µs. Link load 10.81 MB/chip. Chosen: 110 cores, 4 N-tiles per core per slice (the split below is exactly that), concurrent rounds.
- `estimate.py sweep /tmp/wsweep.json --phase Planner` (W column-block read, 11 senders, 56×4 bf8b tiles per item, with A reads concurrent): rank 1 NoC0 batch 28 → 9.17 µs/item (vs ~21 µs matmul per item); NoC1 2.7× slower. Chosen: W read on NoC0 (reader), whole K-block per barrier.

## Blocking Model

### Axes

| Axis | Character (+ one-clause reason) | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|--------------------------------|-------------|---------------|-------------|-----------------|--------------|
| m (rows) | independent (output rows) | `bm` (tiles per core per round) | `ceil(Ms/gy)` clamped by L1 | host plan `_plan_split` | grid rows `gy ≤ 10` | knob-turn |
| n (cols) | independent (output cols) | `bn` | `ceil(Ns/gx)` clamped by L1 | host plan | grid cols `gx ≤ 11` (column 11 holds the ports) | knob-turn |
| k | dependent (summed in DEST, ascending, exactness fact 1: never split) | `kb` (K-block) | largest divisor of Kt ≤ `KB_MAX`=16 that fits | host plan | none (whole per core) | knob-turn |
| slice j (scatter dim / G) | dependent across chips (the cross-chip SUM; the caller split it) | one slice per step | G steps per round | host schedule | every core owns its piece of every slice | — |
| round (sub-block of every slice) | independent | `Rm×Rn` rounds | 1 on perf shapes | derived from bm, bn | — | knob-turn (more rounds = earlier first send) |
| A rows (reuse-shared along n) | reuse-shared: A does not vary along n → multicast along grid rows; for scatter -1 also invariant across slices → resident per round | resident flag | resident if `Kt·bm` fits | host plan | first grid column sends | — |
| W cols (reuse-shared along m) | reuse-shared: W does not vary along m → multicast down grid columns; scatter -2: invariant across slices → resident | resident flag | resident if fits (scatter -2) | host plan | first grid row sends | — |

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| cb_wgt / cb_act (streamed) | `D_STREAM` | 2 K-blocks | next K-block's DRAM read + multicast under this one's matmul |
| cb_partial | `MM_LEAD` (+1) | all G MMs of a round (lead = G) | matmuls never wait on arrivals; adds run as arrivals land |
| cb_send | `D_SEND` | sends per round (≤ G-1) | compute never waits for the port to pull |
| cb_land_fwd/bwd | `D_ROUND` | min(R, 2) rounds of arrivals | upstream sends round r+1 while round r is summed; credits only when R > D_ROUND |
| cb_stage (port) | `D_STAGE` | 2 pieces' packets | pull of the next piece under the fabric send of this one |
| cb_out | 2 | 2 pieces | DRAM write under the next final add |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| fp32 DEST half-sync = 4 tiles | out subblock h×w | `h·w ≤ 4` | DEST overflow → wrong results |
| fabric packet payload (`get_tt_fabric_max_payload_size_bytes`) | bytes per packet | piece split into packets of ≤ payload rounded down to 16 B | router rejects / corrupts |
| landing slot addressing (identical CB lists on every chip → same CB address everywhere) | every CB capacity | group-wide max (worst chip) on every chip | slot address mismatch between chips |
| resident re-push (FIFO wraps exactly) | resident CB capacity | exactly `nkb·kb·b` pages, all pushes nominal-size | stale data reused |
| L1 budget | bm, bn, kb | `_plan_split` shrinks bn then bm, then kb | OOM |
| arrival counter / credit semaphores | per call counts < 2^32 | — | — |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| L1-landing relay, resident invariant operand | built | invariant operand slab `Kt·b` fits L1 | `bm×bn` per core per round | A, W cross DRAM once; output once; partials never touch DRAM; each slice crosses each link it must (relay = minimum byte-hops for a line) | fewer rounds: fewer per-round credits/fences, larger packets per piece |
| L1-landing relay, streamed invariant operand | built | slab does not fit | same | invariant operand re-read once per slice of a round (≤ G×) — the cost of the L1 bound | fewer re-reads |
| Credit-gated landing | built (part of both) | `R > D_ROUND` | same | none extra (one credit packet per round per link) | — |
| DRAM-landing relay (stock / example) | rejected | — | — | each arrival written to and re-read from DRAM (~36 MB extra on a middle chip) — superseded by L1 landing | — |
| Split K across cores/chips | rejected | — | — | breaks exactness fact 1 (ascending K into one DEST) | — |
| Direct sends to the owner (no relay) | rejected | — | — | the stock chain is a relay; direct sends move the same bytes on a line but the adds would then all run on the owner — still exact, but no gain on a line and more L1 | — |
| bf16 on the wire | rejected | — | — | not exact (stock sums fp32 partials) | — |

### Traffic ranking

| Split | DRAM crossings | Cross-core / fabric | Verdict |
|-------|---------------|---------------------|---------|
| 2D output split per slice (each core owns a bm×bn piece of every slice), A mcast rows, W mcast cols, P in L1, relay adds on the owning core, ports pull/push L1→fabric→L1 | A ×1 (resident), W ×1, out ×1 | A: gx-way mcast, W: gy-way mcast; partial pieces: 1 NoC read by the port + 1 fabric write per hop | **chosen** (calculator rank 1, 110 cores, 4 N-tiles) |
| same, P spilled to DRAM and read by ports (example) | + P write/read (14.4 MB fp32) + arrivals write/read | — | rejected: ~2× DRAM traffic, DRAM would rival the link |
| slices owned by disjoint core groups (each group one slice) | same | — | rejected: first send waits for a 1/G-of-the-grid matmul (4× later) |

### Block schedule

```cpp
for (round r : rounds) {                    // rounds = Rm x Rn sub-blocks of every slice
  for (step s : steps_in_mm_order) {        // G steps: this chip's fwd sends, bwd sends (interleaved), final
    load_operands(r, s);                    // A/W K-blocks: DRAM -> first core of line -> multicast; resident slab re-pushed
    matmul_piece(r, s);                     // bm x bn, K ascending, fp32 DEST, pack fp32 -> cb_partial | cb_send (chain start)
  }
  for (step s : steps) {
    land(r, s);                             // writer: wait arrival counter, push landing CB (remote wrote it)
    relay_add(r, s) | final_add(r, s);      // add_tiles(cb_partial, cb_land_d) -> cb_send ; or (P+F)+B -> cb_out
    hand_off(r, s) | store_out(r, s);       // writer: mailbox to port ; or DRAM write
  }
  credit(r);                                // writer: landing of round r consumed -> opposite port -> fabric credit upstream
}
// port (dir, link): for each send unit, for each served core: pull piece (NoC read) -> fabric write to the same core's
// landing slot on the neighbour; group leader's last packet = fused write + flushed atomic inc.
```

Frequencies: matmul init once per MM, add init once per add step; mcast once per K-block (resident operand once per round); one fabric credit per round per link; one flushed increment per `FLUSH_GROUP` cores per unit.

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| overlap: all MMs of a round before the adds (MM_LEAD = G) | middle chips start relaying only after 4 matmuls (~85 µs); fine while the end-chip link binds | MM_LEAD 0..2 (cut-through) |
| first send at ~1/G of the matmul | end chip's link idles ~21 µs | R = 2..4 rounds (earlier first piece), or slice-3-first sub-rounds |
| port pull: one piece per barrier | link may idle between pieces | deeper trid-pipelined pulls |
| FLUSH_GROUP = 8 | flushed increments throttle the link | 4 / 16 |
| port placement (column 11, top rows) | NoC distance to the Ethernet cores | probe-based placement |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| A, W DRAM → line sender L1 | bf16 / bf8b tiles | TensorAccessor reads, one barrier per K-block (NoC0) | valid tiles only; padded tiles are garbage that only reach garbage outputs |
| sender → line | same | kernel_lib `Mcast` (handshake) — A along grid rows, W down grid columns | every core pushes nominal-size blocks so write pointers agree |
| matmul → cb_partial / cb_send | fp32 | `matmul_block` helper, spill via fp32 `UnpackToDestFp32` CB (lossless) | exact per fact 1 |
| cb_send (matmul core) → port stage | fp32 | port NCRISC NoC read of the core's slot (address = scratch base + slot·piece) | mailbox word per served core on the port; port acks `consumed_d` semaphore |
| port stage → neighbour's landing | fp32 | fabric unicast writes (BRISC), payload ≤ max packet | every chip declares the same CB list, so the landing CB has the same address on every chip; the port reads it with get_write_ptr (the CB spans the ports) |
| landing + partial → sum | fp32 → fp32 | FPU `add_tiles(cb_partial, cb_land)`: both CB operands unpacked to SrcA/SrcB (tf32), fp32 DEST, packed fp32 | exactly the stock op |
| final | fp32 → out dtype | `add(add(P, F), B)` through fp32 `cb_sum1` | forward first, then backward (stock order) |
| cb_out → DRAM | out dtype | TensorAccessor writes (NoC1) | |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | piece = `bm×bn` output tiles of one slice in one round |
| Grid | matmul rect `gx×gy` at logical (0,0), `gx ≤ 11`, `gy ≤ 10`; ports in logical column 11 (one per link and direction) |
| Per-core work | G pieces per round, R rounds; core (cx, cy) owns rows `[rm·gy·bm + cy·bm, +bm)` and cols `[rn·gx·bn + cx·bn, +bn)` of every slice (clipped to the slice) |
| Remainder | ceil splits; clipped tiles are computed on garbage and never read/written/sent… sent: pieces travel whole (nominal size) to keep slot addressing uniform; perf shapes have no clipping |
| Port service | port (d, l) serves matmul cores with row-major rect index `% L == l`, in that order; groups of `FLUSH_GROUP` consecutive served cores, last one = leader |

Perf focus split: Ms=20, Ns=44 → gy=10, bm=2, gx=11, bn=4, R=1, kb=14 (Kt=56) / 10 (Kt=20). 110 matmul cores.

## Circular Buffers

| Semantic Name | Index | Page Size | Num Pages | Sizing rationale | Format | Producer | Consumer | Lifetime |
|---------------|-------|-----------|-----------|------------------|--------|----------|----------|-----------|
| cb_act | 0 | A tile | resident: `nkb·kb·bm`; streamed: `D_STREAM·kb·bm` | spans k (resident) / streams k | A dtype | reader | compute | call |
| cb_wgt | 1 | W tile | resident (scatter -2): `nkb·kb·bn`; else `D_STREAM·kb·bn` | spans/streams k | W dtype | reader | compute | call |
| cb_spill | 2 | 4096 | `P` (only if nkb > 1) | one piece's partial between K-blocks | Float32, UnpackToDestFp32 | compute | compute | per MM |
| cb_partial | 3 | 4096 | `n_partial·P` | MMs of a round whose piece is summed | Float32 | compute | compute | round |
| cb_send | 4 | 4096 | `D_SEND·P` (also on the port cores: same address) | sends in flight | Float32 | compute | writer (pops; port reads remotely) | round |
| cb_land_fwd | 5 | 4096 | `D_ROUND·A_f·P` (also on the port cores) | arrivals of D_ROUND rounds | Float32 | writer (push after remote write) | compute | rounds |
| cb_land_bwd | 6 | 4096 | `D_ROUND·A_b·P` (also on the port cores) | same | Float32 | writer | compute | rounds |
| cb_sum1 | 7 | 4096 | `P` (if final has both arrivals) | `add(P, F)` before `+B` | Float32 | compute | compute | final step |
| cb_stage | 8 | packet bytes | `D_STAGE·npk` (ports only) | packets of 2 pieces | Float32 bytes | port reader | port sender | call |
| cb_out | 16 | out tile | `2·P` | final piece + next | out dtype | compute | writer | final step |

## Block Operation Realization

| # | Block operation | Block shape | Helper? | Input CB | Output CB | CB state after |
|---|-----------------|-------------|---------|----------|-----------|----------------|
| 1 | load_operands | A `bm×kb`, W `kb×bn` per K-block | Mcast helper + TensorAccessor | DRAM | cb_act, cb_wgt | resident slab re-pushed, not re-read |
| 2 | matmul_piece | `bm×bn`, nkb K-blocks | `matmul_block` | cb_act, cb_wgt | cb_partial or cb_send | inputs popped per K-block |
| 3 | land | `P` | raw (fabric-written CB) | remote | cb_land_d | pushed |
| 4 | relay_add | `P` | eltwise `add` | cb_partial, cb_land_d | cb_send | both popped |
| 5 | final_add | `P` | eltwise `add` ×1–2 | cb_partial, cb_land_f, cb_land_b, cb_sum1 | cb_out | popped |
| 6 | hand_off / pull / send | `P` | raw fabric (no helper covers pull + fabric relay) | cb_send | remote cb_land | popped after port ack |
| 7 | store_out | valid tiles of `P` | TensorAccessor | cb_out | DRAM | popped |

## API Mapping

| Block operation | Type | Function | File:Line | Args | Which params are block knobs |
|-----------------|------|----------|-----------|------|------------------------------|
| matmul_piece | helper | `compute_kernel_lib::matmul_block` | kernel_lib/matmul_block_helpers.hpp:389 | `MatmulBlockShape::of(bm/sh, bn/sw, sh, sw, kb, nkb)` | bm, bn, kb |
| relay_add, final_add | helper | `compute_kernel_lib::add` | kernel_lib/eltwise/api/convenience.hpp:51 | `IterationShape::tiles(P)` | P |
| load_operands (mcast) | helper | `McastArgs::sender/receiver` | kernel_lib/mcast/kernel/mcast_args.hpp | handshake on | kb, bm, bn |
| fabric relay | raw_api | `WorkerToFabricEdmSender`, packet headers | tt_metal/fabric/hw/inc/edm_fabric/edm_fabric_worker_adapters.hpp | — | packet size |

Helpers considered and rejected for the fabric relay: `kernel_lib/ccl/ccl_helpers_dataflow.hpp` covers unicast / fused write+inc streams for a fixed route, but not a per-packet destination core that changes every piece plus credit forwarding interleaved on the same connection; the example kernels (`fabric_reduce_scatter`) are raw for the same reason.

## Key Risks and Gotchas

| Risk | Why it bites here | Mitigation in this design |
|------|-------------------|---------------------------|
| Bit-exactness vs stock | any other add order, SFPU add, DEST-resident partial, bf16 wire or packer-L1 K accumulation changes bits | partial packed fp32 to a CB, then FPU `add_tiles(cb_partial, cb_land)`; final via cb_sum1; spill CB `UnpackToDestFp32`; acceptance test compares bitwise to stock |
| Landing writes before the neighbour started the call | L1 reused by the previous call | ready fence (global semaphore, persistent, re-armed by subtraction) |
| Landing slot reuse when R > D_ROUND | upstream overwrites unconsumed slots | per-round credits forwarded by the opposite-direction port, polled in every sender wait (no credit deadlock) |
| Arrival increments throttle the link (flushed) | prior op measured halving per packet | one flushed increment per FLUSH_GROUP cores; the leader's writer forwards local increments |
| bf16 output vs `typecast(stock)` | packer rounding fp32→bf16 may differ from the SFPU typecast | verified in the acceptance test; fallback: SFPU typecast tile op |
| Ring not testable on this box | no wrap link, ring mock collects nothing here | same tables for any G; schedule unit-tested on host |
| Host cost | 76 calls a chunk | per-chip programs cached per call signature (no addresses in the key); a call patches (A, W, OUT) into the common args: 0.43 ms/call measured |
