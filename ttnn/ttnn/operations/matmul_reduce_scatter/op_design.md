# Operation Design: matmul_reduce_scatter

## Overview

| Field | Value |
|-------|-------|
| Classification | fused (2D multicast matmul + bidirectional ring reduce-scatter over Fabric) |
| Goal | One `ttnn.generic_op` (one `MeshProgramDescriptor`) per call: every chip computes its partial `A @ W` in transport order and the group sums the partials while scattering block `p` to chip `p` |
| Math | `P = sum_g A[g] @ W[g]`; `out[p] = P[.., p*M/G:(p+1)*M/G, :]` (dim -2) or `P[.., :, p*N/G:(p+1)*N/G]` (dim -1) |
| References | `.claude/references/mrs-ring-design.md` (prescribed design), `fused-ccl.md`, `blackhole-fabric.md`, `blackhole-ccl-kernels.md`; `examples/mcast_topology` (2D mcast with `ttnn.Mcast`); fabric_reduce_scatter / fabric_all_gather examples (port reader/sender, arrival counters, ready fence; read from git `1739c78a867`); `ttnn/cpp/ttnn/kernel_lib/matmul_block_helpers.hpp`, `eltwise/api/convenience.hpp`; ttnn `matmul_reduce_scatter_prefill` (copy-adapt reference) |

## Structure: `pipeline_spec.json`

| Perf case / regime | File | Sweep command |
|--------------------|------|---------------|
| deepseek_v3_o_proj (spec only) | `pipeline_spec.json` | refused by `pipeline_spec.py` (ring on the send axis + relays, several chips) — ranked with `opgraph.py` instead |
| all 18 cases | `.claude/tools/perf_calculator/opgraph_examples/mrs_cases/*.json` | `python3 opgraph_examples/mrs_sweep.py <cases> --strips` |

Calculator runs (2026-12-09, this session): `mrs_sweep.py 01_deepseek_v3_o_proj 15_kimi_k27_dflash_fc ... --strips --top 6`
(the strip layout charges whole output tiles per core on a real rectangle — the layout this op builds):

| Case | Rank 1 | us | Note |
|------|--------|----|------|
| deepseek_v3_o_proj | ring, chunks=1, adds on workers | 170.3 | compute 143.5 us critical; chunks 4 / 14 lose to whole-tile rounding on a rectangle |
| kimi_k27_dflash_fc | ring, chunks=4, adds=ports (6 reducer cores) | 86.0 | links 65 % busy; chunks matter here |

The reference design's table (`mrs-ring-design.md`, `strip=none`) picks C = 14 for o_proj; with whole-tile rectangles
the calculator itself ranks C = 1 first. **C is therefore a knob (`chunks`), default = the design's rule clipped by
the lane-efficiency rule below, and Stage 3 / Stage 4 measure it per case.**

## Bounds

SOL per chip from `eval/golden_tests/matmul_reduce_scatter/sol.py` (QuietBox 2 constants, 110 matmul cores):

| Case | SOL ns | Binding | DRAM ns | ETH ns | Calculator (ring, strips) |
|------|--------|---------|---------|--------|---------------------------|
| deepseek_v3_o_proj 640x4096x7168 bf8b | 123 570 | matmul | 70 848 | 34 406 | 170 300 |
| kimi_k27_dflash_fc 640x1792x7168 | 54 062 | matmul | 35 616 | 34 406 | 86 040 |
| glm53_dense_ffn_down_packed4 2560x3072x6144 | 317 750 | matmul | 85 248 | 117 965 | — |
| mimo_v26_flash_mlp_down 640x4096x4096 HiFi4 | 141 222 | matmul | 47 616 | 19 661 | — |
| glm53_q_a_proj_rows 640x1536x2048 | 13 240 | matmul | 11 648 | 9 830 | — |

Roofline: every case is matmul-bound; the roofline is the matmul on the lane grids actually used:
`max_lane(P_lane) * Kt * pieces_per_lane * t_tile(fidelity)` (whole tiles per core, up to 110 matmul cores on the
12 x 10 p150b grid, t_tile = 24 ns at HiFi2) plus the last piece's final add + write tail. The planner's cost model
(`plan_geometry.evaluate`) is this roofline plus a DRAM term for streamed operands.

Measured (Stage 3, `eval/golden_tests/matmul_reduce_scatter/perf_measure.py`, 5 experiments, fastest chip, us):

| Case | SOL | Roofline (matmul at the chosen blocks) | Measured |
|------|-----|-----------------------------------------|----------|
| deepseek_v3_o_proj | 123.6 | 147 (P=4, 12 pieces/lane, Kt=128) | 242.0 |
| kimi_k27_dflash_fc | 54.1 | 64 (P=2, 24 pieces, Kt=56) | 256.0 |
| glm53_q_a_proj_rows | 13.2 | 9 | 77.5 |
| mimo_v26_flash_o_proj (HiFi4) | 70.6 | 74 | 181.1 |
| glm53_dense_ffn_down_packed4 | 317.8 | — | 700.3 |

After the perf tournament (Perf 1 graduated two changes, Perf 2 null): DS-V3 o_proj 230.8, DFlash fc 247.4,
GLM q_a rows 73.7, MiMo o_proj 173.9, GLM FFN packed4 650.0 (changelog `## Perf 1` / `## Perf 2`).

Stage breakdown (zones, chip 0): the matmul phase (reader + matmul) ends at 200-218 us on o_proj / dflash and is
reader-bound where P is small (one W-line sender reads and multicasts each piece's W serially with the A path);
then a 25-40 us worker tail (last relay + final add + write).

## Parameters

| Name | Type | Required | Valid Range | Default | CT/RT |
|------|------|----------|-------------|---------|-------|
| cluster_axis | int | yes | 0, 1 (SUPPORTED: 1) | — | host |
| scatter_dim | int | no | -2, -1 | -2 | host (geometry) |
| topology | ttnn.Topology | no | Linear, Ring | Linear | host (schedule) |
| num_links | int/None | no | 1..discovered | all usable | host (ports per direction) |
| compute_kernel_config | ComputeConfigDescriptor | no | any fidelity | HiFi2, fp32_dest_acc_en=True | CT (fidelity); fp32 DEST always on |
| memory_config | MemoryConfig | no | interleaved | DRAM interleaved | host |
| chunks (module knob `CHUNKS_OVERRIDE` / `chunks_for()`) | int | — | >= 1 | design rule, lane-efficiency clipped | host |

## Tensors

| Property | A (input) | W (weight) | Output |
|----------|-----------|------------|--------|
| Shape | (..., M, K), leading dims 1, rank 2-4 | (K, N) | (..., M/G, N) or (..., M, N/G) |
| Dtype | bfloat16 / bfloat8_b | bfloat8_b | bfloat16 always |
| Layout | TILE | TILE | TILE |
| Memory | DRAM interleaved | DRAM interleaved | memory_config (default DRAM interleaved) |

Scratch (op-internal): one DRAM-interleaved bf16 TILE tensor per call, same address on every chip, holding the landing
slots of arrived partial sums (`ceil(slots / banks) * PK * banks` pages).

## Blocking Model

### Axes

| Axis | Character | Extent knob | Phase 0 value | Knob source | Core-assignment | Later unlock |
|------|-----------|-------------|---------------|-------------|-----------------|--------------|
| chip / owner (G) | dependent (the cross-chip sum) + scatter | — (G = group size) | G | mesh | ring schedule: chip s computes owner `(s - sign(1+t)) mod G` at step t | — |
| block half (lane) | independent | 2 lanes | 2 (1 when the block is 1 tile wide) | `plan_geometry` | lane 0 / lane 1 = two core rectangles; Ring: lane = direction | knob-turn |
| chunk (along the half's longer side) | independent | `chunks` C | the largest C <= the design rule (2 / 14 / 4) whose estimate (max over lanes of matmul whole-tile time and DRAM traffic incl. re-reads) is within 10 % of the best C | `plan_geometry` (`CHUNKS_OVERRIDE` for experiments) | sequential pieces on the lane grid | knob-turn |
| M (piece rows) | independent | `mt` per core | ceil(ph / rows used) | `plan_lane` | lane grid axis (orientation searched) | knob-turn |
| N (piece cols) | independent, W reuse-shared down a line | `nt` per core | ceil(pw / cols used) | `plan_lane` | other lane grid axis | knob-turn |
| K | dependent (in DEST / packer L1 acc) | `kb` | largest divisor of Kt <= 64 that fits L1 after residency is chosen | `_fit_l1` | not split (whole K per core) | knob-turn |
| A rows across pieces | reuse-shared (same rows every piece when chunks split columns) | residency | resident (mt x Kt) when the rows never change over the lane's pieces and it fits, else streamed (2 x mt x kb) | `_fit_l1` | broadcast regime row | — |
| W cols across pieces | reuse-shared for dim -2 with C = 1 (every owner uses the lane's same columns) | residency | resident (Kt x nt) when the cols never change and it fits, else streamed (2 x kb x nt) | `_fit_l1` | broadcast regime row | — |

### Buffer-depth knobs

| CB | Depth knob | Phase 0 value | What the depth buys |
|----|------------|---------------|---------------------|
| cb_act (A) | resident: Kt/kb K-blocks; stream: 2 | resident / 2 | DRAM+mcast of block b+1 under matmul of b |
| cb_weight (W) | `W_DEPTH` | 2 K-blocks | same |
| cb_handoff (bf16 partial slots) | `HANDOFF_SLOTS` | 2 pieces | matmul of piece k+1 while workers drain piece k |
| worker cb_own / cb_arr_a / cb_arr_b / cb_send | `PKT_DEPTH` = 2 x `PKT_BATCH` | 8 packets each (batches of 4 per reader barrier) | gather of batch b+1 under add / send of b |

### Mechanism caps

| Mechanism | Cap on which extent | Clamp | What happens unclamped |
|-----------|--------------------|-------|------------------------|
| fp32 DEST half-sync | subblock sbh x sbw | <= 4 tiles | DEST overflow, wrong results |
| fabric max payload (14400 B) | packet tiles PK | `max_payload // 2048` (7) | router rejects / truncates |
| packet header pool | headers per RISC | 12 (we use PKT_GROUP + 1) | pool exhaustion hang |
| one producer per router channel | ports | one core per (direction, link) | corrupted channel |
| handoff slot addressing | pushes per piece | exactly P = mt x nt tiles per piece into a 2P CB | consumer reads the wrong slot |
| semaphores per core | ids | <= 16 (7 local + 3 global + 2 per fabric connection) | program build error |
| packet slot contiguity | a packet's tiles in one DRAM bank | slot s -> bank s % B, pages (row*PK+i)*B + bank | packet overwrites foreign pages |

### Regimes

| Regime | Status | Predicate | Block | Data movement vs. minimum | What a bigger block buys |
|--------|--------|-----------|-------|---------------------------|--------------------------|
| Ring (RingBalanced) | built | topology=Ring, config wraps the axis, G >= 3 | half-block chunk pieces, both directions | A read twice (once per lane, resident), W once (dim -1) or G times (dim -2, rows change per owner), output once; each half crosses G-1 hops (the minimum for a summing ring) | fewer per-piece fixed costs; less padding |
| Line | built | topology=Linear (or G == 2) | same pieces; each owner's block travels from the line end toward it | busiest link carries G-1 blocks' partial sums (vs (G-1)/2 on a ring): inherent to a line | — |
| A resident | built | every piece of the lane has the same rows (dim -1 with chunks along columns) and mt x Kt fits | mt x Kt | A crosses DRAM once per lane | — |
| A streamed | built | otherwise | mt x kb, depth 2 | A re-read once per piece (dim -2: rows change per owner; reloaded only when the rows change) | — |
| Direct send (each partial straight to its owner) | rejected | — | — | superseded by the ring per the prescribed design; fallback only if the per-hop relay cost dominates (measure first) | — |
| Adds on matmul cores (ttnn op's fused finish) | rejected | — | — | the design puts adds on separate reducer cores | — |

### Traffic ranking

Chosen: 2D output split per lane (M and N over the lane rectangle), K whole per core, A multicast along one grid
axis, W along the other (each operand crosses DRAM once per piece-line, not once per core); partials stay in L1
(matmul core -> worker core over the NoC, no DRAM round-trip); only arrivals land in DRAM (scratch) because the
fabric writes to a fixed final address without credits. Rejected: (a) DRAM staging of own partials (+2 x M x N x 2 B
DRAM per chip); (b) K split across cores (needs an extra on-chip combine); (c) a single whole-grid lane (both
directions' pieces on one grid: worse whole-tile rounding on a 12-wide grid and no lane/direction separation).

### Block schedule

```cpp
// matmul core (lane l, grid position (i, j)), pieces k in lane order:
for (k = 0; k < pieces; ++k) {
    load_act_block(k);      // resident: first piece only (re-push afterwards); mcast along the A line
    load_weight_block(k);   // per K-block, mcast along the W line (double-buffered)
    matmul_piece(k);        // matmul_block helper, TileRowMajor, packer L1 acc in fp32 interm, bf16 to cb_handoff
    publish_piece(k);       // +1 on the consumer's ready[lane][parity] semaphore, wait done >= k+1, pop slot
}
// port (dir d, link l), items in order (pieces of direction d, both lanes interleaved by k):
for (item) { per packet of PK tiles: gather own tiles from matmul L1 slots; [relay] read arrival packet from scratch;
             add (fp32 DEST) or copy; fabric-send into the downstream chip's scratch slot (+arrival inc every E-th / last) }
// final (lane l, link l'): per packet: gather own + 1..2 arrivals; add; write tiles to the output DRAM pages.
```

### Perf lamps

| Lamp | Why the default may be wrong here | Nearby alternative to measure |
|------|-----------------------------------|-------------------------------|
| chunks C | C > 1 starts links earlier but rounds pieces to whole tiles per core | C in {1, 2, 4, 14} per case |
| overlap / tail | the last piece's final add + DRAM write is exposed | more final cores; finer chunks on the last step only |
| port placement | ports in the last column, not under their Ethernet core | probe-based placement (fabric rule 6) |
| dim -2 W re-read | W read G times (rows change per owner) | chunk-outer order with W resident per chunk |
| grid synchronization | per-piece handshake matmul<->workers | deeper handoff (3 slots) |

## Dataflow Strategy

| Stage | Format | Mechanism | Notes |
|-------|--------|-----------|-------|
| A read + mcast | A dtype | `TensorAccessor` reads by the line's first core, `ttnn.Mcast` / `McastArgs` sender/receiver pipes (handshake) | resident: loaded once, re-pushed (reserve+push, no data) for later pieces — the CB is exactly mt x Kt so the FIFO returns to the same bytes |
| W read + mcast | bf8b | same, per K-block | |
| matmul | fp32 DEST, fp32 interm (packer L1 acc), bf16 out | `compute_kernel_lib::matmul_block<..., TileRowMajor>` | padded rows/cols (uneven split) computed on garbage, never read |
| handoff | bf16 | matmul writer `noc_semaphore_inc` on the consumer's `ready[lane][k%2]`; consumer `noc_async_read` from the slot `base + (k%2) P + (a nt + b)`; consumer `noc_semaphore_inc` on the core's `done` | slot base: lane core 0 writes `get_read_ptr(cb_handoff)` into the consumer's `slot_base[lane]` semaphore (program semaphores reset to 0 every launch) |
| arrival read | bf16 | `TensorAccessor` page of the landing slot, one read per packet (PK tiles contiguous in one bank) | waits the arrival counter (global semaphore) >= threshold |
| add | fp32 DEST -> bf16 | `compute_kernel_lib::add` / `copy` / `eltwise_chain` (3-input: BinaryFpu + DestReuseBinary) | PK tiles per packet (padding tiles of a short packet are processed, not sent) |
| send | bf16 | raw `WorkerToFabricEdmSender` + header ring (`fabric_set_line_unicast_route`: chip id on 2D, 1 hop on 1D) | fused write + atomic inc every `INC_EVERY` packets and on each item's last |
| final write | bf16 | `TensorAccessor` tile writes to the output | |
| fences | — | ready fence (one header-only inc per port to the peer's opposite port); counters drained and decremented to 0 at the end | global semaphores cached per (mesh id, worker cores) |

## Work Distribution

| Field | Value |
|-------|-------|
| Work unit | a piece: chunk c of lane l's half of owner o's block, (ph x pw) tiles |
| Grid | `compute_with_storage_grid_size()` (12 x 10 on p150b); worker strip = last column(s) (4 x num_links worker cores); matmul region = the rest, cut into two lane rectangles (vertical or horizontal cut, whichever minimizes max-lane P) |
| Per-core work | mt x nt tiles per piece (orientation searched: piece rows on y or on x) |
| Remainder | ceil; the last core row/col computes padded tiles; consumers read only valid tiles (per-piece valid extent from the chunk index) |
| Ring schedule | lane l = direction (0 East: owner `s-1-t`, 1 West: owner `s+1+t`), t = 0..G-1, chunks inner; t < G-1 -> port (d, link), t = G-1 -> final (lane, link) |
| Line schedule | per lane, a lock-step per-piece list schedule (`_line_schedule`): East / West pieces farthest owner first, a piece only after its upstream piece, alternating the two ports; own pieces when no port piece is ready (Perf 1) |
| Link split | a piece's matmul cores q (lane-linear index) go to link q % L |

## L1 ledger

Matmul core (per lane; Tw = W tile 1088 B, Ta = A tile 2048/1088 B, Tb = 2048 B, Tf = 4096 B):

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_act | resident: mt*Kt; stream: 2*mt*kb | one K-block (stream) / all K (resident) | mt x kb (x Kt/kb) | A dtype | mm reader (DRAM + mcast) | matmul | per piece / whole program | no: matmul in0 must be its own CB (helper CB contract) |
| cb_weight | stream: 2*kb*nt; resident: Kt*nt | one K-block / all K | kb x nt | bf8b | mm reader | matmul | per K-block / program | no: in1 |
| cb_interm | mt*nt (only when Kt/kb > 1) | one piece accumulator | mt x nt | fp32 | matmul (packer L1 acc) | matmul | per piece | no: TileRowMajor + L1 acc needs its own region (helper header) and a different format |
| cb_handoff | 2*mt*nt | 2 pieces | mt x nt x 2 slots | bf16 | matmul | workers (NoC reads) | until done | no: slot addressing needs exactly 2P |

Footprint = `cbact + cbweight + [mt*nt*Tf] + 2*mt*nt*Tb` <= `L1_BUDGET` (1.3 MB; `_fit_l1` prefers both operands
resident, then A, then W, each at the largest kb; o_proj: mt=nt=2, kb=64, resident A 2*128*1088 + W 2*64*2*1088 ->
about 0.57 MB; k3 FFN 640x8448 bf16: resident A 2*264*2048 = 1.08 MB, kb=33).

Worker core (port or final): cb_own, cb_arr_a, cb_arr_b, cb_send — each `PKT_DEPTH * PK` bf16 tiles (8 x 7 x 2 KB =
112 KB); 448 KB total. No sharing: four distinct live streams (own, arrival E, arrival W, result).

Data-movement budget per chip: A once per lane (resident) or once per row change; W once (dim -1) / G times (dim -2);
partials L1 -> L1 over the NoC (no DRAM); arrivals (G-1)/G x M x N x 2 B written by the routers and read once;
output M x N x 2 / G written once. **Cheapest-traffic split considered:** K split (no A/W duplication) rejected —
adds an on-chip combine of M x N partials; DRAM-staged partials rejected (+2 M N 2 B).
