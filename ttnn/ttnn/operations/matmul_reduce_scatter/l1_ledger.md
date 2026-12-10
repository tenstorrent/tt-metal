# L1 ledger: matmul_reduce_scatter

The schema and audits are in `.claude/references/l1-footprint-discipline.md`. Block axes come from `op_design.md`'s Blocking Model:
**group** (G chips), **owner** (G blocks), **half** (2), **chunk** (C), **M** (core_m), **N** (core_n), **K** (kb / Kt), **send** (pkt_tiles), **links** (L).
Tile bytes: `tA` = A tile (2048 bf16 / 1088 bf8b, Refinement 1), `tW` = W tile (2048 bf16 / 1088 bf8b / 576 bf4b, Refinement 1); both from `ttnn.tile_size(dtype)`, so `fits_l1` / residency / kb re-derive on the smaller tiles, bf16 = 2048, fp32 = 4096.
DEST is always fp32 in the matmul kernel, because the cross-chip adds run in it.

## Matmul cores (the 10 × 10 rectangle; the per-core worst case over its items)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_act_window | CALL: `nA_slabs · core_m · Kt`, where nA_slabs = 1 if the chunks cut cols, else C (−1 only). STEP: `core_m · Kt`. STREAM: `D_stream · core_m · kb`. | CALL/STEP: the whole capacity (resident). STREAM: 2 windows. | {group: streams, owner: streams (CALL: spans, invariant for −1), half: streams (fixed per core), chunk: spans (CALL with row-cut chunks) / streams, M: spans → core_m, N: streams, K: spans → Kt (CALL/STEP) / streams → kb (STREAM), send: streams, links: streams} | A dtype (Float16_b / Bfp8_b) | reader (both scatter dims; see Implementation deviations) | compute | call (CALL) / step (STEP) / K-block (STREAM) | none: it is live for the whole call alongside cb_weight_window (both matmul inputs) |
| cb_weight_window | CALL (−2): `nW_slabs · core_n · Kt`. STEP (−1, row-cut chunks): `core_n · Kt`. STREAM: `D_stream · kb · core_n`. | as above | {group: streams, owner: streams (CALL −2: spans), half: streams, chunk: spans (CALL with col-cut chunks) / streams, M: streams, N: spans → core_n, K: spans → Kt / streams → kb, send: streams, links: streams} | W dtype (Float16_b / Bfp8_b / Bfp4_b) | reader (both scatter dims; see Implementation deviations) | compute | call / step / K-block | none: concurrent with cb_act_window |
| cb_partial_spill | `spill_pages` if `Kt/kb > 1`, else 0 (the helper uses cb_finished as the format placeholder, `matmul_block_helpers.hpp:300-306`). `spill_pages` = `P_fin` rounded up to a multiple of the lcm of every output-subblock size any core packs (host `Plan.spill_pages`; 6 → 12 when 3- and 4-tile subblocks coexist), because the helper spills one subblock per push and a push must not straddle the FIFO end | `tiles` of the current piece (≤ `P_fin`); the compute realigns the empty FIFO to its base before each piece | {group, owner, half, chunk: streams; M: spans → core_m; N: spans → core_n; K: streams (accumulated); send, links: streams} | Float32 (fp32 DEST: the K-accumulation must not round between K-blocks) | compute | compute | one piece's K-loop | cb_finished: different format (fp32 vs bf16) and concurrent (piece i spill while piece i−1 waits for its port) |
| cb_finished | `D_fin · P_fin` (sharded-scratch backed) | `2 · P_fin` (piece i in the port, piece i+1 packing) | {group, owner, half, chunk: streams (one slot per item); M: spans → core_m; N: spans → core_n; K: streams; send: streams; links: streams} | Float16_b (it is the wire / output format, required bf16, not a DEST-width page) | compute | writer | from pack until the port's `consumed` (send) or the DRAM write (final) | cb_landing_*: concurrent (the arrival for item i+1 lands while item i is handed off). A different producer kernel too. |
| cb_landing_fwd | `D_land · P_land` (sharded-scratch backed). Ring half 1: 1 page (unused direction). | `min(D_land, arrivals in flight) · P_land`. Phase 0 D_land = arrivals per call, the coarse default (no credit round trips). | {group: spans → (G−1) arrivals when D_land = all; owner: spans (one slot per arriving owner piece); half: streams; chunk: spans (C slots per step); M: spans → core_m; N: spans → core_n; K: streams; send: streams; links: streams} | Float16_b (the wire format; fabric payload) | writer (credit push) | compute | from landing until finish_piece | cb_landing_bwd: in Line, both directions can be live at the owner (two arrivals for one finish). In Ring a core uses only one, and the other is 1 page. |
| cb_landing_bwd | same as fwd (Line). Ring: **aliases cb_landing_fwd's region** of the slot scratch (same offset, same size): a Ring core receives one direction only, so the two CBs never both hold data | same | same | Float16_b | writer | compute | same | see cb_landing_fwd |
| cb_zero | 1 | 1 | {all axes: streams (constant)} | Float16_b | writer (fills once) | compute | call | constant tile. It cannot alias a live data CB. |

## Port cores (strip, 2·L)

| CB | Capacity (pages) | Live set | Axis accounting | Page format | Producer | Consumer | Lifetime | Shares with / why not |
|----|------------------|----------|-----------------|-------------|----------|----------|----------|-----------------------|
| cb_port_stage | `D_stage` pages of `pkt_tiles · 2048` B | `D_stage` packets (reader ahead of the fabric slot) | {group: streams, owner: streams, half: streams, chunk: streams, M: streams, N: streams, K: streams, send: spans → pkt_tiles, links: streams (one port per link)} | Float16_b (payload, never through DEST) | port_reader | port_sender | packet | only CB on the core. Packet headers live in the fabric's `PacketHeaderPool` (`STAGE_BATCH` + 1). Refinement 3: the reader keeps `PORT_READ_DEPTH` pages in flight and the sender holds ≤ `STAGE_BATCH`; `PORT_READ_DEPTH + STAGE_BATCH ≤ D_stage` (default 4 + 4 = 8, size unchanged). |

## Symbol table

| Symbol | Bound | Predicate establishing it |
|--------|-------|---------------------------|
| core_m, core_n | `core_m·core_n ≤ P_cap` | `C_L1` raises C (and C_short) until `fits_l1` holds |
| P_fin = P_land | `max over items of core_m·core_n ≤ P_cap` | same |
| Kt (resident) | only inside CALL/STEP capacity | `fits_l1(inv=CALL/var=STEP)`. Otherwise STREAM, which uses kb only. |
| kb | `1 ≤ kb ≤ Kt`, a divisor of Kt | largest with `fits_l1` |
| C | `1 ≤ C ≤ 4` from the rule; larger only from `C_L1` | `2C ≤ long side` |
| D_stream | 2 | constant knob |
| D_fin | 2 | constant knob |
| D_land | `≤ (G−1)·C` (Ring) / `≤ 2(G−1)·C` (Line) | `min(arrivals per call, floor(L1 left / (P_land·2048)))`. If it is below the arrivals, `CREDITS = 1`. |
| D_stage | 8 | constant knob |
| pkt_tiles | `≤ max_payload // 2048` (7 production, 2 default) | `ttnn.get_tt_fabric_max_payload_size_bytes()` |
| budget | `min(l1_bank − 64 KiB, program L1 available) − output-in-L1` | host query |

## Total per-core footprint (matmul core)

```
L1_mm = cb_act_window(mode) · tA + cb_weight_window(mode) · tW
      + [Kt/kb > 1] · spill_pages · 4096           (spill_pages = P_fin rounded up to lcm(subblock sizes))
      + D_fin · P_fin · 2048
      + n_land_dirs · D_land · P_land · 2048        (n_land_dirs = 1 Ring, 2 Line)
      + 2048                                        (zero tile)
```

- Scales with **core_m, core_n** (the block-size knob, via C and the orientation): every term.
- Scales with **Kt** only in the resident terms. Those are predicate-guarded, with the STREAM fallback bounded by kb.
- Scales with **G·C** only through D_land, which is clamped by the budget (credits then flow).
- Nothing scales with M, N or K unconditionally. Arbitrarily large shapes raise C / C_short (per-core tiles) and fall back to STREAM (Kt).

Port core: `L1_port = D_stage · pkt_tiles · 2048` (8 × 7 × 2048 = 112 KiB) + the persistent mailbox (`max_served · 16` B, ≤ 1.6 KiB; inside the 64 KiB headroom).

### Worked numbers (Phase 0 plan, BH p150, budget ≈ 1.33 MB)

| Case | C, orientation, core_m × core_n | Residency | kb | Footprint |
|------|---------------------------------|-----------|----|-----------|
| perf-focus 640×2048×7168 (bf16 A, bf8b W) | 2, M_ON_X, 2 × 3 (P = 6) | A CALL 2·64·2048 = 256 KiB | 64 (= Kt): W 2·64·3·1088 = 408 KiB, no spill | + fin 24 KiB + landing (3·2 = 6 slots)·6·2 KiB = 72 KiB → **≈ 762 KiB** |
| deepseek_v3_o_proj 640×4096×7168 (bf16 A in Phase 0) | 2, M_ON_X, 2 × 3 | A CALL 512 KiB | 64: W 408 KiB, spill 24 KiB | + 24 + 72 → **≈ 1.04 MiB** |
| kimi_k3_dense_ffn_down 640×8448×7168 | 2, M_ON_X, 2 × 3 | A CALL 2·264·2048 = 1.03 MiB | 12: W 2·12·3·1088 = 77 KiB, spill 24 KiB | + 24 + 72 → **≈ 1.23 MiB** |
| kimi_k3_dense_ffn_down_packed4 2560×8448×7168 | 1 (row-cut), 4 × 12 (P = 48) | A STREAM, W STREAM | 8: A 2·4·8·2 KiB = 128 KiB, W 2·8·12·1088 = 204 KiB, spill 192 KiB | + fin 192 KiB + landing 3·48·2 KiB = 288 KiB → **≈ 1.0 MiB** |
| mimo_v26_flash_mlp_down 640×4096×4096 −2 | 1, M_ON_Y, 1 × 7 | W CALL 7·128·1088 = 952 KiB | A STREAM, kb 16: 2·16·2 KiB = 64 KiB, spill 28 KiB | + 28 + 3·7·2 KiB = 42 KiB → **≈ 1.09 MiB** |

## Data-movement budget (per chip, per call)

| Tensor | DRAM crossings | Why that many | Cross-core traffic added |
|--------|----------------|---------------|--------------------------|
| A (−1) | 1× when the halves cut rows, 2× when they cut cols (each half's A-line senders read all rows). STREAM: once per piece of its rows (up to G× per half). | CALL residency in each half's A-lines (owner-invariant) | Multicast along A-lines (5 or 10 receivers). Resident reuse is credit-only (0 bytes). |
| W (−1) | 1× (each piece reads its own columns once). Row-cut chunks without STEP: C×. | Owner-varying: every piece needs different columns. Read exactly once. | Multicast along W-lines |
| A (−2) | 1× with STEP (one fill per step, reused by the C chunks) or C = 1. STREAM with C > 1: C×. | STEP residency | multicast |
| W (−2) | 1× (CALL). STREAM: G×. | CALL residency (owner-invariant) | multicast |
| partials (bf16) | 0 (never in DRAM: the "no whole partial in DRAM" rule) | They go straight from cb_finished into the fabric | Port pull: every relay/start piece's tiles cross the NoC once (matmul core → port), and once more on the receiving chip (fabric → landing core). Link: (G−1)/G of the chip's block-pair per direction. |
| out | 1× (2·C final pieces) | The owner writes its block once | — |

Totals for the perf-focus case: DRAM A 2 × 2.62 MB + W 15.6 MB + out 2.29 MB ≈ **23.1 MB**. Fabric per chip: 2 directions × 3 hops' share = 6.9 MB sent per chip, 3.4 MB per direction (on 2 links). NoC port pulls ≈ 6.9 MB.

> Cheapest-traffic split considered: the chosen split, pieces × 2D multicast per half with the ring chain. It is minimal on links (G−1 hops per half-block, the reduce-scatter minimum) and on W (1×). The one surplus is the 2× read of A when the halves cut columns (+2.6 MB, perf-focus), against one A read multicast to both halves. Implemented: the chosen split, with the A-to-both-halves multicast left as a perf lamp (it needs a cross-half multicast group spanning both rectangles; the per-half groups stay valid beneath it). R-stream (bounded-L1 fallback) is the only regime that moves more than the minimum, and it is selected only when residency does not fit.

Split search and DM sweep: see `op_design.md` → Bounds (`op_model.py`, `estimate.py sweep` id `aa6d82d8` in `dm_estimates.json`).

## Implementation deviations (ttnn-implementer)

- **Both operand multicast families on the reader (NCRISC, NoC0).** The design put the resident operand's multicast
  on the writer. The writer runs a non-blocking polling loop (landing, hand-off, pop). A blocking multicast
  handshake inside it could stall a landing that a neighbour chip is waiting on, so both window producers moved to
  the reader. CB inventory and sizes are unchanged; only the producer column changed (above).
- **No landing credits.** `D_land` = every arrival of the call per direction (`(G−1)·C` worst chip), which is the
  design's coarse default. The credit path for a `D_land` below that is not built: if the footprint with full
  landing does not fit for any C, `make_plan` raises `ValueError`. This is recorded rather than hidden.
- **Scratch lifetime (revised by the verifier).** The implementer cached one slot scratch per mesh and replaced it
  (deallocate + allocate) when a plan needed another size. Deallocating a pre-existing buffer inside a call drove the
  graded L1 capture negative (330 golden cells failed `L1ProfilingError: peak_total=2^64 − …`) and is a trace hazard
  (a replay of call site A writes slots B re-allocated). Now: the **slot scratch** (cb_finished + cb_landing_*) is a
  per-call intermediate (`_slots`, allocated in the call like the output, freed when the call returns; the mesh
  allocator gives it the same address on every chip), and the **port mailboxes** are a persistent per-(mesh, grid,
  L) buffer (`_mailbox`; size independent of the plan, zeroed once, re-armed in-kernel). The output is allocated
  before `make_plan`, so an L1 output sits below the budget. Budget = `lowest occupied L1 − allocator base − 64 KiB`.
- **Writer exit condition.** The writer polls until every item is popped **and** every expected arrival has
  landed. The compute's landing waits run on UNPACK while its cb_finished pads are pushed by PACK, so an empty
  item's slot can be handed off before its arrival lands.
- **DRAM read barrier per window** (not every `batch` tiles) in the line senders.
