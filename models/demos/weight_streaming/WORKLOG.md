# weight_streaming work log

The key changes to the weight-streaming MoE layer since it left `models/demos/ws_expert/` (whose `WORKLOG.md` holds the
earlier stages and dead ends), newest last. Each entry: what changed, why, and what it measured. Append new work here.

Unless noted: Blackhole, 640 routed experts, T 31250 tokens a chip (M ~586 an expert), bfp4 weights, stream device ms
(median over the measured layers; on the QuietBox the max over chips 0 / 3). "QB" = the QuietBox 1 x 4 ring, G 4
one-way lanes, test_layer_qb; "one chip" = test_layer_chip (chip_stream, no fabric). Compare layouts only in the
same session and the same NoC layout.

## 2026-12-01 - the package (4eec363a764)

The live Galaxy configuration of ws_expert (head, K-split stream, fold; traced and eager) cleaned up into config /
schedule / weights / head / stream / fold / layer, dead experiment paths removed. Checked against ws_expert on the QB
(one chip, ring G 4 one-way, ring G 2 bidirectional): identical CT / RT args, CBs, semaphores, kernel images, output
hashes; Galaxy 8 x 4 slot tables identical on the host.

## 2026-12-07 - the 5 x 5 lane as the stream (273f488df64)

- The stream became ws_expert's 5 x 5 K-split lane (hub multicast, row-major result rows, muxes on NOC0, lane
  placement), replacing the 20-core K split. Checked in two steps (restructure: every binary and argument identical;
  cleanup: outputs bit-identical). QB one-way 29.58 -> 29.5-29.6 ms, bidirectional 45.83 -> 44.0-44.3.
- Fast test inputs: routed weights built on the device from per-chip pools of format-exact random tiles; the reference
  rebuilds only the experts it needs; checks read back sampled windows. test_layer_qb checked ~25 s (was ~470 s).

## 2026-12-08 - mux V2, DRAM placement, read bounds, bfp8 (e289ee68d30)

- Fabric mux V2 for the stream's muxes. Weight delivery alone on the QB (400G): V1 20.1 ms (24.8 GB/s a link
  direction; ~185 cycles a packet on one RISC capped a mux) -> V2 16.2 ms (30.7 GB/s).
- `LayerConfig.side_rows`: result rows on the DRAM banks of the chip half the expert's group runs on, so posted row
  writes stop crossing the chip: QB 200G 29.4 -> 28.0 ms. (Off by default; with full K, 2026-12-10, it made no
  difference.)
- Bounded DRAM reads, `StreamConfig.x_reads` 3 / `own_reads` 2 (`ring_stream` defaults; unbounded in-flight reads
  collapse BH DRAM throughput): one-way 28.0 -> 26.1 ms per the commit (README: 26.7), bidirectional 45.7 -> 43.8.
- bfp8 routed weights (`config.bfp8_stream`: 10-tile packets, 2 slots, one-way lanes only, HiFi2 by default).
- Finding that shaped what came next: the QB stream was not compute bound (same time with every matmul compiled
  out); it was its DRAM traffic (6.43 GB a chip: x 2.88, result rows 2.88, own weights 0.66) on NOC1.

## 2026-12-09 - NoC swap, the BH-85 fix, the head exchange (6ab0607d84e)

- `WS_NOCSWAP=1`: every DRAM read on the BRISC (NOC0), the hub (core 24) multicasts h on NOC1 from its NCRISC.
  One chip 34.06 -> 24.48 ms. This is the K-split baseline everything below is compared with; the default layout
  (~34 ms) is not.
- `WS_MCLINK=1`, the BH-85 fix: a path-reserving multicast tree must not start while another tree through the same
  routers is in flight. The hub's row goes as one linked chain (data linked, flag closes it), started only after the
  previous chain's acks. Unlinked back-to-back trees hung the 4-chip soak (layers 1310 / 388 / 265); with the fix
  4000 layers clean, no perf cost (QB 27.69, one chip 24.50).
- Head: the routing exchange balanced by position in the concatenated padded lists: all-12-hot head 10.39 -> 3.47 ms,
  outputs bit-identical.
- Single-chip stream mode (`chip_stream`, STREAM_NOFAB) and hang capture (`WS_DBG` + tools/ws_hang_dump.py).

## 2026-12-10 - BH-85 confirmed, full K (uncommitted)

### The multicast rule, confirmed

- The wedge repro (ws_expert test_mcast_wedge, MW_MC_LINK) with the fix ran clean for 180 s in every variant
  (c3, d2, m1_A, everything at once) where the unfixed d2 hung in ~10 s. Linking is the part that matters.
- But many multicasters into one rectangle are not safe even with the fix: the old full-K lane (~10 senders a NoC a
  group) ran 23.73 ms on one chip and then hung after ~1700 launches in its soak. Rule kept since: one multicaster a
  NoC a group, its tree inside the rectangle from that NoC's start corner (NOC0: core 0, top left; NOC1: core 24,
  bottom right).

### Full K in weight_streaming (`GroupConfig.fk`, `WS_FK=1`; kernels fk_writer / fk_reader / fk_compute)

The only difference from the K split is the gate/up layout: an owner (rows 0-3, 20 a group) computes one gate/up pair
over the whole K (120 x tiles in 5 blocks of 24, accumulated in DEST) and does SwiGLU on the packer, so there are no
partials to exchange and fold. Each x row (130 KB bfp8) must reach all 20 owners, through hubs, one multicaster a NoC.

One chip, swap layout, vs the K split's 24.03-24.09 ms in the same session:

| step | stream | why |
|---|---|---|
| v1: every tilizer multicasts its own x blocks | 44 ms (default layout) | many senders serialize on the wrap paths, and are BH-85-unsafe |
| one hub (core 0) for x and h, default layout | ~34 | owners wait 10-20 ms on x; same as the K split's 34.06 in that layout |
| one hub (core 24), swap layout | 23.15 | DRAM reads on NOC0, the hub's multicasts on NOC1 from its start corner |
| two hubs: h at core 0 (BRISC, NOC0), x at core 24 (NCRISC, NOC1) | 22.54 | the two multicast streams on separate RISCs / NoCs |
| the x hub without downs (row 4's 60 down columns on cores 20-23, 15 each) | 21.87 | the hub's TRISCs and NCRISC free for x |
| non-blocking tilize | 21.8 | see below |
| `fk_x_reads` 2, `fk_x_rows_top` 3 | **21.54-21.55** | see below |

- Consumption counters are atomics (`noc_semaphore_inc` into a per-slot counter at the hub, threshold count x uses);
  only data-ready flags are plain writes, from the same command buffer right after their payload.
- Non-blocking tilize: the unpacker peeks CB 7 (gather landed) and CB 8 (room) and tells math and pack the block count
  through the TRISC mailboxes, so a core blocks only on the block of the row it is about to compute; a late gather no
  longer stalls its gate/up.
- Reads in flight per rectangle: the stream moves 8.4 GB of DRAM a layer on one chip (x 2.88, weights 2.65, rows
  2.88; ~390 GB/s, ~76% of peak), so it is DRAM-bound. The top rectangles ran 21.6 ms and the bottom 19.0 at an even
  split, following the rectangle, not the experts (swapping the origins swapped it). Rows 0-2 of the top rectangles
  get 3 x reads in flight, everything else 2, and all four land within 20.5-21.4.
- 3000-layer soak clean on one chip.

### Full K on the QB: what one chip did not show

First QB run: FK 30.0 ms vs the K split 27.0, 11% slower. With almost no tokens (WS_T 640) both take ~22.5 ms: the
weights over the fabric (~22 GB/s a link direction) are QB's floor. At 2x tokens FK was already 10% ahead (38.05 vs
42.23); at 0.5x it was 2.2 ms behind (26.18 vs 23.96). So FK was slowing the weight stream itself.

- Cause, found by knocking out one traffic class at a time (timing only, 0.5x tokens): the x funnel. Without the
  tilizers' 26 KB block writes into hub core 24: 26.08 -> 23.91; x reads, own weight reads, row writes, the x
  multicast: within +-0.5. The muxes forward to their router on NOC0 (east along the mux row, then south down the
  ethernet core's column, wrapping through the chip; forwarder on NOC1 instead: 36-37 ms for both layouts). On chip 0
  one lane's path runs down NoC column 6, the left groups' hub column, where all 20 funnel flows went south into
  core 24.

| step (QB) | stream | why |
|---|---|---|
| FK as on one chip | 28.4-30.0 | funnel on the mux paths |
| `fk_t4`: row 4 tilizes, core (c, 4) block c of every row (8 reads in flight); owners gather nothing | 24.45-24.70 | funnel only east along row 4, no mux row there; owners only compute |
| row 4's CB 7 / 8 in its unused x ring, the hub's in its unused weight ring | (enables the next) | 202 KB of static CBs freed (`cb_descriptor_from_sharded_tensor` address_offset + a format override) |
| x ring 3, CB 8 8 rows, tilize look-ahead 8, `nbuf` 3 mux buffers a channel | **23.83-24.14** | more slack between the weight stream and compute |

- Same session K split: 26.95-27.03 (old default), 26.70-26.93 with `nbuf` 3 (now `ring_stream`'s default for both):
  FK is 10.3% faster than the K split at its new default, ~11% than its old. PCC 0.99988 on chips 0 / 3; 1500-layer QB
  soak clean (23.83 at the end).
- `ring_stream` defaults: `fk_t4`, `fk_x_ring` 3, `fk_xst` 8, `fk_tl` 8, `nbuf` 3. One chip keeps the 25-core tilize
  (`fk_t4` there: 23.66 vs 21.54 - DRAM-bound, 5 gatherers a group are slower).
- Kept because it costs nothing: row 4 tilizes while its downs wait for an h row (mailbox peek of CB 2).

### Dead ends (2026-12-10)

- Another DRAM port per bank (each bank has 3 NoC endpoints): on firmware 19.15 only the firmware's port per NoC
  (`dram_bank_to_noc_xy`) returns the bank's data; the others, translated or physical, read garbage. An apparent
  16-18 ms one-chip "win" was wrong data, caught by the PCC check.
- Bank-affine weights (each core's chunks on one bank of its chip half): 25.1 vs 21.8 ms on one chip. A group's burst
  on 4 banks costs more than shorter paths save.
- QB: 5 weight slots (worse, 30.5), gate/up packets first on the owner chip, own reads first / 3-4 in flight, a 3-row
  h ring (h waits instead), other mux rows (only rows 1 / 6 or 1 / 7 are good: 24.6 vs 29.6-33.7), 4 mux buffers
  (do not fit the mux core).
- One chip: tilize look-ahead, CB 7 / 8 depths, result-row ring, weight reads in flight, x ring depth, gather first in
  the BRISC loop, split reads at 2 KB: all within noise.

### Process lessons (2026-12-10)

- Always state the NoC layout and run the reference in the same layout and session (the 24.5 ms K-split number is
  `WS_NOCSWAP=1`; the default is ~34).
- One-chip wins need checking on the QB early: the bottleneck there is the fabric floor and anything that slows it.
- After single-chip hang resets, run `tt-smi -r` before a QB run (the fabric otherwise fails at mesh placement with a
  SAT / PGD error).
- 640-expert ws_lane runs take ~40 GB of host RAM each: never run several in parallel.
- Knock out one traffic class at a time (timing only) to find a bottleneck; then confirm with the PCC check before
  trusting any speedup.

## 2026-12-10 - the Galaxy: swap, mclink, full K (6ab0607d84e + ac97ce217a1 on the Galaxy line, uncommitted)

Both QB commits were applied onto the Galaxy line (tt-metal-wsport f9626838: matmul_block_k, STREAM_OVERLAP, test_layer_galaxy_sweep, EP-4 combine).

**Merge.** ac97ce21 conflicted in four files:
- stream_compute.cpp: took the QB's schedule-planned overlap (order bit 24, schedule.overlap_plan, on unless WS_XOVL=0). STREAM_OVERLAP / WS_OVERLAP now changes nothing in the compute.
- layer.py and stream.py: both sides kept.
- test_layer.py: `_weights` takes WS_SC and keeps WS_MM / WS_OVERLAP / WS_SWEEP.

**Setup.** Galaxy c02u08 (8 x 4 torus, 130 W, AICLK 1350), uniform routing, test_layer_galaxy_sweep (WS_SIDE=1, eager, 2 warm-up + 3 measured layers). Times are device ms: max over chips 0 / 31, median. Scripts jobs/cmds/ws_swap1.sh (run jobs/run/devbox/20261209-182701-ws_swap1) and ws_fk1.sh (20261210-085446-ws_fk1).

`fk4` is full K with ring_stream's full-K settings through WS_SC: `{"fk_t4":true,"fk_x_ring":3,"fk_xst":8,"fk_tl":8,"nbuf":3}`. torus_stream does not set them.

| tokens | 12-09 baseline (6cd143d5) | K split, swap + mclink (12-09) | K split, swap + mclink, QB overlap | full K, torus defaults | full K, fk4 |
|---|---|---|---|---|---|
| 302K | 24.1 (stream 20.0) | 24.2 (20.04) | 21.5 (17.37) | 23.7 (19.55) | 21.0 (16.87) |
| 588K | 27.6 (20.1) | 27.9 (20.48) | - | 28.1 (20.74) | 25.7 (18.28) |
| 874K | 35.3 (24.5) | 33.2 (22.39) | - | 33.2 (22.49) | 31.3 (20.61) |
| 1M | 39.9 (27.6) | 36.9 (24.64) | 36.4 (24.21) | 35.6 (23.44) | 34.8 (22.61) |

- **Swap.** At 1M: base 27.55 -> swap 24.30 -> swap + mclink 24.64, so mclink costs ~0.3 ms there, maybe noise. No change at 302K, where the stream is weight delivery.
- **Balanced head exchange.** Under uniform routing it does not show: head 2.85 ms at 1M either way. Its gain is for hot-expert routing; not run on the Galaxy yet.
- **The K split at 302K, 20.04 -> 17.37 with the QB tree.** This is most likely the planned overlap, not isolated yet (a WS_XOVL=0 arm).
- **Full K** needs ring_stream's settings on the Galaxy as well. Without them it is behind the K split at 302K.
- **Checks.** Outputs were checked at 302K only (y and routed rows PCC 0.99988 on chips 0 / 31, head exact); the other lengths are timing only.
- **Open.** fk4's settings as torus_stream's FK default, a checked 1M run, the WS_XOVL=0 arm, and the all-hot head on the Galaxy.

### bfp8 weights: first look (2026-12-10, host only)

Schedule model run on the host: jobs/run/bfp8_sched.py, output bfp8_sched.out. bfp8 = 1088 B a tile vs bfp4 576 (1.89x), CHT 10, sched_c doubled for HiFi2.

**A weight slot holds the largest slice:**
- K split: 320 tiles (row 4). 340 KB in bfp8, so 2 / 3 / 4 slots are 680 / 1020 / 1360 KB. The bfp4 default's 4 slots are 720 KB.
- Full K: 300 tiles (owners). 319 KB in bfp8, so 2 / 3 slots are 638 / 956 KB. The bfp4 default's 4 slots are 675 KB.

**Which slot specs the schedule model completes:**

| lanes | spec | model |
|---|---|---|
| WS Galaxy bidirectional (N 32, E 160) | bfp4 default d0,d1,d0d1,any | OK, 1288 steps |
| WS Galaxy bidirectional | bfp8 with 2 slots: d0,d1 / d0,any / any,any / d0d1,any | all stuck |
| WS Galaxy bidirectional | bfp8 d0,d1,any (3 slots) | OK, 5884 steps; keep 1: 4160 |
| WS Galaxy one-way | bfp8 d0,any | OK, 4991 steps |
| EP-4 column rings one-way (N 8, E 40) | bfp8 d0,any | OK, 1151 steps (bfp4 default 568) |

Notes:
- The bidirectional 2-slot hang is in the schedule itself: the lane model finds no order.
- One-way lanes for G 4 on the torus use half the link directions that bidirectional ones do.
- EP-4 is one-way on its Y rings already, so bfp8 there needs only bfp8_stream's 2 slots.
## 2026-12-10 - matmul_block_k with the row MOP (uncommitted)

`fk_compute.cpp`'s matmuls are now `matmul_block_k<true>` (Blackhole row MOP, #65115): gate/up one call per 24-step K
block, downs one call per 3-column block over the 20 h tiles (`FK_ROWMOP`, default 1; `WS_FK_ROWMOP=0` the per-K
`matmul_block` loop). Bit-identical by construction.

- Microbench (ws_expert `test_mm_bench_k`, one core, resident, fp32 DEST, LoFi, bfp8 x / bfp4 w; cycles a tile
  product, peak 16):

  | shape | per-K matmul_block | matmul_block_k | + row MOP |
  |---|---|---|---|
  | owner gate/up 1 x 2, K 120 in 5 x 24, + SwiGLU | 18.14 | 18.14 | 17.36 (92.2%) |
  | same, one call of 120 | 18.14 | 18.14 | 17.50 |
  | owner down 1 x 3, K 20 | 17.53 | 17.55 | 16.66 (96.0%) |
  | row-4 down 1 x 3 x 5 blocks, K 20 | 17.55 | 17.54 | 16.31 (98.1%) |

  matmul_block_k alone changes nothing; the row MOP is the gain (4-7%).
- In the op: one chip 21.55-21.57 -> 21.59-21.60 (DRAM-bound, no change); QB 24.08-24.09 -> 23.99-24.04 (~0.1 ms,
  noise level). The stream is not limited by matmul rate. Kept on: free, and it gives the cores slack. The K split's
  stream_compute.cpp still uses the per-K loop.

## 2026-12-10 - the QB at 400G

The QB's links had been pinned to 200G since 2026-12-07 (`bh-mod eth_speed_override=200`); every QB number above is
200G. Set to 400 on all 4 chips (`tt-smi -r`, every ring link trained 400). The Galaxy runs 200G links but carries
~0.65x the QB's weight traffic per link direction, so 400G is the closer QB proxy. Same session, M 586:

| | weight-only floor (WS_T 640) | full K | K split |
|---|---|---|---|
| 200G | 22.6 ms | 23.8-24.1 | 26.7-27.0 |
| 400G | 16.9 | **22.3-22.4** | 25.9-26.1 |

- Full K is 14% faster than the K split at 400G (PCC 0.99988); without the row-4 tilizers (`fk_t4` off) 28.4.
- No longer link-bound (5.5 ms above the floor). Chip 0's groups 20.0 / 20.9 / 21.8 / 21.0 ms. Owners: compute
  11.9 ms, waits x 3.9, h 2.9, gate/up weights 1.4 (3.2 at 200G). Row 4: compute 14.3 (downs 11.7 + tilize 2.6),
  h wait 6.5. NCRISCs ~47% busy (owners: result-row writes 6.6 ms; hub: x multicast 9.1).
- Layer: head 3.57, stream 22.3, fold 9.63 ms.

### Balancing at 400G

- Per chip and rectangle (WS_STAMPS_DUMP now also saves every chip's stamps, `.all`): every lane does the same compute
  (owner gate/up 9.6-9.7 ms), but the lanes' groups end 20.0-22.4 ms apart. With lane placement, lane 1 is slowest on
  every chip (21.9-22.4) and the top-left rectangle (lane 0) fastest (~20.0-20.3). With placement off (identity):
  22.5 ms overall and lane 3 is slowest (21.96) instead. place_lanes still models the muxes on NOC1; under it lane 1's mux
  sits on the far side of its ethernet core (NOC0 east 12-14 hops across the chip), but the identity layout, which
  shortens that, is no faster. The lane spread is path-dependent, and not explained by east-hop counts alone.
- `fk_t4_reads` (row 4's gather reads in flight) at 400G: 3 26.5, 4 23.8, 5 22.4, **6 22.1-22.3**, 8 22.2-22.5, 12
  22.5, 16 22.6. ring_stream default now 6; `fk_t4_reads` takes an int or one per rectangle.
- Knockouts at 400G (WS_FK_KO, scratch, timing only): x gather from local L1 22.15 -> 21.70, x multicast payload
  21.51, h multicast payload 21.80, both multicasts 20.97. No one stage dominates; even the fastest group's owners wait
  ~6 ms on x, so the in-group x pipeline is the limit everywhere, and the lanes add 1-2 ms of path-dependent spread on
  top.

### The hubs' multicasts at 400G

- The BH-85 gate's ack wait (each chain waits for the previous chain's acknowledgements) costs nothing: linked chains
  without the wait (a measurement only, not safe to ship) 22.17 / 22.22 vs 22.12 / 22.22 ms.
- Result-row writes (NOC1, the x multicast's NoC) knocked out: 22.15 -> 21.97; with the x multicast payload also out
  21.29. Contention from the row writes is small.
- The x row's data posted, only the closing flag acknowledged (one linked chain, so the flag's acks prove the chain
  landed; ~95% fewer ack packets back into the hub): 22.13 / 22.31 vs 22.39 / 22.23, PCC 0.99988. No gain; reverted.
- So the multicasts cost their data path: the x hub pushes a 130 KB row in ~3 us (~43 GB/s), about the owners' ~3.3 us
  of compute a row; the x row rate is near saturated. Left: split the x row between two multicasters (A1 on NOC0 for
  some K blocks, funnelled there on NOC1 by row 4; E5 on NOC1 for the rest), bounded by the x payload knockout's
  0.64 ms.

### The shared expert alone, and the launch skew in every QB span

- ws_expert `test_ws_shared_chip` (T 31250, bfp4 LoFi, 92 cores = 2 clusters x 46 + a hub each; Stage 12's 4.97 ms /
  84% was a Galaxy chip, fast dispatch). On QB chip 2 the column layout needs the 12 x 10 grid (fast dispatch leaves
  11 x 10: only one 5-column block is NoC contiguous), so slow dispatch:

  | layout | reported span | launch skew (start spread) | from the last core's start | % of the 92 cores |
  |---|---|---|---|---|
  | columns, slow dispatch | 5.54 ms | 0.69 ms | **4.84 ms** | **86%** |
  | row bands (the fold's), slow dispatch | 6.89 | 0.69 | 6.19 | 67% |
  | row bands, fast dispatch | 6.34-6.37 | 0.14 | 6.20-6.23 | 67% |

  The column layout reproduces Stage 12 (4.97 ms, 84%). The difference was measurement: the start barrier added with
  the fold (Stage 16) holds every core until the last one launched, so the span (earliest start to latest end) carries
  the slow-dispatch launch skew. The row bands cost the fold's shared expert ~1.35 ms against the columns: each band
  spans two NoC sub-rectangles, so the hub multicasts every block twice.
- Correction: the DRAM column is no multicast limit. A NoC multicast over a rectangle that contains the DRAM / L2CPU
  columns reaches only its Tensix cores (dispatch and the 2D matmul multicast over such bounding boxes), so the
  "NoC contiguous" rule (`noc_rects`) was ours. `WSS_GAPMC=1` (one bounding-box multicast a cluster), fast dispatch
  11 x 10, QB chip 2:

  | layout | device ms | % of the 92 cores | pcc |
  |---|---|---|---|
  | columns (cluster 1 straddles the DRAM column) | 4.97 | 84% | 0.999883 |
  | row bands (the fold's) | 4.99 | 84% (was 6.34, 66%) | 0.999883 |

  The row bands' 1.35 ms was the two multicasts a block, nothing else.
- bfp8 vs bf16 h (shared expert, T 31250, bfp4 LoFi weights, random data, 2048 sampled tokens, WSS_GAPMC=1). The
  test's and the layer's references quantize h like the device, so their pcc cannot see it; rel = |got - r| / |r|:

  | h | rows ms | columns ms | rel vs full-precision h | rel vs nothing quantized | pcc vs nothing quantized |
  |---|---|---|---|---|---|
  | bfp8 | 4.99 | 4.97 | 1.67e-2 | 0.2052 | 0.979368 |
  | bf16 | 5.48 | 6.43 | 1.12e-2 | 0.2042 | 0.979416 |

  bfp8 h adds ~1.2e-2 rel (host: 1.05e-2), in quadrature with the bfp4 weights' 0.204: lost in it. bf16 h doubles the
  hub's h multicast bytes: +10% (rows), +29% (columns).
- The h hub (`WSS_HHUB=1`, wsh_hub.cpp role 3): the h rows leave from their own multicaster, a weightless core of the
  rectangle (its smallest NoC corner) on its BRISC / NOC0; the x hub keeps the x blocks on NOC1 (one multicaster a NoC
  a rectangle). Same tests (QB chip 2, fast dispatch, WSS_GAPMC=1):

  | weights | clusters | h | one hub | h hub | rel vs nothing quantized |
  |---|---|---|---|---|---|
  | bfp4 LoFi | 2 x 46 rows | bfp8 | 4.99 ms | 4.99 | 0.205 |
  | bfp4 LoFi | 2 x 46 rows | bf16 | 5.48 | **5.00** | 0.204 |
  | bfp4 LoFi | 2 x 46 columns | bf16 | 6.43 | **4.98** | 0.204 |
  | bfp8 HiFi2 | 2 x 46 rows | bfp8 | 9.68 (86% of HiFi2) | - | 2.15e-2 |
  | bf16 HiFi2 | 1 x 92 columns | bfp8 | 12.73 | **10.93** (76%) | 1.68e-2 |
  | bfp4 LoFi | 1 x 92 columns | bfp8 | 11.83 | 9.39 | (x hub bound) |

  bf16 weights fit only unreplicated (one cluster of 92, 868 KB of weights a core; two clusters hold a copy each) and
  need HiFi2 (srcA). With bf16 h they do not fit (CBs end at 985 KB, the first L1 buffer at 756 KB). The 1 x 92 is
  ~15% imbalanced (120 down columns over 92 cores: 28 take two; everyone waits on the slowest for the h row: h_wait
  1.8 ms a core). bf16 weights buy 2.15e-2 -> 1.68e-2 over bfp8: what is left is bfp8 x and bfp8 h.
- The same skew is in every QB layer phase span (stream_span_us, fold_span_us: earliest start to latest end; the QB
  runs slow dispatch): the stream's cores start 0.75 ms apart on every chip, reported 22.1-22.3 ms vs 21.3-21.6 from the
  last start (full K, 400G). Same-harness A/Bs (full K vs the K split) are unaffected; absolute QB numbers are ~0.7 ms
  high against fast dispatch (Galaxy: ~0.14 ms).

### A feeder core for the stream (`StreamConfig.fk_feed`, kernels/fk_feed.cpp) - not a win on the QB

The shared expert's h hub carried over: per group a free core of the mux column (the group's top row: (0, 0), (0, 5),
(6, 0), (6, 5); free on QB and Galaxy) gathers / tilizes x blocks 3-4 of every row itself and multicasts them to the
owners plus the h rows to the group, both on NOC0 through one BH-85 gate; the x hub (E5) keeps blocks 0-2 on NOC1,
row 4 tilizes only blocks 0-2, A1 no longer multicasts. Its CB 7 / 8 alias the weight ring's address (allocated on
every core, used only on the group's). Correct (one chip pcc 0.99988; QB runs PASS).

| | stream ms |
|---|---|
| one chip (64 experts), row 4 tilizes (fk_t4) | 17.93-17.96 |
| one chip, feeder, 6 reads in flight | 19.99-20.00 (the feeder's gather starved: 96 KB a row) |
| one chip, feeder, 12 / 20 / 28 reads | **17.40** |
| QB 400G, base | 22.13-22.15 |
| QB 400G, feeder (12 / 8 / 6 reads) | 23.33-23.48 / 23.33 / 23.21 |
| QB 400G, feeder with only block 4 (fk_feed_xa 4) | 22.75 |
| QB 400G, feeder, its x payload cut to 64 B (WS_FEED_KO, timing only) | **21.41** |

The feeders keep up (QB: most of their time waits for owner credits). What hurts is the 52 KB a row of x moved onto
NOC0 inside the group: the muxes reach their routers on NOC0 (east along the mux row, then down the ethernet column,
through the groups - ws-mux-v2 note), and an x tree over the owners' rows crosses both. Per group the fastest group
(1, 0) got faster (20.1 -> 17.8 ms) and the others slower. Without that payload the rest of the change is worth
~0.7 ms (21.41 vs 22.13), about the x hub payload's knockout bound. Off by default.

### The fold: one multicast rectangle, bounded routed-row reads (9.62 -> 8.76 ms, QB 400G)

Profile (WS_FOLDPROF, chip 0, max / mean): shared cores end 9.3 / 8.7 ms with 4.4 / 2.9 ms of h waits, the hubs 3.55 ms
in x multicasts; end cores' compute waits on its reader 7.6 / 7.0 ms - DRAM reads 3.55 / 2.4, the shared rows' flags
2.7 / 2.3. Without the routed-row reads (WS_FABL=1, timing only) the fold is 5.82 ms (the shared expert ends at 5.55):
the 2.88 GB of routed rows are the fold's cost, ~3.4 GB of DRAM traffic in all (with x and y).

| fold (QB, 400G, stream 22.1-22.2) | ms |
|---|---|
| before | 9.62 |
| one multicast a band (fold.GAPMC; x multicasts 3.55 -> 1.8 ms) | 9.36 |
| + tokens in flight 2 / 1 / 3 (nbuf; 6 does not fit L1) | 9.01 / 9.13 / 9.16 |
| + routed-row pages in flight (FOLD_PW, nbuf 4): 2 / 4 / **6** / 8 / 12 / 16 / 24 | 9.36 / 8.80 / **8.76** / 8.82 / 9.19 / 9.44 / 9.48 |
| (probe: each end core's pages from one bank - nearest / round robin / farthest) | 9.37 / 9.19 / 10.60 |

Defaults now one rectangle and 6 pages (y / rows pcc 0.99988, PASS). The end cores now wait on reads 6.9 of 8.5 ms and
the shared expert ends with them (8.4): ~3.4 GB in ~8.1 ms past the launch skew, ~415 GB/s - the interleaved NOC0
ceiling of the DRAM notes. Bank affinity is no help here: the end cores' reads got faster (read waits 3.05 vs 6.9 ms)
but the shared rows came later (the hubs' interleaved x reads behind the concentrated banks).

### Uneven routing (`WS_ROUTE`, layer.route_bias, scratch) - expert skew is cheap, lane skew is not

Router logit biases built into W_r and x (layer.skewed_router): `lognorm:s` (per expert N(0, s), every chip),
`chip:s` (chips disagree), `hot:n:m`, `zipf:a:p`, `lane:g:m` (every expert e % G == g), `sorted:s` (heavy experts
first in every lane), summed with `+`. run_layer logs each chip's load and its lanes' rows. Top 12 of 640 sits far in
the logit tail, so small biases move the load a lot. Checked at hot:8:1.2 (top expert 10x the mean): PASS, pcc
0.99988. Full K, timing only, stream ms (max over chips 0 / 3):

| routing | max / mean expert | lanes (lane 0 first) | 400G | 200G |
|---|---|---|---|---|
| uniform (the tests') | 1.25 | 1.00 | 22.17-22.22 | 24.01-24.16 |
| lognorm 0.05 / 0.1 / 0.15 / 0.2 | 1.6 / 2.1 / 2.7 / 3.6 | within +-5% | +0.1 / +1.7 / +3.1 / +4.9% | +0.2 / +1.8 / +3.4 / +5.8% |
| lognorm 0.1 + chip 0.1 | 2.7 | within +-4% | +4.1% | +4.4% |
| sorted 0.15 | 2.9 | 1.00 | +5.7% | +5.1% |
| hot 8 experts +0.8 / +1.2 | 5.6 / 10.2 | 0.89-1.11 at +1.2 | +3.6 / +6.4% | +4.6 / **+11.2%** |
| zipf 1.0 / 1.5 | 8.0 / 15.5 | within +-9% | +2.8 / +6.4% | +2.7 / +6.1% |
| lane 0 +0.1 / +0.3 | 1.4 / 1.8 | 1.19 / 1.62 | +5.2 / **+30.1%** | +0.9 / **+17.4%** |
| lognorm 0.1 + lane 0 +0.1 | 2.0 | 1.19 | +5.0% | +5.4% |

- A chip's work is fixed (every chip computes every expert on its own tokens); a heavy expert only stalls its lane's
  pipeline. Lanes are the stream's unit: it ends with the slowest, and lane = e % G is a static choice, so popular
  experts landing on one lane is what costs. Random popularity keeps lanes within +-5% (sums over 160 experts).
  Placing experts on lanes by measured popularity (an EPLB for the stream: the schedule is built on the host) would.
- At 200G (link-bound) a hot lane is partly hidden behind the links (1.19x: +0.9%), but stalls from very heavy experts
  cost more (+11%): a stalled core idles the bottleneck link.

### The head: the owners' weights stalled the x feed (3.57 -> 2.70 ms, QB)

Knockouts (WS_HEAD_KO, scratch, timing only; WS_HEADPROF): the top-K network (`topk_local_sort` / `topk_merge` /
`topk_rebuild`, fused keys) is off the critical path (no network: 3.62); the router matmul runs at its fidelity's peak
(HiFi4 ~60 cycles a tile product, 64 peak); tilize and matmul each "cost" ~0.7 ms but not together (2.81) - a feed
stall, not work. The stall: each core's NCRISC, which pushes the x ring into the compute's CB and sends the hub the
x-progress credits, also made the owner's gate weights w = e_k / sum e_k in soft float (__addsf3 / __mulsf3 / __divsf3,
~2 us a token, ~0.55 ms a core) 4 tokens a pass; every pass held up its group's lockstep feed. Without that work 2.47.

| head (QB, WS_FK, 200G links; the head does not use them) | ms |
|---|---|
| before | 3.57 |
| 1 token a pass, soft float | 2.97 |
| integer weights (normalize_weights: block exponent, divu + one Newton step, mulhu a pick; ~1 ulp), 4 / 2 / 1 / 8 a pass | 2.77 / 2.70 / **2.69** / 2.83 |

Then moved to the SFPU (head_compute normalize_picks, after the owner's exp: per face and column half the K / 4 row
blocks summed, SFPTRANSP folds the 4 row positions, SFPARECIP + softmax_k's cubic refinement, a second SFPTRANSP
broadcasts 1 / sum; ~2 us a core): the NCRISC now only copies the weights into the w rows (its weights-and-records time
256 -> 120 us a core), tokens a pass no longer matter (4: 2.69, 1: 2.68). Default: SFPU weights, 4 tokens a pass;
checked PASS (y / rows pcc 0.99988, head exact, w pcc vs torch 0.9999997 as before). Left: the start
barrier holds every BRISC's first relay for the slow-dispatch launch skew (0.91 ms on the QB; the TRISC then waits for x
rows, 0.53 ms mean), and from the last core's start the loop is its compute TRISC's own work (matmul 0.96, keys and
network 0.22, tilize 0.18, merges 0.10 ms; 1.52 ms past the skew), then the exchange (0.27).

### DRAM read VCs (`WS_RVC`, `WS_FOLD_RVC`, kernels/read_vc.hpp, scratch) - a one-chip win only

In dedicated-NoC mode noc_async_read ignores its read_req_vc: every read went on VC 1 (the read command buffer's
NOC_CTRL from init). read_vc.hpp sets it there, as the DRAM-sharded matmul does (VC bank_id & 3), for the stream's x
gather and own weights (fk_writer) and the fold's routed rows. Reads are on NOC0, DRAM writes on NOC1 (BH-76 safe).
Checked runs PASS.

| stream (full K) | VC 1 (today) | bank & 3 | x gather only | weights only | column & 3 | round robin | west / east 0 / 2 |
|---|---|---|---|---|---|---|---|
| one chip (4 groups, DRAM-bound) | 21.55-21.60 | **21.00-21.07** | 21.14 | 22.18 | 21.95 | 21.38 | 21.40 |
| QB 200G | 24.06-24.08 | 24.10-24.14 | | | | | |
| QB 400G | 22.12-22.20 | 22.28-22.48 | 22.47 | | | | |

Fold, one chip: 8.75 with VC 1, 8.81-9.06 with any spread. Off by default: the one-chip gain (-2.5%, from the x gather)
does not carry to the QB, where row 4 gathers with 6 reads in flight and the muxes' NOC0 paths share the links.

### DRAM endpoints: NOC1 moves with the descriptor alone (scratch; probe in the session scratchpad, ep/)

The QB (fw 19.15) runs the legacy endpoint table (CMFW telemetry tag 72 = 0x2). Each bank's three subchannel cores:
NOC0 endpoint (pinned: CMFW reads DRAM telemetry there, SYS-1419), NOC1 endpoint, and a free one. A one-core probe
(read / write 64 pages through a chosen endpoint, compared on the host):
- the free subchannel reads L1 garbage and swallows writes: Metal's DRISC firmware puts every NIU that is no view's
  endpoint in stream mode (experimental/drisc_mode.h: L1 at addr mod 128 KB). Writes through it land in that DRISC's
  L1 - reset the chip after such a probe.
- That mask comes from the descriptor's dram_views. With NOC1 moved to the free subchannel in blackhole_140_arch.yaml
  (worker_endpoint and eth_endpoint - Metal needs one subchannel a bank left free for its DRAM senders), the NIU stays
  NOC2AXI: reads and writes through the new NOC1 endpoints are exact on every bank. That is the relocated table's
  NOC1 for 7 of 8 banks (channel 0's relocated NOC1 is our NOC0 / MRISC port), off the Ethernet row.

| full K, checked | stream, legacy | stream, NOC1 moved | without the result-row writes (WS_FK_KO 4) |
|---|---|---|---|
| one chip | 21.55-21.57 | 21.39-21.41 | |
| QB 400G | 22.18-22.25 | **32.27-32.38** | legacy 22.03, moved 21.84 |

Fold and head unchanged. On the QB the moved NOC1 endpoints cost the stream's NOC1 DRAM writes ~10 ms; without
them the moved table is 0.9% ahead.

Why (WS_PROF + per-core stamps, then one bank at a time): a few cores' result-row writes stall (packer waits for row
space up to 17 ms on the row-4 down cores and one owner), and their late downs hold the group through the h exchange.
The loss is banks 1 and 2 alone (moved alone: 28.86 / 28.24; bank 0, 3, 4-7 moved: 21.88-22.12). Their moved NOC1
endpoints sit on physical rows 3 and 8 = logical rows 1 and 6, the data mux rows (one-way lanes use direction 0 only).
NOC1 turns onto the endpoint's row and runs west to the DRAM column, so every row write to those banks crosses the
mux core and the NOC1 links the group cores push their weight packets into the mux on. The same rule explains the old
"only mux rows 1 / 6 or 1 / 7 are good": the legacy NOC1 endpoint rows are logical 2, 5, 8.

| QB 400G stream | data muxes rows 1 / 6 (today) | rows 2 / 8 |
|---|---|---|
| legacy endpoints | 22.13-22.28 | 37.35 |
| NOC1 moved | 32.18-32.38 | **21.20-21.26** (checked PASS, pcc 0.99988) |

So data mux rows must stay off the NOC1 endpoint rows of the table the chip runs. The relocated firmware's NOC1 rows
are these moved rows for banks 1-7 (bank 1 row 3, bank 2 row 8): on it, today's mux rows lose ~45% and rows 2 / 8 win
~4%. The mux rows have to follow the endpoint table (as blaze's placements do). Descriptor restored; not kept.

Now checked in software (stream.fit_mux_rows, called by layer.make_layer): dram_noc1_rows reads every chip's
`get_optimal_dram_bank_to_logical_worker_assignment(NOC1, coord)` - Metal's worker for each bank's NOC1 endpoint, from
the table that chip opened with (legacy: rows 0, 2, 5, 8; moved: 0, 1, 3, 4, 6, 7) - and a used mux on one of those
rows is moved to the nearest free row of its rectangle's band (`StreamConfig.mux_rows_fit`: "move" in ring_stream,
"warn" elsewhere, "off"). QB 400G, checked PASS: legacy unchanged (22.11); moved table -> mux rows 2 / 5 automatically,
21.21-21.27 (2 / 8 by hand 21.17). The Galaxy (torus_stream, bidirectional lanes: both mux rows used) is on "warn":
its direction-1 muxes of the bottom rectangles sit on row 8, a legacy NOC1 endpoint row - untested there.

## Open

- `stream.place_lanes` still models the muxes on NOC1 (pre-V2); a NOC0-aware placement may lower the QB floor for
  both layouts. The Galaxy (torus lanes) needs the same NOC0 check before full K runs there.
- README "Where things stand" predates full K.
- Nothing from 2026-12-10 is committed yet.

## 2026-12-11 — Galaxy DRAM NOC1 endpoint rows vs the stream's mux rows (b08u08, all 32 chips)

get_optimal_dram_bank_to_logical_worker_assignment per chip (run/272171/noc1-1): NOC1 endpoint rows {0, 2, 5, 8} on every
chip (banks b0-3 at x 0, b4-7 at x 6 or 7 by harvest: 2 tables, same rows); NOC0 rows {0, 1, 3, 4, 6, 7, 9}. Not the
QuietBox's table (its bad rows were 1 / 6; its fix, rows 2 / 8, would land on Galaxy endpoint rows).
- WS Galaxy (torus_stream, two-way, mux_rows (1, 3) / (6, 8)): rectangles 1 and 3's direction-1 muxes sit on row 8
  (banks b1, b5): 2 of 8 muxes. fit_mux_rows "move" would put them on row 7.
- EP-4 on the stream (EP4_WSS=1, one-way): rows 1 / 6 only, clear. The ws_lane5 muxtop layout (EP4 muxtop) uses row 0: on.

## 2026-12-11 - bfp8 routed weights on the Galaxy (branch mstaletovic/ep4-ws-qb: ep4-ws-relay + baa59a7)
- Tree: ep4-ws-relay 04f3ac87 with the QuietBox commit baa59a7 applied (conflicts in fk_reader / layer / stream /
  WORKLOG resolved: our orow() O rows kept under FK_KO, both log blocks kept). Run on b08u08's node-local ws-swap-mclink
  build (only the demo packages differ from it).
- WS: bfp8_stream needs one-way lanes (2 weight slots; two-way's smallest working spec "d0,d1,any" is ~180 KB over a
  core's L1). config.torus_stream(oneway=True): the first Hamiltonian cycle only, (cycle, link) a lane a direction, 4
  lanes - each enters a chip on one link direction, 100 GB/s a chip vs two-way's 200. test_layer: WS_ONEWAY=1, and
  WS_WDT=bfp8 picks it.
- EP-4: EP4_WDT=bfp8 / EP4_FID (wss_cfgs: group_config w_dt / fidelity, bfp8_stream on the column stream, EP4_SC after).
  The column stream was one-way already. Shared expert stays bfp4 in both.
- First runs, 302K, HiFi2 (qb_b8smoke): EP-4 22.62 ms (experts 13.46 vs bfp4 7.35; y PCC 0.99987-0.99988 all 32
  chips, two layers bit-identical). WS stream 53.74 ms device (head 0.82, fold 2.76; y PCC 0.99988 chips 0 / 31):
  4.85 GB a chip at 100 GB/s = 48.6 ms floor, 90% of it - link bound.
- Re-measure with baa59a7 in (qb_remeas, b08u08, uniform, device ms; WS fk4 = full K + ring_stream FK settings, side
  rows, overlap; torus mux_rows_fit warn: 2 of 8 muxes on NOC1 endpoint row 8):
  | length | WS head / stream / fold = total (12-10) | EP-4 best sum (12-10) |
  | 302K | 0.82 / 16.93 / 2.77 = 20.52 (21.0) | 16.48 (16.47) |
  | 588K | 1.22 / 18.48 / 5.20 = 24.90 (25.7) | 28.17 (28.19) |
  | 874K | 1.63 / 20.85 / 7.66 = 30.14 (31.3) | 41.23 (41.33) |
  | 1M | 1.80 / 23.00 / 8.69 = 33.49 (34.8) | 46.95 (46.82) |
  WS gains are the SFPU head; EP-4 (own head) unchanged. WS muxes moved off row 8 (fit "move", rows 6 / 7) at 1M:
  stream 22.98 vs 23.00 - the QuietBox's NOC1-endpoint collision does not show on the Galaxy.
- One-way lanes alone (bfp4, WS_ONEWAY=1, 302K): stream 29.51 ms vs two-way 16.93 (the 100 vs 200 GB/s a chip).
- bfp8 two-way, full K (user: no K split if not needed): 3 slots x 300 bfp8 tiles (979 KB) + x ring 2 rows (261 KB) +
  h ring (109) + CB 17 (61) ~ 1415 KB: fits because with fk_t4 row 4's / the hub's CB 7 / 8 alias their x / weight
  rings (none in the static CB region); fk_xst 4 so CB 7 + 8 (98 + 104 KB) fit row 4's 2-row x ring.
  bfp8_stream(two-way): slots "d0,d1,any", keep 1, fk_x_ring 2, fk_xst 4; test_layer WS_ONEWAY=0 with WS_WDT=bfp8.
- bfp8 two-way full K on the Galaxy runs (qb_b8, all torus links: both Hamiltonian cycles x 2 links x 2 directions).
  Checks at 302K chips 0 / 31: y PCC 0.99988 HiFi2, 0.99984 LoFi. Device ms head / stream / fold = total:
  | length | HiFi2 | LoFi |
  | 302K | 0.82 / 49.13 / 2.75 = 52.70 | 0.81 / 48.92 / 2.76 = 52.49 |
  | 588K | 1.21 / 50.76 / 5.21 = 57.18 | 1.22 / 49.63 / 5.20 = 56.05 |
  | 874K | 1.64 / 51.85 / 7.67 = 61.16 | 1.63 / 50.19 / 7.62 = 59.44 |
  | 1M | 1.80 / 52.57 / 8.69 = 63.06 | 1.80 / 50.77 / 8.71 = 61.28 |
  Against one-way bfp8 (53.74 stream at 302K) only 9% faster: the stream is slot bound, not link bound (two-way link
  floor 4.85 GB / 200 GB/s = 24.3 ms). Lane model (schedule.lane_sched, N 32, E 160, steps x packet bytes scaled to
  bfp4 two-way = 16.93 ms): bfp4 two-way 4 slots 1209 steps; bfp8 two-way "d0,d1,any" keep 1 3936 (C 14) / 3620 (C 7)
  -> ~52 / ~48 ms; bfp8 two-way 4 slots "d0,d1,d0d1,any" 2413 -> ~32 ms (link rate). Other 3-slot specs: keep 0 worse
  (5699), "d0,any,any" 3739-4226, two or more "any" / "d0d1,any,any" stuck. A slot frees only once computed and every
  packet is forwarded into the next chip's slot, so 1 slot a direction couples the chips' waits.
  A 4th full-K bfp8 slot cannot fit: a slot is >= 1 K column pair (240 bfp8 tiles) + the down share, 300 tiles min
  (7200 tiles an expert / 24 weight cores); 4 x 326 KB + x ring 2 x 130 KB + h ring 109 + CB 17 61 = 1.74 MB.
- qb_b8 (run/272171/qb_b8-1, all 24 PASS). EP-4 bfp8 (DSH + WSS FK + OSIDE 1 + RELAY 8), device sum ms (experts):
  | length | HiFi2 | LoFi (min y PCC 0.9998) | bfp4 LoFi |
  | 302K | 22.67 (13.50) | 22.69 (13.46) | 16.48 (7.32) |
  | 588K | 32.18 (15.03) | 31.26 (14.12) | 28.17 (11.05) |
  | 874K | 47.40 (22.06) | 41.52 (16.16) | 41.23 (15.99) |
  | 1M | 54.00 (25.17) | 47.07 (18.27) | 46.95 (18.13) |
  Short lengths: weight delivery on the column ring (bfp8 bytes 1.89x). From ~600K the experts are compute bound and
  bfp8 LoFi costs nothing over bfp4; HiFi2 is +6-7 ms there.
- WS bfp8 one-way stream (HiFi2 / LoFi): 53.59 / 53.83, 55.74 / 55.46, 57.22 / 56.64, 57.51 / 57.60 ms at 302K / 588K /
  874K / 1M - two-way (3 slots) is 5-9% faster.

### 2026-12-11: why the fold reads ~385 GB/s (b08u08, 1M, bfp4 fk4, WS_FOLDPROF)

The fold moves ~3.36 GB a chip (12 routed rows + x + y a token, 7680 B rows) in 8.74 ms. Knobs, fold device ms (max
over chips):

| run | fold ms | end cores: read wait / shared-row flag (max us) | shared cores end / hub space wait (max us) |
|---|---|---|---|
| base (FOLD_PW 6, nbuf 4) | 8.74 | 4511 / 1968 | 8630 / 5998 |
| no routed-row reads (WS_FABL=1, timing only) | 5.08 | 1 / 2677 | 4999 / 2788 |
| FOLD_PW 4 / 8 / 12 | 8.71 / 8.74 / 8.75 | | |
| nbuf 2 / 3 | 8.75 / 8.72 | | |
| read VC spread (WS_FOLD_RVC=1) | 8.86 | | |

The shared expert alone is 5.08 ms (QB's standalone 4.97-4.99 with GAPMC); with the rows on it ends with the end cores
(backpressured through the shared-row ring), so the fold is the routed-row reads. Buffering depth does nothing.

One chip's DRAM read ceiling for that pattern (ws_expert test_dram_rd, 7680 B pages, 6 in flight unless noted, 64 MiB a
reader; "late" = from the latest start, without the slow-dispatch launch skew):

| readers | NoC | interleaved GB/s (late) | bank-affine GB/s (late) |
|---|---|---|---|
| 24 on rows 0-1 (the end cores) | 0 | 366 (392) | 367 (389) |
| 24 on rows 0-1, 12 in flight | 0 | | 329 (346) |
| 24 on rows 0-1 | 1 | | 152 (156) |
| 24 on rows 0-1 | both | | 278 (292) |
| 24 spread | 0 | 380 (411) | 381 (405) |
| 48 spread | 0 | 427 (456) | 425 (465) |
| 48 spread | both | | 384 (416) |
| all 120 | 0 | 376 (408) | 377 (396) |
| all 120 | both | | 387 (406) |

Page size is flat (2 KB 346, 7.5 KB 372, 15 KB 370 GB/s, 16 MiB a reader). So: the fold is at its readers' ceiling
(~390 GB/s for 24 cores on rows 0-1). Bank affinity (the stream writing each end core's rows into one bank) and
bigger / more contiguous pages buy nothing; NOC1 DRAM reads are ~2.5x slower than NOC0, so both-NoC reads lose; more
pages in flight lose. The only read-side gain is more, spread readers (48 spread: ~460, +18%); the other lever is
fewer bytes (8-bit routed rows).

### 2026-12-11: the stream at 1M against its roofline; 2M / 3M (b08u08, bfp4 fk4 two-way LoFi, timing only)

Raw SOL a chip at 1M: links 2.57 GB of weights over 8 x 25 GB/s = 12.86 ms (binds); DRAM x reads 2.88 + result-row
writes 2.88 + own weights 0.08 GB = 11.4 ms; compute 5.53 TFLOP = 9.1 ms (110 cores, ~10.3 on the 100 group cores
with padding). Measured 23.00 ms = 56% of SOL (302K: 16.93 = 76%).

Knockouts at 1M (WS_FK_KO, run qb_sko), stream device ms: base 23.00; no x DRAM reads (1) 22.21; no result-row DRAM
writes (4) 19.01; both (5) 19.39; both + x / h multicast payloads 64 B (53) 18.82. The result-row writes cost ~4 ms;
x reads ~0.8; weights + compute alone ~19 ms against 16.93 at 302K.

Longer calls (run qb_big; 62,500 / 93,750 tokens a chip), device ms:

| length | head | stream | fold | stream SOL (binds) | stream % SOL | stream DRAM achieved | output writes |
|---|---|---|---|---|---|---|---|
| 1M | 1.80 | 23.00 | 8.74 | 12.86 (links) | 56% | 254 GB/s | 153 GB/s |
| 2M | 3.21 | 39.25 | 17.13 | 22.8 (DRAM, 11.7 GB) | 58% | 298 GB/s | 147 GB/s |
| 3M | 4.65 | 65.95 | 25.59 | 34.2 (DRAM, 17.5 GB) | 52% | 265 GB/s | 131 GB/s |

Past ~1.1M the stream's roofline turns DRAM-bound, and the stream stays at ~52-58% of it: its DRAM rate (254-298 GB/s,
small column-slice row writes) is well under the fold's ~393 GB/s (7.5 KB page reads, steady at 1M / 2M / 3M).
Stream per token a chip: 0.52 us (1M -> 2M), 0.85 us (2M -> 3M) - super-linear, not explained yet. Levers: whole-row
result writes (L1 row collectors) and 8-bit result rows.

## 2026-12-11 — stream x gather: bank readers vs direct (ws_expert/tests/test_xrd.py, b08u08 one chip)

1M-sized x gather (4 groups x 160 experts x 576 rows of T 31250, 7680 B rows, 1536 B pieces, 2.83 GB), checksums all clean.

| variant | GB/s | ms |
|---|---|---|
| direct, 20 row-4 cores, reads NOC1, 6 in flight | 177.9 | 15.9 |
| direct, reads NOC0, 6 in flight | 336.5 | 8.41 |
| direct, reads NOC1, 12 in flight | 176.3 | |
| bank readers (8, one per bank, cols 0/6), adj1, r NOC1 / w NOC1, 6 in flight, ring 128 | 121.3 | 23.3 |
| bank adj1, r NOC0 / w NOC1 | 121.3 | |
| bank adj0 (NOC0 bank table), r NOC0 / w NOC1 | 132.8 | |
| bank adj1, r NOC0, 12 in flight / ring 256 | 120.3-120.9 | |

- Bank readers top out ~15 GB/s each independent of in-flight / ring depth: the reader is issue-bound (one RISC reading 7680 B and
  writing 5 x 1536 B non-posted pieces, flush before slot reuse, semaphore incs per block), not DRAM-bound.
- Direct gather on NOC0 is 1.9x NOC1. The stream already gathers on NOC0 (fk_writer on the BRISC, the WS_NOCSWAP layout):
  its isolated equivalent is direct NOC0 with 6 in flight, 336 GB/s.
- Next: near/far two-copy x (west groups read banks 0-3) to see if the NOC1 loss is distance; reader knockouts.

### 2026-12-11 — x gather follow-up (qb_xrd-2): NoC, near/far copies, reader knockouts

| variant | GB/s | ms |
|---|---|---|
| direct NOC1, 6 in flight | 177.6 | 15.94 |
| direct NOC0, 6 (today: fk_t4_reads 6 on the BRISC) | 336.1 | 8.42 |
| direct NOC0, 12 | **375.6** | **7.54** |
| two-copy x, near banks, NOC1 / far banks, NOC1 | 151.9 / 211.5 | |
| two-copy x, near / far, NOC0 6; near NOC0 12 | 345.3 / 303.3; 368.2 | |
| bank readers adj0, read only (ko 1), 6 or 12 in flight | **438.5** | 6.46 |
| bank readers adj0, no flush before slot reuse (ko 2) | 128-129 | (checksums off, expected) |

- Adjacent whole-row readers reach 438 GB/s of DRAM (86% SOL); forwarding (5 x 1536 B writes + per-block signals /
  credits from one RISC) drops them to ~130, and dropping the per-reissue flush does not help: the forwarding is the cost.
- Direct NOC0 with 12 in flight is 375.6 (+12% over today's 6), 2.1x the NOC1 gather and within 15% of the adjacent-reader ceiling, with no
  forwarding stage. Near/far copies only matter on NOC1 (and the far copy wins there), not on NOC0.
- Bound on the stream: 1M knockout KO1 (x from local L1) was 23.00 -> 22.21 ms, so the x gather is ~0.8 ms of the
  critical path at 1M; result-row writes (KO4, ~4 ms) are the bigger DRAM item.

### 2026-12-11 — result-row writes: direct vs row collectors (ws_expert/tests/test_xw.py, qb_xw-1, b08u08 one chip)

1M-sized (4 groups x 160 experts x 576 rows, 2.83 GB); 100 producers in the real rectangles, 256 B slices (512 B on
row 4), NOC1, posted; collectors = the 8 banks' NOC1-optimal workers in columns 0 / 6 (rows 0 / 2 / 5 / 8), tile t of
a group to collector 4 side + t % 4, whole 7680 B rows. Checked pass (XW_NE 8): every slice right in all four modes.

| variant | GB/s | ms |
|---|---|---|
| direct, side rows (the stream today) | 297.1 | 9.53 |
| direct, rows in the collector banks (own) | 295.1 | 9.59 |
| collectors, own banks, 2 slots a group | 284.4 | 9.96 |
| collectors, side rows (any bank of the half) | 195.5 | 14.48 |
| collectors, own banks, 1 slot | 255.8 | 11.07 |
| collectors, own banks, 2 slots, no DRAM writes (sink) | 249.7 | 11.34 |

- In isolation the stream's 25-slice posted row writes run at ~297 GB/s; collectors do not beat it. With their DRAM
  writes removed they are no faster (sink 11.3 ms): the cost is the 100 cores' L1 traffic funnelling into 8 cores in
  columns 0 / 6 (each collector takes ~35 GB/s, 4 of them share each column's NOC1 links), not DRAM.
- The stream's in-stream output rate (153 GB/s at 1M) is half the isolated 297: contention with the x gather (336 GB/s
  alone) and the rest, not the small-write pattern by itself.

### 2026-12-11 — x gather + result-row writes together (qb_xw2-1): the stream's DRAM pattern ceiling

x gather (row-4 BRISCs, NOC0, 6 in flight) and the result-row writes (NCRISCs, NOC1) at once, 5.66 GB:

| variant | GB/s | ms |
|---|---|---|
| direct writes, side rows (the stream today) | 354.1 | 15.99 |
| direct writes, rows in tile-ordered banks (own) | 368.4 | 15.37 |
| collectors, own banks | 367.6 | 15.40 |

- The stream's DRAM pattern tops out at ~355 GB/s (69% of 512): 1M floor 16.0 ms (stream 23.0, link SOL 12.9);
  2M 11.7 GB -> 33 ms (stream 39.25, 84%); 3M 17.5 GB -> 49 ms (stream 65.95, 75%).
- Collectors add nothing over direct writes with the same layout; the 4% is the layout (a tile's rows in one bank).
- Left on the DRAM side: fewer bytes (8-bit result rows / 8-bit x), and the super-linear growth past 2M.

### 2026-12-11 — the stream past 2M (qb_slin-1, b08u08 Galaxy + one-chip benches)

DRAM benches do not degrade with footprint: result writes 298 / 306 / 307 GB/s at 1M / 2M / 3M rows, gather + writes
354 / 355 at 1M / 2M, the gather over a 3M-sized x 335.5 (1M x 336).

Stream device ms (max over chips 0 / 31), DRAM knockouts:

| | 1M | 2M | 3M | +1M -> 2M | +2M -> 3M |
|---|---|---|---|---|---|
| full | 23.00 | 39.25 | 65.95 | 16.25 | 26.70 |
| KO5 (no x reads, no result writes) | 19.39 | 29.65 | 43.74 | 10.26 | 14.09 |
| KO53 (+ x / h multicast payloads 64 B) | 18.82 | 29.30 | 43.35 | 10.48 | 14.05 |
| DRAM traffics' cost (full - KO5) | 3.61 | 9.60 | 22.21 | | |

- Not super-linear overall (3M / 1M = 2.87): 1M is link-bound, so the slope rises until the stream is work-bound; the
  x / h payloads cost ~0.4 ms at any length. What grows faster than the tokens is the DRAM traffics' cost: 3.6 / 9.6 /
  22.2 ms, while the one-chip benches put that traffic at 16 / 32 / 48 ms on its own at constant rate, and the rest
  (KO5) at 19.4 / 29.7 / 43.7: at 3M the stream is 66 vs max(48, 43.7) = 48 if they overlapped.
- WS_PROF chip 0, 1M -> 3M (x3 tokens): span 22.7 -> 65.9 (x2.9); owners' gate/up block 14.0 -> 36.5 (x2.6); owners'
  gate/up WEIGHT waits 1.1 -> 4.6 ms mean, 4.4 -> 15.2 max (x4.0); owners' h wait 3.5 -> 12.7 (x3.6); x wait 4.3 -> 8.0.
  Weights are per layer, not per token: their waits growing with T says the DRAM traffic stalls the weight lanes.
- Across chips an expert's max / mean M is 1.09 at 1M, 1.05 at 3M: not routing imbalance.

### 2026-12-11 — 3M: the result-row writes stall the weight lanes (qb_wstall-1, qb_qycap-1)

3M stream, WS_PROF chip 0 (owners' gate/up weight wait mean / max ms):

| run | stream ms | weight wait |
|---|---|---|
| full | 65.95 | 4.6 / 15.2 |
| KO5 (no x reads, no result writes) | 43.98 | 0.03 / 0.05 |
| KO1 (no x reads) | 59.56 | 4.1 / 15.1 |
| KO4 (no result writes) | **48.06** | 0.55 / 3.1 |
| muxes off row 8 (mux_rows_fit move) | 65.54 | 4.8 / 15.7 |

- The result-row writes cost ~18 ms at 3M and carry the weight stalls; the x reads ~4 ms; the row-8 muxes nothing.
- stream_profile labelled fk_reader's queues with stream_reader's order: "qh h" was qy (the row writes). Fixed
  (PROF_NC_FK under WS_FK). Re-read: qy busy 6.5 / 10.8 ms (mean / max a core) at 1M, 20.0 / 36.7 at 3M - the NCRISC
  that also feeds and forwards the weights (qw, qf) sits in the row writes.
- WS_QYCAP N (scratch: at most N posted row writes not yet sent, the rest on later passes): 3M 66.13 / 66.08 / 65.86
  at 4 / 8 / 16, 1M 22.84 at 8 - no gain; qy made the same 25536 calls, so the cap never triggered: the NIU sends each
  write at once, the time is in noc_async_write waiting on the write command buffer (~80 ns a 256 B write).
