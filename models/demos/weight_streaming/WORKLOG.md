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

## Open

- `stream.place_lanes` still models the muxes on NOC1 (pre-V2); a NOC0-aware placement may lower the QB floor for
  both layouts. The Galaxy (torus lanes) needs the same NOC0 check before full K runs there.
- README "Where things stand" predates full K.
- Nothing from 2026-12-10 is committed yet.
