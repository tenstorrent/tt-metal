# automatmul design record

What automatmul chooses, why, and on what evidence. Also what was tried and must not be retried.

First draft: 2026-11-24 (D1), mined from the sources listed in §0. Each entry cites its evidence. Where the sources disagree, §5 gives the latest measured state. Untraceable choices (no recorded reason) are listed in
`qwen38-mm-bw/fp_model/DESIGN_GAPS.md`.

## 0. Conventions

Paths are relative to `/Users/tcheda/Desktop/claude-better-matmul/`. Citation keys:

| key | file |
|---|---|
| R | `automatmul-branch/ttnn/ttnn/_experimental/automatmul/README.md` |
| I, B, CB, C2, M2, M1, RW, L, HW, CC | the op's `__init__.py`, `_bands.py`, `_cost_bands.py`, `_cost2d.py`, `_mm2d.py`, `_mode1d.py`, `_rowsmode.py`, `_l1s.py`, `_hw.py`, `_clockcal.py` |
| K/x | the op's `kernels/x` |
| RB, R2, DM, CP | `qwen38-mm-bw/fp_model/` REPORT_BANDS.md, REPORT_2D.md, MEAS_dm.md, MEAS_cp.md |
| AG, GP, EX, LG, NRN, TT | `qwen38-mm-bw/fp_model/` AGMM.md, GAPS.md, EXACT.md, ledger/LEDGER.md, NEXT_RELEASE_NOTES.md (bullet n), TTSIM_COMPARE.md |
| W4H, W7H, W9H, W10H | `qwen38-mm-bw/fp_model/W*_HANDOVER.md` |
| EXP | `explainers/bh-dram-feed.html` |
| CAT | `perf-data/CATALOG.md` (constant ids such as NOC-19, DRM-13) |
| R17, R18, CR | `release_2026-11-17/README.md`, `release_2026-11-18/README.md`, `release_2026-11-17/docs/COMMS_RANKING.md` |
| BV2 | `qwen38-mm-bw/fp_model/BRIEF_V2.md` |

Numbering and dating:
- `DM sN` is a MEAS_dm section. DM has two §10s: `s10A-F` (W4) and `s10.1-10.17` (W3 and later). It also has two §16s: `s16` (W6, mesh) and `s16-W4d2` (in0 prefetch split).
- Workers in date order: v1-v3 and W1-W4 (11-17); W4b-W7b (11-18); W8-W11 (11-19).
- "line n" means the line in today's file.

Status tags: [M] measured, [A] assumed, [NM] not measured.

### 0.1 The comparison contract: what "beats tt-metal" means (MAIN, 2026-11-26)

A release claim "automatmul beats tt-metal at point P" holds only under all of these. Tool:
`qwen38-mm-bw/fp_model/main/vsstrong/` (`vs_run.sh`; on exabox `vs_batch.sh`, docker pattern). Its rows have the
shape of `fp_model/vstt/*.jsonl`, so `vstt_an.py` / `cmp67.py` read them; `vs_report.py` gives the verdicts below.

1. **tt-metal = upstream main**, the commit recorded in every row (`tt_tt_commit`), never a local branch. On each
   uplift the tuner re-runs (`RETUNE=1`). Why: the old baseline `aa12bcf` was main of 2026-10-14 plus local patches;
   main of 11-26 is 4.8 % faster overall and up to 1.55x at decode L1 through new paths (TT1-1).
2. **Same die, separate processes, back to back.** Per shape-precision, one automatmul process (all M) then one
   tt-metal process (all M) on the same die. Why: in one process automatmul's argument-table arena and prepared
   weights stay in L1 and tt's large-CB configs then fail to allocate; those points silently had no tt number
   (TT1 G3, G4). Different dies differ by up to 11 % at 110 cores (§1.8), so cross-die ratios are not claims.
3. **tt's strongest config per point and track.** Families: the 2D / 1D mcast key (`tt_keys.json`) + the tuner's
   top-4 for that point from both the dram and the l1 lists (every M of the set tuned on the current commit; the
   nearest M's configs are extra candidates, never the only ones) + ttnn's default; `minimal_matmul` (3 grids incl.
   the 11-wide axis, half- and full-sync subblocks); DRAM-sharded with 1-3 readers per bank (multi-row M <= 256);
   the DRAM-sharded multi-core pipeline (2-4 cores per bank). L1 track: the DRAM-sharded families get tt's native
   contract (activation already width-sharded in L1, width-sharded L1 output, no conversion timed). PCC >= 0.98.
   Screening by a 0.05 s window, then the sustained protocol for the 3 fastest plus the 2 fastest of each family,
   falling back down the list until one completes. Why: screening is a burst and sustained clocks reorder
   compute-bound configs (TT1 G7); a single key per point lost 9 points to L1 overflow (G3).
4. **Same accuracy and data on both sides:** fp32 Dst, math_approx off, bf16 output, randn activation x 0.5 and
   weight / sqrt(K) (§1.8: power is data-dependent).
5. **Sustained and burst for every number.** Sustained = traced 10-op trace, 1 s load + median of 5 x 0.2 s windows
   (ops under 60 us at M <= 32: 0.3 s + 3 x 0.1 s). Burst = one 0.2 s window after 2 s idle, on the winning config.
6. **Power-loop lock flags.** A sustained time within 0.12 % of k x T (k >= 2, T = that die's DVFS loop step, found
   from the run's own times, 83.0-83.5 us) is marked `#`: it measures the firmware loop (§1.8), not the kernel. A
   pair with a locked side is decided by burst.
7. **Verdict per pair** (r = automatmul / tt): tt wins if r > 1 + band, tie inside the band, else automatmul wins;
   band = max(1 %, both sides' window spread) (run-to-run spread on one die ~1 %). A release beats tt-metal when
   no pair is a tt win and every tie has a stated mechanism (e.g. both at the DRAM floor) in §4.
8. **Trace context (TRC, 2026-11-27).** The sustained number (item 5) is a 10-call trace of one op, replayed back to
   back. Each replay pays a boundary E once (the replay's reset handshake + its first program's whole dispatch with
   binaries: automatmul 4.5 k cycles median, tt-metal's runC winners 9.9 k), so the 10-call time is P + E / 10, P = the
   in-replay period. A model's trace holds hundreds of different ops per replay; measured among other ops (other
   automatmul programs whose binaries evict each other, tt-metal matmuls, ttnn.add), a call costs P within +-0.3 us,
   never E / 10 (§2.18 TRC). **The planner prices P (the model-like context)**, floored at the program's dispatch with
   binaries (§2.27 FLR: a model's trace re-sends them every call; the ranking stays P, not P + E / 10). Release reports give both: the 10-call
   ratio as before, and the P ratio from the same plan timed as a 10- and a 40-call trace (P = (40 u40 - 10 u10) / 30);
   on the 125 release pairs of TRC's run the geomean moves 0.836 -> 0.847 and no verdict changes. Adding the 40-call
   timing to `vs_strong.py` is MAIN's (§4 TRC-4).
   ISR-7 (2026-12-05, Galaxy 75 W, the Llama-70B wo shape at the 1.35 GHz cap, E per 10-call replay): automatmul BANDS
   2.8-3.3 us, 2D 4.8-5.6, 1D 7.3; tt-metal 2D 10.2, default linear 11.6-12.0; amm 2D at the 0.80 GHz floor 10.6 k
   cycles (own-clock ring stamps; `dispatch_terms_2d` 13.7 us vs 13.1 measured). Above the floor a TDP-limited op's split
   reads a smaller E (its 10-call trace's idle gaps raise its clock): tt-metal's l70_wo_p1k at 75 W reads E ~0. §2.25.

## 1. Hardware constraints (hard rules)

### 1.1 DRAM tiles ("doors")

Each bank (= channel = one GDDR6 controller) has 3 DRAM tiles, and each tile has a NoC0 NIU and a NoC1 NIU.

| # | Rule | Why | Source |
|---|---|---|---|
| D1 | Per NoC, use only one of a bank's 3 tiles (**BH-76**, found in SYS-592). | Reads and writes from one NoC on different VCs through 2-3 tiles can hang the controller: the NoC2AXI response buffer is undersized. It cannot be fixed on BH. | EXP "Which DRAM tile … what is actually required" row 1; BV2 |
| D2 | NoC0 and NoC1 use **different** tiles of a bank (**BH-100 = SYS-1419**). | If both NoCs hammer one tile, its arbiter drops one NoC's requests, and the chip hangs (root cause unknown). tt-metal PR #24269. | EXP table row 2; BV2 |
| D3 | The NoC0 door is the tile running the GDDR firmware's MRISC: port 0 for every bank except bank 0, which is port 2 at (0,11). | ARC reads telemetry over NoC0, so under D1 the NoC0 door must be that tile. | EXP table row 3 |
| D4 | The NoC1 door is free (tt-metal uses tile 1; either non-NoC0 tile is legal; one-line descriptor edit). | Choice, not a bug. | EXP table rows 4-5 |
| D5 | BH-101 (writes through two specific tiles at 91 % of rate) applies only when both NoCs use one tile. | Not a constraint under D1 and D2. | EXP row 6; TT s1 |

- automatmul addresses DRAM by bank id through tt-metal's `dram_views`. It therefore uses tt-metal's doors and satisfies D1 to D3.
  - The NoC0 doors in code are `EP_NOC0 = [(0,11),(0,2),(0,9),(0,5),(9,11),(9,3),(9,8),(9,6)]`. [B line 61-62; CB line 52-53; matches CAT DRM-15]
- **Warning:** lab runs dram3/dram4 (NOC-27) used non-firmware NoC0 doors (0,3), (0,6) and (9,9). They survived only because they were short and read-only. Never reuse those doors with writes. [EXP "Correction, and a warning about past lab runs"]
- **(NOC, 2026-11-26; fixed by X7, §2.17.X7) The fabric writes of every own collective used the NoC0 doors on NoC1.** A fabric
  header's address is written unchanged by the receiving die's router on `tt::tt_fabric::edm_to_local_chip_noc` = 1
  [TM edm_fabric_utils.hpp:13; fabric_edm_packet_transmission.hpp:177-304]; tt-metal's own fabric address helper therefore
  takes the bank's NoC1 door [TM linear/addrgen_api.h:54]. automatmul's headers carry the NoC0 door:
  `xag_wr.cpp:213` (`page_noc(g_addr, lc[2] / lc[3], 0)`, G pages of AllGather / FusedAG / FusedRS / FusedRS1; also probe
  modes :148 / :157) and `xrd_wr.cpp:71` (`rb[b] = get_noc_addr_from_bank_id<true>(b, r_addr, 0)`, R of FusedRSD).
  - So each bank's NoC0-door tile takes NoC1 writes while the same die reads that buffer on NoC0 through the same tile
    (xag_rd forwarding G / R, xrd_rd with a NoC1 sender: BH-100 = D2) and on NoC1 through the NoC1 door (the 2D in0
    senders read G, xrd_rd with a NoC0 sender: two tiles of one bank on one NoC, reads and writes on different VCs =
    BH-76 = D1). Data are right (every tile reaches the same channel), so PCC never showed it; no hang has been
    attributed to it. Paths: `all_gather_matmul` (fused and split both use xag_wr), `matmul_reduce_scatter` fused /
    decoupled (the split path uses tt-metal's reduce-scatter: clean).
  - Fix (X7, landed): every NoC address carried in a fabric header is built for `FAB_NOC` =
    `tt::tt_fabric::edm_to_local_chip_noc` (`xag_common.h fab_page_noc`, `xrd_wr.cpp`), so remote writes enter each
    bank through its NoC1 door, the tile this die's NoC1 traffic uses; local traffic keeps `noc_index`. Rule for new
    kernels: **a fabric header's NoC addresses name FAB_NOC, never a literal**; `_guards.check_kernel_doors` enforces
    it at build time (§2.17.X7). [NOC audit; TM = tt-metal 7fe796a8fe8; X7 checked aa12bcf and 27250736]
  - (X9, open: §4 X9-4) Since the fix a bank's NoC1-door tile takes the routers' NoC1 writes on static VC 2 / 3 next
    to the die's own NoC1 traffic on VC 1 (matmul writes; reads when a worker's reader is on NoC1): one tile per NoC
    (D1 / D2 hold) but two VC classes, which regen D31 (provisional) forbids for DRAM. Candidate mechanism of the
    row + NoC0 FusedRSD stall (1 in 3 traced processes), unconfirmed.
- (NOC) D3's wording "port 0 for every bank except bank 0" does not match tt-metal's descriptor, which takes subchannel 2
  for banks 0 and 4-7 and 0 for banks 1-3; the coordinates (`EP_NOC0` above) match it, and bank-id addressing follows the
  descriptor whatever the port numbering. tt-metal's comment: the NoC0 endpoint "needs to be the same endpoint used by
  CMFW to read DRAM telemetry to avoid SYS-1419"; tt-metal also keeps its own DRAM-core firmware off the NoC0 doors and
  puts every NIU that is no listed door into stream mode (#56300). [TM blackhole_140_arch.yaml dram / dram_views;
  metal_soc_descriptor.cpp get_metal_dram_cores, get_dram_endpoint_noc_mask; risc_firmware_initializer.cpp:1542]
- (NOC) With the relocated DRAM table (tt-metal #56272 + firmware, chosen at device open from telemetry tag 72) the doors
  move; bank-id addressing follows, so safety is unaffected, but `_noc.EP_NOC0 / EP_NOC1`, `_cost_bands.EP_NOC0` and the
  placements built on them (BANDS door-row readers, 1D `rows` / `near`) would then be priced and placed on stale doors.

### 1.2 Kernel rules (violations hang the chip)

- **K1. Never put two RISCs of one core on one NoC (static NoC mode).** Every builder enforces it per role. [BV2; DM s8 "Incident"; CAT NOC-16; M2 line 466-550; M1 line 24-25, 745-781; B noc_pair line 950-953]
  - Evidence: a NoC0 reader plus a NoC0 writer on the same cores hung the device (dm_dm2_wrrd). [DM s8]
- **K2. Never issue a read inside an open linked multicast run.** [BV2; CAT NOC-28; DM s16.1, s17.1; RB s14, s15 item 1; K/astream_out.cpp line 290-302; K/mm2d_in0_sender.cpp line 53-54, 165-169]
  - Linked multicast plus reads from the same core on the same NoC hangs. Linked on NoC1 with reads on NoC0 is fine.
  - W6 hung the device 3 times with linked packets that had reads between them.
  - Read-ahead is therefore issued before the run opens, or after the closing flag has been flushed.
- **K3. Always close a linked run.** A linked multicast left without its closing flag wedged the NoC. [BV2; CAT W5-2]
- **K4. No dynamic NoC (`DM_DYNAMIC_NOC`).** [BV2; R line 181; BRIEF_MEASURE Safety: "both hung chips before"]
  - It also measured 30-60 % slower: k16k M=64 63.5 → 84.5 us; decode +25-45 %. It would need unlinked multicasts.
- **K5. Without path reservation, keep each NoC's multicast trees disjoint.** [CAT NOC-25; EXP "What path reservation is"]
  - Two no-PR senders into one 70-core rectangle deadlocked.
  - No-PR 2D on one NoC starved (61 vs 7.7 B/clk).
  - (GRD) Enforced as K6's pair test below with both sides non-reserving: any shared link with an equal VC refuses.
    automatmul issues no non-reserving broadcast (every multicast and semaphore multicast is tt-metal's default,
    `multicast_path_reserve = true`), so K5 refuses nothing today; it guards a future kernel.
- **K6.** A PR multicast can lose a flit and hang if its reservation is refused at ≥ 2 hops while another multicast holds the buffer (ISA erratum). [EXP "What path reservation is"]
  - **(GRD, 2026-12-02) The exact condition, enforced at plan time and before every launch.** Source: tt-isa-documentation
    BlackholeA0/NoC/MemoryMap.md `NOC_CMD_PATH_RESERVE` (internal BH-85; ttsim `tile.cpp` notes it unmodelled): a
    path-reserving broadcast can lose a flit when its reservation is refused at a router two or more hops past the
    initiating tile's router because another broadcast (reserving or not, any initiator) holds the VC the reservation
    needs there; posted or not makes no difference. Refined for automatmul:
    1. **Resources are links, not routers.** A VC number is assigned per link (router -> router, router -> NIU) and held
       until the packet has crossed it (NoC README "Virtual channels"; a linked transaction keeps it per hop until its
       last packet has crossed). Two broadcasts through one router on different links share nothing ("Congestion"
       does not occur on distinct links), so the README's stricter "only broadcast passing through each router" is the
       mitigation, not the condition.
    2. **Equal VC number.** dateline x class x buddy: every broadcast is class 0b10, so a non-broadcast never holds
       one. With `NOC_CMD_VC_STATIC` the buddy bit is fixed for all hops: tt-metal's kernel multicasts use
       `NOC_MULTICAST_WRITE_VC` = 4 (buddy 0), dispatch `NOC_DISPATCH_MULTICAST_WRITE_VC` = 5 (buddy 1), so the
       dispatcher's broadcasts (next program's config while ours runs) never meet ours. Every automatmul broadcast is
       VC 4. The dateline bit is never used to clear a pair: its flip points are documented only as "statically
       predetermined" (N10's rule is fitted on unicast requests), so two trees on one link are taken to share the VC.
       A dynamic-VC broadcast (buddy may flip per hop) would match any buddy; none is issued.
    3. **The tree** (ISA `Diagrams/Src/NoC.lua` plot_broadcast_path; tt-metal never sets `NOC_CMD_BRCST_XY`, so X is
       the major axis): from the sender along X to the rectangle's start column (NoC0 x0, NoC1 x1) unless the sender's
       column is inside the rectangle; then along Y from the sender's row (NoC0 +y, NoC1 -y, torus), and at each
       wanted row along X from that column until every wanted column is covered (round the ring when the sender is
       inside). Deliveries only at Tensix workers (firmware masks the rest), never at the initiator (no loopback
       source). A start-corner sender's tree is its rectangle's column x_start plus every row; an inside sender's
       wraps both rings (depth (17 - 1) + (12 - 1) = 27, NOC-19's measured H). `_noc.mc_tree` (both NoCs) and
       `_cost_bands.reserved_links` (NoC0) model the transpose (row spine, column fills): pricing only, §4 GRD-2.
    4. **Hop distance.** A link's distance is its downstream router's hop count from the initiating router along the
       tree, a delivery's its router's. A shared resource is dangerous for broadcast A when A reserves and its
       distance there is >= 2. (Taking the downstream router for a router link over-counts by one if the refusal is
       made at the upstream router: the safe side.) Only the first link out of the initiator's router and deliveries
       at it or its tree neighbours are exempt; test `test_pass_refusal_within_one_hop` is the only kind of layout
       the exemption clears (both initiators one hop from one shared delivery).
    5. **Concurrently live = different sequencing chains.** Two broadcasts are refused together only when nothing
       orders one after the other has drained. A chain is a set of transactions where each starts only after an
       event in the previous one: an astream group (its senders take the chunks in turn, each after the previous
       chunk's valid word; a sender's rectangles in turn), one 2D / 1D / CCL in0 or in1 sender, one wdist sender.
       Different chains (BANDS bands, aside sides, 2D columns / rows, the two wdist sides, a collective's senders) run
       unordered. The fused MLP's phase B starts after every phase-A writer has counted its hidden tiles (mlp_astream
       hidden barrier): the phases are separate epochs. Pairs inside one chain are reported (K6-chain), not refused:
       §4 GRD-1.
    - **Where it is enforced.** (a) Planner: `_bands._build5` / C++ `BandsPlanner::build5` and the direct build in
      `Planner::plan` drop a BANDS candidate (any P / cs / ks / variant, L1S gather and MLP phases included: they
      price through the same build) whose activation broadcasts break K5 / K6 / K7 before it is priced. Other modes
      need no filter: 2D's NoC0 column trees and NoC1 row trees (even the far-corner ones, which wrap only through
      their own row), 1D's one sender and ROWS' two start-corner wdist rectangles are disjoint by construction, and
      the launch check proves it per program. (b) Launch: `_guards.check_program(..., geo)` (`_dispatch.Launcher` /
      `MeshLauncher`) and C++ `guard::check_program` (`native_create`, the collectives' `convert`) read every
      broadcasting kernel's rectangles from the built program's per-core runtime args (astream_out / l1s_astream /
      mlp_astream args 7-8, 9-12, 13-23; the 2D / 1D / CCL in0 and in1 senders args 2-5 with the destination count
      from compile arg 18 / 13; wdist args 0, 2-6), route them on the die's physical map, and raise on K5 / K6 / K7.
      A kernel whose source calls a broadcast API and is not in that table is refused, which also refuses a fabric
      `NocMulticast` header (today every fabric header is NocUnicast*: the receiving router's local writes are
      unicast, class 0b00 / 0b01, and cannot hold a broadcast VC). Hook `K6=0` turns both off (A/B of a refused plan
      only). C++ `device/amm_guard.hpp` (header-only), Python `_pyref/_guards.py`; gtest
      `cpp-op/tests/test_automatmul_guard.cpp` replays 3000 random sets against the Python rule.
      The C++ source scan does not use `std::regex`: its recursive matcher overflowed the stack on the GCL-era fabric
      kernels (segfault in `matmul_reduce_scatter`'s launch on QB2, b73cba7 / c2c4f53; gone with the plain scan).
    - **Hardware (QB2, main 21a3626 + release + GCL merge b87056f45f0 + GRD, tree 7626328896c, p03t08, reset first):**
      the automatmul suite 1022 passed / 147 skipped / 0 failed (test_automatmul 164, _1d 82, _act 127, _act_fast 241,
      _ccl 49, _epi 118, _guard 22, _l1room 11, _l1s 81, _mlp 17, _raw 110; _glxmesh 142 skipped: Galaxy only);
      test_automatmul_kargs (device-free, sandbox) 7 / 7 with the guard and 7 / 7 with `K6=0`.
    - **L1S gather (forced decode K split).** The gather builder picks its own senders (up to 2 / 4 per band among
      the members, start-corner first). With `plan="gather:ks=2"` the second sender of each K part sits at its
      column's far corner and its tree wraps through the other K part's column: K6, on either NoC (the unfiltered
      price picked the activation on NoC0; with the filter every K-split BANDS variant is dropped, so the gather builds
      its default variant, NoC1). The hazard predates the guard (`K6=0` builds the NoC0 program, which breaks K6 too). The QB2 suite caught it at launch
      (`test_automatmul_epi::test_swiglu_sharded[gather_ks-*]`, 2 failures on febf18b2f2d). Fix (C++ `bands_program`
      gather path, `_pyref._l1s.program_gather`): when the bands' senders would break K6, every group keeps its
      start-corner sender only (S = 1); an explicit `S=` (s_force) is left as asked and refused at launch. Offline:
      1200 forced gather structures (P 1-3, cs 1-2, ks 1-2 on the L1S signatures, M 1-32) build no violating
      program; no auto pick changes (the auto gather plans never had a violating sender set).
    - **Fabric multicast (GCL `CCL_MC`).** `to_chip_multicast` routes one packet to several dies; each router's local
      delivery is the header's NocUnicast* write: no NoC broadcast on any die, nothing for K6 to check.
    - **Effect (offline, every sweep shape, Qwen 27B QB2 and Galaxy per-chip shapes, M 1-4096, DRAM / L1 I/O, L1S,
      ROWS-forced, epilogue and MLP signatures; QB2 anchors 7 and 6 and the 12 x 10 Galaxy grid):** 0 picks change and
      no current pick breaks K5 / K6 / K7 (`qwen38-mm-bw/fp_model/GRD_HANDOVER.md`). The filter drops only BANDS
      candidates that never won (counts in the handover). RELEASE_STATE's "0 overlaps in 238 BANDS picks" is now
      checked on every candidate and program.
- **K7.** A 1x1 loopback multicast to self hangs. [CAT NOC-16]
  - (GRD) ISA `NOC_CMD_BRCST_SRC_INCLUDE`: a broadcast whose rectangle holds only the initiator never completes
    unless it includes the source *without* path reservation, and with path reservation it can also stall other
    tiles' reserving broadcasts through that router (a P150 hit it; AIHWE-8727). automatmul's broadcasts exclude the
    source and reserve, so: every broadcast needs a destination other than its initiator, and the kernel's destination
    count must equal the receiving workers in the rectangle less the initiator (a mismatch never completes its acks).
    Checked by the launch check (above); `_bands.mc_rect_args` already drops self-only rectangles (F3).
- **K8. Flush before reuse.** Call `noc_async_writes_flushed()` before any of: [CAT NOC-16; K/wstream.cpp line 130-135, 195; K/astream_out.cpp line 225-227, 279; K/mm2d_in0_sender.cpp line 161; K/mm2d_in1_sender_writer.cpp line 612-617]
  - signalling a semaphore or valid word;
  - refilling a slot whose multicast or forward may still be leaving;
  - multicasting a flag after its data.
  - Data and flag may skip a barrier only when both use the same NoC and a static VC. [K/mm2d_in1_sender_writer.cpp line 609-611]
- **K9.** A kernel that issued non-posted atomics must barrier atomics and writes before it retires, or watcher reports a race (#53329, #53595). [K/mm2d_in1_sender_writer.cpp line 889-894]
- **K10. trid gotcha.** `noc_async_read_one_packet_with_state_with_trid` does not set the trid. Call `noc_async_read_set_trid` first, and again after every `set_state`. Otherwise the result is stale data or NaN, plus a fake ~2 us speedup. [CAT NOC-14; K/wstream.cpp line 155-157]
  - Trids 1..15 must be unique among in-flight blocks: `trid = blk % 15 + 1`. [K/wstream.cpp line 87, 154; K/mm2d_in0_sender.cpp line 76]
- **K11. Issue before barrier.** If an owner's chunk was not issued during read-ahead, issue it before its barrier. Otherwise the barrier sees nothing in flight and stale slot data goes out. [K/astream_out.cpp line 257-263]
- **K12. Credits are a sum over partners.** No partner may run more than one chunk ahead of the reader, or its credits stand in for a slow partner's. [K/wstream.cpp line 50-52; K/astream_out.cpp line 13-15]
- **K13. The generic_op program cache ignores per-core runtime-arg counts.** Segment lists are padded to `IN1_MAXSEG`, a define, so the count is part of the hash. [M2 line 404-412]
  - Seen as TT_FATAL "Index 30 > 30" followed by a hang (2D), and W4c's index 27 > 27. [DM s14]
- **K14. Two CB descriptors for one buffer index with different sizes overrun the next CB** (NaN). Hence one size per index. [RW line 161-163]
- **K15. No telemetry polling while kernels run.** It knocked dies off PCIe on exabox. Take AICLK from the kernel wall clock instead (§2.10). [BV2; BRIEF_MEASURE Safety]
  - 44 polling RISCs had no clock effect, so the rule is about safety, not accuracy. [CP s3]
- **K17. A 1D strip segment (one K row of one core's columns in one strip) is one read request and must fit one NoC packet (16 KB):** with the per-door VC map (AMM_IN1_VCMAP, default) it is issued by `noc_async_read_one_packet_*`. `_mode1d.candidates` drops pcn x tile bytes > 16 KB (bf8 pcn <= 15, bf16 <= 8). The vocabulary head 5120 x 62080 bf8 M=128 1D at pcn 27 hung p04t03 on its first call (N14, §2.18). [M; N14]
- **K16. Run discipline:**
  - one device process at a time (`flock /tmp/dev.lock`);
  - each case under a timeout ≤ 120 s;
  - reset after a timeout;
  - a second hang stops the run. [BV2; W9H "Device scripts"]

### 1.3 NoC links, routes, multicast

- One clock domain (AICLK) for every Tensix tile and NoC router. GDDR6 has its own clock. [BV2]
- **Links:** 64 B flit per cycle per one-way link. A 16 KB packet is 257 flits, so payload is 63.75 B/clk. [EXP F1; CAT NOC-1]
  - Latency: ~5 cycles into a router, ~9 per hop, ~5 out. Hops add latency, not bandwidth.
  - Each NoC has its own L1 port at ~60 B/clk, ~118 B/clk into a core from both. [CAT NOC-24, NOC-26; TT s2]
- **Routes** are fixed dimension-order on a 17x12 torus:
  - NoC0 goes east (+x), then south (+y);
  - NoC1 goes north (-y), then west (-x). [BV2; CB hops0/hops1 line 135-173; CAT NOC-2]
- **Path-reserved multicast** goes to the rectangle's start corner first (NoC0 = NW, NoC1 = SE), then fans out. [DM s3, s9A; CAT NOC-19; B line 131-138]
  - From the start corner: 256 + 14 + 16.06 × H cycles per 16 KB, where H is the span in hops.
  - From inside or the far corner, the reservation wraps the torus: 705-730 cycles for any rectangle (H = 27).
  - Two far-corner senders at once take 2.05-2.3x each. Start-corner senders do not interfere.
  - The ~18H (2 × 9 × H) model matches the 16.06H measured. At channel rate the slack per 16 KB is 89 cycles, so per-packet PR fits only up to ~5 hops. [EXP "What path reservation is"]
- **Linked, or no-PR non-posted:** 267 + 0.9 × D per further 16 KB (D = destinations, one ack each). Only the first packet reserves. [CAT NOC-21; DM s10.5]
  - Posted no-PR: ~268 at any fan-out. [CAT NOC-22]
  - An unlinked packet re-reserves every time: ~700 vs ~265 cycles. [DM s17.1]
  - Small packets (flag or semaphore, 1-4 KB): ~104 cycles each, so use ≥ 8 KB, best 16 KB. [CAT NOC-29]
- **Multicast across the DRAM column (x = 8/9) is legal.** Non-worker columns are not destinations; 0 mismatches in 30 cases. [DM s7; B program5 line 1090-1091] (CAT NOC-16 says the opposite; see §5.)
  - Rectangles may contain only workers. [B line 581]
- **Receiver contention:**
  - Another NoC's DRAM traffic landing in a multicast's receivers slows it 19-30 % (MC_RECV_SLOW). [DM s4, s10.8; TT s2]
  - Weight readers are not slowed by a landing multicast (0 %). [DM s10.8]
  - The sender's own read responses landing during a multicast's data phase cost ~30 cycles per 2 KB page (= 2048 / 64, the flits share its link). [C2 line 911-917; R2 W8 item 2]
- **Disjoint multicasts, or two NoCs into one core, are independent.** 2D with 11 NoC0 columns + 20 NoC1 half-rows reaches 1187 B/clk (default) / 1745 (linked). [CAT NOC-24]
- **Column-0 NoC1 DRAM-return cap:** 177-182 B/clk at 10 rows, 164 at 8 rows. [DM s5, s10.3; C2 line 58-60, 515-522; CR "staggered"]
  - A second column adds nothing: 174 total.
  - NoC0 caps a column at 73-83 B/clk.
  - The caps are constant in B/clk across AICLK (1.35 vs 0.976 GHz).
- **Row-0 2D in1 readers:** 218-238 B/clk aggregate at Nt ≥ 64, i.e. 20-22 B/clk per reader. [DM s2 run B; DM s10C]
  - Modelled as 30 GB/s per reader with no aggregate cap: 346 GB/s from 11 bf16 readers did not bind. [C2 line 74-82]
- **Write/read arbitration on NoC0** depends on which stream was established first. [DM s8, s13]
  - Reads first: NoC0 writers starve 10-12x (22-27 B/clk). All-NoC1 writers keep 136 B/clk.
- **Flow control:** 16 semaphores per core. [CAT NOC-17]

### 1.4 DRAM channel

- 8 GDDR6 channels at 16 Gbps, 64 GB/s nominal each. [CAT DRM-1; EXP F4]
  - Measured limit: 46.9 B/clk = 63.3 GB/s per channel. Best aggregate 509.5 GB/s. [DM s10.6; CAT DRM-2]
- **Request size:** 4 KB and up reach full rate; 2 KB = 0.99, 1 KB = 0.93 (with 4 readers). [DM s10.6; K/wstream.cpp line 94-98; R "Weight layout" line 101-114]
  - wstream still issues 16 KB pieces: "below 16 KB lose 10-25 %". (§5 C14 covers the conflict.)
  - A DRAM-sharded weight with 1 KB rows is 1.4-2.4x slower. **ISR (2026-12-04): that was wstream's issue loop (6-7
    divides per request, ~238 cycles), not the channel; with the division-free row loop 1-2 KB rows stream at
    44.7-45.5 B/clk per bank with 4 readers (§2.25).** More than 4 readers per bank at <= 1.2 KB: ~32 cycles per
    request at the door (§2.25 T_RESP_MIN).
- **Channel occupancy per request:** REQ_A ~5 cycles (4-10) + bytes / 47 B/clk. [DM s2 run A, s10.6, s16.2; CB line 273-275]
  ISR: weight reads use REQ_A_RD 0.5 (s10.6 endpoint-row readers); the 5 stays for writes (§2.25).
- **Full-rate stream:** one channel needs 47.4 B/clk at 1.35 GHz, 74 % of a link. [EXP "The budget"; BV2]
  - Two full channels never fit on one link (94.8 > 63.75); measured 31-32 each.
  - One channel through one port needs f ≥ 1.004 GHz.
- **BANK_PORT_RR (W9):** the endpoint serves its router's row input and column input in turn, one request per turn. Readers behind one input take turns. [DM s17.3; CB line 369-374; RB s15 item 2]
  - NoC0 reads enter by the row only from the endpoint's own row. All NoC1 reads enter by the row.
  - Bank 5 with 2 row + 6 column readers: 31.5-32.0 / 64.2-66.0 us measured, vs 33.0 / 66.0 by the rule.
- **VC = bank & 3 matters.** With every reader on VC 0, bank 6 drops to 39.7 B/clk. [DM s17.3]
- **Placement:** placement-blind spread costs 17-25 %; readers in bank rows reach 450 vs 343 GB/s spread. [CAT DRM-9, DRM-10]
  - NoC1 readers outside their endpoint row are path-bound at 19-26 B/clk per channel. [DM s2 run A; CB line 278; LG reducible #10]
- **Writes:** cap 205-260 B/clk whatever the NoC assignment. It is DRAM-side, ~30 B/clk per channel. [DM s1, s13; CB line 262-265]
  - L1 writes: 680-720 B/clk.
  - Round trip: 389 + 47.4 × st (DRAM), 373 + 50.1 × st (L1) cycles.
- **Interleaved page p = k·Nt + n** lives in bank p % 8. [R "Plain ttnn weights" line 442-458; B _wrap_interleaved line 411-435; CAT DRM-16]
  - When Nt % 8 ≠ 0, a column changes bank every K row. In-place reading of an interleaved weight therefore needs N % 256 == 0.
- **Activation pages share the weight's channels.** attn_70b_tp4 M=64: DRAM input 46.8 vs L1 43.1 us. [M1 line 183-186]
- **Row-11 collision (tt-metal default):** since PR #26053, channel 4's west-bound data wraps along row 11 into channel 0's link. Demand is 73.3 B/clk on a 63.75 link, so tt-metal's interleaved read runs at 87 %. [EXP "Fixing tt-metal's interleaved read"]

### 1.5 L1 and CBs

- **Capacity:** L1 is 1536 KB per core. The CB region starts at 0x1b480 (~109 KB), leaving ~1427 KB. [CAT L1-1, L1-2]
  - CB integrity was verified at 512-1400 KB on all 110 cores. [CAT L1-3]
  - The old "CBs above ~930 KB corrupt" claim is wrong. The cause was an output ring that was not a multiple of its 5-tile push. [CAT L1-4]
- **CB contract:** the ring size is a multiple of every push/pop size, and no consumer window straddles the ring end. Only watcher or debug asserts check it. [CAT L1-5; B shape5 line 636-637, width_rings line 908-926]
- **L1 placement:** CBs must stay below the lowest L1 tensor. tt-metal refuses to launch a program whose CB region reaches the lowest allocated L1 buffer. [HW l1_cb_room line 357-365; I _cb_room line 181-198; R "L1 room" line 238-242; R18]
  - L1 buffers are allocated top-down, at one address across all banks.
  - CB room = allocator base up to the lowest L1 buffer, minus the output about to be allocated, rounded down to 16 KB (CB_ROOM_STEP).
  - Allocate persistent L1 tensors before trace capture.
  - Seen: ROWS shared_fused M=4096 with L1 I/O needed 1,420,448 B of CBs against 1,241,984 B free. ROWS now sizes its CBs inside the room. [RW line 59-63; R18 "What is new"]
- **1D:** CBs and semaphores must cover the whole multicast bounding box, because the multicast lands at the same address in every core. [M1 line 806-815]

### 1.6 Tiles, Dst, FPU

- **Tile bytes:** bf16 2048, bf8_b 1088, bf4_b 576, fp32 4096. 8x32 bf16 = 512 B, 16x32 = 1024 B. [CAT L1-9; HW TB line 12]
  - The BH DRAM read alignment is 64 B. CB pages are padded to 64 B, and 2D asserts `in1_tb % 64 == 0`. [M2 line 178]
- **Dst:**
  - fp32 full sync: 8 tiles, so the Dst path needs m_r × w ≤ 8, else spill.
  - Half sync: 4 tiles, so 1D/2D subblocks need h × w ≤ 4.
  [CAT CMP-11, CMP-12; B line 114, 615; K/compute.cpp line 6; M1 line 270-277]
  - Full sync serializes pack with math. [CP s5; RB s1]
- **fp32 spill on 8-row tiles gives wrong results** (not root-caused), so th is forced to 16 when spilling. [CAT CMP-20; B shape5 line 603-604]
- **MVMUL:** 16 / 32 / 64 cycles per 32x32x32 pair at LoFi / HiFi2 / HiFi4 (= rows/8 × 4 faces × phases). [CAT CMP-2; HW line 33]
  - MVMUL works on 8 rows, so M=1 costs what M=8 costs. [CAT CMP-19]
- **Unpack:** 128 B/cycle for bf16 and bf8, 64 for bf4. The old 64 B/c for bf16/bf8 is refuted. [CP s7; DM s10.7; TT s2]
  - SrcA unpack of one weight tile is ~16 cycles in any format, which is the LoFi floor.
  - 8/16-row activation tiles are unpack-bound at 16-17 cycles per pair. [HW line 16-19, 29-50; K/mm_fast.h line 10-12]
- **LLK:** the weight is unpacked once per pair only when the subblock is at least as wide as tall. Hence sbw ≥ sbh, and the mm_fast row loop only when sw ≥ sh. [K/compute.cpp line 10-11, 93-95; K/mm2d_compute.cpp line 73-78]
  - With sw = 1 the activation is re-unpacked for every pair: +4.5 (bf16), +6.9 (bf4), +11.9 (bf8) cycles per pair at LoFi. [CP s7; HW line 36]
- **tt-metal 2D:** the subblock needs h == 1 or w == per_core_N. [CAT TLM-9]
- **Incoming NoC writes** cost compute +90 cycles per K block (+100-110 with 2 streams). [CP s4; CB C_BLK_NOC line 272]
- **Unpacker config contexts:** write start addresses only into the idle one of the two contexts. [K/mm_fast.h line 110-112]

### 1.7 SFPU

- **One SFPU per core:** 32 lanes, one issued instruction per cycle from whichever TRISC issues it. [R "Floor and gaps" line 324-325]
  - The cycle after an SFPSWAP takes no SFPU instruction.
  - SFPLOADMACRO co-issues only from 4 templates with fixed operand registers. [R line 329-331]
- **Geometry:** one SFPU row = 4 tile rows × 8 columns. A tile is 32 SFPU rows; faces 0-1 are 16 rows. [HW line 205-207; K/amm_act.h line 22-25]
- **LReg 11** (the SFPI compiler's −1.0) is borrowed during erf gelu and restored. Safe only because the compiled sequences were checked not to read it. [K/amm_act.h line 357-369]
- **SFPU power is far below FPU power.** Counting SFPU cycles as TDP activity doubled the modelled price, so they are not counted. [HW line 288-289; C2 line 1056-1058]

### 1.8 Clock, TDP, throttle

- **Limits:** AICLK max is 1.35 GHz. The TDP limit is 125 W per die (chip vcore power), and that is what binds (ASIC 47-58 °C vs a 90 °C limit; TDC 150-185 A vs 320 A fast / 400 A filtered, the table's 500 clamped to 400). [CAT CLK-1, CLK-5, CLK-8; SRC_AUDIT row 58]
  - Throttle starts within ~0.4 s of sustained load. [CAT CLK-9]
- **AICLK floor 0.800 GHz (CLK, 2026-11-26).** The p300c firmware never sets AICLK below `asic_fmin` = 800 MHz: every
  p300c table (P300C_L and _R, bundles 19.2-19.17) says 800, `aiclk_ppm.c` clamps the target to >= fmin after the
  limit arbiters and caps fmin itself at 800 (AICLK_FMIN_MAX), and no TDP controller can wind below it. A load still
  above 125 W at 800 MHz stays there, above TDP: the kernel-NOP throttler that could slow it further
  (`kernel_throttler_at_floor_en`, 19.12+) is off in every p300c table. Per board in form (fw_table), 800 on every
  p300 variant. [D: tt-zephyr-platforms spirom_data_tables, lib/tenstorrent/bh_arc/aiclk_ppm.c, throttler.c; tt-regen-spec
  hw/blackhole/perf.yaml; §2.10]
  - A probe within ~2 % of 0.800 reads the clamp, not a TDP equilibrium: a deeply clamped load reads 0.800 (CP s12
    FASTBLK), and the 1 ms DVFS loop dithers above the floor (p01t01's 110-core points 0.806-0.815, fw 19.6 with TDP
    gain 0.2; 19.8+ use 0.015 + derivative 0.1).
- **Clock under load:** bf8 LoFi 1x4 runs 1.349 / 1.213 / 1.014 / 0.900 GHz at 32 / 55 / 88 / 110 cores (p03t06). [CP s2]
  - FASTBLK duty 0.89 lowers that to 0.800 on p02t05: on the clamp. [CP s12; §2.10 CLK]
- **Power is data-dependent.** Zeros never throttle; uniform inputs clock +6.9 % above randn. Benchmark with randn: activation × 0.5, weight / √K. [CP s2; BV2 rule 5]
- **Traffic draws on TDP:** −1.2 % AICLK per 100 GB/s of DRAM reads, i.e. 0.022 busy core-cycles per DRAM byte and 0.011 per NoC-only byte. [CP s3]
- **Power per busy cycle rises with FPU duty** at LoFi/HiFi2 and saturates at HiFi4 (DUTY_K). [CP s9, s12; C2 line 176-178]
  - The power-ratio clock model (pr 1.35 / 1.21 / 1.11) is refuted. [CP s2]
- **Dies differ in contour shape, not only scale.** [R2 W8, W11 item 1; CC line 6-8]
  - p01t01 at 110 cores is 11-12 % below p03t06 (bf8 LoFi 0.799 vs 0.900). At 32 cores they agree.
- **Session drift:** the same die ran 4-5 % slower in the afternoon. [CP s9]
- **Cold start:** a cold die reads +0.3..+2.2 % fast, growing with core count, so calibration warms up for 2 s. [CC line 377-379; W7H W11]
- **Firmware throttle steps:** sustained times locked to multiples of 83.07 us, or ~41.5 / ~50 us on some dies, are the power loop, not the kernel. They are excluded from every comparison. [CAT CLK-19; R17, R18 pitfalls; LG Headline]
  - The mechanism is a hypothesis (12 × 83.07 = 1 ms DVFS tick).
- **(GLX) BH Galaxy chips under a site cap.** The exabox Galaxies cap every chip at 75 W (`hwmon power1_max`; firmware
  table 130 W): from ~88 busy cores up a chip runs on the 0.800 GHz floor at every precision. After load starts the
  firmware reaches the floor in 75-110 ms, but approaches an equilibrium above it over ~0.6 s (step proportional to the
  power error): contour probes must outlast that and start from equal states (§2.21). [M; GLX]
- **The wall clock ticks at AICLK.** f = Δwall / Δhost over two run lengths is a telemetry-free reading, ±0.3 % run to run. A fixed loop costs 6026.0 cycles at both 1.35 and 1.02 GHz. [CP s1]

### 1.9 Grid, harvesting, mesh

- **Every QB2 die has the full 11x10 = 110 worker grid.** [DM s16, header; CAT NOC-2; CB standard_coords line 63-66; NRN 1]
  - Translated x = 1..7, 10..13; rows 2..11. DRAM columns are at x = 0 and 9 (x = 8 has no workers).
  - "90 cores" was only the release pull-relay plan's core count on some harvest patterns (die 2: 12 relay groups). It is never a die size. [NRN 1; RB s14; DM s16]
  - "100 cores" is the anchor-6 decode bounding box, not a die size. [RB s0, s8]
- **Harvesting** removes physical columns only, so translated row = physical row. The east DRAM anchor column (6 or 7) is the only per-die geometry input. [CB line 44-51, 105; RB s0; H10 "Tools"]
  - Anchor 6 → missing physical columns (7, 14, 16): p04t03, p03t08, p03t06 d1-d3.
  - Anchor 7 → (14, 15, 16): p03t06 d0.
  - Logical x = 7 can sit physically east of the east DRAM column. Probe each die. [CAT NOC-20]
  - (N9) The anchor does not identify the harvest: measured dies p01t01 phys x {1-7, 10, 13, 14, 15} (anchor 7), p02t03
    {1, 2, 3, 5, 6, 7, 11-15} (anchor 6), p02t05 {1, 3, 4, 6, 7, 10-15} (anchor 5), from ENABLED_TENSIX_COL in UMD's bit
    order (§2.18 N9). Offline pricing takes `die=`. **Since HRV (§2.26) the live planner prices and places on the
    probed columns (WeightLayout::phys_x); the anchor rule is only for records without them.** [M; N9; HRV]
- **(GLX) BH Galaxy chips have 12 x 10 = 120 workers** (one disabled Tensix column, not two; dispatch keeps one column as
  on p300c); translated x 1-7, 10-14; DRAM anchors and doors as p300c (§2.21). [M; GLX]
- **Mesh:** one SPMD program on every die. All dies must share the logical-to-NoC map (checked; otherwise NotImplementedError). [HW probe_coords line 434-442; R line 71-74; R17 Mesh]
  - The program is built from one die's anchors: correct everywhere, but not per-die optimal. [RB s14; DM s16]

### 1.10 Dispatch

- **Traced floor:** 1.56 + 0.0342 × cores us (3 kernels); 3.23 + 0.0384 × cores (the program_2d shape). [DM s6; C2 line 45-48; CB line 254-257]
  - Op time = max(floor, T_run + 1.3-1.7 us).
  - Extra kernels or core groups cost 1.4-2.1 us. Core ranges and runtime args are free (T_RANGE refuted).
  - §5 C10 covers the conflicting "~1.25 us per range".
- **Untraced calls** cost 11-12 us of host time on one die and 15-19 us on a 1x4 mesh, after the first call per call signature (ttnn.linear: 8 / 10.5-11 us). The release cost 580-680 us (§2.16). [O1 §2.16]
- **Per-launch dispatch and the trace replay boundary (TRC, §2.18 TRC):** dispatch_d writes each program as one
  multicast + barrier round trip per config destination and per kernel-group rectangle (plus each rectangle's binaries
  when they are not resident in the 69 KB kernel-config ring), while the previous program runs; in-replay: BANDS 2.1 k
  cycles, 1D near / 2D 6.3 k, 1D rows 11.1 k (`_cost2d.dispatch_cyc`). Each trace replay pays its first program's whole
  dispatch with binaries + a reset handshake serially (E, `_cost2d.replay_cyc`: BANDS 4.5 k, 1D 11-21 k): once per
  replay, so a model's trace does not see it per call; the contract's 10-call protocol carries E / 10.
  **FLR (§2.27):** in a model's trace the binaries are re-sent every call, so the 1D / 2D period's floor is the dispatch
  WITH binaries (`disp_bin`: 1D near 9.7 k, rows 17.6-19.6 k, 2D four groups 9.7 k cycles); rows next to dispatch-bound
  ops measured 31 us per call (P 13.1).

## 2. Design decisions

### 2.0 Planner architecture

- **Pricing rule:** every candidate is priced by a first-principles, mechanism-level simulation, and the cheapest runs. There is no run-time tuning. [R line 116-136; M2 line 22-26; BV2 rule 1]
  - Removed fitted terms: CAL_2D, OVERLAP, MID_OVERLAP / MID_OV / MID_C, the decode cal table, pair_overhead, FIXED_US, MID_FIXED_US, BLOCK_US, LLK_CYC, SPILL_CYC, PAD_US, MCAST_RA_GBPS, the ×0.92 link factor. [R17 "What is new" row 1; RB s2-3]
  - When the planner mis-picks, find the missing mechanism; never fall back to an older model. [BV2 rule 2]
  - Fitted or assumed residue still in the tree: T_START 0.2 us, MC_RECV_SLOW ×1.2, MC_CONFLICT_K 1.04, MC_RR_SPLIT_K 1.17, IN1_PACED [A], MC_RESP_Q / MC_RESP_PG. [§5 C11; DESIGN_GAPS]
- **Search:** branch and bound on a valid lower bound (compute, streams and writer at the highest clock the TDP allows). It gives the same pick as exhaustive search. [B plan line 841-882; CB lower_bound line 1200-1274; C2 line 28-31, 1335-1356]
  - Planning time on 454 points: median ~50 ms, worst ~175 ms. [R line 155-159]
- **Ties:** TIE = 5e-4, the clock solve's resolution, decides by measured preference. [B _vpref line 78-85; C2 line 1303-1312; M1 line 498-503]
  - BANDS: onerect > split > aside, then activation on NoC1, then spread over compact.
  - 2D: amm in0 sender below HiFi4, tt at HiFi4, then fewer cores.
  - 1D: tt sender, 2 in1 slots, blind placement, then fewer cores.
- **Clock:** AICLK is solved self-consistently. f = contour(busy core-cycles/s), with busy = cycles × DUTY_K(precision, FPU duty) + 0.022 / DRAM byte + 0.011 / NoC byte. It is solved by regula falsi, 3-6 simulations. [C2 line 25-26, 278-324, 354-385; CB estimate_plan line 1277-1293; CP s2, s3, s9, s12]
- **Caching:** plans per (M, th, force, cb_room, io, epilogue, env switches); programs per (mode, P, cs, ks, th, buffer types, cb_room, variant, epilogue, placement switches). Later calls only patch addresses, so the op is traceable. [B plan line 805, _programs line 1279-1353]
- **Validation tool:** ab_check orders measured plan pairs against the model. Acceptance criteria are counts of wrong-ordered pairs and rms log error. [W9H; W10H; RB s15-16]
- **Behaviour changes ship behind an env switch** (default = current behaviour) until measured. [BRIEF_PHASE2; R18 Switches]

### 2.1 Mode selection

Dispatch rules:

| Rule | Why | Evidence |
|---|---|---|
| Sharded input, sharded output or `plan="gather…"` → L1S (`_l1s`); otherwise the interleaved planner | Sharded tensors are read and written in place, without conversion | I _matmul line 296-305 |
| M ≤ 32 → BANDS only | Decode reads every weight byte once at channel rate in P=1, which no other mode reaches | B line 869; R line 165 |
| BANDS only up to M = 256 unless forced (BANDS_MAX_M) | No BANDS measurement above 256; the model already runs 5-15 % fast at M = 64-256 (M=128 median 1.155) | B line 71-75; RB s11 |
| 2D, 1D and ROWS are priced after the first BANDS candidate and bound the rest | Pruning | B line 870-875, _plan_others line 774-790 |
| Keep 2D when its single-chunk config has pcm = pcn = 1 (narrow N at M = 64), unless the BANDS pick is a K split (QKV) | BANDS model prices qsa_kv / shared_fused M=64 P2 at 9.2 / 7.8 us, measured 9.3-9.9 / 12.2-13.6; 2D measured 8.8-9.1 / 8.3-8.9. K splits there are priced within 7 % (qsa_kv M=64 k8 7.46 / 6.95 L1, 7.84 / 7.79 DRAM) and beat 2D (8.00 / 8.65) | B plan; RB s11; §2.18 QKV |
| 1D for M = 33-512 (Mt 2..16), default ON (`AMM_1D=1`) | Same-die A/B on p04t03, 144 points: 13 picks changed, −3.4 % on them, 11 faster (0.92-0.98x) | M1 enabled line 81-91 |
| ROWS only when Mt ≥ cores and the weight and activation are resident | One M row-group per core; no handshake | RW shape line 37-67 |
| 2D not considered at M ≤ 32 | See DESIGN_GAPS | GP s4 |

### 2.2 Weight layout and `prepare_weight`

- **Strips (default):** 32 strips (8 banks × 4), widths q or q+1 tiles, no padding. Each strip is one contiguous K-major range (HEIGHT_SHARDED [8·T·32, 32]). [B docstring line 7-9, __init__ line 286-337]
  - Every K row of a 2D segment is one contiguous read. [M2 line 4-11]
  - Columns are dealt bank-interleaved, so one 2D core column's N range spans several banks. [B line 287-289; R line 41-42]
- **tt-metal's DRAM-sharded layout** (WIDTH_SHARDED, N padded to 8 shards) runs the same kernels, one read per K row. Only a ttnn tensor already in that layout is accepted now, read in place (`_wrap_dram_sharded`); the torch conversion `prepare_weight(layout="dram_sharded")` was removed 2026-11-25 (§3). Measured vs strips with that conversion (QB2, 2026-11-10): [B _init_dram_sharded line 364-389 (removed); R line 92-114]
  - prefill equal; decode +0-5 % with ≥ 4 KB rows;
  - bf4 2.3 KB rows +25 %; 1 KB rows 1.4-2.4x; mid-M P=2 +2..+30 %.
  - Recommended only for sharing with ttnn.linear at bf8/bf16 with ≥ ~128 columns per bank.
- **Plain ttnn weights are read in place** (WIDTH_SHARDED, or interleaved with ⌈N/32⌉ % 8 == 0: the padded N tiles are a multiple of 8, so N = 225-256 passes; `_bands.py` interleaved wrap, the `Nt % NUM_BANKS` test) and cached by buffer identity. [I _raw_weight line 205-231; R17 Weights]
  - Cost vs strips: decode and mid within ~4 %; 2D prefill +3-5 % at M=256, up to ~20 % at M=2048, because each output subblock lands in one bank.
  - Default fidelity is HiFi2 (ttnn.linear's default for bf16).
- **Interleaved with ⌈N/32⌉ % 8 ≠ 0 raises** and points to prepare_weight. A hidden cached conversion was rejected: [I prepare_weight line 128-141; R line 453-459]
  1. it silently doubles DRAM;
  2. a cache keyed by buffer address goes stale and gives wrong results;
  3. the explicit fix is one line.
- **K order:** always natural. The opt-in "bank_major" order (applied only if Kt % 8 == 0 and the busiest bank read in < 4.5 us) was removed 2026-11-25 with `prepare_weight(k_order=)` (§3 "Pure bank-major K order"); `k_order()` returns range(Kt) and leaves kt8 = kr = 0. [B k_order]
  - Natural keeps the contiguous shard runs an L1-sharded decode activation reads.
  - Bank-major made a DRAM-interleaved activation one request per bank instead of ~70 cycles per tile (historical).
- **SwiGLU** (`prepare_weight(..., swiglu=True)`): gate/up tile pairs interleaved in tt-metal's `prepare_for_fused_swiglu` order. Every strip, column-split slice, DRAM shard and 2D/1D core block holds whole pairs (even widths, even pcn, subblocks and N chunks). [R line 390-401; GP s3]
- **Mesh** (`mesh_shard_dim`): 1 = column-parallel, 0 = K split, None = replicate, or a list of per-device weights. [I line 60-163]

### 2.3 BANDS (decode and mid M; `_bands.py`, `_cost_bands.py`, `wstream.cpp`, `astream_out.cpp`, `compute.cpp`)

**Geometry**
- **Bands:** the grid is cut into P row bands. Band i computes M-slice i (m_r = ceil(Mt/P)), with one core per strip. [B docstring line 11-14, layout line 505-586]
  - Space searched: P = 1..10; cs ∈ {1, 2, 3}; at P = 1 every ks dividing Kt up to the grid's rows (`_bands.ks_choices`; was {1, 2} until QKV, §2.18). Tiny tiles only at P = 1. [B line 67-70, 847-859]
  - A column split that splits no strip is skipped: same cores, smaller requests, never faster.
- **Decode readers (P = 1, cs = 1):** tt-metal's optimal worker per bank plus the next 3 cores east in the same NoC row (endpoint_row_readers). [B layout line 521-524; HW line 453-468; EXP "What automatmul does"; CAT DRM-10]
  - Why: responses stay on that row, and each bank's full stream stays on its own links.
  - Endpoint-row readers reach 450 vs 343 GB/s spread.
  - BANK_PORT_RR shares are priced per reader (`port_share`, `phase_finish`). [DM s17.3; W9H]
- **Compact decode** (one 4-column block west of the middle DRAM column) is offered and priced against spread. [B line 525-531, 928-933; RB s4]
  - Gain: one rectangle with no idle cores. Cost: link/bank load 1.22-1.47.
- **P > 1:** greedy per strip over the band offset, minimizing (NoC0 hops to endpoint, row, x). The reader is the member nearest the endpoint. [B line 544-564]
- **Program on the logical bounding box,** with extra cores exiting at once. [B program5 line 970-975; L line 176-181]
  - Why: dispatch is per core range. On p03t06 the members' union was 2 ranges per kernel: qsa_kv M=32 9.6 vs 7.8 us.
- **One cb_in1 and one compute binary for both strip widths.** Per-width binaries split the program into 28-39 core ranges, costing more than the decode kernel. [B line 984-987; K/compute.cpp line 12-14]

**NoC assignment**
- Weight (wstream) on RISCV_1 / noc_w; activation (astream_out) on RISCV_0 / noc_a. They are always opposite NoCs (K1). [B noc_pair line 950-953, program5 line 1165, 1181]
- Default: weight on NoC0, activation on NoC1. The swap is priced per candidate. [B variants line 672-699]
- Never both on NoC0 (K4: 30-60 % slower). Keep weights on NoC0: NoC1 weight readers are path-capped at 19-26 B/clk. [R line 181; LG reducible #10]

**Weight stream (wstream.cpp)**
- **Reading:** each strip is read once, in K blocks into a ring, and unicast-forwarded to P−1 partners with credit flow control. With a K split, each band reads its own K part. [B docstring line 16-17; K/wstream.cpp line 4-12]
- **Pieces of 16 KB;** up to 8 requests in flight; VC = bank & 3; stateful issue; row-strided source for dram_sharded / column split. [B program5 line 1048-1069; K/wstream.cpp line 94-98]
  - ISR (2026-12-04): a row-strided strip with rows <= 16 KB and no slot padding issues its block's rows from running
    offsets (`fast_rows`, 32 cycles per request); the generic piece loop costs ~238 cycles per piece (§2.25).
  - VC = bank & 3 is justified by DM s17.3 (§1.4). BSM (2026-11-26): it puts banks 0 and 4 (doors on row 11) on one VC; (bank & 3) ^ (bank >> 2)
    measured -4.7 % on the head, +1.1-1.5 % on k16k M=64 P1c1k2, neutral elsewhere (§4 BSM-3). Depth 8 has no recorded evidence (DESIGN_GAPS B1; Little's law: a reader at 4 per bank needs ~12 B/clk × ~1.75 k cycles loaded latency ≈ 21 KB in flight, and 8 blocks hold 32-128 KB, so depth does not bind).
  - **Stateful issue: kept (the only issue since 2026-11-25, S2; the plain-read alternative is in §3), measured neutral (K1, TTOP p02t03, 2026-11-24, traced, 2 reps).**
    - Price: it saves ~5 register writes, ~10-15 cycles per 16 KB piece. A piece costs ~1.4 k channel cycles per reader at 4 readers per bank, with 8 blocks in flight, so the issue is hidden. Predicted < 0.5 %.
    - Measured stateful 1 vs 0: ff2_8b M=1 70.58 vs 70.79 us; qkv4k M=1 56.48 vs 56.48; gdn_inproj M=1 47.64 vs 47.62; ff2_8b M=128 P2 89.79 vs 89.87.
    - The activation-stream loss (§3) does not carry over: those were 2 KB pages regrouped by bank, these are 16 KB pieces in the same order.
  - BSM2: a bank's readers share its door by request arbitration (round robin per router input once the door's
    backlog reaches their injection routers: route order, nearest first; §2.18 BSM2, §4 BSM2-1); not priced.
- **Chunks:** Gw = blocks fitting 48 KB per handshake, because each credit/write/valid round costs ~0.5 us. Resident (D == NB) means no credits. [K/wstream.cpp line 12, 186-188]
- **Flush before refill only when not resident.** Flushing a resident strip made every read wait: gdn_out M=64 P=2, reader 13.2 us for 9.9 us of DRAM. [K/wstream.cpp line 130-135]
- **Partner slots:** at most 7 (`WSTREAM_PARTNER_SLOTS`, runtime args 7..13), so P ≤ 8. A plan needing more cannot be built, and the planner refuses it. [B line 88-103; K/wstream.cpp line 15, 77; L line 228; RB s14 "Buildable P"; NRN 7]
- **Forwarding costs** ~370 cycles per partner per 16 KB, serial on the reader's RISC. A forwarding reader's next chunk arrives no earlier than its last forward's end + 811 per 16 KB. [DM s9B, s10.11; CB line 282-297]
  - Reproduces s9B P = 1-4: 1394 / 1394 / 1551 / 1921 vs 1387 / 1390 / 1534 / 2086.

**Activation stream (astream_out.cpp)**
- **Senders:** chunk c belongs to sender c % S, with one valid semaphore per sender and up to 4 chunks of read-ahead. [K/astream_out.cpp line 5-12, 97-102]
  - Several senders because one reached only ~15-30 GB/s per rectangle pair.
- **Group form per band (priced):** [B line 1089-1109; DM s7]
  - "onerect": one rectangle across the DRAM column, the default on ties. Crossing measured 666-740 cycles per 16 KB.
  - "aside": two side rectangles at once, 540-608.
  - "split": one sender, sides in turn, 1101-1275. Only via AMM_ONERECT=0.
  - Onerect gain, R17 / CR 5: up to −17 % at M = 64-128 (gdn_inproj M=128 38.3 → 31.9 us).
- **Sender at its NoC's start corner** (`AMM_ACT_CORNER=start`, the default in code). [B act_corner line 142-145, start_corner_order line 170-177; R line 575-596]
  - Why: far-corner PR multicasts wrap the torus and serialize (§1.3).
  - Evidence: W1, p03t06, 70+ points; 4-48 % faster on every NoC1-activation plan, never slower beyond +0.3 %. k16k M=64 64.6 → 50.8 us; bf16_hifi2 M=256 67.4 → 51.9.
- **Sender count** (`act_senders`): [B line 118-128, 1080-1086]
  - 1 for P ≤ 2 with 32-row tiles (a second sender's multicast contends);
  - 2 for 8/16-row tiles (page-issue bound);
  - 4 for P ≥ 3 and for L1-interleaved input with P ≤ 2 and NB ≥ 8 (one read per tile makes one sender issue-bound: qsa_kv M=1 8.06 → 7.48 us; K = 1024 slower);
  - 1 for a ring (non-resident). [LG reducible #14 measured 2 ring senders −17 % on k16k M=64 L1 forced P2 on the Nov 17 code; N9 (exabox 234315b) found none on the current tree: §2.18, §3. `AMM_RING_SENDERS` removed 2026-11-25]
- **Chunk cap (acap)** by the strip / slice byte ratio: [B line 1072-1079]
  - < 0.6: 64 KB (32-row tiles) or 128 KB (8/16-row);
  - ≤ 1.5: 64 KB;
  - otherwise 32 KB.
  - Evidence: M=32, 64 KB beat 128 KB (7.5 vs 8.2 us).
- **Linked multicast per chunk and rectangle;** reads only outside the run (K2). [RB s11; K/astream_out.cpp line 290-302]
- **W9 RA2:** re-issue the read-ahead right after the multicast closes. k16k M=128 P2 83.07 → 71.30 us (−14.2 %); gdn_inproj M=256 cs3 −2 %; others ±0.5 %. [DM s17.7; W9H "Round 3b"]
  - The full test suite was not run on it, and RA2 loses 3.4 % on ff2_8b M=64 P1 (§4). [DM s18.6; W10H]
- **KT8 bank-major order** with DRAM input: one request per bank per K-block row. [K/astream_out.cpp line 51-55]

**Blocking and compute**
- **K block:** the largest divisor of Kt with weight block ≤ 16 KB (one DRAM request) and activation block ≤ 32 KB. [B shape5 line 612-613]
- **Spill** when m_r·w > 8 or ks > 1. The packer accumulates fp32 partials in L1 (exact adds, no reload) and copies out once. [B line 615; K/compute.cpp line 4-9]
- **Rings:** resident (= NB) preferred, else the deepest of 8 / 6 / 4 / 3 that fits the budget. KCB = the largest divisor of NB with c·kb ≤ 32 K rows that divides the ring depths. [B shape5]
  - **Budget 1400 KB (`AMM_BANDS_L1`, default since K1 2026-11-24; was 900).**
    - The hard limit is the CB room: allocator base 0x1b480 up to the lowest L1 buffer, ~1427 KB on an empty L1 (CAT L1-1, L1-2), measured per call by O1's _cb_room (§2.16).
    - 1400 KB is the size CAT L1-3 verified on all 110 cores, and the 2D / 1D / ROWS budget. The 900 KB came from the refuted L1-4 belief.
  - **The extra room goes to the activation ring only.** Above 900 KB a shape may deepen the activation ring or make it resident. The weight ring keeps its 900 KB depth unless the activation becomes resident too (shape5 `d_small`; `AMM_BANDS_L1_WRES=1` lifts this, experiments only).
  - Both shapes are priced: variants get an `l1b: 900` twin when the shapes differ, and ties keep the 900 KB shape
    only where the full shape is the resident-weight-next-to-ring-activation pair below (R1, `_bands.l1b_tie`), or where
    the full shape's resident activation writes DRAM output while its weights stream and the twin's ring is <= 3 laps
    (R2, `_bands.wr_tie`); else the full shape: §2.18 R1, R2.
  - A/B (TTOP p02t03, traced, randn, PCC unchanged, 2 reps within 0.1 %), 900 → 1400 KB:
    - Resident activation: k16k M=64 P1c1k2 48.62 → 44.43 us (DRAM), 45.46 → 40.60 (L1); attn_70b_tp4 M=128 59.0 → 56.0, 57.0 → 53.0; sq4k M=128 (1D → BANDS P1c2k1) 47.68 → 43.00.
    - Deeper activation ring (Da 6 → 8, cs3 → cs2): ff1_8b M=128 L1 146.6 → 142.1.
    - **Resident weight next to a ring activation, slower:**
      - ff2_8b M=128 P2 pinned (same variant; only D 8 → 64, Gw 2 → 3) 89.8 → 93.8 (+4.4 %), L1 +3.8 %;
      - ff1_8b M=256 P1 (D 8 → 64, Da 8, cs2 → cs3) 173.9 → 192.0 (+10.4 %), L1 +6.7 %;
      - qkv4k M=256 P2 (D 8 → 64) −0.4 %.
  - **Mechanism of the loss** (hypothesis; probe below).
    - With a weight ring, the weight reader is paced: credits at P ≥ 2, its own compute's pops, and the flush before refill. Weight therefore lands at the compute rate.
    - With a resident weight, the reader streams the whole strip at channel rate from the start, and at P ≥ 2 forwards it to the partner unthrottled. It lands in the band's cores while the activation ring's multicast lands there too.
    - In a ring-activation plan the activation sender is the critical path (§2.3 cost model, W10). Weight traffic landing in a multicast's receivers slows that multicast by 19-30 % (MC_RECV_SLOW, DM s4, s10.8).
    - So residency speeds up a stream that was not critical and slows the one that was. The model prices only the removed credit waits (−8 %), not this.
    - Probe: A_MC per chunk in ff2_8b M=128 P2 at D 8 vs 64.
  - Open: ff1_70b_tp8 M=256 L1 measured 132.0 (2D) → 113.9 (BANDS P2 with D 128, Da 8) under the first, unrestricted rule. The restricted rule returns it to 2D. Job k1-ab2 measures P2 at D 8 vs 128 to settle it.
  - **k1-ab2 (TTOP, 2026-11-24, traced, 2 reps within 0.3 %), the rule's new picks and the open point, 900 → 1400 KB:**
    - ff1_8b M=128 L1: P1c3k1 (Da 6) 146.6 → P1c2k1 (Dw 8, Da 64) 140.0 (−4.5 %).
    - ff1_8b M=128 DRAM: 1D 146.6 → BANDS P1c2k1 148.2 (+1.1 %, a mispick).
    - qkv4k M=256 P2 (Da 8 → 64): DRAM 89.1 → 85.3 (−4.2 %); **L1 84.0 → 88.2 (+5.0 %)**: making the activation resident loses when the input is already in L1.
    - ff1_70b_tp8 M=256 L1, P2 pinned, weight ring D 8 → 128 (resident weight, `AMM_BANDS_L1_WRES=1`): 115.9 → 114.4 (−1.3 %). Here a resident weight does not lose, unlike ff2_8b / ff1_8b; and P2 at either depth beats the 2D pick (132.0).
    - act_fast and epi pass 241/241 and 122/122 at both budgets: the earlier 6 failures were K1's conftest, not the budget.
  - **Decision (main, 2026-11-24):** keep 1400 KB with the activation-ring rule. Net measured effect over the points tried is a gain (wins −4..−10 % on 7 points, losses +1.1 % and +5.0 % on 2). The two losses and ff1_70b's 2D pick are the acceptance targets for pricing receiver-side landing as a mechanism (N2, §2.18); when that lands, the shape5 rule (`d_small`) goes and both shapes are chosen by price.
- **Subblock:** sbw = the largest divisor of w ≤ 8; sbh ≤ sbw with sbh·sbw ≤ 8. [B subs line 1192-1195]
  - sbh ≤ sbw because the LLK unpacks the weight once per pair only then (§1.6).
- **Compute config:** fp32 Dst, full sync, math_approx off. [B program5 line 1183-1189]
- **K split (ks >= 2, P = 1):** bands 1..ks-1 unicast fp32 partials to band 0, which copy-adds them and writes. Partials unpack to Dst (UnpackToDestFp32). [B line 1131-1157; R line 372-377; NRN 5]
  - QKV (2026-11-26): ks up to the grid's rows is priced and built (qsa_kv: one 1-tile strip per bank, 80 K tiles; k8 5.04 us L1 / 5.37 DRAM vs k2 6.41 / 6.49, tt-metal's dsmc cpb4 5.45 on the same die). §2.18 QKV.
  - Accuracy: correctly rounded 83.4 → 85.6 %; time 39.20 → 39.24 us.

**Cost model (`_cost_bands.py`)**
- **Structure:** `build()` mirrors `program5` using the op's own shape and layout functions. `simulate()` is a discrete-event model per member core; identical readers collapse to one representative per class. [CB docstring line 10-27, build line 402-474, simulate line 773-1192]
  - T = T_LAUNCH (911 cycles: last core's end -> next launch's kernels start) + T_PRE_W (330 cycles: wstream start ->
    first request) + the last core's end, floored by the empty program's launch period (`launch_floor`); stamped per
    call in each core's own clock (BSM, §2.18). Was T_GAP 1.25 + 0.0019 / core + T_START 0.2 us; ROWS keeps 1.45 us.
- **Channel rate:** endpoint-row readers get min(rate, 64 B × f). Other terms: request-size efficiency, activation pages in bank bytes, BANK_PORT_RR, and a hot-link stretch (busiest-link bytes / 64 B/clk). [CB channel_rates line 729-769, link_load line 643-654]
- **Output writes (BSM2):** a DRAM output's write phase is the busiest link / door of the writes' routes on noc_a x
  WR_DOOR_CYC per 2 KB from the first member's output (`write_links`; replaced BW_W_DRAM); astream_out writes banks
  4-7 on VC 3 when on NoC1 (AMM_OUT_WVC: k512 M=128 DRAM -7.6 %). [§2.18 BSM2]
- **Multicast conflict sets:** route/tree crossings. Route-route conflicts apply only between single-rectangle groups; split groups pay 1.17x. [CB mc_sets line 561-635]
- **Ring sender (Da < NB), W10 model:** [CB ring_iter line 907-987; DM s18; RB s16; W10H]
  - loop-top flush; read-ahead gated by its own compute's pops (≤ 4); owner barrier; member credit chain; multicast; RA2.
  - Per-page issue 34.2 (DRAM) / 32.0 (L1) cycles + 34 per row-block.
  - Credits: first + 266 + 10.3 × nrecv. Ring multicasts drop the ×1.2 MC_RECV_SLOW.
  - **W10's acceptance was not met** (wrong pairs 35 → 41, rms 0.0835 → 0.0858). Keep vs revert is the user's call. [W10H]
- **Geometry:** from the probed coordinate map plus the east anchor. `offline_weight()` plans without a device (anchor 6). Unrecorded dies fall back to translated coordinates. [CB Geometry line 91-238]

### 2.4 2D multicast (prefill; `_mm2d.py`, `_cost2d.py`, `mm2d_*.cpp`)

- **Base:** tt-metal's `MatmulMultiCoreReuseMultiCast` (mcast_in0_in1) rebuilt as a generic_op on the strip layout. [M2 line 4-11]
  - Stock kernels kept, except: in1 sender (IN1_STRIPS), the in1 receiver-writer for out_perm, the compute kernel (mm_fast) and the optional amm in0 sender.
- **Grid:** x = N blocks (ceil(Nt/pcn)), y = M blocks (ceil(Mt/pcm)), at most 11 × 10. nb = Kt / ibw. [M2 line 81, 171-173, 190]
- **in0 sender:** one per row in column 0 (west), on RISCV_1 / NoC1, row multicast. [M2 line 201-226, 421-424]
  - It pays the wrong-corner 27-hop reservation (~704 cycles) per multicast.
  - The east option (`AMM_2D_IN0_EAST`) is off. It measured −1..−6 % on narrow N but tiny M=2048 +6.5 % and gdn_out +1.6 %, through the east column's NoC0 writes (DM s11). It needs per-config pricing plus builder support first. [R line 594-596, 608-610; LG reducible #15]
- **in1 sender:** one per column in row 0, on RISCV_0 / NoC0, column multicast from NoC0's start corner. [M2 line 201, 441-452]
  - Rejected alternatives: fwd, ep, split (§3).
- **Writers, all NoC1 (`AMM_2D_WR1=1`, default since 2026-11-17):** every interior core writes on NoC1 and receives in0 on NoC0. Row 0 (in1 senders read DRAM on NoC0) and the sender column stay on NoC0, to keep K1. [M2 line 194-206; CR 2b]
  - Why: NoC0 writes queue behind the weight senders' NoC0 DRAM reads (MEAS_dm s1, s8).
  - Evidence (p03t06): k512 M=2048 93.1 → 70.2 us; gdn_out M=2048 130.0 → 120.5; lm_head M=1024 311 → 294; nothing slower than +0.6 %. Slowest-core writer 873 → 618 cycles. [R2 v3 line 289-293, v4 line 349; DM s10E]
- **amm in0 sender (`mm2d_in0_sender.cpp`):** pages issued in page order over the 8 channels with counters (no division per page). [K/mm2d_in0_sender.cpp line 7-10, 101-146]
  - It prefetches block k+1 before multicasting k only if the next slot is already free, because waiting would hold the multicast the whole row waits on.
  - Chosen below HiFi4 at pcm ≤ 8 (mtp_fc M=512 25.4 → 21.1 us; tiny M=1024 26.8 → 25.0). [C2 line 1303-1312; R2 §6 U6]
  - tt-metal's sender is kept at HiFi4 (router M=2048 85.9 vs 93.2).
- **PFCAP = 32 / PFMIN = 48 (default):** issue 32 prefetch pages before the multicast and the rest after the flag. Only DRAM blocks of more than 48 pages are split. [K/mm2d_in0_sender.cpp line 50-63; M2 line 38-51; C2 line 163-165]
  - Why: issuing the whole block stalls on a saturated path (112 pages × 74 cycles ≈ 8.3k) and holds a ready block (CP s6).
  - Smaller blocks do not stall; splitting them cost qsa_kv +9 / +3 % (L1 +4 %).
  - Evidence (p02t05): router M=2048 ibw16 90.6 → 88.0 us; mtp_fc M=4096 125.0 → 121.5; k16k M=1024 191.7 → 189.1.
- **CB depths:**
  - in0: 3 slots with the amm sender when nb ≥ 3 and it fits, else 2.
  - in1: 3 slots with the read-ahead strips sender, else 2. With 2, waiting for its own compute serializes compute and multicast. [M2 line 54-58, 179-186]
  - in1 read-ahead is a candidate only at pcm ≤ 2, pcn > 1, Mt ≥ 4. [C2 candidates]
- **Compute:**
  - fp32 Dst, half sync, so the pack overlaps math.
  - Packer L1 accumulation when nb > 2; the last block reloads the partials.
  - mm_fast row loop when sw ≥ sh.
  [M2 line 175, 552; K/mm2d_compute.cpp line 4-7, 73-78]
- **FASTBLK (`AMM_2D_FASTBLK=1`, default on in code):** the partials CB is reserved once, and subblocks pack out of order to fixed offsets. That removes the per-block wait/pop, which drained the pipeline every K block (C_BLK 457 → 85 cycles). [K/mm2d_compute.cpp line 18-22, 167-183; M2 line 566-567; CP s8, s10; R18]
  - Measured −0.4..−2.1 %, never slower, 18 points.
  - Model: FB_POWER_SAME = 1 (the removed drain becomes a wait at the same power); with 0 it overstates the gains 4-5x. [C2 line 179-181; CP s11]
- **Chunking:** the fewest M chunks that fit L1, × 1-4 N chunks, each priced as its own program. [M2 line 96-108; C2 line 1359-1453; DM s13]
  - Uneven 2-way M splits on whole grid rows (`AMM_2D_UNEVEN=M`): −0.2..−8.3 % on 5 points (lm_head M=2048 −8.3 %).
  - N splits are off (+4.4 % measured).
- **Candidates:** every grid split. Subblock = one row, the widest width ≤ 4 dividing pcn. ibw = the divisors of Kt up to a cap. Both in0 senders. [C2 line 1243-1300]
- **Cost model (latest W11):** max-plus block recursion per K block, with exact extrapolation once the state repeats. [C2 line 996-1074]
  - IN0_CONC (W7): the in0 page rate is the column cap shared by 1 + (n−1) × read-duty readers, solved as a fixed point. Checked against zones: k16k 7.86 / 5.55 measured vs 7.85 / 5.27. [C2 line 711-721; R2 W7 item 1]
  - IN0_FIRST_ALL (W8): block 0 shares the cap among all rows. [C2 line 730-735]
  - MC_RX_S 0.13 × in1 duty replaces MC_2S. [C2 line 736-746]
  - MC_COL_X: +18 per 16 KB when in0 lands in the same receivers, plus 90 / 125 per 16 KB from the sender's own responses. [C2 line 204-216; DM s15]
  - IN1_CH_SHARE (W11): an in1 request costs 52.8 + the mean residual service of an in0 page. Predicts 65.6 vs 61.7 / 58.6 measured. [C2 line 64-73; R2 W11 item 3]
  - Writer: measured slowest-core tables (W_TAB). [C2 line 426-477; R2 v3 item 3]
  - Reload per tile count: 758 / 1730 / 4725 cycles at 8 / 16 / 32 tiles. [C2 line 225-227; CP s4]
- **Issue costs:**
  - in0: 106 + 34 cycles per page; tt-metal's reader issues 36.4-36.9 per page. [C2 line 102-105; DM s16-W4d2; R2 W7b]
  - in1: 270 + 30 per strip-row request. [C2 line 146-148]

- **(PF, 2026-11-26) Transposed orientation (`program_2d(tr=True)`, `cfg["tr"]`; closes TT1-5).** M over the grid's
  columns (up to 11), N over its rows (up to 10): block (x = N block, y = M block) runs on core (y, x); `cfg["grid"]` is
  the physical (columns, rows) used. Same kernels, builder only (`_mm2d.program_2d`: core sets, runtime-arg cores,
  multicast rectangles, NoC per kernel).
  - **Every physical position keeps its NoC**, so the operands swap paths: the in0 senders sit in row 0 and read the
    activation on NoC0 (their responses run east along their door's own row and south down the reader's own column:
    no link is shared by two doors' streams except row 11's banks 0 / 4), multicasting down their column from NoC0's
    start corner (span nbx - 1 hops); the in1 senders sit in column 0 and read the weight on NoC1 (column 0's NoC1
    path, MEAS_dm s5), multicasting along their row from NoC1's far corner (H_WRONG, as the untransposed in0); every
    core writes on NoC1. Kernel NoCs: in0 sender / receivers NoC0, in1 sender / receiver-writers NoC1 (RISCs as before).
  - Rules: K1 on every core (row 0: in0 sender R1 NoC0 + in1 receiver-writer R0 NoC1; column 0: in1 sender R0 NoC1 +
    in0 receiver R1 NoC0; corner: R1 NoC0 + R0 NoC1; interior: in0 receiver NoC0 + writer NoC1); K2 unchanged (each
    sender's reads stay outside its own linked run, on its own NoC); K5: NoC0 trees = disjoint columns, NoC1 trees =
    disjoint rows; doors by bank id (D1-D3). Checked offline (`fp_model/pf/stub/chk_prog.py`: per core kernels / RISCs /
    NoCs, multicast rectangles = exactly the sender's column / row in NoC order, receivers' sender coordinates).
  - Why (tt-metal's minimal_matmul does the same for M > N: in0 on NoC0 from row 0, in1 / output on NoC1 from column 0):
    the row-0 NoC0 page path has a higher cap than column 0's NoC1 path, and M > N uses all 11 columns. Priced:
    `_cost2d.r0_bclk(n)` = the aggregate 2 KB page rate of n row-0 NoC0 readers from `_noc.Sim` (mm2d_in0_sender's page
    order; 51 / 184 / 208 / 232 / 240 B/clk at 1 / 4 / 8 / 10 / 11 readers, within 2 % from 0.9 to 1.35 GHz; the same Sim
    gives column 0's NoC1 cap 156 / 171 at 8 / 10 rows vs 164 / 177-182 measured, and 240 vs run B's 218-238 for 11
    row-0 readers, MEAS_dm s2); the transposed in1 readers share `c1_bclk(nbx)`; in0 multicast `mcast_us` + flag over
    nbx - 1 hops (+ MC_COL_RX per 16 KB), in1 multicast H_WRONG + flag with MC_RX_S from the in0 duty; writer = the
    table's NoC1 column at all cores ("all1"). No read-ahead in1 sender in this orientation.
  - Candidates: both orientations on the automatmul 2D path (`_mm2d._cand_kw`: tr; `_ccl`'s fused programs keep the
    untransposed space); debug hook `2D_TR=0|1`.
  - **Measured, same die, same process, interleaved** (sustained us; burst in brackets; `fp_model/pf/out/ttop_t2`,
    TTOP qb2-120-p03t08 d0, and exabox 237276 qb2-120-p02t05 d0, `pf/out/exa237276`):

    | point (DRAM) | untransposed | transposed | | point | untransposed | transposed |
    |---|---|---|---|---|---|---|
    | mtp_fc M=4096 | 123.7 (114.1) | **103.7 (88.3)** -16 % | | mtp_fc M=2048 | 64.4 (60.1) | **53.6 (48.2)** -17 % |
    | k16k M=2048 | 367.9 (339.9) | **317.1 (307.8)** -14 % | | k16k M=4096 | 710.9 (652.4) | **622.1 (604.9)** -12 % |
    | router M=2048 | 85.9 (75.3) | **74.5 (62.5)** -13 % | | router M=4096 | 152.8 (131.5) | **145.3 (119.2)** -5 % |
    | gdn_out M=4096 | 225.3 (193.5) | **207.3 (166.6)** -8 % | | qsa_kv M=1024 | 29.56 | **20.86** -29 % |
    | qsa_kv M=2048 | 52.69 | **38.01** -28 % | | qsa_kv M=2048 L1 | 38.01 | **33.74** -11 % |
    | gdn_inproj M=4096 | 532.2 | **498.4** -6 % | | sq4k M=2048 / ff2_8b M=4096 | 249.2 / 1495 | 249.2 / 1495 (both power-locked) |

    p02t05: mtp_fc M=4096 121.1 -> 100.1, M=2048 63.7 -> 52.9, k16k M=2048 357.4 -> 313.2, M=4096 689.9 -> 618.6, router
    M=2048 81.4 -> 72.5, M=4096 149.4 -> 141.9, gdn_out 217.7 -> 200.1, qsa_kv M=1024 L1 22.83 -> 18.41 / DRAM 29.54 ->
    20.80. PCC identical. vs tt-metal main's minimal_matmul (TT1, qb2-120-p11t03, transposed g11x10): mtp_fc M=4096 112.6,
    M=2048 61.1, k16k M=2048 333.6, router M=2048 83.1 / M=4096 150.1 (other die; same-die tt below).
  - Price vs measured (transposed): k16k 311.8 / 317.1, 611.7 / 622.1, gdn_out 200.3 / 207.3, router 74.9 / 74.5, 146.9 /
    145.3; over-priced where the in0 multicast of a tall block dominates: mtp_fc M=4096 112.0 / 103.7 (+8 %), qsa_kv M=1024
    DRAM 23.3 / 20.9 (+12 %) (§4 PF-1).
- **(PF, 2026-11-26) The untransposed in1 senders share the row-0 cap (`IN1_R0AGG`; TT1-4).** RD1_GBPS (30 GB/s per
  row-0 reader, W4) was a per-reader constant fitted on 10-11 readers; the mechanism is the row-0 NoC0 readers'
  aggregate cap (`r0_bclk(readers)`, the same door-row / reader-column sharing as the transposed in0) with each reader
  bounded by its request issue, its busiest bank and its link. In situ check: gdn_inproj bf16 M=256 10x8 (MEAS_dm s10C)
  2.08 MB per block over 232 B/clk = 8960 cycles vs the measured period 8996. Over the 384 historical 2D plans of
  ab_check (p03t06, kernels as they ran, AMM_2D_IN1_EARLY=0): mean |log(meas / model)| 0.064 -> 0.050, > 10 % off 74 ->
  44, median +3.2 % -> +1.1 %; wrong-way pairs 43 -> 49 (all six new ones are 0.1-1 % model ties between two configs
  that now share the same in1 cap, measured 3-7 % apart).
- **(PF, 2026-11-26) Read-ahead in1 sender issues block k + 1 before block k's barrier (`AMM_IN1_EARLY`).**
  mm2d_in1_sender_writer.cpp IN1_NSLOT 3: per-block trids ((blk % 15) + 1, set before the reads, K10); when block k + 1's
  slot is already free (non-blocking check) its strip reads go out before `noc_async_read_barrier_with_trid(k)`, else as
  before after the barrier. Removes one first response (L_RD_IN1, ~430 cycles) per block from the in1 stream; all reads
  leave before block k's linked multicast opens (K2). Priced (`_cost2d` IN1_EARLY, same env AMM_2D_IN1_EARLY). Measured
  (TTOP p03t08 / exabox p02t05, same process): router M=128 L1 2D 8x4 15.78 -> 15.16 us, DRAM 15.97 -> 15.37, router
  M=256 L1 16.43 -> 16.03, mtp_fc M=256 DRAM 13.77 -> 12.87 (-6.5 %); priced 15.08 / 15.10 / 15.92 / 12.49.
  With IN1_R0AGG the planner now picks router M=128 L1 2D 8x4 (15.08 priced, 15.16 measured; was BANDS P4 17.41, tt main
  16.09 on p11t03).
- **(PF) candidates(): the remainder-subblock candidates were dropped after the first grid** (the loop reassigned its
  `rem` parameter): no remainder candidate was enumerated on qkv4k / gdn_inproj M=1024, lmh_odd M=2048, mtp_fc M=4096.
  Fixed (`rw`); picks with remainder subblocks now appear (lmh_odd M=2048 1x4 r3).
- **(PF, 2026-11-26) Several output blocks per core along M in one program (`program_2d(nob=2)`, `cfg["nob"]`,
  kernel define AMM_NOB).** Where one block per core needs several M chunks (L1), the core instead computes nob blocks
  of pcm rows one after the other in one program: compute runs nob phases (mm2d_compute.cpp's phase loop), the amm in0
  sender one flat loop over nob x K blocks (prefetch across the block boundary), the in0 receivers / in1 sender loop
  nob times (tt-metal's num_blocks_h_dim), and the output of block j is written during block j + 1's K loop:
  `kernels/amm_ob_wr.h` (after each K block's in1 handshake, `kernels/mm2d_in1_rw_ob.cpp`, or flag, the in1 sender,
  AMM_OB_Q = ceil(subblocks / (K blocks - 1)) subblocks, flushed and popped, one write barrier at the end), so only the
  last block's writes stay as the tail and the chunk programs' fills / launches go. Tensor-edge padding: tt-metal's
  semantics per block (last valid block of a last-row core, blocks past it popped unwritten). Restricted to
  automatmul's in0 sender, >= 3 K blocks, >= 2 grid rows. Priced: the recursion runs nob x nb blocks (reload at each
  block's last K block, steady-state jump within each block), the weight read nob times, a block's last K block waits
  for the previous block's writes (output CB), the tail = the last block's writes. Planner: a second plan() pass with
  2 blocks where one block per core needed several M chunks (NOB_MAX 2: 3 and 4 never won; 2D_NOB=1 turns it off).
  - Measured, same orientation and per-block config, one program vs two chunk programs (TTOP p03t08, `pf/out/ttop_t3`,
    burst / sustained): qkv4k M=4096 599-605 / 776-784 vs 648-654 / 798-808 (-7.5 % / -2.5 %), ff1_70b_tp8 M=4096 635 /
    854 vs 662-668 / 903-905 (-4.5 % / -5.6 %), lmh_odd M=4096 831 vs 893 burst (-7 %; sustained both locked at 996.6),
    gdn_out M=4096 166 / 207 vs 189 / 221 (other config), gdn_inproj M=4096 414 / 498 vs 477 / 498. PCC identical.

- **(PF, 2026-11-26 pm) Output blocks along N too (`program_2d(nobw=)`, `cfg["nobw"]`, AMM_NOBW).** A core covers nobw
  blocks of pcn columns (block order M-major, tt-metal's bh / bw loops): the in1 sender gets one padded strip-segment
  list per N block and switches lists at each bw (`mm2d_in1_sender_writer.cpp`), the amm in0 sender re-reads the same
  rows for each N block, the interleaved writer maps block ob to (ob / nobw, ob % nobw) with the full N blocks' last
  subblock column from 3 more runtime args (the core's last valid N block keeps the padding args; blocks past
  last_num_blocks_w_dim are popped unwritten). It replaces the N chunk programs (ff1_8b: three N chunks, each with its
  own write tail, fill and launch) and lets the untransposed orientation avoid M padding (qkv4k M=4096: 13 x 9 tiles
  per core, 2 N blocks, one program). Priced as nob (the activation read nobw times, the weight once per M block);
  plan()'s second pass takes 1..2 M blocks x 1..3 N blocks wherever the first pass needed several chunks.
  - Measured (exabox 237696, qb2-120-p01t01, `fp_model/pf/out/exa237696`, sustained / burst): ff1_8b M=2048 one
    program 932-934 vs three N chunks 994 (-6.2 %); qkv4k M=4096 untransposed 2 N blocks 777 vs transposed 2 M blocks
    840 (-7.5 %; the planner picks the first); lmh_odd M=4096 untransposed 3 N blocks 996.5 (locked) / burst 997-1005 vs
    transposed 1092-1108; lm_head M=4096 transposed 1123 vs untransposed chunks 1131 (tie), lm_head M=2048 transposed nob
    598 vs untransposed chunks 590 (+1.4 %, a mis-rank by 1.5 % priced).
  - **Off by default (NOB_MAX = NOBW_MAX = 1; `_debug` 2D_NOB / 2D_NOBW force them)**: in the same job ff1_8b M=4096's
    second variant in one process (three transposed N chunks with 2 M blocks each, after a 2-N-block plan) hung
    (900 s kill); the same plan ran on pf2 (TTOP p03t08, twice). Not explained yet: isolation job in `fp_model/PF_HANDOVER.md`.
  - The receiver-writers now write after their ready signal (before waiting for the in1 flag): profiled (qkv4k M=4096
    transposed, 2 M blocks), writing after the push held the ready signal (W_OB p90 18.7 k cycles per call) and the in1
    senders waited 116 k cycles per core for their receivers (I1_RECV) against 42 k for the two-chunk plan.
- **(PF) Device-profiler zones (exabox 237696, `pf/out/exa237696/prof.jsonl`, `pf/an_prof.py`; zones added by
  `pf/hw/mkzone.py`: R_ISS / R_BAR / I1_RECV / I1_MC / W_OB / R_WT).** Transposed mtp_fc M=4096 and k16k M=2048 are bound
  by the in0 sender's RISC loop, not by the read cap: per block it issues the next block's pages (96 x 34 cycles at
  mtp_fc: multicast end -> next read barrier 3.78 k cycles) and multicasts serially (I0_MCAST 3.98 k for 192 KB down 9
  receivers, 2.33 k for 96 KB down 7 at k16k, priced 3.92 k / 2.08 k); the read barrier waits 43-53 cycles (pages already
  in); compute waits for in0 (C_WAIT0) 24 % / 35 % of the span. The in-situ aggregate of 11 row-0 page readers is then
  >= 287 B/clk (mtp_fc: 11 x 192 KB per 7.9 k-cycle block), above `r0_bclk(11)` = 240: `_noc.Sim` with K_RESP = 2 (the
  W5 fit noted in `_noc`) gives 283 for 11 row-0 readers and 166 / 192 for column 0's NoC1 cap at 8 / 10 rows (measured
  164 / 177-182); with that table the transposed prices move to mtp_fc M=4096 105.1 / 103.7 measured (+1 %, was +8 %),
  qsa_kv M=1024 +9 % (was +12 %), but k16k -7 % (was -2 %: the sender loop's issue + multicast is then the binding term
  and is under-priced by ~0.8 k cycles per block) and the untransposed in1 readers (IN1_R0AGG) under-priced on the
  ab_check plans (mean |err| 0.050 -> 0.063, wrong-way 49 -> 43). Not landed; the in0 sender loop (issue + multicast on
  one RISC) is the k16k / mtp_fc mechanism to price next (§4 PF-1, PF-3).
- **(PF) ab_check prices the historical sweeps' plans with the kernel they ran** (`fp_model/ab_check.py`: IN1_EARLY off
  for every sweep it reads, all of which predate AMM_IN1_EARLY; AB_IN1_EARLY=1 restores the current kernel's price).
- **(PF2, 2026-11-26) The transposed in0 sender's own loop is already priced to the cycle; k16k is not bound by it**
  (`fp_model/pf2/in0loop.py`, `means.py` on exabox 237696's zones). Per K block the amm in0 sender issues block k + 1
  (C_ISS0_BLK + 34 per page), waits its trid barrier, the receivers' semaphore, multicasts and goes round (C_LOOP0):
  the model's RISC gap from one multicast end to the next barrier is 106 + 48 x 34 + 200 = 1938 cycles at k16k M=2048
  (48 pages) against 1930-1975 in the zones whenever nothing waits (qsa_kv 1870); mtp_fc (32 + 64 split) 3676 priced
  vs 3519 mean; the multicast 2334 priced (K_RESP-2 table) vs 2334 median. What k16k adds in situ is outside that loop:
  the gap's mean is 2847 (own-slot waits, cb_reserve_back on the sender's own compute, 6.5 % of blocks with the
  prefetch skipped) and the barrier's 639, because the compute waits for in1 981 cycles per block on every core and the
  transposed in1 sender's loop (read, barrier, multicast, no read-ahead) runs at a mean 6204 cycles per block against
  the in0 loop's 6000. With the K_RESP-2 table the model's in0 loop binds at 4272 cycles per block (k16k, 1.064 GHz)
  while in1 never does (3506 + 200): the ~0.9 k cycles per block it misses is that coupling, which neither the closed
  form nor the whole-program Sim (`pf2/simtr.py`: the transposed program_2d kernel loop by kernel loop in `_noc.Sim`,
  every row-0 / column-0 sender, 282.7 k cycles at K_RESP 2 vs 337.4 k stamped) reproduces (§4 PF-1).
- **(PF2) The transposed in1 sender's loop costs C_LOOP0 per K block** (`_cost2d.simulate`, tr only). The column-0
  in1 sender (no read-ahead) issues the flag, flushes, pushes, reserves and loops between its multicast and the next
  strip reads, the in0 loop's operations; the transposed in1 multicast is priced by the packet forms (mcast_us), which
  hold none of them, while the untransposed column multicast is the in-situ MC_COL_A that holds them. Zones: k16k
  M=2048 in1 sender multicast end -> next barrier p10 1465 cycles = issue 270 + 32 x 30 + 235 with two zone marks. The
  same term in the untransposed loop too: ab 49 / 12 -> 50 / 12, 2D mean |log| 0.0495 -> 0.0520 (its constants are
  in situ), so transposed only. No measured point moves (the transposed in1 loop binds nowhere at the K_RESP-1 table).
- **(PF2) Row-0 page cap: the K_RESP-2 table is not landed; door run-ahead tried** (`pf2/simra.py`, `ratab*.py`,
  `realpat.py`). Cycles at the stamped clock (`pf2/cyc.py`, TTOP p03t08 `pf/out/ttop_t2`): transposed mtp_fc M=4096
  +15.1 %, M=2048 +6.0 %, qsa_kv M=1024 +11.2 %, M=2048 +8.6 %, k16k M=2048 / 4096 -4.5 / -3.4 %, router / gdn_inproj /
  sq4k / ff2_8b 0..+3 %. The K_RESP-2 table fixes mtp_fc (+4.0 / +2.6 %) and qsa_kv (+8 %) but k16k goes -12.9 / -12.3 %
  and the 384 historical 2D plans (untransposed row-0 strip readers, IN1_R0AGG) get under-priced: mean |log(meas /
  model)| 0.0495 -> 0.0628, median 1.011 -> 1.037 (the read-ahead M <= 512 plans 7-10 % under). Mechanism tried:
  a door streams one response but is free for the next once the current one's remaining bytes fit the router buffering
  ahead of its bottleneck (N2 P3b). With 1 KB the Sim gives 2 KB pages 282 B/clk at 11 row-0 readers (= K_RESP 2) and
  the untransposed strip patterns (bf16_hifi2 / sq4k / gdn_inproj / ff1_70b / lm_head columns, real segments)
  242-258 against 228-252 at K_RESP 1; priced by request size (uniform-bank table) ab 42 / 10, mean |log| 0.0568: not
  landed. In situ the 2 KB row-0 page readers run at >= 287 B/clk (mtp_fc zones) while 8 KB strip rows ran 232
  (gdn_inproj bf16 M=256, MEAS_dm s10C): what separates them beyond the request size is open (§4 PF-1).
- **(PF2) PF-6: the read-ahead in1 senders' issue stall is request-path back-pressure** (`pf2/simiss.py`, `burst.py`).
  noc_async_read waits while NOC_CMD_CTRL is busy, i.e. until the previous request has a VC for its first hop (ISA
  Counters / isa_facts); with N10's finite request buffers (REQ_VC_BUF 16 per link and VC, REQ_DOOR_ACC 6.5) a reader
  whose first link is full stops issuing. All 11 row-0 readers issuing one block at once (as at launch): no stall up
  to 36 requests each (bf16_hifi2 / sq4k columns), at 48 (ibw 16) median 784 / 871 and max 4279 / 4186 cycles; 8
  readers stall only from 72. Zones: bf16_hifi2 M=512 ibw 16 R_ISS mean 2414 (unstalled 1565; per core up to 4534,
  mostly in the first blocks and on the east readers), ibw 8 869 flat; sq4k 2820 vs 1800 / 1018 flat. Not priced:
  the stall alone does not change the price (the block's read stream binds, and the stall only delays the RISC's
  multicast), while the measured ibw 16 blocks also land late (R_BAR mean 2145 vs 2 x 679 per 16 K rows), which the
  Sim does not show (last landing per request equal at ibw 8 and 16). §4 PF-6.
- **(PF2) PF-3: the split-grid price still gains; not built** (`pf/hybrid.py` on the PF2 tree): k16k M=4096 552 vs
  612 us, mtp_fc M=4096 93 vs 112, qsa_kv M=2048 33.7 vs 41.8, k16k M=2048 none (with the K_RESP-2 table: 547 vs 578,
  93 vs 105, 33.7 vs 41.0). But the price misses what the two halves share in every row: both multicast along every
  row on NoC1 (left half: in0 from column 0; right half: in1 from its first column), and each sender's route to its
  NoC1 start corner (the east end of its own half) runs west round the row ring through the other half's links, so the
  two linked runs reserve overlapping paths (legal with path reservation, K5) and one waits for the other's run in
  every row. The layout without it puts both row senders at the east end of their halves (start corner = sender): the
  left half's in0 senders need the east-end placement (priced as cfg in0_pos "east", never built, §2.4 base), the
  right half's in1 senders likewise. Not built this round: price the per-row reservation wait (or build the east-end
  senders) first. §4 PF-3.
- **(PF2, MAIN-2) The writer table is capped by its measured bandwidth beyond the probe's writer count**
  (`_cost2d.writer_cycles`, `_w_cap`). The W_TAB probe had 110 cores, half on each NoC; the transposed orientation
  writes on NoC1 from every core ("all1" = 220 table writers), where `_w_interp` keeps the latency-bound rows (1- and
  2-tile subblocks) flat: 552 cycles per 2 KB subblock from 110 NoC1 writers = 408 B/clk through the NoC1 doors,
  above anything measured. Now every subblock beyond the probe's count costs at least the writers' share of that
  column's largest measured aggregate (DRAM n1: 55 writers x 8 KB / 1563 cycles = 288 B/clk; n0 178, max 236, L1 n1
  458). MAIN-2's k512 M=2048 re-pick (transposed 11x10 sub 1x1, priced 63.4 us, measured 79.2 vs the 09:45 pick's
  67.04) is gone: the planner returns to the untransposed 11x8 1x4 (66.15 priced); k512 M=4096 and tiny M=1024 return to
  their 09:45 picks too (measured 142.2 vs 150.4, 21.13 vs 21.89, p11t03). ab 49 / 12 unchanged, 2D mean |log|
  0.0495 -> 0.0496.
- **(PF2, MAIN-2) Which priced term moved the 2D re-picks between the 09:45 and 14:20 trees** (`fp_model/pf2/repick.py`,
  `main2_picks_after.txt`; each tree's pick priced in both trees): (a) the transposed orientation's all-NoC1 writer
  (above): k512 M=2048 / 4096, tiny M=1024; (b) the transposed in1 loop (C_LOOP0, above): qsa_kv L1 M=64 / 128 / 256
  transposed 2x8 / 4x8 / 8x8 priced 9.04-9.17 before, 9.19 / 9.22 / 9.32 now vs 9.13 / 9.15 / 9.28 measured, so the
  09:45 untransposed picks (8.36 / 8.40 / 8.56 measured) come back (they are priced 9.16-9.27: the untransposed side is
  9 % over there, open); (c) IN1_R0AGG on read-ahead plans with ~2.2-2.3 KB strip requests: ff2_8b M=256 (bf4) ibw 16
  priced 124.7 (RD1) -> 135.4 (R0AGG), measured 128.6 / 123.7 DRAM / L1 vs the ibw 7 re-pick's 133.7 / 132.3;
  attn_70b_tp4 M=256 L1 ibw 16 69.7 -> 73.8 vs 68.95 measured (re-pick 71.82); k512 M=512 likewise. Small strip
  requests run faster than the 2 KB-page row-0 table in situ: the same open question as PF-1 (§4 PF-1). (d) qsa_kv
  M=4096 L1: the transposed 2D is priced 64.08 vs 59.24 measured; the ROWS side is QKV's (TT1-3). (e) qsa_qg M=1024 L1:
  transposed 102.6-103.1 priced / 103.36 measured vs the untransposed 09:45 pick 107.96 priced / 100.10 measured (the
  untransposed is 8 % over).
- **(PF2, MAIN-1) mm2d_in1_sender_writer.cpp restores the read command buffer's static VC** at the kernel end when it
  ran with AMM_IN1_VCMAP (the 1D strip readers by default, `_mode1d.strip_vcmap`; 2D only under the 2D_WVC hook), the
  same 7-line restore as wstream.cpp (VOC): NOC_CTRL = CPY | RD | RESP_MARKED | VC_STATIC | STATIC_VC(1), noc_init's
  value. Without it every later program's plain reads on those cores' RISCV_0 NoC0 read buffer go out on the last
  door's VC. Measured (exabox 238954, p05t03, `fp_model/pf/out/exa238954/meas_vc.jsonl`; a 1D qsa_qg M=64 program, then
  the 2D in the same process, vs the 2D fresh; stamped k cycles): router M=2048 untransposed 89.6 fresh / 90.0 after
  without the restore, 89.8 / 90.1 with it; mtp_fc M=4096 transposed 108.3 / 108.7 and 108.8 / 108.4: the 1D strip
  VC leaves no measurable trace on these 2D programs (MAIN-1's 2-6 % is wstream's, which VOC restores).
- **(PF2, G29c) The vocabulary head's 2D at M = 256 / 512** (`pf2/vocterms.py`, `vocsim*.py`; VOC's
  `voc/final_p8_p11t03.jsonl`, `exa_p6.jsonl`). In cycles at the stamped clock M = 512 is priced right (4 chunks: 2148 k
  vs 2150 k on p11t03; 5 chunks: 2129 k vs 2158 k on p01t01): its 13-18 % in us on p01t01 is that die's clock (0.84-0.92
  GHz sustained vs the model's ~1.0: the per-die contour, §2.10). M = 256 (3 chunks, pcm 1 pcn 59 ibw 4, in1-read bound)
  is under in cycles, -15 % (p11t03, 1.28 GHz) / -7 % (p01t01, 1.09 GHz): the closed form takes the 2 KB-page row-0
  aggregate r0_bclk(11) = 240 B/clk (11.7 k cycles per K block), while a chunk's 647 columns span 11 strips (three banks
  hold two of them) and its strip-row requests are 32 KB on average (64 KB at most): `_noc.Sim` with the real segments
  gives 13.4 k / 14.1 k cycles per block at 1.088 / 1.28 GHz against ~13.5 k / ~14.9 k measured. Mechanism candidate
  (not landed): a door streams one response at a time at the rate its reader's path leaves it (the reader's column link
  shared with the other doors streaming to it: 64 / (1 + 7 / 11) = 39 B/clk at 11 readers), so the busiest bank's
  bytes at that rate bind (2 / 11 x 2.81 MB / 39 = 13.1 k); the same rule gives 8 x 39 = 313 B/clk for balanced 2 KB
  pages (in situ >= 287, §4 PF-1). §4 G29c.
- **(PF2) PF-7: the nob / nobw hang reproduces; nob / nobw stay off** (exabox 238927, qb2-120-p05t03, op `pf/ops/pf7` =
  live + NOB_MAX 2 / NOBW_MAX 3, `fp_model/pf/out/exa238927`). ff1_8b M=4096 "auto, auto@2D_NOBW=1, auto,
  auto@2D_NOBW=1" in one process hung at its 4th variant (the nob-2 plan of three transposed N chunks, run for the
  second time; its first run measured 1868.9 us, PCC 0.999881); 237696 (p01t01) hung at the 2nd, 238007 (p04t04) ran
  the sequence. Everything else passed with nob / nobw on: the other cases (qkv4k / ff1_70b nob 2 vs chunks, ff1_8b
  M=2048, qkv4k / lmh_odd / lm_head auto vs chunks), test_automatmul 142 passed / 2 skipped, raw 20, epi 34, 1d 81 (with
  -k "not vocab_head and not interleaved"). Offline the kernels' waits have no cycle (each write_upto waits only on
  output blocks earlier than its own K loop's block; the one-block output CB is drained in (nb - 1) x AMM_OB_Q >=
  subblocks), so the cause is below the kernels' logic or in the transition between programs. The watcher cannot look
  at it as built: under TT_METAL_WATCHER every automatmul program trips "NCRISC accessed unique runtime arg index out of
  bounds" on its first launch (exabox 238954: the plain chunk plan too), because the argument tables (§2.16) leave
  no per-core runtime args and the kernels read theirs from the L1 table (amm_args.h), which the watcher's bound check
  does not know: a false positive. Not the tables either: on per-core runtime args (AMM_DEBUG=ARGTAB=0, exabox 238993,
  p05t03, `fp_model/pf/out/exa238993`) the same sequence hung 2 of 4 processes (at the nob plan's 2nd and its 1st run)
  while 2 processes on tables ran; with ARGTAB=0 the watcher is valid and one watched process ran clean (no NoC
  sanitizer or bound assert). The hang is a rare race inside the nob program: ~1 in 5-10 variants, each hundreds of
  launches of its three chunk programs. Under the watcher (ARGTAB=0) it never hung: exabox 239069, 8 processes x 4 runs
  of the nob plan, no assert (`fp_model/pf/out/exa239069`). The watcher's per-NoC-call instrumentation slows the
  kernels enough to hide it: a timing race in the nob program's NoC traffic, below the kernels' wait logic. Next: a
  device-side ring buffer of each RISC's last wait (DPRINT-free waypoint words in L1) read after a kill, or the nob
  plan with one change at a time (untransposed nob, nob without the interleaved writes, the in1 sender's writes after
  the loop) to find the ingredient. Measured on the way (same process,
  burst / sustained us): qkv4k M=4096 transposed nob 2 597 / 786 vs two chunks 647 / 664 (sustained power-locked),
  ff1_70b 631 / 848 vs 658 / 912, ff1_8b M=4096 auto (untransposed + transposed chunk) 1418 / 1743 vs nob-2 three N
  chunks 1486 / 1869.

- **(PF3, 2026-11-26) PF-7: the nob hang is a NoC wedge of the whole worker grid, not a kernel wait; not linked runs;
  nob / nobw stay off** (exabox 239155, qb2-120-p05t03; op `fp_model/pf3/ops/pf3m` = live + NOB_MAX 2 / NOBW_MAX 3 +
  per-RISC progress words, `kernels/amm_mark.h` (debug copy only); driver `pf3/hw/pf3_hang.py`: the pf_meas sequence
  "auto, auto@2D_NOBW=1" x 3 per process, 10-op trace in 0.25 s windows for 5 s per variant, a watchdog writes HANG
  after 45 s without a window). Reproduced without the stamp program or the clock protocol: 3 hangs in 9 processes
  (h6, h7, h9), always in the nob plan (three transposed N chunks, nob 2, 11x10, pcm 6, M-padded last column) during
  steady-state trace replay (300-1000 ops into the variant), never in the auto (nobw) plan; per-variant times as
  before (nob 1871-1890 us, auto 1758-1789 us at ~0.85 GHz, 2700-2900 launches per variant). State after the hang
  (read from a second process while the hung one still held the die): tt_umd TTDevice `init_tt_device` ok, `is_noc_hung`
  false on both NoCs, `is_pcie_hung` false, but **no worker L1 answers a PCIe read on NoC0 or NoC1** (2 s MMIO
  timeouts on every core tried), and UMD topology discovery times out reading the die's ETH cores (so tt-exalens and
  tt-triage see no device 0): the worker grid's NoC paths are wedged on both NoCs, which a semaphore / CB wait cycle
  cannot do (an idle NoC answers reads). So the progress words cannot be read; the mechanism lives in the NoC / DRAM-
  door traffic of the nob program. Ingredient: **unlinked data multicasts (`pf3/ops/pf3u`: in0 and in1 senders'
  `linked = false`) still hang, 3 of 5 processes** (cost +0.5-1 % only), so the linked transactions are not the
  trigger. **All writes after the K loops (`pf3/ops/pf3w`: AMM_OB_LATE, the output CB holds the nob blocks, in0 slots
  2): 0 hangs in 30 nob runs (10 processes, exabox 239216, qb2-120-p01t01, 2003-2012 us, PCC 0.999881)**, against 6
  hangs in 14 processes (~43 % per process) for pf3m / pf3u on p05t03. Caveats: another die, +6.6 % slower (in0
  slots 2, the tail writes), and its auto plan did not build (the larger output CB clashes), so the nob runs were
  back to back. So the trigger is the nob-only condition "NoC1 output writes (every core, interleaved with the K loop)
  on the NoC1 door tiles while the column-0 in1 senders read the weight on the same tiles and the row-0 in0 senders
  read the activation on the banks' NoC0 tiles"; the non-nob programs write after the reads have finished. A DRAM-
  door (controller / NoC2AXI) wedge would back both NoCs up into the grid, as observed. Not tested: rw_ob's missing
  atomic barrier at exit (`pf3a`), the untransposed nob plan.
  - **Do not read a hung die over PCIe.** qb2-120-p05t03 went DOWN (Slurm "Not responding", 22:04 UTC) after the
    sixth hang of job 239155, whose handler read the worker grid and then probed DRAM / ETH / PCIe / ARC tiles of the
    wedged die over PCIe; qb2-p11t03 dropped off the network at ~20:45 UTC right after `pyluwen` 0.8.2 reads of a die
    that a killed process had left open (70 s per failed read). Rule for hang handling: kill, then `tt-smi -r` at once,
    no PCIe reads of the hung die (`pf3/hw/pf3_inner.sh` now does that); the job's container on p05t03 still needs
    `docker rm -f tcheda-pf3-239155` (queued: exabox 239244, pinned to the node).
- **(PF3) Row-0 read rate by request size: larger requests are faster; the bank pattern, not the size, separates
  pages from strips** (`fp_model/pf3/hw/r0_probe.py` + `r0_probe.cpp`, exabox 239155 die 3, AICLK stamped 1.35 GHz;
  `pf3/out/r0_239155_d3.jsonl`, `pf3/r0_an.py`). 11 row-0 NoC0 readers, 1.5 MB each in 96 KB blocks, own-clock
  intervals (per-reader t1 - t0; the aggregate = 11 x the slowest reader, so BSM-1's core clock offsets do not enter).
  Repeated on qb2-120-p01t01 dies 0 and 1 (exabox 239216, `pf3/out/r0_239216.jsonl`): every case within 2 %:

  | banks per request | ahead | 2 KB | 4 KB | 8 KB | 16 KB |
  |---|---|---|---|---|---|
  | rotating (pages) | block k + 1 before k's barrier | 256 | 281 | 283 | 285 |
  | rotating | barrier per block | 250 | 273 | 293 | 292 |
  | one bank per reader (a strip) | ahead | 199 | 190 | 204 | 209 |
  | one bank per reader | barrier | 197 | 200 | 210 | 214 |

  8 readers rotating: 241 / 237 / 242 / 261; one reader: 42 / 59 / 60 / 59 (2 KB issue-bound: 46 cycles per request);
  the same 11 readers on NoC1: 73 (2 and 8 KB). Read-ahead depth at 2 KB (24 / 48 / 72 requests per block): 268 / 254
  / 258 ahead, 221 / 252 / 255 with a barrier per block. Findings: (1) the door run-ahead (PF2, `pf2/simra.py`:
  287 -> 237 from 2 to 16 KB) is refuted: the rate rises with the request size; `_noc.Sim` at K_RESP 2 gives
  287-297 flat, K_RESP 1 238-250 flat, so >= 4 KB balanced streams run at the K_RESP-2 level, 2 KB pages ~10 % below it
  (the reader's issue under back-pressure, 60 cycles per request with 96 in flight vs 46 with 48). (2) A door feeding
  one row-0 reader alone delivers 18-26 B/clk (banks 3 / 5 / 6 / 7: 19.7 / 23.4 / 25.7 / 24.0), the same door feeding
  two readers 40-56 B/clk in total: a single (door, reader) stream carries about half a channel (63.3 / 2 GB/s = 23.4
  B/clk at 1.35 GHz). `_noc.Sim` gives such a lone stream 40-45 B/clk (channel-bound): a mechanism the Sim lacks
  (mechanism open: not request size, not the path length; the probe of a lone reader per door at its endpoint row,
  MEAS_dm s10.6, got the full channel). (3) The in-situ ">= 287 B/clk for 2 KB pages" (mtp_fc zones) was at ~1.06-1.10
  GHz, where a DRAM-clock-bound term costs fewer AICLK cycles; at 1.35 GHz the same pattern runs 256-268.
  Priced trials, 384 historical 2D plans (`n11/ab/ab_pf3t*.csv`, baseline 49 / 12, mean |log| 0.0496): K_RESP-2 page
  table for every row-0 reader + the half-channel stream cap per (reader, bank) 43 / 10, 0.0628 (the table again, §3);
  the stream cap alone (per (reader, bank), or per door min(channel, readers x half channel), or per reader b x half
  channel over its b banks) 49 / 12, 0.0496: it binds on none of the historical plans. No closed form landed (§4 PF-1).
- **(PF3) PF-6: the backlog depth costs little in isolation.** At 2 KB, 11 row-0 readers with read-ahead, blocks of
  72 requests run 258 B/clk vs 268 at 24 (-4 %), first block landing ~150 cycles per request for all depths: the
  in-situ ibw 16 late landing (R_BAR 2145 vs 2 x 679 cycles per 16 K rows, +58 %) is not the request backlog alone;
  it needs the in-situ neighbours (the in0 / multicast / write traffic on the same doors). Not priced (§4 PF-6).
- **(PF3) PF-3: the PF2 split layout is the K6 erratum, not a wait; the east-end layout still prices the gain; not
  built.** In PF2's layout both halves' row senders sit at their halves' west ends and multicast on NoC1 from the east
  start corner, so each sender's path (west from its column round the x ring) runs through the other half's tree; after
  the x wrap both carry the dateline bit, so in the right half both hold the same broadcast VC number: one half's
  reservation is refused two or more hops past its initiator while the other's linked run holds that VC, which is the
  ISA's flit-loss condition (MemoryMap.md `NOC_CMD_PATH_RESERVE`; README.md: "the only broadcast passing through each
  router of its tree", §1.2 K6). It must not be built. The legal layout puts both NoC1 row senders at their halves'
  east ends (untransposed half: in0 sender in its east column, priced cfg in0_pos "east"; transposed half: in1 senders in
  its east column, i.e. the transposed map mirrored, P(x, y) = (ye - y, x), start-corner row multicast). Priced
  (`fp_model/pf3/hybrid_east.py`, live tree as found): k16k M=4096 552.3 vs 618.6 us, mtp_fc M=4096 92.3 vs 112.0,
  qsa_kv M=2048 32.6 vs 41.8, k16k M=2048 311.2 vs 311.8 (no gain) — the same gain as the west layout. The build
  (two sub-grids in one program, mirrored placement, CB indices per half since K14 forbids two sizes per index, merged
  argument slots, a split plan through `_bands`) is the next step; the prices rest on transposed in0 caps that are
  over-priced by 6-15 % (PF-1), so measure the east-end sender first.
- **(PF4, 2026-11-27) N16-1: the read-ahead in1 sender's period is its own RISC loop; the early issue saves nothing on
  11-column grids; two priced terms replaced** (`fp_model/pf4/`; exp1 `pf4/out_e1.jsonl`, zones `pf4/out_z1_prof.jsonl`,
  TTOP qb2-120-p04t03 d0). Each tree's pick priced in each tree (`pf4/xprice.py`, at the arm's measured AICLK) shows
  the 09:45 / N14 trees under-price every read-ahead plan by 8-20 % but rank ibw right, and the live tree prices the
  large-ibw plans within -3..+2 % and the small-ibw ones 4-13 % under: no single term moved, the ranking did, through
  the read-ahead in1 stream (IN1_R0AGG's 240 B/clk share binds in the model) and IN1_EARLY's removal of its first-response
  gap (L_RD_IN1, ~340 cycles per block).
  - **The early issue changes nothing measurable here** (exp1: same plan, AMM_2D_IN1_EARLY 1 / 0, 8 points x 2 ibw, 2
    rounds, order reversed): within +-1-2 % at every pair except ibw 4 of the wide-pcn points, where it is slower
    (qkv4k M=512 136.2 vs 131.4 us, lmh_odd M=512 177.6 vs 166.2: +8 / +11 % in cycles, at a higher clock, i.e. stalls).
    The small-ibw penalty is the hardware's, not the kernel flag's: sq4k M=512 ibw 4 / 8 90.1 / 84.8 us with either flag,
    ff2_8b M=256 ibw 7 / 16 145.2 / 138.9, bf16_hifi2 M=512 L1 4 / 8 78.4 / 76.9, k512 M=512 ibw 4 / 16 25.9 / 22.8.
  - **Zones (current kernel, mkzone's R_ISS / R_BAR / I1_RECV / I1_MC, each core's own clock): the barrier never waits**
    (R_BAR 39-50 cycles per block on every sender of sq4k ibw 4 / 8 / 16, ff2_8b 7 / 16, bf16_hifi2 4 / 8, qkv4k 4): the
    reads land before the sender needs them and the period is the sender's loop: issue (270 + ~34 per request), the
    receivers' semaphore (~45), the multicast + flag (I1_MC) and ~220 cycles of push / reserve / checks (with zone marks).
    I1_MC per core = the clean multicast (MC_COL_A + MC_COL_PKT per 16 KB: 1183 / 2101 cycles for 52 / 104 KB) + the
    link time of the sender's own next-block responses that turn into its column above the multicast's last row: banks
    5 / 3 / 7 / 6 (endpoint rows 1 / 3 / 4 / 6 of an 8-row grid) share the links r -> 7, banks 1 / 2 / 0 / 4 never
    (`pf4/mcgeo.py`: sq4k ibw 8 +~540 cycles per 34 KB of such bytes; cores without them 2284-2434, with 102 KB 3304-3466).
    The column with the most such bytes ends last (sq4k ibw 8: core (11, 2) 4700 cycles per block vs 4410-4440 on the
    others): it sets the program's span.
  - **Landed (`_cost2d.simulate`, `resp_overlap`):** (1) the in1 stream of a read-ahead sender continues across its
    issue gap, because the doors keep serving the other readers: block k + 1 ends at max(block k's end + rd1 (the
    aggregate share), its issue + L_RD_IN1 + rd1_own), rd1_own = the reader's own floor (its column link, its request
    issue); for both issue orders. The early issue therefore saves time only where the reader's own path binds: router
    M=128 8x4 E1 14.96 vs E0 15.86 us, mtp_fc M=256 10x8 12.49 vs 13.67 (PF's measured -4 / -6.5 %), and nothing on the
    11-column grids (qkv4k M=512 124.71 vs 125.07, sq4k 84.62 vs 85.11; measured equal). (2) MC_COL_RESP (W4d's
    per-16 KB table, the average column) is replaced by the worst column's overlapping response bytes (`resp_overlap`):
    the doors serve every reader all the time, so a share (d + x) / T of the next block's responses crosses the
    multicast's links during it (T = the previous multicast-to-multicast interval), x = ovL d / (T - ovL), at most ovL
    (every such byte, 64 B per link cycle) and one response packet per entering router per 16 KB multicast packet (ovP,
    per-packet round robin where the response turns into the column). No new constant, no switch.
  - Accuracy: exp1's 32 runs priced at their clock, mean |log(P / model)| 0.060 -> 0.039, median P / model 0.983 ->
    0.996; the 384 historical 2D plans (ab_check) 0.0496 -> 0.0487; ab wrong-way 50 / 13 -> 47 / 12.
  - Not priced, open (§4 PF4-1): the early issue's own cost at ibw 4 with wide pcn (qkv4k / lmh_odd / ff2_70b_tp8 M=512:
    3-4 strip segments of 6-8 tiles per reader; two blocks of requests outstanding), which is why those three still
    pick ibw 4. Tried and dropped: N9 / N10's `hol_waits` (1D's merge form) on the row-0 readers gives waits larger than
    the measured period (it is built for the 1D layouts' crossings); the per-bank request VCs on the 2D strips
    (2D_WVC=bank, exp2 `pf4/out_e2.jsonl`) are neutral (+-1 %) at ibw 4 and 8 of all four points.
  - Rejected with this change (§3): the K_RESP-2 row-0 table for the strips (ibw order right on exp1 but the 384 plans
    0.0568-0.0592, 2-5 % under), C_LOOP0 in the untransposed in1 loop (zones support ~200 cycles, but the 384 plans
    0.0514-0.0518).
- **(PF4) Task 2: the "half channel per (door, reader)" of PF3's row-0 probe is request head-of-line blocking on the
  shared read VC, not a stream limit** (`fp_model/pf4/hw/door1.py`, `door2.py`, `r0_probe_vc.cpp`; p04t03, 1.35 GHz;
  `pf4/out_door1`, `pf4/out_door2`). (1) Every stream alone reaches the full channel, 46.45-46.51 B/clk: PF3's readers
  of banks 3-7 one at a time, with their bases swapped, their cores swapped, 8 base offsets 0-16 MB (2 KB requests:
  43.25, issue-bound at 44 cycles each). (2) PF3's 11-reader one-bank case reproduces ([18.5, 23.5, 22.4, 23.7, 31.6,
  46.5, 23.0, 23.0, 19.2, 27.7, 29.5] B/clk); streams 3, 6 and 7 share no link and no door with any other stream and
  still run at half. (3) Moving their requests to other static request VCs restores them: VC = bank & 3 puts banks 3 /
  6 / 7 at 46.46 each (sum 288 -> 351); column-0 doors on VC 1 and column-9 doors on VC 3 restore banks 6 / 7 (44.8 /
  45.5) but not bank 3 (23.7, still behind column 0's doors on its VC). (4) `_noc.Sim` with N9's door acceptance
  (hol_acc = REQ_DOOR_ACC 6.5) reproduces the per-reader pattern ([18.6, 22.5, 22.5, 25.1, 31.4, 44.6, 44.6, 22.6, 18.6,
  22.5, 22.5]; without it banks 3 / 7 run 44.6: PF3's "the Sim gives 40-45"). Mechanism: row-0 readers' requests run east
  along row 0's NoC0 links into the door columns; a request on the default VC that passes a door router where that
  door's unaccepted requests wait (bank 1's door is in row 0's own router row, (0, 2)) waits behind them (N9 P13). No
  closed form landed: the r0 tables stay (the gate is the 384 plans), and on the in-situ strip pattern the per-bank VCs
  gain nothing (above).
- **(PF4) Final A/B, same die, interleaved, order alternated** (TTOP qb2-120-p04t03, run-20261127T034546-83d5da, 212
  cases, no hang; `fp_model/pf4/out_fab/times.jsonl`, `pf4/abcmp4.py`): arms snap945 (S) / n14base (B) / pf4c (the live
  tree as found 03:13 + PF4's `_cost2d.py` only) / pf4s (the tree as found, where pf4c's pick differs); 28 points = the 22
  of N16's 99 where PF4 moves the pick + qkv4k / lmh_odd / ff2_70b_tp8 M=512. pf4c vs the faster of S / B: geomean
  -0.10 %. N16-1's 13: k512 M=512 DRAM +12.9 -> +0.1 % (ibw 16 again), sq4k M=512 DRAM / L1 +8.1 / +4.2 -> +1.0 / +1.7
  (ibw 8), ff2_8b M=256 DRAM / L1 +4.9 / +6.3 -> -0.4 / +1.1 (ibw 14), bf16_hifi2 M=512 L1 +3.1 -> +1.3, ple_key M=256 DRAM
  +3.4 -> +2.8 (1D) and L1 +0.6; **still > 3 %: qkv4k M=512 DRAM / L1 +6.5 / +5.7, lmh_odd +5.1 / +4.6, ff2_70b_tp8 +4.1 /
  +3.0** (ibw 4 kept: §4 PF4-1). New picks that win: ff1_70b_tp8 M=256 DRAM / L1 2D 11x4 ibw 8 118.87 / 116.75 us vs
  135.66 / 134.29 (-12.4 / -13.1 %), qsa_merged M=256 DRAM -5.1 %, router M=256 DRAM (tt in0 sender) -4.1 %, gdn_out M=256
  DRAM -3.1 %, lm_head M=512 L1 1D -1.3 %. Against the tree as found at the 22 moved points: geomean -2.11 %, slower > 1 %
  only ff1_70b_tp8 M=512 DRAM / L1 (11x8 -> 10x8: 151.09 / 149.50 -> 155.10 / 153.85, +2.7 / +2.9 %, within 1.1 % of S / B).


### 2.5 1D activation multicast (`_mode1d.py`)

- **What:** tt-metal's `MatmulMultiCoreReuseMultiCast1D` (mcast_in0) rebuilt on the strip layout, for M = 33-512. One M block per core; n = ceil(Nt/pcn) cores; the bounding box is the multicast rectangle. [M1 line 4-9, 43, 198-200]
- **Why it exists:** every core reads its own weight slice (66-99 readers), while 2D funnels the weight through 11 row-0 readers capped at 218-238 B/clk. tt-metal's 1D was 4-13 % faster than automatmul on L1 input at M = 128-256. [CR 6]
  - Measured after adding it: ple_key M=256 L1 0.80x; bf16_hifi4 M=256 0.80-0.82x; gdn_inproj M=256 L1 0.83x. [release_2026-11-18/docs/release_vs_previous.txt]
- **NoC:** in0 sender and receivers on RISCV_1 / NoC1; in1 reader/writer on RISCV_0 / NoC0. [M1 line 745-781]
- **One in0 sender at the rectangle's SE corner** (NoC1 start corner), with idle cores at the NW end of row 0. tt-metal's (0,0) sender reserves 27 hops. [M1 line 13-16, core_layout line 630-639]
  - Sender kinds: "tt" (2 slots) or "amm" (3 slots).
- **in1:** each core reads its own pcn columns with 2 or 3 slots (both priced). [M1 line 18-22, 404-410]
  - 3 slots: attn_70b_tp4 M=64 ibw32 44.7 / 46.8 us vs 2 slots 43.0 / 45.4; no difference at ibw ≤ 16.
- **Placements blind / near / rows, all offered (W8, 2026-11-19).** [M1 line 67-78, 117-179]
  - Why: "rows" alone cannot place more than ~27-37 cores at Mt = 8, so M = 256 was priced at 103-143 us against 60-95 us measured for row-major (the rc4 regressions).
  - With all three, the rc3h M=256 points come out at measured/model 0.88-1.02.
- **Channel rate:** shared 34.8 B/clk (measured median; 28-42), unshared 47. A second bound is the busiest physical NoC0 link at 64 B/clk. [M1 line 47-60, 193-195]
  - **Superseded (N14, §2.18):** every bank's bytes at the GDDR channel's own rate (63.3 GB/s) + its per-request time by size; a door whose responses share a link with another door's is slowed by the K_RESP = 2 door factor (`door_kresp`); the busiest-link bound stays. The receivers' credits (n - 1 atomics serialized at the sender) gate each in0 multicast.
  - **(N15, §2.18):** a block's DRAM in0 read also waits once for the strip door's committed bursts at its channel (`in0_door_wait`) and for the receivers' credit atomics that land at the sender with its responses; the door factor is evaluated at the program's clock; the NoC1 writer puts banks 4-7 on VC 3.
  - **(N16 -> TRC, §2.18):** N16 priced the 10-call trace's replay boundary per call (6455 + 536 cycles per kernel
    range / TRACE_CALLS, fitted). TRC: the boundary is the reset handshake + the first program's whole dispatch
    (`_cost2d.replay_cyc` from the program's rectangles), paid once per replay; a model's trace does not pay it per call,
    so 1D's price no longer carries it (`terms["replay10"]` reports the contract's share); the in-replay dispatch
    (`terms["disp"]`, near 6.3 k / rows 11.1 k cycles) is the period's floor.
- **Compute:** mm2d_compute.cpp; packer L1 accumulation only when nb > 2; partials unpack to Dst fp32. [M1 line 663, 784-803]
- **Candidates:** pcn; subblock h·w ≤ 4; ibw | Kt, ≤ 40; in0 kind; ns1 ∈ {2, 3}; CBs within 1400 KB. Exhaustive branch and bound. [M1 line 248-302, 509-535]

### 2.6 ROWS (large M, narrow N; `_rowsmode.py`, `wdist.cpp`)

- **Why:** at narrow N the activation dominates (qsa_kv M=4096: 21 MB activation vs 0.7 MB weight). [RW line 6-9]
  - 2D's ten in0 readers in one column cap at ~170-230 GB/s (~108 us).
  - ROWS has every core read its own rows: 110 cores, ~365 GB/s on NoC0.
- **Roles:** astream_out (one-member band, no multicast) on RISCV_0 / NoC0; wdist on RISCV_1 / NoC1. [RW line 11-16]
- **Weight distributed once and resident:** one sender per grid rectangle with linked block + count word, reading block b+1 while b is in flight. No handshake, since no slot is reused. [K/wdist.cpp line 4-13]
  - One sender per rectangle because 8 senders into 2 rectangles took ~69 us for 0.7 MB (shared links).
- **Two rectangles west / east of the DRAM column, one sender each (kept; decided by pricing, K1 2026-11-24).** Crossing is legal (DM s7), but a crossing wdist rectangle cannot be faster, so it was not built.
  - Where the time goes (DM s10.17, qsa_kv M=4096): per 70 KB block, each sender reads 64 strip rows (8 strips × KB 8, 1088 B each), in 6.1-7.7 k cycles (W_BRD). It then multicasts the block, which holds the RISC 1.8-2.1 k cycles (W_BMC). Reads dominate, and both senders read the whole weight.
  - One crossing sender does the same reads plus a multicast to 109 cores. DM s7 puts that multicast at 666-740 cycles per 16 KB, against 537-608 for the west rectangle alone, i.e. ×1.23 → ~2.2-2.6 k per block.
  - What a crossing sender saves is the second sender's DRAM load. That load is 16 × 1 KB requests per bank per block, ~450 channel cycles, which never binds.
  - Price per block: two rectangles 7.9-9.8 k cycles, crossing 8.3-10.3 k (+5 %). With wdist read-ahead (below) the RISC is the bound (64 issues × ~35 + multicast): 4.1 k vs 4.6 k (+11 %).
  - The only crossing design that could gain is two senders alternating blocks into one crossing rectangle, which halves each RISC's work. Rejected: two concurrent path-reserved multicasts into one rectangle are the K6 erratum's hang condition (§1.2).
- **wdist read-ahead (`AMM_WDIST_RA`, wdist.cpp compile arg 8): built, kept off (default 0); measured neutral end to end (K1, TTOP p02t03, 2026-11-24).**
  - What it does: block b+RA's reads are issued before block b's linked multicast, never inside it (K2).
  - wdist itself: the profiled W_SEND for qsa_kv M=4096 DRAM drops 81.7-83.3 k → 68.0-71.2 k cycles at RA 2 (−15 %; L1 I/O 70.3-78.6 k → 63.7-68.3 k).
  - That is the multicast hidden behind reads (~1.3 k of 8.3 k cycles per block), not the predicted −30..−50 %. The reads stay at ~105 cycles per 1 KB request with or without read-ahead, so they are rate-bound per request, not latency-bound (open: NIU outstanding-read cap vs issue; see §4 G14).
  - End to end, RA 0 / 1 / 2: qsa_kv M=4096 DRAM 80.96 / 80.77 / 81.01 us; L1 82.34 / 82.32 / 82.25; shared_fused M=4096 94.76 / 95.07 / 94.96; qsa_kv M=8192 126.26 / 126.23 / 126.65.
  - Why: ROWS is not wdist-bound. The profile's slowest cores are the 18 two-row cores. They finish compute 20-35 k cycles after their last weight and activation arrive, and stay at the same end (106-108 k) when wdist ends 12 k earlier. Their spill-path compute takes ~100 k cycles for 1280 HiFi2 pairs (~78 cycles/pair vs 32 floor; the one-row Dst-path cores need ~23 k for 640). §4 G14.
- **wdist sender at the SE start corner** (`AMM_ROWS_CORNER=start`, code default): −0.4..−2.4 %, never slower. qsa_kv M=4096 L1 87.2-87.5 → 85.2 us. [RW line 215-224; R line 597-600]
- **Extra rows go to the fastest-reading cores** (the 2 east NoC columns, then the bottom rows). [RW line 145-152]
  - Per-core read time is ~55-87 us in the top NoC0 rows vs ~3-16 us in the bottom row.
  - Row-major assignment took 105 us.
- **`ROWS_N1 = 2`:** the top 2 NoC rows read the activation on NoC1, and wdist swaps to NoC0 there. qsa_kv M=4096: 0 rows → 113.2 us, 2 → 98.1, 4 → 108.6, 6 → 128.0. [RW line 29-31, 193-198]
- **Work unit 32 rows** (`AMM_ROWS_TH=32`). 16-row units halve every DRAM request to 1 KB: 83.5 / 109.0 vs 81.7 / 97.6 us. [RW _th line 79-82]
- **wdist priced per block as reads then multicast (QKV, `_cost_bands.wdist_cycles`).** L1 input: 47 cycles per strip-row request (`C_WDIST_RD_L1`, measured in situ with ACT_RA 1) + the linked multicast form with MC_RECV_SLOW; DRAM input keeps the pre-QKV form (QKV-3). With L1 input the all-core activation cap is off (`ROWS_L1_AGG` False: 21 MB read by 42 k cycles on the slowest core). qsa_kv M=4096 L1 priced 66.78 -> 52.55 us, picked again over 2D (64.08): measured 59.66 vs 64.39 (p05t03), 61.98 vs 2D (p01t01). §2.18 QKV.
- **Split weight senders: tried, removed (QKV).** The sender core computes no rows and its RISCV_0 reads the weight blocks while RISCV_1 multicasts. Reader on NoC0: 73 cycles per request (NoC0 carries every core's activation pages; 47 on NoC1), wdist 48 k vs 54 k cycles, but the op is slower (68.72 vs 61.98 us L1, 79.39 vs 72.77 DRAM, sf DRAM 99.51 vs 92.95; two more two-row cores, NoC0 activation slowed). Reader on NoC1 with the multicast on NoC0 from a top-row NW-corner sender: hung NoC0 (exabox 239089, qsa_kv M=4096 L1). §3.
- **One cb_in0 size on every core** (K14). CBs sized within the caller's L1 room (§1.5). Compute is full sync, with p32 partials for fp32 output. [RW line 161-163, 248-270]

### 2.7 L1S: gather and conversion (`_l1s.py`, `l1s_astream.cpp`)

- **GATHER:** BANDS(P, cs, ks) with activation senders reading contiguous shard runs (up to 4), and writers writing straight into output shards. [L line 6-15, program_gather line 159-334; K/l1s_astream.cpp line 4-18]
  - Width, height or block-sharded input (block: ROW_MAJOR only).
- **Choice:** GATHER (priced by the BANDS model) vs the interleaved planner + conversions (1.4 us + bytes / 400 GB/s each way). The cheaper wins, compared only for M > 32. [L line 352-358, 376-390]
  - If there is no L1 room for an interleaved copy, convert to DRAM.
- **NoC pair and layout** come from the interleaved BANDS program's best variant with L1 input. The model does not cover the shard reads. [L line 165-170]
- **Four parallel senders** when P ≤ 2, NB ≥ 8, resident, bank-major strips and Kt·m_r ≥ 64. [L line 241-251] **Inactive since 2026-11-25:** the test needs bank-major strips (`w.kt8 > 0`, `_l1s.py` program_gather) and `k_order` is always natural (§2.2), so GATHER runs one sender per group. The numbers below predate that.
  - qsa_kv M=32 10.6 → 9.1 us; 1024x1024 6.8 → 8.9 (hence the ≥ 64 gate).
  - Also four for 8/16-row tiles: router M=1 9.5 → 8.7.
  - Not for 32-row tiles: ff1_70b_tp8 M=32 64.7 → 66.6.
- **Decode K split** (ks = 2) when (1,1,1), Mt = 1, Kt even and strips ≤ 2 tiles. [L line 424-432]
  - mtp_fc M=32 12.0 → 10.2; router 12.1 → 10.1. Wide strips lose: ff1_8b 127 → 134.
- **Default sharded output:** width-sharded over ceil(Nto/wN) cores, like tt-metal's DRAM-sharded per_core_N. [L default_out_mc line 84-102]
- **Result:** L1-sharded is faster than tt-metal on 48 / 48 points (13 Nov data). [R17]
- **Activation streamer for L1-interleaved decode (P1 / P2, 2026-11-24): built and measured, not adopted.** [M]
  - **Design** (`plan="gather:st=1[,P,cs,ks,th=8|16,form,G,la]"`): an idle core per activation group. Its NCRISC
    (`l1s_wstream.cpp` role 3, weight NoC) reads the pages into a staging CB. Its BRISC (`l1s_astream.cpp` role 3) multicasts
    each landed chunk plus a per-chunk valid word as one linked run. Members run unchanged with S = 1. Face reads
    give 8 / 16-row compute tiles out of 32-row pages, with `FACE_OUT` writes. Pricing is in `_l1s.stream_chunk_model`.
  - **Where the code is:** `qwen38-mm-bw/fp_model/p1/tree/automatmul`. It is not in this tree.
  - **Correctness:** PCC 0.99988-0.999996 on every case. With the streamer in the planner, 8 of the 9 test files
    passed; kargs errors are unrelated (O1's `_dispatch` hashes the test's fake descriptor).
  - **Speed: it loses.** A/B through `automatmul.matmul`, L1 in and out, M = 1-128, qb2-120-p01t01 dies 0 and 2
    (`fp_model/p1/out4/ab.jsonl`), with `_l1s.stream_choice` as the dispatch rule (AMM_STREAM=0 vs 1):
    - The rule picked the streamer on 53 of 70 points. It was slower on 30 of them (> 1 %), up to 1.68x (k16k M=32,
      38.9 → 65.3 µs) and 2.55x (shared_fused M=32 d2), and within ±1 % on 13.
    - It was faster on 10, by 1-11 %: ff1_70b M=64 −5 %, mtp_fc / router M=64 −4 %, shared_fused M=32 d0 −11 %,
      tiny M=32 d2 −8 %.
    - The offline predictions (router M=128 17.5 → 14.2, k16k M=128 70.1 → 51.0) measured 17.3 and 78.0.
  - **Mechanisms the model misses** (device profiles `fp_model/p1/out4/prof_st_*`, zones S_READ / S_SEND):
    1. The reader lands 2 KB L1 pages at 59-118 cycles per page (17-35 B/clk), against the 33 cycles the model takes
       (64 B/clk eject). It depends on where the streamer sits: q27 ks1 is 18.8k cycles on die 0 and 9.4k on die 2.
       th=8 face reads cost ~40 cycles per 256 B request.
    2. The multicast into a 90-110-core rectangle runs at ~21 B/clk (S_SEND trails the last landing by 4-6k cycles).
       DM s4 measured the same: 619-735 cycles per 16 KB packet. The model takes flit rate plus 0.9 cycle per
       destination.
    - One streamer therefore carries the whole activation of a ks = 1 decode at ~13-21 B/clk. The member-sender
      path with S ≤ 4 parallel senders is faster.
  - **Retry only with** both rates priced from their mechanisms (the reader's route against the weight streams, the
    receivers' write ports), and several streamers per group.

### 2.8 Compute kernels

- **`compute.cpp` (BANDS / ROWS / L1S):** SPILL = 0 is one Dst block over all K. SPILL = 1 uses subblocks packed every KCB blocks into fp32 partials with packer L1 accumulation, then one copy-out. One binary templated on (W, SBH, SBW). [K/compute.cpp line 4-14, 276-285]
- **`mm_fast.h` row MOP:** one MOP per K step covers a whole output row and all fidelity phases. [K/mm_fast.h line 4-12; HW line 37-39]
  - Measured LoFi 16.1-16.6 vs 17.3-18.3 with matmul_block; HiFi2 32.1-32.6 vs 34.3-34.9; HiFi4 64.1 vs 66.3.
  - LoFi is at the hardware floor. Only for 32-row tiles (8/16-row tiles and tall subblocks keep matmul_block inside automatmul's kernels). tt-metal's matmul_block compute kernel (`AMM_FAST_MM=0`) was removed 2026-11-25 (§3).
- **Builds on tt-metal main (MAIN, 2026-11-26; TT1-2 closed).** Main's LLK (21a3626) gave `matmul_configure_addrmod`
  a third template parameter (`ROW_MOP`: main now has its own row MOP) and ct / rt arguments, and its `ckernel.h` no
  longer includes the sfpi compiler's `lltt.h`. `mm_fast.h` now sets the within-tile walk ADDR_MOD_0, 1, 2, 4 itself
  (`tile_walk_addrmod`, the LLK's 32x32 non-transposed values, identical in aa12bcf, 27250736 and 21a3626; the row MOP
  already set ADDR_MOD_3, 5, 6) and includes `lltt.h` explicitly, as main's own `llk_lib/hal/replay.h` does;
  `amm_act.h` includes `lltt.h` for its `lltt::replay` SFPLOADMACRO schedules. Each tree's `lltt.h` matches its own
  sfpi compiler, so no feature test or switch is needed. Nothing else in the op's kernels or Python needed a change.
  - Tests [M] (release set + kargs; ccl on main): main 21a3626 qb2-120-p11t03 d0 and exabox p04t04 (job 237257): 146/2,
    77/2, 127, 241, 118, 108/1, 82, 11, 7, ccl 38 (p11t03), all passed; aa12bcf + mixed.patch (p11t03, `~/tt1/ttm-old`):
    the same counts; 27250736 (exabox p02t05, job 237256): the same counts. Before the port, main failed every
    program built from a kernel including `amm_act.h` (act 75, act_fast 116, epi 69, raw 12, 1d 4: `'lltt' has not
    been declared`) and every compute kernel including `mm_fast.h` (TT1 G8).
  - Floors on main [M] (`fp_model/main/remote/probe`, `llk/mm_probe.py` with the live `mm_fast.h`, one core, resident
    operands, fp32 Dst, KT 64, slope of 4 vs 36 reps at 1.35 GHz; p11t03 d0): mm_fast LoFi 16.06 (1x4) / 16.56 (2x2) /
    16.13 (1x8), HiFi2 32.07-32.13, HiFi4 64.07-64.13 cycles per tile pair; matmul_block on main 17.25-17.55 / 34.25-34.56
    / 66.25-66.56, i.e. main's matmul_block did not reach the row MOP's rate in this probe. aa12bcf on the same die:
    identical to 0.05 cycle. (The 1x8 shape's PCC 0.68 is the probe's half-sync fp32 Dst holding 4 tiles, both
    variants alike; its timing is valid.)
- **Steady 2D rate:** bf8 LoFi 16.00 = MVMUL floor. The shipped "20.3 vs 16" was handshake 1.5 + reload 2.3 cycles per pair. [CP s12]

### 2.9 Epilogues, fused activations, output dtype

- **ReLU** is the packer's ReLU: free, applied only to final packs, never to fp32 partials. [K/compute.cpp line 15-19, 56-62; R line 270-271]
- **SFPU activations** run on the pack thread over the final Dst tiles (tt-metal's apply_activation_from_pack pattern). [K/amm_act.h line 4-7]
  - BANDS Dst: after all of K. Spill / K split: in the copy-out. 2D/1D: per subblock on the last K block. [R line 398]
- **Form H default** (`AMM_ACT_FAST=3`, `ACT_ROWS=1`; chosen on QB2 p01t01, 2026-11-18): 2^t from clamped t+127 and a cubic, max rel error 2^−13.25. [HW line 130-133; K/amm_act.h line 75-106; NRN 4]
  - Cycles per SFPU row: silu 20.9 (form 1: 31.4; tt-metal fp32: 53.1); sigmoid 19.8; gelu_tanh 24.2; erf gelu 30.2 (tt-llk 75.1); SwiGLU 11.4 per computed tile.
  - Accuracy: within 0.16-0.74 points of tt-metal fp32's correctly-rounded share; finite on ±1e4.
  - Every form is at its instruction count plus 1 per SFPSWAP plus ~0.8 loop. [R line 324-331]
- **bf16-grade forms only for bf16 output.** An fp32 output keeps tt-metal's code. [HW act_variant line 143-149]
- **Rows form (decode):** SFPU only on faces 0-1 and on the rows holding valid data (R ≤ 4: 1/8 of the work). Bit-identical on valid rows. [K/amm_act.h line 22-25; HW line 156-166; R line 316-320]
- **Price:** cycles = a + b·r per op (act_probe on p02t05, residual ≤ 4 cycles, tanh 10). Added as a tail to the core's end, not as TDP activity. [HW line 205-235, 284-290]
- **SwiGLU epilogue:** the pack thread writes silu(gate)·up into the gate tile and packs even tiles only. [K/amm_act.h line 28-32, 547-550; GP s3; R line 390-418]
  - Requires the automatmul compute kernels.
  - Model, fused vs two calls: 27B MLP M=32 57.1 vs 61.7 us; Flash-Next shared M=2048 58.7 vs 108.5.
  - ACT_CYC["SWIGLU"] 882 / 445 is an estimate pending test_swiglu_sfpu_cycles.
- **fp32 output** in every matmul mode (`dtype=ttnn.float32`: BANDS, 1D, 2D, ROWS, GATHER, the L1S conversion route); the fused MLP (`_mlp.py`, bf16 only) and the CCL calls (`_ccl.py`, no dtype argument) are bf16 only, packed straight from fp32 Dst or partials. Cost: +0-4 %; +17 % on the output-bound 27B o_proj M=128. [GP s3]
- **AMM_P32 = auto:** [HW line 258-281; NRN 5]
  - K-split partials always use UnpackToDestFp32 (accuracy, see §2.3).
  - The spill copy-out uses it only for an fp32 output: bf16 was bit-identical at +1.2 % time.
- **Correctness is judged by accuracy** (PCC ≥ 0.9998 vs fp64; bf4 ~0.993), never by bit-exactness. [BV2 rule 4; R18 Numerics]

### 2.10 Clock model and per-die calibration (`_clockcal.py`)

- **Contour measurement:** automatmul's own L1-resident 2D compute (clk_feed / clk_drain / clk_mm2d), randn inputs, sub 1x4, pcm4 × pcn8 × ibw8 × 8 blocks, at 32 / 55 / 88 / 99 / 110 cores × 6 precisions (99 added by CLK: a die whose 110-core point is on the clamp keeps a measured point between 88 cores and it). [CC line 6-12, 39-43, 250]
  - AICLK = Δwall cycles / Δhost between 0.15 s and 0.3 s runs. That matches 1 s / 2 s runs within 0.3 % median (1.2 % worst). It never polls telemetry (K15).
- **Source priority:** [CC line 14-24, 129-140, 220-232]
  1. AMM_DIE_CONTOUR;
  2. the cache `~/.cache/automatmul/contour_<chip id>.json`, checked against the firmware version;
  3. the default TDP_P03T08.
  - Calibration is opt-in: ~1 s per point, 30 points.
- **Mesh:** the pointwise-minimum contour, since the slowest die sets an SPMD program's time. [CC merge_min line 104-115]
- **Why per die:** p01t01 is 11-12 % below p03t06 at 110 cores. With its own contour, W8's traced errors moved from −3.8..−5.6 % to 0.0..−2.3 %. [R2 W11 item 1]
- **Warm-up of 2 s** removes the cold bias. Untested on hardware; rerun w11_cal.py. [W7H W11]
- **Re-application:** cached raw points are reconverted on load, so a later DUTY_K change applies to old caches. [CC line 62-67]
- **(CLK, 2026-11-26) Floor and censored points.** `_cost2d.clock` never returns less than `C["F_MIN"]` = 0.800 GHz
  (§1.8), and `solve_clock`'s lower bracket starts there. A contour point within `F_CENSOR` (2 %) of it is on the clamp:
  `_cost2d.censor` turns it into (0.800, G x 0.800 / f), the probe's activity at the clamp clock (power >= TDP there, so
  the contour reaches the floor at or before that activity; past it the clock is the floor whatever the contour), and
  drops any point past it. It runs in `contour_from_mb1a` (cache records) and on plain contour files. Before: the live
  model's lowest clock was 0.772 GHz (ff1_70b_tp8 M=4096 on p01t01's contour) and p01t01's 110-core points were read
  as TDP equilibria. [M; D]
  - Uncensored probe near the clamp (`fp_model/clk/hw/clk_probe.py`, TTOP qb2-120-p03t08, fw 19.8.1): the contour
    kernel at 32 / 55 / 77 / 88 / 94 / 99 / 104 / 110 cores, five precisions: n x f rises smoothly through 0.87 GHz
    (bf8 LoFi 87.2 / 89.9 / 92.0 / 94.0 / 96.2 at 88-110 cores); no point of the contour kernel reaches the clamp on
    this die, the FASTBLK kernel does at 110 cores (0.808).
  - p01t01 (exabox 236980): bf8 LoFi 0.923 / 0.887 / 0.857 / 0.833 / 0.802 GHz at 88 / 94 / 99 / 104 / 110 cores, bf16
    HiFi2 0.803 at 104 and 110: its 110-core points are on the clamp (as 236461's 0.811 / 0.806), and the contour reaches
    the floor between 104 and 110 cores, not before (the censored line from 236461's 88-core point was 4 % low at 104).
    p04t04 (exabox 236981, its first contour): 0.959 GHz at 110 cores bf8 LoFi, 1.000 HiFi2, 0.910 bf16 HiFi2: 10 %
    above p03t08 and 20 % above p01t01 (it was priced on p03t06's contour). Cache records for all three dies:
    `fp_model/contours/{p01t01,p03t08,p04t04}_clk.json` (AMM_DIE_CONTOUR format, censored on load).
- **(CLK) DUTY_K above duty 0.89 from uncensored same-die A/B: measured, not landed.** The FASTBLK kernel (B: pcm 4 pcn 12 ibw 8 nb 16,
  d 0.894 LoFi / 0.945 HiFi2 / 0.972 HiFi4; C: pcn 16 ibw 16 nb 16, d 0.944 / 0.972) on 55-99 cores against the
  contour kernel (A) of the same session: power per cycle ratio r = A's n x f at B's clock / B's n x f, within
  +-0.5 % over 55-99 cores, so "clock = contour(busy cycles x k)" holds across loads (`fp_model/clk/duty_fit.py`).
  Three dies agree within 1 % (p03t08 fw 19.8.1; p01t01 fw 19.6 and p04t04 fw 19.17, exabox 236980 / 236981): bf8 LoFi
  k(0.894) 1.132-1.136, k(0.944) 1.152-1.154; bf4 1.129-1.131 / 1.146-1.150; bf8 HiFi2 1.067-1.072 / 1.076-1.080;
  bf16 HiFi4 1.018-1.025: power per busy cycle is a kernel property, not a die one.
  - bf8 LoFi k(0.894) 1.135 (CP s12's clamped 0.800 point gave 1.134: censored, but right by chance: it was read off
    p03t06's contour on p02t05), k(0.944) 1.154 (the old extrapolation: 1.208).
  - bf4 LoFi k(0.896) 1.130 (was 1.108), k(0.946) 1.150 (extrapolated 1.166).
  - bf8 HiFi2 k(0.945) 1.067, k(0.972) 1.076 (was 1.04 at 0.96, never measured: the 3-7 % HiFi2 over-clock of CP s12).
  - bf16 HiFi4 k(0.972) 1.018 (was 1.0, from p02t05 vs p03t06).
  - Power per cycle saturates above d ~ 0.9 at every precision; the LoFi slope beyond 0.944 is 0.38 per unit of duty.
  - The table stays as it was (s12's clamped bf8 LoFi point equals the uncensored value). With the new points the
    priced prefill error improves (below) but 26 rc7b picks move between 2D near-ties (ibw / chunks / sender, all 2D)
    and measure 1.3 % slower on p03t08 (geomean of 18 off-step pairs; 2 faster, 4 slower by > 1 %: k512 M=512 DRAM
    ibw 16 -> 8 23.22 -> 25.65 us, gdn_inproj bf16 HiFi2 M=4096 DRAM 548.2 -> 598.2; `fp_model/clk/out/pk1`). Those
    pairs run at the same AICLK in situ (1.288 / 1.301, 0.866 / 0.865 GHz) while the model's duty splits their clocks:
    the in-situ duty `kernel_busy` derives (compute cycles per pair only) is wrong for these plans, and a steeper k(d)
    amplifies it (§4 CLK-5). Lands with that fix. [M; CLK]
- **(CLK) Effect on priced vs measured** (rc7b p1-p3 + rc7c p1 traced sweeps, the plan that ran priced at its die's
  contour, `fp_model/clk/pvm.py`, mean |log error|): p01t01 prefill 0.0498 -> 0.0480 with the clamp + censoring
  (landed; 20 of 441 points move > 0.5 %); with the unlanded DUTY_K points 0.0454. Decode / mid unchanged; p04t04
  prefill 0.0468 (priced on p03t06's contour: p04t04 has none). ff1_70b_tp8 M=4096 DRAM on p01t01: model clock 0.772
  -> 0.800 GHz, error +4.0 % -> +0.5 %; the 110-core censoring raises bf16 HiFi2 / qkv4k / lmh_odd 2D prefill prices
  0.5-1.3 % toward their measured times. With the CLK contour records (each die its own, censored): p01t01 prefill
  0.0400 (median model / measured 0.961 -> 0.974), p04t04 prefill 0.0468 -> 0.0321 (median 1.046 -> 0.987: its
  over-price was the borrowed contour), all 441 points 0.0443 -> 0.0403. Picks: none move on the default contour (rc7b
  points on p03t08's harvest, `fp_model/clk/pickcmp.py`). [M; CLK]

### 2.11 Mesh

- `prepare_weight(mesh, …)` builds one SPMD program; dies must share the coordinate map (§1.9). The clock is the minimum contour (§2.10).
- Mesh timing with four dies loaded is not measured. [R17 Mesh; RB s14]
  - The 27B 42 vs 15 us case was die geometry (die 2's pull-relay plan), not the mesh; the mesh adds 0.1 us. [RB s14]

### 2.12 M2 (qwen3.8-27b-qb2) kernel features: what automatmul takes (F1, 2026-11-24)

These are M2's repo kernels, local copy `qwen27b-tt-automatmul/repo/extra_code/qwen38/decode_linear/`. The pricing behind each decision went to main on 2026-11-24. Full notes: `qwen38-mm-bw/fp_model/F1_HANDOVER.md`.

- **Fused decode MLP: taken (`_mlp.py`; kernels `mlp_wstream.cpp`, `mlp_astream.cpp`, `mlp_compute.cpp`, `amm_phase.h`).**
  - API: `prepare_mlp(device, W_gate, W_up, W_down, ...)`, then `mlp(x, w_mlp)`.
  - Mechanism: in a DRAM-bound decode MLP, two calls leave the DRAM idle across the program boundary. The idle time is gate|up's tail after its last weight byte, plus down's launch overhead, plus down's first-response head. One program streams down's strips behind gate|up into a separate ring. That ring fills while the hidden is produced and exchanged. [NM until job f1mlp]
  - Kernel structure: the BANDS P=1 kernels are included twice, once per phase, each in its own namespace with its args at a base (`amm_phase.h`: `get_compile_time_arg_val` / `get_arg_val` offset by `AMM_CT_OFF` / `AMM_RT_OFF`). `astream_out.cpp` takes `TensorAccessorArgs<12 + AMM_CT_OFF>` (0 in normal builds).
  - Phase A writes the hidden to an L1-interleaved tensor. Every phase-A writer then increments semaphore 7 on every phase-B activation sender (one round). Semaphore 7 is the K-split partial semaphore, unused at ks=1, so the MLP plans ks=1 only. Phase B's semaphores are A's + 8 and its CB ids are 2/3/17/26/27. 16 semaphores in all.
  - Why not M2's all-to-all hidden reads (vp_mlp_writer.cpp)? Phase B then reuses BANDS' priced activation multicast unchanged, and the hidden leaves L1 once instead of 32 times.
  - Planner (`mlp_price`): the op's own `estimate5` for each phase (P=1, cs 1-3 each, ks=1), with the CB room split searched (B's share 0.2-0.5). They are composed as `A + B − tail_A − ovh_B − head_B + idle`, where `idle = max(0, tail_A + X_XCHG_US − B ring cover)`. The fused program runs only when it beats the two calls' own plans. `X_XCHG_US` = 1.5 us is a prediction [NM]: write plus atomic round trip plus the first hidden chunk. Zones H_SIGNAL / H_WAIT measure it.
    - **Since 2026-11-24 (F2): priced through N2's hooks (§2.18).** The exchange is `_cost_bands.xchg_cycles(nw = 32 x csA writers, tile_bytes = th x 64, dests = B's cores)`: last hidden write + ack, the atomics serialized at the sender, B's first L1-interleaved chunk read, and its linked multicast, all from `_noc` terms. It comes to 1.25-1.55 us at the plans' clock, against F1's 1.3-1.56 us. The composition is `_cost_bands.chain_price(pA, pB, ring_bytes_B, core_bytes_B, xchg_us)`: the same formula, now owned by the cost model. F1's `x_xchg_cycles` stays only as the record of the first prediction.
    - Offline (stub device, working tree): small M=8 8.46 us fused vs 10.23 us split; fn M=8 9.73 vs 11.43; 27v M=8 99.04 vs 103.30; 27v M=32 99.84 vs 103.80; 27d M=8 141.13 vs 144.73 (`fp_model/f2/mlp_price_wt.py`). [NM until job f2a]
  - Model, 27B per die, two calls → fused: verify (gu bf4, down bf8, LoFi) M=8 103.3 → 99.9 us, M=32 104.1 → 99.9 us (M2's VProjMLP measured 97.8); drafter (bf8 HiFi4) M=8 144.7 → 141.1 us; Flash-Next shared expert (2560/160) M=8 11.4 → 9.9 us.
  - Restrictions: M <= 32; both weights at one math fidelity (one compute kernel); strip layouts; interleaved I/O. Anything else runs as two calls.
  - **Status: gated off** (`_mlp.FUSED_AUTO = False`; only an explicit `plan="fused"` runs it).
    - Its first device run hung a die: job f1rerun, TTOP qb2-120-p02t03, 2026-11-24 ~12:41 UTC, small 1024/512 M=8. The board stayed wedged after `tt-smi -r`.
    - Bisection is job f1dbg: phase A alone / B alone / both, watcher on, `tt-smi -r all` and a device-open health check around every case.
    - Since then the planner also requires both phases to share the activation NoC (one kernel per RISC).
    - Set `FUSED_AUTO` True only after it passes on hardware, and record that here.
    - **f1rerun root cause (F2, 2026-11-24): a phase pair built for opposite NoCs.** f1rerun's code had no swap filter. On the device the planner then picks, for small M=8: A swap=True (activation on NoC0), B swap=False. For fn M=8/32: A swap=True compact, B swap=False. 27v / 27d were unaffected (`f2/results/out_a/plan.jsonl`, job f2a).
      - `_merge` runs both phases with phase A's kernel configs. Phase B's NoC1-ordered multicast rectangles were therefore issued on NoC0, so the rectangles wrap the torus and their ack counts never match. The DRAM reads also went out on the other NoC: a hard hang.
      - Fixed by F1's filter plus F2's guard in `_run_fused` (`infoA.noc_a != infoB.noc_a` raises).
      - Proof so far (job f2a, TTOP p02t03 on X2's hold, no watcher): small M=8 fused, 50 back-to-back calls plus 20 x 8 trace replays, every output bit-identical to the first, PCC 0.999637 against the stored-weight fp32 reference (= split). Traced: fused 11.57 us vs split 12.24 (priced 8.21 vs 10.19).
    - **Second hang, open: fn (Flash-Next shared expert 2560/160) M=8 fused** with the filtered plan (A csA=2 aside swap=False, B csB=3 onerect swap=False). It hung after setup. After the kill and `tt-smi -r all`, the device-open health check hung at "Starting devices in cluster completed" (job stopped at 14:56). Triage could not run after the kill: the inspector needs the live process.
      - The harness now triages at 100 s while the process lives (`TT_METAL_INSPECTOR=1`, `TT_METAL_LOGS_PATH`). `F2_ISOLATE=1` runs fn phase A alone, phase B alone, then both. It needs a fresh hold.
      - That A plan (cs=2 on one-pair strips) and that B plan (cs=3 on 2-3 tile strips) were never run as split programs: the split path picks other plans. Their BANDS programs alone are not yet proven.
      - `FUSED_AUTO` stays False.
    - **Root cause (F3, 2026-11-24): a multicast with no destination, in BANDS, not in the fusion.** [M, exabox job 233310]
      - Phase A of that plan is P1 c2 "aside" on the fn gate | up weight. The weight has 5 pair strips, so 5 members: 4 readers by the west DRAM column and bank 4's reader east of the middle column (`fp_model/f3/lay_off.py`, offline geometry).
      - "aside" makes one sender group per side. The east group therefore has one member: it is its own sender, `nrecv = 0`, and its rectangle is just itself (ndst = 0).
      - `noc_async_write_multicast` (and the linked valid-word multicast after it) to a range that is only the sender breaks tt-metal's contract (`dataflow_api.h`: "The destination range must not be just self"; num_dests must be non-zero).
      - Small M=8's phase A (16 pair strips, 8 + 8 per side) never has a lone side member, which is why it passed.
      - Fix: `_bands.mc_rect_args` leaves out every rectangle that holds only its sender (there is no one to send to). Arg 23 (nrect) is the number kept. `program5` and `_l1s` (which has the same rectangle code) use it; the kernels are unchanged. Any standalone BANDS / L1S plan with a lone side member had the same latent hang.
      - Not yet in `_cost_bands` (N3): the model still prices that sender's empty multicast.
      - Exchange price: `_mlp._writers` now counts the phase-A members program5 lays out (fn: 5) instead of 32 x csA (64). Every member's atomic is serialized at the phase-B sender (10.3 cycles each), so the old count overpriced fn's exchange by ~0.45 us.
      - **Proof (exabox job 233310, qb2-120-p01t01, aa12bcf + release.patch, working tree + fix; `fp_model/f3/results/exa_233310`).** Reset and health check passed at the start and after every case; no case hung.
        - On the device, each phase of F2's plan ran as an ordinary BANDS program (`f3/f3_phase.py`, program5 + generic_op), 20 calls, bit-identical.
          - fn phase A (P1 c2 aside), M=8 and M=32: groups (S=4, 4 members) and (S=1, 1 member: core (7, 9)). The lone sender now has nrect = 0; before the fix it multicast to ndst = 0. PCC 0.99994.
          - fn phase B (P1 c3 onerect): 80 members, one sender, 109 destinations. PCC 0.99997.
        - Fused, F2's plan forced, AMM_ARGTAB=0: phase A only, phase B only, and both all ran.
        - The 50-call + 20 x 8 trace-replay protocol through the working tree's `_dispatch.Launcher`: every output bit-identical to the first, PCC equal to split.
          - Shapes: small M=8; fn M=8 / 32 (the planner's plan and F2's plan forced); 27v M=8 / 32; 27d M=8; fused and split.
          - PCC_q: small 0.999637, fn 0.99991 / 0.99990, 27v 0.99885, 27d 0.99991.
        - The old package's hang was not re-run (it wedged p02t03 past a reset).
      - Same protocol, second node: TTOP qb2-120-p02t03, the node that hung, on X2's hold. 37 cases rc=0, health OK throughout, every MLP shape bit-identical (`f3/results/ttop_p02t03`).
      - **Which releases plan a zero-destination multicast** (offline, `f3/mc0_scan.py`, `f3/results/mc0`). Method: each package's own planner pick, rebuilt with its `_cost_bands.build`; 2736 plans per package.
        - Coverage: Flash-Next, the general sweep, the 27B projections and the paired gate | up weights; M 1-4096; DRAM / L1 I/O; th None / 32; offline geometry anchors 6 and 7.
        - Release 11-18 (c7614c6): none. No layout (P 1-10, cs 1-3) of these shapes even has a one-core side rectangle, and 11-18 has no paired weights.
        - rc5 / rc6: the paired 2560x320 gate | up (Flash-Next shared expert) at M 1-32 with DRAM I/O, planned P1c1k2 "aside": lone groups at (7, 4) and (7, 9).
        - Caveat: harvesting that moves a lone reader across the DRAM column is not covered by the offline geometry.
      - **Test:** `test_no_zero_destination_multicast` (the branch's `test_automatmul_kargs.py`, with the 2560x320 SwiGLU weight added to SHAPES). No recorded astream_out / l1s_astream / mlp_astream sender may have a 0-destination rectangle, and the sweep must build at least one one-member sender group.
        - Live tree: 7 passed (1092 lone senders exercised).
        - rc6: fails, 1104 zero-destination multicasts, so the test catches the bug.
      - **Second bug found on the way: `_dispatch.Launcher`'s per-core-args path dropped the slot offsets (F3, fixed).**
        - With AMM_ARGTAB=0, iso_fn_AB's calls 2-10 were wrong (PCC 0.107); the Launcher path (tables) was right.
        - Cause: a kernel left on per-core args (AMM_ARGTAB=0, a full table store, or a kernel that cannot be wrapped) is patched per call with `arg = io address`. The fused MLP's weight-strip args are `W + strip offset`, so every strip read from the weight base after the first address change.
        - The table path keeps (io, offset) per arg and was right.
        - Fixed in `Launcher` and `MeshLauncher`: core slots carry `offset = arg at build − io address` and are patched to `address + offset`. Re-check on hardware: job 233420, stage argtab0.
      - `_dispatch.ArgArena._chunk`: a device with no table store falls back to per-core args, as when the store is full. A stand-in ttnn / torch counts as such a device: the device-free kargs test's recording fake, or an empty torch stub. It warns once. Both copies of test_automatmul_kargs.py now pass on the live tree with AMM_KARGS_QUICK=1: 6 / 6 each (Mac, no torch). The copies are the branch's and `stream/probes/fp`'s older one without `_dispatch.ENABLED = False`.
  - **Fused vs split, measured (F3, 2026-11-24; traced us per call; exabox 233310 p01t01 / TTOP p02t03).** `FUSED_AUTO` stays False: fused loses where the model priced a win.

    | shape (plan) | fused | split | priced fused / split |
    |---|---|---|---|
    | small M=8 (A c2 aside, B c1 compact) | 10.82 / 10.90 | 9.09 / 11.80 | 7.03 / 9.83 |
    | fn M=8 (A c1 compact, B c3) | 12.06 / 12.14 | 11.49 / 11.51 | 11.30 / 13.71 |
    | fn M=8, F2's plan forced (A c2 aside) | 19.47 / 19.52 | | |
    | fn M=32 | 12.34 / 12.38 | 13.69 / 13.56 | 11.54 / 13.96 |
    | 27v M=8 (A c1) | 109.8 / 109.8 | 103.3 / 102.5 | 102.9 / 107.3 |
    | 27v M=32 (A c2) | 103.2 / 100.8 | 104.0 / 103.2 | 103.6 / 108.0 |
    | 27d M=8 (A c2) | 156.4 / 151.6 | 154.3 / 150.9 | 147.4 / 151.3 |

    - Small split is 9.09 on exabox (aa12bcf build) and 11.80 on TTOP (tt-metal-mixed build). It is the same package on two builds, which shows how much the program-boundary cost varies between them.
    - Mechanisms, from per-core zones (`f3/core_tl.py`, `zone_cores.py`, `xchg.py` on `results/exa_233310/prof_*`; sent to N4, who owns `_cost_bands`):
      - **M1: phase-B readers on cores with no phase-A strip start at t = 0.** `pb::run` runs at once on a core that is not an A member, so it streams down's weight during A's whole weight phase. `chain_price` assumes B's ring fills only in A's tail.
        - small M=8: A's weight read takes 5.25-5.29 us fused vs 2.79-3.63 split, while 32 B-only cores read down's 0.56 MB. A + B (1.67 MB) took 5.27 us (317 GB/s), so A finishes when both are read.
        - fn M=8: A's weight read 4.13-5.31 vs 3.29-4.66 us (76 B-only cores).
        - fn M=8: A's activation (x, L1-interleaved over every core) also finishes 1.8 us later. Hypothesis, not isolated: the banks sit on cores whose NIU is absorbing the B stream.
        - Kernel answer, `AMM_MLP_BGATE=1` (default off until measured): each phase-A reader, once its strip is read, releases its bank's B-only readers (semaphore 15, B's unused K-split one); a B-only reader waits for all its bank's A readers. Test: exabox job 233420, stage bgate.
        - **Measured with the B gate (exabox 233420; zone W_GATE on 32 / 46 cores).** The gate holds the B-only reads until 6.2-6.5 us (small) or 4.9-6.4 us (fn), yet nothing gets faster: small 10.87, fn M=8 12.06, fn M=32 12.29, 27v M=8 109.8 us, all bit-identical.
          - Small: A's weight read still takes 5.21-5.31 us, so B's prefetch was not what slowed it.
          - fn: A's read shortens by about 0.5 us (3.64-4.80), but B then starts later and the hidden arrives later (H_WAIT end 9.95 vs 9.49).
          - The gate stays off.
      - **M1b (the real small-M=8 cause): a column split that splits nothing.** The fused planner picked csA = 2 for small, whose 16 strips are one gate | up pair each. Pairs stay whole, so `strip_set(2)` returns the same 16 strips and cores, but each is read row by row: 2-tile (2 KB) requests instead of 16 KB blocks.
          - With 8 requests in flight a reader is then latency-bound: 64 KB per core in 2 KB requests is 4 round trips of about 1.3 us, i.e. 5.2 us.
          - Measured: the same 16 cores read their strips in 5.21-5.31 us at cs = 2, against 2.79-3.63 us in split's cs = 1 program.
          - The model prices both at 5.28 us.
          - `_mlp._splits` now skips any cs > 1 that splits no strip. (`_bands.plan` has the same rule as `cs > max width`, which misses pairs: N4's / main's call.)
          - Re-measure: job 233505, stage proof.
      - **M2: strip imbalance at csA = 1 (27v M=8).** 24 readers have 4-pair strips and 8 (the bank anchors) have 5. Their reads end at 43.7-47.1 vs 58.8-59.8 us, while the neighbours' B rings fill (5.5 us of cover) and then wait for the hidden at 65.07.
        - Priced A: 59.5. Measured to the last hidden write: 64.7.
        - Split's own plan uses cs = 2: 54.1 measured, 57.5 priced.
        - So the fused planner's cs = 1 pick is a misrank of the model's cs = 1 price.
      - **M3: 27d M=8 loses 2.1 / 0.7 us against a priced 4.0 us gain.** Not profiled yet.
      - **M4: the model over-prices split at small shapes** (small 9.83 vs 9.09, fn M=8 13.71 vs 11.49).
    - **Hidden exchange measured (zones H_SIGNAL / H_WAIT; task 3, sent to N4):**
      - H_SIGNAL per writer (write barrier + atomics + atomic barrier): median 0.316-0.330 us, max 0.33-0.38, for 5-64 writers.
      - Last hidden write end -> B sender's H_WAIT end: 0.264 / 0.269 / 0.281 / 0.287 us (small, fn, 27v M=8, 27v M=32). This is independent of the writer count: writers finish spread out, so the `10.3 x nw` atomic serialization does not apply.
      - H_WAIT end -> first hidden chunk read done (L1-interleaved): 1.09 / 0.82 / 1.17 / 1.16 us.
      - Total: 1.36 / 1.09 / 1.45 / 1.45 us vs priced 1.13 / 1.10 / 1.30 / 1.55.
  - **After the column-split filter and N5's exchange hooks** (exabox 233505, p02t05, traced us, fused / split, priced fused / split):

    | shape | fused | split | priced fused | priced split |
    |---|---|---|---|---|
    | small M=8 | 9.22 | 11.55 | 9.41 | 9.67 |
    | fn M=8 | 12.13 | 11.42 | 12.04 | 13.47 |
    | fn M=32 | 12.36 | 20.91 | 12.28 | 13.72 |
    | 27v M=8 | 109.93 | 102.37 | 102.83 | 107.21 |
    | 27v M=32 | 111.01 | 103.16 | 104.07 | 107.94 |
    | 27d M=8 | 151.52 | 150.80 | 150.13 | 151.30 |

    - Small M=8 is now priced right (fused 9.22 measured vs 9.41 priced) and fused wins by 20 %.
    - fn M=8 and 27v are misranked: split is over-priced at fn, and the csA = 1 strip imbalance (M2) is under-priced at 27v. With the new exchange price, 27v M=32 also moved to csA = 1 and lost.
    - fn M=32 split measured 20.9 here vs 13.9-14.2 on two earlier runs. Unexplained (a device-specific plan or a planner change in the live tree); flagged to N6.
    - `FUSED_AUTO` stays False: it would make fn M=8, 27v and 27d slower.
    - All bit-identical over 50 calls + 20 x 8 trace replays.
  - **Exchange, issue split (exabox 233505, stage xdiag: zone `A_ISSUE` around each of phase B's chunk-read issues, `AMM_MLP_XZONE=1`).** B sender, us after H_WAIT end:
    - A_STREAM starts at +0.10-0.12.
    - First issue at +0.30-0.37, lasting 0.25-0.51 us: 42-67 cycles per 2 KB L1 page.
    - 27v issues a second chunk before the barrier (read-ahead bounded by the ring: Da 8 / Ga 4 = 2 chunks).
    - A_RDBAR starts at +0.68-1.23 and waits 0.04-0.19 us.
    - Holding every phase-B weight reader until B's first chunk is delivered (`AMM_MLP_BHOLD=1`, zone W_HOLD) changes none of this, so the B weight streams play no part. These are diagnostics only (defines off by default).
    - Sent to N6: the start delay, the prologue, the per-page issue (the priced C_ISS is 32), the loop-top gap, and `ahead_chunks` (passed by `mlp_price`).
    - A chunk-0-first variant would save about 0.37 us on 27v only (small / fn have one chunk). Not built yet.
  - **AMM_ARGTAB=0 offset fix verified** (exabox 233420, stage argtab0): fn M=8 (F2's plan and the planner's), small M=8 and 27v M=8 fused on per-core args. 50 calls + traces bit-identical; PCC = the table path's.
  - **K = 1536 / 1024 per-RISC zones (F1 item 6, F2 task 5; exabox 233420, `f3/results/exa_233420/{ktime.jsonl,kprof}`).** Traced us per call, automatmul (working tree) vs M2's VProj:

    | point | amm | VProj |
    |---|---|---|
    | 1536 x 5120 M=8, DRAM out | 19.50 | 20.60 |
    | 1536 x 5120 M=8, L1 out | 19.52 | 19.60 |
    | 1024 x 5120 M=8 | 14.05 | 14.98 |
    | 1536 x 5120 M=8, AMM_COMPACT=1 | 21.99 | |

    - Profiled call: amm's 100 cores start their kernels across 0.82-2.44 us (1.6 us launch skew) and end at 21.29 us. VProj's 32 cores start at 2.80-3.35 and end at 22.19.
    - The launch skew of the 1536 program is the largest remaining item on amm's side.
  - Launch: through O1's `_dispatch.Launcher` (per-core args in a persistent L1 table; validated on QB2 by O1 on 2026-11-24). It is built once per cached program with slots `(ki, x, y, i, io)` over `[x, W_gu, W_down, hidden, out]` and `weights=((1, gu.w_extent()), (2, dn.w_extent()))`.
    - Without `_dispatch.py`, as in the frozen rc5 test package, the MLP patches its own slots per call instead.
    - The wrappers' base-offset `get_arg_addr` reads are relative to `rta_l1_base`, so they work under the table.
    - `_dispatch._memo_hash` (F2): the memoized `compute_program_descriptor_hash` is taken only for a real ttnn `ProgramDescriptor`. The device-free kargs test builds from a recording fake while the real ttnn is importable, which raised a TypeError (P2, exabox). Checked: the branch's own `tests/.../test_automatmul_kargs.py` with real ttnn importable (TTOP sandbox, CPU), AMM_KARGS_QUICK=1: 6 passed.
- **Partial-row activation reads (F1 item 3)**: built as a **th=16 view of 32-row tiles**, not as M2's 512+32·R B reads. [NM until job f1mlp, its TH16 rows]
  - Faces 0-1 of a 32-row tile (its first 1 KB) are byte-identical to a 16x32 tiny tile.
  - With M <= 16 and a 32-row-tile input, the BANDS th=16 plan runs as follows. Its activation senders read 1 KB at each 2 KB page (`astream_out.cpp` ROWS_HALF, now also on the bank-major KT8 paths), and the writer puts each 16-row result into faces 0-1 of its 32-row output tile.
  - Host side: `_bands.half_defines` adds ROWS_HALF to program5, and `output_spec` keeps the input's 32-row tiles.
  - Output rows 16-31 are **written as zeros** (ROWS_HALF_ZERO): faces 2-3 of each output tile, from MEM_ZEROS, in the writer right after the result half.
    - Why: downstream whole-tile ops (RMSNorm statistics, reductions, collectives) must never see stale L1 / DRAM there (main, 2026-11-24). M2 zeroes them too.
    - Price: at most th=32's output write bytes per tile. Model bound (offline, M=8, L1 I/O): th=16 + zeros is still under th=32 on every shape. Flash-Next k/v 7.23 → ≤6.76 us, idx 7.07 → ≤6.64, shared gu 7.60 → ≤6.98; 27B 0-1.8 us. N1 is to price the extra write bytes.
    - Test: `f1/f1_th16.py` fills the output buffer with NaN first, then checks rows 16-31 == 0 and all padding finite (job f1mlp TH16 rows). TH16 does not become a default until that passes.
  - **Measured [M]**: TTOP qb2-120-p02t03, 2026-11-24, job f1mlp (`~/f1/out_mlp/th16.jsonl`, copy in `fp_model/f1/results/`). 24 cases: 6 shapes x M 2/8 x L1/DRAM I/O.
    - Correctness: PCC identical to th=32 on every case. Rows 16-31 are exactly 0 on a NaN-prefilled output, with the output confirmed to sit on that buffer.
    - Speed, traced, th32 → th16 (µs): k/v 2560x256 7.0 → 6.2 (L1), 7.45 → 6.3 (DRAM). Router 2560x512 bf16 8.6 → 8.0 (L1), 9.6 → 8.15 (DRAM). Shared 2560x352 −0.3..−0.6. idx 2560x128: DRAM −0.4..−0.6, L1 +0.1..+0.2. 2560x4160 and 1536x5120 within ±0.2.
    - Model misses (sent to N1): the model prefers th16 at L1 I/O for 2560x128 / 2560x4160 / 1536x5120, where it is 0.05-0.18 µs slower. It under-prices the DRAM-I/O gain (1.1-1.4 µs measured on k/v and router).
    - The KT8 bank-major path is not exercised: every test weight had kt8=0. Keep th_eff off for kt8 > 0 until a test covers it.
  - Why this form: half the activation bytes, plus the faster th=16 compute (`_hw.mm_pair_cycles`: 16-17 cycles per pair for tiny tiles). The pricing is the existing th=16 BANDS model (same bytes per tile, same reads).
  - M2's 768 B read at R=8 keeps 32-row compute, and its partial tiles cannot be multicast without per-tile packets.
  - Who selects th_eff=16 for 32-row inputs: `_matmul` (O1's dispatch path) does, when the plan prices it cheaper.
    - **Zero-row writes priced (F2, 2026-11-24, N2 hook c).** `_matmul` sets `w.half32 = True` while it prices and runs the th=16 view, and False otherwise. `_cost_bands` then prices two writes per output tile: rows 0-15, plus the 1 KB MEM_ZEROS write into rows 16-31. `half32` is part of `w.epi`, so every plan, estimate and program cache key (`_bands`, `_l1s`, `_mode1d`) separates the two cases. That also keys programs on the ROWS_HALF defines, which the program key did not separate before. `_mlp.mlp_price` sets it False: the MLP never plans the view. The remaining TH16 misranks (the compute tail after the last weight block, the ks2 L1 price, the DRAM small-N gain) are N2's terms.
    - **Default on since 2026-11-24** (O1, after F1's QB2 check: 24 cases, 6 shapes x M=2/8 x L1/DRAM; PCC identical
      to th=32; rows 16-31 read back 0 over a NaN-prefilled buffer). Traced: k/v 2560x256 7.0 → 6.2 (L1), 7.45 → 6.3
      (DRAM); router 9.6 → 8.15 (DRAM).
    - The model misranks three L1 cases (2560x128, 2560x4160, 1536x5120): it prices th16 0.3-1.2 us cheaper where
      the hardware is 0.05-0.18 us slower. That loss is bounded at ≤0.18 us; the mispricing went to N1.
    - Always on since 2026-11-25 (S2: `AMM_TH16` removed, the off state is in §3; bank-major weights no longer exist).
  - Not covered: the L1-sharded GATHER path (`l1s_astream.cpp`).
  - Gain: ~0 on the 27B shapes (amm times are equal at 8 and 32 rows). The Flash-Next M=2 small-N sites are where it pays, by the model th32 → th16/8: k/v 7.2 → ~5.3 us, index 7.1 → ~5.2, shared gu 7.6 → ~6.0, router 8.8 → ~8.1. About 0.2 ms/step in total.
- **Remainder-subblock pass (prefill 2D)**: not built. rc5's 2D never pads columns on the Qwen prefill shapes (planner: pcn 12/sub 4, 9/3, 15/3, 28/4). M2's 6-9 % came from removing padded compute. What is left is the per-subblock overhead (e.g. pcn 15: 5×3 → 3×4 + 1×3). That pricing was asked of N1; build only if it is > 1 %.
  - **Priced (F2, 2026-11-24, N2 hook b `_cost2d.remainder_vs_divisor`)**, on the offline (stub) planner over the 27B and Flash-Next prefill sets, M = 128-4096 (`fp_model/f2/rem_sub.py`, `rem_e2e.py`). Bound used: saved <= the gain fraction x the plan's whole compute term, against the sum of the set's matmul times (an upper bound twice over: compute may not bind, and non-matmul time is excluded).
    - 27B: M=128 0; **M=256 8.4 %** (qkv pcn 11 and gu pcn 25 land on 1x1 subblocks: 17 % / 30 % of block compute; wo pcn 15 6 %); M=512 1.04 %; M=1024 1.13 % (down / wo pcn 15: 7.5 % / 3.7 %); M=2048 0.35 %; M=4096 0.73 % (gu pcn 14 on 1x2: 14 %).
    - Flash-Next: <= 0.46 % at every M (qg pcn 9: 3 %).
    - Prime pcn does occur: 27B qkv at M=256 (pcn 11), plus pcn 25 / 14, whose divisors <= 4 are also poor. Above 1 % only for 27B prefill chunks of 256-1024 rows, and above 2 % only at 256.
  - **Built (F2, 2026-11-24), behind `AMM_2D_REM=1`, default off until the QB2 A/B** (job f2a cases `r_*`: 27B qkv and gate|up at M=256 / 1024, DRAM I/O, rem 0 vs 1).
    - Kernel (`mm2d_compute.cpp` AMM_REM_W = r, mm_fast.h row loop, one-row subblocks only): each subblock row is q sw-wide subblocks plus one r-wide remainder. `amm::row_mop_set_ct` (mm_fast.h) re-programs only the row MOP's tile count at each width change (ckernel_template::program, which drains the MOP first). `unpack_row` already takes the width per call. The partials stay compact.
    - Writer tile order without kernel changes: the output CB keeps one sw-wide slot per subblock, with the remainder's r tiles first. On every core, the host hands the three writers (tt / automatmul copies) the remainder as their padded last subblock: last width r, skip (sw - r) tiles, `cdiv(pcn, sw)` subblocks. The last grid column keeps its own padding args, computed against the slotted layout. The output CB grows by pcm x (sw - r) tiles.
    - Planner (`_cost2d.candidates`): with `REM_SUB`, adds (1, 4) + remainder (SwiGLU: even widths) where the divisor width is narrower.
    - Pricing: `cfg_pair_cycles` takes the (pcn - r) columns at the 1xsw pair cost and r at the 1xr cost, plus `C_REM_SWITCH` = 60 cycles per subblock row and K block for the two re-programs. That constant is [NM], a prediction: mop_sync drain + 9 MOP config writes. `n_subblocks` counts the remainder as one subblock.
    - Not supported, guarded: AMM_RESID / the fused collectives (`_ccl` raises), tall subblocks.
    - Model with the switch (offline, `fp_model/f2/rem_ab.py`): the integrated planner is not compute-bound everywhere the bound above assumed.
      - 27B qkv M=256 stays 1x1: it is in1-read bound, priced 80.49 vs 80.76 us.
      - The gains come mostly from an 11-column grid that pcn 11 / 25 now allows. qkv M=512-4096 -2.6..-3.4 %; gate|up M=256 -6.4 %, M=512-4096 -3.9..-5.2 %.
      - 27B matmul sums: -1.56 % (M=256), -1.60 (512), -2.06 (1024), -1.68 (2048), -1.64 (4096). Flash-Next: unchanged.
    - Device-free: kargs quick passes with AMM_2D_REM=1 (6 passed).
    - **QB2 A/B (F3, 2026-11-24; exabox 233310 p01t01 and TTOP p02t03, `f3/results/*/rem.jsonl`): fast but wrong, so it stays off.** Traced us, rem 0 -> rem 1 (exabox / TTOP):
      - qkv 5120x3584 M=1024: 246.4 -> 237.7 / 215.0 -> 200.7 (pcn 12 -> 11 + rem 3).
      - gate|up 5120x8704 bf4 M=256: 118.2 -> 103.4 / 115.9 -> 98.6.
      - gate|up M=1024: 341.2 -> 295.4 / 283.0 -> 251.9.
      - qkv M=256: unchanged (1x1).
      - PCC 0.99997 -> 0.9686 (qkv) and 0.9934 -> 0.980-0.982 (gate|up), the same on both nodes.
    - **Where it is wrong** (per-tile diagnostic `f3/f3_rem.py`, exabox 233420 remdbg): in every row of every core, exactly the subblock before the remainder and the remainder itself are wrong (rel. error 0.29-0.61); every other tile is exact.
      - qkv: subblocks 1-2 of 3. gate|up: subblocks 5-6 of 7. K = 1024: 0.29.
      - Identical with AMM_2D_FASTBLK=0, so it is not the partials path.
    - **Cause:** `amm::unpack_row` writes its address steps (SCRATCH_SEC0..2: tile step, row jump `ta x (a_stride - ct + 1)`, activation step) with plain RISC config writes. Unlike the base addresses, these registers have no per-context copy.
      - Two calls may be in flight (`wait_for_next_context(2)`). The call that switches the width (to r, then back to sw) rewrites the row jump while the previous call's CFGSHIFTMASKs still read it.
      - So the last K steps of the subblock before the remainder take the remainder's row jump. Then the remainder's take the full width's, and the next row's first subblock rewrites the same value, so it is right.
      - With one width per kernel the values never change, which is why every other plan is exact.
    - **Fix** (`mm_fast.h`): `unpack_row` remembers the last steps it wrote. When any of them changes, it waits until no call is in flight (`wait_for_next_context(1)`) before rewriting them. Otherwise it is unchanged (wait for 2). The default path behaves exactly as before. The same guard covers the fused MLP's phase change (different tile sizes).
      - **Verified** (exabox 233505, qb2-120-p02t05, `f3/results/exa_233505`): every remdbg case now has 0 bad tiles. qkv M=1024 rem 3: PCC 0.99998 = rem 0. The FASTBLK=0, K=1024 and gate|up cases are exact too.
      - Traced us, rem 0 -> rem 1, PCC equal:
        - qkv 5120x3584 M=1024: 214.06 -> 200.51 (-6.3 %).
        - gate|up 5120x8704 bf4 M=256: 117.73 -> 95.54 (-18.8 %).
        - gate|up M=1024: 280.31 -> 255.36 (-8.9 %).
        - qkv M=256: unchanged (1x1).
      - `AMM_2D_REM` stays default off until the full test files pass with AMM_2D_REM=1 (main's run). Then make it the default.
      - **Default on (2026-11-25, X4 for main).** Main's run of the 9 test files with AMM_2D_REM=1 passed (exabox job
        233620); `_cost2d.C["REM_SUB"]` now defaults to 1 (AMM_2D_REM=0 restores the divisor-only space). The fused
        collectives: `_ccl._program_2d` passes `rem` to program_2d (FusedAG, FusedRSD: residual-free, the same writer
        padding as the plain 2D path); the residual-adding FusedRS / FusedRS1 plan with `_cost2d.candidates(rem=False)`
        (`_ccl.plan_2d(rem=False)`), because mm2d_compute.cpp rejects AMM_REM_W with AMM_RESID. The NotImplementedError
        in `_ccl._program_2d` is gone. Evidence for the CCL side: test_automatmul_ccl.py on hardware (§2.17.X4).
      - The mm_fast.h guard changes nothing when the steps are constant, but every BANDS / 2D compute includes it, so the live tree needs the full test run anyway.

### 2.13 Kernels: automatmul carries its own copies (V1, 2026-11-24)

- **Rule:** every kernel automatmul builds lives in `kernels/`. The op never names a kernel path inside the tt-metal tree, and no kernel includes a ttnn-internal header. The one exception still open is `amm_act.h` (below).
- **Why:** automatmul builds tt-metal's 2D/1D matmul kernels with compile-time and runtime args it lays out itself (`_mm2d.py`, `_mode1d.py`). Those layouts are tt-metal-internal and change between commits.
  - Example: on tt-metal 27250736 (the Qwen3.8-27B model's tree), the multicast arguments moved to `ttnn/cpp/ttnn/kernel_lib/mcast/kernel/mcast_args.hpp`. They now come from named compile-time args `in0/in1_mcast_ct_offset` / `_rt_offset`. Every positional compile-time arg after index 4 shifted (in0 sender: batch args 19-28 → 15-24; in1 receiver-writer: 6-19 → 4-17), and the receivers lost their sender-coordinate runtime args.
  - Effect: automatmul's 2D programs failed to JIT-build there, so every S ≥ 256 plan on the 27B shapes failed. The error was `compile_time_args.h:48 '__builtin_unreachable() is not a constant expression'` in reader_bmm_tile_layout_in1_receiver_writer_padding.cpp line 97-98: the named arg was missing (C1, TTOP p02t03, `~/agmm27/res/log_gdn_in.txt`).
- **Pinned origin:** tenstorrent/tt-metal `aa12bcfb084cec0f5054378fdecab25f36177898`. That is the commit automatmul was built and tested against; per the release README, the same bytes ship in the ttnn 0.81.1 wheel. The exabox build (`exabox_build2.sh`: `mixed.bundle` HEAD = aa12bcf + `mixed.patch`) leaves these files untouched, since `mixed.patch` only touches the DRAM-sharded factory and kernel.
- **The copies** (generated by `qwen38-mm-bw/fp_model/v1/make_tt_copies.py`; each file starts with a 6-line provenance header):

  | copy | tt-metal source (aa12bcf) | changed |
  |---|---|---|
  | `tt_mm2d_in0_sender.cpp` | `matmul/device/kernels/dataflow/reader_bmm_tile_layout_in0_sender_padding.cpp` | includes → the two copies below |
  | `tt_mm2d_in0_receiver.cpp` | `.../dataflow/reader_bmm_tile_layout_in0_receiver.cpp` | none |
  | `tt_mm2d_in1_receiver_writer.cpp` | `.../dataflow/reader_bmm_tile_layout_in1_receiver_writer_padding.cpp` | include → `tt_mm2d_worker_sync.hpp` |
  | ~~`tt_mm2d_compute.cpp`~~ (only with `AMM_FAST_MM=0`; deleted 2026-11-25 with that path, §3) | `.../compute/bmm_large_block_zm_fused_bias_activation.cpp` | include → `tt_mm2d_fused_activation.hpp` |
  | `tt_mm2d_fused_activation.hpp` | `.../compute/bmm_fused_activation.hpp` | include → `tt_mm2d_activation_type.hpp` |
  | `tt_mm2d_activation_type.hpp` | `matmul/shared_with_host/activation_type.hpp` | none |
  | `tt_mm2d_worker_sync.hpp` | `ccl/kernel_common/worker_sync_utils.hpp` | dropped the unused `ccl/shared_with_host/hetergeneous_data_structs.hpp` include |
  | `tt_mm2d_pad_tile.hpp` | `kernel_helper_functions/pad_tile.hpp` | tile constants via `__has_include` (below) |

  `mm2d_in1_sender_writer.cpp` and `mm2d_in1_receiver_writer.cpp` also included `worker_sync_utils.hpp`; they now include `tt_mm2d_worker_sync.hpp`.
- **What the copies still take from tt-metal:** only the public device API under `tt_metal/hw/inc/api/` (`dataflow_api.h`, `dataflow/noc.h`, `noc_semaphore.h`, `dataflow_buffer.h`, `endpoints.h`, `tensor/noc_traits.h`, `core_local_mem.h`, `debug/*`, `compute/*`), plus `hostdevcommon/common_values.hpp`, `ckernel.h` / `ckernel_defs.h` and `internal/mod_div_lib.h`.
  - `mod_div_lib.h` is not copied: `risc_common.h` includes it, so a copy would redefine its functions. 27250736 only adds divisors 84 and 96 to it.
- **API changes aa12bcf → 27250736 that touch these files** (checked by `git diff aa12bcf 27250736` over every header the copies include):
  1. `tt-metalium/constants.hpp` is now host-only (`#error` under `KERNEL_BUILD`). The device-side `api/tile_constants.h` (same `tt::constants` values) does not exist at aa12bcf. `tt_mm2d_pad_tile.hpp` therefore includes `api/tile_constants.h` when `__has_include` finds it, and `tt-metalium/constants.hpp` otherwise. This is the only source change needed for 27250736.
  2. `CoreLocalMem::get_unsafe_ptr()` / `get_address()` were removed. Neither the copies nor automatmul's own kernels call them.
  3. Unchanged: `noc_semaphore.h` (the `Semaphore<>` set / up / wait / wait_min / set_multicast the copies use), `Noc::async_write_multicast`'s signature, `endpoints.h` (comment only), `worker_sync_utils.hpp`, `bmm_fused_activation.hpp`, `activation_type.hpp`, and the stock compute kernel itself.
  - Upstream 27250736's own versions of the three dataflow kernels differ from the copies only in the multicast hunks. So every non-multicast line of the copies is code that already compiles on 27250736.
- **Open (owner: amm_act.h's author):** `kernels/amm_act.h` still includes `ttnn/operations/matmul/device/kernels/compute/bmm_fused_activation.hpp` from the tt-metal tree. That file is byte-identical in aa12bcf and 27250736, so nothing breaks today. The fix is one line: include `tt_mm2d_fused_activation.hpp`, which is the same file with its `activation_type.hpp` include pointed at the copy.
- **Open, breaks today (owner: amm_act.h's author):** `amm_act.h` calls tt-llk's internal SFPU helper `calculate_gelu_piecewise` (blackhole `ckernel_sfpu_gelu.h`).
  - aa12bcf: `(vFloat x)`. 27250736: `(vFloat x, K neg_half_one_ln2, C13 cdf13, C11 cdf11)`.
  - So every gelu program built from automatmul's own compute kernels fails to JIT-build on 27250736 (test_automatmul_act.py: 94 failed, all at amm_act.h:490; TTOP p02t03, 2026-11-24).
  - Fix: amm_act.h carries its own copy of the aa12bcf piecewise form. Check its other `ckernel_sfpu_*` calls (exp, recip, sigmoid) the same way.
- **Updating a copy:** take the file from the new pinned commit, rerun `make_tt_copies.py` with the new SHA, update the host arg builders in the same change, and rerun the test set on both trees.
- **aa12bcf → main 21a3626 (MAIN, 2026-11-26):** the copies build and pass unchanged on main (§2.8 port entry); the
  only device-API breaks were in automatmul's own compute kernels (`matmul_configure_addrmod`, `lltt`). Compile-only
  check of the kernels no test builds (the clock probes `clk_mm2d` / `clk_feed` / `clk_drain`, all 6 precisions): a
  mock P300 (`TT_METAL_MOCK_CLUSTER_DESC_PATH`, no device opened; `fp_model/main/remote/mock_clk.sh`) builds them all.
- **Evidence:** exabox job 232595 (aa12bcf: rc5 + only this change, full release test set; `AMM_FAST_MM=0` 2D subsets on rc5 vs rc5 + copies) and the TTOP run on C1's 27250736 build (`qwen38-mm-bw/fp_model/v1/ttop_v1.sh`). Results are in `qwen38-mm-bw/fp_model/V1_HANDOVER.md`.
  - 27250736 (TTOP qb2-120-p02t03, 2026-11-24). Unchanged rc5: test_automatmul.py 29 failed / 106 passed, test_automatmul_1d.py 79 failed / 3 passed. rc5 + these copies: test_automatmul.py 135 passed / 2 skipped / 0 failed, test_automatmul_l1s.py 77 passed / 2 skipped; also 1d 78/82, raw 96/108, kargs 6, l1room 11, and the `AMM_FAST_MM=0` 2D subsets all pass. Every remaining 27250736 failure (1d 4, raw 12, act 94, act_fast 241, epi 78) is the single `amm_act.h:490` `calculate_gelu_piecewise` build error (tt-llk signature change; A3's file), not the copies.
  - aa12bcf (exabox 232595, qb2-120-p04t04, 2026-11-24): rc5 + copies passes every release test file exactly as rc5 did (135/2, 82, 127, 241, 122, 108/1, 77/2, 11, 6), and the `AMM_FAST_MM=0` subsets match rc5 (135/2, 82, 26).

### 2.14 Collectives with matmuls: split now, fused all-gather / reduce-scatter + automatmul next (C1, 2026-11-24)

This applies to the 27B prefill on QB2 (TP4). The AGMM is `all_gather_minimal_matmul_async`, used for GDN in, attn in,
GDN out and gate/up + SwiGLU. MMRS is `minimal_matmul_strided_reduce_scatter_async`, used for down and wo. [AG s8-s11]

- **Chosen.** At S <= 512, and at every S for down / wo, the model calls the plain CCL plus `automatmul.matmul`:
  all_gather_async, or reduce_scatter_minimal_async with W8 B8. The MLP takes silu on the gate output, then `ttnn.mul`.
  - The fused op is kept for the in-projections and GDN out at S >= 1024 (GDN out from 256), and for the MLP at S >= 2048.
  - Per call at S = 128, fused -> split: GDN in 176 -> 92, qkvg 163 -> 85, GDN out 92 -> 69, MLP 434 -> 130, down 158 -> 83,
    wo 97 -> 45 us.
  - That is -31 ms per 128-row chunk (56 %), -15 ms at 512 and -8.7 ms at 2048 (64 layers).
  - Measured on TTOP qb2-120-p02t03 at AICLK 1350 under load. Traced, randn inputs, PCC >= 0.99987.
  - Data: `qwen38-mm-bw/fp_model/agmm/results/ttop27/`. [M]
- **Why the fused ops lose at small S (mechanism).** They are flat for S <= 256 (AGMM 90-440 us, MMRS 91-173 us).
  - The weights stream through 9 (AGMM) or 11 (MMRS) single-RISC readers. Each reader serially issues one page read per
    tile (32 cyc, DM s17.2b), waits on the barrier, then store-and-forwards the block down its chain (42.7 B/clk, DM s1).
    On top of that is 0.91 us per K block (L_DRAM + flush + 2 semaphores).
  - In the AGMM all 9 readers also sit in column 0, under the 180 B/clk NoC1 cap (DM s5).
  - The model is within -13 % / +5 % on 7 programs. The column-0 overlap fraction is open (§4).
  - That gives 170 B/clk, 45 % of the GDDR rate. automatmul streams the same bytes 2.3-3.8x faster.
  - The gather and the RS are hidden or small inside the fused ops at these S. [M; AG s9.1]
- **Why the fused ops win at large S.** They are compute-bound and hide the CCL. Splitting pays the CCL serially:
  all-gather 136-561 us, RS 94-364 us at S = 1024-4096.
  - But the AGMM computes on 72 cores (8x9) and MMRS on 88 (11x8), against automatmul's 110.
  - So automatmul alone is 1.5x faster than either fused op at 4096: gdn_in 997 vs 1495, down 665 vs 1270. [M; AG s9.2]
- **Next: fused all-gather / reduce-scatter + automatmul.**
  - One generic_op program. automatmul's program runs on 102 cores and the CCL workers on 4-8 reserved cores.
  - The gather writes remote K-slices to a persistent buffer and signals a per-slice semaphore.
  - The K loop runs the local slice first. The activation sender waits once per remote slice, and the weight strips follow
    the same order.
  - For the RS: automatmul writes output chunks in the strided RS order and bumps MMRS-style progress counters.
  - Predicted T = max(T_amm x 110/102, T_AG + T_amm/4) + 2 us. Per call: gdn_in 81 / 311 / 1075 us at S = 128 / 1024 / 4096,
    against best measured 92 / 387 / 1495.
  - Per chunk that is -28 / -42 / -88 ms at S = 1024 / 2048 / 4096 against all-fused.
  - Precondition: the 2D kernel copies (§2.13). First step: two sub-device programs (AG and automatmul concurrent, no
    per-slice wait).
  - [A, built on M components; AG s11]
- **CCL workers.** The all_gather_async worker is DRAM-latency bound. It reads its source one 2 KB page per DRAM round trip
  (534-549 cyc per page per worker, constant over L, W and buffers 1-8), so 5 GB/s per worker, far from the link.
  - Buffers per channel do nothing. Time scales as 1/(links x workers).
  - Any fused or split design should give the CCL more workers, or several reads in flight per worker. [M; AG s9.3]
- **Flash-Next GR front (`gr_recip_last`): keep it fused.** 35.9 us fused vs 56.8 us composed: +2.0 ms per decode step if
  split.
  - Its matmul (2560x384 bf16 per die) is ~4-6 us and its weight read is already off the critical path, so an automatmul
    variant gains 0.
  - The time is the norm-core reads, a 4-way concurrent multicast and the cross-die wait. [M; AG s12]
- **Contradiction with §3 row "Several outputs from one matmul".** That row assumes automatmul does not replace the AGMM.
  It does at S <= 512 (measured), and at every S with the fused variant. In that case the `chunk_sizes` multi-output writer
  becomes worth building: it replaces the slice chain after GDN in / attn in.

### 2.15 Fused activation: SFPLOADMACRO co-issue (`AMM_ACT_FAST=4`) and no tt-llk SFPU internals (A3, 2026-11-24)

- **Portability (decision).** `K/amm_act.h` calls no `ckernel_sfpu_*` / tt-llk SFPU helper: their names and
  signatures change between the trees we run (tt-metal aa12bcf -> 27250736: `calculate_gelu_piecewise` gained three
  constant arguments, `_sfpu_sigmoid_` / `_sfpu_exp_*` were restructured, SFPI 7.87 -> 7.95; on 27250736 every
  activation program failed to build at the piecewise call, V1). What it needs is copied in (`amm_f2i_exp_21f`,
  `amm_gelu_piecewise`: aa12bcf's, FAST 1/2 only). tt-metal's fp32-accurate forms (AMM_ACT_FAST=0: fp32 output, tanh,
  the approx variants) go through the public `*_tile_pack` / `*_tile_init_pack` API (`K/tt_mm2d_fused_activation.hpp`,
  §2.13) on whole tiles: the stock `calculate_*` half-tile calls are gone, and `HW act_half` gives those keys 0 rows so
  the price follows. The FAST=0 SwiGLU runs the public `silu_tile_pack` on the gate tile, then automatmul's multiply.
  Kept: the LLK plumbing (`_llk_math_eltwise_sfpu_start_/done_/apply_vector_mode_`, the `SFPU_*_CALL` macros,
  `llk_math_eltwise_binary_sfpu_init`, `load_replay_buf`, `addr_mod_t`), identical in both trees (compared file by
  file at aa12bcf and 27250736). Check: `qwen38-mm-bw/fp_model/act/a3/cc/cc_all.sh` compiles amm_act.h for 6 ops x 5
  forms x 3 row settings x pack/math with both trees' SFPI compilers (7.87.0, 7.95.0) and ckernel_ops.h: 360/360
  build. Form H's erf gelu borrows LReg11 (§1.7): the 7.95 code reads it only in the intended c2 additions. [M]
- **AMM_ACT_FAST=4 (default).** Form H's instructions bit for bit (SwiGLU: the last two products in the order (s u) g,
  so the store lands in the gate row: 1 bf16 ulp on <= 3e-5 of outputs), in a modulo schedule with SFPLOADMACRO co-issue (a macro
  loads a Dst row and schedules at most one simple, MAD, round and store op on that LReg from 4 shared instruction
  templates). Schedules come from a CP-SAT model of the SFPU (units, latencies, the 8-cycle delay window, templates,
  LRegs, the 32-entry replay buffer: 2-row bodies up to P = 16, 1-row above) and are checked in a simulator of the
  documented SFPLOADMACRO semantics, also with random issue bubbles (`qwen38-mm-bw/fp_model/act/a3`: sched.py,
  prog.py, build.py; act/HANDOVER.md "A3"). Periods (cycles per SFPU row, steady state): silu 13, sigmoid 12,
  gelu_tanh 16, erf gelu 21, SwiGLU 15 per gate/up row pair (7.5 per computed tile); form H: 20.86, 19.82, 24.17,
  30.19, 11.43. Whole tiles run all n tiles of a call as one stream; faces 0-1 per tile; the rows form below 16 rows
  keeps form H.
- **Floors.** Issue slots bind (the MAD unit needs silu 11, sigmoid 10, gelu_tanh 13, erf gelu 16, SwiGLU 12). A
  scheduled op overwrites its macro's LReg, so only ops whose input dies there ride (not R1, A1, M3); one simple op
  per macro; 4 templates; so riders minus loads <= 3 and I >= N - 3 (N = non-load ops): silu 13, sigmoid 12
  (achieved); gelu_tanh 15 needs 6 value LRegs, its 7 constants leave 5 -> 16; SwiGLU 14 needs 7, its constants
  leave 6 -> 15; erf gelu: 10 constants force 3 SFPLOADIs per row -> 21. CP-SAT runs: `act/a3/floors.txt`.
- **Measured** [M] (act_probe, cycles per tile, 8 tiles per call; QB2 p01t01 aa12bcf job 232591 and TTOP p02t03
  27250736, equal to 0.1): silu 703 -> 426, sigmoid 667 -> 394, gelu_tanh 811 -> 523, erf gelu 1006 -> 683, SwiGLU
  384 -> 275 per computed tile; = 32 P + O / 8 within 1 cycle (O = per-call fill, drain and setup, 70-90 cycles).
  Identity to form H on every path (test_lm_identical); 27250736: act_fast 354/357 (the 3 = SwiGLU's 1-ulp
  differences, now tolerated), act 126/126, epi 121/121.
- **End to end** [M] (aa12bcf, jobs 232628 / 232792, us over the call without activation, fast3 -> fast4): 2560 x 4096
  silu M=512 5.1 -> 1.4, erf gelu M=512 10.6 -> 4.4, M=2048 ~33 -> ~4, gelu_tanh M=512 6.9 -> 1.6, 27B SwiGLU M=128
  2.2 -> 0.9, 27B gate silu M=128 6.2 -> 4.4; never worse beyond the 3-4 us run-to-run noise of 2D large M (3
  alternated runs). Accuracy vs fp64 equal to form H (A2); test_automatmul_act_fast / act / epi all pass at the
  default. **Default AMM_ACT_FAST=4** (`HW ACT_FAST_DEFAULT`).
- **Price.** `HW ACT_LM` (P, O) / `act_lm_cycles`, `ACT_LM_OPS`; FAST=4 is P2 bit 3 (`HW act_fast`).
- Rejected: A2's two-macro plan (the two x loads carry the swaps): 15 cycles at best, because both swaps' first
  cycles need a load issued under them and A / B are pinned by their own work (CP-SAT).

### 2.16 Dispatch: planned once, launched at ttnn-op cost (O1, 2026-11-24)

Requirement (user): kernel decision and compilation happen once; afterwards each call is as fast as any other ttnn op,
traced and untraced. Evidence: `qwen38-mm-bw/fp_model/o1/` (scripts o1_host.py, o1_recomp.py, o1_gop.py, o1_check.py;
results/before, results/after). Setup: ttnn 0.81.1 wheel (the 27B deployment), TTOP qb2-120-p02t03, 5120 x 5120 bf8
HiFi2, 200 calls per point.

**Where the host time went (release launch, cache hit)** [M]:

| per call, us | 1 die M=32 | 1 die M=2048 (2D, 2 launches) | 1x4 M=32 | 1x4 M=2048 |
|---|---|---|---|---|
| plan lookup | 539 | 519 | 522 | 518 |
| generic_op (hash, descriptor copies, per-core args, enqueue) | 30.8 | 48.2 | 84.0 | 113.7 |
| cache lookup + address patch (`_programs`) | 4.1 | 4.1 | 4.0 | 3.9 |
| output alloc / dealloc / cb_room / other Python | 2.9 / 1.6 / 0.4 / 8.1 | 8.7 / 11.3 / 0.4 / 9.6 | 3.6 / 2.2 / 0.4 / 8.2 | 3.6 / 1.8 / 0.4 / 8.4 |
| **total** | **582** | **622** | **639** | **657** |
| ttnn.linear, same shape | 8.1 | 8.3 | 10.9 | 11.0 |

- The plan lookup is a dict hit, but its key (`_mode1d.env_key`) scans all of os.environ on every call. That costs
  ~20 us on a bare host and ~520 us in a TTOP k8s pod, where thousands of service variables are injected.
- generic_op on a hit (tt-metal `DescriptorMeshWorkloadAdapter`, ProgramDescriptor path with raw uint32 args, no
  bindings): copies the descriptor (SPMD wrap, then create_descriptor by value), then `apply_descriptor_runtime_args`
  does GetRuntimeArgs + copy for every (core, kernel). Microbenchmark (empty kernels, 110 cores, o1_gop.py): no per-core
  args 2.5-3.9 us (1 die) / 4.6-5.3 us (mesh). Each (core, kernel) pair with 2 args costs +0.051 us (1 die) and
  +0.17 us (mesh); with 32 args, +0.096 / +0.30 us. A BANDS program has 3 x 110 such pairs with 4-34 args.
- A memoized custom_program_hash saves 0-1.3 us. Passing a MeshProgramDescriptor (no SPMD copy) saves ~0.3 us. Traced,
  the per-call host cost is execute_trace's, 0.6 us (1 die) / 1.4 us (mesh), for automatmul and ttnn alike.

**Recompile / rebuild causes** [M, o1_recomp.py]:
1. The L1 room (`cb_room`, 16 KB steps) is in the plan and program keys. With L1 I/O, every change of the caller's
   lowest L1 address re-planned and rebuilt: 58 ms (M=32) and 210-285 ms (M=128) per affected call. In a model whose
   activations come and go in L1, that is nearly every call. No kernel recompiled (no new JIT dirs, 100 % JIT hits); the
   time is the planner plus descriptor builds. This is the "compiles on every call" symptom.
2. The os.environ scan per call (above).
3. Plain ttnn weights are wrapped per buffer address: a weight re-created at a new address is re-planned (0.13-0.8 s).
4. Not causes: tensor addresses (runtime args only, never compile-time), mesh coordinates (one SPMD program), the
   per-die contour (installed once per device). Compile-time args and defines hold no address.

**Decision: generic_op with no per-core runtime args + a call cache** (`_dispatch.py`, `kernels/amm_args.h`,
`__init__.py` matmul):
- Per-core args move into a persistent per-device L1 table store: HEIGHT_SHARDED L1 buffers over the full grid (sizing
  below). Each core's row:
  [n, (arg index | io << 16, offset) x n, args]. Address args are fixups: the a / out slots the builders record, plus
  every arg inside the weight's address range, stored weight-relative. Tables are content-keyed, so layers with the same
  shape share one. That is correct whatever the range test catches: a program uses a table only when its own abstracted
  rows match, and it rebuilds values from its own io.
- Kernels are not edited. Each is wrapped (SOURCE_CODE: the real file included with kernel_main renamed); the new
  kernel_main runs `amm_args_init()` first, which applies the fixups from the common args [row, io0, io1, io2] and points
  rta_l1_base at the row. get_arg_val / get_arg_addr then read the row from local L1, as they read normal runtime args
  (those also live in L1, in the kernel config buffer). Added device work per kernel start: 1 + 3n L1 reads and n
  writes, n <= 3.
- Each call patches only the common args (one vector per kernel) and launches with a memoized program hash.
- Call cache (`w._memo`), keyed on input shape, dtype, tile height and memory config, output placement, plan,
  activation, output dtype and fidelity. A hit does: allocate the output, run each Launcher. No planner, env reads or
  L1 query.
  - AMM_* switches are read once per process per call signature: when the signature is first planned. A process that
    changes a switch between calls calls `automatmul.reset_caches()`, or runs the calls inside
    `with automatmul.switches(AMM_X=...)`, which resets on entry and exit. The next call takes the slow path, whose
    plan / program caches key on the switches as in the release. Test: toggling AMM_ACT_FAST / AMM_ACT_CORNER through
    switches() gives bits identical to AMM_MEMO=0.
    - Rejected: swapping os.environ's class for a counting subclass so every env write drops the cache. It changes
      os.environ's type for every library in the user's process. (It was in the first cut for an hour; main asked to
      remove it.)
    - Rejected: keying the cache on the switch values. Reading ~30 AMM_* names per call costs ~6-10 us, and a full
      os.environ scan costs ~520 us in a k8s pod (above).
    - A newly seen device (prepare_weight, a raw weight) also starts a new cache generation, because its clock
      contour changes later plans.
  - L1 room: measured on every slow-path call, DRAM I/O included (K1: the caller's L1 can sit below the full budget
    either way). A hit relies on tt-metal's own `validate_circular_buffer_region`, which runs on every enqueue (cached
    lowest-address check). If it raises (the caller's L1 grew into the CB region), the memo is dropped and the call is
    re-planned with the room left. Test: 10 L1 tensors pushed the lowest address to 189 KB; re-planned, room 180 KB.
- `get_memory_view` block addresses are relative to the bank base (buffer_address 1570816 = block 1459072 + 0x1b480):
  `l1_cb_room` is correct as written (K1's question).
- Switches: AMM_ARGTAB=0 keeps per-core runtime args; AMM_MEMO=0 re-derives every call (release behaviour);
  AMM_ARGTAB_KB0 / AMM_ARGTAB_MAX_KB size the table store. `automatmul.reset_caches()` / `automatmul.switches()` drop
  the call cache.
- **Table store sizing** [M, o1_2d.py / o1_check.py]:
  - The first chunk is 1 KB per core (110 KB per device), allocated with the first weight on the device, normally at the
    top of L1. **X7: 16 KB (32 KB on a mesh with collective weights), so it never has to grow under the caller's
    tensors (§2.18 N13 X7 bullet).**
  - Each further chunk doubles the store (at least the table that needs it), so held <= 2 x used.
  - The store is capped at AMM_ARGTAB_MAX_KB = 64 KB per core (4.4 % of L1). Past the cap a kernel keeps per-core
    runtime args: correct, at the release's host cost for that program.
  - Measured use per core: one BANDS program 0.2-0.3 KB (3 kernels, 5-39 words each); 2D programs 0.3-1 KB (5-6
    kernels, N chunks).
    - 5120 x 5120 at M = 32..2048 (all modes, 31 programs): 2.4 KB used, 4 KB held.
    - Adding 5120 x 25600 and 25600 x 5120 at M = 512..4096 (2D, up to 8 chunks): 10.4 KB used, 16 KB held.
    - A model with ~6 weight shapes x a few M per shape needs a few KB.
  - Content keys share tables across layers. A program with 4 x 110 rows per kernel uses one table no matter how many
    weights of its shape run it.
  - L1-room accounting: store chunks are ordinary allocator L1 buffers, so `l1_cb_room` (the lowest allocated address)
    counts them for every plan made after they exist. A chunk allocated after a call was memoized, if it lands inside
    that call's CB region, trips tt-metal's CB check at the next launch, and the call re-plans (above).
- **2D at large M runs several programs per call, by design** [M, o1_2d.py]:
  - The 2D planner splits the output into chunks for one of two reasons:
    - (a) L1: one program over the whole output does not fit the CB budget (5120 x 25600, M >= 1024: one program
      infeasible; 4-8 N / M chunks).
    - (b) Uneven M splits that remove grid padding (W4b).
      - 5120 x 5120, M = 2048: Mt = 64 on 10 grid rows pads to 70. 24 rows on an 11 x 8 grid plus 40 rows on 11 x 10
        price 639.6 us against 666.5 us for one program (-26.9 us).
      - M = 4096: 1231.8 against 1311.4 for one program and 1258.0 for the best even split.
  - The chunks are consecutive programs with different grids, CB sizes and compile-time args on the same cores, so they
    cannot be merged into one launch. merge_program_descriptors needs disjoint cores, and a kernel runs one config per
    launch.
  - Folding them would need a multi-phase program: each kernel built for both chunk configs, CBs sized to the larger,
    a barrier between phases, as F1's fused MLP does for gate|up + down.
  - Cost of the extra launch: host +5.6 us (1 die) / +11.7 us (mesh) per call; device ~1-2 us (CAT DSP-8; the next
    program's dispatch overlaps the running one).
  - Benefit of the split: 27-80 us of device time at these shapes. An untraced prefill call is device-bound at
    500-650 us anyway, so the second launch costs nothing on the wall clock. Kept as is; multi-phase 2D is noted in §4.

**Result** [M, results/after, same box and day]:

| untraced host us per call | M=32 | M=128 | M=2048 | ttnn.linear |
|---|---|---|---|---|
| 1 die, DRAM I/O | 11.5 | 11.4 | 17.8 (2 launches) | 8.0-8.6 |
| 1 die, L1 I/O | 11.2 | 11.3 | 17.6 | 7.7-8.0 |
| 1 die, DRAM, silu fused | 11.9 | 14.4 | 19.9 | 94-112 (ttnn.linear activation="silu") |
| 1x4 mesh, DRAM | 15.1 | 18.8 | 32.0 | 10.5-11.4 |
| 1x4 mesh, L1 | 15.5 | 15.8 | 31.0 | 9.8-10.6 |

- Breakdown at 1 die M=32: generic_op 4.4, alloc 1.8, dealloc 1.0 (ttnn.linear pays it too), key + patch 4.7.
- Ablation at 1 die DRAM: call cache with per-core args, 38.0 / 38.2 / 49.0 us (generic_op 27.5-40). Tables
  without the call cache, 604-642 us (env scan).
- Device time (traced replay wall, before → after, us): 1 die DRAM M=32 64.5 → 61.2, M=128 87.8 → 79.5, M=2048
  656 → 659. L1: 63.7 → 60.5, 78.8 → 75.7, 646 → 651. Mesh DRAM: 69.2 → 65.9, 83.3 → 82.2, 666 → 672.
  - Within one run, M=2048 spreads 650-661 across ablations: ±5 us, i.e. unchanged.
  - Small M gets 1-8 us faster: dispatch no longer writes ~330 unique runtime-arg blocks per launch.
- Numerics: outputs bit-identical to the release launch (AMM_ARGTAB=0, AMM_MEMO=0). Covered: BANDS M=1/32/128,
  2D M=512/2048, L1 I/O, silu/gelu, the raw in-place weight, the sharded-input gather path, alternating two weights with
  one shared table, new io addresses every call, 1 die and 1x4 mesh. test_automatmul_kargs passes; its fake device
  launches unconverted programs, whose per-core args are what the rows hold.
- No kernel recompiles on repeated calls in any scenario (JIT 100 % hits; no new kernel dirs after the first call).
- Remaining gap to ttnn.linear (+3.5 us, 1 die): output allocation and the key, both Python. 2D at M=2048 launches two
  programs (two generic_op calls).

**Options rejected:**
- Per-core values in a DRAM table (27B amm_fast): every kernel start waits one DRAM first response (CAT DRM-13,
  ~1.3 us) before its first read; measured +2.5 us per call.
- Per-core values as compile-time args: one binary per distinct row, each its own dispatch group. +2.5-18 us device time
  (27B).
- A native C++ device operation (program factory + override_runtime_arguments): it would land near ttnn.matmul (patch
  only the address slots). It cannot ship as a pure-Python overlay on the 0.81.1 wheel: the wheel has no host C++
  headers and one monolithic `_ttnn.so`, so it needs a tt-metal build. The table path already reaches ttnn-op cost on
  both; the native op remains the upstreaming route.
- A per-call L1 room query (K1's first proposal): one get_memory_view per call. Superseded by tt-metal's per-enqueue
  CB check plus re-plan.

### 2.17 The fabric on QB2 and the fused all-gather + automatmul (X1, 2026-11-24)

Measured on exabox job 232619 (qb2-120-p01t01), tree 27250736, FABRIC_1D, default max payload 4352 B. Code and notes:
`qwen38-mm-bw/fp_model/x1/` (CCL.md, xag.py, xfused.py, kernels/xag_*.cpp, kernels/xfu_in0_sender.cpp); handover
`fp_model/X1_HANDOVER.md`. [M unless marked]

- **Topology.** QB2 is a 2x2 mesh with 2 Ethernet links per neighbour pair (p300_x2 mesh graph). The model's (1, 4) mesh is
  a ring over it, and under FABRIC_1D every route is 1 hop, so a ring all-gather's distance-2 slice is store-and-forwarded
  by a worker on the middle die.
- **Per-packet costs (fabric probe, one worker per link per direction).**
  - A fused write + increment with flush costs 0.38 us per packet: the receiving router runs `flush_write_to_noc_pipeline`
    before every increment.
  - **Decision:** increment once per CH = 8 packets. The router's flush covers the earlier plain writes on that channel.
  - A plain 4 KB packet costs 0.126 us, nearly independent of payload (1 KB 0.131). It is the sending worker's RISC issue
    loop: a per-packet sender delay of D cycles adds at least D (zero slack, `res/probe_rx.jsonl`).
  - The receiver-side variants (L1 or DRAM, 1 or 2 chunks: 162 / 178 / 198 / 211 cycles) track only the sender's
    instruction count.
  - Best single stream: 33.4 GB/s to L1, 26.6 GB/s as a 2-chunk DRAM scatter.
- **Per-die cap.** With 2 links x 2 directions (4 eth cores per die, each doing TX and RX), every stream drops to
  21.4 GB/s = 85.6 GB/s per die each way.
  - One direction on 2 links, or both directions on 1 link, runs each stream at the full 33.4.
  - The routes (eth channels mapped through the SoC descriptor; workers in distinct rows) share no NoC link, and moving
    the workers does not lift the cap.
  - Recorded as an unexplained per-die Ethernet-subsystem aggregate (§4).
- **Max payload 15232 (a fabric-init FabricRouterConfig setting): not adopted.**
  - One stream reaches 38.7 GB/s (marginal slope ~52 GB/s, the line rate).
  - Two links both ways stay at the per-die cap (22.6 per stream).
  - 4 KB packets become 1.75x slower per packet (fewer, larger router slots).
  - It is global to every fabric user (tt-metal CCLs, Flash-Next transports). Its gain to the 27B prefill is the exposed
    gather / RS only, estimated at -2 to -5 ms per 4096 chunk. [A]
- **tt-metal's all_gather_async** (`minimal_default_reader/writer.cpp`) does one read barrier and one write barrier per
  2-page packet: one DRAM round trip per packet per RISC. That is C1's 534-549 cycles per page (AGMM.md s9.3).
- **Own ring all-gather (`xag`).**
  - One worker core per (direction, link). NCRISC keeps 8 packets of reads in flight. BRISC sends each packet as a 2-chunk
    scatter, with a flushed increment every 8 packets.
  - The forward worker forwards the first half of the slice it received; the backward worker forwards the second half.
  - Ready handshake: one increment to the neighbour's writer per call.
  - G per die is in the die's K order [own, r-1, r+1, r+2], so the weight is K-permuted per die and no kernel needs a slice
    table.
  - Bit-exact. 9.1 / 73.5 / 278 us at S = 32 / 512 / 2048 (tt-metal 14.5 / 72 / 267).
  - Rejected: an increment on every packet (0.38 us per packet); depth 12 (no gain over 8).
  - Fixed: a forwarding deadlock. The reader now publishes every read packet before it blocks on arrivals.
- **Fused all-gather + automatmul 2D (`xfused.FusedAG`): one MeshProgramDescriptor per call.**
  - automatmul's 2D program is planned on a grid that leaves the CCL cores free (11x9 requested; plans use 11x8 / 10x8),
    with K blocks inside a slice (ibw | Ktl) and automatmul's in0 sender.
  - The 4 xag workers sit on free cores. The in0 senders run `xfu_in0_sender.cpp`: slice 0 is read from the local slice X,
    so G's block 0 is never written, and each remote slice waits on its gate (L / L / 2L increments).
  - PCC 0.99996 on gdn_in and gdn_out, S = 32-4096.
  - Same node, sustained, us per call (`res/c1_node.jsonl`, `res/fused2.jsonl`):

    | op, S | fused | tt AGMM | tt AG + amm | own AG + amm |
    |---|---|---|---|---|
    | gdn_in, 128 | 88 | 180 | 104 | – |
    | gdn_in, 1024 | ~350 | 414 | 413 | – |
    | gdn_in, 4096 | 1406 | 1594 | 1608 | – |
    | gdn_out, 128 | 46 | – | 69 | – |
    | gdn_out, 1024 | 216 | 271 | 270 | – |
    | gdn_out, 4096 | 997 | 997 | – | – |
    | gdn_in, 32 | 76 | – | – | 59 |
    | gdn_out, 32 | 36 | – | – | 29 |

    At S = 32 the own AG + amm split wins.
- **This node throttles under sustained load.** gdn_in 1024 fused: 253 us eager device span, 267 us cold traced, 344-369 us
  sustained, with no per-trace overhead (R = 1 / 10 / 40 per trace). Compare only same-node numbers; C1's p02t03 ran at
  1350 MHz under load.
- **The remaining gap is understood** (profile, gdn_in 1024).
  - The in0 senders wait 55 us of the 253 at 36.5 us, on slice 1's gate. Phase A of the gather delivers slices 1 and 2
    together at ~90 us (each worker sends its slice both ways at once). Slices 2 and 3 then do not stall.
  - Fix (next): K-block-major packet order, slices 1 and 2 interleaved by K block in G and in the weight, and per-K-block
    gates. Predicted stall ~0, fused ~ T_amm(reduced grid) + ~5 us. [A]
  - **Built (`XAG_ILV`):**
    - gdn_in at 1024, cold: 248.5 us (model 273.8). The stall is gone.
    - gdn_in sustained: 86 / 169 / 332 / 637 us at S = 128 / 512 / 1024 / 2048.
    - It costs the gather-bound gdn_out 8-12 %. The sender RISC is the gather's bottleneck (above), and the K-block-major
      addressing adds integer divisions per tile.
    - Decision: interleave only compute-bound shapes until the addressing is incremental.
    - Multi-chunk plans need a chunk-major gather order (X1_HANDOVER). [M]
- **Planner (to N1 as a hook, not in `_cost*.py`):** T_fused = T_amm(grid minus CCL cores) + max over remote K blocks of
  (arrival - need). Plan kind "AG2D" is priced against the split (own AG + best amm) and against AGMM.
- **RS (down / wo): designed, not built.**
  - automatmul 2D writes every output block at the end of its K loop (one block per core), so the RS cannot overlap
    inside one program.
  - Plan: M chunks as programs, with chunk i's RS workers (3-hop reduce chains each way, add on the worker's TRISC) in
    chunk i+1's program. Same per-link bytes as the AG (1.5 x 2 S N / 4 / L). [A]

#### 2.17.X2 Gather issue loop, interleave everywhere, chunk-major order, fused RS, per-die dispatch, API (X2, 2026-11-24)

Measured on TTOP qb2-120-p02t03 (hold hold-20261124T131603-8fdb9a), tree 27250736 + the automatmul patch, FABRIC_1D,
sustained protocol (trace of 10, 1 s load, median of 5 x 0.2 s windows) unless marked cold. Code `_ccl.py`, kernels
`xag_*`, `xfu_in0_sender.cpp`, `xrs_*`; tests and results `qwen38-mm-bw/fp_model/x2/`; handover `fp_model/X2_HANDOVER.md`.
[M unless marked]

- **The gather's bottleneck was the RISC issue loop, found by slack probes, not guessed.** A runtime `riscv_wait(D)` per
  packet on the sender (X2_WR_DELAY) or the reader (X2_RD_DELAY) shows which RISC has zero slack: D adds 1:1 to the
  gather on the RISC that binds (`res/ag_slack.jsonl`, `ag_pipe.jsonl`, `ag_hdr.jsonl`, `ag_bal.jsonl`; S = 2048, K = 1280,
  960 packets per worker).
  - X1 form (divisions, flush before and after every packet): 261 us, sender zero slack (D = 100 -> +101 us), reader
    ~150 ns of slack. Per packet 0.272 us = 367 cycles against the 4-stream probe cap of 307 (0.227 us).
  - Division-free addressing alone: the interleaved order no longer costs anything (row-major 258.5, two-slice
    interleave 259.5, ilv 2 261.8 us; X1's ILV cost 8-12 %). The BH baby RISC's divide is iterative; the cursor
    (`xag_common.h` Cur) advances (row, K block, column) by compare-and-subtract: no divide or modulo left in either loop
    (objdump: 0 divu / remu).
  - Waiting only for packet j-2's drain (two headers in turn, the NIU sent-request count per packet): 258.5, still zero
    sender slack. Rejected as the fix (kept: it is free).
  - The sender's remaining work was ~150 instructions per packet (objdump `res/xag_wr_new.dis`): header build (~25
    volatile stores), 4 bank-table page lookups, 3 NoC transactions (payload, header, router pointer) with their command
    buffer polls. **Decision: the reader builds each packet's fabric header in its ring slot
    [local-copy pages | dest pages | header | 2 tiles] and the sender ships header + payload as one NoC write** (one
    transaction fewer). Then the reader bound (zero slack, 244 us); moving the two destination-page lookups back to the
    sender (it patches the scatter addresses at offset 0 of the command fields) balances them: **229.4 us, 0.239 us per
    packet = 322 cycles, within 5 % of the 4-stream cap** (sender ~45 ns slack, reader zero).
  - Own all-gather now (K = 1280, ilv 2): 9.2 / 18.2 / 61.1 / 229.4 / 454.1 us at S = 32 / 128 / 512 / 2048 / 4096
    (tt-metal all_gather_async on p01t01: 14.5 / 26 / 72 / 267 / 561). K = 1536: 9.5 / 68.5 / 260.5 at 32 / 512 / 2048.
    Bit-exact in every layout.
- **Interleave on for every shape, slice 3 too (ilv 2, default).** G and the weight's K order are
  [own | s1 b0, s2 b0, s3 b0, s1 b1, ...] by gather K blocks of kbw tiles (`default_kbw`: largest even divisor of the
  slice width <= 12: 10 for K = 5120, 12 for 6144); the 2D plan's ibw is any divisor of kbw. The in0 sender gates every
  remote K block (slices 1 / 2: L increments per block, slice 3: 2 L). For a gather-bound shape this ends the matmul at
  (last arrival + one K block) instead of (gather + T_amm / 4).
  - Forwarding per K block (each K block's forwarded share right after it) costs a ~2 us bubble per K block: the share's
    first packet is visible to the forwarder only with the neighbour's flushed increment after its last packet of that
    block, plus a hop (S = 128, K = 1536, 4 K blocks of 12 packets per link: 27.8 us vs 9.5 at S = 32 with one sub-block).
    **Decision:** per-K-block forwarding only from 48 packets per link per K block (SEGK_MIN_PKTS); below that the same
    layout is sent with one A segment then one B segment per chunk (gates: slices 1 / 2 per K block, slice 3 at the end).
  - Kept slices 1/2-only interleave (ilv 1) and row-major (ilv 0) in the kernels and `permute_k(ilv=)`.
- **Multi-program plans: chunk-major gather.** The packet order is chunk by chunk (the M chunks of the plan: chunk 0's
  rows, both phases, before any later row), so program 0's K blocks gate only on its own rows; later programs start
  after program 0 ends, when the whole gather has landed. `sim_xag.py` checks the order, exactly-once delivery, the
  forwarding dependencies and the gate thresholds on 37 layouts (row chunks, kbw, ilv, links).
- **Fused matmul + reduce-scatter (down, wo): built as a 4-step ring with the reduction in the matmul (FusedRS).**
  - Why steps: automatmul 2D finishes every output block at the end of its K loop, so a program's output cannot be
    reduce-scattered while it runs. Each die computes the RS output blocks in a staggered order, 4 programs per call:
    step k computes the first half of block a_k and the second half of block b_k (`step_blocks`: (r-1, r+1), (r+2, r+2),
    (r+1, r-1), (r, r)), read in place from the natural weight (`program_2d(w_runs=...)`), so the same weight serves the
    split path.
  - From step 2 on, the step's program also holds the 4 RS workers (xag kernels, RS mode: one segment, source the
    previous step's output, first half forward, second half backward, 2 links each), and every matmul core adds its
    block of the received partial R before its last K block: the in0 kernel reads R after K block nb-2 once R's gate
    opens (`xrs_resid.h`), the compute packs it onto the fp32 partials with the packer's L1 accumulation
    (`mm2d_compute.cpp AMM_RESID`: FASTBLK path, >= 3 K blocks). Each half thus travels a 3-hop chain adding every die's
    partial; the chain's transfer overlaps the next step's K loop. Per link per direction 1920 S bytes, as the AG.
  - Correct first time: PCC 0.99988 (down, bf8 LoFi; the split path gives the same), 0.999963 (wo).
  - Profile (down, S = 1024, cold trace, `res/prof_down_1024_tr.csv`): steps of 55.7 / 62.8 / 61.4 / 61.8 us back to back
    (gaps 0.6 us); the transfer (160 packets per worker at 0.19-0.2 us) lands 0-6 us before the matmul needs it; the
    model's step price is 61.5 us. So the fused RS costs 4 x T_step(N / 4), and a quarter-N program pays its own fill
    (5.6 us), output tail (3.6) and exposed activation read (15.4: the activation is re-read by every step) on top of a
    quarter of the compute (33.8; `_cost2d` terms). At S = 1024 that is 246 us against amm(N) 181 + RS: fused 251.5 vs
    split (amm + tt reduce_scatter) 241 cold, 288 vs 289 sustained.
  - **Built: the multi-phase program (`FusedRS1`).** One program per call: the 2D kernels loop over the 4 steps as
    phases (writers: batch = 4 with per-phase in1 segment lists, MtNt offsets into the stacked partials P [3 S, Nb],
    the last phase to the output; in0 kernels and compute: XRS_NPH = 4, the residual from phase 2 on, gate cumulative
    2 L per phase); every writer core raises the RS workers' WRITTEN counter after phases 1-3, the workers' reader
    waits for NWR = all writer cores per phase and sends that phase's halves into the neighbours' stacked R [3 S, Nb].
    - First run hung (wedged the die; re-hold): the worker reader blocked on WRITTEN while holding read-but-unpublished
      packets of the previous phase, whose arrival the neighbours' next phase (its R gate) needs, which this die's
      writers wait on through the ring. Fix: publish every read packet before blocking (as for the forwarding wait).
    - down S = 1024: PCC 0.99988; 281 us sustained (4 programs 290, split 279-282); cold trace 233-238 (4 programs
      ~245, split cold 241). Phases 2-4 run at ~45 us each = the model's compute + exposed activation read (49); phase 1
      takes ~93 us (+48 unexplained: the device profiler's buffer overflows at ~40 us, so not located yet).
    - Sweep (`x2/res/sweep_rs1.jsonl`, sustained), FusedRS1 / 4-program / split: down 101 / 100 / 65 (S = 32),
      110 / 117 / 83 (128), 161 / 167 / 165 (512), 281 / 290 / 282 (1024), 546 / 547 / 547 (2048); 4096 needs a
      2-chunk plan (not supported by FusedRS1). wo 41 / 43 / 34, 49 / 51 / 44, 126 / 110 / 111, - / 202 / 205,
      456 / 390 / 391, 912 / 765 / 745: wo, whose per-phase transfer (77 us at 2048) exceeds its phase compute (64),
      gets slower in one program. PCC unchanged (0.99988 / 0.999963).
    - So the program-boundary costs were ~10 us of 290; the rest of the gap to amm(N) is the activation re-read per
      phase (in0 wait 10 of the first 20 us on a sampled core) and phase 1's excess. matmul_reduce_scatter stays split.
  - Next: phase 1's excess; the activation held in L1 across phases (81 KB per core at S = 1024) to remove the per-phase
    re-read; then re-price `choose_rs` (AMM_RS_PRICED=1).
  - Former plan text (designed before the build): **one multi-phase program for the 4 steps** (batch-style outer loop in the 2D kernels:
    per-step weight segments and output address, R gate cumulative per step, writers raising a per-step "output
    written" count on the workers, 3 P buffers and 3 R buffers so no buffer is reused within a call). It pays fill and
    tail once and overlaps step k's output write with step k+1's K loop: model 4 x (33.8 + 15.4) + 9.2 = 206 us at
    S = 1024 down (vs 246), and with the activation held in L1 across steps (81 KB per core at 1024) 4 x 44.5 + 8 = 186.
- **Sweep, same node (p02t03), sustained, us per call (`fp_model/x2/res/sweep.jsonl`): fused / split (own gather +
  automatmul; RS: automatmul + tt reduce_scatter).** PCC 0.99996 (MLP 0.9864 = the bf4 weight; RS 0.99988 / 0.99996).

  | op | 32 | 128 | 512 | 1024 | 2048 | 4096 |
  |---|---|---|---|---|---|---|
  | gdn_in | 75.7 / **60.0** | **85.1** / 116.0 | **165.2** / 200.1 | **299.1** / 381.3 | **587.4** / 730.0 | **1227.1** / 1385.9 |
  | qkvg | 69.7 / **52.0** | **77.7** / 78.4 | **153.9** / 192.6 | **275.7** / 365.4 | **553.5** / 692.2 | **1158.2** / 1315.8 |
  | gdn_out | 36.3 / **29.7** | **44.2** / 60.2 | **90.1** / 127.8 | **175.5** / 248.2 | **340.6** / 484.7 | **785.3** / 918.2 |
  | MLP gate+up+SwiGLU | 94.4 / **63.8** | 104.4 / **103.2** | **185.7** / 226.6 | **337.2** / 427.1 | **681.3** / 805.1 | **1494.7** / 1584.6 |
  | down (4-program RS) | 99.8 / **64.8** | 116.7 / **82.8** | 166.5 / 164.6 | 289.6 / 282.0 | 546.9 / 547.4 | 1307.6 / **1035.7** |
  | wo (4-program RS) | 42.6 / **33.7** | 51.4 / **44.4** | 109.8 / 111.2 | 202.1 / 204.9 | 390.0 / 391.1 | 764.5 / 745.4 |

  - Fused AG wins from S = 128 (qkvg / MLP tie there), the split at S = 32 (the fused grid loses a row for 4 workers
    and the BANDS path beats 2D at M = 32). `choose_ag` picks the measured winner except gdn_in at 128, where the split's
    automatmul price (63 us for M = 128, K = 5120 on G) is 35 us under its measurement: a base-planner gap, sent to N3.
  - Fused price / measured: 0.97-1.0 at S <= 128, 1.07-1.17 at S >= 512 for compute-bound shapes (the sustained clock:
    the amm model's), 1.20-1.21 for gdn_out at 1024 / 2048 (gather-bound: the tail after the last arrival).
- **Against tt-metal on the same node (C1's bench, `fp_model/x2/res/c1_node.jsonl`; `x2/e2e.py` -> `res/e2e_out.md`).**
  Best of ours (fused or split) / tt fused (AGMM, MMRS) / tt CCL + automatmul, us:
  gdn_in 1024: 299 / 386 / 392; 4096: 1227 / 1489 / 1498. gdn_out 1024: 176 / 233 / 265; 4096: 785 / 901 / 1041.
  MLP 1024: 337 / 544 / 519; 4096: 1495 / 1808 / 1987. qkvg 1024: 276 / 382 / 381. down / wo: ours = the split
  (amm + tt RS) = C1's splitamm within 1 % at S >= 512 (down 4096: 1036 vs MMRS 1255).
  - Ours is the best measured option at every (op, S) except down at 128 (82.8 vs 75.9, the same split measured in two
    processes) and ties for down / wo elsewhere: 0.65-0.90x of the best alternative on the AG ops.
- **27B prefill, 64 layers, projection sites per chunk** (48 GDN in, 16 qkvg, 48 GDN out, 64 MLP, 64 down, 16 wo; device
  ms, same node, sustained):

  | chunk S | ours | all tt-fused (M2 form) | best tt alternative per op | saving vs fused | vs best other |
  |---|---|---|---|---|---|
  | 32 | 13.9 | 53.5 | 15.7 | 39.6 | 1.8 |
  | 128 | 20.1 | 54.4 | 23.4 | 34.3 | 3.3 |
  | 512 | 38.9 | 65.0 | 49.7 | 26.1 | 10.8 |
  | 1024 | 70.1 | 99.6 | 90.3 | 29.5 | 20.2 |
  | 2048 | 138.2 | 178.2 | 170.8 | 40.0 | 32.6 |
  | 4096 | 289.0 | 348.3 | 331.7 | 59.3 | 42.7 |

  - "ours" takes the better of fused / split per (op, S) as measured; `choose_ag` picks the same except gdn_in at
    S = 128 (base-planner price gap, N3): +1.5 ms per 128 chunk until fixed. down / wo are tt's RS either way today.
  - The tt-fused column uses C1's qwen36 configs (AGMM.md s8). M2's own tuned fused configs are faster (AGMM.md:
    its 2048-token pass is 177 ms of device time, 118 ms of projections), so against M2 the saving is the "best
    other" column at most: ~33 ms per 2048 chunk (-19 % of M2's pass) and ~20 ms at 1024. [M + A]
- **Dispatch: per-die programs at SPMD cost (`_dispatch.MeshLauncher`).** The fused programs differ per die only in
  per-core runtime args (fabric connection args, eth channels; FusedRS also in the in1 segments). `ArgArena` chunks now
  hold a row block per die (host [dies, cores, words], written with ShardTensorToMesh): a table placed with
  `place(per_die=...)` has each die's rows at one L1 address. After conversion the dies' descriptors are identical
  (checked by signature), so each program launches as one SPMD ProgramDescriptor with a memoized hash and no per-core
  args; a kernel that cannot be converted keeps a MeshProgramDescriptor with per-core args patched per call (correct,
  slower host). Io slots: x, W, out; G / P / R are persistent per-shape buffers (`_buf`) shared by every fused call of
  that shape, their reuse ordered by the workers' ready handshake.
- **API** (`automatmul.prepare_ag_weight / all_gather_matmul / prepare_rs_weight / matmul_reduce_scatter`, `_ccl.py`):
  in place of all_gather_minimal_matmul_async (AGMM, incl. SwiGLU via activation="swiglu" on a paired weight) and
  minimal_matmul_strided_reduce_scatter_async (MMRS). path=None prices fused vs split per call shape (`choose_ag`,
  `choose_rs`), "fused" / "split" force one. The AG weight is permuted per die once (ring K order + ilv 2); the RS weight
  is the plain row-parallel shard. The split AG path is own gather (same G layout) + automatmul.matmul; the split RS
  path is automatmul.matmul + tt-metal's reduce_scatter_minimal_async (8 workers x 8 buffers per link) with
  automatmul's own global semaphores.
- **Pricing (`price_ag`, `price_rs`; hook sent to N1, not in `_cost*.py`).** AG fused = max(T_amm(program 0 on the
  reduced grid) + stall, T_gather) + T_amm(later programs); stall = max over remote gather K blocks j (G order) of
  (T0 + n_j T_PKT - t0 (nkb + j) / (4 nkb)), n_j = the packets a worker has received when block j is complete, counted
  from the kernel's own packet order (`gate_arrivals`, exact); T_gather = T0 + NSEQ T_PKT. Split = T_gather + automatmul's
  own plan on the full grid. RS fused = T_step + 3 max(T_step, T0 + npk T_PKT). T_PKT = 0.227 us (4-stream probe cap,
  X1 pmode 168) is the per-stream packet time now that both RISC loops are under it (slack probes above); T0 = 4 us.

#### 2.17.X3 Gate race fixed, fused RS phases are DRAM-bound, activation in L1, M-chunked FusedRS1, the "Ethernet cap" is a NoC link, wo (X3, 2026-11-24)

Measured on TTOP qb2-120-p02t03 (holds hold-20261124T183255-e16b3f), tree 27250736 + the automatmul patch, working-tree
op overlaid. Sustained protocol (trace of 10, 1 s load, median of 5 x 0.2 s) unless marked eager. Code `_ccl.py`,
kernels `xfu_in0_sender.cpp`, `xrs_in0_receiver.cpp`, `xag_common.h`, `xag_rd.cpp`; tests and results
`qwen38-mm-bw/fp_model/x3/` (`res/*.jsonl`, `res/prof_*.txt`); handover `fp_model/X3_HANDOVER.md`. [M unless marked]

- **Correctness: the fused all-gather's gates were racy (fixed).**
  - X1 / X2 summed the increments of all contributing workers into one semaphore per slice: slices 1 / 2 waited
    for L (kb + 1), slice 3 for 2 L (kb + 1). A worker one K block ahead could open a block whose other share had not
    landed. In the logged cases it was slice 3's other half; one link ahead of the other also qualifies.
  - X2's sweep did not see it: the split ran first in the same process and left the right data in the shared G.
  - On a fresh G (`x3/test_fagdbg.py`, new data every call): 4 / 80 calls stale with the stock NoC assignment.
    With the fabric sender on NoC0 (AMM_CCL_SWAP=1, a different timing) nearly every call was stale on die 1.
  - The diagnosis fits the error against (previous − current) x W per gathered block. The stale blocks were slice 3,
    K blocks 0-1 at S = 128 and K block 2 at 1024, with cosine 0.71 (half the block).
  - **Decision:** one gate semaphore per (worker, kind): ids 4 .. 4 + 4L − 1 on the in0 senders, as A fwd links,
    A bwd links, B fwd, B bwd (`Spec.gate_sems="per_worker"`, `xfu_in0_sender.cpp grp`). A block opens when every
    contributing worker's own count has reached it.
  - Result: 240 / 240 stress calls exact to PCC 0.99996 (gdn_out, gdn_in, qkvg at S = 128 / 1024, both NoC
    assignments). Fused AG times unchanged: gdn_out 1024 174 µs, gdn_in 1024 297 µs.
  - The RS gate (one semaphore, 2L increments per phase) is safe by causality: a worker cannot run a whole phase
    ahead, because phase k + 1's data needs this die's phase k + 1 compute, which needs every share of R_k.
  - The release test `test_automatmul_ccl.py::test_all_gather_matmul_gate_stress` (fresh G, 16 calls, NoC1 and
    NoC0 senders) keeps it.
- **Task 1: there is no "phase-1 excess"; the RS phases are DRAM-bound.**
  - Method: per-phase timestamps instead of per-K-block zones (AMM_XRS_PZ=1). The in0 senders mark PH_START /
    PH_RD0 / PH_END, the writers PH_WR, the workers XG_*, and RS_GATE stays as is. The whole call fits in the
    profiler buffer (`x3/prof_rs1.py`, `res/prof_rs1_d1024.txt`).
  - down, S = 1024, eager, stash off: phases 0-3 take 44 / 60 / 60 / 62 µs, span 236 µs.
  - The R gates wait 0-6 µs: each transfer (writers done ~55 µs → R landed ~90 µs, 0.24 µs per packet) lands
    before its consumer's last K block.
  - X2's "phase 1 ~93 µs" was the end of the first transfer (XG_PHB 93), not a phase.
  - Mechanism. Phase 0 moves 17.4 MB of DRAM traffic per die: weight 5.9, activation 8.9, P write 2.6. That is
    395 GB/s over 44 µs: this 2D quarter-N phase is DRAM-bound.
  - Phases 1-3 add the RS traffic, 7.8 MB: the workers' P reads, the neighbours' R writes into this die, and the
    consumers' R reads. 25.3 MB at the same ~400-420 GB/s = 60-64 µs. Measured 60.
- **Task 2: the activation held in L1 across the phases (`XRS_STASH`, AMM_XRS_STASH=1, default).**
  - In phase 1 every core of a row keeps K blocks b with b ≡ its column (mod nbx) in a stash CB (index 12; 128 KB per
    core at down 1024, checked against the 1400 KB budget, otherwise off). The receivers make one local NoC write
    per kept block, flushed before the next slot handshake.
  - Phases 2-4: the in0 sender reads block b from its owner's stash in one NoC read along the row (owner NoC x in
    XRS_XS, row y as runtime arg 13), then multicasts it as before.
  - Eager down 1024: phases 49 / 50 / 60 (12 µs R wait) / 49, span 236 → 219 µs. Phase 0 costs +5 µs for the
    stash writes.
  - Phases 1-3 move 16.4 MB at ~330 GB/s: no longer DRAM-bound. The remaining floor (~45-49 µs) is the 2D
    pipeline on a quarter-N block. That is not yet priced: `_cost2d` gives 61.5 for the step program, and N7 owns it.
  - Sustained FusedRS1 / split (amm + tt reduce_scatter), µs (`res/sweep_rs.jsonl`):

    | op | 32 | 128 | 512 | 1024 | 2048 | 4096 |
    |---|---|---|---|---|---|---|
    | down | 100.1 / **64.8** | 113.3 / **75.9** | **153.1** / 164.5 | **274.6** / 278.8 | **511.8** / 551.1 | 1099.4 / **1036.1** |
    | wo | 40.3 / **33.7** | 49.2 / **44.3** | 122.9 / **112.6** | 220.0 / **205.9** | 425.7 / **391.6** | 911.5 / **759.5** |

    PCC 0.99988 (down) / 0.999963 (wo), the same as the split.
  - `choose_rs` stays split by default. The fused down wins at 512-2048 (−7 % at 1024 eager, −7 % at 2048
    sustained) is not priced yet: price_rs lacks the DRAM-traffic term above. `path="fused"` selects it.
- **Task 3: M-chunked plans in FusedRS1.**
  - One multi-phase program per M chunk, run in sequence. Chunk c writes phase k at rows mt0_c + k Mt_c of the
    stacked P / R [3 S, N / 4]: these are the writers' own offsets (program_2d's mt0 row start, batch stride
    Mt_c N_t).
  - The workers take the same offset (compile-time arg 32, `Spec.rs_off`, `xag_rd.cpp` RS_OFF). The consumers read
    R at row mt0 + y pcm with phase stride Mt_c N_t. Each chunk has its own RS workers.
  - The ready handshake orders a chunk's writes into a neighbour's R after that neighbour's previous chunk.
  - down 4096 (chunks Mt 56 on 10x8 + 72 on 10x9): PCC 0.999881. 1099 µs vs split 1036: each chunk pays its own
    first phase and tail.
- **Task 5: the "per-die Ethernet cap" (85.6 GB/s, T_PKT 0.227 µs) is a NoC link (§4 item closed).**
  - Probe `x3/test_ethcap.py` (`res/ethcap.jsonl`): xag workers in probe mode, 4 KB packets, any set of streams per
    die. GB/s per stream, L1 destination / 2-chunk DRAM scatter:
    - 1 stream, or any 2 per die: 32.7 / 25.3, the sender RISC loop. This covers one direction on 2 links, both
      directions on 1 link, and both directions on 2 links.
    - 3 TX streams on one die: 28.6-29.3 (86-88 GB/s per die).
    - 4 TX streams: 18.9 / 17.3-17.6 (70-76 GB/s per die).
    - One die receiving 4 streams while each sender sends 2: 32.7 / 25.3. RX is not capped.
  - Mechanism. The fabric sender (xag_wr) is a WriterConfig kernel, so it issues on NoC1 (tt-metal's preferred
    DRAM-write NoC). NoC1 goes north then west, so each payload write goes up the worker's column to the Ethernet
    row (y = 1) and then west along it. A die's senders converge on that row's west-bound links: 3-4 streams on one
    64 B/clk link (86.4 GB/s at 1.35 GHz, ~0.87 of it reached with 4 KB + header packets).
  - The routers' RX writes (receiver local-write NoC 1) go north from each Ethernet core's own column into distinct
    worker rows, so they are disjoint. That is why RX is never capped.
  - Proof: with the sender on NCRISC (NoC0: east along the worker's row, then south down the Ethernet core's own
    column) and workers in distinct rows, every configuration runs uncapped: 4 x 32.75 / 4 x 25.5 GB/s per die
    (`res/ethcap_swap.jsonl`).
  - qb2ctr's MAC counters were not needed. It also crashes with `--devices 0,1,2,3` beside a workload (malloc
    assertion); it runs alone.
  - For the cost model (sent to N6 → N7): per-stream packet time = max(sender loop: 0.126 µs per 4 KB to L1, 0.161
    as a 2-chunk DRAM scatter; reader loop: ~0.22-0.23 µs for the gather's 2 DRAM reads + header; link share of the
    worker → Ethernet-core routes on the sender's NoC, `_noc.maxmin`).
  - **Decision: AMM_CCL_SWAP stays 0.** With the swap, own AG gains only 5 % (2048: 229 → 218 µs; the reader loop
    binds just above the cap). In the fused programs the 4 workers share one free row, so their NoC0 routes
    converge on that row and cross the matmul's NoC0 traffic: fused gdn_out 1024 took 203 vs 174 µs.
  - The NoC choice for the fused case should come from pricing the routes (N6's note).
- **Task 4: wo, from first principles. An RS structure can win; the 4-step one cannot.**
  - Two mechanisms bind.
    - Transfer: a ring reduce-scatter sends 3/4 of each die's partial out of the die, T_x = 3 S (N/4) 2 B / C_die.
      C_die (the NoC cap above) gives 0.0897 µs per row at N = 5120. tt-metal's reduce_scatter_minimal_async runs
      exactly at it: 183.7 µs at 2048, 367.5 at 4096 (C1, `x2/res/c1_node.jsonl`).
    - Compute: T_c = automatmul on the full N.
  - So any overlapped structure has T ≥ T_c / P + max(T_c (P − 1) / P, T_x) + tail, with P pieces (`x3/rs_bound.py`).
  - For wo 2048 that bound is 242 µs with P = 4 (T_c 232.8, T_x 183.7) against the split's 391.6. 4096: 478 vs 760.
    The bound is far below the split at every S ≥ 512.
  - What the 4-step ring (FusedRS1) does instead. Profile `res/prof_rs1_w2048_st.txt`, eager:
    - Phases compute 38 µs each.
    - Each R gate waits 47 / 58 / 39 µs.
    - The per-phase cycle is: output write tail (14-18 µs after the last K block) → all 80 writers done → transfer
      (320 packets per worker, 61-80 µs at 0.2-0.25 µs) → residual read + last K block → next phase's write.
    - That is a serial chain of ~90-100 µs per phase, because the matmul itself waits for R before it can write the
      partial the next transfer needs.
    - Span 356 eager; 426 sustained vs split 392.
  - The structure that reaches the bound decouples the reduction from the matmul. The matmul writes all its
    partials (P blocks in the staggered order) and never waits. The RS workers receive a half block, add their own
    die's partial of it (TRISC on the worker cores), and forward it.
    - Adds per die per phase: ~1280 tiles at S = 2048 over 4 worker cores, ~24 µs. That fits under the 61 µs
      transfer.
    - T ≈ max(T_c, T_c/4 + T_write + T_x) + tail ≈ 248 µs eager at wo 2048, vs ~380 split.
    - Not built: worker compute kernels + an L1 receive ring. Recorded as the next RS step.
  - With the transfer at the NoC-capped 0.2 µs per packet, T_x stays at 184-192 µs at 2048. Lifting the cap needs
    the senders on NoC0 in distinct rows (above) and a faster reader loop.
- **Split all_gather_matmul at S = 128 (N6's question): no split-path cost.**
  - The split's matmul takes 96.2-96.3 µs, the same BANDS plan, in every form (`res/split.jsonl`, `res/amm128.jsonl`):
    on G with the AG-permuted weight, on G with a plain weight, on a replicated x with a plain weight (C1's "amm"),
    and on a replicated x with the AG weight.
  - Gather + plain amm in one trace = split = 116.4 / 116.5 µs.
  - The gap is the planner. BANDS P1 is priced 64.4 and measures 95.8 at gdn_in M = 128; 2D (11x4) is priced 82.9
    and measures 81.1. N6 / N7 own that price.
- **Release tests: `tests/ttnn/unit_tests/operations/matmul/test_automatmul_ccl.py`.**
  - 27 cases, skipped without 4 Blackhole devices, pytest-timeout 120 s each. They cover:
    - all_gather_matmul fused / split / priced at gdn_out 32 / 128 and gdn_in 512, and swiglu fused / split;
    - the multi-chunk AG (gdn_in 4096);
    - the gate stress on a fresh G (NoC1 and NoC0 senders);
    - matmul_reduce_scatter fused / split / priced at down 128 / 1024 and wo 512;
    - the M-chunked RS (down 4096);
    - a traced replay of both fused calls.
  - Runner: `fp_model/x3/run_ccl_tests.py` (tt-smi reset, one node id per process, 300 s process timeout).
  - 27 / 27 passed, 9.5-16.8 s per process (`x3/res/ccl_tests.txt`).
- Integration guide for the 27B model: `fp_model/x3/INTEGRATION.md`.

#### 2.17.X4 The decoupled reduce-scatter (FusedRSD), priced RS choice, route-priced CCL placement (X4, 2026-11-25)

Measured on TTOP qb2-120-p02t03 (holds hold-20261125T001238-65e307 .. hold-20261125T043544-961ca9), tree 27250736 +
the automatmul patch, live op overlaid. Sustained protocol unless marked eager. Code `_ccl.py` (FusedRSD, rsd_runs,
choose_workers, eth_channels, price_rs / price_rsd / rs_prices / choose_rs), kernels `xrd_common.h`, `xrd_rd.cpp`,
`xrd_add.cpp`, `xrd_wr.cpp`, `xrd_fin.cpp`, writer option `XRS_ALLSTACK` (+ any-length `XRS_WXY`); tests and results
`qwen38-mm-bw/fp_model/x4/` (`res/*.jsonl`, `b*.sh`); handover `fp_model/X4_HANDOVER.md`. [M unless marked]

- **Structure (X3's design, built).** The matmul is FusedRS1's 4-phase 2D program without the residual: every phase,
  the last too, goes to a stacked P [4 S, Nb] (`XRS_ALLSTACK`), and the writers raise WRITTEN on the RS cores after
  each phase; it never waits on a transfer. One worker per (direction, link): reader (P_k pair, R_{k-1} pair once
  arrived), TRISC add (copy at stage 0), fabric sender into the neighbour's stacked R [3 S, Nb]. Stage 0 sends P_0;
  stages 1-2 add and send; 4 **finisher** cores do stage 3 (R_2 + P_3 -> output), so a worker runs 3 stages and the
  last overlaps the workers' stage 2. The finishers poll their worker's arrival counter by NoC reads (no fabric
  atomic targets them) and release it when done.
  - **Bank pairs.** A packet is tiles g and g + 8 of the phase block's row-major order: one DRAM bank, adjacent pages,
    so every move is one 4 KB read / write / fabric write. `rsd_runs` puts block a's column c at positions c % 8 < 4
    (forward lanes) and block b's at the rest, so the chains still carry one block each. Lanes rotate over the links
    block by block (each worker reads its direction's 4 banks, not 2). Needs Nb / 32 % 8 == 0 and even chunk rows:
    S = 32 and odd-chunk plans are priced inf (`price_rsd`), never chosen; a forced RS_PATH=decoupled raises.
  - Correct on the first device run after one host bug (the output slot needs the real address as its build value):
    PCC = split on every die (wo 0.999962, down 0.999879), fresh x every call, 4-8 calls per shape, S 128-4096, the
    2-chunk down plans, both placements, finishers on / off; release tests below.
- **Sustained, µs** (`x4/res/sweep_x4.jsonl` split / FusedRS1, `sweep_fin.jsonl` decoupled with finishers):

  | op | 128 | 512 | 1024 | 2048 | 4096 |
  |---|---|---|---|---|---|
  | wo decoupled / split / FusedRS1 | 55 / **44** / 49 | **93** / 113 / 122 | **171** / 205 / 222 | **322** / 394 / 424 | **747** / 755 / 913 |
  | down decoupled / split / FusedRS1 | 113 / **76** / 113 | 156 / 162 / **152** | 274 / 280 / **272** | 521 (497-504 row/NoC1) / 548 / **510** | - / 1042 / **1028** |

  - wo (K = 1536 per die: transfer-heavy) is where the reduction off the matmul pays: 0.82-0.91 x split at 512-2048.
    down (K = 4352) keeps FusedRS1 by 2-4 %: its phases (84 µs eager at 2048) are longer than a worker stage, so the
    decoupled program is matmul-bound plus its stage-3 tail, while FusedRS1's in-matmul residual costs little there.
  - Steps that got there (wo 2048): 468 (2 reads + 2-chunk scatter per packet, fixed lanes) -> 364 (bank pairs) ->
    356 (grouped reader, batched adds, bf16 Dst) -> 322 (finishers).
- **Where a worker's time goes** (eager, per-RISC wait accounting XRD_ACCT + slack probes XRD_*_DELAY, wo / down
  2048, 320 pairs per stage, `x4/prof_rsd.py`; X4_HANDOVER has the tables):
  - Reader issue: ~0.10 µs (~135 cycles) per pair: two 4 KB read issues + group bookkeeping (busy time less waits).
  - Read return: with the sender on NoC0 the reader is on NoC1, and its two 4 KB DRAM reads wait 30-36 µs per stage
    for completions (wo 2048; down 51-53): ~0.11 µs per pair. With the reader on NoC0 (sender NoC1): ~2 µs per stage.
    More reads in flight made it slower (16 / 32 / 48 pairs: 322 / 340 / 349 µs), so it is the NoC1 DRAM return
    path's rate under the matmul's own NoC1 traffic, not latency. [M; the rate's mechanism is §4 X4-1]
  - Sender: ~0.15 µs issue per pair + ~0.02 fabric slot waits (6.3 µs per stage) + ~0.01 sent waits.
  - TRISC add: slack (a 100-cycle-per-pair probe on the math RISC adds ~2 µs per stage).
  - So a pair costs max(reader 0.10 + return, sender 0.17, link): ~0.21 µs with the sender on NoC0, ~0.2-0.23 with it
    on NoC1 (the X3 4-stream NoC1 cap). Against the 64-cycle (0.05 µs) wire time of 4 KB this is 4x: the gap is the
    RISC loops and the NoC1 return, not the link.
- **wo 4096**: no activation stash (pcm 16 single-chunk plan: 1.3 MB of stash does not fit), so each phase re-reads
  the activation (12.6 MB) and the phases and the workers' NoC1 reads are DRAM-bound (stage RD waits 51-106 µs): the
  term that grows faster than S from 2048 to 4096. With finishers the decoupled RS still edges split (747 vs 755).
- **down 2048 500-537**: not a race. 537 is without finishers; with them rows / NoC0 gives 512-516 and row / NoC1
  497-504 over 3 repeats each: the placement (the reader's NoC; down's stages are matmul-paced, so the sender's NoC1
  cap costs nothing there while the NoC0 reader saves its return waits).
- **Placement and sender NoC (task 3, `choose_workers`).** Candidates: one free row (`free_cores`) or distinct rows
  (`distinct_row_cores`, the free column first) x sender NoC0 / NoC1, priced per die: the sender -> Ethernet-core
  routes with `_noc.eth_stream_times` (N7's hook; a configuration with a shared link keeps the measured T_PKT, N7's
  open item), and the worker loops above. Measured (wo / down, 1024 / 2048, no finishers): rows + NoC0 187 / 356 /
  286 / 530, row + NoC1 196 / 387 / 281 / 500, row + NoC0 276 / 542 / 334 / 641, rows + NoC1 246 / 498 / 322 / 577.
  The model picks rows + NoC0 (best for wo; down within 2-6 %, §4 X4-1). The AG / FusedRS1 workers keep X3's
  placement (AMM_CCL_SWAP stays 0: X3's fused gdn_out evidence).
- **Pricing (task 2).** `price_rs` (FusedRS1): per phase max(2D steady part, the phase's DRAM bytes at 8 x
  CH_PG_GBPS = 436 GB/s: weight quarter + activation (phase 0, or every phase when the stash does not fit) + the
  partial + 3 x the partial of RS traffic), and from phase 1 no earlier than the previous partial's write (its bytes
  at the DRAM rate) + T0 + the transfer at T_PKT + one K block. `price_rsd`: the same phase rule, stages at the pair
  time of `choose_workers`, the finishers behind stage 2. Split: automatmul's price + tt-metal's
  reduce_scatter_minimal_async as measured (C1's table, interpolated; replaces the 23.4 + 0.087 S fit, 10-17 µs high).
  `choose_rs` takes the cheapest of the three (no switch). Prices and choices per shape: `x4/res/prices_final.jsonl`.
  It picks the measured best at wo 512-4096 (decoupled), down 32-128 (split) and down 512-4096 (FusedRS1); at wo
  32 / 128 it picks FusedRS1 where split is 6 / 5 µs faster (§4 X4-3). The prices still run 10-20 % under the
  sustained measurements (wo 2048 decoupled 281 vs 322; down 1024 FusedRS1 218 vs 272): the 2D phase price is the
  eager-clock pipeline (§2.17.X3: quarter-N floor) and the sustained clock is lower.
- **API**: `path=` is gone from `all_gather_matmul` / `matmul_reduce_scatter`; experiments use the debug hooks AG_PATH
  / RS_PATH and XRD_* (`_debug.py`).
- **AMM_2D_REM default on**, for main (§2.12 F2 entry): `_ccl.plan_2d(rem=False)` for the residual-adding FusedRS /
  FusedRS1; FusedAG / FusedRSD take remainder plans (none of the 27B CCL shapes plans one; forced qkvg 128
  1x4 + 3 in FusedAG: PCC 0.999965).
- **Release tests** `test_automatmul_ccl.py`: + `test_matmul_reduce_scatter_decoupled` (wo 512 / 2048 / 4096, down
  1024), `..._decoupled_odd_chunk` (down 4096: priced inf, forced raises), `..._decoupled_stress` (8 fresh calls; rows +
  NoC0 / row + NoC1; finishers on / off); the traced replay includes a decoupled call. Results:
  36 / 36 passed with finishers on (`x4/res/ccl_tests_final2.txt`, one process per case with `x4/run_ccl_tests.py`).

#### 2.17.X5 Split priced by the RS's run time, the decoupled RS's door contention, even-row chunks, `_ccl` switches (X5, 2026-11-25)

Measured on exabox job 234660, qb2-120-p01t01 (this node throttles under sustained load: compare same-node numbers
only), tree 27250736 + the automatmul 11-18 patch, live op overlaid. Sustained protocol (trace of 10 calls, 1 s load,
5 x 0.2 s windows, median) unless marked eager / profiled. Scripts and results `qwen38-mm-bw/fp_model/x5/` (queue jobs
`q_local/*.sh`, `res/*.jsonl`, profiles analysed with `prof_prog.py` / `prof_rsd.py` / `prof_rs1.py`); handover
`fp_model/X5_HANDOVER.md`. [M unless marked]

- **X4-3: why the split costs less than its two parts (closed).** Two mechanisms, both outside the RS's own work.
  - *Dispatch (S <= 128).* A traced program first gets its launch messages and runtime args from the dispatcher, then
    runs once the previous program's cores are done (~0.5 us go gap). Behind the matmul or a ttnn.add, the RS's
    launch messages land 12-25 us before that program ends and its kernels start 0.5 us after it: it costs only its
    run E (12.3-13.5 us at S = 32, profiled). Behind another RS they land only 4.5 us after the previous RS ends and
    the kernels start 4.2 us later, so an RS -> RS loop pays 8.7-11 us of dispatch per call (profiles
    `x5/prof/wo32_{rs,mm,split,fill16+rs,fill64+rs}.csv`, die 0: RS period 21.0 us profiled = 12.3 run + 8.7). X4
    priced the split with C1's "RS alone" table, i.e. that loop (23.4 us at S = 32), which never occurs in a split.
    Fillers confirm it (`x5/res/x43.jsonl`): ttnn.add of 5.8 / 12.2 / 43.7 us before the RS gives 28.96 / 28.99 /
    55.53 us at S = 32 (flat while the RS's exposed dispatch exceeds the filler, then filler + 12.24).
    Why RS -> RS cannot overlap while mm -> RS and RS -> mm can is not pinned down (suspected: the per-core kernel
    config ring holds one RS configuration, not two; §4 X5-1). It does not matter to any automatmul path.
  - *Clock (S >= 512).* The remaining "overlap" at large S (wo 2048 25 us, wo 4096 78 us) is the matmul, not the RS:
    profiled cold (5 traced iterations) wo 512 runs mm 53.9 + RS 50.4 + gaps = 104.7 us per split, the sum of its
    parts (mm 54.0, RS 50.6); sustained, mm alone is 68.8 us (throttled) and the split 114.5. Interleaved with the
    low-power RS the matmul throttles less. That is the sustained-clock gap every RS path shares (§2.17.X4 "prices run
    10-20 % under"), not a split mechanism; mm + mm (38.67 = 2 x 19.33 at wo 32) shows no overlap between programs.
  - **Pricing** (`_ccl.TT_RS_US`, `split_us`): split = automatmul's price + the RS's run E(S), measured behind a 43.7 us
    filler: 12.24 / 19.07 / 50.13 / 93.40 / 179.66 / 363.2 us at S = 32 / 128 / 512 / 1024 / 2048 / 4096 (down and wo
    within 0.1 us). X4's 23.4 + table is gone. wo 32: split priced 32.6 (measured 33.2), FusedRS1 42.1 (40.9): the
    chooser now picks split at wo 32 / 128 (X4 picked FusedRS1, 6 / 5 us slower).
- **X4-1: the decoupled RS reader's "NoC1 return rate" (mechanism found).** It is door contention with the matmul's
  own NoC1 traffic: the readers' 4 KB DRAM reads go through the NoC1 doors that the matmul's output writers (all on
  NoC1, §2.4) write the partials through. A door holds ~6.5 accepted requests and queues the rest per entry link (N9,
  §2.18 REQ_DOOR_ACC); 4 workers x 2 reads x DEPTH pairs over 8 doors put DEPTH reads on each door. With DEPTH 16 the
  RS reads crowd the writers: eager profile wo 2048 (`x5/res/prof_rsd_wo2048_*_ph.txt`), matmul phase 3 takes 67 us
  (DEPTH 16) vs 53 (DEPTH 8) and 50 (DEPTH 4), its writes are in DRAM at 245 / 216 / 206 us, the call ends at 290 /
  278 / 332 us: at DEPTH 4 the matmul is fastest but the readers bind (read waits 56-64 us per 320-pair stage vs
  33-39 at 8). So X4's "deeper is slower" was the matmul losing door turns, not the reader's latency.
  - **Decision: XRD_DEPTH 16 -> 8.** Sustained (`x5/res/x5_depth.jsonl`, DEPTH 16 / 8 / 4 / 12): wo 2048 339.5 /
    337.7 / 372.3 / 337.8, wo 1024 180.4 / 173.8 / 195.7 / 174.7, wo 512 100.2 / 96.4 / 104.5 / 98.0, down 2048 545.3
    / 543.3 / 559.3 / 555.1, down 1024 289.3 / 294.4 / 305.2 / 286.7, wo 4096 776.0 / (8: 744.5 in the final sweep)
    / 833.7 / 758.1 us. Only down 1024 prefers 12-16 (+1.8 %).
  - With DEPTH 8 the DRAM-bytes phase rule of `price_rsd` (t_ph = max(steady part, phase bytes at 436 GB/s)) holds:
    wo 2048 priced 281.1 us, eager measured 277.9.
  - **Rejected: workers outside the matmul rows** (`free2`: two workers in each free row, NoC0 senders link-disjoint,
    to keep the readers' NoC1 responses off the rows' in0 multicast links). The readers waited as long (stage 1 read
    waits 24-30 us vs 29), the call got slower (eager wo 2048 334 vs 290 us; sustained wo 512 / 1024 / 2048 / 4096
    104.1 / 197.8 / 379.1 / 813.9 vs 99.4 / 180.2 / 341.1 / 783.8; only down 2048 528 vs 552). Removed.
  - Down's placement (row + NoC1, readers on NoC0, X4: 2-6 % faster at down 2048): the same mechanism (readers on
    NoC0 leave the matmul's NoC1 doors alone; down is matmul-bound, so any matmul slowdown shows); not priced (§4 X4-1).
- **X4-2: even chunk rows in the plan search (done).** `_cost2d.plan(m_mult=)` keeps every M chunk's rows a multiple of
  m_mult (equal and uneven splits); `_ccl.plan_2d(m_mult=)`, FusedRSD and `price_rsd` pass `rsd_mult(Nbt)` = 16 /
  gcd(Nbt, 16) = 2 for N / 4 = 1280. down 4096 now plans 48 + 80 rows (was 81 + 47, priced inf) and runs decoupled:
  1062.4 us sustained at DEPTH 16, PCC 0.99988 (`x5/res/x41_sweep.jsonl`); priced 899.9 vs FusedRS1 829.5, so it is not
  chosen (measured: see the table below). S = 32 has no such plan: priced inf, forced raises (test).
- **Task 4: fabric header + payload in one write (built, A/B'd, not adopted).** cb_o slots of three pages [header page
  | pair], the header kept at the end of the slot's first page and patched per packet, one NoC write of header +
  4 KB (`res/merge_kernels/`). Priced first: the sender drops one write issue (~0.025 us of its ~0.17 us per pair),
  which pays only where the sender binds, and with the readers and the matmul's phases binding at wo 2048 it does
  not. Measured (DEPTH 8, merge off / on): wo 2048 337.7 / 333.8, wo 1024 173.8 / 175.7, wo 512 96.4 / 96.8, down
  2048 543.3 / 539.4, down 1024 294.4 / 287.8 us; eager wo 2048 277.9 / 277.6. Within +-1.2 %: removed, kernels
  back to two writes.
- **Chooser vs measured, every 27B RS shape** (final code, DEPTH 8; `x5/res/sweep_x5.jsonl`, sustained µs,
  decoupled / split / FusedRS1, **measured best**, the chooser's pick in brackets):

  | op | 32 | 128 | 512 | 1024 | 2048 | 4096 |
  |---|---|---|---|---|---|---|
  | wo | – / **33.2** / 40.9 [split] | 54.5 / **44.3** / 49.1 [split] | **97.7** / 114.8 / 124.4 [dec] | **175.4** / 213.0 / 227.7 [dec] | **333.9** / 408.3 / 432.7 [dec] | **744.5** / 793.0 / 922.1 [dec] |
  | down | – / **61.9** / 100.1 [split] | 112.9 / **78.1** / 112.9 [split] | 166.2 / 173.2 / **159.1** [fused] | 288.7 / 303.8 / **280.9** [fused] | 554.5 / 588.4 / **529.7** [fused] | 1088.0 / 1104.2 / **1077.9** [fused] |

  12 / 12 picks are the measured best (X4: 10 / 12). Prices (`prices` in the records) run under the sustained
  measurements by 2-20 % (§4 X5-2). down 4096 decoupled (48 + 80 rows) is 0.9 % behind FusedRS1 here; down 2048
  decoupled with row + NoC1 placement measured 524.4 vs FusedRS1 529.7 (separate runs, `x5/res/x5_place.jsonl`;
  down 1024 286.2 vs 280.9; wo 2048 row + NoC1 382.1 vs rows + NoC0 340.2): within noise of the pick, and the
  placement price that would see it is §4 X4-1 (b).
- **Switches (S2's list for X4):** `_ccl` reads no environment variable now. AMM_AG_ILV (2) and AMM_AG_SEGK_MIN (48),
  AMM_CCL_TPKT / AMM_CCL_T0 -> constants; AMM_XRS_STASH -> the stash wherever it fits (X3); AMM_RS_PHASES -> FusedRS1
  always (the 4-program FusedRS stays only as the path for plans FusedRS1 refuses); AMM_CCL_SWAP / AMM_XRS_PZ ->
  `_debug` hooks CCL_SWAP / XRS_PZ. Call caches key on `_debug.key()`. The dead IN0_STATEFUL path left
  xfu_in0_sender.cpp. 8 fewer AMM_* environment variables read by the op.
- **Release tests** `test_automatmul_ccl.py` (36 cases, one process each, `x5/run_ccl_tests.py`): first run 35 / 36
  (`x5/res/ccl_tests_x5.txt`: down 1024 priced -> FusedRS1, PCC nan on die 2 in call 0; that path is unchanged by X5);
  the case and its forced-FusedRS1 twin then passed 12 / 12 (`x5/out/071_rerun.log`) and the full file 36 / 36
  (`x5/res/ccl_tests_x5b.txt`). An intermittent FusedRS1 fault on a fresh process stays open (§4 X5-3).
  `..._decoupled_odd_chunk` became `..._decoupled_even_chunks` (down 4096 decoupled runs; S = 32 priced inf, forced
  raises).
- **Profiler zone-hash collision (fixed):** tt-metal hashes a zone's "name,file,line" to 16 bits; astream_out.cpp's
  A_STREAM at line 103 hashed like wstream.cpp's W_READ (line 72), so every profiled BANDS run threw "Source location
  hashes are colliding". A comment line moves A_STREAM; `x5/zone_check.py` checks the live kernels against a node's
  zone log.

#### 2.17.X6 FusedRS1's R gate race: a summed gate opened on a half-written R (X6, 2026-11-25)

Measured on exabox job 235002, qb2-120-p01t01 (X5's node), tree 27250736 + the automatmul 11-18 patch, live op overlaid
(pre-fix copy `amm_op_pre` = the live tree + the XRS_SKEW hook only). Scripts, tests and results
`qwen38-mm-bw/fp_model/x6/` (`test_x6race.py`, `q_local/*.sh`, `res/*.jsonl`, `summarize.py`); handover
`fp_model/X6_HANDOVER.md`. [M unless marked]

- **X5-3 (closed): the fault is the R gate, a cross-die handoff with no guarantee.** FusedRS1's in0 kernels read R_k
  (the neighbours' phase-k partials) when one semaphore, raised by all 2L = 4 RS workers of the die, reached
  2L (k + 1). Each worker raises once per phase whose packets on its link have landed (`xag_wr.cpp` poll_gates), so the
  sum counts phases, not sources: 2 raises from each forward worker (the r - 1 neighbour's P_0 and P_1) open phase 1
  while the r + 1 neighbour's P_0 has not landed. X3 called this gate "safe by causality" (a worker cannot run a whole
  phase ahead); that holds only while the dies run within a phase of each other. A neighbour's P_{k+1} needs that
  neighbour's phase k + 1, which needs R_k from *its* two neighbours, not from this die's other neighbour: nothing
  bounds the lag between a die's two neighbours. The ready handshake bounds only the start (a die's forward workers,
  which raise for r - 1's packets, first wait for r + 1's ready, i.e. for r + 1's program to *start*).
- **Handoffs audited** (FusedRS1, kernels `xag_rd/wr.cpp`, `xfu_in0_sender.cpp`, `xrs_in0_receiver.cpp`,
  `xrs_resid.h`, `mm2d_in1_sender_writer.cpp`, `xrs_in1_receiver_writer.cpp`, `mm2d_compute.cpp`), each with what
  guarantees it:
  1. Writers -> RS readers, "P_k is in DRAM": `noc_async_write_barrier` (acked), then one WRITTEN increment per writer
     core on each worker; the reader waits WRITTEN >= NWR (k + 1). A sum over writer cores again, exact only if no
     writer can finish phase k + 1 before every writer has signalled phase k. The 2D handshakes give that when a phase
     has more K blocks than the in0 CB has slots (<= 3): a core's last in0 block of phase k + 1 needs every core of its
     row to have freed block nblocks - 1 - slots >= 0 of that phase, hence to have its in1, hence every core of that
     in1 column to be in phase k + 1's in1 loop, which a writer kernel enters only after phase k's output writes and
     signal. Every 27B plan has >= 4 K blocks (down 4-17, wo 4-6; FusedRSD 6-17, `x6/plans*.py`); the planner's
     floor was 3. **Decision:** `RS1_MIN_BLOCKS = 4` (no plan changes; zero cost).
  2. Reader -> sender (same core): per-trid read barrier, then FILLED. Sender -> ring slot reuse: FREED after packet
     j - 2's writes left L1 (NIU sent count). Exact.
  3. Sender -> neighbour's R + arrival counter: fused scatter write + atomic increment every CH = 8 packets and at each
     phase's end, one fabric channel (FIFO). The router runs `flush_write_to_noc_pipeline` before the increment, which
     waits until its writes have *left* the Ethernet core (`ncrisc_noc_nonposted_writes_flushed`, tt-metal
     `fabric_edm_packet_transmission.hpp`), not until DRAM acked them. So "count reached" orders the R writes before the
     reads only by latency: after the increment the worker must poll it, raise 80 gate increments, and the matmul core
     must poll and issue its read (>= ~0.3 us for the first core raised). Shared by every tt-metal fabric CCL and by the
     fused all-gather's gates; no stale page traced to it in the stress below (§4 X6-1).
  4. Arrival counter -> gate raise: per worker, its own link's packets in send order. Exact.
  5. **Gates -> R read: the fault above.** Fixed (below).
  6. R read -> compute: read barrier, cb_push_back. Exact.
  7. Buffer reuse across calls: R / P slots are written once per call; the ready handshake (a neighbour starts writing
     this die's R only after this die's program has started, so its previous reader of R is done) orders calls; chunk
     programs use disjoint rows. Counter resets (arrival, WRITTEN, gates, FILLED / FREED) happen after their last use
     in the program; global semaphores are created at 0, program semaphores start at their initial value. Exact.
  8. Activation stash (phases 2-4 read the phase-1 copy along the row): the owner's local write is flushed before
     its next slot handshake and read a whole phase later (>= nblocks - 2 handshakes of that owner). Latency-ordered,
     with a margin of a phase (~40 us) against a sub-us write.
- **Repro: a late die.** Debug hook XRS_SKEW=d:us: die d's RS readers wait D us (1350 cycles each) before their first
  read, as if die d had launched late. Every call fills P, R and the output with NaN first (`test_x6race.py`), so a
  stale page shows as a non-finite output element.
  - Prediction for die 3 late (ring 0-1-2-3): dies 0 and 2 read R_0 in phase 1 (step 2: block 2 at die 0, block 0 at
    die 2) with die 3's half missing, so die 2's output loses its first column half (forward chain) and die 0's its
    second half; die 1's phase 2 then misses die 3's P_1 the same way (partly); die 3 is clean.
  - Measured (pre-fix, D = 200 us): exactly that, every call: die 0 second half 655360 / 655360 elements non-finite,
    die 2 first half all non-finite, die 1 ~40-70 % of both halves, die 3 PCC 0.99988. Rotated for dies 0 and 2 late,
    and at down 512 / 2048 and wo 512 (`res/skew_pre.jsonl`, `res/smoke3.jsonl`).
  - Onset: predicted 60 us (die 1's P_1 lands at die 0 one phase after die 3's P_0 would), measured clean at <= 100
    and stale from 120 (`res/sweep_pre.jsonl`). The missed term: the start delay overlaps the reader's own first wait
    (WRITTEN for phase 0, ~50 us), so the onset is 50 + 60 = 110 us; 105 gave a few stale pages on one call of three,
    110 / 115 clean, and from 120 the stale region grows at ~25 K elements (~0.17 us per 4 KB packet) per us of D: the
    tail of die 3's P_0 still in flight.
- **Fix: one R gate per RS worker** (`Spec` "per_worker", ids RS_GATE + d L + link = 4-7 on the matmul cores;
  `xrs_resid.h XRS_GATE_PW`): phase k's R is read when every worker's own count is >= k + 1, the AG's X3 fix applied
  to the RS. The 4-program FusedRS keeps one gate (one phase per program: each worker raises once, so 2L increments
  mean every worker's).
  - Price: no extra NoC transaction (each raise is still one increment per matmul core; only the address differs) and
    no L1 (3 more 16 B semaphore words). The consumer polls 4 words instead of 1 when the gate is already open: ~3
    L1 loads (~8 cycles each) per phase, 3 phases, <= ~0.1k cycles per call on the in0 RISC, between handing K block
    nb - 2 to compute and issuing the R reads. When the gate is still closed the wait ends at the same instant as
    before in every non-racy case (when the last worker raises).
  - Measured after the fix, the same runs: 0 / 56 calls bad (`res/skew_post.jsonl`, `res/sweep_post.jsonl`: each
    die 200 us late at down 512 / 1024 / 2048 and wo 512, and die 3 at D = 10-150 us), against 22 / 24 bad before at
    D = 200 (the two clean ones: down 2048, dies 0 / 2 late, whose longer phases put the onset above 200) and every
    call from D = 120 at down 1024.
  - Natural rate (fresh process per trial, reset before each, NaN-filled P / R / out, down 1024 first, then down
    512 / 2048 / 128 / 32 and wo 512 / 1024 / 2048, one call each): 0 / 254 processes bad after the fix (exabox 235002 + 235496, qb2-120-p01t01: 762 calls, down 1024 as the process's first CCL program, then down 128 and wo 512; `res/nat_post.jsonl`), against 2 / 149 before it (`res/nat_pre.jsonl`; in both, every call of every shape bad on dies 2 and 3). At the pre-fix rate (1.3 %) 254 clean processes have probability ~3 %. The pre-fix pattern (dies 2-3 whole-process) was not reproduced by delaying one die's readers, so its trigger is inferred, not shown: a late second card (dies 2-3) opening the summed gate early on its neighbours, which the per-worker gate closes whatever the lag.
  - Timings (sustained, FusedRS1 forced, pre / post interleaved twice): no measurable cost (exabox 236315, qb2-120-p01t01, medians, pre-fix / fixed, rep 1 and 2): down 512 155.5 156.9 / 157.2 157.3, down 1024 277.2 275.6 / 275.4 277.7, down 2048 531.6 522.7 / 523.4 522.6, wo 512 122.7 123.0 / 122.7 122.8, wo 2048 425.9 429.2 / 428.3 428.5 us; every difference is inside the rep-to-rep spread (<= 1.7 %), as priced (<= 0.1k cycles per call) (`res/timing_amm_op{,_pre}.jsonl`)
- **Release tests** `test_automatmul_ccl.py`: 36 / 36 pass on the fixed op, one process per case (exabox 235496, qb2-120-p01t01, tt-metal 27250736; `res/ccl_tests_x6.txt`).

#### 2.17.X7 Fabric headers on the receiving router's NoC1 doors; the standalone gather's senders on NoC0; rc7c's per-core-args launch (X7, 2026-11-26)

Measured on exabox job 236994, qb2-120-p01t01, tt-metal 27250736 (built from GitHub in the job's container), live op
overlaid. Sustained protocol (trace of 10, 1 s load, median of 5 x 0.2 s). Scripts, queue items and results
`qwen38-mm-bw/fp_model/x7/` (`q_local/*.sh`, `res/*`, `out27/*.log`, `test_x7time.py`, `route_price.py`,
`guard_check.py`); handover `fp_model/X7_HANDOVER.md`. Backups `x7/base/`, `x7/base_disp/`. [M unless marked]

- **The violation, confirmed from tt-metal source in both trees we ship on (aa12bcf, 27250736).** The receiving router
  writes a header's NoC addresses unchanged on `edm_to_local_chip_noc` = 1 (`fabric_edm_packet_transmission.hpp`
  execute_chip_unicast_to_local_chip_impl: unicast / scatter / fused writes and increments, VC `EDM_NOC_VC`; the router
  static_asserts `receiver_channel_local_write_noc_ids[0] == edm_to_local_chip_noc`). `dram_bank_to_noc_xy[noc][bank]`
  holds the translated coordinate of `dram_views[ch].worker_endpoint[noc]` (DRAM is virtualized on BH:
  `risc_firmware_initializer.cpp`; `bh_hal.cpp` virtualized_core_types includes DRAM), and translated coordinates are
  NoC-independent, so a NoC1 write to the NoC0 entry reaches the NoC0-door tile through NoC1. eth_endpoint =
  worker_endpoint in both descriptors, so the NoC1 door is the router's door as well. Sites (all literal NoC 0 in a
  header): `xag_wr.cpp` 213 (G / R pages, every xag path) and probe modes 148 / 157, `xrd_wr.cpp` 71 (R of FusedRSD);
  the L1 targets in headers (ready / arrival counters, probe L1 scatter) used NoC 0 too, harmless on BH (translated
  worker coordinates, `get_noc_addr` ignores the NoC) but now FAB_NOC for one rule. Every other address in the CCL
  kernels (`xag_rd`, `xrd_rd / fin / add`, `xrs_resid.h`, `xfu_in0_sender`, `xrs_*`) is the issuing RISC's own
  traffic on `noc_index`; `_ccl.py` passes only worker (L1) coordinates. No recorded watcher / NoC trace was cheap to
  check: confirmed from code only.
- **Fix:** `FAB_NOC = tt::tt_fabric::edm_to_local_chip_noc` and `fab_page_noc` (`xag_common.h`; `xrd_wr.cpp`), used for
  every header address; local copies / outputs keep `noc_index`. Correctness and X6's gates are untouched (addresses
  only; same channel either way):
  - CCL tests 38 / 38 (36 + 2 new, below; `res/ccl_t27_fix.txt`); all-gather subset with the gather swap 16 / 16.
  - X6 race protocol on the fixed op: XRS_SKEW each die 200 us late (down 512 / 1024 / 2048, wo 512) and die 3 at
    60 / 120 us: 0 / 36 calls bad (`res/skew_t27.jsonl`); natural rate: 0 / 56 fresh processes bad (168 calls,
    `res/nat_t27.jsonl`). Router write routes got shorter (route model: 11.9-12.8 vs 13.5-14.4 hops on average), so
    X6 handoff 3's latency margin is no smaller.
- **Cost: not ~0. Mechanism found for the gather: the Ethernet row.** NoC1 doors of banks 0 / 4 are (0, 1) / (9, 1),
  on the Ethernet row; the router's NoC1 writes to them run west along row 1 from the receiving Ethernet core, over
  the links a NoC1 sender's route (north to row 1, then west, §2.17.X3) ends on. The old NoC0 doors sit in rows
  2-11, off that row.
  - Standalone gather (AllGather, the split path), pre / fixed, two reps each, us: gdn_in 2048 208.1 / 239.4 (+15.1 %),
    gdn_out 2048 249.9 / 285.9 (+14.4 %), gdn_out 512 65.8 / 73.5 (+11.6 %) (`res/mech_ag_t27.jsonl`). The same with
    the senders on NoC0 (CCL_SWAP=1, workers in distinct rows: no route on row 1): 207.5 / 207.5, 249.3 / 249.3
    (0.00 %, `res/mech_agswap_t27.jsonl`). So the whole cost follows the senders' NoC1 routes.
  - N7's max-min model with the router's write flows added (`x7/route_price.py`: 8 sub-flows per receiving stream,
    one per door) predicts no saturated link (busiest shared link 44-58 B/clk at the 4-stream rate) and so no cost:
    the measured +15 % is N7's open item (a shared NoC1 link delivers less than its max-min share) in a new place.
  - **Decision: the standalone gather's senders on NoC0 by default** (`AllGather` sets `Spec.swap`; `_kd(swap=)`; the
    hook CCL_SWAP=0 / 1 still forces either). Fixed kernels + NoC0 senders vs the old default (pre-fix kernels, NoC1
    senders): gdn_in 2048 207.5 vs 208.1, gdn_out 2048 249.2 vs 249.9, gdn_out 128 19.2 vs 19.9 us (-0.3 / -0.3 /
    -3.0 %, `res/agswap_t27.jsonl`). X3 kept NoC1 because the reader loop bound right above; it still does, and NoC0
    now costs nothing.
  - Fused programs (pre / fixed, `res/timing_t27.jsonl`, means of two reps): FusedAG gdn_in 1024 / 2048 332.2 / 332.1,
    657.4 / 654.2 (0); gdn_out 1024 180.5 / 184.5 (+2.2 %), 2048 359.2 / 364.4 (+1.4 %). FusedRS1 down 512 / 1024 / 2048
    +1.0 / +2.7 / +3.4 %, wo 512 / 2048 +3.0 / +5.8 % (wo 2048 434.0 -> 459.3). FusedRSD down 512 -1.2 %, 1024 +2.1 %,
    2048 +1.6 %, wo 512 +2.4 %, 2048 +5.4 % (335.7 -> 353.9). PCC unchanged everywhere.
  - With NoC0 senders in the fused programs (`res/mech_swap_t27.jsonl`): FusedAG gdn_out 2048 417.2 / 416.2 (0, but the
    swap itself costs +16 % there: §2.17.X3), FusedRS1 wo 2048 472.6 / 497.1 (+5.2 %), down 2048 +1.7 %, FusedRSD
    (XRD_NOC=0, rows) wo / down 2048 +2.3 / +2.5 %. So the RS paths' cost is not (only) the Ethernet row: open, §4 X7-1.
    Kept: D1 / D2 are hang rules; 1-6 % on the RS paths is the price until X7-1 is found. Not priced in `_ccl` (its RS
    prices carry no door or link-share term to put it in; adding a ratio is not a mechanism).
- **Guard** (`_guards.check_kernel_doors`, run by `check_program` for every data-movement kernel of every built
  program, once per file version): in a kernel that includes the fabric API, every NoC-address builder
  (`get_noc_addr_from_bank_id`, `page_noc`, `safe_get_noc_addr`, `get_noc_addr`) names its NoC as `noc_index`,
  `FAB_NOC` / `edm_to_local_chip_noc` or a helper's own `uint8_t` parameter; a literal or another name raises at build.
  Device-free check (`x7/guard_check.py`, `guard_hook_check.py`): live kernels 30 checked, 3 fabric, 0 fired; the
  pre-fix copies fire at all 13 sites (xag_wr 8, xag_rd 1, xrd_wr 4); injected literal 0 / 1 / other name fire, a
  comment does not; the device-free kargs test 7 / 7. Limit: it cannot follow a `noc_index` address into a header.
- **aa12bcf: the fused collectives do not run there at all** (pre- and post-fix alike, TTOP `~/tt-metal-mixed`: 0 / 36,
  `TypeError: get_forwarding_link_indices()`: aa12bcf's binding takes (src, dst), 27250736's (mesh, src, dst); likewise
  `setup_fabric_connection`). So the door fix is validated on 27250736 only; its source claims hold for both trees.
  The exabox aa12bcf build from a thin bundle failed (missing prerequisite objects under a depth-1 fetch). §4 X7-2.
- **rc7c (coordinator, same job): fixed, see §2.18 N13's X7 bullet** (MeshLauncher's MeshProgramDescriptor copies;
  table store reserved before the caller's tensors). New test `test_ccl_per_core_args[argtab0, mixed]` fails on rc7b's
  and rc7c's dispatch alike (PCC ~0, `res/pca_rc7*_op.txt`: the copy bug predates N13) and passes on the fix.

#### 2.17.X8 The door fix's RS cost: two mechanisms, FusedRS1 placed by `choose_workers` (X8, 2026-11-26)

Measured on TTOP qb2-120-p04t03 (holds hold-20261126T134157-e1f39f, hold-20261126T155943-bcba65), tt-metal 27250736
(GitHub, built in the sandbox), live op overlaid; sustained = X6's protocol (trace of 10, 1 s load, median of 5 x 0.2 s),
eager = one profiled warm call. Pre-fix = the live op with X7's four fabric kernels restored (A/B timing only). Scripts,
queue items, profiles and results `qwen38-mm-bw/fp_model/x8/` (`q_local/*.sh`, `res/*.jsonl`, `prof/*.csv`,
`prof_x8.py`, `prof_busy.py`, `choice.py`, `offline_place.py`); handover `fp_model/X8_HANDOVER.md`; backups `x8/base/`.
Caveat: from 14:45 to 15:59 UTC another session's one-shot run was placed on the same node as hold e1f39f; results
from that window (x8 03 rep 2, 04) are discarded, everything quoted below ran before it or in the second hold. [M]

- **Probe: per-RISC wait accounting in the FusedRS1 workers** (`x8/patch_acct.py`, staged variants only): the sender
  (xag_wr) accumulates cycles waiting for the reader's slot (FILL), for packet j - 2's writes to leave L1 (SENT) and
  for a router buffer slot (SLOT), the reader (xag_rd) its read-barrier (RD), WRITTEN (WR) and ring-full (FREE) waits;
  marks per phase. Busy time = phase window - waits. Pre-fix, every stream is RISC-loop bound: sender busy 0.185-0.21
  us per 4 KB packet, reader the same with 0.021 us of read-return wait (NoC0), SLOT / SENT waits are only the polls'
  own cost (5.5 / 3.2 us per 320 packets on every stream).
- **M1, NoC1 senders: a stream slows inside its own NoC write issue where its route to its Ethernet core shares the
  Ethernet row with other sender streams and the receiving router's writes to banks 0 / 4.** FusedRS1 wo 2048 with
  X3-X7's placement (free row 11, senders on NoC1): after X7 exactly two streams slow down, die 1's backward workers
  (4, 11) -> Ethernet x 15 and (5, 11) -> x 2: busy 0.209 -> 0.276-0.279 us per packet in phase 0 (0.22-0.23 later),
  with no change in FILL / SENT / SLOT, i.e. inside the NoC write issue (the packet's injection). Die 3 has the same
  backward routes (same harvest columns, same Ethernet x) and does not slow (0.199 -> 0.201): on die 1 the forward
  streams (1, 11) -> x 3 (13 west-bound links, through the whole row) and (3, 11) -> x 14 run over the same links, so
  link (3, 1) -> (2, 1) carries three sender streams plus the router's writes to (0, 1) / (9, 1) from the Ethernet
  cores east of it; on die 3 the forward streams take other links. Max-min still leaves that link unsaturated (~57 of
  64 B/clk at the measured rates), so the rate the stream loses is N7's open shared-link item, not a share. The slow
  pair gates every die's next phase (R gate waits +20-35 us per phase): eager span +4.7 % (409.6 -> 428.9 us max over
  dies), down 2048 the same pair (0.26 us per packet). FusedRSD with row + NoC1 senders: the same two workers (stage
  63 -> 130-169 us). This is X7's standalone-gather mechanism in the fused programs.
- **M2, NoC1 readers: the router's writes now enter the doors the readers read through.** FusedRSD rows + NoC0 senders
  (the readers on NoC1, reading P and R pairs through the NoC1 doors): read-return waits per 320-pair stage, die 0
  stage 1, 44.8 / 44.1 / 24.5 / 23.5 -> 51.4 / 50.3 / 33.1 / 36.2 us (0.107 -> 0.134 us per pair; die 1 stage 2 of the
  forward workers 33.8 -> 46.3), eager spans 280-290 -> 286-297 us. Before X7 the R writes took the NoC0 tiles' NoC1
  NIUs, which nothing else on the die used. FusedRS1's reader (2 x 2 KB pages per packet over 8 banks) sees almost
  nothing of it: 0.025 -> 0.026 us per packet on NoC1.
- **Fix (landed, `_ccl.py`): FusedRS1 places its workers with `choose_workers`** (as FusedRSD since X4), with its own
  loops (`XRS_SND_US` 0.19, `XRS_RD_US` 0.19, `XRS_RET_US` 0.021 / 0.026 us, measured above): distinct rows (the free
  column) with the senders on NoC0 where the plan leaves a free column (every 27B RS plan: 10x8 / 10x9 grids), whose
  routes run east along their own rows and down the Ethernet cores' columns (no Ethernet-row link, no M1). `Spec.swap`
  puts xag_wr on NCRISC / NoC0 and xag_rd on BRISC / NoC1 (K1 holds). `price_rs` takes the placement's packet time
  (rows + NoC0: 0.216 us; was T_PKT_US 0.227). `choose_workers` also counts a NoC1 sender route as shared where it
  meets the die's router writes into the NoC1 doors (`rx_door_links`): the X7 trigger of M1, priced at the measured
  shared-link cap T_PKT_US as before (its rate is N7's open item).
  FusedRSD's automatic choice no longer takes the free row with NoC0 senders, which stalls at wo 512 (§4 X8-4).
  - Eager wo 2048 with rows + NoC0: no die slower than 0.215 us per packet except die 3's phase 0 (0.23, pre-fix too);
    span 428.4 -> 430.1 us pre / fixed (+0.4 %); down 2048 473.0 -> 480.9 (+1.7 %).
  - Sustained (`x8/res/final.jsonl`, means of 2 reps, us), fixed kernels, X8 placement / X3-X7 placement / pre-fix
    kernels with X3-X7's placement (= X7's baseline):

    | FusedRS1 | 128 | 512 | 1024 | 2048 |
    |---|---|---|---|---|
    | wo | **50.6** / 54.7 / 53.8 | **120.8** / 126.5 / 122.1 | 227.8 / 233.5 / 221.0 | 444.0 / 453.9 / 427.4 |
    | down | **107.5** / 108.8 / 109.2 | 156.4 / 155.2 / 156.1 | 281.5 / 283.7 / 278.5 | 549.2 / 546.2 / 522.0 |

    X7's cost of FusedRS1 (pre -> fixed at the old placement here: wo +1.7 / +3.6 / +5.7 / +6.2 %, down -0.4 / -0.6 /
    +1.9 / +4.6 %) drops to wo -6.0 / -1.1 / +3.1 / +3.9 %, down -1.6 / +0.2 / +1.1 / +5.2 %. The X8 placement was
    already the faster one before X7 (x8 03 rep 1, sustained, pre-fix kernels, rows + NoC0 vs row + NoC1: wo 512 116.8
    vs 122.3, wo 2048 423.4 vs 428.0, down 1024 273.2 vs 279.4, down 2048 524.7 vs 543.4). Row + NoC0 (X3's swap, one
    row) and rows + NoC1 are 4-13 % slower than either (pre-fix, same run).
  - Not removed: the sustained residual at 1024 / 2048 (+3-5 % against the same placement before X7) is ~0-1.7 % in the
    eager single-call profiles, whose per-stream loops are unchanged; its mechanism is open (§4 X8-2).
- **No legal design removes M2 or M1 entirely:** the router writes on edm_to_local_chip_noc = NoC1 (static_assert in the
  router), so under D1 / D2 they must enter each bank through its NoC1 door; a worker core cannot have both RISCs on
  NoC0 (K1), so a NoC0 sender means a NoC1 reader (M2) and a NoC0 reader a NoC1 sender (M1 where its route shares the
  Ethernet row, which on QB2 carries the router's bank-0 / 4 writes on every west-bound link of every die's RX set);
  putting each sender in its Ethernet core's column (a vertical route) needs per-die worker cores, and on die 1 x 2 is
  a harvested column.
- **RS path choice, fixed kernels + X8 (`x8/res/final.jsonl`, sustained, means of 2 reps; decoupled / split / FusedRS1,
  measured best in bold, pick in brackets):** wo 128 55.4 / **44.6** / 50.6 [split], 512 **97.1** / 114.9 / 120.8 [dec],
  1024 **176.5** / 210.2 / 227.8 [dec], 2048 **332.2** / 399.5 / 444.0 [dec]; down 128 107.8 / **79.5** / 107.5
  [split], 512 164.6 / 179.0 / **156.4** [fused], 1024 **281.5** / 285.6 / **281.5** [fused, tie], 2048 **532.8** /
  543.5 / 549.2 [fused, +3.1 %]. 7 / 8 right (down 1024 a tie); before X7 8 / 8 (x8 02). The down 2048 miss is not a
  term X8 can price: the prices (fused 428, decoupled 464, split 510) run 17-22 % under the measurements there (X5-2's
  cold-clock 2D phase), ten times the 3 % between the paths; FusedRSD at down 2048 is fastest with row + NoC1 workers
  before X7 (510.9 vs 534.2 with the chosen rows + NoC0; X4-1 (b)), not priced either, and after it (x8 11, one rep:
  row + NoC1 514.3, rows + NoC0 526.9, rows + NoC1 538.2, row + NoC0 560.5; down 1024 283.0 / 287.8 / 297.5 / 293.0;
  wo 2048 416.8 / 330.7 / 434.4, wo 512 108.9 / 94.9 / 114.5): the measured best at down 2048 is FusedRSD on row + NoC1,
  ~6 % under the pick.
- **Constants not changed:** `XRD_RD_NOC1_US` (0.11) is the pre-fix measurement; after X7 the RSD reader's NoC1 return
  is 0.134 us per pair (M2). Raising it alone would move every FusedRSD to row + NoC1 senders (0.234 vs the shared cap
  0.227), which measured 9-19 % slower at wo 512-2048 before X7, because M1's rate on the NoC1 senders is not priced (T_PKT_US stays the
  cap); both wait on N7's shared-link rate and X4-1's door share.
- **Correctness (fixed kernels + X8):** CCL tests 38 / 38, one process per case (`x8/res/ccl_tests_x8.txt`; after the
  `exclude` rule the 19 reduce-scatter cases again 19 / 19, `ccl_tests_x8_final_rs.txt`); X6 race
  protocol: each die 200 us late (down 512 / 1024 / 2048, wo 512) and die 3 at 60 / 120 us, 0 / 36 calls bad
  (`x8/res/skew_x8.jsonl`); natural rate (fresh process each, down 1024 first, then down 128, wo 512) 0 / 60 processes
  bad, 180 calls (`x8/res/nat_x8.jsonl`). FusedRS1's reader now runs on BRISC (NoC1): X6's per-worker gates hold.

#### 2.17.X9 M1 is a held static VC; the RS prices at the call's clock; FusedAG placed by `choose_workers`; the row + NoC0 stall (X9, 2026-11-26)

Measured on TTOP qb2-120-p04t03 (hold hold-20261126T194954-472075: X8-4 probes, CCL / skew gates before) and exabox job
239340 on qb2-120-p01t01 (FusedAG placement, FusedRSD accounting, gates after), tt-metal 27250736, live op overlaid;
sustained = X6's protocol, eager = one profiled warm call. Every per-stream time below is a difference of one core's own
stamps (§4 BSM-1: core wall clocks are offset by position). Scripts, queue items and results `qwen38-mm-bw/fp_model/x9/`
(`q_local/*.sh`, `out/`, `res/`, `test_x9.py`, `m1/`, `clk/`); handover `fp_model/X9_HANDOVER.md`; backups `x9/base/`.
Two device-free studies were delegated (M1 model `x9/m1/`, clock `x9/clk/`) and checked against the X3 / X7 / X8 data
before landing. [M unless marked]

- **X8-4: the row + NoC0 FusedRSD stall (reproduced; mechanism not confirmed, hypothesis below).** p04t03, hold
  hold-20261126T194954-472075, fixed kernels, FusedRSD wo 512 forced free row + NoC0 senders (`x9/out/01-07`,
  `res/x84*.jsonl`). [M]
  - Completes in every eager run: 01 under the watcher with waypoints in every spin wait (`x9/patch_wp.py`, staged
    copy only) and per-core args (ARGTAB=0: the argument tables trip the watcher's RTA bound check, §2.4 PF note),
    02 plain (4 calls each, synced after every call; PCC 0.999962). Completes in the X8 protocol once (03: sustained
    115.8 us, = X8's pre-fix 116.2) and in 07 reps 1-2; stalls in 07 rep 3, inside the trace (step print "trace start",
    then nothing for 240 s): 1 stall in 3 fresh processes of the trace protocol, 0 in 2 eager (8 calls). A traced
    process replays ~10^4 calls in its first 2 s, so the stall is a rare per-call event (order 1e-4 .. 1e-3 per call),
    not a deterministic deadlock. The rows + NoC0 default at wo 512 / 2048 and row + NoC0 at wo 2048 / down 1024 / 2048
    ran > 10^4 traced calls each in X8 / X9 without one.
  - After the stall the chips stay wedged across `tt-smi -r` (even `-r all`) inside the same container (07 reps 4 / 5
    stalled before their first call; a device open hangs after "Starting devices in cluster completed"): a new hold and
    `tt-smi -r all` clear it (as X8 99 / 995). The watcher was not run on a stalled chip and will not be: the
    coordinator's rule since 2026-11-26 forbids reading a hung die over PCIe (watcher dumps, progress markers, tile
    reads), and forbids looping a known-hanging configuration; 07's remaining reps and the stall-hunting items were
    dropped (`x9/q_local/dropped/`).
  - Not a cross-call protocol race (from the code): within a die, program n + 1's go signal waits for every worker of
    program n (tt-metal `CQDispatchGoSignalMcastCmd.wait_count` = expected_num_workers_completed), so a die's R / P /
    counters are free when its next call starts; across dies every handoff has one source and is ordered by
    causality: worker (d, l)'s ready counter is raised only by the neighbour's (1 - d, l) sender at the start of the
    neighbour's call, which follows the neighbour's whole previous call, which needed this worker's sends of that call,
    which follow this worker's reset of the counter; arrival counters are raised only by the upstream (d, l) sender,
    after that ready; resets happen after all (NST - 1) N arrivals and the finisher's done. X7 changed no counter,
    no order and no L1 address (FAB_NOC L1 targets equal the NoC0 ones under coordinate virtualization:
    `is_using_noc_coords` false, `NOC_0_X` identity on BH).
  - What X7 did change for this case: the router's R writes (static VC `EDM_NOC_VC` = 2 + link % 2, request class 0b01)
    now end at each bank's NoC1-door tile, where with NoC0 senders the readers (BRISC, NoC1) issue their P / R reads on
    static VC 1 (class 0b00) and the matmul writes P on VC 1; before X7 those router writes ended at the NoC0-door tile,
    which no other NoC1 request reached. So since X7, with NoC1 readers, one tile of a bank takes NoC1 reads on VC 1 and
    NoC1 writes on two VC classes. That is BH-76's stated trigger ("reads and writes from one NoC on different VCs",
    §1.1 D1; regen contract D31, provisional: every DRAM unicast on static VC 1, "a violation deadlocks the controller
    or drops requests"), on one tile rather than across tiles. The free row makes it likelier: the four readers' NoC1
    read responses all return west along row 11 (the free row), so they leave each door more slowly and the door's
    response buffer stays fuller than with the readers spread over the free column (rows); X8 measured that
    placement's NoC1 read return the slowest (3-50 % slower calls).
  - **Hypothesis (X9-4, reported to the coordinator, not confirmed):** a BH-76-class controller hang at a NoC1-door
    tile that takes NoC1 reads (VC 1) and the fabric router's NoC1 writes (VC 2 / 3) together, its rate rising with
    the reads' response back-pressure. If true, every placement with NoC1 readers is exposed at some rate, including
    the chosen ones (FusedRSD rows + NoC0, FusedRS1 rows + NoC0, standalone gather NoC0 senders read on NoC1): none
    stalled in > 10^5 traced calls so far (X8 / X9 sweeps, 38 + 38 CCL cases, skew 36 + 36 calls, 60 natural
    processes). Confirming it needs hang reproductions (forbidden without the coordinator's go): e.g. the stalling case
    with the router writes moved back to the NoC0-door tile but only for R (= the pre-fix xrd_wr alone: completes if the
    hypothesis holds), or the readers' read requests on VC 2 / 3. The exclusion of free row + NoC0 from automatic
    choice stays.
- **X8-1 / N7's shared-link item: mechanism found (device-free model, no fitted constant): one static VC number per
  link, held by packets that are not moving.** (`fp_model/x9/m1/`: `flitsim.py` flit-level NoC1 simulator, `agents.py`
  RISC loops and router writers, `m1model.py` `eth_stream_times_vc`, validation `val_ethcap.py`, `t_x8c.py`, `t_x7.py`,
  raw outputs `m1/res/`.) [D; validated against M]
  - Every fabric sender writes to its router on static VC `NOC_UNICAST_WRITE_VC` = 1 (tt-metal
    `edm_fabric_worker_adapters.hpp` send_chunk_from_address / setup_stateful_send_cmd_bufs: class 0b00, buddy 1), so
    on a row-1 link the packets of every sender with the same dateline bit (`_noc.req_dateline`) carry ONE VC number.
    A packet holds its VC number on a link until its tail has crossed it (ISA NoC README "Virtual channels"); a 4 KB
    write is 66 flits and a (link, VC) input buffer holds 8 (512 B: the WH DRAMTile budget of 32 + 480 B per VC, = N10's
    16 one-flit requests at 32 B per request header), so a packet whose head waits at a merge point downstream still
    holds the VC on ~8 links behind it, and other senders' same-VC packets wait on links that carry no flit. A moving
    VC also carries at most 8 flits per 10-cycle credit round trip (0.8 flit / cycle): two or three senders on one VC
    number saturate it at 68-80 % of a link max-min calls free. The router's DRAM writes (class 0b01, `EDM_NOC_VC` 2 +
    link % 2) and the acks (0b11) interleave flit by flit and only lengthen the sender packets' stay, which the
    holding multiplies: that is why X7's doors on row 1 trigger M1. The RISC sees it inside its own write issue (the
    write command buffer clears only when the request gets its first-hop VC, MemoryMap.md NOC_CMD_CTRL), as X8 found.
  - Predicted vs measured (1.35 GHz; no other AICLK needed): X3 ethcap (p02t03 die 0) 25 configs within -4.6 .. +5.2 %
    (cycles per packet: tx2b 168.1 / 170.5, tx3 181.0 / 186.6, tx4 304.2 / 289.2, tx4 DRAM-scatter loop 322.7 / 312.4,
    NoC0 swap 168.2-168.4 / 165.8-166.6; N7's max-min hook was -10 % / -33 % at tx3 / tx4). X8 M1 (p04t03, FusedRS1 wo
    2048 phase 0, us per packet): die 1 backward pair 0.280 / 0.289 predicted vs 0.276 / 0.279 measured after X7, 0.221 /
    0.231 vs 0.209 before; die 1 forward pair and dies 0 / 2 / 3 unchanged, as measured. X7 standalone gather:
    0.255-0.260 vs 0.241-0.245 measured after the door fix on the dies whose geometry is known (p01t01's per-die harvest
    is not recorded: die 1 not predictable).
  - Alternatives the data reject: 16-flit buffers (tx3 / tx4 -10 / -9 %, tx4 DRAM loop -19 %, and no M1 at all),
    release at the tail's downstream arrival, oldest-first arbitration (tx3 -7 %, f01b0 -10 %), 5-cycle hops (tx3
    -10 %). Port round robin and (port, VC) round robin fit equally (within 2 %).
  - Assumption and tension: BH's per-VC buffer size is undocumented (SRC_AUDIT W-7); 512 B is the one value both the
    WH doc and N10's measurement give. NOC-22's posted multicast at 61 B/clk on one VC (0.95 flit / cycle) is above the
    0.8 cap; the fitted streams never need more than 0.41, so they do not test it. Probes (not run, X9-1): one static-VC
    sender, posted 16 KB writes over >= 3 idle hops (8 flits predicts <= 51 B/clk, 16 flits ~61); X3 tx4 with the
    senders on VCs [1, 0, 3, 1] (predicted 204 vs 301 cycles per packet).
  - **A fix the mechanism offers (not built):** M1 needs the senders that share a row-1 link on one VC number; senders
    on different static VCs (class 0b00 buddy 0 / 1, class 0b01) do not hold each other. The writes go to the router's
    L1, not DRAM, so D31's VC 1 rule does not bind. Moving die 1's backward (4, 11) sender to VC 0 removes M1 in the
    model (0.186 us, `m1/res/vcsplit.txt`). tt-metal's worker adapter pins VC 1 in private members
    (`compute_dest_buffer_slot_noc_addr`, `post_send_payload_increment_pointers`), so it needs an adapter-level send
    path of our own; until then the choice avoids shared NoC1 routes (rows + NoC0).
  - **Not landed in the live chooser:** `eth_stream_times_vc` runs the simulator (3.4 s per die steady, ~6.5 s per
    320-packet phase; choose_workers' 4 candidates x 4 dies ~1 min uncached), too slow for a plan-time call.
    `choose_workers` keeps T_PKT_US (0.227) as the shared-NoC1 cap: it under-prices M1 (0.28) but ranks the same
    (every candidate the cap touches already loses to rows + NoC0 where that exists, and ties among the shared ones
    are unaffected). A closed form for the plan-time path is §4 X9-1.
- **X8-2 / X5-2: which clock the RS prices assumed, and the fix (landed: `_ccl` price_rs / price_rsd / split_price,
  `_cost2d.estimate(f_at=)`).** (`fp_model/x9/clk/`: `terms.py`, `reprice.py` -> `reprice_out.txt`, `place_b*.py`,
  `die_pts.py`; diff `x9_clk.diff`.) [D; M = x8 final.jsonl]
  - Before: price_rs / price_rsd read `plan_2d`'s chunk terms, each the quarter-N program's own `solve_clock` fixed
    point (one phase as a program of its own: fill, tail and dispatch in the denominator, wo 1.18-1.12 / down 1.21-1.14
    GHz at S 512-2048) on the default contour (p04t03 has no `_clockcal` cache; offline prices equal the device's to
    0.01 us), and every worker constant (XRD_*, XRS_*, T_PKT_US, T_LOC_US, T0_US) as microseconds at any clock. Those
    constants are RISC loops, NoC link shares and door turns timed in eager profiles converted at 1350 MHz: cycles.
    F_MIN applied but never binding.
  - Now: the call's AICLK is the contour clock at the activity of the call's matmul (its 4 phases' busy core-cycle
    equivalents + the RS traffic's DRAM / NoC bytes, over the matmul's own span: `CLK_WINDOW = "matmul"`; the whole-call
    window, counting gate waits and worker tails as zero power, under-prices FusedRS1 5-14 % and the split 10-17 %:
    refuted); at f the worker loops take us x 1.35 / f (`F_LOOP_GHZ`), the DRAM terms are the GDDR page rate with the
    writes no faster than their 8 NoC1 doors' AICLK pace (`_dram_us`, N14's 45.8 cycles per 2 KB page per door), the 2D
    steady part is `_cost2d.estimate(f_at=f)`. FusedRS1 also pays its residual's R read (every matmul core reads its R
    share at once when the gate opens, at the DRAM rate: eager down 2048 die 0, gate 181.1 -> phase end 198.7 us = 12.0
    R read + 5.2 last K block). price_rsd prices every choose_workers candidate as a whole call and keeps the cheapest,
    equal calls falling back to the worker loop's price (choose_workers' rule): picks unchanged on every 27B shape
    (`x9/rsd_picks.py`).
  - Priced old / new / measured (us, sustained p04t03; FusedRS1 | FusedRSD | split): wo 512 98.4 / 121.3 / 120.8 | 83.9
    / 89.2 / 97.1 | 113.2 / 113.2 / 114.9; wo 1024 180.5 / 226.5 / 227.8 | 146.2 / 176.5 / 176.5 | 204.3 / 210.2; wo
    2048 344.9 / 435.8 / 444.0 | 281.1 / 350.0 / 332.2 | 389.6 / 399.5; down 512 127.9 / 138.7 / 156.4 | 139.2 / 145.2 /
    164.6 | 160.3 / 179.0; down 1024 218.5 / 246.3 / 281.5 | 237.7 / 251.6 / 281.5 | 278.7 / 285.6; down 2048 428.2 /
    473.0 / 549.2 | 464.3 / 489.3 / 532.8 | 510.4 / 543.5. wo now within -1.8 .. +5.4 %; down still 8-14 % under. The
    split keeps its matmul at its own program's clock (the loop-average window drops it 10-17 % under: refuted).
  - choose_rs picks are unchanged (7 / 8 measured best, down 1024 a tie); down 2048 still picks FusedRS1 (473 vs 489 vs
    511), so X5-2 / X8-2's 3.1 % miss there stays. What is left at down is structure, not clock: even the p01t01 contour gives 1.05-1.09 GHz there, while the
    prices would need 0.97 (FusedRS1) / 1.01 (FusedRSD); in the eager down 2048 profile (x8 rows + NoC0) the phase-2
    R gate opens 28 us after the model and the chain's transfers run 0.24-0.30 us per packet against the 0.216 priced,
    dies 1 and 3 waiting 57-62 us at RS_GATE[2] (§4 X8-2).
  - Final op on the device (exabox 239340, p01t01, `x9/res/final_rsp.jsonl`, priced path, sustained): the device's
    prices equal the offline ones (wo 512 decoupled 89.16, down 2048 FusedRS1 473.0); measured wo 512 98.6, wo 2048
    348.9 (decoupled; priced 350.0), down 512 / 1024 / 2048 158.2 / 285.0 / 562.2 (FusedRS1; priced 138.7 / 246.3 /
    473.0): p01t01 is the slow die set (its CLK contour below the default one the prices used, §2.10): wo within -9 .. +0.3 %,
    down 12-16 % under, the same shape of residual.
  - The p04t03 mesh contour was never measured: in-situ points of its die 0 (N14, `n14/out/ab*`) sit 2.5-5 % under the
    default contour at G 68-75; the split, which has no RS-structure uncertainty, matches p01t01's contour within 1.5 %
    at S >= 1024 (§4 X9-2).
- **X4-1 (b): the door term (priced; silent at down with the live constants).** Readers on NoC1 (senders on NoC0)
  share the 8 NoC1 doors with the matmul's partial writes; a door takes its inputs in turn (W9 BANK_PORT_RR) and the
  return-bound readers keep DEPTH requests queued per door (X5), so while stage k - 1's reads overlap phase k's write
  burst each written page waits one read page at the channel rate: Delta_k = (part / DRAM rate) x overlap / t_wr (12.0
  us at S = 2048, 6.0 at 1024 with full overlap; 0 for NoC0 readers). Predicted rows + NoC0 minus row + NoC1 at down
  2048 / 1024: 12.0 / 6.0 us vs measured 12.6 / 4.8 (x8 11) when the readers' NoC1 pair time carries down's measured
  return (0.10 + 0.16 us: X4's 51-53 us of read-return waits per 320 pairs, pre-X7); with the live `XRD_RD_NOC1_US` =
  0.11 (a wo value) the down stages end before the next write burst, the term is 0, and every down placement prices
  equal (ties: the worker loop decides, rows + NoC0 as before). At wo the term is live (3-12 us) and rows + NoC0 still
  wins, as measured. The per-op return is X4-1 (a)'s door share (§4).
- **X8-3: FusedAG placed by `choose_workers` (landed: `_ccl.FusedAG.__init__` / `build`, `price_ag`, `XAG_SND_US`
  0.161 / `XAG_RD_US` 0.21 / `XAG_RET_US`).** The gather workers take the RS rule with the gather's own loops (sender:
  2-chunk DRAM scatter, X3 ethcap pmode 168; reader: 0.21 us per packet on either NoC, X7's standalone gather
  207.5 / 208.1 us both ways); `Spec.swap` for NoC0 senders; `price_ag` prices the fused gather at that placement's
  packet time. Picks (`x9/ag_plans.py`): gdn_out 128-2048 (10 x 4 / 10 x 8 plans: a free column) and gdn_in 128 (11 x 4)
  -> distinct rows + NoC0; gdn_in 512-2048 (11 x 8: no free column) -> free row + NoC1 as before (both row candidates
  shared, tie-break). Measured (exabox 239340, p01t01, sustained, 2 reps, `x9/res/ag.jsonl`; chosen / X3-X7's row +
  NoC1 forced / rows + NoC0 forced, us): gdn_out 512 97.1 / 95.9 / 97.0, 1024 187.7 / 185.7 / 184.1, 2048 367.0 / 364.4 /
  364.4; gdn_in 128 88.4 / 88.4 / 88.6, 1024 331.6 / 331.9 / 331.0 (row + NoC1 every way), 2048 663.6 / 660.8 / 663.3.
  PCC 0.999964-0.999966 everywhere. So on p01t01 the placement is within -1 .. +1.2 % (gdn_out 512 +1.1 % slower on
  rows, 1024 0.9 % faster): this die set has no M1 on the gather's row-1 routes (X7's +1.4-2.2 % gdn_out cost of the
  door fix was measured here too and is now within run noise). Kept: it removes the M1 exposure where a die's geometry
  has it (p04t03 die 1, §2.17.X8) at no measured cost beyond 1.2 %.
  - `price_ag` also prices the gather's loops as cycles at the matmul's own clock (as the RS workers', below): fused
    gdn_out 512 / 1024 / 2048 70.8 / 135.8 / 267.3 -> 91.3 / 179.6 / 351.7 us against 97.1 / 187.7 / 367.0 measured
    (-6 / -4 / -4 %, was -27 %); gdn_in 1024 / 2048 stay 275 / 541 against 332 / 664 (matmul-bound: the full-grid 2D
    price, X5-2's open part). choose_ag picks fused everywhere either way.
- **X4-1 (b) measured: the NoC1 readers' return depends on the reader's ROW, not only on the door** (exabox 239340, eager
  per-RISC accounting, `x9/res/rsdacct_*.txt`, FusedRSD 2048, die 0 / 1; waits per 320-pair stage): down rows + NoC0, the
  readers (BRISC, NoC1) in matmul rows 8 / 9 (logical 6 / 7 of the 10 x 8 grid) wait 55-56 us of read return in stage 1
  and 45-48 in stage 2 (0.17 us per pair beyond the 0.10 issue), those in free rows 10 / 11 16-17 / 14-15; row + NoC1
  (readers on NoC0, all in row 11) 6-10. wo rows + NoC0 43-46 (rows 8 / 9) vs 27 (rows 10 / 11). A response to a reader
  in a matmul row turns west along that row, where the matmul's own NoC1 traffic runs; X5's door share and X9's door
  term (above) price the door, not the row. The same profiles show M1 on the NoC1 senders of row + NoC1 on p01t01 too:
  wo dies 1 / 3 worker (4, 11) stage 0 153.0 / 144.5 us with 63.6 / 62.6 of cb waits (0.28 us per packet busy), stage
  1 107-115; down dies 1 / 3 workers (3, 11) / (4, 11) stage 2 81-89 us with 4-9 of cb waits (0.24-0.27 per packet),
  where down's matmul-paced stages hide most of it.
- **Correctness (gates):** CCL tests 38 / 38 before (p04t03, the live op = X8's final, `x9/res/ccl_tests_before.txt`) and
  38 / 38 after (p01t01, the X9 op, `ccl_tests_after.txt`), one process per case; X6 race protocol, each die 200 us late
  (down 512 / 1024 / 2048, wo 512) and die 3 at 60 / 120 us: 0 / 36 calls bad before and after (`skew_before.jsonl`,
  `skew_after.jsonl`); natural rate after (fresh process each, down 1024 first, then down 128, wo 512): 0 / 60
  processes bad, 180 calls (`nat_after.jsonl`; before = X8's 0 / 60 on the same code). Kernels unchanged; FusedAG's
  gather workers now run swapped (NoC0 senders) at gdn_out: covered by the CCL fused / gate-stress cases (PCC
  0.999964-0.999966).

### 2.18 Data movement priced from mechanisms: `_noc.py` (N1, 2026-11-24)

- **Decision.** Every data-movement term is priced from `_noc.py`'s mechanisms, each with its source (`_noc.REG`). The device-free validation is `qwen38-mm-bw/fp_model/test_noc_model.py` (62 cases; 0 fail, 16 open, each open case names its mechanism). The constants register, with the COMP -> mechanism map, is `fp_model/CONSTANTS_REGISTER.md`. State and next steps: `fp_model/N1_HANDOVER.md`. [M]
- **Issue cost per request = the compiled loop.** One CMD_CTRL poll (a NoC-register load of >= 7 cycles, consumed at once: ~6 stall) plus 5 register writes; floor 32. Measured: astream 34.2 / 32, in0 34, tt 36. The older "65-73 per page" came from the probe loops (`dm_read`, `w4_q`), which do 2 hardware divides by a runtime bank count. The ring sender's page zone = 34.2 p + 34 rows + 34 zone overhead. [M; N1 disassembly fp_model/n1/isa_loops]
- **Latency.** Issue 32 + 2 x (5 + 5) + 9 per hop over both rings + T_SVC (L1 40, DRAM +132) + flits; s10.6 within 1.3 %. [M]
- **Multicast.** flits + 11 gap + (2 + 16.06 H) when reserving, + 0.9 D when non-posted. H = hops to the start corner + span, less one per dimension when the sender sits inside its own rectangle: the tree closes on the sender's router, which the packet already holds. Measured wrong corner 1x2 / 2x1 / 2x2 / 4x4 / 7x10 = 11 / 16 / 27 / 27 / 27 hops, priced within 1 %. [M; N1 probe P6, fp_model/results/n1/run2_p01t01]
- **A DRAM door streams one response at a time (K_RESP = 1).** Reader B on a free path is dragged to the pace of reader A behind a loaded link. [M; P3] With many readers per channel, hardware still keeps 0.8-0.9 of the channel busy where K_RESP = 1 alone gives 0.65-0.85; that mechanism is open (§4 candidate: router buffering lets the door run ahead of a bottleneck).
- **2D in0 landing (replaces MC_RESP_Q 32 / MC_RESP_PG 52).** The sender's NoC1 responses from the west doors run north, then west round its row: the same links as its wrong-corner row multicast. Each page landing during the data phase costs its 33 flits, with no threshold. `_noc.Sim` gives 29.9 per page against the W8 median of 30. `_cost2d` takes MC_RESP_Q = 0, MC_RESP_PG = 33 and the multicast / issue terms from `_noc` (`AMM_2D_NOC`, default 1; 0 restores the constants).
  - w11 checks: same-session pairs 2 / 133 unchanged. DRAM bias 1.017 -> 1.014. PFCAP worst gain error 19.6 -> 14.1 pts (median 0.5 -> 0.7).
  - Sustained spans: k16k p32 -4.4 -> -0.9 %, mtp_fc p0 / p32 -1.9 / +0.4 -> -0.4 / +2.1 %.
  - Regressions: k16k PFCAP 32 gain priced +3.1 % (measured 0). The cause is the model's in-flight count (uniform landing at the column-cap rate); W11 item 4's per-bank FIFO landing fixes the count.
  - The cross-mode ab_check could not run: its reference packages (scratchpad amm-old / amm-newpick / amm-rc2 / amm-rc3) were wiped. [M; fp_model/n1/checks_on.txt vs checks_off.txt]
- **Receiver-side landing is real and not a link term.** A linked 64 KB chunk multicast on NoC1 to 54 cores takes 1511 cycles alone, also 1511 with 32 NoC0 weight readers outside the band or at the anchors, but 1712 (+13 %) with the readers inside the band. The two NoCs share no link, so the slowdown is in the receivers. This is what MC_RECV_SLOW 1.2 lumps. [M; P5] It is the candidate for K1's resident-weight loss (§2.3) and for the BANDS swap / compact misprices. Mechanism (L1 write path shared by both NoCs' landings) open.
- **Router arbitration.** Round robin between input ports and per-flow max-min give the same result within 3 % on every recorded case. Only the DRAM door's request arbitration (W9) separates them, and there input-port round robin holds. Links use max-min (fast). [M]
- **Rejected:** the fitted factors MC_RESP_Q / MC_RESP_PG 52. W8 found no threshold, and the mechanism is the page's flits.
- **(N2) One response streams at a time per DRAM door, not per channel (`_noc.DOOR_KRESP`).** A bank's NoC0 tile and its NoC1 tile are separate NIUs that share the GDDR channel's rate. Evidence: a whole-program reproduction of k16k M=1024 8x8 in `_noc.Sim` (`fp_model/n2/sim2d.py`). With one response per channel, a slow NoC1 in0 response blocks that bank's NoC0 in1 reads: +3000 cycles per in1 block against +370..550 measured (W8). Per door: 3650-4280 against 4182-4361. [M; N2]
- **(N2) 2D in0 landing: the barrier waits for the slowest door while later pages keep landing.** Located by the Sim, NOT priced yet.
  - Mechanism: per-bank FIFO; the straggler doors are banks 1 / 5, NoC1 tiles at y = 10, whose column link also carries door y = 1's wrap traffic.
  - Sim with 4 responses per door reproduces W8's in-flight counts at the multicast start: PFCAP 0 / 24 / 32 / 40 / 48 give 36 / 2 / 5 / 16 / 29, measured 35 / 7 / 5 / 6 / 19.
  - Why it is not landed: pricing the straggler lag in `_cost2d.seg0` fixes the count, but the k16k PFCAP gain gets worse (+3.1 -> +4.2..+7 %). Behind that is the in0 duty model: the model lands pages at tpg0 80-100 cycles, against 45-49 in situ.
  - Cause of that: `1 + (n-1) rho` is a Jensen underestimate of an active sender's column share. It needs the column-cap mechanism (§4 G1, P2).
  - Trial code: `fp_model/n2/_cost2d_bankq_trial.py`. [M; N2_HANDOVER]
- **(N2) F1 pricing hooks (landed in the cost models; the callers still have to adopt them):**
  - `_cost_bands.xchg_cycles` / `chain_price`: the chained-program (fused MLP) exchange from `_noc` terms, about 1.3 us.
  - `_cost2d.subblock_pass_cycles` / `remainder_gain` / `remainder_vs_divisor`: a remainder subblock pays 13-37 % of block compute where pcn is prime (today's divisor is then 1x1), 0 at pcn 6.
    Since 2026-11-25 the remainder candidates are on by default (`AMM_2D_REM=1`; exabox job 233620, F3's A/B -6..-19 %;
    §2.12 F2 entry), so these prices are live in `candidates`; `_ccl`'s residual-adding programs opt out (`rem=False`).
  - `_cost_bands` `w.half32`: a th = 16 view of 32-row tiles writes two packets per output tile (rows 0-15, then a 1 KB MEM_ZEROS write). `_bands`' plan cache must key on it.
- **(N2) 1D weight request priced as 2D's** (`AMM_1D_NOC`, default 1): `C_REQ1_ALONE` + u0 x S0 / 2 replaces C_REQ_IN1 66 (§4 G16). w8_1d is unchanged at a median of 1.017 over 40 points: the request cost never binds there.
- **(N2) BANDS weight block first response from mechanisms** (`_cost_bands.Consts.WLAT_NOC`, default on; False restores L_DRAM_US 1.3).
  - The first response is `_noc.lat_read` of the block's first piece: reader -> its bank's door on noc_w, DRAM service, flits.
  - Plus the door wait behind the bank's other readers: (k - 1) pieces at the channel rate x the bank's busy fraction, taken from the previous clock iteration.
  - L_DRAM_US 1.3 (DRM-13) was a saturated-stream figure. Paid by every ring refill, it made weight rings with D = 6-8 too slow (ff1_70b_tp8 M=256 L1 P2 D8 priced 134 vs 115.9 measured; now 124.9).
  - ab_check (AMM_ACT_CORNER=far, together with the next item): 55 -> 50 wrong pairs, 19 slow picks unchanged.
  - rc3h_s5 vs rc5h: 13 -> 14 wrong (the added one is gdn_out M=64 L1 c3 vs c2, the open cs2 / cs3 family), slow picks 17 -> 16.
  - w9_fit: ff2_8b P2 95.3 -> 91.5 (measured 90.1), ff2_8b ks2 104.6 -> 103.4 (100.4), attn_70b ks2 54.0 -> 53.4 (57.4), router P4 18.0 -> 17.3 (18.8).
  - The BANDS lower bound uses a 0-hop lone read instead of L_DRAM_US. This removes 158 / 928 bound violations the old pair had (`fp_model/n2/lb_bands.py`: now 0). [M; N2]
- **(N2) BANDS weight channel rate from the real response routes** (`Consts.CH_NOC`, default on).
  - Every weight reader is a flow from its bank's door (noc_w) to its core on the dimension-order route, through 64 B/clk links; each bank's flows share its channel. `_noc.maxmin` over all flows; a bank's rate is the sum of its readers' shares.
  - This replaces the placement-blind caps CH_BLIND_B / CH_BLIND_NOC1_B (COMP, MEAS_dm s2 medians), which held NoC1 (swap) weight readers outside their door row to 22 B/clk per channel.
  - ab_check: 50 -> 44 wrong pairs, slow picks 19 -> 11. rc3h_s5 vs rc5h: 14 / 16, unchanged. w11 checks: unchanged.
  - P2's L1 decode swap points: router M=1 swap 8.88 -> 10.22 (measured 10.33), shared_fused ks2 swap 9.91 -> 8.01 (measured 7.09; still ranked behind noswap 7.44, measured 7.60). [M; N2]
- **(N2) K-split partials at the loaded factor only while some weight reader still streams** (`XCH_LOAD_T`, default on). Otherwise they cost the idle MEAS_dm s9C cost (205 + 33 / 2 KB + semaphore). XCH_WORST is s9C's 32-reader load. [M; N2]
- **(N2) Open, BANDS, from these checks:**
  - cs3 vs cs2 at M = 64: measured c3 3-9 % faster on ff2_70b / gdn_out / lm_head / lmh_odd, priced 1-2.5 % slower. The model's per-request channel efficiency charges c3's 1 KB pieces; the hardware does better with more, smaller readers per bank.
  - Resident weight next to a ring activation (ff2_8b M=128 P2: +4.4 % measured, priced -4 %).
  - Decode compact over-priced (tiny M <= 32: 5.8 vs 7.1).
- **(N2) Receiver-side landing, scaffold only** (`_cost_bands.Consts.RECV_LAND`, 0 = off, so MC_RECV_SLOW still applies).
  - The multicast's data rate is set by its busiest receiver: min(64, RECV_LAND - that receiver's other-NoC landing B/clk).
  - The landing rate is the member's weight block over its landing interval at that time.
  - The value of RECV_LAND waits for probe P5b (`stream/probes/fp/n2/n2_lab.py`). P5 alone (+13 % at 11.8 B/clk) suggests ~66 if the form is linear; NOC-24's 118 B/clk into one core from two multicasts contradicts it.
  - **(N3) P5b refutes both forms: keep RECV_LAND off.** Job 233008 (qb2-120-p01t01, `fp_model/results/n2/n2.jsonl`). The loads end before the multicast, so read the time while they land (`fp_model/n3/p5b_an2.py`).
    - DRAM read responses landing in the receivers: 11.8 B/clk per receiver (32 readers) slows the multicast 1.14x. 47 B/clk (8 readers) slows it 2.06x, to 21.1 B/clk: the rate P2 measured in situ for wide decode multicasts (§2.7).
    - Posted NoC0 writes landing at 61 B/clk into 8 receivers or 1: 1.00x (91 % overlap). Band cores writing out: 1.00x.
    - So it is not an L1 landing cap. It is specific to read responses, or to the reading core. Probe P5c (job 233169) separates the two: 16 KB read responses from L1 banks, and dram8 at depth 1. MC_RECV_SLOW stays until then. [M; N3]
- **(N3) DRAM activation pages priced from mechanisms** (`_cost_bands.Consts.PAGE_NOC`, default on; DRAM input only).
  - Issue: astream_out's compiled loop (C_PG_ISSUE + C_ROW_ISSUE).
  - Landing per page: the larger of (a) the page's flits at the sender's port and (b) the slowest bank's time per page / 8, since the 8 banks serve in parallel.
  - A bank's time per page is the page plus, when the sender's door is the weight readers' door, one response of every other reader; on the other NoC's door, the page again while the weight door streams.
  - First page: `_noc.lat_read` plus the same wait, or half a weight piece on the other door.
  - This replaces C_PAGE_DRAM 78.5 / C_PAGE_DRAM_8 88 / L_PAGE_DRAM_US. They came from dm_read (MEAS_dm s4), whose issue loop is 70 cycles per page (2 runtime divides).
  - **Probe P7** (job 233008, kernel `stream/probes/fp/n2/n3_pages.cpp` = astream_out's DRAM page loop, 8-64 2 KB pages under one trid; `fp_model/n3/p7_pred.py`):
    - Issue 35.4 cycles per page.
    - On NoC1 the landing equals the issue, idle and under a 378 B/clk NoC0 weight load. Under that load the first page waits +233 (552 -> 786; half a 16 KB piece = 174 is priced, ~60 open).
    - On NoC0, the same doors as the 4 weight readers per bank: 150 cycles per page = 3.45 weight responses per page per bank.
    - W9's input alternation predicts 49 (here the page reader is alone on the column input at every door), and `_noc.Sim` does not reproduce it with K_RESP 1-4 or with an accepted FIFO of 2-5. **Open conflict with W9 (MEAS_dm s17.3):** the shares of 16 KB readers follow input alternation, but a 2 KB page reader waits behind every reader.
  - **Fixes N2's "th32 decode compute tail" (tiny M=1 th32 7.12 vs 5.83):** that was this page rate, not compute. The 64 KB activation landed together with the weights, so all four compute blocks ran after it. Now 5.94 (th8 5.74, measured 5.72). MEAS_dm s10.10 already saw it: in situ the ring sender's read barrier is 0.04 us per chunk.
  - Checks (`fp_model/n3/ab/*_pg2*`):
    - ab_check (far corner): 44 -> 44 wrong pairs, slow picks 11 -> 8.
    - rc3h_s5 vs rc5h: 14 -> 13 wrong, slow picks 16 -> 14.
    - BANDS bound violations 0. w11 2D checks and planner time unchanged.
    - Fixed: tiny DRAM, ff2_8b M=128, k16k M=64, k512 M=128.
    - Newly wrong, other terms that the slow page rate had been offsetting: bf16_hifi2 M=256 P2 (multi-band P2 under-priced, §4 G10); mtp_fc M <= 32 DRAM swap (NoC1 weight stream over-priced); router M=128 P2 14.2 vs 17.3 (forwarding readers, G4).
  - L1 input keeps C_PAGE_L1* (open: P2 measured 59-118 cycles per L1 page in situ, §2.7; probe P8, job 233169).
  - Rejected: the L1 branch at the flits rate (33 per page). It under-priced F1's th16 L1 points by 10-14 %. [M; N3]
- **(N3) Open from the same job (fp_model/N3_HANDOVER.md):**
  - P3b: the drag on B is +4344 cycles with the bottleneck 1 hop from the door and +2742 at 4-6 hops. This supports door run-ahead (not priced).
  - P1b: 8 row-0 readers of 2 KB at depth 8. One bank each: 22.4 B/clk. Four banks each: 18.2. `_noc.Sim` gives 31.0 / 28.3, and the round trip is 731 / 900 cycles against Sim's ~530.
    - Candidate: GDDR row-buffer conflicts when address streams interleave in a channel, which would also cover wdist's +53 cycles per request.
    - P1c (job 233169) tests it: the same rotation with every reader on the same addresses.
- **(N3) Job 233169** (qb2-120-p01t01, `fp_model/results/n3/n2.jsonl`; P7 repeated within 1 %):
  - **P5c: the receiver slowdown comes from read responses, not from DRAM.**
    - 8 band readers pulling 16 KB from L1 banks (31.7 B/clk each): the multicast is 2.06x slower (21.1 B/clk). DRAM at 47 B/clk: 2.13x. dram8 at depth 1 (20.9 B/clk): 1.17x. Posted writes at 61 B/clk: 1.00x.
    - While both stream, the read returns and the incoming multicast roughly halve one ~64 B/clk port (l1rd8: 31.7 + 21.1). Posted writes arriving on the other NoC do not compete.
    - Candidate form: the multicast's data phase stretched by the fraction of time a read response is streaming into its busiest receiver.
      - This fits dram32 (predicted 1766 cycles vs 1727 measured).
      - It is off on dram8d1 (1960 vs 1762) and on dram8 (2534 vs 3220).
      - Not priced yet; MC_RECV_SLOW still applies.
  - **P1c rejects row-buffer conflicts.** Four banks with every reader on the same addresses: 18.2 B/clk, the same as four banks on separate addresses.
    - P1b's "one" bank case is most likely w5_rd's issue loop: 91 cycles per request, which includes a runtime `i % nbk` / `i / nbk`. Four banks would then add divide latency. This is the probe-loop artifact N1 found in dm_read.
    - So P1b does not measure the channel; wdist's ~50 cycles per request stays open.
    - P7 (the op's own loop over 8 banks) shows no per-request channel cost at 35 cycles per request.
  - **P8, L1-interleaved pages (n3_pages.cpp L1 mode):**
    - One reader lands at 33.3 cycles per page idle (= the 2 KB flits) and 36.2 on the weight NoC under 32 DRAM readers.
    - 4 / 8 readers walking the same sequence: 51.7 / 52.8 per page for the slowest reader.
    - **Rotated starts (reader i at bank 7i) are slower:** 54.8 / 57.2 (+6 / +8 %). For astream_out-style readers, which issue a whole chunk at once, the coordinator's convoy gives no gain. The pull-relay convoy (§3) is a depth-limited reader; rotation is not worth building for astream_out / l1s_astream.
    - P2's 59-118 cycles per page in situ is therefore not the lone reader's rate. Candidates: several readers (52 per page here) and the L1 banks also being multicast receivers. [M; N3]
- **(N4) Probes P5d / P9 / P9b / P10** (`stream/probes/fp/n4/n4_lab.py`; exabox job 233299 on qb2-120-p01t01, fw 19.6, and TTOP qb2-120-p02t03, fw 19.9; `fp_model/results/n4/`, notes `fp_model/n4/NOTES.md`). Kernels record per-chunk / per-response timelines, so the load rate inside the multicast window is known.
  - **Correction: the receiver slowdown is ~1.47x, not 2.06-2.13x.** P5b dram8's raw whole-run time is 2228 cycles per chunk (1.48x). `n3/p5b_an2.py` assumed the multicast ran at the base rate once the *first* reader ended, but two readers at 31.8 B/clk kept loading. P5d (load over the whole multicast) gives a steady 2200 per chunk.
  - p01t01: 1.45-1.47x at depth 2 / 4 / 8 and at any response rate from 31.8 to 47 B/clk, from DRAM or L1; depth 1 1.16x.
  - **Not** the landing address (one 16 KB slot or 384 KB away: same). **Not** writes: posted or non-posted 128 KB writes into the same receivers give 1.00x. **Not** the receivers' own requests: 64 B reads give 1.00x. **Not** a single loaded receiver: one reader at 47 B/clk gives 1.00x. L1-sourced responses slow it as much whether they land in the band (sources outside) or leave it (sources in the band, readers outside): 1.51 / 1.49x.
  - **The trigger tracks NoC0 link sharing among the response flows, not the box.** On p01t01 the bank-4 and bank-6 readers (11,4) / (11,5) share NoC0 column-11 links into the band (max-min 32 / 32, measured 31.8 / 31.8): 1.47x. On p02t03's harvest the same rule puts them at (14,5) / (10,5); nothing is shared, every reader runs at 47.4, and the multicast is not slowed (1.00x). The L1-source cases share links on both boxes and slow on both: 1.45-1.48x.
  - The DRAM door is not the reason either: p02t05 (fw 19.13) slowed more (P5 inside 1.35x) than p01t01 (19.6, 1.13x).
  - **P5e / receiver count (exabox 233320, p01t01): the trigger is read-response flows contending for a NoC0 link.**
    - Posted-write pairs whose flows share and saturate NoC0 column links (31 B/clk each) inside the band, outside it, or landing in it: all 1.00x.
    - Any 1, 2 or 4 DRAM readers that share nothing, and every single reader: 1.00x. dr8, which includes the column-11 pair: 1.48x.
    - L1 sources: 1 or 2 readers 1.00x; 4 readers, one squeezed to 19.7 B/clk by a shared link: 1.20x; 8 readers: 1.46x.
    - Hypothesis under test (P5f, exabox 233443 / TTOP n4p3): the non-posted multicast's acks share the response class. The same multicast, posted. MC_RECV_SLOW stays.
  - **P9: wdist's read loop is not the gap.** Alone (8 strips x 8 rows x 1088 B, one barrier): 47 cycles per request. Under 8-88 NoC0 activation page readers or 32 16 KB readers, on NoC0 or NoC1: 48-52. That equals `_noc.Sim` (47-52).
  - **P9b:** wdist's sender loop as built (RA = 1, its linked block multicast to 69 cores): 56.7 per request idle, 58.1 under 88 page readers; 33.2 without the multicast (issue-bound). The in-situ 95-120 (MEAS_dm s10.17) therefore comes from in-situ interactions the probe lacks: two senders, busy receivers, compute. G14 stays open on that.
  - **P10: one DRAM door, a 2 KB page reader P against 16 KB readers W** (bank 5, door (9,3); batches of 4 / 8 / 16 / 32 pages split the first-page wait from the slope; the same on both boxes):
    - P alone on its router input, W on the other input:
      - with 1 W the slope is 0.99 W responses per page: W9's 1:1 alternation;
      - with 2, 3, 4, 6 or 8 W the slope is 2.97-2.99, i.e. 1:3, independent of the count;
      - the first page waits ~4.7 W responses in every case (an accepted queue of ~5).
    - P on the same input as W: 1.07-1.56 per page, by position.
    - P7's 3.45 per page per bank is this 1:3 plus the first-page wait spread over 8 pages per bank.
    - W9's lone 16 KB reader got 1:1 against 7 readers. **Not a transaction-id effect:** pages under rotating ids (`p10_*_st`) measure the same (2.98-2.99 / page against >= 2 W, 0.97 against 1 W). Mechanism of the 1:3 open.
    - BANDS never puts the page reader on the weight door (noc_a != noc_w), so this changes no BANDS price; it is the `_noc.Sim` door rule. [M; N4]
- **(N4) ROWS page reads from mechanisms** (`_cost_bands.Consts.ROWS_NOC`, default on).
  - Issue: ROWS' activation reader is astream_out, so its compiled loop is used, as in BANDS: C_PG_ISSUE_DRAM 34.2 (L1 32) per page + C_ROW_ISSUE 34 per row and K block. This replaces C_PAGE_DRAM 78.5 / C_PAGE_L1 77, which came from dm_read's 70-cycle divide loop.
  - First page: `_noc.lat_read` from each core to its 8 doors (NoC1 doors for the top rows) or L1 sources, averaged. wdist's first strip row: `_noc.lat_read` from the sender to the NoC1 doors. These replace L_PAGE_DRAM_US / L_L1_US.
  - qsa_kv M=4096 moves < 0.2 % (the aggregate caps bind). ab_check 44 / 8, rc5 13 / 14, bounds 0, w11 unchanged. [M; N4]
- **(N5) Fused-MLP exchange and sender-only rectangles, from F3's zones** (exabox 233310, p01t01; `fp_model/f3/xchg.py`).
  - `_cost_bands.xchg_cycles(spread=True)`: phase A's writers finish their last hidden tiles at different times, so the
    sender waits for one atomic increment at its word (one ATOM_TGT), not nw serialized ones. Last hidden write -> phase
    B's H_WAIT end measured 0.264-0.287 us for 5 / 16 / 32 / 64 writers; priced 0.297 us (the nw x 10.3 form gave
    0.33-0.78 us). `spread=False` keeps nw simultaneous arrivals.
  - `chunk_bytes` must be phase B's first chunk (Ga x m_r x kb activation tiles: 27v 16 KB, fn 10 KB, small 32 KB).
    Priced first-chunk read 0.38 / 0.30 / 0.57 us against H_WAIT -> first A_RDBAR 1.16 / 0.82 / 1.09 us: 0.5-0.8 us
    open (candidates: the hidden pages' source tiles are receiving phase B's weight streams; first page under load, G19).
    **Resolved (F3 / N5):** the zones put the gap in the ISSUE: H_WAIT end -> A_RDBAR start 0.61-1.13 us, A_RDBAR
    0.04-0.22 us. astream_out's read-ahead issues min(4, nchunk, Da / Ga) chunks before chunk 0's barrier, so that
    barrier waits behind all of their pages: `xchg_cycles(ahead_chunks=...)` (27v, 4 chunks = 32 pages: 0.96 us priced
    vs 1.16 measured; ~0.1 us is A_STREAM's prologue after H_WAIT). Kernel option (F3): issue chunk 0 alone, barrier,
    multicast, then read ahead: -0.4..-0.8 us on the exchange.
  - `chain_price(early_us=...)`: F3's M1 (phase-B readers on cores outside A start at kernel start and share the
    channels with A's weights) as a caller-priced lengthening of A's weight phase; 0 with F3's B gate (AMM_MLP_BGATE).
  - `mc_send` / `lower_bound`: a rectangle that holds only its sender costs nothing; the op leaves it out
    (`_bands.mc_rect_args`, ndst = 0; F3's "aside" side group of one member).
  - Checks (`fp_model/n5/ab/*_f3a*`): ab 44 / 8, rc5 12 / 14 (= the live tree before), bounds 0, w11 identical,
    test_noc_model 0 fail, geometry 780 / 0, kargs QUICK 7 passed. [M; N5]
- **(N6) Receiver slowdown: it lives in the band tiles' NIUs, and posted multicasts are slowed too.** Nothing priced
  yet; MC_RECV_SLOW and K1's d_small rule stay. Data: exabox 233484 (p02t05), 233443 / 233554 (p01t01),
  `fp_model/results/n6/`, probes `stream/probes/fp/n6/n6_lab.py`, notes `fp_model/n6/NOTES.md`.
  - P5f: a posted multicast (no acks) is slowed as much as a non-posted one. dr8 on p01t01: 1.46x non-posted, 1.57x
    posted. l18: 1.45 / 1.55x (p01t01), 1.45 / 1.50x (p02t05). dr8 on p02t05, where the pair shares no link: 1.00x.
    N4's ack / response-class hypothesis is rejected.
  - P5g: two 16 KB L1-to-L1 read flows per column, sharing NoC0 links at 31.9 B/clk each.
    - Readers and sources outside the band: 1.00x. Shared links only passing through band routers: 1.00x.
    - Contended responses landing in band tiles: 1.51x. Band tiles responding: 1.51x. One column only: 1.64x.
    - One uncontended 61 B/clk flow per column landing in the band: 1.00x.
    - The trigger is therefore a multicast receiver that reads or serves a read-response flow on a shared link.
      Every slowed multicast lands at 26.6-30.8 B/clk.
    - Micro-mechanism open: what a stretched response packet holds in the NIU / L1 write path.
    - Pricing shape: per rectangle, whether a member reads or serves a link-shared response flow (max-min over the
      plan's flows), and for what share of the multicast's time.
  - Target (X3, p02t03): gdn_in M=128 (5120 x 4128 bf8 HiFi2), BANDS P1 c3 aside, priced 64.4 against 95.8 measured.
    2D for the same call is priced 82.9 against 81.1 measured, so the planner should pick 2D.
    - A 1.5x ring-multicast factor alone gives 69.5 at the start corner (97.7 at the far corner). More of the 31 us
      is open: zones of that plan are needed.
    - The M=128 DRAM c3 plans are under-priced 8-17 % on every shape in ab_check.
  - P9d: the in-situ wdist read rate is reproduced. Two wdist senders under 88 readers of L1 pages on NoC1 run 95.5 /
    109.5 cycles per request (in situ 95-120); the same readers on NoC0 give 60, DRAM pages on NoC0 give 58-60.
    - So wdist's NoC1 reads are slowed by NoC1 activation responses. Next: price them from wdist's NoC1 flows against
      ROWS' NoC1 activation flows, then replace C_WDIST_RD 95.
  - P11 / P11b: two reader flows merging onto one row link keep the full link at 4 / 16 KB (31.3 + 31.3, 31.8 + 31.8).
    H_merge (~5 cycles per packet) is rejected.
    - At 1-2 KB n4_read's loop issues one request per 88 cycles at any depth, so the 2 KB question (P8: 52 vs a 45
      floor) is untested.
  - 2D in0 (item 4; W8 zones of k16k).
    - With PFCAP 32 (the default for blocks > 48 pages) the sender's barrier waits 900-1340 cycles: block k+1's
      prefetched pages land in the other banks before block k's straggler bank (in flight at the multicast 4-6 =
      PF / 8). The model lands each sender's pages FIFO and has no such wait.
    - Trials, off by default: `IN0_BANKBAR` (the barrier waits for every page issued before it except the slowest
      bank's share) and `IN0_PS` (an active sender's rate is the column cap shared among the open windows,
      averaged over a binomial count, instead of cap / (1 + (n-1) rho)).
    - Both on: ab 44 / 8 -> 43 / 7, rc5 12 / 14 -> 10 / 12, other checks unchanged. But BANKBAR overshoots forced small
      PFCAP splits (qsakv cap 8: +37 % priced vs +9 % measured). It holds only when the doors are backlogged, so it
      needs a load-dependent form first. Not landed.
    - With PFCAP 0, k16k's period gap (-5.8 %) is jitter. 20 % of blocks miss the prefetch because the sender core's
      own compute is late, and 24 % of issue phases stall (+1050 cycles). The deterministic model never trips either.
  - Door run-ahead (item 5): the "~23 cycles per 4352 B request" is not a channel cost. MEAS_dm s2 run A puts 4 KB
    and 16 KB requests at the same channel rate within 3 %. The missing piece is in the run-ahead rule or in the door's
    input arbitration. [M; N6]
- **(N7) Side groups ("aside") whose credits cross each other's multicast trees take turns** (`_cost_bands.Consts.MC_XCRED`,
  default on; `mc_resources` / `ring_iter`). Evidence: zoned profiles of gdn_in M=128 (5120 x 4128 bf8 HiFi2) BANDS
  P1 c3, exabox 233655 (qb2-120-p01t01) and TTOP n7a (qb2-120-p02t03); `fp_model/results/n7/`, `fp_model/n7/zan.py`.
  - Traced, one die: aside 75.18 / 95.62 us (p01t01 / p02t03), onerect 67.73 / 67.08, 2D 80.93 / 76.69, split 73.61 /
    71.74. Priced before: aside 64.42 (the pick), onerect 64.79-65.19. X3's 95.8 on the 4-die mesh is p02t03's aside,
    not a mesh effect.
  - Every member issues its credit for chunk c within ~100 cycles of the others (A_VWAIT starts), yet the aside senders
    wait 800-5600 cycles for credits on 13 of 20 chunks (onerect ~190), and the two groups' A_MC runs never overlap.
    The atomics (request class, the class a path-reserved linked run holds) route north then west along row 11 through
    the other group's tree and wait for its run; page responses (response class) share those links flit by flit.
  - Priced, only where measured (a ring activation, side groups of one band, act "aside"): groups the tree / route
    rules leave independent but whose member -> sender credit routes cross another group's reserved links share one
    multicast resource (factor 1.0, no MC_STARVE), and a credit window overlapping a
    crossing group's run completes at that run's end + C_CRED_RET1. gdn_in M=128: aside 70.0 / 70.5 (a7 / a6), L1 68.5;
    the planner now picks onerect (65.2 DRAM, 63.0 L1; measured 67.1-67.7 / 63.5-64.4). Residual open: aside on
    p02t03 95.6 vs 70.5 priced; far corner 99.4-99.7 vs 75.9.
  - Rejected: the same rule for every multi-group plan. Stacked / K-split bands (P2, ks2 "split") and resident
    (decode) aside plans measured no such penalty; pricing them this way took ab_check from 44 / 8 to 51 / 12
    (attn_70b M=128 P1c1k2 split 66.8 -> 103.7 priced vs 70.7 measured; qsa_kv M=1 swap aside 6.8 -> 8.5 vs 7.1).
- **(N7) The RISC's multicast issue of a linked run** (`MC_RISS_PKT`, default on): noc_async_write_multicast hands
  packet k + 1 to the command buffer once packet k has left, so the RISC is held for MC_FIX + MC_HOP H + (npk - 1) x 256
  + (npk - 2) MC_LINK_FIX cycles (was nbytes / 64 + MC_FIX). A_MC measured 1099-1140 (onerect L1, qkv4k, lm_head,
  aside) against 1045-1141; 1322 for gdn onerect DRAM (east-door pages cross its row-11 links: `MC_XPAGE` trial, off).
- **(N7) Fabric stream packet time from routes** (`_noc.eth_stream_times`, `eth_core`; no caller yet, sent to X4 to
  replace `_ccl.T_PKT`): worker -> Ethernet core (row 1, SoC eth x order) flows on the sender's NoC, max-min on
  64 B/clk links, 65 flits per 4 KB packet, capped by the stream's loop. X3 ethcap: NoC0 loop-bound 32.5 (32.75
  measured); NoC1 busiest link 2 / 3 flows for tx3 / tx4, ratio 0.67 vs 0.65 measured; absolute rate open
  (shared links at 0.66-0.68 of their share at 1.35 GHz; tx2b reaches the loop). [M; N7]
- **(N7) Checks with MC_XCRED + MC_RISS_PKT + the cs rule** (`fp_model/n7/ab/*_xc3*`): ab_check 44 / 8 -> 42 / 8,
  rc3h_s5 vs rc5h 12 / 14 -> 11 / 13, BANDS bounds 0 / 928, w11 unchanged, test_noc_model 0 fail, geometry 780 / 0,
  kargs 7 passed, planner 0.59-1.09 s. [M; N7]
- **(N7) Probe P5h, the receiver slowdown vs the contended flow** (`stream/probes/fp/n7/n7_lab.py`, both boxes, results
  within 0.03): single flows 1.00x at 61 and at 14.8 B/clk; two or more flows sharing a link 1.43-1.51x at depth 8 for
  2 / 3 / 4 flows (31.9 / 21.3 / 14.2 B/clk each), 1.39x at depth 1 16 KB (23 B/clk, link unsaturated), 1.09-1.18x at
  depth 1 4 KB; one column n2 1.67-1.69x, n4 1.29-1.30x; serving = reading. The trigger is two flows' packets
  interleaved on one link, not saturation and not the rate. Law not priced yet (MC_RECV_SLOW stays).
- **(N7) `_bands.plan` skips a column split that splits no strip** (`len(strip_set(cs)) <= len(G)`, the rule of
  `_mlp._splits`): paired one-pair strips at cs > 1 read 2 KB row requests, latency-bound (F3 M1b).
- **(N7) wdist in `_noc.Sim`** (`fp_model/n7/p9d_sim.py`): P9d's l1n1 slowdown is the NoC1 page responses sharing the
  wdist multicast tree's links (the loop is serial: flush, issue, barrier, multicast); none / pg88 / l1n0 reproduced
  within 3 %, l1n1 over by 12-35 %. Not priced (C_WDIST_RD stays).
- **(N8) Receiver slowdown: P5h's one-column disagreement is column 3 alone, not one vs three columns.** Probe P5i
  (exabox 234216, qb2-120-p01t01; `stream/probes/fp/n8/n8_lab.py`, `fp_model/results/n8/exa234216`, `python3
  n4/p5d_an.py`): the same contended read flows placed column by column. n2 depth 8, 16 KB: column 9 alone 1.51x, 7 alone
  1.48, 0 alone 1.50, **3 alone 1.64**; 3+9 1.51, 7+9 1.51, 3+7+9 1.52, 1+3+5+7+9 1.53. n4: 9 alone 1.43, **3 alone 1.32**,
  3+9 1.43, 3+7+9 1.43. Serving: 9 alone 1.51, 3 alone 1.64. Column 3 alone (phys x 4 on both boxes) has per-chunk
  times quantized in ~260-cycle steps (one 16 KB multicast packet), a beat that any other loaded column removes. The
  steady law is therefore S = 1 + 0.5 f at full overlap 1.43-1.53 (2-5 loaded columns, 2-4 flows, 4-16 KB), with f the
  share of the multicast's time during which a receiver's packet interleaves. Packet size at depth 8: 1 KB 1.00x,
  2 KB 1.09 (n4 1.16), 4 KB 1.42, 8 KB 1.48, 16 KB 1.51; the 1-2 KB readers are issue-bound (11.8 / 23.5 B/clk per
  flow), so their packets rarely overlap: consistent with the overlap law. [M; N8]
- **(N8) The receiver law priced from door pairs over-prices in situ: kept as a trial, off** (`_cost_bands.Consts.RECV_IL`,
  env AMM_RECV_IL=1, `il_pairs`; work copy `fp_model/n8/work`, not in the live tree). Form: one door streams one response at a
  time, so the interleaving pairs are pairs of doors whose current readers' routes share a link (one reader in the
  multicast's group); f = 1 - prod (1 - u u' q) over active door pairs; data + per-packet terms x (1 + 0.5 f).
  - Checks: ab_check 42 / 8 -> 41 / 4; rc5 11 / 13 -> 12 / 14 (one new pair: ff1_70b_tp8 M=128 L1 P1c1k2 aside, a
    0.04 us tie decided by the aside under-price below); bounds 0; w11 unchanged except two w9_fit BANDS points.
  - In situ (exabox 234248, p01t01, zoned profiles): ff1_70b_tp8 M=128 L1 P1c1k2 onerect, priced f 0.48-0.57 per
    group (multicast issue A_MC 1061 -> 1244-1276 cycles): measured A_MC median ~1140 (1005-1291), i.e. +7 %, about
    a third of the predicted increase. gdn_in onerect (f 0.07): 1116 measured vs 1131-1168 priced. So in situ, door
    pairs sharing a link do not slow the activation multicast as P5d / P5h's probe flows do; the missing condition
    is open (candidates: the in-situ door rate / response burst shape; compute's L1 traffic). MC_RECV_SLOW stays on the
    resident path. [M; N8]
- **(N8) K1's resident-weight loss (d_small rule) is not the receiver slowdown.** Exabox 234229 (p01t01): ff2_8b
  M=128 P2c1k1, D 8 / D 64 (AMM_BANDS_L1_WRES) traced 91.54 / 95.20 (DRAM), 91.04 / 94.83 (L1): K1's +4 % reproduced;
  priced 91.52 / 87.66 (resident 4 % faster). The plan has no cross-door shared link (RECV_IL f = 0) and A_MC is
  identical (1152 / 1155). The loss is the ring sender's credit wait: 2835-3662 cycles on 9 / 24 chunks with D 64
  (<= 529 with D 8); sender span 90.6 k vs 71.7 k cycles; weight readers end at the same time (slowest 104-107 k
  in both; D 64 also has early finishers at 74 k / 87 k). Members credit late although their weights are not later
  overall: mechanism open (candidate: unpaced reads reorder which member lags at each chunk). d_small stays. [M; N8]
- **(N8) The aside misprices are box-specific (qb2-120-p02t03).** ff1_70b_tp8 M=128 L1 P1c1k2 aside: 92.98 on p02t03
  (rc5h) but 76.23 on p01t01 (onerect 76.05; DRAM 82.97 vs 79.26), exabox 234248. gdn_in aside on p01t01, three runs:
  traced 75.54-75.61, profile spans 98-103 k cycles (72.7-76.0 us at 1.35 GHz), so profile and trace agree there; on
  p02t03 the traced 95.6 sits 20 us above its own profile (102 k cycles = 75.6 us at 1.35 GHz), which onerect / aside
  L1 on that box do not show. Open: AICLK during the traced aside on p02t03, and a profile from the traced steady
  state. Note: `offline_weight(anchor=7)` builds phys x 1-7, 10-13, while p01t01's columns are 1-7, 10, 11, 13, 15
  (the zones show sender (15, 11) where the model has (13, 11)). [M; N8]
- **(N8) wdist (P9d l1n1) in `_noc.Sim`: VC-class arbitration bounds it from below.** With a link serving its
  request / broadcast and response classes in turn, then max-min inside a class (`classfair`, trial in
  `fp_model/n8/work2`): 78.0 / 76.3 cycles per request; per-flow max-min 128.8 / 121.0; measured 95.5 / 109.5
  (none 61.5 / 59.1 either way). Neither reproduces the west / east asymmetry. [M; N8]
- **(N8) Fabric streams as serial loops** (`fp_model/n8/eth_serial.py`): if the sender loop's 170 cycles per 4 KB
  include the packet's own transfer (65 flits at the share of the moment), tx2b / tx3 / tx4 give 28.2 / 26.4 / 22.3
  GB/s (measured 32.0 / 29.27 / 18.97; route max-min with the loop cap 32.5 / 32.5 / 28.4). Neither bounds tx4: its
  0.66 of the share is still open. [M; N8]
- **(N9) Each measured die's real harvest; offline checks price on it** (`_cost_bands.DIE_TENSIX_MASK` / `die_phys_x`,
  `offline_weight(die=...)`, `Geometry(phys_x=...)`; `fp_model/ab_check.py --die`, default the sweeps' die).
  - The firmware's ENABLED_TENSIX_COL (tt-smi) numbers its bits in UMD's harvesting order (1, 16, 2, 15, 3, 14, 4, 13, 5,
    12, 6, 11, 7, 10), not in x order; tt-metal's p300c grid takes the first 11 enabled columns in x order. Evidence: the
    device profiler's physical core x of every zoned in-situ run, p01t01 {1-7, 10, 13, 14, 15} (exabox 233655 / 234229 /
    234248) and p02t03 {1, 2, 3, 5, 6, 7, 11-15} (TTOP n7a), both = this rule; tt-metal's recorded east anchor 5 on
    p02t05 (N1 run1) = this rule's 5 west columns. The x-order reading (`stream/probes/fp/n1/n1_physx.py` before N9,
    fixed) gave p01t01 {.., 10, 11, 13, 15}, p02t03 {1-6, 10-14}, p02t05 anchor 6: every N-probe's N1_PHYS_X and the
    N8 zone mapping east of x 10 used wrong columns.
  - The anchor does not identify the harvest (p01t01 and p03t06 d0 are both anchor 7; p02t03 misses west column 4, the
    anchor-6 rule assumes 7). Same-anchor dies have the same link-sharing structure (the logical -> physical column map
    is monotone and routes are dimension ordered), so a wrong same-anchor harvest moves only hop latencies; a wrong
    anchor moves the layout.
  - The sweeps' dies (exabox batch logs, files matched by md5): old / new / rc2 = p03t06 d0 (anchor 7, harvest not
    recorded: (14, 15, 16) assumed); rc2h / rc3h / rc3h_s4 / rc4h = p02t05 (**anchor 5**; ab_check priced the rc2h /
    rc3h pair at anchor 6); rc3h_s5 / rc5h / rc3h_s6 / rc6h = p01t01 (**anchor 7**; the rc5 pair was priced at anchor
    6). N8's "rc5h = p02t03" is wrong: rc5h ran on p01t01 (job 232521), so its ff1_70b_tp8 M=128 L1 aside 92.98 vs N8's
    76.23 on p01t01 is a code difference (rc5 vs the work tree), not a box effect; gdn_in's aside 95.62 (p02t03) vs
    75.18 (p01t01) remains the only measured box difference.
  - Checks: ab_check 42 / 8 (die p03t06 = the anchor-7 rule, unchanged); rc5 pair on p01t01 11 / 13 (prices move
    0.83-1.13x, the same pairs and picks as at anchor 6); the legacy `--die none --anchor 6` form 11 / 13.
  - The live planner still derives the harvest from the anchor (translated coordinates hide it): same-anchor errors are
    hop latencies only. A live die's columns need the physical core coordinates (NOC_NODE_ID or the harvest mask) at
    plan time. [M; N9]
- **(N9) K1's resident-weight loss (d_small) is one lagging weight reader; a reader whose REQUEST route shares links with
  another door's response stream gets a smaller share of its own door.** Zoned profiles mapped on the real columns
  (exabox 234229): ff2_8b M=128 P2 D 64 is gated by a single member, bank 6's reader phys (14, 9) / partner (14, 4).
  - With DRAM input, its first block lands at 18.6 k cycles against 5.9-6.9 k for the other bank-6 readers. That delay
    is absent with L1 input, so the DRAM activation pages cause it (mechanism open). Unpaced (resident) readers then
    keep equal door shares, so it stays ~14 k behind until the others finish. With D 8 the ring pacing lets it catch up.
  - With L1 input the laggard is bank 5's column-10 reader pair (10, 4) / (10, 3), up to 16.6 k behind with D 64 and
    8-11 k with D 8. Their response link (10, 3)->(10, 4) also carries three P2 forward-write flows.
  - Probe P12 (exabox 234315, `stream/probes/fp/n9/n9_lab.py`, `fp_model/results/n9/exa234315`) replays the plan's 32
    readers alone (63 x 16 KB requests each, depth 8, no forwards / activation / compute).
    - First responses are 0.8-3.5 k cycles everywhere, so the 12 k first-block delay needs the activation.
    - Bank 6 alone: four equal readers (ends 85.5-87.5 k).
    - Bank 6 + bank 2: (14, 9) falls behind (request 24 at 48.0 k vs 31.6-32.3 k; end 91.7 k), and (10, 10) speeds up.
      (14, 9)'s requests travel east along row 9 through bank 2's door (0, 9) and its response links (0, 9)->(4, 9).
    - All 32 readers: (14, 9) runs at 7.3 B/clk against 15.3 for bank 6's row-input readers; ends 96.6 k vs 70.0 k.
      Bank 1's lone column-input reader (1, 3) and bank 4's (15, 11) finish early (45.3 k / 71.4 k).
    - Depth 2 reduces the inequality ((14, 9) ends at 91.3 k).
  - So BANK_PORT_RR's equal shares within an input do not hold: a reader's share falls when its requests cross another
    door's busy response links. Not priced yet; d_small stays.
- **(N9) AMM_RING_SENDERS: no gain on the current tree.** k16k M=64 L1 forced P2c1k1, traced (exabox 234315b):
  1 sender 50.93 us (the planner's aside variant), 2 senders 51.85 (onerect; aside priced 84.8). W1's -17 % was the
  Nov 17 code. Priced 51.57 / 57.01: the order is right, but 2 senders are over-priced by 10 % (open; picks unaffected).
  The switch can be dropped at 1. [M; N9]
- **(N9) Request head-of-line blocking: a reader whose requests pass another door's router on the same static VC waits
  behind ALL of that door's unaccepted requests.** Probe P13 (exabox 234433, `stream/probes/fp/n9/n9_lab.py`,
  `fp_model/results/n9/exa234433`, `python3 n9/p13_an.py`).
  - Setup: X = one bank-6 reader at depth 1 whose NoC0 requests run along row 9 through bank 2's door router (0, 9);
    the load is bank 2's four row-9 readers at depth d.
  - X's extra time per request = (4 d - 6.5) x door 2's piece time (346 cycles), linear over d 2-8 (1.5 / 5.5 / 9.5 /
    17.4 / 25.5 requests ahead), and 0 at d 1. It is the same from 3, 4 or 7 shared links, so no buffer cap is visible.
    A reader whose route avoids the door, (10, 10) on row 10, waits 0.
  - So a door holds ~6.5 accepted requests. Every further request on the same VC that must pass its router queues in
    one FIFO behind them. Flit interleaving with the door's responses (the alternative) would add < 1 packet and would
    not grow with d.
  - wstream uses vc = bank & 3, so doors b and b + 4 (one west, one east) share a VC. Every crossing found on the
    measured layouts is west <-> east (ff2_8b P2: 1-5, 6-2; c2 / c3 plans: also 3-7).
  - Priced as a trial (`_cost_bands` REQ_HOL, `req_hol`, `port_share_hol`, AMM_REQ_HOL, work copy `fp_model/n9/work`).
    Each door input is a closed loop: a reader's share follows its round trip (lone read + head-of-line wait +
    queue). This reproduces P12 bank 6 + bank 2: (14, 9) 7.9 vs 8.4 B/clk measured, (10, 10) 16.4 vs 15.8, row
    readers 12.1 vs 11.8.
  - In the op it is not landed.
    - The in-situ (14, 9) lag is constant after block 8 (13.9 / 14.1 k at blocks 8 / 24): door 2 is not saturated in
      steady state.
    - Pricing the steady term for every resident door moves ab_check 42 / 8 -> 52 / 8 (decode c3 plans).
    - The in-situ 12 k first-block delay is the START transient. With DRAM input, (14, 9)'s firmware starts ~1.2 k
      cycles after bank 2's readers (NCRISC-FW start 829 vs ~-1500..200), so bank 2's first 32 - 6.5 requests are
      queued ahead: 25.5 x (piece time with the activation pages' channel share) ~ 12 k. With L1 input the launch
      order is reversed ((14, 9) 81 vs (1, 9) 931) and there is no delay.
    - The per-core launch order is a dispatch property the model lacks, so d_small stays.
      (R1: the BANDS tie-break between the two budget shapes now follows this case only; §2.18 R1.)
  - Fix candidate tried, NOT landed (results in the next entry). [M; N9]
- **(N9) Head-of-line waits add over the blocked doors passed, and only on the entry link; re-mapping request VCs is
  mixed.**
  - Probe P14 (exabox 234476, `fp_model/results/n9/exa234476`, `python3 n9/p14_an.py`). X = (14, 9), as P13.
    - Door 2 loaded: 25.5 requests ahead. Bank 5's column-input readers loaded (they enter (9, 3) on X's link
      (9, 2) -> (9, 3)): 25.5. Both: 51.3, so the waits add.
    - Bank 5's row-input readers (entry link (8, 3) -> (9, 3)): 0. The queue is per entry link of the door's router,
      not per door, so a door's other input does not block a passing request.
    - P13 repeated within 10 cycles.
    - `_noc.hol_waits` / `req_crossings` (general, any reader kernel, by its VC per request) and `_noc.Sim(hol_acc=6)`
      encode this. Sim with a 6-request acceptance cap gives P13's waits within 60-250 cycles for d 3-8, and P14's
      additive / entry-link cases.
  - VC A/B, traced on p01t01, `fp_model/n9/opvc2`.
    - Arms: old = bank & 3; plan = `_noc.assign_vcs`, a per-program 4-colouring of the door crossing graph (2320
      offline BANDS layouts x 5 dies: same-VC crossings 5060 -> 160; 160 c3 layouts are not 4-colourable); side =
      west {0, 1} / east {2, 3} (5080: no better than bank & 3 offline).
    - ff2_8b M=128 P2 D 64 DRAM: 95.15 -> 94.05 (plan). D 8: 91.59 -> 91.51. D 64 L1: 94.91 -> 94.31.
    - ff1_8b M=1 P1c3: 134.29 -> 129.45 (plan), 132.03 (side). P1c1: 128.30 -> 128.31.
    - **gdn_in M=128 P1c3 DRAM: 67.96 -> 75.33 (plan, +10.8 %)**. Chunk 6's credit wait is 16.5 k cycles (old: chunk 8,
      5.0 k). The gating members are weight readers that start late: (15, 10) (bank 5) +28 k at block 4, and (1, 8)
      (bank 3) +24.8 k at block 12. Under old, banks 5 / 6 were +10-16 k. Both new laggards sit on VC 1 under plan.
      - Per-stream VC table (noswap: activation, credits, multicast and output writes on NoC1): NoC0 carries only the
        weight requests (vc per bank) and their responses.
      - The crossing rule gives these two readers no same-VC crossing under either map (bank 5 VC 1 crosses door 4: VC 0
        old, VC 2 plan). So the slowdown is not the P13 queue and not a collision with another kernel stream. It is
        still unexplained.
      - Both routes wrap the torus (dateline). Next: replay the 96 readers alone with each VC map (n4_read with a VC
        argument), as P12 did. [M; N9]
    - So the VC map stays bank & 3. The D 64 loss remains after the remap (94.05 vs 91.51), so d_small stays.
  - Model: `_cost_bands` REQ_HOL (env AMM_REQ_HOL, default 0), `req_hol` with REQ_VC = bank & 3 (the built mapping),
    `door_vcs` (the colouring, unused). The steady term moves ab_check to 45-52 wrong (decode c3) and stays off; the
    start transient needs per-core launch order (§2.18 N9 above). [M; N9]
- **(N10) The plan-map gdn loss is a single stalled piece, not a share loss; simultaneous issue merges round robin.**
  - In situ (234476b zones, `fp_model/n10/wblk.py`): under the plan map (15, 10)'s block 4 lands +28.1 k cycles behind
    the member median and the lag then decays block by block; (1, 8) +16.8 / +24.8 k at blocks 10 / 12. One 16 KB piece
    waits ~25-28 k cycles (~75 pieces of door time). The old map's laggards lose share gradually (4-14 k: the P13 law).
  - Not reproduced offline by the request network alone: `_noc.Sim(hol_acc=6)`, a finite-buffer variant
    (`fp_model/n10/simbuf.py`, per-(link, VC, dateline) FIFOs; it matches P13 / P14 as well) and a cycle-stepped one
    (`n10/reqnet.py`) all give the 96 readers alone the same start under both maps. Probe P15 (the readers alone on
    hardware with each map, `stream/probes/fp/n10`) decides whether it needs the program's other traffic.
  - `_noc.hol_waits(merge=True)`: flows that issue together (after a block barrier) interleave round robin where they
    merge, so a flow's last request has at most its own outstanding count of the crossed door's requests ahead. One K
    block of gdn_inproj M=256 1D in Sim(hol_acc=6) (`n10/hol1d.py`): +1.3 / +1.9 k cycles per block at ibw 8 / 16
    against 9.3 / 19.7 k from the standing-backlog form. `_mode1d` with one VC (1D_WVC=0): ibw 8 94.0 -> 76.5 us
    (measured 77.6), ibw 16 96.6 -> 75.9 (85.6: the standing queue re-forms with two blocks in flight; open). Default
    False (no caller changed); offered to `_mode1d.strip_hol_cyc` (L1).
  - **Request buffers hold 16 requests per (link, VC, dateline); a door's backlog saturates its request tree**
    (`_noc.REQ_VC_BUF` 16, `Sim(vc_buf=16)`; default None keeps the door-router FIFOs). Probe P16 (exabox 234689,
    qb2-120-p02t05, `stream/probes/fp/n10/n10_lab.py`, `fp_model/results/n10/exa234689`): six row-9 readers load door 2
    at depth d (backlog 6 d - 6.5); X reads the L1 of a core one row south, so its request uses one row-9 link and turns
    before the door's router. With 2 links between X's turn and the door, X waits 0 up to backlog 29.5, 1.4 k at 35.5,
    3.5 k at 41.5, then a 5.57 k plateau (= 16 requests x 348 cycles); with 3 links the onset moves past 41.5 (2.1 k at
    53.5) to the same plateau; P13's X (through the door) plateaus at 16.8 k (= 3 x 16 ahead). Sim(vc_buf=16) gives 3.3 /
    5.8 k, 1.9 / 5.8 k and 17.3 k (test_noc_model: 4 cases). Without datelines a finite-buffer torus deadlocks at depth
    16 (gdn_inproj ibw 16).
  - **The dateline bit splits the head-of-line FIFOs** (`_noc.req_dateline`, used by `req_crossings`, `hol_waits` and
    Sim's door FIFOs): set on the wrap link of the dimension being travelled and after it, cleared on the turn. Probe
    P15 (same job): gdn_in c3's 96 weight readers alone (n10_wread.cpp = wstream's resident reader with a VC argument,
    a stamp per block) under eight VC maps; a door-FIFO replay with this rule (`fp_model/n10/reqnet.py`,
    `n10/p15_fit.py`) fits the per-block lags at RMS 2.66 k cycles (no head-of-line FIFO 7.26 k, no datelines 4.97 k, a
    bit that never clears 5.0-5.2 k; door acceptance 4 / 6 / 8: 2.74 / 2.66 / 2.73 k). It reproduces the single
    ~24 k stalls of the all-VC-1 map ((1, 8) at block 10, row-9 bank-6 readers at block 11-12).
  - **The plan map's gdn loss needs the program: not reproduced by the readers alone.** P15 on p02t05: old / plan end
    66.4 / 66.1 k, no stall; the op on the same die (part b): old 69.19 us, plan 76.64 (+10.8 %, as on p01t01); in situ
    (1, 8) stalls 33 k cycles at block 9 (both repeats). P18 (exabox 236116, p01t01, wstream zones W_ISS / W_BAR in
    the op; old 67.64 / plan 75.46 us): the issue never stalls (every block's issue 0.8-0.9 k cycles); the reader waits
    in the BARRIER: (1, 8)'s block-9 barrier 23.9 k -> 53.7 k, so one piece issued at 8.8 k is in flight ~45 k cycles
    (~128 pieces of door time); (15, 10) waits 2.5-6.8 k per barrier at blocks 4-10. The earlier reading "RISC stuck
    issuing" was wrong. A 2-VC reading of the static VC field (buddy bit only, or class only) fits P15 worse (RMS 3.5-4.9
    k vs 2.55-2.65 k): the four VCs are real. Open: which program traffic adds it (NoC0 carries only the weight requests; candidates:
    the activation pages' share of the GDDR channels and door acceptance, launch order). Exabox 234966 (p01t01): the
    loss stays without DRAM activation pages (L1 input old 64.37 / plan 71.83 us, +11.6 %; DRAM 67.81 / 75.43, side
    71.66), and P15 on p01t01 again has no stall (fit RMS 2.55 k). Not a per-core counter: the member's NoC0 carries only
    wstream's reads (astream_out, credits, multicast and output are BRISC NoC1; trids and command buffers are per NoC).
    Remaining candidate: the NoC1 activation multicast landing in the readers' L1 (P5: +13 %), which with one response
    per door drags the door. Probe P17 (exabox 235031, p02t05: P15's readers + a NoC1 linked 64 KB multicast to all 110
    cores from the NoC1 start corner, 0 / 20 / 48 chunks, 1.8 k cycles each, overlapping the reads from 24.6 k): every
    reader's per-block lag is unchanged (plan (12, 5) 17.8 / 17.9 / 17.6 k, (1, 8) <= 10 k with or without it; old /
    plan ends 66.0-66.6 k). The NoC1 landing is ruled out as well. Still to test, in the op itself: forced variants
    that remove one program part at a time (ring credits: resident activation Da = NB; compute: a zero-compute
    hook), each under old / plan. The VC map stays bank & 3. [M; N10]
  - 1D: L1's program_1d replay (`fp_model/l1/sim1d_noc.py`) with Sim(vc_buf=16) and the dateline FIFOs gives the one-VC
    gdn_inproj M=256 ibw 8 / 16 penalty +19.5 k cycles (98.8 / 118.3 k; measured 100.6 / 119.7 k) and the slow cores
    (1..3, 0); door FIFOs alone +8.4 k. With bank & 3 it is ~9 % fast (90.2 / 99.2 k vs ~98.8 / ~107.4 k): a term common
    to both maps is missing. No closed form yet (`hol_waits(merge=True)` covers the lockstep block only). [M; N10]

- **(N10) 1D lmh_odd M=256 DRAM: ibw32 is picked, ibw16 is 6 % faster; the loss is far-merging readers of one door.**
  Exabox 235882 (qb2-120-p01t01, rc7a op, traced, two passes; `fp_model/results/n10/exa235882`): ibw 8 (pcn 6) / 16 /
  32 (pcn 3, near) = 123.5-123.8 / 118.2-118.4 / 125.5-125.8 us, priced 123.05 / 122.11 / 121.70; tt's ibw8 136.0 on this
  die (129.7 on p02t05 in rc7a). Zones: door 0's readers in rows 2-4 (they join column 0 farthest from the door) take
  ~45 k cycles per ibw32 block against ~23 k for the rest, and the last in0 multicast waits ~33 k for them; at ibw16
  the same cores lag 10-16 k per block without gating the end; ibw8 (pcn 6, 42 cores) has no laggard. Candidate
  mechanism: with one block of read-ahead the door's backlog fills the column's 16-request buffers past those merge
  points and round-robin merging starves the farthest flows (parking lot). Not priced yet. Rejected offline forms:
  an isolated lockstep-block increment (door FIFO + buffers vs per-reader turns: +20..+60 us, while ff2_70b M=256 pcn 3
  ibw16 measures 108.3 against 109.3 priced) and L1's whole-program sim1d (right ibw16 -> 32 delta, 16 us off at
  pcn 6). [M; N10]
- **(L1) The last losses to tuned tt-metal, same-die sweep vstt (rc6b, exabox 234301-234303, qb2-120-p01t01).** Forced
  alternatives measured traced on the same die (exabox 234434 / 234468, rc6b op, `fp_model/l1/` cases1 / cases2, harness
  `l1_pt.py`, zones from a zoned copy `l1_mkop.py`; analyzers `tsum.py`, `zfirst.py`, `zspill.py`, `z2d.py`, `zblk.py`).
- **(L1) 2D in0 DRAM pages: the busiest door sets a block's read time** (`_cost2d.simulate` / `estimate` / `lower_bound`:
  `agg = min(C1 x f, 8 CH_PG) x balance`; before, the balance scaled only the channel term, which never binds).
  - Mechanism: the column-0 "cap" (C1 174-182 B/clk, MEAS_dm s5) is the same from one or two reader columns and constant
    in B/clk across AICLK: it is the 8 DRAM doors' NoC1 2 KB page rate (~22.5 B/clk each), not a column link. With
    Kt % 8 == 0 page (r, k) is in bank k mod 8 for every row, and all rows read the same K block (the in1 column multicast
    keeps them within a block), so an ibw that is not a multiple of 8 loads the doors unevenly and the block drains at
    the busiest door: cap x (mean / max bank load) (`in0_bank_balance`, already in the tree).
  - Evidence: router (2560 x 512 bf16 HiFi4) M=2048 DRAM, 2D 8x10 sub 1x2, ibw 4 / 5 / 8 / 10 / 16 / 20 = 99.7 / 95.9 /
    88.1 / 93.1 / 90.7 / 94.5 us (balance 0.5 / 0.625 / 1 / 0.625 / 1 / 0.83), tt 93.0; M=4096 ibw 5 / 8 / 10 = 171.6 /
    161.7 / 166.3, tt 166.4; L1 input ibw 5 = ibw 8 = 85.1 (no doors involved). Zones (C_WAIT1 start gaps): aggregate
    in0 rate 125 B/clk at ibw 5 vs 157 at ibw 8. Priced before: flat 83.6-84.8 (ibw 4-10).
  - Picks: router M=2048 / 4096 DRAM ibw 5 -> 8 (95.9 -> 88.1, 171.6 -> 161.7 measured; wins over tt). Priced now ibw 4 / 5
    / 8 / 10 / 16 / 20 = 110.2 / 95.4 / 83.7 / 97.9 / 87.5 / 93.4 (the unbalanced ones over-priced by 0-12 %: the rows
    drift by part of a block, which averages the door load a little; not priced).
  - Checks (`fp_model/l1/ab/*_door*`): ab_check 42 -> 44 wrong pairs (8 slow picks), rc5 pair 11 -> 7 (slow picks 13 ->
    9), lb 0 / 928, noc 62 / 0 fail, geometry 780 / 0. The 2 new wrong pairs are cross-code pairs ranked right by under
    1.3 % before (gdn_out M=2048 old ibw16 amm 129.1 vs rc2 ibw12 tt 120.8, priced 116.3 / 114.8 -> 116.3 / 116.7;
    ple_key M=2048 new ibw16 vs rc2 ibw10 349.4 / 332.1, priced 340.1 / 338.3 -> 340.1 / 340.7): near-ties both ways,
    measured on different kernel generations. 24 of 462 vstt picks change, all to balanced ibw (`l1/pickdiff_door.txt`).
  - Hardware A/B of every changed pair (exabox 234498, qb2-120-p01t01, rc6b op with the old / new pick's ibw, subblock
    and in0 sender forced, `l1/cases3.txt`, `l1/out_234498`): 21 of 24 faster or equal, total 5117.9 -> 5046.7 us
    (-1.4 %): router M=2048 / 4096 -8.3 / -5.5 %, qsa_kv M=1024 -9.2 %, tiny M=2048 -8.1 %, mtp_fc M=4096 -6.4 %, k16k
    M=4096 -5.9 % (747.6 us, now under tt's 793.9). Slower: gdn_inproj bf8 M=4096 ibw10 -> 16 +3.4 % (2 chunks; the 1D
    request head-of-line queue also grows with ibw, see the gdn_inproj entry below), bf16_hifi4 M=4096 ibw12 -> 8 +1.2 %,
    qsa_merged M=1024 +0.3 %. [M; L1]
- **(L1) ROWS: the start-up read-ahead burst and the spill cores' serial windows** (`_cost_bands.rows_estimate`,
  `ACT_RA = 4`).
  - The 18 two-row cores (m_r x N > 8 tiles: the spill path) compute their NCB = NB / KCB windows back to back only once
    their first window (KCB blocks of both operands) is in. Zoned spill path (exabox 234434, qsa_kv M=4096): 34 cycles per
    pair (4.35 k per 128-pair subblock pass, the model's 32.35 + packs), 46.2 k cycles after the first window; that window
    lands at 37-68 k cycles (L1 input, median ~51 k) / 40-62 k (DRAM) of a ~74 k activation span.
  - Why it lands late: astream_out issues min(4, nchunk) chunks (4 K blocks of the core's rows) before chunk 0's
    barrier, on every core at kernel start: 8.4 MB in flight at once for qsa_kv. The sources serve every reader an equal
    share, so core i's burst Bi completes at lat + sum_j min(B_j, Bi) / agg (processor sharing; 2-row core: 14.1 MB at
    365 GB/s = 38.6 us priced, ~38 us measured median). wdist's first block waits behind the whole burst (first block at
    29-37 k cycles, then 4.6-5.2 k per block; priced burst / agg + KCB blocks at t_w / NB).
  - Priced: a spill core ends at max(max(act_end, t_w) + one KCB window, max(burst_i, wdist's first window) + its whole
    compute); the old form charged one block after the last data.
  - qsa_kv M=4096: L1 63.3 -> 76.1 us priced (83.6 measured), DRAM 69.2 -> 76.5 (81.6); shared_fused M=4096 DRAM 89.9 ->
    93.8 (100.1). Pick: qsa_kv M=4096 L1 ROWS -> 2D 8x10 ibw10 (70.3 us measured; ROWS 83.6, tt 75.2). The only vstt pick
    that changes (`l1/pickdiff_rows.txt`); ab_check / rc5 / lb / noc / geometry identical to the door-only tree.
  - Same job: 2D with L1 input ibw 8 / 10 / 16 = 70.6 / 70.3 / 72.9 (priced 68.5 / 67.9 / 69.2); wdist read-ahead 2 does
    not help ROWS L1 (83.75). [M; L1]
  - **Decision (landed): ROWS reads ahead 1 chunk, not 4** (`_rowsmode.act_ra`, astream_out define ACT_RA, BANDS keeps
    4; `_debug` ROWS_RA for A/B), which removes most of the start-up burst. Exabox 234508 (p01t01), RA 4 / 2 / 1: qsa_kv
    M=4096 L1 83.69 / 69.00 / 60.61 us, DRAM 81.75 / 77.54 / 72.24; shared_fused M=4096 DRAM 97.86 / 93.41 / 90.76; ROWS
    tests 7 passed at each. Priced (burst model) 66.8 (L1) / 71.0 / 92.2: the planner picks ROWS again for qsa_kv M=4096
    L1 (60.6 measured vs 2D 70.3, tt 75.2). The L1 price is 10 % high at RA 1: the aggregate activation rate
    (ROWS_DRAM_GBPS 365) binds there and was measured under the 4-chunk burst. [M; L1]
- **(L1) gdn_inproj M=256 bf16 HiFi2 1D (65 cores): open, not priced.** DRAM ibw 4 / 5 / 8 / 10 / 16 / 20 = 84.5 / 84.7 /
  78.35 / 79.9 / 86.2 / 84.1 us (tt ibw10 sb2x2 77.9); sub 2x2 = 1x2 (80.1 / 79.9 at ibw10, 86.7 / 86.2 at ibw16); L1
  input ibw 8 / 16 = 72.6 / 81.3; priced flat 75.9-78.5. tt (2 slots) vs amm (3 slots) in0 sender at ibw16: 86.2 / 87.0.
  - Zones (234468): three row-2 cores, logical (2..4, 2), are slow weight readers: at ibw16 their blocks land at 18 / 43 /
    78 / 96 / 104 k cycles (C_WAIT1 15-27 k on blocks 1-2) while the other 62 cores end at ~83 k; kernel 119.7 k vs 100.6
    k at ibw8. The fast readers run ahead (in0-paced) and the slow ones finish their last blocks nearly alone.
  - A fluid max-min model of the 1D weight flows (`l1/sim1d.py`: door -> core routes, 64 B/clk links, channel caps)
    gives no slow readers (every core ends together, in0-bound): the missing piece is the door's one-response-at-a-time
    drag (§2.18 N2, K_RESP = 1) on the routes these cores share. The extra in0 slot (amm) changes nothing, so the in0
    slot slack is not what lets the fast readers lead. [M; L1]
  - In `_noc.Sim` (`l1/sim1d_noc.py`, read-only: per-door K_RESP = 1, channel pseudo-links, response VCs, plus
    program_1d's lockstep) the slowest readers are exactly logical (1..3, 0) = phys (2..4, 2), but the kernel ends are
    88.2 / 89.7 / 92.3 k cycles at ibw 8 / 10 / 16 (measured 100.6 / 104 / 119.7 k): K_RESP names the cores, not the
    ibw16 penalty.
  - Adding N9's request head-of-line wait (§2.18 N9 REQ_HOL, DOOR_ACC 6.5) gives 95.7 / 96.0 / 104.1 k and the measured
    mid-run starvation (slow reader's blocks at 16 / 41 / 66 / 85 / 95 k vs 18 / 43 / 78 / 96 / 104 k): about half of the
    ibw16 penalty. Why it hits 1D: the strip reads (mm2d_in1_sender_writer IN1_STRIPS) use plain noc_async_read, one
    default request VC for every door, and row-2 readers' requests to banks 0 / 2 / 3 run along row 2 into bank 1's door
    router (0, 2) and on past doors 3 and 2; gdn_inproj has 25 crossing door pairs (`l1/vc1d.py`). A deeper backlog
    per reader (ibw 16: 16 requests a block) lengthens the queue.
  - **Decision (landed): 1D strip reads on wstream's request VC rule** (`_mode1d.strip_vcs` = `_cost_bands.REQ_VC`, bank
    & 3, packed into the define AMM_IN1_VCMAP; `_debug` 1D_WVC=0 restores the default read VC for A/B). Exabox 234508
    (qb2-120-p01t01, live op, traced): gdn_inproj M=256 bf16 DRAM ibw 16 85.60 -> 76.79 us, ibw 8 77.64 -> 76.22 (tt
    77.9); L1 ibw 16 81.39 -> 74.75, ibw 8 71.25 / 71.42; lm_head M=256 173.17 -> 166.21; bf16_hifi4 M=256, gdn bf8 M=256,
    gdn M=128 equal (81.70 / 81.76, 64.37 / 64.39, 67.89 / 67.64). test_automatmul_1d 82 passed with and without it.
    The ibw 16 penalty is gone, so large blocks are safe. Other NoC0 streams of the 1D program: none during the K loop
    (in0 pages, multicast and semaphores are on NoC1); the output writes follow each core's K loop.
  - Priced: `_mode1d.strip_hol_cyc` adds `_noc.hol_waits` (N9 / N10) of the slowest strip reader once per K block on
    its path, under those VCs (outstanding = ibw per flow, piece time at CH_SHARED_BCLK; N10's `merge=True`: a flow's
    backlog is capped at its own outstanding count, requests interleaving round robin at the merge router). Under bank &
    3 it is 0 on every measured shape; under the old single VC gdn_inproj ibw 8 / 16 price 76.5 / 75.9 us (77.6 / 85.6
    measured; the 9.7 us at ibw 16 is the standing queue when readers run ahead: N10, P16). No vstt pick changes;
    ab_check / rc5 / lb / noc / geometry / kargs as before (`l1/ab/*_final2*`).
  - Landed defaults checked on hardware (exabox 234690, qb2-120-p02t05, live op): test_automatmul_1d 82 passed,
    test_automatmul 135, l1room 11, kargs 7, epi 118, raw 108. Planner picks, traced: gdn_inproj M=256 DRAM 1D ibw 16
    72.1 us (1D_WVC=0 84.7), L1 1D ibw 8 66.2; qsa_kv M=4096 ROWS L1 58.0 / DRAM 74.0; shared_fused M=4096 ROWS DRAM 87.6;
    router M=2048 / 4096 2D ibw 8 80.1 / 147.6.
  - The same VC map on the 2D in1 senders (`_debug` 2D_WVC=bank, exabox 234693, p02t05; test_automatmul 135 passed with
    it): neutral on all 9 configs (gdn_inproj bf8 M=4096 ibw 10 / 16, bf16_hifi4 M=4096 ibw 12 / 8, qsa_merged M=1024
    ibw 10 / 8, router M=2048, k16k M=4096, tiny M=2048, mtp_fc M=4096, qsa_kv M=2048: every pair within 0.2 %). Kept as
    an A/B hook, not a default: no gain, and program_2d also builds `_ccl`'s fused programs, whose other streams' VCs are
    unchecked against it (N9 saw a per-program colouring stall an activation chunk in gdn_in c3). [M; L1]
  - Decision: the planner does NOT re-rank 1D candidates with `_noc.Sim` (N10's reference, `fp_model/n10/sim1d_live.py`,
    vc_buf 16: gdn_inproj one VC 98.8 / 118.3 k vs 100.6 / 119.7 k measured, slow cores (1..3, 0) as measured); it stays an
    offline check. Why: under the landed bank & 3 map the Sim runs ~9 % fast (N10, open), so it would rank with a known
    bias; and the trigger would not be rare: 97 of the 200 best 1D plans over the vstt points keep a shared-VC crossing
    under bank & 3 (mostly 2), at ~1 s of planning each. Revisit when the bank & 3 bias is closed. [L1]
  - `_noc.Sim(hol_acc=6)` (N9's FIFOs per door router, entry link and VC) on the same program: 103.1 / 108.2 k cycles at
    ibw 8 / 16 on one VC (measured 100.6 / 119.7 k), 99.3 / 102.3 k with bank & 3; its slowest cores are (1, 5), (9, 5),
    (9, 1), not the measured (1..3, 0): a term is still missing in the simulated mechanism (open, §4). [M; L1]

- **(N11) 1D lmh_odd: the price is right in total cycles only by compensation; the sustained AICLK is now measured.**
  Exabox 236317 (qb2-120-p01t01, live op snapshot n11a, two passes; `fp_model/results/n11/exa236317`). The harness
  (`fp_model/n11/hw/n11_pt.py`) also times a second trace whose first program writes the RISC-V wall clock
  (`stream/probes/fp/n11/n11_stamp.cpp`): AICLK = delta wall cycles / delta host time between 0.2 s windows (the
  `_clockcal` method, no telemetry), 4 windows within 0.3 %. Lean zones (`n11/hw/n11_mkop.py`: C_WAIT0/1 per block,
  BRISC R_BAR per strip block, W_WT / W_BAR per output subblock) replace C_MM / C_PACK, which overflowed the zone buffer.
  - Traced (us) / AICLK (GHz) / priced (us at the model's own clock): lmh_odd DRAM ibw 16 (pcn 3) 117.9-118.5 / 1.271-1.279
    / 122.11 (1.295); ibw 32 125.5-125.8 / 1.287-1.292 / 121.70 (1.305); ibw 8 (pcn 6) 123.5-124.0 / 1.253-1.259 / 123.05
    (1.291); L1 input 103.8-104.4 / 1.202-1.208 / 111.2 (1.239); ff2_70b_tp8 M=256 ibw 16 106.0-106.4 / 1.266-1.269 /
    109.33; gdn_inproj bf16 M=256 ibw 16 / 8 76.8-76.9 / 76.2-76.5 at 1.273 / 1.270, priced 75.93 / 76.46; gdn_inproj
    bf8 1D 64.2-64.3 / 1.254 / 56.6; 5120x8192 bf8 HiFi2 ibw 16 166.3 / 1.030 / 169.94 (1.133); lm_head L1 1D 82.8-83.1 /
    1.013 / 84.64 (1.094).
  - **The clock model is high on every point**: +1.2..+2.8 % on the LoFi lmh / ff2 points, +1.5..+2.0 % on gdn, +9..+10 %
    at ~1.0 GHz (the measurements are p01t01; offline checks use the default p03t08 contour, and p01t01 runs 11-12 %
    lower at high activity, §2.10). Priced at the MEASURED clock, the cycle model is +4.9 % (lmh ibw 16), -2.0 % (ibw 32),
    +2.2 % (ibw 8), +10 % (lmh L1), +4.9 % (ff2), +0.7 / +1.0 % (gdn bf16), -14 % (gdn bf8), +10 % (lm_head L1), +12 %
    (5120x8192): two errors of opposite sign that cancel in the priced totals (`n11/clkcmp.py`).
  - **Where the cycles go** (zoned profiles, `n11/lean1d.py`, `n11/replay1d.py` = `_mode1d.simulate`'s block timeline via
    the new `tl=` argument, no price effect): (1) the bulk cores are in0-paced, ~7.2 k cycles per block at ibw 8 and
    ~12.1-14.3 k at ibw 16 (the priced lockstep waits for the busiest door every block: 8.5 k / 17.0 k); in situ the doors
    deliver 38-41 B/clk (at ~1.35 GHz) against CH_SHARED_BCLK 34.8. (2) The output write phase, first packed subblock
    to last write, is 34-40 k cycles for lmh_odd (250 pages per door) and 20 k for gdn bf8 (130), against 19-26 k priced
    (`writer_cycles` "max"; the "n0" column, all 1D writers being NoC0, gives 23.5-26.5 k): the north rows' (2-4) first
    subblock write barrier waits 12-24 k cycles while the south rows finish in 1-15 k. With L1 output (lmh L1) the
    barrier never exceeds 1.6 k. gdn bf8's whole -14 % is this tail (compute ends at 66.5 k = the price). (3) ibw 32
    only: door 0's far readers (rows 2-4, merging farthest up its column-0 request tree) land block 1 at 103 k (bulk
    46 k); the last in0 multicast waits for their compute of block 1, so the last block starts at 127.6 k against
    114.9 k at ibw 16 (= door total - 2 far blocks + their compute + the multicast: 129 k predicted).
  - **The cold profile vs the trace**: the profiled run (cold, ~1.35 GHz) spans 2-7 % more cycles than the trace at its
    measured clock (lmh ibw 16 152.4 vs 148.6 k, 5120x8192 181.8 vs 169.6 k), lmh L1 0.7 % more: part of the DRAM-side
    time scales with ns, not AICLK cycles. A blanket per-ns channel rate (CH_SHARED / CH_UNSHARED x 1.35 / f) fits lmh /
    ff2 within 1.4 % but takes gdn bf16 to -2..-7 %: rejected as a single fix (§3).
  - **Door asymmetry (open)**: `_noc.Sim(hol_acc=6, vc_buf=16)` over two blocks (`n11/blk2.py`) reproduces door 0's far
    readers (54-62 k vs 42-57 k measured at block 0) but also starves doors 1 / 4 / 5's far readers (55-61 k) that the
    hardware serves at 22-38 k; per-reader turns (no request FIFOs) make every door fair (32 k). Moving door 4 off VC 0
    changes nothing in Sim. Round-robin request-tree shares (`n11/rrshare.py`) over-starve the same way.
  - **Nothing priced changes this round** (picks unchanged; acceptance n11base = N10's: ab 44 / 8, rc5 7 / 9, rc5d 7 / 9,
    lb 0 / 928, noc 66 / 0 fail, geometry 780 / 0, kargs 7). The lmh_odd pick needs the four terms together: the die's
    clock contour, the in-situ door rate, the write phase and the door-0 gating; each alone moves other measured 1D
    points the wrong way (`n11/chk1d_var.py`: variants gbps / gddr / wn0 / pg / duty). Not the per-door overtake: the
    gdn_in plan-map stall (item 1) appears only in the full program, while P15 (its readers alone, always backlogged:
    the overtake's best case) never stalls. [M; N11]

- **(N11) G33: the 1D DRAM output write phase is the NoC0 doors' write service, not ack latency.** Exabox 236461
  (p01t01, op n11b, flush vs ack-barrier writer A/B, two passes, lean zones; `fp_model/results/n11/exa236461`).
  - Every 1D output write is on NoC0 static VC 1 (tt-metal NOC_UNICAST_WRITE_VC, also the default read request VC).
    Door-router head-of-line (`_noc.hol_waits`, VC 1) predicts < 1 k cycles for every writer (correlation 0.07 with the
    measured first barrier, `n11/wr1d.py`): rejected. Round-robin request-tree shares per door correlate 0.74 (log) with
    the per-core write phase (`n11/wrshare.py`): the north (far) writers are served last.
  - PREDICTION was a door-drain-bound phase once the writer keeps several subblocks in flight (flush instead of an ack
    barrier per subblock, kernel define AMM_OUT_WFLUSH, `_debug` 1D_WFLUSH): -6..-14 us. FALSIFIED: flush gains 0.2-1.1 us
    (lmh_odd ibw 8 124.6 / 124.9 -> 123.4 / 123.9 us, ibw 16 -0.3, ibw 32 -0.5, gdn_inproj bf8 64.6 / 64.8 -> 63.7 / 63.8,
    gdn bf16 / ff2_70b / 5120x8192 -0.2..-0.4; PCC identical): the flush itself waits for the data to leave L1, so the
    writes are injection-bound by the network back-pressure, not by acks. The phase (first packed subblock -> BRISC end)
    is the same either way: lmh_odd ibw 8 / 16 37.5 / 35.7 k cycles (250 pages per door), gdn bf8 19.1 k (130): 150 /
    143 / 147 cycles per 2 KB page per door (13.96 B/clk, +-2.5 %). The busiest NoC0 link (33 flits per page,
    `n11/wrlink.py`) gives 29.0 / 23.9 / 13.7 k: below it. Mechanism behind 147 cycles per door write: open (DM s1's
    205-260 B/clk cap would be 64-79 cycles per door).
  - Decisions: the flushed writer is the 1D default (`_mode1d.out_wflush`, a measured 0.2-1.1 us gain; the in-place
    interleaved weight's writer already did it). The priced write phase (`_mode1d.out_writer`: busiest bank's output
    pages x 2048 / WR_DOOR_BCLK from the first packed subblock, also in lower_bound) is in the code with WR_DOOR_BCLK = 0
    (off): alone it raises every DRAM-output 1D price 9-23 % at the measured clock, because the in1 lockstep (doors at
    CH_SHARED_BCLK 34.8 vs >= 38-41 B/clk in situ; lmh L1 input: the door keeps a 7.1 k-cycle block = >= 39.2 B/clk)
    and the in0 page read (C_PG_DRAM_1 70 = dm_read's probe loop; the in0 sender's loop is 36) over-price by about as
    much. They land together (G34). [M; N11]
- **(N11) G36: p01t01's own contour.** `calibrate_clock` on p01t01 (236461, bf8 LoFi / bf8 HiFi2 / bf16 HiFi2;
  `results/n11/exa236461/contour.json`): with it the 1D LoFi points' model clock is +0.2..+1.5 % of the measured AICLK
  (default contour +1.2..+2.8 %); the bf8 HiFi2 points at ~1.0 GHz stay +3.5..+5.7 %. The clock is solved against the
  model's own span, so the 1D activity form (power_ratio vs 2D's DUTY_POWER) cannot be decided until the cycle terms
  above are right. [M; N11]

- **(R1, port) Weight response flows share a link per router input port, not per flow** (`_cost_bands.channel_rates`,
  `Consts.CH_PORT`, `_noc.portfair`). Found on the R1-4 mispick (mtp_fc M=32 L1 compact, +23 % on p01t01). Probe:
  TTOP p03t08 (R1 job j, `r1_mkx.py` R1_WBANKS: only the masked banks' readers read; activation, compute and output
  skipped), the 20 compact readers by bank. Bank 0's three row-2 readers ((5..7, 2) reading door (0, 11), responses east
  along row 11 then down columns 5-7 through the y wrap) alone 6872 cycles; bank 4's two ((5, 5), (6, 5); door (9, 11),
  responses east along row 11 through x 16 -> 0, i.e. through door 0's router) alone 5302; together 8592 / 6723. During
  the overlap the doors got 29.5 / 28.0 B/clk: halves of row 11 between door 0's injection port and the row input,
  not 3 : 2 by flows. Bank 0 with bank 6 (no shared link) 6899 (unchanged). Port fluid: 7833 / 6839; per-flow max-min:
  7400 / 7400. N1 had found the two rules equal within 3 % on its recorded cases; this layout separates them.
  - Picks: mtp_fc M=32 L1 compact -> aside at anchor 7 (p01t01), mtp_fc M=32 DRAM compact -> non-compact at anchors
    5 / 6; nothing else over the 84 ab67 points. Measured rc7a / R1 (p01t01; p03t08): mtp_fc M=32 L1 6.78 / 6.77
    (8.46 / 8.46, compact on both trees); M=32 DRAM 7.73 / 7.53 (8.52 / 8.45). Offline checks unchanged (ab 43 / 9,
    rc5 7 / 10, lb 0, noc 0 fail, geometry 780 / 0). [M; R1]
  - Planner time: `_noc.portfair` (unchanged, in `_noc` since rc6b) is a 40-step fixed point, ~10 ms per call, and
    channel_rates runs per variant and clock iteration: 15 BANDS plans took 12.9 s instead of 2.4 s, and the kargs
    test's device-free sweep passed its 900 s limit on p01t01 (exabox 236527: 7 errors, all setup timeouts). Now
    `_cost_bands._portfair_cached`: the same fixed point with each link's ports grouped once (`_portfair`, identical
    to `_noc.portfair` on 60 recorded layouts), memoized on (routes, channel caps to 1/256 B/clk); 505 calls over 15
    plans have 37 distinct inputs. 15 plans 3.5 s (+46 % over per-flow max-min); offline kargs 7 passed in 515 s (was
    371 s). To move into `_noc` with N11's port rule (owner N11), which then retires the `CH_PORT` flag.
- **(R1) The four rc6b -> rc7a regressions: mechanisms and fixes** (2026-11-26; `fp_model/R1_HANDOVER.md`). Same-session
  A/B, traced, sustained, public `amm.matmul`, on qb2-120-p01t01 (exabox 236274 / 236342 / 236473) and TTOP qb2-120-p03t08
  (R1 jobs a-g; p02t05 was held by another user for 3 days, so p03t08 is the second die). Harness `fp_model/r1/hw`
  (`run.sh` / `ttop_run.sh`, cases `cases_*.txt`, zoned copies `r1_mkop.py`, experiment copy `r1_mkx.py`).
  - **mtp_fc M=128 DRAM (P2 picked over 2D) and ff1_70b_tp8 M=1 / 8 DRAM (weight ring D 8 picked over resident D 128):
    the resident activation's first multicast.** astream_out issues every read-ahead chunk (ACT_RA, then 4) before its
    first barrier, all from the one BRISC: zones put mtp_fc P2's first A_MC at 6.29 / 6.45 k cycles after four 1.27 k
    chunk issues, ff1's at 8.32 / 9.67 k after four 1.81 k issues (two senders). The model issued one chunk and
    multicast it (~1.9 k / ~2.5 k): mtp_fc P2 priced 12.14 vs 13.53-13.56 measured. For ff1 the late first chunk is
    what costs: a D <= 8 weight ring fills in ~6 k cycles and then waits for the compute's pops, which wait for the
    activation (D 8 span 92.6 k vs D 128 87.8 k cycles; W_READ end max 91.2 k vs 86.5 k). rc7a priced D 8 = D 128
    (64.90) and the 900 KB tie rule picked D 8: 67.23-67.26 vs 64.52 us.
    - Not the request size: wstream's D <= DEPTH ring issues one block per request (piece_end stops at the free part of
      the ring), but a resident strip forced to one-block requests (`r1_mkx.py` R1_WPIECE) runs 64.25 (p03t08) / 65.15
      (p01t01) vs 64.52 with 16 KB pieces. The piece rule is kernel-exact and was tried in the model; it moved prices
      the wrong way (rejected, §3).
    - **Model** (`_cost_bands.res_iter`, `Consts.RES_RISC`): a resident activation's senders run astream_out's loop per
      RISC: loop top, read-ahead while fewer than ACT_AHEAD own chunks are issued and not waited for (each issue the
      compiled page loop, `ring_issue`), on the owner the barrier, the previous multicast's data-left flush and the
      multicast; every other sender waits for the chunk's valid word (senders of one group are serial).
      `C_RES_PRE` 120 / `C_RES_POST` 70 [M] (mtp_fc P2 zones: A_RDBAR start -> A_MC start 110-122, A_RDBAR end -> A_MC
      start 58-70). Resident multicasts at the linked cost (`RES_LINKED`; the ring's W10 s18.4 rule): mtp_fc P2 chunk 1
      left in 1.45 k cycles while the weights still streamed, chunks 2-4 in 1.51-1.58 k, linked 1.60 k, x 1.2 1.92 k.
    - **Kernel: ACT_RA 4 -> 2** (astream_out default; BANDS and the fused MLP, which includes it; ROWS passes its own,
      now always). One chunk's reads stay ahead of each multicast and the first multicast waits two issues, not four.
      Measured (p03t08, same plan, RA 4 -> 2): mtp_fc M=128 P2 13.53 -> 13.32 (RA 1 14.72, RA 3 13.46), ff1 M=1 D 8
      67.23 -> 65.17 (RA 1 64.61), lmh_odd M=1 D 8 74.70 -> 74.07, mtp_fc M=64 9.65 -> 9.34, lmh_odd M=128 89.11 ->
      88.48; k16k M=32 k1 / k2, mtp_fc M=1, k512 M=64, ff1 M=128, ff1 D 128 equal (12 plans, none slower).
      `_mlp`'s exchange price takes `ACT_AHEAD` instead of 4.
  - **k16k M=32 DRAM (P1c1k1 picked over P1c1k2): the single ring sender's page landing.** N3's PAGE_NOC priced the
    activation pages at the issue rate (P7) and cut k1's act_end 50.4 -> 37.4 us; measured k1 44.48-45.21 vs k2
    40.87-40.97. Zones (p03t08): cadence 3757 cycles per 64 KB chunk = issue 1310 + last page landing 1194 after the
    last issue + 143 + multicast 1042 + 92; the model had 3050 (landing 609 = lone read 520 + mean residual). The ring
    of 2 chunks (Da 8, Ga 4) issues chunk c + 1 after chunk c's multicast, so the barrier sees the full landing.
    - **Priced** (`page_terms` third term `PAGE_MAXRES`; `ring_iter` `CRED_LAND`; `C_RING_POST` 143): (1) the barrier
      waits for the LAST page of each bank, each behind a uniform residual of the weight response its channel streams
      (other door, one response at a time): E[max_k (R_k - k cpg)] minus the mean already priced, +60-90 cycles here;
      (2) the members' credit atomics for the chunk reach the owner while its pages land (C_CRED_RET + 10.3 / atomic,
      nrecv 31: a 320-cycle window) and delay the landing by the overlap; (3) C_RING_PRE's part after the barrier
      (credit check, flush, valid set: A_RDBAR end -> A_MC start 136-151) is serial with a landing-bound barrier.
      k16k k1 now 45.66 (44.48 / 45.20 measured), k2 41.87 (40.87 / 40.95): picks k2. L1 input keeps C_PAGE_L1 (its
      fitted landing already covers the window; L1-input k1 landing measured 709 after the last issue vs 361 lone).
    - Open: the modelled cadence is 3552 vs 3757 measured (+205 per chunk unexplained; zone overhead ~60).
  - **900 KB tie rule follows K1's mechanism** (`_bands.l1b_tie`, `_vpref(v, small_first)`). "Ties keep the 900 KB
    shape" came from K1's measured loss of a resident weight next to a RING activation. Where the full shape has no
    such pair (its activation is resident too) the 900 KB twin is the one with the ring, and a ring coupled by credits
    to its slowest member loses: k16k M=64 P1c1k2 Da 8 (900 KB) 47.36-47.42 vs Da 32 43.94-43.96 (both dies), priced
    equal (44.75; the ring's credit stalls of 3.7-4.9 k cycles, zones p03t08, come from the members of the slowest
    weight readers, W_READ end 29-55 k, an unpriced inequality: §4). The rule moves tied picks to the full shape:
    lmh_odd M=1 / 32 DRAM D 128 73.85 vs 74.69, L1 72.35 vs 72.52, M=64 L1 73.39 vs 74.35; attn_70b_tp4 M=32,
    k16k M=1 / 8 equal (p03t08).
  - **attn_70b_tp4 M=64 1D (L1 input): in1 slots 3 instead of 2.** Not the VC map (1D_WVC=0: 42.27 / 42.88), not
    mm_fast.h (rc7a with rc6b's: 42.36), not the kernels at all (rc7a python + rc6b kernels 42.22; rc6b python + rc7a
    kernels 41.28). The plan's `nslot1` differs: with L1 input rc6b priced ns1 2 and 3 equal (40.573) and kept 2; rc7a's
    `strip_hol_cyc` (L1, 1000 cycles per block) exposes 0.07 us of ns1 2's in1 and ns1 3 wins (40.57 vs 40.64).
    Measured (AMM_1D_NS1): ns1 2 41.16 / 40.99, ns1 3 42.43 / 42.93 (p03t08 / p01t01); rc6b forced to 3 42.24 / 42.83;
    DRAM ns1 2 43.08 / 43.02 vs 3 44.38 / 45.38. The device profiler over a sustained traced replay counts the same
    cycles for both (period 56878 vs 57059, +0.3 %; spans 55.2 k), so what turns the third slot into +3 % wall time
    is not in the kernels' cycle counts (candidates: AICLK under the TDP loop, not read: no telemetry; profiler
    perturbation). Not fixed here: `_mode1d` 1D pricing is N10's. Proposed change there: price ns1 3 against 2 with
    this measured loss once its mechanism is found; until then the ranking within a tie should not be decided by a
    0.07 us HOL exposure that the hardware does not show (§4).
  - Checks on the final tree (`fp_model/r1/ab/*_final*`): ab_check 44 / 8 -> 43 / 9, rc5 7 / 9 -> 7 / 10, rc5d 7 / 9 ->
    7 / 10, lb 0 / 928, noc 66 / 0 fail, geometry 780 / 0, kargs 7 passed. The old sweeps ran ACT_RA 4: priced at
    ACT_AHEAD 4 (`r1/final4`) ab_check is 40 / 10. Offline picks over the 84 ab67 points change on 17 (anchor 7) / 18
    (anchor 5). Final A/B, rc6b / rc7a / R1 tree (exabox 236473 p01t01; TTOP p03t08 job g), us:
    ff1_70b_tp8 M=1 DRAM 64.52 / 67.25 / 64.52 (p03t08 64.52 / 67.23 / 64.52); M=8 the same; k16k M=32 40.97 / 45.20 /
    40.93 (40.94 / 44.48 / 40.87); mtp_fc M=128 12.42 / 13.56 / 12.45 (12.54 / 13.52 / 12.58); attn_70b_tp4 M=64 L1
    41.05 / 42.93 / 42.92, with AMM_1D_NS1=2 41.02 (41.19 / 42.42 / 42.42, ns1 2 41.16). Wins kept: k512 M=64 10.54 /
    8.45 / 8.45, mtp_fc M=1 / 8 7.73 / 6.80 / 6.80, M=64 11.12 / 9.66 / 9.34, lmh_odd M=256 145.11 / 126.14 / 126.16
    (p03t08 151.72 / 139.00 / 139.01). Also faster: lmh_odd M=1 DRAM 74.69 -> 73.86, M=64 L1 76.89 -> 75.41, mtp_fc
    M=32 DRAM 7.73 -> 7.53. Slower in that run: mtp_fc M=32 L1 6.78 -> 8.33 (compact picked; fixed by the port rule
    above: 6.77, exabox 236527). PCC unchanged everywhere
    (0.99988-0.99997). Hardware tests with the R1 tree (p01t01): test_automatmul 135 passed, l1s 77, l1room 11. [M; R1]

- **(R2) gdn_inproj M=128 bf16 DRAM +4.6 % / +2.2 % rc7a -> rc7b: R1's tie rule, not ACT_RA. Mechanism: DRAM output
  writes landing in channels whose weight readers still stream** (2026-11-26; `fp_model/R2_HANDOVER.md`). TTOP
  qb2-120-p03t08, R2 jobs a-g (`fp_model/r2/hw`, harness = R1's with `r1_mkx.py` R1_ADEF / R1_SKIP, op copies, zone
  dumps `r2/zdump.py`, per-bank ends `r2/bankcmp.py`, `r2/wov.py`), traced sustained us, same plan structure P1 c3 k1.
  - **Cause.** The plans differ in the activation, not only in ACT_RA: rc7a ties the full shape (activation resident,
    Da 20 = NB) and its 900 KB twin (ring Da 8, 4 slots of Ga 2) at 51.99 and keeps the twin; R1's `l1b_tie` gives the
    tie to the full shape. Same tree (rc7c), plan forced by `AMM_BANDS_L1=900`: HiFi2 resident 52.93 / ring 50.47
    (rc7a 50.49); ACT_RA (`R1_ADEF=ACT_RA=n`) 1 / 2 / 3 / 4 on the resident plan 52.85 / 52.93 / 52.95 / 52.92, ring RA 2 / 4
    50.47 / 50.48: read-ahead plays no part. ff1_8b M=256 (ring Da 8, the +1 % in the p01t01 A/B): rc7a 171.70 / rc7c
    171.02-171.61 / RA 4 171.68 (p03t08), no ACT_RA effect either.
  - **Mechanism** (zone profiles of one traced op, cycles from the first kernel start; resident = full shape):
    - Without output writes (`R1_SKIP=out`) resident and ring are equal: 49.87 / 49.88 us. Without activation reads
      and multicasts as well: 48.66 (the activation's 80 KB per channel = 1.6 k cycles at 46.9 B/clk: 1.21 us).
    - With writes, every bank's last weight reader ends 2.4-3.6 k cycles later in the resident plan than without
      (banks 2-7: 49 pages of 2 KB written into each while its readers streamed, +3.1 k mean = 63 cycles per page;
      banks 0-1: 62 pages, +2.9 k = 47 per page; `r2/wov.py`). Priced as channel time, a page holds the channel like
      a read of its bytes: REQ_A 5 + 2048 / 46.9 = 48.7 cycles (the residual 0-15 cycles per page on banks 2-7 is open:
      a read-write turnaround candidate). The slowest bank's last reader sets the slowest members' compute, so the
      op is +3.06 us (52.93 vs 49.87).
    - The ring defers the writes: its credits hold every member to the slowest member, so the last chunk leaves at
      58.3 k cycles (resident: all chunks by 28.6 k), compute ends at 61 k median (resident 56.5 k) and the writes
      start after banks 2-7 have finished (only banks 0-1 see 64 KB each): +0.59 us over its no-write time.
    - L1 output: no DRAM writes, nothing to defer (`gdn` M=128 L1 49.2-49.6 both trees). HiFi4: resident 59.58-59.65,
      ring 57.95-58.00.
  - **Priced:** `_cost_bands.wr_chan` (Consts `WR_CHAN`): per weight reader, the output tiles written into its bank
    before it ends (each member's tiles spread over the 8 banks; write start = its output start, out_starts), times
    wpt x REQ_A + (tile + zero-half bytes) / channel rate; a member weight-bound at its last block finishes later by
    that, less its slack. First order (overlap from the unshifted timeline). Detail `wr_delay` (max over readers):
    gdn bf16 M=128 HiFi2 2.08 us (measured 3.06 on the op end), HiFi4 1.53. **`WR_CHAN_PRICE` False:** the delay is
    not added to the BANDS end yet. Alone it raises only BANDS prices (qkv4k M=128 and ff2_70b_tp8 M=64 DRAM move to 1D,
    th16 views lose to th32 at M=1 / 8) while `_mode1d` / `_cost2d` do not price their own output writes against
    their weight streams (§4 R2-1).
  - **Tie rule** (`_bands.wr_tie`, with R1's `l1b_tie`): a tie between a full shape with a resident activation and
    its 900 KB ring twin goes to the twin when the full shape's `wr_delay` > 0 and the ring is short, nchunk <= 3 Da / Ga
    (every slot reused at most twice). The ring's other unpriced effect is R1-2's: every slot reuse can hold every member
    behind the slowest one. Measured pairs (p03t08 job f, resident -> ring, us; laps = nchunk Ga / Da): gdn bf16 HiFi2
    52.94 -> 50.48 (2.5), HiFi4 59.65 -> 57.96 (2.5), bf16_hifi4 M=128 49.13 -> 48.93 (3); qkv4k M=128 63.40 -> 67.25 (4),
    ff2_70b_tp8 M=64 68.31 -> 69.81 (7), lmh_odd M=64 76.98 -> 77.01 (8), R1's k16k M=64 43.94 -> 47.4 (4, wr_delay 0).
    The 3-lap bound is these pairs', not priced (§4 R2-2). Picks change on 3 of 300 shape x M x io points at anchors
    6 and 7 (`r2/sweep_picks.py`: gdn_inproj bf16 HiFi2 / HiFi4 M=128 DRAM, bf16_hifi4 M=128 DRAM -> the 900 KB twin),
    0 of R1's 84 ab67 points.
  - **Kernel options measured and not landed (§3):** an output gate in astream_out / wstream (readers count themselves
    at a gate core, which multicasts a go word; writers wait): global (all readers) resident 51.35, ring 51.33, and
    0.06-0.4 us dearer elsewhere (ff1_70b M=1, k16k M=32 / 64, gdn M=64); per bank (8-bit count per bank, a page
    waits for its bank): resident 50.69, ring 50.96, HiFi4 58.30, k16k M=32 41.25 vs 40.87. The ring's own deferral
    (50.47 / 57.95) is better on these plans, so no gate. F3 / N5's chunk-0-first read-ahead (coordinator's pointer)
    is not needed here: ACT_RA moves nothing on these plans.
  - Same die as the A/B, exabox 236902 (qb2-120-p01t01, live tree snapshot), us, rc7a / rc7c (R1) / R2: gdn_inproj
    M=128 bf16 HiFi2 DRAM 50.52 / 52.85 / 50.53, HiFi4 58.84 / 60.18 / 58.81; bf16_hifi4 M=128 - / 50.67 / 50.51;
    qkv4k M=128 - / 65.06 / 65.06 (resident kept). R1's points with R2: mtp_fc M=128 12.44 (2D), ff1_70b_tp8 M=1 / 8
    64.52 / 64.51, k16k M=32 40.93, k16k M=64 43.97, mtp_fc M=32 L1 7.01 (aside, as R1's 6.77: not an R2 pick; open
    R2-4). PCC 0.99988-1.0. Hardware tests on that snapshot: test_automatmul 146 passed, l1s 77, l1room 11, kargs 7
    (742 s). Offline checks = n13c (ab 43 / 9, rc5 7 / 10, rc5d 7 / 10, lb 0 / 928, noc 66 / 0, geometry 780 / 0, kargs 7).
    [M; R2]

- **(N11) P19: readers alone starve every door's far readers; writers alone reproduce the write phase; attn_70b's 3-slot
  loss is not the clock.** Exabox 236486 (p01t01, op n11c; `fp_model/results/n11/exa236486`, `n11/p19_an.py`; probe
  `stream/probes/fp/n11/n11_rd1d.cpp` = the 1D strip read pattern alone, next block right after the barrier;
  `n11_wr1d.cpp` = the 1D output writes alone).
  - lmh_odd's near layout (84 readers), ibw 32, block 0: door 0's readers alone: near (logical rows 3-5) 12-20 k, far
    (rows 0-2) 42-45 k; door 1's alone: near 8-26 k, far (row 1) 41-42 k; all doors: door 1's far readers 92-98 k. So the
    request-tree starvation of far flows (round-robin merges, `rrshare.py`; `_noc.Sim(vc_buf=16)`) is real at every
    door. In the op only door 0's far readers starve (G35): the op's pacing (one block of read-ahead behind compute,
    compute behind the in0 multicast that waits for every receiver) leaves gaps in which the doors serve far flows. The
    rule that decides which doors starve in the op therefore needs the near flows' issue times, i.e. a per-reader
    timeline (open; the lockstep simulate has one reader).
  - Writers alone (no reads, no compute): 84 writers x 24 pages (pcn 3) end at 34.3 k (ack barrier) / 33.4 k (flush); 42
    x 48 (pcn 6) 39.7 / 37.1 k; in the op 35.7 / 37.5 k. The 147-cycle door write is a property of the write burst
    itself, not reads and writes sharing the door (rejected: in lmh ibw 8 the reads end before the first write, and
    writes alone reproduce it). The slowest writers are the far (north) rows again. Mechanism of 137-159 cycles per page
    per door: open.
  - attn_70b_tp4 M=64 ibw 16 (R1-1): measured AICLK 1.347-1.350 GHz for both in1 slot counts (L1 40.92 / 42.88 us, DRAM
    42.93 / 45.30 us for 2 / 3 slots): the 3-slot loss is NOT a clock effect. It is cycles in the steady traced loop
    that a cold profile of one run does not show (R1: +0.3 %). Not priced; no clock-activity change follows from it. [M; N11]

- **(N11) attn_70b_tp4 M=64 ibw 16, in1 slots 3 vs 2: the loss is outside the kernels** (superseded by §2.18 N12: in the
  kernels; the zoned profiles hid it). Exabox 236521 (p01t01,
  `fp_model/results/n11/exa236521`; `n11_pt.py ptrace` = device profiler over a trace of 5 back-to-back calls,
  `n11/tr_gap.py`). Unprofiled trace: L1 40.92 vs 42.85-42.88 us, DRAM 42.93 vs 45.29-45.30 us, AICLK 1.348-1.350 both.
  Profiled traced loop, L1: kernel span (first kernel start -> last BRISC end) 55.2-55.6 k cycles for 2 slots and
  55.3-55.9 k for 3; gap to the next call's firmware start ~1.0-1.1 k for both. So (a) later iterations' in-kernel time:
  +0.3 % at most; (c) the first block: no difference; (b) the whole loss (2.6 k cycles L1, 3.2 k DRAM per call) is
  between programs, and it disappears under the profiler (which waits between programs). Without the profiler the
  2-slot program's wall time equals its kernel span (40.92 us = 55.2 k / 1.35): the next program's launch is hidden;
  with 3 slots it is not. Candidate: the next program's launch (kernel config / CB setup) cannot overlap the running one
  for the 3-slot program; not identified, not priced. DRAM 3 slots also shows overlapping consecutive calls (next
  firmware start before the previous end on some cores) and +1.2 k span variance. [M; N11]

- **(N11) P20: no kernel-config-size launch threshold (rejected).** Hypothesis from tt-metal's dispatcher
  (`WorkerConfigBufferMgr::reserve` syncs on the running program when the 69 KB Tensix kernel-config ring cannot hold the
  next program's config: rt args + semaphores + CB config + kernel text): a back-to-back loop loses launch overlap above
  ~half the ring. Exabox 236548 (p01t01, `fp_model/n11/hw/p20.py`, kernel `stream/probes/fp/n11/n11_cfg.cpp`: a 40 k-cycle
  spin on every core with 0-48 KB of never-executed nops in its text, 10-call trace): 31.017 -> 31.099 us per call over
  the whole range (+0.08 us, no step). The attn_70b 1D kernels are small anyway (JIT ELFs: mm2d_compute 8.6 KB for the 3
  TRISCs, data-movement kernels 0.75-2.5 KB; out/elf.json). So the 3-slot loss (2.6 k cycles L1 / 3.2 k DRAM per call,
  outside the kernel spans and hidden by the profiler's inter-program wait) is not the config ring; remeasured 40.91 /
  42.86 us at 1.349 / 1.350 GHz. Open: what the 3-slot program leaves for the next launch to wait on (candidates:
  outstanding NoC transactions or semaphore state at kernel end that the dispatcher's completion wait covers; a probe
  that ends the 3-slot writer with an explicit read barrier / flush would split it). [M; N11]

- **(N12) attn_70b_tp4 M=64 ibw 16, in1 slots 3 vs 2: the loss is in the kernels, from the in1 CB depth; the zoned
  profiles hid it.** TTOP qb2-120-p03t08, probes P21-P27 (`fp_model/n12`, N12_HANDOVER.md; experiment copy
  `n12/hw/n12_mkx.py`, harness `n12/hw/ttop_run.sh`).
  - Traced us (kcycles at the measured 1.346-1.348 GHz), L1 / DRAM: 2 slots 41.07 (55.3) / 42.99 (57.9); 3 slots 42.34
    (57.0) / 44.32 (59.7); the 2-slot kernel with a 3-block in1 CB 42.20 / 44.20, 4- and 5-block CBs 42.20 / 42.13;
    2 slots + a 34 KB unused CB (same L1 total) 41.07; any CB address shift (pad before CB 0, between CB 0 / 1, between
    CB 1 / 4: 17-68 KB) 41.06-41.07; 3 slots + a full NoC barrier at the writer end 42.38; 2 slots + 1 KB kernel text
    41.09. So the loss follows the in1 CB depth (>= 3 blocks), not the 3-slot code path, the L1 total, the CB
    addresses, the end state or the kernel size.
  - A profile with no in-kernel zones (`n12_bare.py`) shows it in the kernel span: steady period L1 54.8 k (2 slots) vs
    55.9-56.0 k (3), DRAM 56.7-57.0 k vs 58.5-59.1 k. N11's and R1's profiles used zones (C_WAIT0/1 on the TRISCs, R_BAR
    on BRISC): they slow the 2-slot program by ~1 k cycles to the 3-slot program's span. Any small perturbation does the
    same (N12_TS stamps: 2 slots +1.2 k, 3 slots +0.6 k). Rule: zoned device profiles cannot decide differences of
    1-2 k cycles; use the stamp copy (wall clock per block event in L1, copied out at kernel end, no profiler).
  - Mechanism (N12_TS stamps, P23): every block is in0-paced (sender read + multicast, 3.03 k cycles) and every door
    serves 4 readers x 34.8 KB per block (~3.0 k at the GDDR rate): the doors are saturated. With a 3+ block CB the
    near readers of a door (request-tree shares 1/2, 1/4) read their next block while the last-merging reader (1/8;
    door 4's (11, 11), 15 request hops round row 11) still waits for this one; it falls 0.5-1.1 k behind the in0
    multicast from block 3 (2 slots: always ahead) and its last block delays its compute end and the call (+0.9 k).
    Priced (`_mode1d.readahead_steal`, `_noc.rr_shares`): the door serves the part (1 - n s) of the other readers'
    next block ahead of its last-merging reader (share s, n readers) when the reader is door-paced: 0.5 x 3 x 34.8 KB
    / 46 B/clk = 1.13 k (measured lag 1.1 k). It is in the combined N11 path only (`_mode1d.N11`): with CH_SHARED_BCLK
    the model sees door-paced readers where the hardware is compute-paced (bf16_hifi4 3072x3072 M=256 L1 1D ibw 8 amm:
    3 slots priced +1.5 us, measured equal 73.32 / 73.32 us; with it on, the planner picked ibw 12 tt, measured 75.14,
    P27). With N11 on, both attn_70b points and bf16_hifi4 rank right (attn ns1 2 < 3 L1 / DRAM: +0.47 / +0.81 us
    priced, +1.27 / +1.33 measured; bf16_hifi4 ns1 2 = 3, ibw 8 amm < ibw 12 tt). With N11 off nothing priced changes
    (0 of 84 ab67 / 462 rc7a-sweep picks). The attn_70b M=64 pick stays ns1 3 until the combined path lands. [M; N12]
  - Launch between traced calls (stamps of 16 consecutive calls, P26): every core starts call i+1 1.1-1.4 k cycles
    after the LAST core ends call i (a global barrier); the profiler build instead restarts each core 1.4 k after its
    own end (consecutive calls overlap up to 2.4 k cycles: a profiler-build artifact). Each `execute_trace` replay
    boundary costs ~25 k cycles (18 us) on top: 2.5 k per call in the 10-call trace of the timing protocol. OVH_A (1.5
    us, 20-op traces, MEAS_dm s6) therefore holds ~0.9 us of replay amortisation; per-call launch alone is ~1 us.
    Not re-priced yet (§4 N12-3).
- **(N12) One link-sharing rule for the weight responses: `_noc.portfair`.** `_cost_bands.channel_rates` calls
  `_noc.portfair` (round robin between a router output's input ports, then between one port's flows; R1's fast
  fixed point moved into `_noc`, identical prices); the `Consts.CH_PORT` flag and the max-min branch are removed.
  `_noc.rr_shares` (the request-tree round-robin shares) is the door rule's request side, used by `_mode1d`.
  - Tested, not landed: a router output fed by a DRAM door's own injection and another port carries 57.5 B/clk, not 64
    (LINK_B2). It reconciles R1 job j (banks 0 + 4 on row 11: 29.5 / 28.0 measured, 28.75 each priced) and N11's P19
    b04 (door 0 priced 57.5 - 0.48 x 46.9 = 35.9 vs 36.6 / 37.4; door 4's through demand is below half, so it is not
    slowed: 46.9 vs 44.2 / 44.6; plain port-fair 42.4). The asymmetry is port-fair with unequal demands, not a
    separate rule. On p03t08 it moves mtp_fc M=32 L1 from compact (8.46 us) to P1c1k2 onerect, measured 7.63 (aside
    7.19 is still priced 8.52, above both: §4 N12-2). But it ranks 12 more ab_check pairs wrong (43 -> 55): compact
    mtp_fc / tiny M=1-32 DRAM and qsa_kv / router / shared_fused on the old sweeps' p03t06 (harvest assumed, not
    recorded), where compact measured fastest. [M; N12]

- **(N13) gdn_inproj M=256: the loss to tt-metal was the `blind` placement's shared response links; ties between
  placements now go to the one whose reads leave their doors soonest through the routes (`_mode1d._pref`,
  `door_fluid`, `_noc.portfair_finish`).** `fp_model/N13_HANDOVER.md`, tools `fp_model/n13/`, TTOP qb2-120-p03t08.
  - Reproduced on p03t08 (the rc7b sweep's loss was p04t04): gdn_inproj bf16 HiFi2 M=256, 1D 65 cores pcn 2, traced,
    L1 / DRAM: amm `blind` (ibw 8 / 16) 68.84 / 74.94 us vs tt-metal `1d_in0 g11x6 ibw10 sb2x2` 65.5 / 71.92 (1.051 /
    1.042; p04t04 1.073 / 1.079). Not tt's sub 2x2 (amm 2x2 68.83 L1, 73.27 DRAM), not ibw (L1 4 / 8 / 10 / 16 / 20:
    68.3 / 68.8 / 69.9 / 72.0 / 74.3), not the in0 sender (amm 69.8), not the VC map (1D_WVC=0 69.41), not the clock
    (AICLK measured per run: tt 1.245, amm 1.29). `near` (each slice on the free core fewest NoC0 hops from its
    door), priced the same 71.03 / 75.93 and lost the tie to `blind`: L1 60.16 (tt sender) / 57.12 (amm sender), DRAM
    64.01 (ibw 16) / 62.58 (amm ibw 16): 8-13 % under tt-metal.
  - Mechanism (N12_TS stamps, `n13/tsblk.py`; times in k cycles from the first kernel start). `blind`: doors 0 and 1
    hold 17 of the 130 columns (the others 16) and their last reader lands block k at 8.7, 17.1, 26.0 ... 78.8: 7.8 k
    per ibw 8 block = 278 KB at 35.3 B/clk, while the 16-column doors finish at ~7.3 k and the in0 multicast is ready
    every ~7.4 k: door 0 / 1 gate every block. Their responses share links with other doors' responses (one door alone
    reads at 46.6-46.9 B/clk = the GDDR channel, P30). `near`: every door lands 0.5-1.5 k before the in0 multicast:
    the program is in0-paced (~6.5 k per 64-page L1 block, stamped). Readers alone (P30, the strip read pattern without
    compute): blind 81.2 k, near 74.9 k, tt-metal's interleaved read 70.4 k (65 readers per door, ~37.8 B/clk per
    door): in the program `near` gains more than alone (pacing leaves the doors gaps).
  - Decision (landed): the route-blind price (CH_SHARED_BCLK) is unchanged; ties among equal prices go, after the
    tt sender and 2 in1 slots, to the placement with the smaller `door_fluid` block (every (core, segment) read of one
    K row a flow from its door on its NoC0 route, each bank's GDDR channel a pseudo-link at 47 B/clk with REQ_A per
    request, `_noc.portfair` rates recomputed as flows land: `portfair_finish`). It changes only placements the price
    cannot tell apart: 1 of 144 / 0 of 147 / 2 of 171 rc7b picks (parts 1-3, dies p01t01 / p01t01 / p04t04), 6 of 462
    rc7a (p02t05), all blind -> near. Measured on p03t08 (same config, blind / near, us): gdn_inproj M=256 L1 68.84 /
    60.16, DRAM 74.94 / 64.01; lmh_odd M=256 DRAM ibw 32 138.32 / 113.95, L1 105.57 / 97.70; bf16_hifi4 3072^2 M=256
    L1 73.33 / 71.99; ff1_8b M=512 L1 249.16 / 249.20. Checks = n12b (ab 43 / 9, rc5 7 / 10, rc5d 7 / 10, lb 0, noc
    66 / 0, geo 780 / 0, kargs 7); planning +6 %. [M; N13]
  - Tested, not landed (§3): `door_fluid` as the 1D in1 price itself (`_mode1d.DOOR_FLUID`, False), with or without the
    N11 terms. At the measured clock it prices the traced 1D records at mean |error| 7.1 % (N11 off) / 5.5 % (N11 on)
    vs 9.0 % today, and on p03t08 its 33 changed rc7b picks total -3.3 %, but 10 of them are slower (M = 64-128 BANDS ->
    1D near / blind: gdn_out M=64 L1 11.49 -> 15.15, k512 M=64 / 128 L1 +14 / +11 %, ff1_70b_tp8 M=128 DRAM +8.6 %,
    ff1_8b M=256 DRAM +8.7 %, qkv4k M=128 L1 +9 %, qsa_merged M=128 L1 +10 %): where the strip readers are door-bound
    (small M) the all-flows-at-once fluid is optimistic. A door streams one response at a time (K_RESP = 1, §2.18 N2):
    with one flow per door on the network (`n13/kresp.py`, the current flow drawn by bytes) W2's readers-alone
    layouts (p04t03, 83) price at measured / priced 1.02 blind, 1.18 near, 1.06 rows (fluid 1.21 / 1.40 / 1.10) and
    P30 blind 83 k (81.2 measured); but in the program that serial form over-prices (median -7.9 %): the in-op door is
    between the two (§4 N13-1).
- **(N13) The argument-table store no longer grows under the caller's L1 tensors (`_dispatch.ArgArena._chunk`).**
  rc7b sweep part 1 (p01t01): ff1_8b bf8 LoFi M=512 with L1 I/O, the sweep's direct call ran 1D [11, 7] ibw 8 (276.77
  us) and the next, public call ran 2D [11, 8] chunks 2 (295.24); rc6b / rc7a ran 1D twice. No price moved (rc7a,
  rc7b, live price 1D 241.87 / 2D 247.98 at p01t01): the pick follows the CB room, 1D ibw 8 needs >= 1200 KB (below it
  the 1D candidates price 249.2 > 2D 248.0). The table store grows by doubling chunks allocated on first use; L1 is
  allocated top-down, so a chunk made while the caller holds an L1 tensor lands below it and takes that much from
  every later program's CB region, never freed. P32 (p03t08, rc7b op): store filled to 32 KB, a 32 KB caller tensor
  held: the next program's 32 KB chunk landed under it (lowest L1 1395584 -> 1362816), the L1 call's room fell to
  1152 KB and it planned 2D; same die forced, L1 I/O: 1D 249.17 / 2D 275.44 us. Fixed: a chunk that would land below a
  caller buffer (allocator view before / after) is freed and that table stays per-core runtime args (host launch time
  only, as when the store is full); P32 on the fixed op: no chunk under the tensor, lowest L1 unchanged. Price check:
  the 2D chunked plan is priced 247.98 against 275.44 measured here (295.24 on p01t01): §4 N13-2. [M; N13]
  - **(X7, 2026-11-26) rc7c: the refused growth chunk exposed a dead path and a device cost.** rc7c (= rc7b + N13)
    failed 6 / 36 CCL tests on 27250736 (X6 queue, p02t05): 5 hangs (RS fused / priced, multichunk) and garbage in the
    traced test. Reproduced on p01t01 (exabox 236994, `x7/res/bisect_*.txt`, 11 failing-set cases each): rc7c_op 5 / 11
    (the same 6 fail), rc7b_op 11 / 11, rc7c_op with rc7b's `_dispatch.py` 11 / 11. Mechanism, two parts:
    - The collectives' tables refused: the mesh's first chunk (1 KB) is too small for one fused program's per-die
      tables, and its growth chunk comes after the CCL's global semaphores (L1 buffers: "caller" blocks), so N13
      freed it and the kernels stayed on per-core args, i.e. `MeshLauncher`'s MeshProgramDescriptor path.
    - That path never ran correctly: `MeshProgramDescriptor.__setitem__` stores a COPY of each die's
      ProgramDescriptor (ttnn program_descriptors.cpp, `mesh_programs.emplace_back(key, value)`, both trees), and
      MeshLauncher built it once, so its per-call patches (io addresses in per-core args and in the table kernels'
      common args) never reached a launch: every call after the first used the first call's x / out addresses (stale
      reads, writes into freed buffers; the RS gates then never open: hangs). Before N13 it ran only with ARGTAB=0 or a
      full store, which no CCL test did. Fix: `MeshLauncher._mesh_prog()` rebuilds the descriptor from the patched
      per-die ones whenever the io addresses change (host time on that path only).
    - And not free on device: in a traced replay the dispatcher re-sends every per-core arg on every launch, so a
      refused table costs device time (vstt rc7b -> rc7c, same BANDS plans: tiny bf8 M=1 L1 4.54 -> 5.43 us, router
      bf16 M=1 7.38 -> 7.65). N13's "host launch time only" was wrong for traced use.
    - Fix of the cause: the store is made before the caller's tensors exist and big enough not to grow. First chunk
      `ARENA_KB0` 1 -> 16 KB per core (always kept, never refused); `reserve(device, kb)` is called by every
      prepare_weight and by prepare_ag_weight / prepare_rs_weight with `ARENA_CCL_KB` = 32 (model load: L1 empty, so
      the store sits at the top of L1). Growth past it keeps N13's rule. Store use measured per vstt process
      (one shape, M 1..4096, DRAM + L1 tracks, `x7/out27/12_vstt.log`): 6.2-6.9 KB used of 16 held, 0 refused (rc7b:
      grew 1 -> 8 KB in 4 chunks; rc7c: 4 chunks too, the later ones refused).
    - Verified, same die (p01t01), sweep_same.py --api --l1-mb 24 (amm only), rc7b / rc7c / fixed, us: tiny M=1 L1
      tiny-thread 4.49 / 5.84 / 4.49 (api_v5_l1 4.58 all), router bf16 M=1 L1 7.34 / 7.64 / 7.33, ff1_8b M=512 L1 1D
      271.8 / 270.0 / 268.6 (api; direct 271.2 / 269.7 / 269.7; still 1D: the 16 KB store leaves the 1D plan's 1200 KB).
      CCL tests on the fix: 38 / 38 (36 + `test_ccl_per_core_args[argtab0, mixed]`: every kernel / every other
      kernel on per-core args, io moved between 3 calls, then a traced replay), `x7/res/ccl_t27_fix.txt`.

- **(NOC, 2026-11-26) Door and kernel-rule audit; guards.** Static audit of every kernel and builder (tools and
  outputs `fp_model/noc/`: `audit_mc.py`, `audit_trid.py`, `guards/check_guards.py`).
  - DRAM addressing: every DRAM access is by bank id (`get_noc_addr_from_bank_id` with the issuing kernel's NoC, or a
    TensorAccessor) from a kernel whose NoC is that of its role (BANDS / L1S: wstream RISCV_1 noc_w, astream_out
    RISCV_0 noc_a, noc_a != noc_w by `noc_pair`; 1D / 2D: in1 RISCV_0 NoC0, in0 RISCV_1 NoC1, writers per role; ROWS:
    per part (NoC0 / NoC1 complementary); MLP: phase A's configs, F2's noc_a check; CCL: reader / writer configs,
    swapped as a pair). D1-D3 hold everywhere except the fabric headers (§1.1 NOC bullet; fixed by X7, §2.17.X7). No kernel targets a DRAM
    tile by raw coordinates: wstream's raw-xy source mode is never built (src_mode 0 always), and every other raw-xy
    target (credits, semaphores, partners, shard / stash reads, multicast corners) comes from `probe_coords` or
    `worker_core_from_logical_core`.
  - VCs: request VCs 0-3 only (`bank & 3`, AMM_IN1_VCMAP masked to 2 bits); tt-metal's multicast VC 4 and dispatch VC 5
    are never pinned. [TM dataflow_api_common.h:62-64]
  - K5 / K6 (path-reserved trees on one NoC): 2D rows / columns, 1D and ROWS rectangles are disjoint by construction;
    the 238 BANDS picks of the rc7b sweep (DRAM and L1 I/O) have no two concurrently multicasting groups whose
    reserved links overlap (`audit_mc.py`: 72 multi-group plans, 0 overlaps). Not enforced: the planner prices
    overlapping groups (`mc_resources`) rather than refusing them.
  - K2 as built: reads are issued after the closing (unlinked) packet of a linked run has been issued, not after it
    has been flushed (astream_out's post-multicast read-ahead and resident loop top, wdist RA 0). The hang (NOC-28, W6)
    was reads between linked packets; the built form has run without a hang on every BANDS / ROWS test. §1.2's
    "flushed" wording is stricter than the kernels.
  - Per-transaction-id outstanding count is 8 bits (tt-metal NOC_MAX_TRANSACTION_ID_COUNT 255; its own trid reads
    throttle at 128; ttsim: > 255 NonContractual). One in0 K block is issued under one trid: rc7b picks reach 256 pages
    (lmh_odd M=256 DRAM 1D, Mt 8 x ibw 32), 224 (k16k M=2048 L1 2D), BANDS chunks <= 32. Only a wrap at 256 in flight
    at once would matter (the issue loop and responses keep far fewer in flight); not guarded (it would change a pick).
  - regen's NoC1 rules (Galaxy, own firmware, mechanism unknown: NoC1 DRAM reads beside NoC1 multicasts of the same
    blocks wedged a chip ~1 in 7 long prefills; no bulk NoC1 reads while NoC1 carries DRAM writes) are not followed:
    the 1D / 2D in0 senders and BANDS noswap activation senders read DRAM on NoC1 and multicast on NoC1, and BANDS
    noswap / 2D interior writes go out on NoC1. No QB2 hang has been traced to it; it is a risk for Galaxy.
    [regen-glx notes/qwen-27b-worklist.md "No bulk DRAM reads on NoC 1", "TT_FW_PF_INPUT_NOC"]
  - DRAM request VCs vs regen-spec D31 (provisional: every DRAM unicast on static VC 1). Basis: BH-76 (SYS-592's
    trigger is one NoC reaching a bank through 2-3 tiles with reads and writes on different VCs; its stated
    workarounds are one tile per NoC, the same VC for reads and writes, or NoC0 only) and one silicon run (P300b, fw
    19.6: ~100 cores reading and writing all banks on NoC1 wedged NoC1 4 of 4 runs on DYNAMIC VCs, clean 4811 s on
    static VC 1). The evidence separates dynamic from static; VC numbers other than 1 were not tested (ttsim-private
    #1254 asks). Every automatmul DRAM request is STATIC (tt-metal's read / write paths set NOC_CMD_VC_STATIC: reads
    default VC 1, writes NOC_UNICAST_WRITE_VC 1; wstream and the 1D strips VC bank & 3; the fabric EDM's local writes
    static VC 2 + link % 2), and with D1 met every NoC reaches a bank through one tile, so BH-76's multi-tile trigger
    cannot form: the bank & 3 map is not a proven hang risk and stays (mainline's DRAM-sharded reader and its fabric
    also pin non-1 VCs). The exception is the fabric-header door violation (§1.1 NOC): there one NoC (NoC1) reaches a
    bank through two tiles with reads (VC 1) and EDM writes (VC 2 / 3) on different VCs, which is BH-76's stated trigger
    exactly; that raises that fix's priority. BSM2 (2026-11-27): BANDS' astream_out now writes a DRAM output's banks 4-7 on static
    VC 3 on NoC1 (AMM_OUT_WVC, as `amm_out_r1.h`): still one tile per NoC per bank (its NoC1 door) and static VCs, so
    outside BH-76's stated trigger and the P300b evidence (dynamic vs static), and the pattern N15's suites, W1 / P41
    and exabox 239279's tests ran clean; untested on Galaxy, where regen's provisional D31 says static VC 1. Read-after-write on one VC (WH DRAMTile § Ordering: a read waits for the
    outstanding writes' acks on its VC; no BH page) is a cost, not a hang: banks 1 / 5's strip reads (VC 1) and every
    default-VC read (2D in1, ROWS, in0 pages) share VC 1 with the output writes on the same NoC at the same doors in
    1D (NoC0 reads and writes), 2D (row 0 / column 0 NoC0 writers) and ROWS; not priced, unmeasured (SRC_AUDIT W-5).
    [contract.md D31, A7; notes.md "Static VCs on hot traffic"; TM noc_nonblocking_api.h:564, 624, 1431-1436;
    erisc_datamover_builder.hpp:248, compute_mesh_router_builder.cpp:841; SRC_AUDIT W-5, W-9; NOC]
  - Guards added (`_guards.py`, once per built program, never per call): `check_program` from `_dispatch.Launcher` /
    `MeshLauncher` (every op program and every die of a mesh program): no core with two data-movement kernels on one
    NoC (K1) or one RISC, no dynamic NoC (K4); `check_coords` from `_hw.probe_coords`: every worker's NoC0 and NoC1
    coordinates equal (the builders address NoC1 targets with NoC0 coordinates) and inside the Tensix area (rows 2-11,
    not columns 0 / 8 / 9). Checked device-free through test_automatmul_kargs.py's recording ttnn: kargs QUICK 7 passed;
    75 recorded programs / 272 DM kernels resolved, 0 fired; injected K1, K4, NoC1 != NoC0 and DRAM-column coordinates
    raise. [NOC]
- **(NOC) Contention of the rc7b picks: none at the priced average rates; bursts on the DRAM-column NoC1 links (2D
  in0) and on row 11 (2D in1); the placements are the best legal ones, and side-banked strips are rejected on
  silicon.** Tools `fp_model/noc/` (`cont.py`: every rc7b DRAM pick replanned on its die, streams routed, port-fair over
  all flows with channel pseudo-links; `alt2d.py`, `side2d.py`, `runb.py`; report `fp_model/NOC_REPORT.md`).
  - Average load: 0 of 250 picks offer > 64 B/clk to any link (busiest 55 B/clk, 2D); `portfair` gives every stream its
    priced rate. BANDS: weight banks at the channel rate in 114 / 120 picks; removing the response routes changes the
    price > 1 % in 16 (max 6 %, tiny M=64 P2 forwards; qsa_kv / shared_fused / router / k512 decode 1.5-3 %).
  - Bursts (one K block issued at once, `portfair_finish`, routed vs channel-only): 2D in0 pages 1.21-2.09x (median
    1.68) of contention-free: west doors' NoC1 responses climb x 0, east doors' x 9, several doors per link. The same
    route model gives the MEAS_dm s5 column-0 cap's structure (10 rows 213 vs 8 rows 177 B/clk; measured 177-182 /
    164; a second reader column adds nothing; AICLK-invariant), so the column links are part of C1, not only a door
    page rate; the 10-20 % left is open. Exposed only in 24 narrow-N picks (priced via C1 / door balance). No legal
    alternative removes it (east senders: same column links; NoC0 reads: 1.7x worse and K1).
  - 2D in1: bank 0's door (0,11) and bank 4's (9,11) share row 11 (bank 4's west-bound responses enter (0,11)->(1,11)
    with bank 0's injection): the fluid puts bank 0 last in every 2D block, median 1.10x (max 1.61x).
  - **Rejected (§3): side-banked strip columns** (bank-major, order 0 1 2 3 5 6 7 4, so neither row-11 stream crosses
    the DRAM column). The fluid predicted the exposed in1 of in1-bound picks gone (ff1_70b_tp8 / ff2_8b / lm_head M=256
    29 / 33 / 19 us). TTOP p03t08, same plans, two passes (`noc/hw`, experiment switch AMM_NOC_SIDE in a copy):
    ff1_70b_tp8 M=256 132.5 / 133.8 -> 143.1 / 143.8 us, ff2_8b M=256 136.8 / 137.2 -> 146.8 / 147.3, lm_head M=256
    96.5 / 96.5 -> 102.2 / 102.3, ff2_70b_tp8 M=512 148.5 / 148.6 -> 148.7 / 149.3, ff1_8b M=512 (2 N chunks: each chunk
    reaches 4 banks) 285.9 / 286.3 -> 381.5 / 381.3; PCC equal. Mechanism: bank-major columns leave each door one or two
    readers, each issuing ~one request per 50 cycles (MEAS_dm s2 run B), so the doors idle; the all-issued-at-once
    fluid lacks reader issue and over-states link relief. The bank-interleaved layout stays; row 11 is fixed only by
    the relocated DRAM table (firmware + tt-metal #56272).
  - 1D: every pick's placement (rows / near) has no strip-read link sharing (routed = free); blind would cost 1.00-1.29x
    per block (N13 measured near 8-18 % faster). [NOC]

- **(CLK, 2026-11-26) G33: the 1D write phase is door-paced on shared links; 1D DRAM-output writes moved to NoC1.**
  - Probe W1 (SRC's `fp_model/src/hw/p_src_wr.py`, lmh_odd's 84 writers alone, Mt 8 x Nt 250, near layout, flushed)
    replicated on TTOP qb2-120-p03t08 (`fp_model/clk/out/w1_p03t08`): cycles per 2 KB page per door, 250 pages per
    door: NoC0 all doors 140.9 (35.2 k cycles; again 140.7), NoC1 all doors 80.5 (20.1 k), NoC0 one door alone
    45.6-46.0 (banks 0 / 2 / 5: 11.4-11.5 k = the door alone: 44.7 B/clk), NoC1 bank 0 alone 45.7, NoC0 the four west
    doors 129.6 (32.4 k: 63.2 B/clk for four doors, one link's worth). So the door is not slow alone; the path is.
    SRC's own W1, exabox 236954 on qb2-120-p01t01 (`fp_model/clk/out/w1_exa236954`): NoC0 all 135.6 / 136.6, NoC1 all
    78.1, one door 45.7-45.8 (NoC1 bank 0: 46.3), west four 128.0 (64.0 B/clk). Same on both dies.
  - Mechanism: every write is one 33-flit packet on static VC 1. NoC0 (E then S) brings all writes for a DRAM
    column's 4 doors down that column's southbound links; NoC1 (N then W) brings them along the door's row, where
    tt-metal's NoC1 doors sit two per row (x = 0 and 9 in rows 1, 4, 7, 10). A door ingests 2 KB per 45.8 cycles,
    slower than a link (33), so the path backs up; a blocked packet's 33 flits span more than one 16-flit VC buffer
    and hold every link behind it (wormhole, one VC: no overtaking), so a link passes one page per door time whatever
    door it goes to. Write phase = max(busiest link's pages, busiest door's pages) x 2048 B / WR_DOOR_GBPS (60.4 GB/s,
    the door alone, on the GDDR clock). W1 (`fp_model/clk/w1_links.py`, `wr_paced.py`): NoC0 all 728 pages on
    (0,8)->(0,9): 33.3 k vs 35.2 k measured (-5 %); NoC0 west: the same link, 33.3 vs 32.4 (+3 %); NoC1: 382 pages on
    (1,10)->(0,10) (doors 1 and 5): 17.5 vs 20.1 (-13 %); one door 11.45 vs 11.46. The link count at 33 cycles per page
    (24.0 / 12.6 k) is far below. p01t01 (its harvest): NoC0 724 pages 33.2 k vs 33.9 k (-2 %), west 33.2 vs 32.0
    (+4 %), NoC1 406 pages 18.6 vs 19.5 (-5 %): the link is not the limit, the door's pace on a shared link is (WH DRAMTile.md
    "Performance": data leaves L1 at link rate but enters DRAM at channel rate and fills the buffers along the path;
    NoC0 random writes contend in the DRAM columns). [M; D]
  - Kernel (landed): for a DRAM output the 1D writes run on the in0 RISC (RISCV_1, NoC1) after its in0 loop
    (`kernels/amm_out_r1.h`; wrappers `in0r_wr.cpp`, `in0s_wr.cpp`, `in0s_tt_wr.cpp` rename the included kernel's
    kernel_main, bodies untouched; `mm2d_in1_sender_writer.cpp` skips its writer under AMM_OUT_R1). K1: RISCV_0 keeps
    NoC0 for the in1 reads, RISCV_1 already owns NoC1. K2: the sender core's writes follow its last multicast, whose
    flag has left. Doors: bank-id addressing on NoC1 takes the bank's NoC1 door (D2). `_mode1d.out_noc1`; debug hook
    `1D_WNOC=0|1` for A/B. Test: test_automatmul_1d.py 82 passed (p03t08).
  - Measured, same die, interleaved, traced (p03t08, `fp_model/clk/out/w1b`; AICLK measured): lmh_odd M=256 DRAM
    114.17 / 114.24 / 114.33 -> 105.07 / 105.11 / 105.31 us (-8.0 %; 148.6 k -> 132.5 k cycles: -16.1 k, the paced
    model's -15.8 k), ff2_70b_tp8 M=256 97.25 -> 88.34 (-9.2 %; -15.1 k cycles vs -15.4 k), gdn_inproj bf16 M=256
    64.26 -> 60.89 (-5.2 %; -5.9 k vs -9.8 k: part of the NoC0 phase hides behind the late cores' compute), lmh_odd
    M=128 87.37 -> 85.63 (-2.0 %), L1 output lmh_odd M=256 98.64 -> 97.74 (-0.9 %). PCC identical. The clock drops
    1.300 -> 1.261 GHz as the same work runs in less time (TDP).
  - Price (in code, OFF: `_mode1d.WR_PACED`): a DRAM-output 1D plan with its geometry pays the writer's issue per flushed
    subblock and the paced phase (`write_link_pages` on the writer's NoC) from its first packed subblock, instead of
    MEAS_dm s1's writer table, which carried NoC0's write time per subblock. Replaces N11's WR_DOOR_BCLK (146.7 cycles
    per page per door, an effective constant) in the N11 path too. Old NoC0 records (`n11/chk1d.py`, 42 traced 1D
    points, 1D_WNOC=0): mean error -4.1 % -> +0.3 %, median |err| 3.2 -> 4.7 %. p03t08 A/B (`fp_model/clk/wr_var.py`):
    NoC0 -> NoC1 priced -9.7 / -9.4 / -5.5 / -7.0 us for lmh_odd / ff2_70b_tp8 / gdn_inproj bf16 M=256 / lmh_odd M=128
    vs -9.1 / -8.9 / -3.4 / -1.7 measured. Off because on it moves 6 rc7b picks from BANDS to 1D at M = 64 / 128 DRAM
    that measure 1.5-14 % slower (sq4k M=128 42.66 -> 48.64 us, qsa_qg M=64 20.29 -> 22.64; `fp_model/clk/out/pk1`),
    and not through the write phase: there NoC0 and NoC1 writers measure the same (sq4k M=128 48.51 / 48.66, qsa_qg
    M=64 22.54 / 22.64, sq4k M=64 41.37 / 41.45; `out/sm1`): the 1D price is 4-9 % under at M <= 128 with either
    write form, and the writer table's extra 0.5-1.6 us hid it (§4 CLK-4). On, it also found lm_head bf8 HiFi2 M=256
    DRAM as 1D: 79.98 us vs the 2D pick's 96.94 (-17.5 %), which the planner misses while 1D is over-priced at M=256
    (G34). [M; CLK]
  - 2D writers alone (`fp_model/clk/hw/p_wr2d.py`, `out/wr2d`, p03t08, flushed): ff1_8b's M chunk (Mt 32, Nt 448, 11x10)
    NoC0 227.7 k, NoC1 130.5 k, program_2d's assignment (row 0 / column 0 on NoC0, interior NoC1) 105.4 k cycles;
    paced (both NoCs' links, each bank's two doors on one channel) 236.0 / 127.5 / 98.7 k (+4 / -2 / -6 %); Mt 8 x Nt
    248: 33.9 / 19.1 / 15.8 k vs 32.7 / 17.6 / 13.8; Mt 16 x Nt 128: 35.5 / 22.0 / 17.5 vs 33.7 / 18.3 / 14.1. The
    mechanism holds on 2D layouts (-19..+4 %, short bursts under), and 2D's split beats all-NoC1 by 19-28 %: 2D keeps it.
  - Other modes: 2D already writes on NoC1 from every interior core (row 0 and column 0 on NoC0, §2.4); ROWS writes
    from astream_out, mostly NoC0, spread over the whole run; BANDS outputs are small. See §4 CLK-2.

- **(N14, 2026-11-26) CLK-4 closed: the combined N11 path is the only 1D price, with the in-program door (K_RESP = 2
  responses per door), the receivers' credit chain, the tt sender's L1 page loop, request time by size and the write
  door's pace in AICLK cycles; the `_mode1d` toggles `N11`, `WR_PACED` and `DOOR_FLUID` are gone.** TTOP
  qb2-120-p04t03 (physical columns = p03t08's), `fp_model/N14_HANDOVER.md`, tools `fp_model/n14/`; stamps: N12_TS on the
  current program (`n14/hw/n14_mkx.py`: CLK's NoC1 writer and the tt sender stamped too, copy-out on every 16th call
  only, so the analysed call is not perturbed by other cores' copy-outs: the older stamp sets' output phases were).
  - What was wrong both ways (CLK-4). Priced at the measured AICLK over 325 traced 1D records (p01t01 / p03t08 /
    p04t03, `n14/pvm1d.py TREE base`): the live price median -11.3 % (M=128 -17 %, M=256 -12 %: over), mean |error|
    11.9 %; the N11 path with CLK's paced write (the two toggles on) 6.1 % but M=256 +7.0 % under and route-blind (blind
    placements priced like rows: p04t03 sq4k M=128 1D blind 55.38 us measured, priced 45.3). Landed: 4.8 % (3.5 % with
    the 10-op trace protocol's per-call launch, +1.2 us over OVH_A, N12-3 / N14-5), median by M -0.3 / +1.9 / +2.4 /
    +5.2 % at M = 64 / 128 / 256 / 512.
    The live price's M <= 128 "under" was the writer table plus CH_UNSHARED_BCLK; its M=256 "over" the route-blind
    shared rate (34.8) and C_PG_DRAM 70 on near / rows layouts that the GDDR door serves at 46-48 B/clk.
  - **The receivers' credit chain** (`simulate`: `ready` = max(previous valid, slot free) + `_noc.credit_chain(n - 1,
    H)` - the flag's trip). A receiver reserves block k's slot only after pushing block k - 1, then one atomic increment
    to the sender's semaphore; n - 1 increments serialize at the target (ATOM_TGT 10.3). Replaces the flat 104-cycle
    semaphore. Stamps (gdn_out M=64 L1 1D amm, 79 receivers): sender ready 1.15 k cycles after the receivers' median
    valid, every block, priced 1.07 k; the amm sender's block 2.09 k measured vs 1.35-1.74 k priced before. [M; N14]
  - **The in-program door: two responses at a time per door** (`door_kresp`, `K_RESP` 2). Responses use the response
    class's VC numbers (dateline x buddy); at a door's injection the dateline bit is clear, so two packets stream at
    once and the rest of the door's queue waits behind them. Where two doors' active responses share a link they take
    port shares (`_noc.portfair`), and the door's time is its bytes x E[1 / rate] / 2 (active flows drawn by bytes, 32
    states, one evaluation per layout at 1.35 GHz's channel rate, applied as a factor to the channel time; doors whose
    responses share no link: factor 1). Stamps, per-door steady block time (k cycles, `n14/door_an.py`,
    `n14/fluidb2.py`): sq4k M=128 blind door 0 / 4 4.10 / 3.63 measured, K=2 3.62 / 3.60, fluid 3.26 / 3.26, serial
    (K=1) 4.35 / 4.15; gdn_inproj M=256 blind (N13 q1a) door 0 8.4, K=2 7.62, fluid 7.38, serial 8.42; near layouts
    (lm_head / lmh_odd M=256, gdn M=256 near) land at or before the in0-paced block, K=2 within it, serial 5-9 % over.
    K=2 is the only form that keeps near / rows at the channel rate and slows the coupled doors; it is still 9-12 %
    light on blind's gating door (open, §4 N14-2). [M; N14]
  - **Request time by size** (`REQ_EFF`, `req_occ`): the channel alone runs 1 / 2 / >= 4 KB requests at 0.93 / 0.99 /
    1.0 of its rate (MEAS_dm s10.6) = 1.6 / 0.4 / 0 cycles per request at 1.35 GHz; `_noc.REQ_A` 5 (s2 run A's fit over
    placement-blind readers) folded route sharing in, which the door term now prices: attn_70b M=64 rows (2 KB requests,
    private routes) lands every block at the in0 multicast, 3.03 k, where REQ_A 5 priced 3.28 k. `_noc.REQ_A` itself is
    unchanged (BANDS / Sim use their own). [M; N14]
  - **tt-metal's in0 sender reading L1 pages: 44.7 cycles per page** (`C_PG_L1_TT`, `in0_l1_page_cyc`): its
    TensorAccessor maps every page over the 110 L1 banks (not a power of two: a constant-divisor division per page; the
    8 DRAM banks take a mask, C_ISS in0_tt 36). Stamped lmh_odd M=256 L1 tt (64 pages per block): multicast left -> read
    barrier 3.31 k = L_PAGE_L1 + 64 x 44.7; the multicast + flag 3.35 k (priced 3.49). The amm sender's counter walk stays
    C_PG_L1 34. lmh_odd / ff2_70b M=256 L1 tt: +15 / +16 % -> +7 % under. [M; N14]
  - **The write door's pace is in AICLK cycles, not GDDR time** (`WR_DOOR_CYC` 45.8 replaces CLK's WR_DOOR_GBPS 60.4
    GB/s). The two agree at 1.35 GHz (W1 replicated on p04t03: one door 45.7 cycles per page, NoC1 all doors 19.3 k vs
    17.5 k priced, NoC0 34.7 k vs 33.3 k; same as p03t08 / p01t01); in situ at lower clocks only the cycle form fits:
    stamped NoC1 writer phase (first packed subblock -> last ack) lm_head M=256 at 1.069 GHz 19.8 k cycles vs 14.5 k
    (GDDR form) / 18.3 k (cycles), lmh_odd M=256 pcn 4 at 1.22 GHz 21.8 k vs 15.8 / 17.5 k. The rest (-8 / -20 %) is
    CLK's NoC1 residual (§4 G33). [M; N14]
  - **Landed together** (CLK kept each off because alone it moved picks the wrong way): N11's GDDR door per request,
    the in0 page loop (C_ISS), N12's `readahead_steal`, CLK's paced write (`write_link_pages`), and the four terms above.
    The no-geometry fallbacks go: WR_DOOR_BCLK (N11's 146.7-cycle NoC0 constant) is deleted (a tt_cfg without a core
    geometry keeps the writer table), CH_SHARED_BCLK / CH_UNSHARED_BCLK remain only as `strip_hol_cyc`'s piece time;
    `door_fluid` stays as `_pref`'s placement tie-break.
  - **Arg tables vs per-core args in 1D (coordinator / CPP finding: 1D 2.5-4 us slower with the tables at M = 64 /
    128): not reproduced in the Python op.** Same die (p04t03), traced, arms interleaved, the start tree and the live
    tree at hand-off (`n14/out/s2`, `s3`): 4096x14336 M=64 1D 137.30 / 137.34 tables vs 137.00 / 136.98 per-core us,
    M=128 145.88 vs 145.47, 5120x5120 bf8 HiFi4 M=64 66.01 / 66.00 vs 65.85 / 65.83, bf8 HiFi2 M=64 65.78 / 65.80 vs
    65.54 / 65.52, sq4k M=128 DRAM 55.36 vs 55.11, L1 42.14 vs 42.12: tables +0.0-0.4 us (amm_args_init: 1 + 3n L1
    reads, n <= 3, on BRISC and the three TRISCs; the 1D in0 kernels with the NoC1 writer redefine kernel_main and
    keep per-core args in both modes). CPP's 148-152 us for the same 1D plan of 4096x14336 M=64 (here 137 us) points
    at its harness / native launch, not at the kernels; nothing changed in `_dispatch`. [M; N14]
  - **The 1D NoC1-writer kernels now take their per-core args from the arg tables.** `in0r_wr.cpp` / `in0s_wr.cpp` /
    `in0s_tt_wr.cpp` (CLK) redefined `kernel_main` without saving the arg-table wrapper's macro, so `_dispatch._wrappable`
    left them on per-core runtime args, which a traced replay re-sends every launch; they now push / pop the macro.
    Same die, forced 1D DRAM, arms interleaved (`n14/out/s4`): -0.2..-1.5 % (k512 M=64 9.92 -> 9.77 us, M=128 11.06 ->
    10.95, gdn_out M=64 13.14 -> 13.00, lm_head M=256 83.32 -> 83.13). Priced: no (a launch cost common to all modes). [M; N14]
  - **K17 (new hard rule, §1.2): a 1D strip segment must fit one NoC packet.** The landed price chose 1D for the
    vocabulary head at M=128 (pcn 27 bf8: 29.4 KB per segment request, 734.8 priced vs BANDS 816.4); its first call
    hung p04t03 (BANDS on the same die after a reset: 0.8 s, PCC 0.99996). The strip reader issues each segment with
    `noc_async_read_one_packet_*` under the VC map, which is one packet (16 KB) at most. The start tree had the same
    latent hang (its forced 1D for this weight was pcn 18, 19.6 KB). No rc7b pick is affected; the vocabulary head
    plans BANDS at M <= 128 again. Not yet re-run on hardware after the fix (no node free at hand-off). [M; N14]
  - **The NoC1 writer permuted the output of in-place interleaved weights** (CLK's `ow_def` added AMM_OUT_PERM_WB
    whenever the weight had a column permutation, but an interleaved weight read tile by tile (`w_interleaved`) comes
    out in natural order: the in1 writer never permuted it). Latent until the 1D price picked such a plan with a DRAM
    output: PF's pf4 run, test_automatmul_raw interleaved DRAM M=512 2560 x 9216, PCC 0.03 (§4 PF-8). Fixed in
    `program_1d` (no permutation define for `il`). Not yet re-run on hardware (queued with the tests). [N14]
  - **The writer's closing barrier** (`simulate`): the last subblock's acks come one write round trip after it is ready
    (RTT_W_DRAM_CYC / RTT_W_L1_CYC + C_WPG per page, MEAS_dm s1); qsa_qg M=64 DRAM stamped 1.0-1.3 k. [M; N14]
  - **Picks, same die A/B** (p04t03, `n14/out/ab2`, `n14/hw/cases_ab2.txt`: the start tree vs the landed price, auto plan,
    two rounds, arm order alternated per point): 60 changed picks, geomean -0.44 %, 30 faster / 26 slower. By M:
    M=256-512 13 picks -4.9 % geomean, none slower (lm_head M=256 DRAM 2D 98.45 -> 1D 83.46 us -15.2 %, the CLK-4 case;
    ff1_8b M=512 DRAM 2D -> 1D -7.1 %; bf16_hifi4 M=256 DRAM 2D -> 1D -7.0 %; lmh_odd M=256 L1 -10.7 %, DRAM -3.8 %;
    ff2_70b_tp8 M=256 L1 -4.7 %, DRAM +0.6 %; gdn_inproj bf16 M=256 L1 -5.2 %); M=128 23 picks -2.1 % (lm_head L1
    -10.6 %, k512 DRAM -15.9 %, gdn_inproj bf16 HiFi4 L1 -9.8 %, ff1_70b_tp8 -6.3 / -4.4 %; slower gdn_inproj bf16 HiFi2
    DRAM +9.8 %, qsa_merged L1 +8.9 %, bf16_hifi2 L1 +7.1 %); M=64 24 picks +3.75 % (attn_70b_tp4 -2.3 % both, the N12-4
    fix; slower qsa_qg DRAM +16.7 %, k512 DRAM +13.4 %, gdn_out L1 +11.5 %, gdn_inproj bf16 DRAM +7.2 %, lmh_odd DRAM +6.0
    %). The slower ones are BANDS -> 1D moves on 1-5 % priced margins where the BANDS price is 3-13 % over its measured
    run (§4 N14-1) and, at M=64 DRAM with the tt sender, the 1D price still 6-17 % under (§4 N14-7). Every changed pick
    stays faster than tt-metal's tuned config of the sweep.
- **(N15, 2026-11-26) The in0 DRAM page behind the strip door (N14-7), the door factor at the program's clock (N14-2),
  door_kresp 2.7x faster and the HOL cache key fixed (planning time), the NoC1 write residual is head-of-line blocking
  between a door row's two doors, removed in the kernel (N14-4).** `fp_model/N15_HANDOVER.md`, tools `fp_model/n15/`,
  probes `n15/hw/p40.py` (P40, P42: `p40_rd.cpp`, `p40_pg.cpp`, `p42_pg.cpp`, `p42_cr.cpp`), `n15/hw/p41.py` (P41:
  `p41_wr.cpp`), flit-level write model `n15/wsim.py`.
  - **Hardware tests of N14's hand-off tree** (TTOP qb2-120-p04t03, N14's queued run, sandbox `~/n14/out/t2`):
    test_automatmul 146 passed / 2 skipped (vocabulary head M = 1 / 32 / 128 and the padded rings: K17 holds, no
    hang), _1d 82, _epi 118, _act 127, _raw 108 / 1 skipped (interleaved DRAM M=512 2560 x 9216: PF-8's PCC 0.03
    gone), _l1room 11, _act_fast 241. test_automatmul_raw gains `MODES["1d"]` (that weight forced 1D, DRAM output
    through the NoC1 writer), so the permutation fix stays covered whatever the planner picks. [M; N15]
  - **P40: an in0 page waits behind the strip door's committed bursts, once per block.** Page reader at the 1D
    sender's SE corner on RISCV_1 / NoC1 (the tt sender's page order, Mt x ibw pages, one barrier), strip readers in
    their banks' endpoint rows on NoC0 (private routes), request size S, R readers x `rows` requests per block per door
    (exabox 238258 qb2-120-p01t01 and TTOP p04t03, 1.35 GHz). No strips: one page 554 / 550 cycles, 16 / 32 / 128 pages
    1100 / 1684 / 5037 (35-36 per page + ~460; L_PAGE_DRAM + pages x C_ISS prices 1156 / 1732 / 5188). Saturated 4 KB
    strips (2 or 4 readers x 8: 47.3 B/clk per door): +176 / +174 (one page), +192 / +202 (16 pages), the same on
    p04t03 (+164 / +180); S = 8 / 16 KB at 78 / 88 % channel load +214 / +234 (128 pages); the wait is per block (16 vs
    128 pages: +140 / +138 at 4 KB) and grows with S up to 8 KB, not with the backlog (16 vs 32 outstanding: equal). The
    channel serves its two doors in turn, but it has already committed the strip door's current response bursts (AXI,
    at most 256 x 32 B = 8 KB): the page waits for the rest of the one in service and the next, 1.5 x min(S, 8 KB) /
    channel rate (4 KB: 131 + ~50 measured beyond; 8 / 16 KB saturated 262 vs 274-290). `in0_door_wait`, applied to a
    block's DRAM in0 read when its last pages reach the doors inside a strip window. N14's per-page residual (u1 x S1 /
    2, 20 % over at M=256) summed what is a per-block wait. [M; N15]
  - **P42: the receivers' credits land in the sender's NIU while it reads, one at a time with the responses.** P40's
    page reader with the 1D sender's protocol around each block (wait for the receivers' credits, multicast the flag to
    the rectangle (0, y0)-(10, 9) it is the SE corner of, read the pages; each receiver answers the flag with one atomic
    increment), exabox 239031: 16 pages, no strips: 31 receivers 1291 cycles (alone 1100), 108 receivers 2215; with
    saturated 4 KB strips 31 / 64 / 108 receivers 1307 / 1655 / 2191 (strips alone 1291); 128 pages, 108 receivers
    5961 / 5937 with strips (alone 5037 / 5231). A credit costs the target ATOM_TGT (10.3 cycles, serialized: MEAS_dm
    s17.5) and a response page its 33 flits into L1; the sender's NIU does one at a time, so the block ends at
    max(issue-bound end, first response + pages x 33 + the credit work landing after the first response): 31 / 64 /
    108 receivers 1248 / 1587 / 2040 vs 1291 / 1655 / 2215 measured, 108 on 128 pages 5736 vs 5961; with the strips the
    door wait moves the first response later, so 31 credits are absorbed (1290 vs 1307). The model's credit chain
    (`_noc.credit_chain`, N14) already gives when the last credit lands; `simulate` now charges its ATOM_TGT x (n - 1)
    against the in0 read whose responses it meets. The two waits explain N14-7's stamps: qsa_qg M=64 rows tt (31
    receivers, 3.2 KB strips) block 2.36 -> 2.54 k cycles priced vs 2.62 measured. [M; N15]
  - **The door factor at the program's clock (N14-2, part).** `door_kresp(..., f)` now evaluates the K_RESP = 2 door
    at the program's AICLK (`kresp_clock`: 0.1 GHz grid within [F_MIN, F_MAX]) instead of 1.35 GHz: the channel moves
    63.3 GB/s whatever the clock, so at 1.0 GHz a door offers 63 B/clk to the same 64 B/clk links (factors move by up
    to 0.8 between 1.35 and 0.8 GHz on blind layouts; linear interpolation in the channel rate is off by 0.12, so it is
    evaluated, not interpolated). 325 traced 1D records (`n14/pvm1d.py`, PVM_OVH 1.2): mean |error| 3.5 -> 3.3 %, M=256
    median +2.4 -> +1.2 %. Blind's gating door at 1.35 GHz stays 9-12 % light (N14-2 open). [M; N15]
  - **Planning time.** door_kresp's 32 sampled states per layout now solve the port-fair fixed point on the layout's
    reduced constraints (`_kresp_constraints`: links with the same capacity and the same flows by input port are one
    constraint, so a flow's private links collapse; `_pf_cons`: _noc.portfair_finish's per-port iteration): the same
    factors to 1e-15 over 42 layouts (`n15/kcheck.py`), 4.1 -> 1.5 s. `strip_hol_cyc` was cached with the clock in its
    key though the clock is not an input (its piece time is CH_SHARED_BCLK's): the clock solve recomputed it every
    iteration; now keyed without it (identical prices). 32 plans (`n14/ptime.py`): start tree 34.8 s, with the door at
    the program's clock 38.8 s, with both speed-ups 30.8 s (N14's +33 % was 23.9 -> 31.8 s). An analytic two-door form
    was not needed for this and would not give the same prices (most layouts couple all 8 doors). [N15]
  - **N14-4: the NoC1 write residual is head-of-line blocking between the two doors of a door row, on one VC.**
    tt-metal's NoC1 doors sit two per row (x = 0 for banks 0-3, x = 9 for banks 4-7, rows 1 / 4 / 7 / 10); a write to
    the far door crosses the near door's router on the row's westbound links (and the west half's writes to x = 9 wrap
    through x = 0). On one static VC (1), a page waiting for one door blocks the pages behind it for the other
    (wormhole: 33 flits over 16-flit VC buffers), so the two doors idle in turn. Flit-level model (`n15/wsim.py`: 1 flit
    per link per cycle, 16-flit buffer per input port and VC number (dateline bit included), round robin by input port,
    the door ingesting one page per WR_DOOR_CYC with a 2-page NIU buffer, the writer's issue and flush) on W1 (lmh_odd's
    84 writers alone): NoC1 all doors 19.1 k cycles (measured 19.0-20.1 k on p01t01 / p03t08 / p04t03; the link rule
    17.5 k), last finishers the SE cores as measured; one door 11.5 k (11.4); one door row 17.1 k; per-destination VCs
    16.9 k, VCs by side 16.0 k. P41 (exabox 238931, W1 with the write VC per bank): all VC 1 19.0-19.8 k, by side (banks
    4-7 on VC 0 or 3) 16.9-17.6 k (-12 %), one row 17.6-17.9 -> 15.6-15.7 k, VC = bank & 3 28 k (worse). NoC0 the model
    is 12-17 % under (30.3 vs 34-35 k; the 1D writes no longer use NoC0). **Kernel (landed):** `amm_out_r1.h` writes
    banks 4-7 on static VC 3 (banks 0-3 stay on VC 1); the doors (D1-D3) are unchanged. The price keeps the link rule
    (`write_link_pages` x WR_DOOR_CYC): with the split it is within 0-3 % of W1 (17.5 vs 16.9-17.6 k); the model says
    the remaining time is column head-of-line between door rows (one row alone 15.3 k). [M; N15]
  - **Checks** (`n11/checks.sh`, the live tree with N15's files vs the same tree with the start `_mode1d`): ab 49 / 12 both,
    rc5 8 / 8 vs 8 / 7, rc5d 8 / 9 vs 8 / 8 (6 more picks on measured plans: 220 vs 214 points), lb 0 / 928, noc 66 / 0,
    geo 780 / 0, kargs 7 passed. Priced vs measured, 325 traced 1D records (`n14/pvm1d.py`, PVM_OVH 1.2): mean |error|
    3.5 -> 3.3 %, median by M -0.3 / +1.9 / +2.4 / +5.2 -> -1.1 / +1.0 / +0.6 / +5.2 %; M=64 DRAM tt: gdn_out +7.3 ->
    -1.8 %, qsa_qg rows +8.9 -> +2.1 %. [N15]
  - **Picks, same die A/B** (TTOP p04t03; `n15/hw/job3.sh`, cases `n14/hw/cases_ab3.txt` from `n15/pd.py` on p03t08's
    harvest; N14's start tree `fp_model/n14/base` vs the start tree + N15's `_mode1d.py` and `amm_out_r1.h`; two rounds,
    arm order alternated; `n14/abcmp.py`). Candidate without the P42 credit term (job3, stopped by the 1 h run limit
    at 184 of 228 cases, `n14/out/ab3`, `n15/out/ab3_cmp.txt`): 46 changed picks, geomean -1.63 % (N14's landed price
    -0.44 %), 28 faster / 17 slower; by M: 64 +3.0 % (N14 +3.75), 128 -3.1 % (-2.1), 256 -4.8 % (-4.9), 512 -10.0 %
    (ff1_8b DRAM 2D -> 1D). lmh_odd M=256 DRAM 106.4 -> 98.0 us (-7.9 %, N14 -3.8 %: the write VC split), lm_head M=256
    DRAM -14.2 %, k512 M=128 DRAM -16.9 %. Slower: BANDS -> 1D moves at M = 64 / 128 (gdn_out M=64 L1 +11.5 %, k512
    M=64 DRAM +13.7 %, bf16_hifi2 M=128 L1 +6.9 %, M=64 DRAM +6.1 %, gdn_inproj bf8 M=64 DRAM +5.7 %, ple_key M=64 /
    128 DRAM +4.5 / +5.5 %). In those pairs the 1D price is within its constant offset (1D measures 1.2-1.4 us above
    its period at every M and every kernel-range count, 374 records: N14-5) and the BANDS price is 4-13 % over its
    measured run (N14-1, VOC): gdn_out M=64 L1 BANDS 13.06 priced / 11.50 measured, 1D 12.05 / 12.82. The final
    candidate (with the credit term) moves k512 M=64 DRAM back to BANDS (BANDS 8.41 priced vs 1D 8.35 -> 8.46).
    **Final A/B (the landed files; TTOP p04t03, job4, all 228 cases, `n14/out/ab4`, `n15/out/ab4_cmp.txt`): 57 changed
    picks, geomean -1.63 %, 32 faster / 21 slower; by M: 64 +2.4 % (18; N14 +3.75), 128 -2.5 % (24; N14 -2.1), 256
    -4.7 % (14), 512 -9.4 % (1).** Faster: k512 M=128 DRAM -16.9 %, lm_head M=256 DRAM -14.2 %, lm_head M=128 L1
    -11.1 %, lmh_odd M=256 L1 / DRAM -10.4 / -7.9 %, ff1_8b M=512 DRAM -9.4 %, gdn_inproj bf16 HiFi4 M=128 L1 -8.6 %.
    k512 M=64 DRAM (+13.7 % in N14's and job3's A/B) no longer moves. Of the 21 slower picks, 20 are BANDS -> 1D at M
    = 64 / 128 (gdn_out M=64 L1 +11.4 %, qsa_merged M=128 L1 +8.8 %, bf16_hifi2 M=128 L1 / M=64 DRAM +6.9 / +6.1 %,
    gdn_inproj bf16 M=128 DRAM +6.1 %, gdn_inproj bf8 M=64 / 128 DRAM +5.7 / +5.6 %, sq4k M=64 DRAM +4.9 %, ple_key
    M=64 DRAM +4.5 %; 11 more at +1.1..+4.0 %) and one 1D -> 1D (ff2_70b M=64 L1 ibw 4 -> 7, +1.5 %). In every BANDS ->
    1D pair BANDS is priced 1.0-1.9 us above its measured run (N14-1; the start tree's BANDS) and 1D 0.6-2.2 us below
    (N15-2), so the goal "no changed 1D pick slower than the start tree" is not met at M = 64-128; it needs N15-2's
    1D span / fixed-term re-derivation and the BANDS fix that BSM has now landed in the live tree. Stamps of the final
    candidate in the same job: the NoC1 writer's own-core tail (first packed subblock -> end) qsa_qg M=64 DRAM 1.91 k
    median / 2.10 k max cycles with the write VC split (2.27 / 2.66 k before; priced 1.85 k), gdn_out M=64 1.45 /
    1.70 k; lmho M=64 DRAM tt blind in0 read 1.54 k per block (the sender's own clock). [M; N15]

- **(QKV, 2026-11-26) TT1-3: the K split goes to every ks the kernels build; ROWS' L1 price from its measured weight
  stream** (`fp_model/QKV_HANDOVER.md`; exabox 238958 qb2-120-p05t03 and 239049 / 239089 qb2-120-p01t01, tt-metal
  main 21a3626, sustained protocol, one process per case).
  - **The missing mechanism was the plan space, not a price.** `_bands.KS_CHOICES = (1, 2)` (§3's "ks = 4 measured
    slower", no case recorded) kept the planner from the splits tt-metal's DRAM-sharded multi-core pipeline uses
    (cpb4: each bank's 80-tile K chain over 4 cores). Forced on p05t03, qsa_kv (2560 x 256 bf8, one 1-tile strip per
    bank), L1 / DRAM, M = 1 and 32 alike: k1 7.53 / 7.05, k2 6.41 / 6.49, k4 5.16 / 5.56, k5 5.56 / 5.83, k8 **5.04 /
    5.37**, k10 5.37 / 5.71 us; priced 7.56 / 7.64, 6.99 / 6.55, 6.13 / 6.42, 6.24 / 6.50, **5.80 / 5.86**, 6.45 / 6.50:
    the model already ranks k8 first in both. tt-metal dsmc cpb4 5.45 (L1, same die). 16-row tiles (M = 1): k8 4.78.
    M = 64: k8 6.95 L1 / 7.79 DRAM vs 2D 8.00 / 8.65 (tt dsmc 7.89 on p11t03). `_bands.ks_choices(Kt, rows)` = the
    divisors of Kt up to the grid rows; `test_automatmul_k_split_wide` (k4 / k5 / k8 / k10, M = 1 / 64, L1 / DRAM).
  - **The M = 64 "2D when pcm = pcn = 1" rule no longer overrides a K split** (its evidence is the swapped P2 L1
    misprice, REPORT_BANDS s11; a K split is priced within 7 % there).
  - **Measured K-split tail, zone by zone** (compute.cpp zones C_SW / C_KS / C_CO, astream_out P_SEND / P_RECV /
    O_WRITE; `fp_model/qkv/tail.py`): the partial unicast + barrier + semaphore 500-530 cycles for a 4 KB partial
    (s9C idle 491: right); band 0's copy-add 164-182 cycles per 1-tile partial at ks 4-10 (`C_COPY_ACC` 102 [NM]), 124
    per tile for one 4-tile partial (router k2), 158 for four (router k5); copy-out 146 cycles for 1 tile, ~700 for 8
    (C_COPY 59 + 370 per pass prices 429 / 842); output write ~800 cycles after the copy-out, L1 or DRAM. **Not
    landed:** `C_COPY_ACC` 160 moves qsa_kv M=64 L1 to the swapped k5 (priced 7.95, measured 9.48) and router M=128 DRAM
    back to P2 (17.39): both are the swapped-variant / P2 misprices (QKV-1, TT1-4), so the measured add cost waits for
    them.
  - **Pick changes and what they cost on the measured points** (`fp_model/qkv/regret.py`, measured time of the pick
    vs the best measured plan): qsa_kv M=1 / 8 / 32 L1 and DRAM regret 21-28 % -> 0; M=64 15 % (L1) -> 0, 11 % (DRAM) ->
    6 % (k10 8.26 vs k8 7.79); router M=128 L1 2D 15.11 -> k5 14.21, DRAM P2 17.39 -> k5 15.45. Wrong-way new picks:
    router M=64 L1 k5 10.93 vs k2 10.54 (p01t01; the weight stream runs 6.3-6.9 us in situ vs 5.2 priced at the channel
    rate, which makes k2 act-bound and k5 weight-bound in the model only), shared_fused M=32 L1 k4 6.19 vs k2
    6.00 (M = 1 / 8 keep the 16-row view's k1, 5.97), mtp_fc M=128 L1 k5 12.16 vs 2D 11.45: +3-6 %, all still ahead of tt-metal (14.26, 8.5, 12.74; QKV-4).
  - **ROWS L1: the weight stream is the bound, priced from its zones** (`_cost_bands.wdist_cycles`). qsa_kv M=4096 L1
    (238958, wdist W_BRD / W_BMC per block): reads 3.0 k cycles per 64 ~1 KB requests (47 each = probe P9 alone; s10.17's
    95-120 was the 4-chunk burst era and divided a zone that holds the multicast as well), multicast 2.15 k per 70 KB
    block to ~54 cores, in series: wdist ends at 54-61 k cycles; the one-row cores end right after it, the 18 two-row
    cores 12 k later (their last KCB window). The activation is not the bound with L1 input any more: every core's rows
    are in by 42 k cycles (median 24 k), so the all-core 365 GB/s cap is off for L1 (`ROWS_L1_AGG` False). Priced 66.78
    -> 52.55 us (measured 59.66 p05t03, 61.98 p01t01, 55.19 p11t03): ROWS is the pick again over 2D (64.08 priced; 64.39 /
    64.47 measured). Still 12-15 % under: wdist's first blocks run 5-12 k cycles (start-up contention) against 4.9 k
    priced. DRAM input keeps the pre-QKV wdist form (QKV-3).
  - **tt-metal stays 5-7 % ahead at qsa_kv M=4096 L1** (1d_in1 g11x6 ibw4: 56.72 vs ROWS 59.66 on p05t03, 58.68 vs 61.98
    on p01t01). Its 64 cores run 63-64 k cycles, bound by their activation reads and compute; ROWS' cores wait for the
    weight stream and then compute one KCB window. The tt-like decomposition (64 cores x 2 row tiles) prices no gain
    (the same two-row compute and weight stream bind); the split weight sender that would halve the stream lost or hung
    (§3); the priced levers left are smaller weight blocks / KCB 1 at the end (−1..−4 % priced, `fp_model/qkv/rowskcb.py`)
    and a faster weight start (QKV-2).
  - **Strongest-tt comparison** (§0.1; exabox 239156, p01t01, main 21a3626; qsa_kv / router / shared_fused / mtp_fc x 10 M,
    both tracks, `fp_model/qkv/out4/vs/report.txt`): 79 pairs, geomean amm/tt 0.793, one tt win: qsa_kv M=4096 L1 62.15 vs
    58.60 (QKV-2). qsa_kv M=1 / 8 / 32 / 64 L1 4.81 / 4.81 / 5.05 / 6.95 vs tt 5.54 / 5.54 / 5.54 / 7.94; router M=128 DRAM
    15.37 vs 17.30 (TT1-4's tt win gone).
  - Regression checks, live tree with / without the QKV files: ab 49 / 12 both, rc5 8 / 7 -> 8 / 4, rc5d 8 / 8 -> 8 / 5, lb
    0 / 928, noc 66 / 0, geo 780 / 0, kargs 7 passed both. [M; QKV]

- **(BSM, 2026-11-26) N14-1: a BANDS call is the launch gap + the kernel span, priced from stamps; per-tile wall
  clocks are offset; forward rounds share their column links (G4).** qb2-120-p11t03 die 0 (claim "BSM"), tt-metal main
  21a3626 (MAIN's build) and the 0.81.1 wheel (equal within 0.5 %), `fp_model/BSM_HANDOVER.md`, tools `fp_model/bsm/`.
  Stamps: `bsm/hw/bsm_mkx.py` patches an op copy (inert without `BSM_TS`): wstream (NCRISC) and astream_out (BRISC)
  stamp kernel start, first request, every weight block / activation chunk, output ready / issued, end into CB 8 (16
  call slots), copied to DRAM every 16th call; the call counters reset per process (an epoch runtime arg).
  - **Per-tile wall clocks are offset, by position, up to ~650 cycles** (`bsm/hw/pingpong.cpp`: NTP-style unicast
    ping-pong from 3 masters, agreeing within ~50-100 cycles; the same map as the start "lag" of every stamped
    program, 20-110 cores alike; receivers of one multicast stamp it 500+ cycles apart, in step with that map). Kernels
    of one program start together (the go signal), so a cross-core interval read from raw stamps carries the two
    cores' offset difference. BSM measures spans and gaps in each core's own clock: span = the slowest core's (last
    RISC end - own start), gap = start-to-start period (one core) - span. Cross-core stamp results before BSM (N12 / N14
    receivers' credit chain "1.15 k after valid", N11 P19 ...) include offsets of this size (§4 BSM-1).
  - **Launch gap (`T_LAUNCH_CYC` 911):** last core's end -> next program's kernels start, inside a trace: 0.67-0.68 us
    at 1.35 GHz for all 22 BANDS programs stamped (20-110 cores, DRAM / L1 I/O, P 1-2, cs 1-3, ks 1-2; `bsm/own.py`).
    The raw-stamp gap (0.27-0.54 us) varied only with which core ended last (its clock offset). The dispatcher writes the
    next launch while the current one runs: an empty program's traced period (`bsm/hw/empty_pt.py`, arg tables, no
    per-core runtime args) is 1.02-1.18 us on 1-110 cores, +0.07-0.13 us per CB; per-core runtime args add 0.032 us per
    core (the old `DISP_B` 0.0342: the floor predates the arg tables). `launch_floor` replaces `DISP_A + DISP_B x cores`.
    The 10-call protocol adds ~2.35 us per `execute_trace` replay (per call above the own span 0.84-0.95 us, median
    0.91); common to every mode, not priced (N14-5), `REPLAY_US` documents it.
  - **Preamble (`T_PRE_W_CYC` 330):** wstream start -> its first block's requests issued 344-376 cycles (one-piece
    blocks, 20 programs); row-strided multi-piece first blocks 590-1600 (the issue stalls behind the start burst);
    astream_out start -> its chunk loop 183-195 cycles (DRAM input), 252-266 (L1). The simulated timeline starts at the
    first request. Was T_GAP 1.25 + 0.0019 / core + T_START 0.2 [I] = 1.42-1.66 us; now 1.24 k cycles = 0.92 us at 1.35 GHz.
  - Priced vs measured (the 22 points, offline on the recorded die geometry, `bsm/reprice.py`; + 0.235 us replay share):
    mean |error| 7.5 % -> 5.3 %. What is left is the span: the simulated end is typically 0.4 us over the own span
    (compute per K block in situ 0-66 cycles above pairs x mm_pair_cycles where compute binds, vs C_BLK_NOC 100: gdn_out
    M=64 L1 802 vs 902 per block; the ring activation's chunk period 2.0 vs 2.105 us, bf16_hifi2 M=128 L1), and under
    at k512 M=128 DRAM (12.24 own span vs 9.24: the first activation chunk lands 1.0 us later than priced under the
    96-reader start burst and the NoC1 output writes drain over ~180 page-times vs 104 on the busiest link), router
    P2 (forwards, below), compact decode (mtp_fc M=32 L1, gdn_out M=64 DRAM: weight reads +0.9-1.7 us). §4 BSM-2..5.
  - **Forward rounds share their column links (`FWD_OVERLAP`, G4).** Stamped router M=128 DRAM P2: a 48 KB round
    reaches its partner 0.85 us after its issue when it is alone on its column, 1.1-5.4 us where three readers'
    forwards share column links (fluid port-fair would give <= 1.7 us: the rest is open). `forward()` now holds the
    partner's chunk until the round has crossed its busiest NoC0 link at that link's load of every reader's rounds that
    overlap it in time (the previous clock iteration's rounds, as `l_first`'s busy fraction), so aligned rounds share
    and staggered ones do not (W10's FWD_LINK_SHARE assumed all rounds concurrent: ff2_8b M=128 P2 110.0 vs 90.1
    measured; now 91.4). router M=128 DRAM P2 14.18 -> 15.29 (17.17 measured less replay), P4 16.63 -> 19.18 (W10
    18.78), L1 P4 16.13 -> 18.64 (rc5 17.69). Also fixed: under FWD_LINK_SHARE the partners' arrival was not delayed.
  - Picks (offline, p11t03 geometry, 25 shapes x M 32 / 64 / 128 x DRAM / L1): 16 of 150 change: 14 x 1D -> BANDS at M =
    64 / 128 (qsa_qg / k512 / bf16_hifi2 / qsa_merged / lmh_odd / sq4k / ff2_70b_tp8 / gdn_inproj bf16 x4 / ...), router
    M=128 DRAM BANDS P2 -> 2D 8x4, k512 M=128 DRAM 1D -> BANDS P1c3 (BANDS under-priced there, §4 BSM-2).
    Hardware pick A/B against the 09:45 tree: see the PAB line below.
  - **Pick A/B on p11t03 d0** (main, auto picks, 3 arms alternated, 25 shape-precisions x M 64 / 128 x DRAM / L1 = 100
    points; `bsm/out/pab`, `bsm/abcmp.py`; S = MAIN's 09:45 snapshot, B = the live tree as found, C = B + these terms
    + FWD_OVERLAP): C vs B geomean 0.990, 17 points faster by > 0.5 % (qsa_qg M=64 DRAM 24.59 -> 20.26, router M=128
    DRAM 17.40 -> 15.27 (2D), lmh_odd M=64 DRAM 84.34 -> 76.56, k512 M=64 DRAM 9.13 -> 8.47, sq4k M=128 DRAM 46.18 ->
    42.68, qsa_merged M=64 L1 / M=128 x2 -5 / -5 / -6 %, gdn_inproj bf16 x3 -2..-5 %, tiny M=128 -6 / -14 %, ...), one
    slower: k512 M=128 DRAM 11.14 -> 13.10 (1D -> BANDS P1c3, the 09:45 tree's pick and time; BANDS under-priced there,
    §4 BSM-2). C vs S: geomean 0.982, slower by > 3 % on three, all BANDS -> 1D losses that C does not undo:
    bf16_hifi2 M=128 L1 37.10 -> 39.49 (ring chunk period, BSM-4), gdn_out M=64 L1 11.46 -> 12.52 (compute per block,
    BSM-5), lmh_odd M=64 L1 73.07 -> 76.62.
  - Offline checks, the live tree of 22:00 UTC with / without BSM's `_cost_bands.py`: ab_check 50 / 13 vs 49 / 12
    (wrong / > 3 %), rc5 picks > 3 % slower than the best measured plan 7 vs 4, rc5d 7 vs 5 (BANDS cs choices the old
    p01t01 sweeps measured 3-6 % slower than another cs, replacing 1D picks they had not measured), lb 0 / 928, noc
    66 / 0, geo 780 / 0, kargs 7 passed both. [M; BSM]
  - 1D on the same die (N14's stamps on the live 1D kernels, own clocks): launch gap 0.78-0.86 us (L1 output; gdn_inproj
    M=128 DRAM 0.79), 1.17-1.20 us (k512 / lmh_odd M=64 DRAM output); per call above the own span 1.28-1.70 us. OVH_A
    (1.5 + 0.0016 x cores) is the 2D / 1D term (`_cost2d`, PF2 / N15), not re-derived here (§4 BSM-6).
- **(BSM) G29b: the head's stream loss is bank 4's channel with many readers, not the stride; a VC map gains 4.7 %.**
  Weight stream alone, readers placed as BANDS P1 cs places them (`bsm/hw/rdp.cpp`, wstream's issue, per-block stamps;
  p11t03 d0, main): cs 1 / 2 / 3 674.2 / 681.4 / 697.0 us. Same readers and pieces with each reader's rows contiguous:
  674.1 / 681.1 / 696.9 (the 66 KB stride costs nothing); 2 rows per transaction id: cs 2 673.8, cs 3 707.9; 16
  blocks in flight: cs 3 695.2. Per bank, delivered bytes over time: 7 banks 63-64 GB/s in every arm; bank 4 (door
  (9,11)) 63-64 with 4 readers (cs 1, a 47 GB/s tail: its last reader alone), 61-62 with 8 (cs 2), 60 with 12 (cs 3)
  throughout; its readers' shares are very unequal (cs 3: one ends at 183 us, five at 694). Request VC per bank
  (`rdp_pt.py` v arms): bank & 3 (live) puts doors (0,11) and (9,11) on VC 0; (bank & 3) ^ (bank >> 2) or bank >> 1
  remove cs 1's bank-4 tail (674.2 -> 664.4, every bank at 64 GB/s) but not cs 3's 60 GB/s; one VC for every bank:
  1013.6 (request head-of-line everywhere). In the op (auto picks, base vs `(bank & 3) ^ (bank >> 2)` in program5 /
  program_gather, 79 points, 4 runs each, `bsm/out/vcab`): the head M=1 (P1c2k1) 746.3 -> 711.0 us (-4.7 %), k16k M=64
  P1c1k2 +1.5 % DRAM / +1.1 % L1, the other 77 within 0.5 % (geomean 0.9996). Not landed: one map does not win every
  plan; a per-plan choice needs the request head-of-line price (§4 BSM-3, G29b).
- **(BSM) R2-2: the model gives the ring twin and the resident shape the same timeline.** Offline, the 7 measured pairs
  (p03t08): full and 900 KB twin price identically, with the same `wr_delay` (`bsm/r2pairs.py`): the simulated ring
  never falls behind, so it neither stalls nor defers the writes. Both effects come from the per-reader unfairness the
  model lacks (a bank's readers finish 100s of us apart in the stream probe above; G35). The 3-lap bound stays.

- **(BSM2, 2026-11-27) BANDS DRAM-output writes: a door row's two NoC1 doors blocked each other (kernel: banks 4-7 on
  VC 3, k512 M=128 DRAM -7.6 %); the write phase priced from its routes; the activation's lateness is not the weight
  stream; the request tree's parking lot behind G35 / G29b; REQ_A and C_BLK_NOC in situ (measured, not landed).**
  Offline from BSM's stamps (p11t03 d0, `bsm/out/r3`) and exabox 239279 (qb2-120-p01t01, main 21a3626, ops B = live
  at 21:55, C = candidate, Cn = C without the write-VC define; `fp_model/bsm2/out/`). Tools `fp_model/bsm2/`, handover
  `fp_model/BSM2_HANDOVER.md`.
  - **BSM-2, the write drain.** Replaying every stamped DRAM-output program's writes in N15's flit-level model
    (`bsm2/wsim2.py` = `n15/wsim.py` with per-writer start times and a VC per door; WS_BUF=2, a 1-packet NIU deadlocks
    the model), each member's writes from its own first-output stamp (`bsm2/wrrule.py`): last end within 0.2 us of
    measured on all 14 points (k512 M=128 12.26 vs 12.23 us, k512 M=64 7.51 vs 7.51, gdn_out M=64 13.26 vs 13.24,
    lmh_odd M=64 75.62 vs 75.64). The BW_W_DRAM form (first output + bytes / 236 B/clk) gives 9.85 / 6.82 for the two
    k512 points. Mechanism: astream_out wrote every page on NoC1 VC 1; tt-metal's NoC1 doors sit two per row (x = 0 /
    9, rows 1 / 4 / 7 / 10) and k512 M=128's row links carry 100-104 pages for both doors (64 each): on one VC a page
    held at one door blocks the other door's pages behind it (CLK / N15's row head-of-line). Flit model: write phase
    6.12 k cycles on one VC, 4.32 k with banks 4-7 on VC 3, the link rule 4.76 k.
  - **Kernel (landed): `astream_out.cpp` AMM_OUT_WVC** writes a DRAM output's banks 4-7 on static VC 3 when it writes
    on NoC1 (banks 0-3 keep NOC_UNICAST_WRITE_VC = 1; ROWS_HALF's data and zero halves too), as N15's `amm_out_r1.h`;
    `_bands.out_wvc_defines` sets it in program5 only (DRAM output, noc_a = NoC1; ROWS, the fused MLP's copies and
    NoC0 writers unchanged). Doors D1-D3 unchanged; safety: the D31 paragraph above (one tile per NoC per bank, so
    BH-76's multi-tile trigger cannot form; the same split on the same doors passed N15's suites and W1 / P41).
    exabox 239279 (p01t01, op C installed): test_automatmul_raw 110 passed / 1 skipped (test_raw_cache passed: BSM's
    fix holds), test_automatmul 162 / 2 skipped, test_automatmul_l1s 77 / 2 skipped; PCC unchanged in every A/B case.
    Same plans, arms alternated, traced: k512 M=128 DRAM 12.15 -> 11.23 us (-7.6 %; flit model -0.90, measured -0.92),
    k512 M=64 DRAM 8.46 -> 8.01 (-5.3 %), qsa_merged M=64 DRAM 25.82 -> 25.01 (-3.1 %), qsa_merged M=128 DRAM P1c2
    31.29 -> 30.77 (-1.7 %), sq4k M=64 DRAM -0.8 %, the other DRAM-output BANDS points within 0.1 % (qsa_qg M=64,
    lmh_odd M=64, gdn_inproj M=128 c3, k16k M=64, bf16_hifi2 M=64, sq4k M=128 c2); Cn (price only) = B within 0.01 %.
  - **Price (landed: `write_links`, `out_banks`, `WR_DOOR_CYC` 45.8):** the BANDS DRAM-output write phase is the
    busiest link / door of the writes' dimension-order routes on noc_a x WR_DOOR_CYC per 2 KB (each member's bytes per
    bank from astream_out's page order: AMM_OUT_PERM_WB, SwiGLU pairs, ROWS_HALF zeros), from the first member's
    output, each member also after its own issue (C_WPAGE0 + C_WPAGE per page); replaces BW_W_DRAM's aggregate cap
    for BANDS (L1 output keeps BW_W_L1). Stamped 22 points (`bsm/reprice.py`): mean |error| 5.3 -> 5.1 %; offline picks
    on BSM's 100 pab points (`bsm2/pickeval.py`): unchanged.
  - **Not landed: the per-member write queue** (each resource serves the members in ready order; `bsm2/candA`). It
    fits the stamps best (mean |error| 4.2 %; k512 M=128 -23.9 -> -9.8 %, k512 M=64 -11.6 -> -1.8 %, gdn_out M=64 DRAM
    -7.7 -> -1.4 %) but the model's members finish together (identical reader classes), so a bunch's 0.5-1 MB of writes
    drains after it: sq4k M=128 DRAM P1c2 tail 0.85 -> 3.4 us, and four pab points move BANDS -> 1D that measure
    3.8-8.2 % slower (sq4k / qsa_merged M=128 DRAM, ff2_70b_tp8 / lmh_odd M=64 DRAM). In situ a bank's members finish
    microseconds apart (the request tree below); the queue lands with those shares (§4 BSM2-1).
  - **BSM-2, the activation: not the weight stream.** k512 M=128 DRAM on p11t03: the senders' own-chunk multicast
    stamps 0.48 us later than priced, the members' chunks 0.9 us later (L1 input on time: k512 M=64 L1 3.79 vs 3.81).
    Probe (239279, AMM_DEBUG BANDS_SKIP=r: the same programs with the weight reads skipped): chunk arrivals unchanged
    (k512 M=128 chunk 0 3.88-3.97 us vs 3.89-3.99 with the weights, chunk 1 5.13-5.22 vs 5.14-5.24; k512 M=64 3.20-3.29
    vs 3.26-3.35; gdn_out M=64 c0-c2 within 0.08 us). So the start-burst hypothesis is refuted: the miss is in the
    activation path alone (DRAM page reads on the NoC1 doors with no other load, or the multicast). Open (§4 BSM-2).
  - **BSM-5 / BSM-4, in situ (not landed).** Each member's block time solved from its stamps (`bsm2/blk.py`: weight /
    chunk arrivals, first output): gdn_out M=64 L1 0 cycles over pairs x mm_pair_cycles (16 compute-bound members),
    qsa_merged M=64 L1 43-54, k512 M=128 DRAM 42-90, small blocks (tiny M=1 L1, k512 M=64 L1) 90-180 with a fixed tail
    these stamps cannot separate. C_BLK_NOC paid only while the member's weight / activation still land (MEAS_cp s4's
    condition, `bsm2/cand_blk`): fixes the BSM-4 point offline (bf16_hifi2 M=128 L1 BANDS 38.99 -> 38.84 vs 1D 38.97
    priced; 37.10 vs 39.49 measured) but moves qsa_kv M=128 L1 from 2D (8.16 us) to BANDS k8 aside, 11.44 measured
    (239279): that K-split plan is priced 9.04-9.41 for 11.44 (QKV-4's copy-add 164-182 per tile vs C_COPY_ACC 102, and
    7 x 16 KB partials landing in one core); not landed until the K split is priced. The ring period (bf16_hifi2 M=128
    L1 P1c1 Da 8, `bsm2/snd.py`): 2712 cycles per chunk measured (multicast-issued stamps 3.12 .. 31.25 us) vs 2807
    priced, at a model clock of 1.332 GHz where the die ran 1.350 (§4 BSM2-3); the 95 cycles (loop or MC_RISS_PKT's
    16.06 x H path reservation) are not separable from two stamps per chunk.
  - **REQ_A at queued requests (not landed, `bsm2/cand_reqa`).** Per bank, the last weight block in situ
    (`bsm2/bankend.py`): with 2-3 KB pieces and 8 readers per bank the banks deliver the 16 KB rate (qsa_merged M=128 L1
    c2 21.07-21.56 us vs 21.04-21.68 without REQ_A, 23.1-23.8 with it); at cs 3 (1-2 KB, 10-12 readers) ~5-8 % stays
    (gdn_inproj M=128 DRAM c3 +1.7..+2.3 us over the REQ_A-free price on every bank). REQ_A = 0 alone moves 47 of the
    100 pab points to unmeasured cs 2 / 3 plans while banks 0 / 1 / 4 / 6 still end 2-4 us late (next item).
  - **G35 / G29b / BSM-3: a bank's readers share its door by their requests' arbitration (parking lot).** Per reader,
    the last block in situ (`bsm2/rdspread.py`): lmh_odd M=64 DRAM P1c2 bank 4's row-11 readers end in request-route
    order, nearest the door first: (15,11) 54.6 us, (14,11) 62.8, (13,11) 69.4, (12,11) 74.3 (priced 73.2 for all);
    bank 6 42.3 .. 72.3; k512 M=128 bank 4 (15,11) 3.65 .. (12,11) 5.17. Requests are 1-flit packets on a static VC; once
    a door's backlog (requests in flight beyond the ~6.5 it holds, N9) fills the VC buffers back to a reader's injection
    router, that router serves its through port and its own reader in turn, so each merge downstream halves an upstream
    reader's share; a backlog that stays near the door leaves every reader its share (qkv4k M=1: 4 readers x 8 requests,
    25 queued, all readers within 0.1 us). Prototype `bsm2/rqtree.py` (one door's tree, 16 requests per link) gets the
    order, not the depth: bank 4's row-11 readers merge into bank 0's requests on the same VC (bank & 3 = 0 for both;
    row 11's ring carries both doors' requests through each other's routers). Same-VC crossings (`_noc.req_crossings`):
    bank & 3 leaves (4, 0) x 4 mutual and (6, 2) (head, lmh_odd), the XOR map (4, 1) x 4 one-way (head) and (6, 3) x 1
    (k16k M=64 P1c1k2, measured +1.1-1.5 % with it): counts alone do not order the maps (N9's "mixed"). VC map unchanged
    (bank & 3); §4 BSM2-1.
  - **R2-4 (rerun on p01t01, 239279, live op):** mtp_fc M=32 L1 picks P1c1k1 aside (not compact on this die) 6.82 us,
    the DRAM-input pick 7.55, onerect 7.47, k2 7.59: the L1 pick is the fastest amm plan here (p11t03's compact pick
    8.36 vs DRAM 7.46 was that die's compact layout, §4 R1-4 / R2-4).
  - Regression checks (`n11/checks.sh`, live at 21:55 vs live + BSM2's files): ab 50 / 13 -> 50 / 13, rc5 8 / 7 ->
    8 / 7, rc5d 8 / 7 -> 8 / 7, lb 0 / 928, noc 66 / 0, geo 780 / 0, kargs 7 passed both. [M; BSM2]
- **(N16, 2026-11-27) N15-2: 1D's missing per-call cost is the trace replay's boundary, not its span or its launch gap;
  priced per kernel range (`_mode1d.replay_us`).** `fp_model/N16_HANDOVER.md`, tools `fp_model/n16/` (harness
  `n16/hw/n16_pt.py`, runner `n16/hw/run_ab.sh`), TTOP qb2-120-p04t03 (jobs s1 run-20261126T233405-9d578d and ab
  run-20261126T235203-d9c7a1), tt-metal = the sandbox's `tt-metal-mixed` build (as N14 / N15).
  - **The trace-length split.** The contract's sustained time (§0.1) is the median per-call time of a 10-op trace
    replayed back to back. The same plan timed also as a 40-call trace gives us_L = P + E / L: P = the in-replay period
    (start to start of consecutive calls), E = the extra of each replay boundary (`N16_TL=40`; `n16/split.py`).
    Forced 1D / BANDS / 2D at 13 points of the live tree (M = 64-256, job s1):
    | mode | kernel ranges | E per replay (us) | E (k cycles) | E / 10 per call |
    |---|---|---|---|---|
    | BANDS | 3 | 2.6-3.4 | 3.2-4.6 | 0.26-0.34 |
    | 2D | 4 / 7 | 4.5-4.8 / 5.2-7.5 | 6.4-6.5 / 6.8-10.0 | 0.45-0.75 |
    | 1D | 5 / 8 / 25 | 6.5 / 6.7-8.5 / 14.6-14.8 | 8.8 / 8.5-11.5 / 19.7-19.9 | 0.65-1.48 |
    Ops over ~80 us show E near 0-4 us (the split's error there is 10 x the window spread). Own-clock stamps of 16
    consecutive calls (`n16/period.py`, both the ab4 and the s1 rings) show where: the step from the replay's last call
    to the next replay's first is +11-17.6 us (1D) while the call before it has its usual span; the extra is in the gap.
  - **Mechanism.** tt-metal's trace allocator (`tt_metal/impl/dispatch/simple_trace_allocator.cpp`) makes the first
    program of every replay `stall_first` with sync count 0 (wait for every worker) and sends its kernel binaries
    (`send_binary = !all_binaries_cached`: none are cached in the workers' config ring at the trace start); the later
    calls of the same program in the replay find their binaries cached and their config is written while the previous
    call runs. So a replay pays, serially after the previous call's end, the whole dispatch of one call: a fixed part
    and one multicast write per kernel range (a kernel's binary and common args to one rectangle of cores). The 1D
    program has 1 + 2 x rects(workers) + rects(receivers) kernel ranges (sender kernel; in1 and compute on the workers;
    in0 receiver on the workers but the sender): 5-8 for near / blind layouts, 25 for qsa_qg M=64 rows. Fit over the
    13 1D programs at their measured clock: E = 6455 + 536 x ranges cycles, rms 765 cycles. The BANDS and 2D programs
    pay less per range than this form gives (BANDS 3 ranges 3.2-4.6 k vs 8.1 k): their kernels' binaries differ;
    their own terms are their owners' (BANDS: BSM2, whose `REPLAY_US` documents but does not price it; 2D: PF).
  - **What the 1D price missed.** The in-replay period P is priced within -1.1..+1.1 us at M = 64-128 (gdn_out M=64
    L1 11.96 measured vs 12.05 priced, DRAM 12.21 / 12.47, qsa_qg 21.02 / 21.52, k512 8.30 / 8.46, qsa_merged M=128 L1
    29.07 / 29.06, gdn_inproj bf8 M=64 DRAM 28.90 / 28.70, ple_key 31.06 / 31.62, lmh_odd M=64 L1 74.69 / 75.41, sq4k
    M=128 DRAM 42.97 / 44.06, bf16_hifi2 M=128 L1 39.72 / 38.59, gdn_inproj bf16 M=128 DRAM 52.66 / 51.80); at M=256
    it is 4 % under (lm_head DRAM 83.02 / 79.67, ff1_8b DRAM 169.90 / 162.72). Inside P, the own-clock launch gap
    (BSM's method, `n16/period.py`, live kernels on the arg tables) is 0.93-1.03 us (gdn_out M=64 L1, qsa_qg M=64
    DRAM), below OVH_A + OVH_B x cores (1.55-1.63), and the own span is 0.31-0.77 us above the simulated one (gdn_out
    M=64 L1: one core's in1 block 2 lands 1.9 k cycles after the priced door time; `n16/owntl.py`): OVH_A carries both,
    so it is kept for the period. N15's "1.2-1.4 us under at every M" (N14-5's PVM_OVH 1.2) is E / 10 of the 10-call
    protocol, plus the span part at M = 256. N15's ab4 rings (N14's start tree, NoC1-writer wrappers still on per-core
    args) gave a gap of 0.94-1.78 us and E = 11-17.6 us: the arg tables (N14 item 7) cut both.
  - **Price (landed, `_mode1d.py`):** `estimate` = `C2.period(span, cores)` + `replay_us` = (T_REPLAY_CYC 6455 +
    T_KRANGE_CYC 536 x `kernel_ranges`) / AICLK / TRACE_CALLS (10, the contract's trace); `lower_bound` adds the same at
    F_MAX; `kernel_ranges` counts `program_1d`'s ranges from the layout (`n_rects` = `_hw.rects_crs`' rectangles; equal
    to the hardware `info["kernel_ranges"]` on every 1D record of s1 and ab4). A tt_cfg (tt-metal's own program, no
    geometry) gets none. The planner now also sees that a rows layout's 25 ranges cost 0.67 us per call more than a
    near layout's 8.
  - Picks (offline, p03t08 geometry = p04t03's columns, rc7b points M = 33-512, `n15/pd.py`): 23 of 200 change
    against the live tree: 16 x 1D -> BANDS at M = 64 / 128 (gdn_out M=64 L1 / DRAM, bf16_hifi2 M=128 L1 / DRAM,
    gdn_inproj bf8 M=64 L1, bf16 HiFi2 / HiFi4 M=64 L1, ple_key M=64 L1, lmh_odd M=64 L1, qsa_merged M=64 L1, qkv4k M=64
    / 128, sq4k M=128 L1, ff1_8b / ff2_70b_tp8 M=64 L1), 5 x 1D -> 1D (attn_70b_tp4 M=64 L1 rows -> near: 25 -> 8
    ranges; ibw at ff1_70b_tp8 / ff2_70b_tp8 / gdn_inproj M=128 L1; gdn_inproj bf16 M=256 DRAM ibw 8 amm -> 16 tt),
    lm_head M=512 L1 and ple_key M=256 DRAM 1D -> 2D (margins 0.04 / 0.05 %).
  - **Combined A/B** (TTOP p04t03, job ab, `n16/hw/cases_ab.txt`, `n16/abcmp3.py`, summary `n16/out/ab_cmp.txt`): every
    point (rc7b, M = 64-512, DRAM / L1) whose pick in the live tree + N16 (C) differs from MAIN's 09:45 snapshot (S,
    `fp_model/main/snap_op`) or N14's start tree (B, `n14/base`): 99 points, arms interleaved, 2 rounds, order
    alternated, + the live tree as found (L) at the 23 points where C differs from it. C vs the faster of S / B:
    geomean -1.96 %; by M: 64 -1.9 % (19 points), 128 -5.4 % (21), 256 -2.4 % (35), 512 +1.8 % (24). Slower by > 3 %:
    15 points. 13 are 2D re-picks to a smaller ibw that C shares with L (PF's 2D model, `_cost2d`; §4 N16-1): k512
    M=512 DRAM ibw 16 -> 4 +12.9 %, sq4k M=512 DRAM / L1 ibw 8 -> 4 +8.1 / +4.2 %, qkv4k M=512 +6.5 / +5.8 %, ff2_8b
    M=256 ibw 16 -> 7 +6.3 / +4.9 %, lmh_odd M=512 +5.2 / +4.4 %, ff2_70b_tp8 M=512 ibw 7 -> 4 +4.0 / +3.2 %, ple_key
    M=256 DRAM ibw 5 -> 4 +3.4 % (L's 1D +2.7 %), bf16_hifi2 M=512 L1 ibw 8 -> 4 +3.1 %; router M=64 L1 BANDS k5 vs k2
    +3.7 % (QKV-4); and one 1D pick, gdn_inproj bf8 M=128 DRAM: 1D 33.56 vs BANDS 31.92 us (+5.1 %), where BANDS is
    priced 33.28 (1.4 us over its run) and 1D 32.50 (1.06 under: P 0.55 under and E 14.0 k cycles vs 10.7 k priced).
    At M = 64-128 the 20 BANDS -> 1D losses of N15's A/B are gone: those points pick BANDS again (gdn_out M=64 L1
    11.50 vs L's 1D 12.80, bf16_hifi2 M=128 L1 37.91 vs 40.55, sq4k M=128 L1 39.52 vs 42.41, bf16_hifi2 M=128 DRAM
    39.87 vs 44.38 (S / B's 1D rows), qsa_merged M=64 L1 24.15 vs 24.84, lmh_odd M=64 L1 73.39 vs 75.49, ...), while the
    1D wins stay (lm_head M=128 L1 -11.1 %, gdn_inproj bf16 HiFi4 M=128 L1 -8.5 %, ff1_70b_tp8 M=128 DRAM / L1 -6.6 /
    -4.3 %, lm_head M=256 DRAM -14.8 %, ff1_8b M=512 DRAM -11.9 %, lmh_odd M=256 L1 / DRAM -10.5 / -8.1 %). C vs L at
    the 23 points: geomean -1.92 %, 14 faster by > 1 %, 5 slower by > 1 % (at most +3.6 %: gdn_inproj bf16 HiFi2 M=256
    DRAM 1D ibw 8 amm -> 16 tt 59.68 -> 61.82; gdn_out M=64 DRAM 1D 13.00 -> BANDS 13.40, BANDS' own replay share
    unpriced). Priced vs measured (10-call protocol, C arm): 1D median +0.9 %, mean |err| 2.3 % (42 records).
    Measured AICLK vs priced over all 233 records with a clock: mean |diff| 0.02-0.03 GHz.
  - Regression checks (`n11/checks.sh`, live tree with / without N16's `_mode1d.py`): ab 50 / 13 both, rc5 8 / 7 -> 8 / 8, rc5d 8 / 7 -> 8 / 8 (8-9 more picks on measured plans:
    215 -> 224, 217 -> 225; the new "> 3 %" is gdn_out M=64 BANDS c1 / c2 against another cs in the old p01t01 sweeps,
    14.09 / 14.20 vs 12.91 / 12.19: a BANDS cs choice, G29b's family; one 1D loss leaves, ff2_70b_tp8 M=64 L1), lb 0 /
    928, noc 66 / 0, geo 780 / 0, kargs 7 passed both. [M; N16]
- **(BSM3, 2026-11-27) BANDS request-tree shares, K-split tail from its zones, R2's full-vs-twin rule: candidate NOT
  landed (4 measured pick regressions without a mechanism).** Candidate `fp_model/bsm3/fin` (live + `_cost_bands`,
  `_bands`, `_l1s`, `_mlp`, `kernels/mlp_astream.cpp`); handover `fp_model/BSM3_HANDOVER.md`; hardware exabox 239426 /
  239427 / 239452 (p04t04, p01t01). What it carries: the weight readers' requests replayed request by request
  (`_ReqNet`, `req_tree`: 16-request FIFO router inputs per (link, VC, dateline), round robin per request, a door
  accepting 6.5 and streaming one response at a time; stamped per-reader last block rms 2.76 -> 1.04 us on 23 BANDS
  programs), wstream's issue cost `C_WISS` 183 per piece, REQ_A only at an idle door (`REQ_A_QUEUED`), the request VC
  map chosen per plan (`VC_MAPS`, wstream arg 16), the per-member write queue, activation page responses sharing links,
  the K-split tail, C_BLK_NOC only while data lands, the fused MLP's phase-B write VC (live raises on a fused DRAM-output
  MLP without it).
  - **K-split add per partial = C_KS_PASS 50 + tiles x (C_KS_UNP 130 + C_KS_PCK 25).** Zones in compute.cpp's add loop
    (239452; qsa_kv M=32/64/128 k8, router M=64 k5 / M=128 k2 / k5, mtp_fc M=128 k5; own clock, all one tile wide):
    the first pass's unpack of fp32 partials to Dst (TRISC0 K_UNP) 90 / 220 / 480 cycles for 1 / 2 / 4 tiles (+130 per
    tile: 4 KB at 32 B/clk); the pack side after it 49 / 57 / 123; the rest of the period 46-59. Against the per-partial
    totals 192 / 336 / 649 (qsa_kv) and 358 / 679 (router, 2 / 4 tiles): 205 / 360 / 670 / 360 / 670. Replaces BSM3's
    fitted 40 + 142 per row + 9 per tile: the cost follows the tiles (the router totals were one tile wide, not two).
  - **REQ_A at queued requests: hidden is the supported form, with a residual.** Probes: 2-16 KB queued requests run at
    the channel (46.4-46.8 B/clk), 1 KB at 43.5 (command-bound, ~23.5 cycles per request: no BANDS piece is that small
    except bf4 cs 3). Stamped cs 2 / 3 readers land +0.3..+1.1 us after the hidden replay and 0.1..1.75 us before the
    paid one; N16's in-replay BANDS periods (5 programs) are within -0.6..+0.7 us hidden, paying moves two of them and
    gdn_inproj bf8 M=128 DRAM to 1D (+4.8 %). The cs 3 head miss (686 priced, 731.7 measured) is not REQ_A (16 KB
    pieces, equal request counts at every cs): bank 4's door loses ~1/4 of bank 0's responses passing its router
    eastwards on row 11 (63.5 / 61.5 / 60 GB/s at cs 1 / 2 / 3, other banks 63-64): §4 G29b.
  - **R2 (`_bands._r2_pair`):** a resident full shape is compared with its 900 KB ring twin carrying its priced write
    delay (wr_chan; the twin's writes follow its last chunk), twin eligible on <= 3 laps; all six measured pairs in the
    measured direction (gdn_inproj bf16 HiFi2 M=128 51.09 vs 49.12 priced, 52.94 vs 50.48 measured). Replaces
    `wr_tie`, which only acted within TIE.
  - **Why not landed.** Pick A/B vs MAIN's 09:45 tree (S): geomean 0.981 (DRAM half) / 0.975 (L1 half), but at M =
    64-128 four picks are > 3 % slower: gdn_out M=64 L1 P1c2 +17.7 % (13.53 measured, 11.28 priced), bf16_hifi2 M=128
    L1 P1c2 +9.9 % (43.37 / 37.01), qsa_qg M=128 DRAM P1c3 aside +12.3 % (30.83 / 26.80), qsa_merged M=128 DRAM P1c2
    aside +4.6 % (onerect 27.84 measured is priced 30.17: the write queue adds 0.8 us to its output tail). Checks
    (`n11/checks.sh bsm3_final`): ab 53 wrong / 13 > 3 % (bsm3_0 50 / 13), rc5 5 / 5 (8 / 7), rc5d 5 / 5 (8 / 7), lb 0 / 928, noc 66 / 0, geo 780 / 0, kargs 7 passed. §4 BSM3-1 / BSM3-2.

- **(TRC, 2026-11-27) What a traced call costs beyond its in-replay period, and its context: the replay boundary is one
  program's whole dispatch, paid once per replay; in a model's trace a call costs its in-replay period. The planner
  prices that (model-like) context; `_mode1d`'s fitted replay share is replaced by the mechanism, reported, not priced.**
  `fp_model/TRC_HANDOVER.md`, tools `fp_model/trc/` (harness `trc/hw/trc_pt.py`, `trc_rel.py`, runner `run_trc.sh`;
  analysis `trc_an.py`, `rel_an.py`, `eval_e.py`, `blocks.py`, `prof_an.py`), exabox job 239524 (qb2-120-p01t01 die 0,
  tt-metal main 21a3626 built in the container), the live tree as of 03:20 CET (`trc/trees/start`).
  - **Mechanism (source: aa12bcf, 27250736 and main 21a3626 identical in `simple_trace_allocator.cpp`,
    `cq_dispatch.cpp`, `trace/dispatch.cpp`).** A program's dispatch on dispatch_d is SET_WRITE_OFFSET, [stall],
    CBS_SEMS_CRTAS (a multicast chain per destination rectangle: the CB / semaphore rectangle and every kernel group's
    rectangle for its common args), [PROGRAM_BINARIES: a linked chain of the group's RISC binaries per kernel-group
    rectangle], LAUNCH (a multicast per kernel-group rectangle), NOTIFY dispatch_s, which sends the go signal to every
    worker when the previous program's workers are done. Every multicast not linked to the previous one waits for a
    full write barrier first ("workaround mcast path reservation hangs"), so each further rectangle costs a multicast
    round trip from the dispatch core. Binaries: at capture the trace allocator plans the 69 KB kernel-config ring
    (`l1_unreserved_base - KERNEL_CONFIG`) from empty: a node sends its binaries when they are not resident (the first
    call of each program in a replay, and every call whose region was evicted: Belady-like, regions used in the last 7
    programs avoided); not "on every program change". Inside a replay each dispatch (with or without binaries) runs while
    the previous program runs; the go waits only for the previous program's completion (in-replay launch gap, BSM
    T_LAUNCH_CYC 911). Each replay begins with RUN_MSG_REPLAY_TRACE to every worker and a wait for all their acks, then
    its first program is written (stall_first, sync 0) with its binaries (first prefetcher-cache use: a DRAM read of the
    binaries): E = reset handshake + that program's whole dispatch, serially after the previous replay's last call.
  - **Per-command costs (dispatch-core profiler zones of traced replays, own clock, `trc/out/prof*`, `trc/blocks.py`; less
    ~80 cycles of markers per zone).** One-rectangle BANDS program (110 cores): cached 2.08 k cycles (config chain 310 +
    barrier 740 = the full-grid multicast round trip + launch 280 + notify 770 + SWO 210), with binaries 3.07 k (binaries
    1020); each further config destination +611-730 (`DISP_CFG_CYC` 640), each further kernel-group rectangle's launch
    +520-573 (`DISP_LCH_CYC` 550) and binaries +780-827 (`DISP_BIN_CYC` 800, ~12 KB per rectangle); replay reset wait
    1098 + ~300 (`DISP_RST_CYC` 1400). Rectangles per program: BANDS n_kg = n_cfg = its core rectangles (1); 1D n_kg =
    1 + rects(workers but the sender), n_cfg = n_kg + 1 (CB / semaphores on the bounding box): near 4 / 5, rows 8-9;
    2D n_kg = 4 (2 for one grid row), n_cfg = n_kg + 1. In-replay dispatch (`_cost2d.dispatch_cyc`, cached): BANDS 2.1 k,
    2D 10x1 3.5 k, 1D near / 2D 4 groups 6.3 k, 1D rows 11.1 k cycles; with binaries 3.1 / 5.7 / 9.7 / 17.6 k.
    ttnn.add 32 x 5120: 7.0-7.2 k in-replay (unique per-core RTAs 4.5 k): its back-to-back period 5.32 us is its
    dispatch (7.18 k at 1.35 GHz).
  - **E from the mechanism vs measured (no adjustment; `trc/eval_e.py`, 378 records of TRC c1 / rel and N16 s1 / ab,
    P < 80 us, AICLK >= 1.3 GHz):** median +0.13 k, rms 1.05 k cycles. BANDS (225 records) 4.47 k priced vs measured
    median -0.00 k; 1D near (54) 11.08 vs 7.2-11.5 k (+0.43); 1D rows (53) 19.0-21.0 vs 17.8-21.5 (+1.1-1.3); 2D one row
    (7) 7.10 vs 6.4-6.5 (+0.66); 2D 4 groups (38) 11.08 vs 6.9-10.1 (+1.93: the rectangles' distance from the dispatch
    core is not in the form, §4 TRC-2). Replaces N16's fit (1D only, 13 programs, rms 765).
  - **The contract question: a model-like trace (c1, `trc/out/c1/trc_an.txt`).** 5120x5120 and 1536x2560 bf8 HiFi2
    DRAM, M = 1 / 32 / 64 / 128 / 512, forced BANDS / 1D / 2D, auto, and tt-metal's default `ttnn.linear`; each timed as
    10- and 40-call traces (P, E) and as A's marginal cost in four contexts, t([A, X] x L) - t([X] x L) split the same
    way: add (ttnn.add, a dispatch-bound short op), mmB (another automatmul program), ev (6 other automatmul programs per
    cycle: the 7 binaries exceed the ring, so every call re-sends its binaries), ttev (6 ttnn.linear). Result: in every
    context A costs its in-replay period P, never E or E / 10: ev - P median +0.06 us (59 clean amm records incl. TRC
    rel, p10 / p90 -0.28 / +0.33), tt +0.03 (35); mmB -0.07..+0.08; add -1.2 / -2.7 us at every A (the add's own
    period drops from its 5.3 us dispatch floor to its kernel when a long op hides its dispatch). Re-sent binaries cost
    nothing while the previous op runs longer than the dispatch. At TDP-limited points (5120 M=128 / 512) the context
    moves the clock (+-4-16 us), a power effect, not dispatch.
  - **Decision: the planner prices the model-like context (§0.1 item 8).** A model's trace holds hundreds of ops per
    replay, so E per call is ~E / 500; the contract's 10-call protocol adds E / 10 (BANDS 0.33 us, 1D near 0.8, rows
    1.4, 2D 0.5-0.75, tt-metal's runC winners 0.4-1.2 us, median 9.9 k cycles vs automatmul's 4.5 k). `_mode1d.estimate`
    no longer adds `replay_us`; `_mode1d.dispatch_terms`, `_cost2d.dispatch_terms_2d` (wired into `_cost2d.estimate`'s
    terms) and `_cost_bands.dispatch_terms_bands` (not wired: `_bands.plan` is BSM4's) report `disp` (in-replay
    dispatch), `disp_bin` (with binaries) and `replay10` (E / 10 for contract comparisons). 1D's period gains the
    in-replay dispatch as its floor (`max(C2.period, disp)`, a program repeated back to back cannot launch faster than
    its dispatcher writes it; binds only below ~4.7 us near / 8.2 us rows; **FLR (§2.27) replaced it by `disp_bin`,
    the dispatch with binaries, in 1D and 2D**); 2D keeps C2.period's FLOOR, BANDS its
    launch_floor (both the same mechanism, measured).
  - **Mode picks** (offline, p03t08 geometry, rc7b M = 33-512, `n15/pd.py`, `trc/pd_start_cand.txt`): 23 of 200 change,
    all back to the pre-N16 1D picks at M = 64-128 (gdn_out M=64 DRAM / L1, bf16_hifi2 M=128 DRAM / L1, qkv4k M=64 / 128
    rows, sq4k M=128 L1, ff1_8b / ff2_70b_tp8 / ple_key / gdn_inproj M=64 L1, ...) and ibw changes inside 1D. In c1 the
    model-like ranking already differed from the contract's at 2 of 10 points (1536x2560 M=128: P 1D 18.03 < BANDS 18.70
    while us10 BANDS 18.82 < 1D 18.99; 5120x5120 M=64: P 1D rows 61.96 < BANDS 62.13 while us10 BANDS 62.12 < 1D 63.05).
    Where 1D still loses in P (N16 s1: gdn_out M=64 L1 1D 11.96 vs BANDS 11.18, bf16_hifi2 M=128 L1 39.72 vs 37.62, sq4k
    M=128 DRAM 42.97 vs 41.90) the cause is BANDS' in-replay over-price (priced 12.35 / 39.03 / 44.04; N16's "BANDS
    over-priced 0.6-1.5 us at M = 64-128"), which N16's 1D replay share was masking: §4 TRC-1 (BSM4). A/B on hardware:
    exabox p01t01 (`trc/hw/cases_ab.txt`, `trc/ab_an.py`, `trc/out/ab/ab_an.txt`): the 23 points, each tree's own auto
    pick on this die (14 differ), 2 rounds, order alternated, timed as 10- and 40-call traces and in the ev context.
    Changed picks, TRC / start geomean: contract (10-call) 1.012, P 0.997, ev 0.998. Faster in P: gdn_out M=64 DRAM 1D
    12.08 vs BANDS 13.04 (-7.4 %), qkv4k M=128 DRAM rows 62.45 vs 64.64 (-3.4 %), ff1_8b M=64 L1 rows 128.08 vs 132.50
    (-3.3 %), lm_head M=512 L1 1D 159.84 vs 2D 164.53 (-2.9 %). Slower by > 3 % in P: gdn_out M=64 L1 1D 11.75 vs BANDS
    11.16 (+5.3 %; BANDS priced 12.22, 1.06 over its P), bf16_hifi2 M=128 DRAM 1D 43.08 vs BANDS 41.32 (+4.2 %; 1D priced
    40.86, 2.2 under its P), sq4k M=128 L1 1D 42.70 vs BANDS 40.47 (+5.5 %; BANDS 1.35 over, 1D 1.32 under). Each is an
    in-replay price error (BANDS over at M = 64-128 L1, 1D under at M = 128 4096 x N), not a replay term: §4 TRC-1, TRC-6.
  - **tt-metal comparison under the model-like context** (TRC rel: the 25 release shape-precisions x M = 1 / 32 / 64 / 128
    / 512, DRAM track, automatmul auto vs MAIN runC's winning tt key, same die, `trc/out/rel/rel_an.txt`): 125 pairs,
    geomean automatmul / tt 0.836 by the contract (10-call) vs 0.847 by P; decode 0.842 -> 0.854, mid 0.804 -> 0.817,
    prefill 0.890 -> 0.896; no verdict changes at a 1 % band; the largest moves are small ops against tt's 1d_in0
    (8-12 us per replay): k512 M=1 0.754 -> 0.820, tiny M=1 0.684 -> 0.719. tt-metal's winners pay more per replay (DRAM-sharded
    families run 3 programs per call on the DRAM track; 1d_in0 has more kernel groups), so the 10-call protocol favours
    automatmul by ~1 point.
  - **Fewer kernel ranges (merging rectangles): not worth building.** Each kernel-group rectangle costs ~2.0 k cycles per
    replay (config + launch + binaries), 0.15 us per call in the contract and nothing in a model's trace unless the
    dispatcher is the bottleneck (a run of ops each shorter than its own dispatch). 1D rows vs near: +10 k cycles per
    replay (0.74 us per call in the contract only); in-replay dispatch 8.2 vs 4.7 us, below every rows plan's period.
  - Regression checks (`n11/checks.sh`, start = live as found vs + TRC's `_mode1d.py`, `_cost2d.py`, `_cost_bands.py`):
    ab 50 / 13 -> 50 / 13, rc5 8 / 8 -> 8 / 7, rc5d 8 / 8 -> 8 / 7 (picks on measured plans 224 -> 215, 225 -> 217: N16's
    start state), lb 0 / 928 both, noc 66 / 0 both, geo 780 / 0 both, kargs 7 passed both. [M; TRC]

### 2.19 Switches: two public knobs, experiment hooks in `_debug` (S2, 2026-11-25)

- **Decision:** a deployment sets at most `AMM_CACHE_DIR` and `AMM_DIE_CONTOUR` (§2.10). Every other choice is a
  constant or a planner decision. Experiments that force a priced candidate, add profiling or turn a fast path off for
  verification go through `automatmul/_debug.py`: `with _debug.force(ASIDE=1): ...` in one process, or
  `AMM_DEBUG="ASIDE=1,2D_IBW=8"` for a subprocess (read once at import; probes copy this one variable). Hooks: MEMO,
  ARGTAB, NOCSWAP, ASIDE, COMPACT, IN0_SENDER, 2D_IBW, 2D_SUB, WDIST_RA, ACT_FAST (0 / 3 / 4), ACT_ROWS, MLP_XZONE,
  MLP_ONLY (was `F1_MLP_ONLY`). An unknown name raises.
- **Why:** several switches were read in two places at different times (import vs per call, model vs builder), so an
  A/B could measure one thing and price another; `automatmul.switches()` could not toggle the import-time ones; and
  `_mode1d.env_key` scanned the whole environment on every plan lookup (~520 us in a k8s pod, §2.16).
  (qwen38-mm-bw/fp_model/SWITCHES.md, principles 1-3.)
- **Cache keys:** `_debug.key()` (the hooks in effect, plus fixed lookups of the seven per-call `AMM_1D*` switches
  until they move here) is in every plan key (`_bands.plan`, `_mode1d.plan_1d` via `env_key`) and in the program keys
  (`_bands._programs`, `_mlp`). `force()` bumps the call-cache generation (`_dispatch.ENV_GEN`) on entry and exit.
  `switches` / `reset_caches` left the public API (`_debug.switches` sets the remaining environment switches in tests).
- **Removed in this step** (each losing path is a §3 row): AMM_TH16, AMM_NO_FW_READ, AMM_ARGTAB_KB0 / _MAX_KB (1 / 64 KB
  constants), AMM_RING_SENDERS (1), AMM_FAST_MM, AMM_ACT_FAST forms 1 / 2, AMM_ACT_ROWS (hook only), AMM_P32, AMM_W_STATEFUL,
  AMM_ACT_CREDITWIN, AMM_ACAP, AMM_IN0_STATEFUL, AMM_2D_WR1, AMM_2D_N0W, AMM_2D_IN0_EAST, AMM_ROWS_N1 / _TH / _CORNER,
  AMM_MLP_BGATE / _BHOLD; public `prepare_weight(layout=, k_order=)`; `calibrate_clock(device)` takes only the device
  (`_clockcal.measure_contour` keeps the internals for probes).
- **Still environment switches** (active A/B users; SWITCHES.md steps 2-3): the `_cost2d` C toggles, AMM_IN0_PFCAP /
  PFMIN, AMM_2D_FASTBLK, AMM_2D_UNEVEN, AMM_2D_PCN_WIDEN, AMM_2D_OUT_IN_PARTIALS, the `_cost_bands` MC_* terms,
  AMM_BANDS_L1 / _WRES / _PRICE, AMM_ACT_CORNER, AMM_ONERECT, AMM_1D*, AMM_2D_REM and the `_ccl`
  switches. Older sections of this file name switches by their old environment names; for the moved hooks read
  `AMM_X=v` as `AMM_DEBUG=X=v`.

### 2.20 Vocabulary head: slot-padded weight rings (VOC, 2026-11-26)

Qwen3.8-27B's head per die is 5120 x 62080 bf8 HiFi2 (vocab 248320 / 4 dies; 337.7 MB per die), called at M = 1-32
(decode 1-32 rows, verify B8 x 4 = 32, drafter 8 / 32 with fp32 output, prefill's last row 1). Before VOC the model ran
it as 3-4 automatmul column-chunk calls + concat (`amm_hooks.AmmLMHead`) or on tt-metal. Notes, scripts and raw data:
`qwen38-mm-bw/fp_model/VOC_HANDOVER.md`, `fp_model/voc/`.

**Why it failed (G29).** Nt = 1940 = 8 x 242.5, so the 32 strips are 60 or 61 tiles (tt-metal's DRAM-sharded tensor,
8 shards of 243 tiles, gives the same: 61 + 61 + 61 + 60). Every mode, offline (`voc/repro.py`, stub device):
- BANDS: `width_rings` needs one cb_in1 ring of L tiles, L a multiple of both widths (one CB size per buffer index,
  §1.2 K14; per-width CBs / binaries split the program into 28-39 core ranges, §2.3). kb = 1 (a 61-tile row is 66 KB,
  over the 16 KB request), D = 8: L <= 8 x 61 = 488, LCM(60, 61) = 3660. cs 2 (30 / 31): LCM 930 > 248; cs 3
  (20 / 21): 420 > 168; ks 2: the same widths. Every BANDS (P, cs, ks) was None at every M: M <= 32 had no plan.
- 2D is not considered at M <= 32 (§2.1; priced 1110 us there, 3 N chunks of 11 cores); 1D only M 33-512; ROWS needs
  Mt >= cores; L1S uses the BANDS shapes. At M >= 128 2D / 1D planned (N-chunked), BANDS did not.

**Chosen: a slot-padded ring where no LCM ring exists.** `_bands.width_rings` keeps the LCM search; when it finds no
L within D x wmax and the strip is not resident, every width gets D slots of kb x wmax tiles (`ring_slot`); a narrower
strip's block (kb x w tiles, row stride w) fills the front of its slot. Kernels take the slot as the define
`AMM_WSLOT` (wstream.cpp: reserve / push / forward / L1 address in slots, no 16 KB piece crosses a padded block's end;
compute.cpp: waits, pops and KCB window offsets in slots). `_l1s.program_gather` the same.
- Why not fix A (pad the strips to 61 tiles in DRAM): +0.6 % bytes = ~4 us on a 667 us stream, and tt-metal's
  DRAM-sharded tensor (read in place) cannot be padded. Why not fix B (a second cb_in1): a second CB index per width
  doubles the CB descriptors and the compute binary's width template, for nothing the padded slot does not give: same
  L1 as the widest strip's ring (D x kb x wmax), one CB size, one binary, one core range per kernel.
- The LCM ring stays wherever it exists: it gives the narrow width more slots in the same L1, and no plan that had a
  ring changes. Offline A/B (live tree with / without VOC, `voc/abcheck.sh`): ab, rc5, rc5d CSVs byte-identical; lb,
  noc, geo, kargs identical. No sweep structure uses a padded ring (`voc/padscan.py`: only the head and the test shape
  4096 x 9728, widths 9 / 10).
- Model: `_cost_bands.build` takes the same rings; a padded narrow strip's mean piece is blk / ceil(blk / 16 KB).
- No new switch; `AMM_WSLOT` appears only in programs that pad (every other program's binaries and JIT hashes are
  unchanged). Debug hook `BANDS_SKIP=c|r|cr` (compute / weight reads skipped, wrong output) for stream probes.

**Measured (traced, 10-call trace, 1 s warm-up, median of 5 x 0.2 s, AICLK from a wall-clock stamp kernel, randn,
weight / sqrt(K); ttnn 0.81.1 wheel; PCC vs fp64 0.999963 on every automatmul point, fp32 output 0.999965).** Single die
(us per call; amm = the planner's own pick):

| M | p11t03 amm (final tree, mesh) | p11t03 ttnn.linear (mesh) | p11t03 tt-metal best single die | p01t01 amm single die | p01t01 tt-metal best single die |
|---|---|---|---|---|---|
| 1 / 8 | 746.2 (BANDS P1c2k1) | 888.9 | 780.9 (DRAM-sharded w3 bw2 in40) | 724.8 | 760.9 (DRAM-sharded w3 bw2 in80) |
| 32 | 731.5 (P1c3k1) | 888.8 | 780.9 | 724.3 | 760.9 |
| 128 | 794.7 (P1c3k1) | 1007.6 | 1006.6 (1D in0 ibw 2, mesh) | 807.4 | 1098.5 (ttnn.linear) |
| 256 | 1415.0 (2D, 3 chunks) | 1381.4 | — | 1495.2 | 1495.1 (ttnn.linear) |
| 512 | 2059.9 (2D, 4 chunks) | 2047.1 | 2006.8 (1D in0 ibw 4, mesh) | 2392.4 | 2330.1 (ttnn.linear) |
| 1024 | 4003.3 (2D tr, 4 chunks) | 4129.4 | — | — | 4661.4 |
| 2048 | 8028.0 (2D tr, 8 chunks) | 8153.7 | — | — | 9284.7 |
Single die on p11t03 (final tree): 745.9 / 746.2 / 731.5 / 792.7 / 1399.1 / 2001.7 / 4003.2 / 8005.7 us at M = 1 / 8 / 32
/ 128 / 256 / 512 / 1024 / 2048 (`fp_model/voc/final_p8_p11t03.jsonl`). Earlier tree states: `voc/main1_res.jsonl`, `exa_p*.jsonl`.

- Forced cs 1 on the head: 698.5 (p11t03), 696.2 (p01t01) at M = 1-32: the best measured; §4 G29b.
- Four-die load (1 x 4 mesh, every die its head): no cost at decode, amm 746.3 / 746.4 / 731.6 / 796.0 at M = 1 / 8 / 32 /
  128 on p11t03 (every die 1.349-1.350 GHz; 1.32 at M = 128); at M >= 512 the dies run 0.99-1.11 GHz. L1 input / output
  733.8 / 733.5 / 721.8; in place on tt-metal's DRAM-sharded tensor (shard 243) 749.4 / 749.3 / 734.0; fp32 output
  (drafter head) 746.3 / 738.8 (M = 8 / 32). tt-metal's DRAM-sharded matmul on p11t03's mesh ran 1006-1013 (781 on one
  die), on p01t01's mesh 762.3 (= one die): a p11t03 mesh property of tt-metal's program, not of the load.
- tt-metal: DRAM-sharded with 1 worker per bank does not fit L1 (2.4 MB of CBs), 2 workers 1031-1109, 3 workers best;
  2D at M = 128 / 512 1287 / 2562 (per_core_N 177 leaves L1 for pcm <= 2); no single-program 2D / 1D config fits at
  M = 2048, the default is the best single call.
- M >= 256 runs 2D with the planner's 1-4 N chunks (a wider N-chunk search was tried and removed: §3 "VOC wide-N").
  The 2D model runs 13-18 % under at M = 512-2048 on p01t01 (e.g. 7630 priced, 8636 measured), and amm's 2D at M = 512
  is not ahead of tt-metal on every die: an open 2D item (§4 G29c).
- **2D L1 check counted the output CB unpadded (fixed, VOC).** `program_2d` sizes the output CB with one sw-wide slot
  per subblock (pcno_cb = ceil(pcn / sw) x sw) but `_cost2d.candidates`, the in0-slot rule (`_cost2d` x2) and the
  builder's own in0-slot rule (`_mm2d`) counted pcm x pcn (+ only a remainder's slot). The head's M = 1024 / 2048 plan
  (transposed, pcm 3, pcn 49, sub 1 x 4, 3 in0 slots) allocated 1,421,824 B of CBs against a 1,409,024 B room (device
  opened with l1_small 24 KB + the dispatch arena) and tt-metal refused it (p01t01, exabox 238928: "circular buffers
  clash with L1 buffers ... 1531904 / 1533568"). All four sums now add pcm x (ceil(pcn / sw) x sw - pcn) output tiles;
  the builder then keeps 2 in0 slots there (1,397,248 B). Offline A/B on the live tree with / without: ab, rc5, rc5d
  CSVs identical (`voc/abF0F.sh`).
- A 1D plan for the head at M = 128 with 29 KB strip-segment requests (pcn 27, priced 734.8 before K17) hangs: reproduced
  on p01t01 twice (exabox 237771); K17 (N14, §1.2) removes those candidates, so M <= 128 plans BANDS again.

**Open (§4 G29b): the BANDS pick for the head is cs 2 / 3, cs 1 measures 5-7 % faster.** Priced cs 1 683.6, cs 2
681.9, cs 3 678.8 (all channel-bound, t_bank 667.9); measured 698.5 / 748.2 / 731.5 (M = 8, th 32, p11t03). Located with
the weight stream alone (`BANDS_SKIP=c`, p01t01): cs 1 677.7 us (498 GB/s, 1.5 % over t_bank), cs 2 717.9, cs 3 719.1:
the loss is in the stream. Ruled out: the padded slot (cs 1 on 31232 / 30720 / 31744, padded or not, all stream at
~466 GB/s on p01t01), reader count and placement (30720 cs 2 / cs 3 stream at 351.8 / 356.0 vs cs 1 359.0), a short
tail piece per row (32768 cs 2, rows 16384 + 1024 B: not slow). What is left is specific to rows of 20-31 tiles read
row-strided (2-3 pieces per 22-34 KB row at a 66 KB stride): a DRAM-side cost of the address pattern (bank / page
conflicts between the 8-12 strided readers of one channel) is the candidate. Probe: the same rows read by one reader per
channel (`BANDS_SKIP=c` with readers only, by stride), then price it.
**BSM (2026-11-26):** the stride is refuted (contiguous rows stream the same); the loss is bank 4's channel (60-62 GB/s with
8-12 readers, unequal reader shares) and, at cs 1, bank 0 / 4 sharing request VC 0; the VC map (bank & 3) ^ (bank >> 2)
runs the head M=1 at 711.0 us (746.3): §2.18 BSM, §4 G29b, BSM-3.

### 2.22 Input handling: every public entry converts or refuses (FIX, 2026-11-27)

Decision: an input the kernels do not read as given is either converted to what they read (when that is one cheap,
always-correct op) or refused with `ValueError` before anything runs; never run as if it were something else. The
call caches key on every property their programs depend on. Handover with the exact changes (for the C++ port):
`qwen38-mm-bw/fp_model/FIX_HANDOVER.md`; scripts `fp_model/fix/`.
- **Collectives (FIX-1).** The gather reader addresses x as DRAM-interleaved pages (`xag_common.h` `page_noc`) and the
  fused RS paths' in0 sender bakes `IN0_DRAM` from the first call's x; the call key had no placement. Now x that is not
  DRAM interleaved is copied there (`_ccl._x_dram`, one `ttnn.to_memory_config`, freed after the call) for both AG paths
  and the fused RS paths (the split RS path's `automatmul.matmul` takes x as is), and the key carries (buffer type,
  layout). Also refused: RS x whose K is not the weight's per-die K, x in non-32x32 tiles, a mesh other than (1, 4) at
  prepare time, a gather K block (`kbw`) that is odd or does not divide the slice (it made `permute_k` drop rows).
- **Sharded route M cap (FIX-2).** `_l1s.matmul` priced GATHER as a forced BANDS plan, which skips `BANDS_MAX_M`; offline
  it picked GATHER at M = 512-1024 for 2560 x 256 / 352 and 2560 x 2048 M = 512 (`fix/plan_fix2.py`), outputs correct
  but on the unvalidated BANDS model. Unforced calls above M = 256 now take the converted interleaved plan (as the
  module doc, the README and `test_l1s_prefill_fallback` said); forced plans unchanged. Model cost where it moved:
  2560 x 256 M = 512 sharded in / out 14.7 -> 23.0 us priced (2D + two conversions), unmeasured either way.
- **DRAM-sharded output (FIX-3)** refused on both routes on entry. GATHER refused it only when it allocated the output:
  a preallocated DRAM-sharded `output_tensor` had its bytes written into worker L1 by the shard writers.
- **Preallocated output and call key (FIX-5).** `output_tensor` must match the default output's shape, dtype and tile
  (it was unchecked); the call key holds the whole input tile shape and the output's spec (a float32 output, or a
  32x16-tile input, replayed a memoized call before).
- Also: the DRAM-sharded weight wrap checks 32x32 tiles / leading dims (FIX-6); `mlp` checks K, dtype and tile before
  the fused program (FIX-7); README wording (bank-major K order removed; in place when ceil(N / 32) % 8 == 0) (FIX-4).
- Verified (exabox, 2026-11-27): main 21a3626 on qb2-120-p04t04 (job 239842): test_automatmul 164 passed / 2 skipped,
  _raw 110 / 1, _l1s 81 / 2, _mlp 17; _kargs 7 passed (job 240162, `--timeout 3600`: its planning fixture needs ~1000 s,
  over tt-metal's 300 s case limit). 27250736 on qb2-120-p01t01's (1, 4) mesh (job 240162), one process per case:
  test_automatmul_ccl 49 passed, 0 failed (11 new: AG x L1 / L1 width-sharded on fused / split, RS on fused / decoupled /
  split, input checks). No hang, no reset beyond the runner's.

- **IO (2026-12-01): every configuration a ttnn.matmul / ttnn.linear call brings is native, converted or refused.**
  Exact matrix with the serving mode, conversion cost and proving test per cell: `SUPPORT_MATRIX.md` (op dir).
  Handover: `qwen38-mm-bw/fp_model/IO_HANDOVER.md`; scripts and data `fp_model/io/`.
  - **Decision: an adapter in front of the core, not new kernels.** `matmul_io.cpp` (the public entry,
    `automatmul_matmul`) turns an input the kernels do not read into one they do with one ttnn op (typecast,
    to_layout, to_memory_config, transpose) and turns the kernels' output into what the caller asked for with one
    op (typecast, to_memory_config, copy into a preallocated tensor, add for a bias). `matmul()`, its call cache,
    the planner and every program are unchanged: they only ever see native configurations, so parity with `_pyref`
    is untouched (the adapter is C++-only, recorded in PORT_STATUS). Why: one op per conversion is always correct
    and its cost is one ttnn op; native kernel support per cell (bf8 output packing, a bias epilogue, bf8 activation
    unpack) is a per-mode kernel and cost-model change, justified only where the measured conversion cost matters
    (§4 IO-1..IO-3).
  - **Leading dims are a view, not a copy.** `[..., M, K]` against one weight is `[B Mp, K]` in the tile layout's
    own memory order (each batch's rows padded to whole tiles, Mp = padded M), so the adapter re-describes the same
    buffer (`ttnn::experimental::view`, logical = padded) and views the output back to `[..., M, N]` with the padded
    rows as padding. Cost 0; the padded rows are computed (M = 7 per batch computes 32), as tt-metal's fuse_batch
    does. Sharded inputs keep their shard spec (the 2D physical shape does not change).
  - **`dtype=None` is the input's dtype** (ttnn.matmul's rule; before IO it meant bf16). bf16 / fp32 outputs are
    packed by the kernels; bf8 / bf4 are typecast from bf16.
  - **Weights stay explicit.** A ttnn weight the kernels cannot read in place (`transpose_b`, L1, other N, row-major,
    fp32) is still refused by `matmul` with the `prepare_weight` call that converts it once (the 2.2 / FIX reasons:
    no hidden DRAM copy, no stale cache keyed by address). `prepare_weight` now converts any such device weight through
    the host, and `transpose_b=True` prepares an `[N, K]` weight (the weight records it; `linear(..., transpose_b=)`
    must match it).
  - **Uneven DRAM-sharded weights are read in place (CMP finding, 2026-12-02).** Llama-70B's BH W1W3_RING_MEMCFG
    shards a 3584-wide weight as 8 x 480 (15 tiles per bank, 7 in the last); `wrap_weight` stopped with a TT_FATAL
    ("expected 8 shards of [K, Wb*32]"). tt-metal allocates every shard at the full shard shape, so each bank's K rows
    are Wb tiles apart whether or not the shard is full: the strips keep row stride Wb and the last bank's strips are
    cut at the weight's last tile column (`sharded_strips`). Served in place where the cut leaves at most two strip
    widths (the BANDS programs' limit; 3584 / 480 gives 4 and 3); otherwise, and for any other DRAM-sharded layout
    (other bank sets or order, shard height != K), `ValueError` naming `prepare_weight`, which converts it through the
    host. Test `test_automatmul.py::test_automatmul_uneven_dram_sharded_weight` (that exact shape, M = 1 / 32 / 256 / 2048, DRAM and L1
    width-sharded input) and `_refused` (N = 3400 as 8 x 480: widths 4 / 3 / 2).
  - **ttnn.linear's arguments are accepted.** `compute_kernel_config.math_fidelity` is a plain weight's fidelity (a
    prepared weight's must match); fp32 accumulation always (an `fp32_dest_acc_en=False` request gets more accuracy
    than asked, never less; superseded by ISR-7, §2.25: `fp32_dest_acc_en=False` now runs a bf16 Dst); `packer_l1_acc` / `math_approx_mode` are the planner's. `program_config` and `core_grid`
    are ignored except `fused_activation` (taken when `activation` is None; a conflicting pair is refused) and
    `untilize_out` (row-major output). `global_cb` and `sub_device_id` are refused: the programs use the whole worker
    grid, and the prefetcher's ring is a different program shape.
  - **Bias = add after the matmul,** the activation as the add's post-activation (`act(a W + b)`, ttnn.linear's
    order); with a bias the kernels write interleaved and a sharded result is made after the add. Refused with
    SwiGLU (the bias would have to precede the fold).
  - **Tiny tiles:** native only where the planner has a tiny-tile plan (M <= 32, one batch). 16x32 tiles otherwise
    (and when the planner finds no plan) are retiled to 32x32 (to_layout through row-major; nothing ran before the
    planner's refusal). 8x32 and 32x16 tiles are refused there: ttnn's device untilize returns wrong data for them
    (§4 IO-4), and a conversion that computes garbage is worse than a refusal.
  - **`last_info()["io"]`** lists the conversions of the weight's last call (`in0: ...`, `out: ...`, `bias: ...`), and
    the L1S conversion route's own copies (`route: ...`), so a test or a user can see which cells ran converted.
  - Before / after (what was refused and is accepted now): bf8 / bf4 / fp32 / row-major / other-tile / DRAM-sharded
    / block COL_MAJOR inputs, leading dims > 1, bf8 / bf4 outputs, DRAM-sharded outputs, preallocated outputs of
    another spec, bias, transpose_a / transpose_b, compute_kernel_config / program_config / core_grid / output_tile /
    optional_output_tensor arguments. Still refused: SUPPORT_MATRIX.md "Still refused".
  - Verified [M] (BH Galaxy chip, TTOP bh-glx-120-d08u14 / d06u02 chip 0, 2026-12-01/02): test_automatmul_io 421
    passed, the rest of the suite 950 passed (GLX-11's node deselected), 0 failed. QB2 (TTOP qb2-120-p04t03, main
    21a3626, 2026-12-02): 1378 passed, 0 failed over every file but ccl (incl. the uneven DRAM-sharded weight cases);
    ccl one process per case (the release protocol): 49 / 49; in one process: 25 passed, then a segfault inside
    matmul_reduce_scatter (priced, S = 1024), open (§4 IO-6). QB2 conversion costs agree with the Galaxy's within ~1 us
    at decode (SUPPORT_MATRIX.md "Costs"). kargs (device-free, sandbox): quick 7 passed; full 7 passed
    (--timeout=14400; 3600 s is too short for its planning fixture on the loaded sandbox).
    Converted-cell cost (traced, us over the native call, `fp_model/io/io_cost.py`): bf8 out +1.6..+2.1 at M = 32,
    +16 at M = 512 (2560 x 4096); bf8 in +4.6..+9.7 / +13; bias +2.6..+3.5 / +23; fp32 in +4.8..+20; batch fold
    +1.1..+1.4 at decode (the padded rows). ttnn.linear (program_config None) is slower on every one of these cells
    and refuses row-major / DRAM-sharded inputs and DRAM-sharded / block COL_MAJOR outputs.

### 2.21 Blackhole Galaxy: what differs, what was changed, how it compares with tt-metal (GLX, 2026-11-27)

Measured on exabox `bh_110a_sc16` (bh-glx-110-a07u02 / a07u08 / a07u14 / a08u08, chip 0 each), tt-metal main
21a3626, the op as of 2026-11-27 05:15 UTC plus the GLX changes below. Notes, scripts, data:
`qwen38-mm-bw/fp_model/GLX_HANDOVER.md`, `fp_model/glx/`.

**The chip as automatmul sees it.** [M]
- 12 x 10 = 120 workers (translated x 1-7, 10-14; y 2-11). Galaxy chips disable one Tensix column (firmware
  `tensix_col_disable_count: 1`, p300c 2; `harvest_mask` one bit: physical column 14 or 13 on the chips used) and
  dispatch keeps one column (WORKER, COL axis, as on p300c). The planner reads the grid from the device; the BANDS /
  2D / 1D / ROWS candidates simply have a twelfth column. The live planner's physical-column guess for 12 columns
  (`phys_columns`: 1-7, 10-14) is off by one column east of the harvested one (hop latencies only; §4 GLX-5).
- DRAM: 8 banks, the reader anchors tt-metal reports equal the p300c ones (bank 0 at logical (0, 9) ... bank 7 at
  (7, 4)): the doors are `EP_NOC0`, §1.1 D1-D3 unchanged.
- Firmware 19.16.0 (table GALAXY_REVC: asic_fmin 800 MHz, TDP 130 W, no Doppler); **site TDP cap 75 W per chip**
  (`hwmon power1_max` on all 32 chips of every node; exabox inventory `tt_tdp_nodes` default). All 32 chips are on
  PCIe; opening one device starts all 32 (~5 s per process).

**Clock: the 75 W contour and how it is measured.** [M]
- A 75 W chip sits on the 0.800 GHz clamp (§1.8) from the contour probe's 88-core load up, at every precision; at
  32 / 55 cores it runs 1.12-1.22 / 0.83-0.97 GHz (four chips within +-3 %). The p300c default (p03t08, 125 W) gives
  ~30 % more clock at 55 cores and 21-26 % more at 88. `_clockcal.GLX_DEFAULT` holds a measured 75 W record (a08u08
  chip 0); `install` uses it for a Galaxy chip whose TDP limit (read once from hwmon `power1_max`, a static sysfs
  attribute, before any kernel: not polling, K15) is 75 W and which has no cache entry. Other caps (130 W TTOP racks,
  170 / 190 W) fall back to the p300c default (125 W): calibrate those chips (`calibrate_clock`). Cache records now
  carry `tdp_w` and are rejected under another cap (the contour is the activity at which vcore power reaches the cap).
- **The probe read a transient.** `_Probe.point` took f = (W_long - W_short) / (H_long - H_short) over 0.15 / 0.3 s
  runs; the short run followed the ~20 ms sizing run at once, the long one followed 0.3 s idle. `clkramp.py` (runs of
  0.02-4 s after 1 s idle, telemetry-free) shows the firmware's descent from ~1.35 GHz: to the clamp in 75-110 ms
  when the load's equilibrium is below it (120 cores, any precision; 88 cores), but over ~0.6 s when it is above it
  (55 cores bf8 LoFi: 1.19 -> 1.07 -> 0.98 -> 0.94 -> 0.91 -> 0.90 GHz at 0.05-0.8 s), the step being proportional
  to the power error. So 0.15 / 0.3 s read 0.833 instead of 0.800 at 88-120 cores (the unequal start: the long run
  carries more of the descent) and 0.976 instead of 0.90 at 55 (mid-descent). On a Galaxy chip the probe now runs
  1.0 / 2.0 s, each run after the same 0.3 s idle (`SECS_GLX`, `SETTLE_S`): the clamp reads 0.7995-0.8004 GHz.
  QB2 keeps its sequence (stored contours and prices unchanged; §4 GLX-3).
- The sustained protocol (1 s load, then 5 x 0.2 s windows) is past the settling; the burst window (0.2 s after 2 s
  idle) lies inside it, so burst numbers on a Galaxy carry more clock than sustained ones for both sides.
- With the clock pinned at the clamp the 1 ms DVFS loop does not step: only 3-5 % of the pairs lock to it (§1.8).

**BANDS first-fill door wait (`_cost_bands.Consts.WLAT_START`, on for Galaxy chips).** [M]
- `l_first` prices a weight block's first response with a door wait of (readers of the bank - 1) pieces x the
  bank's busy fraction u, taken from the previous clock iteration (1 on the first). The result therefore depended on
  how many clock iterations ran: a plan whose clock solves at F_MAX is simulated once (u = 1), one that solves below
  it gets u from its own previous pass. On the 75 W contour small K-split BANDS programs solve just under F_MAX
  (1.349 GHz) where on the p300c contour they solve at it: qsa_kv M=128 P1 ks10 priced 10.16 us at f = 1.35 and 8.85
  at f = 1.3499 (u 0.29), measured P 13.8; qsa_kv M=64 ks8 7.14 / 5.90 (7.46); mtp_fc M=64 ks5 10.22 / 8.47 (9.65).
  The planner picked those K splits on the Galaxy (p300c contour, same tree: 2D / ks2).
- Mechanism: every reader of a bank issues its first DEPTH blocks at launch, so the door is saturated for the first
  fill whatever the run's mean busy fraction; later fills keep u. WLAT_START prices the first fill at u = 1.
- Re-pricing the 141 measured Galaxy BANDS plans (their (P, cs, ks), each chip's contour, `glx/reprice.py`): mean
  |log| 0.0375 -> 0.0314, median price / measured 0.994 -> 0.997; qsa_kv / mtp_fc K splits move from 12-36 % under to
  4-26 % under, some ks2 decode plans of tiny go 10 % over (launch skew between cores makes the burst smaller than
  the worst case; §4 GLX-4). 23 Galaxy picks change (`glx/data/pickdiff_wlat.json`). Hardware A/B
  (a08u08 chip 0, each arm its own process, 2 rounds with the order alternated, `glx/ab_wlat.sh`, `glx/ab_an.py`): 23
  changed points, new / old geomean 0.920 (P 0.909), 15 faster by > 1 %, 5 slower: qsa_kv M=128 DRAM / L1 14.11 /
  12.18 -> 9.44 / 8.14 us (2D), shared_fused M=128 L1 12.29 -> 8.62, mtp_fc M=32-128 -7 to -10 %, shared_fused M=32
  -10 %, tiny M=1 / 8 L1 5.46 -> 4.56; slower: router M=128 DRAM 15.54 -> 17.73 (ks5 -> P2: §4 GLX-2), qsa_kv M=64
  DRAM +5.8 % (ks8 -> ks10), tiny M=32 L1 +4 %, g_wo M=64 / g_mlp_dn M=128 L1 +1.5 %.
- Keyed on the device type (`_clockcal.install`, `AMM_GLX_WLAT=0` turns it off): QB2 prices do not change. The
  mechanism is the same on a p300c die; landing it there needs a QB2 A/B (§4 GLX-4).

**Not changed for the Galaxy, with the reason.**
- DRAM request VCs (regen D31). D31's static-VC-1 clause is a Blackhole-wide provisional rule, not a Galaxy one: its
  evidence (P300b, fw 19.6) separates dynamic from static VCs, and the Galaxy has the same ASIC, NoC, DRAM controller
  and firmware family (19.16). Its firmware table, regen's perf.yaml and contract.md hold nothing Galaxy-specific
  about VCs. Our DRAM requests are static (wstream / 1D strips VC bank & 3, astream_out banks 4-7 VC 3, everything
  else tt-metal's static VC 1) through one door per NoC per bank (§1.1, §2.18 NOC), so the analysis of §2.18 holds
  unchanged; all VC 1 for the BANDS readers was measured at 1013.6 vs 697.0 us on the vocabulary head stream (§3).
  Evidence on the Galaxy: the release suites and the sweep below (570 automatmul points: 360 sweep, 124 reverse-arm,
  86 A/B and ibw, each with sustained, burst and 40-call timings; BANDS, 1D, 2D, ROWS with per-bank VCs) on four chips ran without a wedge
  or a hang. Kept.
- Dispatch: same core type and axis as p300c (a Tensix column), so §2.18 TRC's model applies; measured replay
  boundary E for BANDS 3.26 us median at ~1.33 GHz = 4.3 k cycles (TRC: 4.5 k on QB2).
- Fused collectives (§2.17): **QB2-only in this release** (superseded by GCL, §2.23: any group of either axis). N = 4 is built into the step schedules, the K ring order,
  the phase kernels (XRS_NPH = 4) and the RS slot layout, and a Galaxy's TP8 axis is a ring only with the torus mesh
  graph (`single_bh_galaxy_torus_{x,y}`), otherwise a line. `_ccl.Ring` raises NotImplementedError on a Galaxy
  (checked on a07u02). Plain `matmul` on Galaxy meshes works: `test_automatmul_glxmesh.py` (new) on the 8 x 4 mesh
  and a 1 x 8 row, replicated / column- / row-parallel weights, M = 1 / 128 / 1024: 18 passed (a07u14).

**Tests on a Galaxy chip** (a07u02 chip 0, AMM_KARGS_QUICK=1 AMM_2D_REM=0): test_automatmul 162 passed / 2 skipped
(incl. the (1, 4) mesh cases on a 4-chip submesh), l1s 77 / 2s, act 127, act_fast 241, epi 118, raw 110 / 1s, 1d 82,
l1room 11, kargs 7 (p300c grid) and 7 (Galaxy grid, `AMM_KARGS_GX=12`, new; the recorded sweep takes 26-27 min, past
c_tests' 900 s pytest timeout: run kargs with --timeout=3600). 0 failed.

**Inputs (decision).** The QB2 release set (25 shape-precisions x M = 1-4096, for continuity: the same points as
MAIN's runC) plus 10 Galaxy per-chip shapes that the QB2 set does not cover within ~10 % in K and N at the same dtype
(`vsstrong/shapes.py` GALAXY): Qwen3.8-27B DP4 x TP8 (tt-metal anatarajan/qwen38-r13-vrows-hotfix 46dedd5ceeb,
models/demos/blackhole/qwen36: MLP gate / up 5120 x 2176 and down 2176 x 5120 bf8 HiFi2, GDN in 5120 x 2080, GDN out /
wo 768 x 5120, LM head 5120 x 31040; regen tt-lab: fused gate+up 5120 x 4352 and down 17408 x 640 bf4 LoFi) and
Llama-3.x-70B on the 8 x 4 mesh (models/demos/llama3_70b_galaxy, bfp4_mlp: w1 / w3 2048 x 3584 bf4 LoFi, w2 3584 x 2048,
qkv 2048 x 1280 bf8 HiFi2). Why both: the QB2 set keeps the release comparable across boxes; per-chip TP8 / 8 x 4
shapes are what a Galaxy model runs (K = 5120 is in no QB2 entry).

**Comparison with tt-metal main on the Galaxy** (§0.1 contract: same chip, one ascending-M process per side per
shape-precision, tt's strongest config per point and track with the tuner re-run on the Galaxy for M >= 64, sustained,
burst, 40-call P, power-lock flags; plus the reverse-order arm (tt first, its pass-1 winner only) for M >= 512).
Op as run: the 05:15 snapshot + the clock changes above, without WLAT_START (its A/B above). `glx/data/all/report.txt`
(vs_report, 643 de-duplicated pairs), `glx/glx_an.py` (659 pairs incl. g_lmh on two chips).

| regime | track | pairs | geomean amm / tt (10-call) | P ratio | burst | tt wins | ties |
|---|---|---|---|---|---|---|---|
| decode M <= 32 | L1 | 105 | 0.900 | 0.901 | 0.899 | 4 | 22 |
| decode | DRAM | 105 | 0.823 | 0.837 | 0.822 | 0 | 6 |
| mid 64-256 | L1 | 105 | 0.863 | 0.869 | 0.852 | 5 | 2 |
| mid | DRAM | 105 | 0.836 | 0.839 | 0.820 | 1 | 2 |
| prefill >= 512 | L1 | 83 | 0.888 | 0.889 | 0.900 | 1 | 1 |
| prefill | DRAM | 140 | 0.845 | 0.851 | 0.857 | 2 | 0 |
| all | | 643 | **0.857** | 0.862 | | **13** | **33** |

- Same 462 pairs of the QB2 set on QB2 (runC, p11t03): decode 0.896 -> Galaxy 0.884, mid 0.856 -> 0.859, prefill
  0.893 -> 0.857 (all 0.882 -> 0.866). The 10 Galaxy shapes: 0.843 (decode 0.822, mid 0.831, prefill 0.877).
- Reverse-order arm (195 pairs, M >= 512): interleaved geomean 0.862 = pass 1. automatmul's two arms agree within
  0.3 %; tt's differ by > 1 % in 6 pairs, up to 26 % (g_wo M=4096 DRAM tt 2d g12x10: 421.9 then 333.9 us; its own
  40-call trace gave 333.9 in the first process): tt's 10-call trace time is bimodal there. With each side's best arm
  one verdict changes (g_wo M=4096 DRAM, below). Order does not matter at the clamp (clock pinned); heat does not show.
- Power-loop locks: 17 pairs (16 prefill DRAM); at the clamp the 1 ms loop rarely steps.
- **tt wins (13), each with its mechanism:**
  - qsa_kv M=128 DRAM / L1 (1.355 / 1.326), shared_fused M=128 L1 (1.311): BANDS K splits (ks10) under-priced by the
    iteration-dependent door wait (above); with WLAT_START the planner picks 2D: 9.44 / 8.14 / 8.62 us vs tt 10.43 /
    9.26 / 9.37 (A/B die a08u08 vs tt on a07u02: cross-die, re-time on one die before claiming).
  - l70_qkv M=64 / 128 L1 (1.122 / 1.017): BANDS P2 cs2 priced 10.92 / 13.57, measured P 14.86 / 17.37 (§4 GLX-2).
    In P also l70_qkv M=32-128 DRAM 1.02-1.05.
  - g_lmh 5120 x 31040 M=4096 DRAM (1.103, both locked, burst 1.099): 2D in 8 N chunks priced exactly (8827 / 8826) vs
    tt minimal_matmul in one program (§4 GLX-7). g_wo 768 x 5120 M=4096 DRAM by P (339.7 vs 304.5) and best arm
    (340.7 vs 333.9): 2D [11, 10] in 2 N chunks, priced 301 (GLX-7, GLX-10).
  - ff2_70b_tp8 M=512 L1 / DRAM (1.038 / 1.027): 2D ibw 2, the K-block count unpriced (§4 GLX-6); ibw 8 measures
    192.2 / 201.1 (0.92 / 0.87 of tt).
  - g_lmh M=64 L1 (1.031 in 10-call, 0.953 in P: 1D's replay boundary E, §0.1 item 8).
  - ff1_8b M=1 / 8 / 32 L1 (1.016-1.017) and g_lmh M=8 L1 (1.010): both sides at the DRAM floor (ff1_8b 486 vs 494
    GB/s = 95.4 / 97.0 % of 509.5; g_lmh 476 / 481): the 120-core layout reaches 1.5 % less of the floor than tt's
    multi-core DRAM-sharded pipeline; on QB2 a tie (+0.5 %).
- Ties (33): 26 decode at the DRAM floor (as on QB2), the rest within window spread.

**Priced vs measured P (the plan that ran, its chip's contour)**: decode 0.023 mean |log| (median 1.002), mid 0.061
(0.967), prefill 0.037 (0.997). QB2 reference (rc7c p01t01, CLK `pvm_clamp.csv`, 10-call): 0.038 / 0.046 / 0.048.
Decode and prefill are priced better on the Galaxy (the clamp pins the clock: no contour error there); mid is worse,
for the iteration-dependent door wait (BANDS mid 0.078 -> 0.060 with WLAT_START, re-priced) and BANDS P2 (GLX-2).
DRAM-I/O short-K prefill is under-priced on both boxes, more on the Galaxy (k512 M=1024-4096 DRAM 0.80-0.86 vs QB2
0.87-0.92; L1 I/O 0.95-1.03): §4 GLX-10.

### 2.23 Fused collectives on a Blackhole Galaxy: any group of either mesh axis, ring or line (GCL, 2026-12-01)

Measured on TTOP bh-glx-120-d01u08 (Quad9 rack 120-D, 8 kW: `hwmon power1_max` 75 W on every chip, the exabox site
cap's value), tt-metal main 21a3626 + the op (branch `tcheda/automatmul-glxccl`, built on the worker), unless marked.
Scripts, ids, data: `qwen38-mm-bw/fp_model/gcl/` (`ttop/*` the worker scripts, `res/` the results); handover
`fp_model/GCL_HANDOVER.md`. [M unless marked]

**What the Galaxy fabric gives (sources; [D] = from tt-metal main's source, file:line in GCL_HANDOVER).**
- Mesh graph descriptors `single_bh_galaxy_{mesh,torus_x,torus_y,torus_xy}`: device_topology [8, 4], 2 channels per
  neighbour pair (mesh RELAXED, torus STRICT). Mesh axis 0 is the 8-long one (fabric "Y", N / S), axis 1 the 4-long one
  ("X", E / W); TORUS_Y wraps axis 0, TORUS_X axis 1 (`fabric_types.hpp` torus_flag_for_axis). [D]
- FabricConfig -> FabricType: FABRIC_1D and FABRIC_2D -> MESH; FABRIC_1D_RING on a UBB Galaxy -> TORUS_XY; the
  2D_TORUS_* configs their torus (`fabric_host_utils.cpp`). A single-process open builds the mesh graph by auto-discovery
  (`topology_mapper.cpp` generate_mesh_graph_from_physical_system_descriptor): TORUS_XY falls back to TORUS_Y, then
  TORUS_X, never to MESH for a ring config (`ring_requires_torus`, #32146). [D]
- The wraps are QSFP-DD cables, one port = 2 Ethernet channels per wrap pair (tools/scaleout board.cpp tray map:
  intra-tray links channels 0-1 / 6-7 and 4-5 / 2-3, QSFP 0-1 / 2-3, Z links 8-9; cabling descriptors
  `bh_galaxy_rev_{ab,c}_{x,y,xy}_torus`): whether a machine has them is cabling, not source. [D]
- **Probe on the Galaxy** (`gcl/topo.py`, every fabric config one process, `res/topo/`): under FABRIC_1D the axis-0
  pair (7 -> 0) routes NORTH, the same direction as 7 -> 6 (a route back along the line: no wrap), axis 1 (3 -> 0) WEST;
  under FABRIC_1D_RING and FABRIC_2D_TORUS_XY 7 -> 0 routes SOUTH and 3 -> 0 EAST: a wrap on both axes (this rack is
  torus-cabled). 2 forwarding links per neighbour pair on both axes, wraps included (`ttnn.get_num_links` 2 / 2; some
  chips have 4 Ethernet channels in a direction and 2 routing planes). ttnn.all_gather is exact on both axes under all
  four configs. [M]
- What tt-metal main's Galaxy code uses [D]: Llama-70B Galaxy (`models/demos/llama3_70b_galaxy`): conftest maps
  `fabric_config: True` to FABRIC_1D on BH (its galaxy_type is "6U" only for WH GALAXY) while the model's CCL_TOPOLOGY
  is Ring on BH (32 PCIe devices) - a mismatch in source; Qwen3-32B Galaxy tests and ttt_compat: FABRIC_2D_TORUS_XY;
  BH Galaxy CCL nightlies: FABRIC_1D + Linear, FABRIC_1D_RING + Ring and 2D torus; the Qwen3.8-27B DP4 x TP8 port
  (46dedd5ceeb `models/demos/blackhole/qwen36`): FABRIC_1D_RING on a (4, 8) mesh, four (1, 8) submeshes, Ring.
- How the models call CCL + matmul [D] (exact calls in GCL_HANDOVER):
  - Qwen3.8-27B TP8 prefill: **fused** `ttnn.experimental.all_gather_minimal_matmul_async` for GDN in (5120 -> 2080
    per die), attention QKV (5120 -> 2048), GDN out column-parallel (6144 -> 640) and MLP gate|up + SwiGLU (5120 -> 2 x
    2176, `fuse_swiglu=True`): 2 links, 8 x 9 grid (4 workers per link), transposed, M 4 / N 8 (SwiGLU 8 / 16), K block
    the largest power of two dividing K / 8 tiles (4), 8 buffers per channel; a tuned table (QWEN36_PREFILL_AGMM_TUNED,
    11-12 x 9 grids) for some (shape, S). **Split** for MLP down and attention wo: a matmul + `tt_all_reduce` =
    `reduce_scatter_minimal_async` (Ring, chunks_per_sync 10, 2 workers per link, 2 buffers) + all_gather. Decode: local
    matmuls + all_reduce_async / all_gather_async.
  - Llama-70B 8 x 4 on BH (no prefetcher branch): **split** everywhere: `ttnn.linear` (or `minimal_matmul` from S 4096)
    + `ttnn.reduce_scatter` (FF1 / FF3 over the 4-die rows, cluster_axis 1), `ttnn.all_gather` (FF2 input, axis 1) +
    `ttnn.linear`, all_reduce over axis 0 after FF2 / wo; the fused AGMM is used on WH only (a source comment says it
    did not compile against the 2D torus header on BH, which main's 2D AGMM nightly contradicts).
  - `minimal_matmul_strided_reduce_scatter_async` (fused MMRS) runs Ring only (op TT_FATAL); no Galaxy model calls it
    at these commits; its Galaxy config is the H3 FF2 test (MM 12 x 8, RS row 8, 2 links x 5 workers).

**Decision: one collective per mesh axis, its groups as the fabric connects them.**
- `prepare_ag_weight / prepare_rs_weight(..., cluster_axis=None)`: the axis (default: the only axis longer than 1:
  QB2's (1, 4) -> 1); its groups are the mesh rows (axis 1) or columns (axis 0), n dies each, rank = the index along
  the axis. Weights: one per rank (the same on every group: the DP replicas) or one per mesh die (row-major). Every
  group runs at once; programs are built per group and placed at the dies' row-major mesh indices (one SPMD launch when
  the dies agree after the argument-table conversion, else per die, as QB2).
- **Ring or line:** a group is a ring when the fabric connects its ends directly: the direction from rank n - 1 to 0
  differs from the one to n - 2 (and 0 -> n - 1 from 0 -> 1), with forwarding links, for every group of the axis
  (`ccl_ops.cpp` ring_of); else a line. QB2's (1, 4) stays a ring by construction (the 2 x 2 box). The ring schedules
  need an even n >= 4. Debug hook CCL_LINE=1 (at prep; the weight keeps it) runs the line on a ring-capable fabric;
  `_ccl.topology(mesh, axis)` reports what the axis' groups run. The kernels use the 1D fabric API (LowLatency headers,
  1-hop unicasts): FABRIC_1D (lines) or FABRIC_1D_RING (rings); 2D fabric configs are not supported (the 2D header).
- **The general gather (XAG_GEN; every group but the 4-die ring, whose programs are unchanged), store-and-forward:** a worker's sequence
  per sub-block is NSS segments: its own slice (A) into the neighbour's G block, then forwards of what its upstream
  neighbour sent (segment k forwards the neighbour's segment k - 1, from this die's G block SRC[k] to the receiver's
  DST[k]). Ring of n: NSS = n / 2 per worker, the last forward segment a half (the far die r + n / 2 gets the first
  half from the forward chain, the second from the backward one; X2's 4-die schedule is the n = 4 case). Line: die r's
  forward worker sends r + 1 segments (die n - 1's none: it only receives, no fabric connection, XAG_NOSEND), its
  backward worker n - r (die 0's none); the receivers' arrivals (NSR) differ from the sends, so EXPECT is the
  neighbour's count. G holds the slices in arrival order: own, r - 1, r + 1, r - 2, r + 2, ... (ring: r + n / 2 last;
  line: without the ranks past either end), with the X2 full interleave by gather K block; the weight is K-permuted
  per die to that order (`ccl::ring_order(geo, r)`), so the in0 sender still reads G linearly. Gates: one per worker
  (X3's per-worker rule), raised once per event of its arrival order (per K block of chunk 0: one per received
  segment; or, with one sub-block per chunk (small S), per K block of each full segment and NKB times when the half
  lands); the in0 sender opens G block b at K block kb when every contributing worker's count reaches kb NSR + seg + 1
  (or seg NKB + kb + 1), from a per-die table XAG_BT (directions, segment) per block.
- **A multicast gather (XAG_MC; built, validated, off by default: debug hook CCL_MC=1).** A worker sends only its own
  slice, as 1D fabric multicasts over its direction (ring: n / 2 hops for the forward worker's first half of each
  sub-block and n / 2 - 1 for the rest, the backward worker the other way round; line: to the end), into G in absolute
  slice order (the same address on every die; the in0 sender maps its K order onto it, XAG_ORD), one arrival counter per
  source rank (global semaphores), an increment forced at the range change, a ready multicast to every die in range.
  Correct first time (24 / 24 fused cases, both fabrics and axes, gate stress, multi-chunk). **Measured slower** where
  the matmul binds (A/B in the comparison below, same chips, alternating rounds: gdn_in / attn qkv 1024-4096 +10-15 %,
  MLP gate|up 512-4096 +6-22 %) and faster only where the gather binds (gdn_out 4096: 811 vs 925 us); its packets land
  far later than a wire-rate price (gdn_out 1024: priced 130, measured 200). Mechanism not measured (§4 GCL-1), so the
  store-and-forward gather is the default and the chooser prices it.
- **The reduce-scatter on a ring of n (FusedRS1, FusedRSD):** n phases / stages; step k computes the first half of
  block r - k (forward chain) and the second half of r + k (backward), step n the die's own block (X2's table is
  n = 4); stacked partials (n - 1) S / n S, received (n - 1) S; xrd up to 8 stages. The 4-program FusedRS stays the
  4-die ring's (FusedRS1's fallback). **A line runs the split path only** (automatmul + tt-metal's
  reduce_scatter_minimal_async, Linear): the bidirectional line RS has chains of 1..n-1 hops whose per-die schedules
  differ; not built (§4 GCL-3).
- The fused programs' matmul grid is the full grid less its last row (`mm_grid`: QB2 11 x 9 as before, Galaxy 12 x 9).

**Pricing (C++ only; QB2's prices bit-exact by construction: every new term is keyed on a group other than the 4-die
ring).**
- AG: the longest worker sequence over the group's dies (ring: (n / 2 - 1) A + a half; line: n - 1 full segments at
  die n - 2's forward worker) at the placement's packet time scaled to the call's clock (F_LOOP_GHZ / f, X9); the
  stall over every die's gates, the K loop running n slices of nkb gather K blocks; the fused programs on the 12 x 9
  grid.
- RS: FusedRS1 / FusedRSD over n phases (n - 1 transfers; the busy terms 3 (n - 1) / 3 n - 1 partial moves); the
  split is automatmul's price + tt-metal's RS run E as measured on the Galaxy behind a ttnn.add filler (X5's method;
  `gcl/ttop/tt_rs_probe.py`, n 4 / 8, ring / line, N 3584-5120, S 32-4096; interpolated in bytes per die; QB2 keeps
  its table). FusedRS1 needs an even half block in tile pairs (N / n / 64 even): priced inf otherwise (Llama-70B FF1
  over 8: 3584 / 8 / 64 = 7 was a build-time refusal before).
- Clock: the planner's contour on a Galaxy is GLX_DEFAULT (75 W); the CCL prices take the clock at the activity of
  the call's matmul (X9), so the RISC-loop terms stretch by 1.35 / f at the 0.800 GHz floor.


**Validation on the Galaxy (d01u08; one pytest process per case, `ttop/run_tests_w.sh`, 600 s per case).**
- `test_automatmul_glxmesh.py` on the final kernels and pricing (b9121cd, the multicast gather on by default then):
  **130 / 130 passed**: GLX's matmul meshes 18; all_gather_matmul fused / split / priced 24 (gdn_out 6144 -> 640 at
  S = 128, Llama FF2 3584 -> 512 at 512; both fabrics x both axes), SwiGLU 8, S = 32 (one sub-block) and 4096 (two
  chunks) 8, gate stress 8 (8 fresh calls, both sender NoCs), forced line 4, x placements (L1, L1 width-sharded) 16;
  matmul_reduce_scatter every path priced finite + priced 20 (Qwen down 2176 -> 5120 at 512 / 2048, Llama FF1
  2048 -> 3584 at 128, 1536 -> 4096 at 512 / 4096: FusedRS1, FusedRSD (where N / n / 32 % 8 == 0), split), RS x
  placements 8, traced replays (fused AG + every RS path, two replays) 4, axis checks 2; the other QB2 paths on the
  mesh: fused MLP 4, L1-sharded route 3, in-place DRAM-sharded weight 3. The store-and-forward default was the run
  before (a36ad67 + tests): every AG case passed there too (24 + 8 + 8 + 8 + 4 + 16); its 5 failures were 4 test-helper
  shapes and the FusedRS1 odd half block, both fixed for the final run. The multicast variant alone: 24 / 24.
- **Final run on the branch HEAD (c8a87e47b33: store-and-forward default, the CCL_MC=1 cases added), 2026-12-02, TTOP
  d01u08 (hold hold-gcl2, ttop-ipmi-reset first): 142 / 142 passed** (the 130 above + 12 multicast cases: fused AG with
  CCL_MC=1, gdn_out 128 / 4096 and Llama FF2 512, both fabrics and axes) (`gcl/res/final/`).
- CCL parity (cpp-op's harness on the branch's sources, `gcl/run_ccl_parity_gcl.sh`): 22 / 22 signatures, 384 / 384
  per-die programs equal: QB2's (1, 4) programs and prices are unchanged.
- The QB2 suite (test_automatmul_ccl.py on 27250736, 49 cases): see §4 GCL-2.

**Against tt-metal on the Galaxy models' per-chip shapes** (§0.1 protocol: each side its own process, two rounds in
alternating order, sustained 10-call trace and the in-replay P from a 40-call trace, AICLK stamped telemetry-free on
die 0; the 8 x 4 mesh under FABRIC_1D_RING, every group of the axis running at once: Qwen3.8-27B TP8 = axis 0 rings of
8, Llama-70B = axis 1 rings of 4; tt's strongest per point among: the Qwen port's all_gather_minimal_matmul_async
(default config and its tuned table), ttnn.all_gather + ttnn.linear / minimal_matmul; for the RS ttnn.linear /
minimal_matmul + reduce_scatter_minimal_async (the port's settings) and minimal_matmul_strided_reduce_scatter_async
(H3 FF2 config); `gcl/ttop/gcl_bench.py`, `gcl/gcl_an.py`, data `gcl/res/bench_ag`, `bench_rs`). automatmul = the
priced path with the default (store-and-forward) gather. Not a tuner sweep of tt-metal's configs (§4 GCL-7).

| op (per die) | S | amm path | amm us | tt best | tt us | amm / tt (10-call) | P ratio |
|---|---|---|---|---|---|---|---|
| l70_ff2 | 128 | split | 32.6 | tt_fused | 66.8 | 0.488 | 0.490 |
| l70_ff2 | 512 | split | 78.6 | tt_fused | 88.6 | 0.887 | 0.900 |
| l70_ff2 | 1024 | split | 148.7 | tt_fused | 161.7 | 0.920 | 0.925 |
| l70_ff2 | 2048 | fused | 254.9 | tt_fused | 311.7 | 0.818 | 0.822 |
| l70_ff2 | 4096 | split | 568.5 | tt_fused | 602.9 | 0.943 | 0.964 |
| q_attn_qkv | 128 | fused | 53.3 | tt_fused | 124.8 | 0.427 | 0.423 |
| q_attn_qkv | 512 | fused | 153.9 | tt_fused | 188.8 | 0.816 | 0.820 |
| q_attn_qkv | 1024 | fused | 266.6 | tt_fused | 297.9 | 0.895 | 0.899 |
| q_attn_qkv | 2048 | fused | 519.6 | tt_fused | 558.9 | 0.930 | 0.928 |
| q_attn_qkv | 4096 | fused | 1040.6 | tt_fused | 1085.0 | 0.959 | 0.960 |
| q_gdn_in | 128 | fused | 55.6 | tt_fused | 126.2 | 0.440 | 0.436 |
| q_gdn_in | 512 | fused | 154.6 | tt_fused | 188.0 | 0.822 | 0.821 |
| q_gdn_in | 1024 | fused | 267.5 | tt_fused | 296.6 | 0.902 | 0.903 |
| q_gdn_in | 2048 | fused | 518.6 | tt_fused | 558.8 | 0.928 | 0.932 |
| q_gdn_in | 4096 | fused | 1036.5 | tt_fused | 1084.9 | 0.955 | 0.956 |
| q_gdn_out | 128 | fused | 36.7 | tt_split | 51.9 | 0.706 | 0.674 |
| q_gdn_out | 512 | fused | 99.3 | tt_fused | 126.8 | 0.783 | 0.782 |
| q_gdn_out | 1024 | fused | 192.8 | tt_fused | 237.2 | 0.813 | 0.811 |
| q_gdn_out | 2048 | fused | 386.2 | tt_tuned | 455.4 | 0.848 | 0.848 |
| q_gdn_out | 4096 | split | 925.3 | tt_split | 882.4 | 1.049 | 1.072 |
| q_mlp_gu | 128 | split | 93.3 | tt_tuned | 289.1 | 0.323 | 0.326 |
| q_mlp_gu | 512 | fused | 230.0 | tt_tuned | 363.0 | 0.634 | 0.632 |
| q_mlp_gu | 1024 | fused | 370.9 | tt_tuned | 495.5 | 0.748 | 0.748 |
| q_mlp_gu | 2048 | fused | 726.8 | tt_tuned | 811.2 | 0.896 | 0.899 |
| q_mlp_gu | 4096 | fused | 1409.6 | tt_fused | 2034.8 | 0.693 | 0.685 |
| l70_ff1 | 128 | split | 38.2 | tt_split_mm | 75.2 | 0.508 | 0.491 |
| l70_ff1 | 512 | split | 85.3 | tt_mmrs | 125.4 | 0.681 | 0.691 |
| l70_ff1 | 1024 | split | 157.3 | tt_mmrs | 207.3 | 0.759 | 0.760 |
| l70_ff1 | 2048 | fused | 350.2 | tt_mmrs | 400.4 | 0.875 | 0.872 |
| l70_ff1 | 4096 | split | 559.8 | tt_mmrs | 750.7 | 0.746 | 0.750 |
| q_down | 128 | split | 63.4 | tt_split | 93.5 | 0.678 | 0.676 |
| q_down | 512 | split | 177.2 | tt_mmrs | 225.2 | 0.787 | 0.789 |
| q_down | 1024 | split | 334.0 | tt_mmrs | 400.8 | 0.833 | 0.836 |
| q_down | 2048 | split | 657.2 | tt_mmrs | 750.7 | 0.875 | 0.892 |
| q_down | 4096 | split | 1250.6 | tt_mmrs | 1335.2 | 0.937 | 0.938 |
| q_wo | 128 | split | 46.7 | tt_split | 60.5 | 0.772 | 0.749 |
| q_wo | 512 | split | 105.7 | tt_split_mm | 144.8 | 0.730 | 0.733 |
| q_wo | 1024 | split | 189.7 | tt_split | 252.8 | 0.751 | 0.752 |
| q_wo | 2048 | split | 368.8 | tt_mmrs | 501.2 | 0.736 | 0.736 |
| q_wo | 4096 | split | 700.7 | tt_mmrs | 862.5 | 0.812 | 0.816 |

40 points: geomean 0.757 (all-gather + matmul, 25 points) and 0.758 (matmul + reduce-scatter, 15); automatmul wins
39, 1 tie (gdn_out 4096: the chooser takes the split, 925 vs tt's split 882 within the window spread; the multicast
fused measured 811), no tt win. Power-loop locks (§0.1 item 6, k x 83.33 us within 0.12 %): 2 tt rows (l70_ff1 4096, q_down 2048) and 1
automatmul row (q_down 4096); no burst arm was taken, so those three are not claims.
- Where the time goes: at S <= 512 tt's fused AGMM pays ~90-130 us of fixed cost (q_gdn_in 128: 126 vs 56 us); from
  1024 the Qwen in-projections are matmul-bound on both sides at the 0.800 GHz floor (stamped 0.80 / 0.80) and the
  margin is the 2D program on 108 cores vs tt's 8 x 9 / 12 x 9 (4-10 %). The RS wins come from the split's automatmul
  matmul (the RS is tt's reduce_scatter_minimal_async with 8 workers x 8 buffers per link, faster than the port's
  2 x 2 by 12-60 %); the fused RS paths price above the split at n = 8 (eighth-N phases: per-phase fill and tail).
- Priced / measured (store-and-forward): AG fused 0.84-1.06 (gdn_out 1024: 202 / 193; gdn_in 1024 225 / 267: the
  matmul at the floor clock, X5-2's sustained-clock gap); RS split 0.84-0.95 before the Galaxy RS table (q_down 1024:
  282 / 334; with the table +27 us).
**The other QB2 features on a Galaxy (task 5).** Per chip, every single-die suite passed on Galaxy chips (GLX §2.21;
the C++ release run: test_automatmul 163 / 2s (one 1D hang seen once, GLX-11), 1d 82, act 127, act_fast 241, epi 118,
l1room 11, l1s 81 / 2s, mlp 17, raw 110 / 1s, kargs 7 on the 12-wide grid). On the 8 x 4 mesh (new here): the fused
decode MLP (fused and split), the L1-sharded route and a model's DRAM-sharded weight read in place, every die checked.
What does not run on a Galaxy, with the reason: a fused reduce-scatter on a line (split only, GCL-3); FusedRSD at the
models' Galaxy block widths (bank pairs, GCL-4); any collective under a 2D fabric config (1D API, GCL-6); a calibrated
clock under caps other than 75 W without `calibrate_clock` (GLX-8). Nothing cheap was left to fix there.

### 2.24 Native I/O: what tt-metal's matmul takes, served as given (NAT, 2026-12-04)

Requirement (user, for the next release): native support for anything tt-metal's matmul supports, not slower than
tt-metal; a reshard, typecast or other ttnn op around the call, for a configuration tt-metal's matmul takes directly, is
not acceptable. Branch `tcheda/automatmul-nat` (on `tcheda/automatmul-io` 081aa926688 + `tcheda/automatmul` b87056f45f0).
Handover `qwen38-mm-bw/fp_model/NAT_HANDOVER.md`; scripts and data `qwen38-mm-bw/fp_model/nat/`.

**What tt-metal main 21a3626 takes natively** (read from `ttnn/cpp/ttnn/operations/matmul/`, citations in
NAT_HANDOVER §2; table cell by cell in SUPPORT_MATRIX.md "tt-metal (main 21a3626) native support"):
- in0: DRAM / L1 interleaved; L1 width (1D in0, DS, gather), height (1D in1, 2D one column, reuse), block (2D, reuse;
  COL_MAJOR with transpose_mcast) sharded; bf16 / bf8 / bf4 / fp32 (and, by validation only, fp8 / mx formats);
  tiny tiles in reuse (2D / 1D: not below 16 rows with a block-float weight); transpose_a in 1D / 2D / reuse.
- **DRAM-sharded in0 and outputs are refused** [M] (QB2 p04t01, `fp_model/nat/dram_shard_probe.py`): 2D, 1D and the
  default config bind a sharded in0 / output as an L1 buffer and fail at program build ("not L1-resident",
  `dfb.cpp:63`); the DRAMSharded config fails to compile (LocalTensorAccessor's static assert: "requires an
  L1-resident tensor"), so the suspected silent corruption does not happen. A DRAM BLOCK_SHARDED tensor exists only on
  the 1 x 8 bank row (a 2-D DRAM grid fails at allocation, `buffer.cpp:266` core.y == 0); matmul refuses it like a
  DRAM width-sharded one. So automatmul's conversion of DRAM-sharded tensors serves configurations beyond tt-metal's.
- in1: DRAM interleaved (any N), DRAM width-sharded, DRAM height-sharded / ND (batched), L1 sharded; transpose_b;
  batched B (reuse, MC, 2D, BHS). Output: interleaved, L1 width / height / block (both orientations); any float dtype.
- bias fused in 2D / 1D / reuse / DS / BHS; activations relu, gelu, gelu_tanh, tanh, silu, relu6, sigmoid,
  hardsigmoid, hardtanh, selu, softplus (program_config.fused_activation); untilize_out in 1D (matmul only).

**Decisions.**
- **Dtypes are a CB format, not a conversion.** `Dt` (bf16 / fp32 / bf8 / bf4) replaces `fp32_out` (`Epilogue` /
  `CostEpi`: `odt`, `idt`). Every program's in0 CB takes the activation's format and tile size (`hw::dt_tile_bytes`:
  bf16 th 64, fp32 th 128, bf8 th 34, bf4 th 18 bytes), cb_out the output's; the unpacker and packer convert (the
  weight was already unpacked from bf8 / bf4 this way; fp32 in0 lands in SrcB as tf32, as tt-metal's). No kernel
  changed: the readers / writers take tile sizes from their CBs and page strides from the tensors (bf8 / bf4 / fp32
  32x32 tiles are 64 B aligned). Not native (converted as before): block-float in 8/16-row tiles (544 / 272 B pages
  are not 64 B aligned and the tiny-tile plans are bf16), and a block-float output with a bias (the bias is added
  after the call, so the output is rounded once, after the add). The 16-row half-tile view (`half32`) needs bf16 in and
  bf16 / fp32 out (a block-float tile keeps its exponents apart from its mantissas, so a half tile is not contiguous).
  bf8 / bf4 outputs take the fast activation forms as bf16 does (coarser than bf16); fp32 keeps the exact forms.
- **Pricing.** Activation bytes per page `atb` (2D / 1D cfg and CandKw; BANDS / ROWS geometry act_tb; ROWS page): the
  DRAM / NoC bytes, the in0 CB budgets, the multicast bytes, the in0 page's flits and the in1 request's channel share
  scale with it; the per-page issue cost (C_PG_L1, C_ISS0_PG) does not (one request per tile whatever its size).
  Output bytes through `out_scale` (bf8 17 / 32, bf4 9 / 32 of a bf16 tile). bf16 / fp32 prices are bit-identical to
  before (parity).
- **L1 block-sharded COL_MAJOR** is the transpose_mcast layout: shard (r, q) on grid core (x0 + r, y0 + q)
  (`shard_geom`); GATHER and the 2D accessors read / write it in place.
- **L1-sharded tensors at any M: the 2D program on the tensors as they are** (no conversion route). The tt in0 sender
  reads in0 through a TensorAccessor built from the input buffer (sharded args address each page's shard core); the 2D
  writers write through the output's. automatmul's own in0 sender walks interleaved banks, so a sharded input plans
  only tt-sender candidates (`CandKw::tt_only`); BANDS (non-gather), ROWS and 1D refuse sharded io (their readers /
  writers walk banks). The planner prices this 2D plan against GATHER (`l1s_choice`: `native2d`); the conversion route
  remains only where no 2D configuration fits (none found in the tests).
  Mechanism priced (`in0_shard_cap`): the senders whose pcm rows lie in one shard (ceil(in_mh / pcm), at most nby) read
  the same K block from one core at the same time, so their responses share that core's NoC port at LINK_B_CLK B / clk;
  a K block spanning ceil(ibw / in_kw) shard columns spreads over that many cores. Assumed [A]: the sharded
  TensorAccessor's page address costs no more issue cycles than the interleaved one (C_PG_L1 per page); writes into
  output shards priced as L1-interleaved writes (destination sharing not priced). Both to be measured (§4 NAT-8).
- **DRAM-sharded stays converted** (tt-metal refuses it, above).
- **Fused bias in BANDS / GATHER (IO-2, partial).** A row bias ([N], [1, N], [1, 1, 1, N]; bf16, 32x32 tiles,
  interleaved; an interleaved output) is io 3 of the device operation (AutomatmulInputs.bias, the arg tables' io
  fix-ups take any io index). The output RISC (astream_out / l1s_astream) reads its core's w bias tiles (output
  columns through AMM_OCOL) into cb 5 before the stream; compute.cpp adds them after all of K: SPILL 1 replaces the
  partials copy-out's copy_tile with add_tiles_bcast_rows(partials, bias) (row 0 broadcast, as tt-metal's FUSE_BIAS),
  SPILL 0 first packs Dst to the partials (cb_part then holds MR x W tiles); the activation and the pack follow, so
  act(a W + b) as ttnn.linear. K split: band 0's copy-out only. With a bias the partials are unpacked to SrcA (tf32),
  not to Dst, also for an fp32 output (as tt-metal's fused bias). Priced: one more SrcB unpack per output tile
  (C_BIAS_UNPACK 16 cycles [A], the SrcA unpack time measured for weight tiles), plus the accumulating pack of Dst
  without spill. **2D** (also the native 2D route on shards) fuses it with tt-metal's own FUSE_BIAS data movement in
  the in1 kernels (the sender reads the block's pcn bias tiles after the K loop and multicasts them like an in1 block,
  rt args 18 / 19, compile-time arg 29, the bias accessor after the output's; the receivers' in3_block_w) and a bias
  pass in mm2d_compute's last K block: each subblock's fp32 sum is packed to a scratch CB (8), added to the bias row
  into Dst, then the epilogue and the pack, and the matmul configuration is restored for the next subblock. Priced per
  subblock (`bias_sub_cycles`: the BANDS copy-out constants per tile and per pass [A]) and in the CB budget. An
  in-place interleaved weight's programs compute its columns bank-major (AMM_OUT_PERM_WB: computed column c is output
  column (c % Wb) * 8 + c / Wb); the in1 sender reads each column's bias tile through the same map (BANDS already reads
  its bias through AMM_OCOL). Not with several output blocks per core, not with SwiGLU. **1D** fuses it the same way (the same in1 kernel with SKIP_MCAST: each
  slice core reads its own pcn bias tiles after the K loop, the last slice's beyond N skipped by tt-metal's
  last_block_w guard; the same compute pass, CBs 3 / 8, cost1d's CB budget and per-subblock pass). ROWS has no fused
  bias: the planner adds `bias_add_us` (the add priced as a conversion of the output's bytes [A]) to its price, it runs without the bias and the activation, and matmul_io adds both
  after (ttnn::add, the activation as its post-op). Not fused either: a full [M, N] bias, a non-bf16 bias, a
  sharded bias or output (§4 NAT-1).
- **IO-6 closed: a closed mesh's collective weight reused.** test_automatmul_ccl / _glxmesh / _act / _epi / _act_fast
  cache prepared weights in module dicts keyed by `id(device)`. The device / mesh_device fixtures are function-scoped,
  and a CollectiveWeight holds the C++ tensors, not the Python mesh object, so within one pytest process a later test's
  mesh object can take a closed one's id(): the cache returned the closed mesh's weight, whose `mesh` pointer was freed
  (and whose buffers were gone), and the call segfaulted on it: matmul_reduce_scatter after 25 ccl cases (QB2),
  all_gather_matmul after 47 glxmesh cases (ISR's one-process Galaxy run on tcheda/automatmul b87056f, without this
  fix: so not caused by the io branch). Per-case processes never reuse an id; the guard tree's 49 / 49 in one process
  was the allocator's luck. Not the collectives' own state: the C++ per-mesh state (rings, global semaphores, buffers,
  arg-table stores) is keyed by MeshDevice::id(), unique per opened mesh (a static counter), or retires a store whose
  device id changed. Fix: (1) an autouse fixture clears the test caches before the device closes (AMM_IO6_LOG records
  each id reuse); (2) the op: a CollectiveWeight records its mesh's id at preparation and all_gather_matmul /
  matmul_reduce_scatter take the mesh from the input after checking the id (`live_mesh`): a weight kept past its mesh
  is a ValueError, not a dangling MeshDevice. Acceptance in one process: QB2 ccl 49 / 49 (5 id reuses), Galaxy glxmesh
  142 / 142 (30 id reuses) with the test fix (4a28a418c4c); with the op guard too (95df15f6cdf): QB2 ccl 49 / 49,
  Galaxy bh-glx-120-d09u02 glxmesh 142 / 142 (20 id reuses), NAT_HANDOVER §3.

**Validation** [M] (NAT tree 7384e842ffa unless marked):
- QB2 (TTOP qb2-120-p04t03, 2026-12-04): test_automatmul_io 453 passed (incl. every dtype pair native in 32x32 tiles:
  PCC >= 0.984 bf4, the bf16 cells 0.99996; 32 new sharded prefill cells, M = 512 / 1024, all 2D with no conversion);
  test_automatmul_l1s 81 passed / 2 skipped. BH Galaxy chip (TTOP bh-glx-120-d06u02 chip 0): io 453, l1s 81 / 2.
  Final (binaries 4a28a418c4c): QB2 single-die suite 1423 passed (1 failed: a 1D bias test case below 1D's M range,
  fixed in the test), ccl one process 49 / 49 and per case 49 / 49; Galaxy chip suite 1424 passed, glxmesh one process
  142 / 142; after the in-place fused bias (8a333705693) io 472 / 472 on both (NAT_HANDOVER §3).
- Device-free parity (TTOP sandbox, sources 7384e842ffa + the bias commits): programs 1340 identical / 0 failing (94 not
  ported), call path 1434 same on the QB2 grid and on the Galaxy grid, cost model 25663 calls / 0 failing.

**Round 2 decisions (NAT, 2026-12-04, after origin/tcheda/automatmul 94940acae3c, GRD's guard, was merged).**
- **Plain interleaved weights read tile by tile (IO-5 closed).** tt-metal reads any DRAM-interleaved weight, and an
  [N, K] one with transpose_b, natively; automatmul refused them (prepare_weight at load, a host round trip: not parity).
  WeightLayout::il marks a weight with no strips (ceil(N / 32) % 8 != 0, or [N, K]: trb). Such a weight plans 1D / 2D
  only: the in1 sender's stock read (tt-metal's own: one TensorAccessor page per tile, natural column order; 1D through
  its w_interleaved path, 2D without IN1_STRIPS); [N, K]: the tile strides swapped (stride along N = Kt, along K = 1,
  next K block = ibw, a column block starting at n0 Kt) and each tile transposed in the unpacker (AMM_IN1_TR:
  matmul_block's transpose argument; the row loop has no transpose, so no AMM_FAST_MM and no remainder subblock).
  Priced (C++ only): one request per tile (cost1d's w_interleaved read, cost2d's in1 read with no read-ahead), each
  bank's load per K block taken from the page map, since every sender reads the same K block at once: [K, N] page
  k Nt + n spreads a block over the banks, but [N, K] page n Kt + k puts a block of ibw < 8 K rows into ibw banks when
  Kt % 8 == 0 (the Galaxy CMP's trb_n2k_m32 at 1D ibw 4 ran 67.0 us against 43.4 priced with an even spread). No BANDS / ROWS / GATHER / half-tile plans for such a weight; the L1S route goes native 2D at any M.
- **1D at one row tile: only for a weight read tile by tile.** Tried as a priced decode candidate for every weight
  (MT_MIN 1 in C++ and _pyref: 7 of 1434 parity signatures moved to 1D, all within 1 % of BANDS) and measured (NAT-8):
  at M 32 1D ran 0-1.8 us slower than BANDS in 3 of 4 shapes, and the two prices sit inside the BANDS model's own
  +-1 us error there (BANDS K 2560 N 4160 over-priced by 0.5-0.9 us), so the pick was a coin toss that lost 4 % on
  K 2560 N 4160 (the act / epi suites' BANDS cases). Reverted: 1D at one row tile only where BANDS cannot run (il).
- **Bias in any float dtype, sharded, and with a sharded output.** Epilogue / CostEpi carry the bias's dtype (bdt):
  its CB format and tile bytes in BANDS / 2D / 1D and in their CB budgets (BANDS' geometry now counts the bias CB,
  which it did not); matmul_io fuses bf16 / bf8 / bf4 / fp32 biases, interleaved or sharded (the kernels read the bias
  through its TensorAccessor), with any output placement; a sharded result a plan wrote without its bias gets the add
  on an interleaved copy. Not fused: ROWS, SwiGLU, a full [M, N] bias (NAT-1).
- **The CB room counts a sharded output the call allocates** (4a28a418c4c, round 1's last fix).
- Every new program passes GRD's launch check (test_automatmul_guard, and every program the suites build).

**Round 3 (NAT, 2026-12-04 evening; origin/tcheda/automatmul 139f12b160f, ISR, merged first).**
- [N, K] reads column by column (NAT-11 closed): the convoy, not the compute.
- Batched weights [B, K, N] read in place by a batched mode (NAT-3); its readers one block ahead (NAT-15); tt-metal's
  batched DRAM-sharded I/O (weight height-sharded by batch, activation / output L1 height-sharded) read and written in
  place and priced (NAT-13 / 14). QB2: not slower than tt-metal on any surveyed batched shape, on either I/O.
- Fused selu / softplus through tt-metal's own forms (NAT-6; measured cycles 1399 / 876 per tile).
- What tt-metal main accepts on Blackhole, established on a BH Galaxy chip (`fp_model/nat/accept_probe.py`,
  `results/glx_acc`): transpose_a, an L1-interleaved weight, an fp32 weight, a bf8 activation in 16x32 tiles, fused
  selu / softplus and sub_device_id (an 8 x 4 sub-device): accepted. 8x32 block-float activations: refused
  (matmul_device_operation.cpp:213). bf4 in 16x32 tiles: runs, PCC 0.985. fp8_e4m3: no TILE tensor
  (tensor_spec.cpp:172: ROW_MAJOR only); mxfp4 / mxint8 / 4 / 2: no tensor (unsupported data format); mxfp8 / mxfp6: no
  ttnn dtype. untilize_out (1D, ttnn.matmul): runs, wrong data (PCC 0.07). global_cb: a worker-sender global CB is
  refused (matmul_device_operation.cpp:1283: the sender must be a DRAM core: the prefetcher's); the DRAM-prefetcher
  path itself not built here. The probe also found automatmul returning wrong data for a bf8 / bf4 activation in
  16x32 / 8x32 tiles (its typecast to bf16): refused now (NAT-5).

**Against tt-metal on the same I/O** [M] (CMP protocol, tree 7384e842ffa; QB2 qb2-120-p04t03 die 0, Galaxy
bh-glx-120-d06u02 chip 0; table SUPPORT_MATRIX.md "NAT", cells NAT_HANDOVER §4): 39 cells per machine (dtype pairs at
M 32 / 1024, L1 block-sharded ROW / COL_MAJOR, L1 width-sharded, Llama 70B Galaxy shapes). Best automatmul (in place or
strips) / tt-metal's best config, sustained geomean 0.769 (QB2) / 0.751 (GLX), no cell lost. In place: 0.826 / 0.807,
one cell lost on both: l70_qkv (M 32, K 2048, N 1280 bf8; 13.24 vs 11.52 us, 1.15x; strips 8.06). Its in-place read (5
tile columns per bank, interleaved page order) runs 64 % slower than BANDS is priced (9.22 us, the strips' price), so the
planner never tries another plan (§4 NAT-9). The sharded cells win most (0.33-0.66): tt-metal's block-sharded 2D and
width-sharded DRAMSharded configs run far below automatmul's 2D on the same shards. ws_p1024 (512 KB width shards in and
out): tt-metal refuses every config (L1 allocation / CB clash); automatmul hit a CB / L1 buffer clash too, because the
output shard it allocates after planning was not counted in the CB room. Fixed (4a28a418c4c: plan_entry takes the
output shard's bytes off the room; test_io_sharded_large_shards).
- Parity (sandbox): programs 1340 identical (0 failing), call path 1434 same (QB2 grid; incl. 420 dtype signatures and
  the native2d route), Galaxy grid / cost: NAT_HANDOVER.md.

**Against tt-metal** (fp_model/nat/cmp, ABBA, P and 10-call, stamped AICLK; tt's best program config on the same I/O):
SUPPORT_MATRIX.md "NAT: automatmul vs tt-metal" and NAT_HANDOVER §4.

**Round 4 (NAT-4, 2026-12-05; branch `tcheda/automatmul-nat4`, handover NAT_HANDOVER.md §9).** The configurations
tt-metal accepts on Blackhole that automatmul still converted or refused, re-established on a BH Galaxy chip (exabox
bh-glx-110-a09u08, 75 W; `fp_model/nat/r4/cmp/cmp4.py`, every tt program-config family on the same I/O, results
`fp_model/nat/r4/results/glx2/acc`), are now read as they are:
- **transpose_a: native in 1D / 2D** (tt-metal: native in 1D / 2D / reuse, transposed first in MC / DS). The activation
  tensor [K, M] is read by the tt in0 sender with its tile strides swapped (along K: MtF, along M: 1, next K block ibw
  MtF, next M block pcm; start tile m0) and each K block's in0 tiles are transposed into `cb_in0_transposed` (cb 10) by
  mm2d_compute before the block's matmul (AMM_IN0_TR: tt-metal's transpose_tile_block, 4 tiles per Dst acquire; the
  packer L1 accumulation it turns off is turned back on for the next partials pack). The planner then offers 1D (also at
  one row tile: no BANDS / ROWS / GATHER plan reads a transposed input) and 2D with the tt sender only, and prices the
  pass per block (`cost2d::tra_pass_cycles`: per tile the 59-cycle tile pack the copy-out measured, per block 120 for the
  reconfigurations [A: the pass is not measured alone; the tra / notra CMP twins bound it]). Native for an interleaved
  32x32-tile input of one batch with an interleaved output; a sharded, tiny-tile or batched transposed input keeps
  ttnn.transpose first (tt-metal's MC / DS / BHS do the same). Galaxy, pass a: 14.9 vs tt 16.0 us (M 32), 97.0 vs 107.8
  (M 1024), 25.1 vs 29.9 (M 128, K 4096).
- **L1 weights (interleaved, WIDTH or BLOCK_SHARDED) and fp32 weights: read in place tile by tile** (WeightLayout::il,
  1D / 2D through the weight's TensorAccessor, the read tt-metal's 1D / 2D use). Priced: an L1 weight has no DRAM
  channel; each request occupies the L1 bank that serves it for noc::T_SVC_L1 plus the response's flits (the NAT-14
  serving decomposition), the bank of a page from the allocator's L1 bank count (interleaved) or the shard map
  (`l1_shr` / `l1_shc`; `cost2d::in1_shape_l1`, `cost1d::l1_serve_us`), and its bytes count as NoC, not DRAM, energy in
  the clock fixed point. A float32 weight is WeightDtype::FP32 (4096 B tiles, Float32 CBs, unpacked to tf32 in SrcA as
  tt-metal does). In DRAM it is read as strips wherever its layout is one, as every other DRAM weight (interleaved with
  ceil(N/32) % 8 == 0, tt-metal's own DRAM-sharded layout; round 4b, 771ebed044b): tile by tile it lost to tt-metal's
  DRAM-sharded program on that program's own tensor (Galaxy, M 32 K = N = 2048: 48.8 vs 40.6 us), as strips BANDS reads
  it at 35.8 (0.88; M 128 0.75; interleaved M 1024 2D strips 126.7 vs tt 130.8). Other float32 layouts (DRAM interleaved
  with ceil(N/32) % 8 != 0, [N, K], height-sharded, a DS weight whose partial last shard leaves three strip widths) stay
  tile by tile. Its math is priced with the bf16 tables (the fidelity phases are the same), its bytes through w.tb;
  the SrcA unpack of a 4 KB tile is taken as the bf16 tile's 17 cycles [A: the unpacker is datum-, not byte-bound for 1-2
  KB tiles (bf8 16, bf16 17); to be measured]. **An L1 HEIGHT_SHARDED weight is refused:** tt-metal refuses it in every
  program config on BH ("input B in L1 must be WIDTH_SHARDED", matmul_device_operation.cpp:2556; the default, 1D and
  reuse configs all TT_FATAL in the sweep), and automatmul's tile read of one returned wrong data (BH Galaxy chip,
  K = N = 2048 bf8 on 64 one-tile-row shards: PCC 0.017, `r4/results/glx2/acc/amm_a.jsonl` wl1hs_m32). An L1
  BLOCK_SHARDED weight, which tt-metal takes only in minimal_matmul, is read correctly (PCC 0.99997) at 0.82 of it.
- **bf8 / bf4 activations in 16x32 tiles: native at M <= 32** (NAT-5): the tiny-tile BANDS reader steps its bank
  offsets by the input buffer's aligned page size (544 / 272 B pages sit 576 / 320 B apart in a DRAM bank;
  `CallIo::a_pstride`, AMM_IN_PSTRIDE in astream_out), one read per page. 8x32 block-float tiles stay refused (tt-metal
  refuses them, matmul_device_operation.cpp:213). Block-float 16x32 tiles above M = 32 or with batch dims, and fp32
  tiny tiles, are not native (see §4 NAT-5).
- **sub_device_id: native (1D / 2D on the sub-device's worker rectangle).** matmul_io builds a view of the weight layout
  over the rectangle (`sub_view`: gx / gy its size, co its NoC coordinates, origin ox / oy, `subdev`; cached per
  layout and rectangle), the planner plans 1D (also at one row tile) / 2D on it, and the program factory translates the
  built program (kernel / CB / semaphore core ranges, per-core runtime-arg cores, the address slots) by the origin
  after GRD's check. tt-metal anchors its 1D / 2D grid at the sub-device's start the same way and refuses its default
  config there. A non-rectangular sub-device is refused (tt-metal's 1D refuses it too).
- **untilize_out and global_cb** stay converted / refused on tt-metal's own evidence (§4 NAT-7), re-measured in round 4
  on the BH Galaxy chip (`fp_model/nat/accept_probe.py`, `r4/results/glx4/accept.jsonl`): untilize_out in tt-metal's
  1D config returns PCC 0.073 (automatmul's to_layout after the call: 0.99999); a global CB with a worker sender is a
  TT_FATAL (matmul_device_operation.cpp:1283, the sender must be the prefetcher's DRAM core).
- **16-row tiles up to 256 rows (NAT-4):** bf16 / bf8 / bf4 activations in 16x32 tiles are read natively by one BANDS
  band up to 256 rows (batches folded); 8-row tiles stay at M <= 32. A block-float output in 16x32 tiles is packed into
  64 B-aligned CB slots and written page by page (AMM_OUT_DSTRIDE), the activation's pages read into 64 B-aligned slots
  (AMM_IN_DSTRIDE) from their buffer's aligned page stride (AMM_IN_PSTRIDE): with 544 B slots the DRAM reads landed
  misaligned and returned garbage (BH Galaxy, PCC ~0; tt-metal's sender uses the DRAM-aligned tile size the same way).
  The 2D / 1D / ROWS programs and the kept 2D rule never take 16-row tiles (32-row programs).
- **L1-weight 1D pricing (L1W).** The first L1-weight price picked pcn 1 / ibw 32 / the tt sender on 64 slices (priced
  9.78, measured 13.5; ABBA 1.014 of tt-metal's 13.31). Two mechanisms the L1 path lacked, both from existing terms:
  the L1 banks' responses' busiest NoC0 link per K block (`cost1d::l1_resp_link_us`; placement-blind bank map, routes
  east then south: 80 B/clk demanded at pcn 1, over-subscribed) and, while it is over-subscribed, the box's NoC1
  landings (the in0 multicast and the in0 pages into the sender) slowed to LINK_B / 2 inside the slices' in1 windows
  (§2.18 N6 / P5g: slowed multicasts landed at 26.6-30.8 B/clk; the sender-tile page landing assumed the same NIU path
  [A]); and the L1 weight's bytes as NoC, not DRAM, activity in the clock fixed point. The pick moves to pcn 2 (first
  ibw 16 / the amm sender, the sweep's measured best 9.30 us, `r4/results/glx4`; on the final tree ibw 32 / the tt
  sender, sustained 9.92 against the sweep's best 9.72, `r4/results/glx5`): interleaved ABBA against tt-metal's best
  (1D 12 x 2, ibw 8, pcn 3, 13.28 us) 0.7517 [0.7511, 0.7523]. Not
  fully derived: pcn 1 / ibw 32 is still priced 10.2 against 12.3-13.5 measured (§4 NAT-16).
- **Sub-device 1D pricing (NAT-17).** On a sub-device the DRAM-interleaved weight's tile-by-tile reads from the 8 DRAM
  doors all cross into one rectangle: the 1D price now applies the L1W pair to them (`cost1d::resp_link_priced`: an L1
  weight, or a DRAM-interleaved weight on a sub-device). The door of a slice's tile (k, c) is EP_NOC0[(k Nt + c) % 8]
  (the interleaved page rotation), averaged over the 8 k phases; the busiest NoC0 response link into the rectangle
  (east then south from the door, the rectangle's die rows from the view's origin: Geo `oy`) bounds the block's read
  (`in1_block_us` = max(channel, link)), and the box's NoC1 landings are contended while that link is over-subscribed.
  The pick moves from pcn 2 / ibw 8 (32 slices) to
  pcn 4 / ibw 16 (16 slices), within 1 % of the sweep's best; ABBA 1.0082 -> 0.9691 of tt-metal (§4 NAT-17).

### 2.25 The in-place weight reader: issue cost, door per-response gap, own-piece waits (ISR, 2026-12-04)

(Numbered 2.24 on tcheda/automatmul-isr / -isr6 / -isr7; renumbered when merged next to NAT's §2.24. The ISR entries'
cross-references (§0.1, §1.2, §2.3, §4 ISR-*) were updated to §2.25 on tcheda/automatmul-int; a "§2.24" left in an
ISR text means this section.)

The in-place DRAM-sharded / interleaved weight (`_sharded_strips`: 4 strips per bank, one request per strip row of
1-5 tiles) lost to tt-metal's DRAM-sharded reader by up to 1.5x (CMP §4 loss A: l8_qkv 23.64 vs 15.66 us P). The
measured bank stream fell with the request size (576 B 19 GB/s, 1-2 KB 37, 2.3 KB 52, >= 5 KB 60).

- **Mechanism: the reader's issue loop, not the DRAM.** wstream's generic piece loop calls `piece_end` twice,
  `src_off` and `l1_of` per request: 6-7 `divu` / `remu`, each 6-33 cycles on the BH baby RISC-V (ISA BabyRISCV README,
  EX1). One request per strip row then costs its reader 175-262 cycles (in situ, pre-ISR kernel, p03t08: 235-247
  cycles per row at 128-168 K rows, 175-181 at 576 B). Four readers per bank give the bank 4 x row bytes per ~238
  cycles: 1-2 KB rows 37 GB/s, 2.3 KB 52, 2.9 KB 59, exactly the CMP curve. Evidence that it is the reader and not the
  bank: kv512_bf4 P1c1k1 (2 readers per bank) 24.66 us vs P1c1k2 (4 readers, same requests) 13.38: doubling the
  readers halved the time. MEAS_dm s10.6 had already measured 1-2 KB requests at 0.93-0.99 of the channel with 4
  endpoint-row readers.
- **Decision: a division-free row loop (wstream `fast_rows`).** For a row-strided strip (row_stride != 0) whose rows
  fit one packet, whose ring is not slot-padded and whose block is whole rows (always: blk = kb rows), a block's
  requests are issued from running source / L1 offsets. Disassembly (`fp_model/isr/ws_new.dis`, loop 0x6990-0x69c4):
  14 instructions incl. the CMD_CTRL and per-trid outstanding polls, i.e. the poll floor C_ISS_FLOOR 32. The generic
  loop is unchanged for contiguous strips (16 KB pieces: 69 B/clk at 238 cycles, never binding), slot-padded rings and
  rows > 16 KB. Kernel-only A/B on the CMP harness (tmain host code, ABBA, P, p03t08, `fp_model/isr/out/a_*`):
  l8_qkv 23.63 -> 15.16 us, ttt8_qkv 24.27 -> 15.25, q27_qkvg 30.04 -> 23.17, g31_qkv_sl 31.78 -> 29.48, kv512_bf4
  13.38 -> 9.05 (P1c1k1 24.66 -> 9.83), q27_inproj 31.27 -> 29.34, g31_qkv_full 34.70 -> 33.63, l8_o 12.32 -> 11.83,
  kv256_bf8 7.20 -> 6.58.
- **Decision: price the issue loop (`C_ISS_ROW` 32, `C_ISS_PIECE` 238), not RD_REQ_CYC.** A reader's rate cap is
  piece / (cycles of the loop it runs) x f. RD_REQ_CYC 50 ([M] MEAS_dm s2 run B, a lab kernel) is gone. C_ISS_PIECE is
  the in-situ figure of the generic loop above (data-dependent divides; it binds only below ~16 KB pieces).
- **Decision: weight-read channel occupancy REQ_A_RD 0.5 cycles per request.** MEAS_dm s10.6 (endpoint-row readers):
  2-16 KB at 46.4-46.8 of 46.9 B/clk = 0.4-1.5 cycles per request; its 1 KB 43.5 was the lab kernel's own issue (91
  cycles per request x 4 readers = 45 B/clk). In situ after the fix, 1-2 KB in-place rows stream at 44.7-45.5 B/clk per
  bank (l8_qkv, ttt8_qkv, q27_qkvg; `fp_model/isr/hyp.py`). REQ_A_CYC 5 (s2 run A's placement-blind affine fit, link
  sharing in its intercept) stays only for the output writes (`out_tail`).
- **Decision: a door with more readers than response VC numbers holds each response at least `T_RESP_MIN` 32 cycles.**
  Probes after the fix (p03t08, `fp_model/isr/out/b_new.*`, `hyp.py`): column splits of small rows are slow, and the
  cost is per request at the bank, not per reader: 6-8 readers per bank at 1088-1152 B run 31.0-34.0 cycles per request
  (l8_qkv c2 / c3 33.2, q27_qkvg c2 31.0, g31_qkv_sl c2 34.0) against 23-25 cycles of channel time; wider slices run at
  the channel (q27_gateup c2 2304 / 2880 B 55.5 vs 55.3; l8_gateup c2 1728 / 2304 B 45.0 vs 43.0; q27_o c2 1152 / 1728 B
  35.4 vs 34.4 priced). Priced as a stage after the channel's fetch: each response holds the door max(bytes / channel,
  T_RESP_MIN) when the bank has more readers than _noc.N_VC_RESP (4) response VC numbers; with <= 4 readers (every cs = 1
  decode layout) the channel binds (l8_qkv c1 1088 / 2176 B 35.9 vs 34.8 cycles; MEAS_dm s10.6 1 KB 23.5). [M]: the
  value is these probes' (32 = the issue floor C_ISS_FLOOR by coincidence or not; the door's own mechanism is §4 ISR-2).
  The additive form flits + PKT_GAP + L_INJ (16) fits <= 1152 B within 3 % but over-prices 1.7-2.9 KB slices by 4-12 %
  and loses q27_gateup / l8_gateup's c2 picks: rejected. Off by +24 % on 12 readers of 576 B (q27_qkvg c3 25.8 vs 32:
  c1 wins there anyway). Effect on picks: cs = 1 where splits make <= 1.2 KB requests (l8_qkv, q27_qkvg, g31_qkv_sl: c2 /
  c3 measured 20.4-38.4 vs c1 15.2-29.5), splits of wide rows (q27_gateup c2 54.5 vs c1 58.3, l8_gateup c2 35.9 vs 36.5,
  l8_o c2 11.3 vs 11.8, q27_lmh c2 / c3 98.6 / 95.8 vs c1 104.2).
- **NoC1 weight readers keep REQ_A_CYC.** REQ_A_RD is a NoC0 endpoint-row measurement; priced on NoC1 too it made the
  swap variant (weights on NoC1) of kv512_bf4 k2 the pick (8.14 priced) where it measures 10.89 vs 9.05 unswapped.
- **Decision: a first response waits behind the other readers' own pieces.** `l_first` priced the door wait as (k - 1)
  16 KB packets; a row-strided reader's queued request is its strip row. Now the sum of the other readers' pieces.
- **Result (CMP protocol, ABBA, P / 10-call, stamped AICLK; amm = this tree, tt = main 21a3626 + #67360 re-timing
  CMP's winners; `qwen38-mm-bw/fp_model/ISR_HANDOVER.md` §3).** QB2 (p04t01 die 0) L1-sharded decode, in place / tt best
  same I/O: geomean 0.918 P / 0.908 10-call (CMP: 1.011 / 1.000), 16 / 2 / 2 (P); losses g31_qkv_sl 1.145 and l8_lmh 1.034
  (ISR-1). L1-interleaved decode 0.813, prefill 0.854, no loss. Galaxy (d05u08 chip 0): Llama-70B decode 5 / 5 (l70_qkv
  1.078 -> 0.810), qwen36 TP8 3 / 3, glx_l8_qkv 1.516 -> 0.970; losses g31_qkv_sl 1.056, l8_lmh 1.030 (ISR-1) and two
  column-split picks the QB2 dies run fast and this die slow: q27_gateup c2 65.1 vs c1 58.3 (QB2 54.5 vs 60.5), l8_down
  c2 43.6 vs c1 33.8 (QB2 34.5 vs 33.6). Profile (`fp_model/isr/out/prof_gx.jsonl.z`): bank 0's six row-11 readers end
  11-12 us after every other bank's: ISR-1 again, made worse by the split's deeper door-4 backlog (§4 ISR-1).
- **ISR-1 decision (2026-12-04, second round): the request VC map is chosen per program (`door_vcs`).** wstream's
  static request VC was bank & 3, so banks 0 and 4 (doors (0,11) and (9,11)) shared VC 0 on row 11. With datelines
  (`_noc.req_dateline`) bank 4's requests enter door 0's router on the link and dateline bit that bank 0's own requests
  arrive on, and queue behind door 0's backlog (`_noc.req_crossings`); in column splits the off-row readers' requests
  run down the door columns and cross more doors. Now program5, the L1S gather and C++ `bands_program` set each bank's
  VC from `noc::assign_vcs` over the program's own (reader, bank) request routes (the exact 4-colouring with the fewest
  crossings on a shared VC; zero for every c1 / c2 / k2 layout checked, one for c3). The price has no head-of-line term
  then (none is left to price); REQ_HOL stays off.
  - Evidence (forced plans, P, same die, `fp_model/isr/out/kvd_*`, kernel-only maps `kv_*`): door_vcs vs bank & 3 on
    QB2 p04t01 / Galaxy d05u08: g31_qkv_sl c1 31.91 -> 27.41 / 29.42 -> 27.39; q27_gateup c1 60.40 -> 57.16 / 58.44 ->
    57.54, c2 54.55 -> 54.61 / 65.11 -> 54.57; l8_down c2 34.51 -> 32.79 / 43.61 -> 32.73; l8_lmh c2 297.9 -> 289.7 /
    298.7 -> 291.6, c3 303.3 -> 293.2 / 302.8 -> 289.8. Other single-bank VC changes (bank 1, 5, 6 alone) change nothing
    (+-0.2 %); only separating banks 0 and 4 matters (bank 4 alone to VC 2: same gains and costs as any full map).
  - Cost, measured, mechanism open (§4 ISR-5): the decoupled bank 0 / 4 pair costs +0.2-0.6 us (+1.0-3.1 %) on the c1 /
    c2 plans whose coupling was benign (g31_qkv_full 33.72 -> 34.19, l8_gateup c1 36.58 -> 37.18, l8_o c1 11.87 ->
    12.11, q27_o, q27_inproj +1.0 %); P and the 10-call metric agree, the device profiler does not reproduce it (with
    zones on, door_vcs is the faster one).
  - The die dependence (CMP / ISR item 2): the harvest moves the row-11 readers (p04t01 dev 0: ENABLED_TENSIX_COL 0x1FF7,
    bank 0 readers at physical x 1-4, bank 4 at 11-14; p03t08 0x2FDF and d05u08 0x3FFE: 2-5 and 10-13), which changes how
    deep the coupled backlog gets: g31_qkv_sl c1 31.9 on p04t01, 29.4 on the other two. Decoupled, it is 27.3-27.4 on all
    three. AICLK (1.35 GHz under load, stamped) and GDDR speed (16000, tt-smi) are equal on the three dies. The coupling
    test reads only rows and door columns, so the price needs no per-die harvest input once the map is coupling-free.
- **Result, round 2 (merged with GRD, door_vcs; full CMP set, same protocol; b87056f re-run amm-only on the same
  dies; `qwen38-mm-bw/fp_model/ISR_HANDOVER.md` round 2).** QB2 p04t01 L1-sharded decode in place / tt best same I/O
  0.915 P / 0.906 10-call, 14 / 4 / 2 (P), 17 / 3 / 0 (10-call); Galaxy d05u08 0.875 / 0.867, 24 / 0 / 1 (P); every
  Llama-70B / qwen36 TP8 / prefill case a win or tie. Left: g31_qkv_full 1.012 P on both (tie in 10-call; ISR-5),
  l8_o 1.011 P on QB2 (ISR-5), q27_lmh vs b87056f +2.1 % QB2 / +0.7 % Galaxy (ISR-5 on its c2 pick), q27_gateup_p4k
  vs b87056f +3.5 % (2D prefill, identical code: power-loop bimodality), l70_wo_p1k 10-call 1.036 (CMP F).
  Validation: parity GREEN (cost 25662, call 540 / 350 / 24 both grids); QB2 suite 973 passed / 5 skipped, ccl 49 / 49,
  trace 54 / 54; Galaxy 973 / 5 skipped, glxmesh 142 / 142 per case; kargs 7 / 7.
- **Validation.** Parity (05f6f30964b): cost replay 25662 / 25662 bit-exact, call path 540 / 350 / 24 on the QB2 and
  Galaxy grids. QB2 suite (p04t01): 951 passed / 5 skipped, ccl 49 / 49, traced C++ vs Python 54 / 54 equal. Galaxy
  (d05u08 chip 0): 951 / 5 skipped, glxmesh 142 / 142 one process per case.
- **ISR-5 decision (2026-12-04, round 3): an L1-sharded output is written on NoC0, and its writes are priced on their
  routes.** The +0.2-0.6 us of door_vcs on benign plans (and loss C, ISR-3, and q27_lmh c2's under-price) are one
  mechanism: the L1S gather's output writes. Measured with one L1 timestamp pair per RISC and phase, written at kernel
  exit and read after the run (`fp_model/isr/isr_stamp.py`; the profiler's zones change the result):
  - The weight streams end at the same time under door_vcs and bank & 3 (g31_qkv_full last W end 31.0 / 31.1 us); the
    difference is after it: the output phase (cb_out complete -> writes acked) of the last writers takes 2.6 / 2.2 us
    (median 0.8 / 0.6). With door_vcs every member's output is ready within 0.4 us; with bank & 3 the coupled bank 4's
    members are later, so the writes overlap their compute.
  - Direct test: the same writes, same sizes, to the writing core's own L1 (no link crossed): the output phase drops to
    0.21-0.31 us everywhere and P to g31_qkv_full 32.32 / 32.76 (door / bank & 3), l8_o c1 10.51 / 10.50, q27_lmh c2
    94.59 / 96.82: the loss is in the routes, and door_vcs is then the faster map.
  - The routes: tt-metal's decode output is width-sharded over the 8 cores of logical row 0 (physical row 2). NoC1, the
    activation kernel's NoC, routes north then west, so every member's writes enter that row and go west on it:
    130-608 KB on the busiest link (`isr/wtail.py`, p04t01 harvest), 1.5-7.2 us at 64 B/cycle, against measured output
    tails of 1.6-6.9 us. NoC0 routes east then south, down each shard's own column: 36-144 KB.
  - The swap variant (weights on NoC1, activation and output on NoC0) is no fix: g31_qkv_full 48.3, l8_o 15.3, q27_lmh
    c2 176 us (the in-place stream on NoC1).
  - Decision: the weight kernel issues the output writes on NoC0 (l1s_astream.cpp / wstream.cpp `AMM_OUT_NOCW`; K1
    holds: each RISC stays on its own NoC). The activation kernel still decides every write and posts it into a mailbox
    (entries at cb_part's base, which is dead on an output core once cb_out is complete; two semaphores, zero at every
    launch); wstream issues the posted writes after its stream. Measured (P, p04t01, the tree's kernels): g31_qkv_full
    34.26 -> 32.78 (tt 33.81), l8_o c1 12.16 -> 10.96 / c2 11.72 -> 10.83 (tt 11.51), q27_lmh c2 100.97 -> 95.76 / c3
    96.09 -> 95.34 (b87056f 98.68), g31_qkv_sl 27.37 -> 26.67; PCC unchanged.
  - Price: `_cost_bands.out_l1_links` / `cost_bands_sim.cpp out_l1_links`: every member's output tiles on the NoC0 route
    to their shard core (inject and eject included); in the order the outputs become ready, each member's writes take
    each of their links from the later of the ready time and the link's previous user, EP_B_PER_CLK per cycle. The output
    geometry is part of the plan (`w.out_geo` / `CostEpi::out_geo`, set by the L1S entry from the output's memory config,
    `default_out_mc` when it has no shard spec; in the plan keys). Without a geometry (L1-interleaved output) the
    aggregate L1 write cap stays. Priced vs measured (p04t01): g31_qkv_full c1 33.22 / 32.78, l8_o c1 10.98 / 10.96, c2
    10.76 / 10.83, q27_lmh c2 96.75 / 95.76, c3 96.29 / 95.34: picks l8_o c2 and q27_lmh c3 (round 2 priced q27_lmh c2
    95.34 < c3 95.56 and measured 100.97 / 96.09).
- **l70_ff1_p2k (round 3, item 3): an uneven DRAM-sharded weight read in place; no 2D change.** tt-metal accepts N 3584
  in shards of 480 (the last shard 224 wide) and keeps every shard [Kt, Wb] tiles with holes past N, so the strip reader
  reads it as is (`wrap_weight` / `_wrap_dram_sharded` now ask 8 shards covering N; test `test_raw_dram_sharded_uneven`).
  Galaxy bh-glx-120-d09u02 chip 0 (130 W, fw 19.17.1.0): in place 117.42 us P vs tt 117.25 (tie). Forced 2D chunks in
  one interleaved run (`fp_model/isr/isr_2dprobe.py`): the planner's pick 115.24, its two M chunks forced 113.22, the
  single 120-core chunk (pcm 7, pcn 10) 115.15, (pcm 8, pcn 10, 1 x 4) 115.58; an earlier run read 117.35 / 114.71 for
  the pick / the 120-core chunk. The 120-core chunk runs at 1.145 GHz against 1.20-1.23 for the 96-core ones; the
  differences are within the ±1-2 % run-to-run spread on this die, so the 2D planner is unchanged.
- **The 75 W Galaxy contour, re-measured (round 4, item 4).** l70_wo_p1k: our 88-core 2D plan was priced at 0.859 GHz
  and ran at 0.801 (Galaxy d05u08 and a08u02); tt's at 0.836-0.890. The cycle count was right (40.4 k priced, 40.5 k
  measured): the clock was wrong. The 75 W record (a08u08, fw 19.16) had no point between 55 cores (0.900 GHz) and the
  clamped 88-core one, and the contour interpolated across the gap. calibrate_clock on exabox bh-glx-110-a08u02 chip 0
  (75 W, fw 19.17.1.0, job 257468) with 66 and 77 cores added: the probe sits on the 0.800 GHz clamp from 66 cores in
  every precision (bf8 HiFi2 55 / 66 / 77 / 88: 0.864 / 0.799 / 0.799 / 0.800; bf16 HiFi2 from 55). GLX_DEFAULT and
  die_contour.cpp carry the new record (clamped points stay measured points); calibrate_clock measures 66 / 77 from now on.
  l70_wo_p1k is now priced at 0.800 GHz, 50.39 us (measured 50.42; tt on the same chip 52.95-53.15, so a win there).
- **q27_gateup_p4k vs b87056f (round 3, item 5): no difference; the round-2 +3.5 % was the 10-call window locking.**
  The two trees run the same 2D program (prefill, interleaved weight). Interleaved A B B A over 8 passes, one fresh process
  per run (`fp_model/isr/isr_abba.sh`, `abba_stats.py`, data `fp_model/isr/out/abba/abba_gateup`, QB2 p04t01): 40-call
  sustained in place 1283.9 (ISR) vs 1282.1 us (b87056f), paired difference -0.14 % (95 % CI -0.58 / +0.30 %, sign-flip
  permutation p 0.50). The 10-call windows land on discrete periods (996.7 us = 2 x 498.35, 1328.9, 1439.5: the TDP
  limiter locks a traced op's period to a few discrete values near its power limit; the stamped AICLK of the runs is
  0.84-0.92 GHz either way), 5 of 16 ISR runs and 1 of 16 b87056f runs at 996.7; P = (40 x
  sust40 - 10 x sust) / 30 then reads 1360-1393 instead of ~1290. Round 2's single pair compared such a P. Compare
  prefill cases near the limiter on the 40-call sustained time, over interleaved passes.
- **Rejected (measured, not landed): the request VC map and a shallower ring for the in-place stream.** g31_qkv_sl
  P1c1k1 loses to tt (29.40 vs 27.86 us): bank 0's readers (door (0,11)) end 3-4 us after the other banks' (profile
  `fp_model/isr/out/prof_p.jsonl.z`); their row-11 requests pass door 4's router on the same VC (bank & 3 = 0), the
  coupled backlog of BSM2-1 / BSM-3. Each fix wins g31_qkv_sl and loses elsewhere (kernel A/B, p03t08,
  `fp_model/isr/out/{d,v,v4}_*`): VC (bank & 3) ^ (bank >> 2) 27.30 us, but g31_qkv_full 33.64 -> 34.17, l8_gateup c1
  36.41 -> 37.11, l8_o c1 11.82 -> 12.12; bank 4 alone on VC 1: 27.29, but q27_gateup c2 54.53 -> 57.64, q27_lmh c3
  95.83 -> 99.21; 2 or 4 blocks in flight: 27.32 / 27.18, but l8_o c1 +2 %, q27_lmh c3 +2-4 %. Choosing per plan needs
  the request head-of-line priced (§4 BSM-3, BSM2-1, ISR-1).
- **ISR-6 decision (round 5, 2026-12-05): a door's responses are priced through the credit window that other doors'
  standing request queues leave on their links (`_cost_bands.standing_requests` / `credit_extra`, C++
  `cost_bands.cpp`; in `channel_rates`).** The Galaxy c3 loss (q27_gateup / glx_q27_gateup 63-67 us, g31_gateup 70 us
  against c2 54.6 / 66.3) is bank 2's door (NoC0 (0, 9)) running ~15 % slow for the whole stream: its column readers,
  whose requests never touch the congested rows, end 51-52 us instead of 43-45, so the door's output, not its input, is
  throttled.
  - Mechanism (ttsim-private `src/noc_perf.h`, the BH router "fitted to the BH RTL"): a link counts the credits in use
    over all its VCs (flits in the next router's input buffers plus credits on their way back); from NOC_LOW (48) on it
    sends on a VC only once all of that VC's credits are back, i.e. one flit per credit loop (L_HOP + NOC_CREDIT = 16
    cycles) per VC. Every decode stream keeps DEPTH blocks of row requests in flight per reader (c3 q27_gateup: 64 per
    reader, 768 per door), far more than the door's ~6.5 accepted, so each door's backlog stands in its request tree, one
    REQ_VC_BUF (16) FIFO per (link, VC, dateline). On row 9 between x 1 and 8 three such queues meet: bank 2's own row
    readers', bank 6's row-9 readers' (east along row 9, then south down column 9 to (9, 8)) and bank 7's row-9 reader
    ((14, 9), south to (9, 6)): 3 x 16 = 48, and door 2's responses to its row-9 readers x 6 / 7 cross those links (a
    door sends one response at a time, so the whole door waits). The chain: column 9's door backlogs (doors 4 / 5 / 7)
    hold bank 6 / 7's column queues back into row 9 (VC-independent: the credit count is over all VCs).
  - Evidence, Galaxy a08u20 (75 W, decode at 1.35 GHz, job 257710, `fp_model/isr6/exa/257710`): only bank 7's two
    row-9 / 10 readers not reading 54.9 us, only bank 6's row-9 readers not reading 55.2, bank 6's row-10 readers not
    reading 62.0 (no fix: they do not use row 9), 4 blocks in flight on every reader 55.0, on banks 6 / 7 only 55.0, 2
    blocks 54.75 (c2 unchanged by depth: 54.74); g31_gateup c3 70.3 -> 66.6 / 66.5 (bank 7's readers off / 2 blocks).
    Round 4's bisection and VC maps fit the same reading. A cycle model of the NoC0 request and response network with
    ttsim's rules (per-VC 16-flit buffers, credit return 7, NOC_LOW 48, 64 credits per link at most, round-robin input /
    output arbitration in RTL port order, VC allocation, datelines from a ring's node 0, the DRAM endpoint holding 8
    reads until streamed; `fp_model/isr6/rqsim/rqsim2.cpp`) reproduces the 30 measured points of `fp_model/isr6/rqexp_ttsim.txt`: q27_gateup c3 67.1 (meas
    63.3), every fix 55.7 (54.7-55.2), the bisection sets, bank 6's VC forced 0 / 1 / 2 / 3 81.0 / 63.6 / 66.8 / 67.1 (meas
    81.2 / 63.7 / 67.4 / 66.7), c2 54.3 (54.7), q27_lmh / l8_lmh c3 no loss (32 / 8 requests in flight per reader);
    with the credit rules off the same model runs q27_gateup c3 at 55.8. It misses most of g31_gateup's (67.8 vs 70.3).
    Over every decode case and cs on the Galaxy and QB2 geometries the model shows the loss only for c3 layouts.
  - Price (first order, from the same rules): pass 1 fills each door's backlog (requests in flight - REQ_DOOR_ACC) into
    its request tree from the door backwards, links in order of distance, each split equally among the readers behind
    it that still have requests to place; pass 2 caps a link pass 1 filled past NOC_LOW at NOC_LOW / slots per slot (a
    low-throughput link refills a VC only from empty, so the queues reach further back). The backlog stands while the
    readers still have more than their in-flight requests to issue and then shrinks with the door's remaining requests
    (B(u) = min(B0, R (1 - u) - REQ_DOOR_ACC)); a link holds the part of B(u) beyond the flits placed nearer the door. A
    response crossing link l can then hold W(u) = NOC_LOW - standing(l, u) credits there: it streams at
    min(pace, max(1, W) / (L_HOP + NOC_CREDIT)) flits per cycle; the door's stream grows by the difference, evaluated at
    32 points of the stream. Priced vs measured, Galaxy (estimate5, L1 I/O): q27_gateup / glx_q27_gateup c3 71.4
    (63.3 on a08u20 / a08u02, 66.7 on a07u08), g31_gateup c3 67.4 (70.0-70.3), c1 / c2 unchanged everywhere. The
    residual is the queue dynamics: the static fill takes a standing slot as full, the cycle model's time-averaged slot
    occupancy on the throttling links is ~0.6 of it (q27 c3 over-priced), and g31's longer responses lose more than the
    window rate gives (under-priced); only the cycle model has both. Every c3 case and the moved grid pick: ISR_HANDOVER
    round 5.
  - Picks (pyref call path, the parity grids: 964 signatures per grid): bf16_hifi4 K 3072 N 3072 M 64 (prepared strips)
    moves c3 -> c2 (DRAM I/O, both grids) and c3 -> c1 (L1 I/O, QB2) / c2 (L1 I/O, Galaxy); nothing else. Measured
    (Galaxy a09u20): c3 48.75 / 47.15 us vs c2 42.13 / 41.11 (DRAM / L1 I/O): the move is right (c3 priced 65.8 / 64.6). The in-place
    CMP cases: q27_gateup / glx_q27_gateup / g31_gateup c3 -> c2 on Galaxy; every other CMP pick unchanged.
  - Considered, not landed: capping a plan's blocks in flight by the same rule (wstream runtime arg 17 is per reader).
    Fewer blocks remove the mechanism at its source (above: 4 / 2 blocks, c3 54.99 / 54.75 vs c2 54.66), but on these
    cases a capped c3 is never faster than c2, and the static rule would pick 6 blocks for q27 / g31 c3 where g31 c3
    still measures 67.17 at 4 blocks (c2 66.30, b87056f 66.64): the rule is not exact enough at the boundary to choose a
    depth that is safe against b87056f. Needs the queue dynamics first (§4 ISR-8).

- **ISR-7 (round 5, 2026-12-05): the 2D output writes on two VCs and priced on their routes; a caller's bf16 Dst.**
  Data `qwen38-mm-bw/fp_model/isr7/` (`isr7_probe.py`: per-core L1 stamps per K block (in0 / in1 / compute UNPACK
  start, PACK end) and per output subblock (ready, written), per-launch ring stamps, kernel variants wvc / selfw /
  nofast; `out/a1` exabox 257713, `out/b1` 257759, `out/d1` 257778, `out/e1` 257781; all Galaxy 75 W, fw 19.17.1.0).
  - **The output phase (l70_ff1_p2k).** One-VC 2D NoC1 writers: a page waiting for one door of a door row blocks the
    other door's pages behind it on the row's westbound links (wormhole head-of-line, N15 / BSM2's mechanism, which the
    1D writer (`amm_out_r1.h`) and BANDS (`astream_out.cpp` AMM_OUT_WVC) already avoid; the 2D writers did not). Stamps
    (120-core chunk pcm 7 / pcn 10 / ibw 16, a07u08): the east writers (physical x 11-13) end last, 160 us vs 130 for
    the west ones; N15's flit model (`n15/wsim.py` with ack per subblock and the subblocks paced over the last K block,
    `isr7/wsim3.py`) gives the same order, 58.8 k cycles from the last block's start on one VC vs ~61 k stamped, 49.8 k
    with banks 4-7 on VC 3 vs 48.7 k stamped. **Kernel (landed):** `tt_mm2d_in1_receiver_writer.cpp`,
    `mm2d_in1_receiver_writer.cpp`, `mm2d_in1_sender_writer.cpp` write a DRAM output's pages of banks 4-7 on static
    VC 3 where they write on NoC1 (AMM_2D_OWRITE, host define AMM_OUT_WVC for a DRAM output, C++ `mm2d_program.cpp` /
    `_mm2d.program_2d`); one tile per NoC per bank as before. Measured (P, same plans): single chunk 162.1 -> 152.9 us,
    the two M chunks 169.6 -> 156.5, the round-4 pick 171.5 -> 163.0; Llama-70B wo neutral (51.15 / 51.25).
  - **The K loop is priced right.** Round 4's "first output write" stamp sat at the in1 receiver's last K block, not at
    a write. Compute stamps (UNPACK start / PACK end per block): fill 20.5 / 9.7 / 13.1 us measured vs 22.4 / 9.8 / 13.6
    priced, regular blocks 22.6 / 9.6 / 12.8 vs 23.4 / 10.2 / 13.6, the last block (reload) 39.5 / 17.3 / 22.9 vs 36.2 /
    15.7 / 21.0, compute end 129.0 / 56.7 / 75.4 vs 128.8 / 56.3 / 75.3 (single chunk / pcm 3 / pcm 4 chunks). The
    regular blocks are 3-4 % over and the reload 8-10 % under (RELOAD_PTS above 32 tiles is extrapolated); they cancel.
  - **Price (landed, C++ `cost2d::out_write_pages` = `_cost2d.out_write_pages`):** a DRAM output with the die's
    columns (CandKw / cfg `out_px`, from the weight's geometry; `out_perm` for an in-place interleaved weight) prices
    the write phase on its routes: every page from its core (untransposed: row 0 and column 0 on NoC0, the interior on
    NoC1; transposed: all NoC1) to its bank's door, busiest link or door pages x WR_DOOR_CYC (45.8) from the first
    packed subblock (the N15 / BSM2 link rule), and the writer's own issue + ack round trip per subblock (389 + 48 per
    page; the AMM_OUT_PERM_WB writer flushes: issue only). Without columns (fused collectives) the writer table stays.
    Against the flit model (VC split, ack, paced): +0..+9 % (ff1 single chunk 53.0 vs 48.9 k cycles, pcm 3 / 4 chunks
    +9 / +4 %, wo 0 %); the flit model's busiest link runs 42-44 cycles per page where it feeds two doors on two VCs.
    The planner now picks the 120-core chunk for l70_ff1_p2k (priced 161.1, measured 152.0-152.9 us).
  - **Picks moved** (offline, the sig shapes x M 128-4096 DRAM, old vs new 2D pricing): Galaxy 33, QB2 36 structural
    changes. Galaxy A/B (a09u08, forced old vs new config, both orders, prepared weights, wvc kernels): new faster
    ff1_70b_tp8 M=256 -2.5 %, ff2_70b_tp8 M=1024 -3.1 %, mlp_2560 M=2048 -1.3 %; new slower gdn_inproj bf16 HiFi2 M=1024
    +5.3 % (ibw 10 -> 16: the link rule over-prices ibw 10's output phase by 4 us vs the flit model, 1.4 us for ibw 16),
    k512 M=256 +2.8 % (2D -> 1D), bf16_hifi2 M=1024 +0.8 %, k512 M=4096 +0.7 %; lmh_odd M=2048 tie. The six cases
    whose old config is transposed (probe fixed to pass tr; exabox 258115, a08u02): new gdn_out M=2048 -3.6 % (129.9 vs
    134.8 us); new slower gdn_inproj bf16 HiFi4 M=1024 +7.0 % (309.8 vs 289.6: ibw 10 -> 16, both transposed), lm_head
    M=1024 +2.2 % (341.1 vs 333.9; the old one ran at 0.818 GHz, the new at 0.800), tiny M=1024 +1.8 %, gdn_out M=1024
    +0.8 %, qsa_merged M=1024 +0.5 % (old transposed, new untransposed). Priced / measured: the transposed old configs
    1.02-1.08 (out_tail 7-53 us), the new ones 0.98-1.02 except gdn_out M=2048 (1.09 / 1.08 both). §4 ISR-7a.
  - **Llama-70B wo at 75 W (round-4 item 4): density, the fp32 Dst, and the replay boundary.** On 32 cores (same
    per-core block, clock above the floor) amm runs 1.235-1.250 GHz / 29.5-30.9 us, tt-metal 1.261 (fp32 Dst) /
    1.293-1.300 (bf16 Dst) at 30.2-31.7 us: per op amm uses less energy (faster at the same cap) but draws more per
    cycle (the same work in 6-10 % fewer cycles); subblock shape and unpack volume move the clock < 0.5 %; matmul_block
    (FAST off) draws slightly less per cycle and takes 4-5 % more cycles: no lower-power variant at equal cycles. On 88
    cores amm sits on the 0.800 GHz floor (40.4 k cycles), tt at 0.89 (44.5 k cycles). tt's model config has
    fp32_dest_acc_en=False: honoured (below), the same config gives 47.7-48.1 us P / 47.85-48.50 10-call vs tt's 50.16
    (0.956-0.967), PCC 0.999901 = tt's.
  - **The replay boundary E (TRC's mechanism, §0.1 item 8, §2.18 TRC; no pricing change).** Per-launch ring stamps
    (own clock, l70_wo_p1k, a07u08): in-replay step 41.0 k cycles, the replay-boundary step 51.6 k: E = 10.6 k cycles =
    13.1 us at 0.807 GHz (`_cost2d.dispatch_terms_2d` replay10: 13.7 us). Per mode, the wo shape at the 1.35 GHz cap
    (no clock bias in the 10- / 40-call split), E per 10-call replay:

    | program | E (us) |
    |---|---|
    | automatmul BANDS | 2.8-3.3 |
    | automatmul 2D | 4.8-5.6 |
    | automatmul 1D | 7.3 |
    | tt-metal 2D / default linear | 10.2 / 11.6-12.0 |

    At 75 W tt-metal's split reads E ~0 because tt runs above the floor and its 10-call trace (idle replay gaps) runs at
    a higher clock than its 40-call trace; automatmul on the floor gains nothing from the gaps. The planner keeps pricing
    P (TRC); fewer kernel ranges would save ~536 cycles per range per replay.
  - **A caller's fp32_dest_acc_en=False is honoured (landed, C++ + _pyref).** `matmul(..., compute_kernel_config=)`:
    its math_fidelity (a plain weight; a prepared one must match) and fp32_dest_acc_en; without a config the Dst stays
    fp32, and an fp32 output keeps it. False: `WeightLayout::dst_fp32` = false on a copy of the weight's layout (its own
    plans and program-cache key; `AutoMatmulWeight.with_dst`), every builder (2D, 1D, BANDS, L1S gather, ROWS) builds a
    bf16 Dst (fp32_dest_acc_en false, FP32_DEST_ACC_EN only with fp32) with bf16 partials CBs (2D / 1D cb 5, BANDS / L1S
    / ROWS cb_part / cb_recv, no UnpackToDestFp32); the CB budgets keep the fp32 partials' size. Test
    `test_raw_bf16_dst` (every mode, PCC >= 0.995 vs fp32). Galaxy 75 W, the model's config vs default: l70_wo_p1k 48.10
    vs 50.23 us P, l70_ff2_p4k 400.4 vs 411.2, l70_ff1_p2k 153.0 vs 152.0 (within the run spread: 152.4 vs 153.1 in
    257781), l8_down_p1k 131.3 vs 137.9, l8_qkv_p1k 68.2 vs 70.2; PCC 0.999901 / 0.999851 / 0.993733 / 0.999798 vs
    0.999967 / 0.999967 / 0.993809 / 0.999876.
  - **Its price: the clock from its own contour, the cycles from its reload.** calibrate_clock measures the probe
    with a bf16 Dst too (`_clockcal.PRECISIONS_D16`, keys "dtype|fid|d16"); `clock(..., dst16)` reads those points (no
    points: the fp32 ones). Galaxy 75 W a09u08 (same session, fp32 / d16), bf8 HiFi2 32 / 55 / 66 cores 1.196 / 0.949 /
    0.817 vs 1.203 / 0.987 / 0.859 GHz. Cycles: per-block compute stamps of the same plans fp32 vs bf16 (257781) show
    every K block equal in cycles except the last one, which reloads the partials: 2.72 k (wo, 24 tiles) / 7.93 k (ff1,
    70) / 8.49 k (ff2, 78) cycles shorter, 113 / 113 / 109 per tile (fp32 tiles of 4 KB through UnpackToDestFp32 vs bf16
    tiles of 2 KB); the probe's cycles per pair (32 tiles reloaded per 2048 pairs) are 1.72-1.91 lower = 110-122 per
    tile. Priced: `reload_cycles(tiles, dst16)` = the fp32 reload - RELOAD_D16_SAVE (113) per tile, not below 0 (2D, 1D;
    cfg / Cfg `dst16`). l70_ff1_p2k: the saving moves the compute end (119.6 vs 129.3 us) but not the end: its writes
    are door-paced from the first output (writer end 149.7 vs 151.6): the model gives the same (the link rule's span).
    The Galaxy default record (`_clockcal.GLX_DEFAULT` = C++ `glx_default`, 75 W) carries the "fid|d16" points of the
    GLX_DEFAULT chip (bh-glx-110-a08u02 chip 0, exabox 257942, fw 19.17.1.0): bf8 HiFi2 32 / 55 / 66 cores 1.188 /
    0.916 / 0.800 GHz (fp32 record 1.163 / 0.864 / 0.799), bf16 HiFi2 1.138 / 0.819 / 0.800, the probe's cycles per pair
    34.33 vs 36.16 (bf8 HiFi2). The QB2 default (p03t08) has no d16 points: there a bf16 Dst is priced on the fp32
    contour (conservative) until the die is calibrated (calibrate_clock measures both). Model vs measured (Galaxy 75 W,
    same plans, fp32 -> bf16 Dst, with ISR-7a's link rate): l70_wo_p1k 51.16 -> 48.50 priced (the bf16 pick: sub 1x2, clock
    0.800 -> 0.808 on 88 cores, + the reload) vs 50.23 -> 48.10 measured; l70_ff1_p2k 154.3 -> 154.0 vs 152.0 -> 153.0
    (noise; link-paced); l70_ff2_p4k 422.6 -> 421.7 vs 411.2 -> 400.4: the model hides ff2's reload saving behind the
    output span (the transposed chunk's link phase), measured it is not hidden (open; ff2 priced +2.8 %). No pick
    changes under a bf16 Dst for these shapes except wo's subblock.
  - **ISR-7a: the busiest link at its own rate (landed, C++ `cost2d::out_write_cycles` = `_cost2d.out_write_cycles`).**
    The link rule priced every page of the busiest resource at the door's WR_DOOR_CYC (45.8); in every 2D output here the
    busiest resource is a link (1.5-1.7 x the busiest door's pages: a door row's westbound links carry both doors'
    pages), so link-bound phases were 10-19 % over and the planner left transposed (all-NoC1) and short-last-block plans
    that measure faster. Mechanism: a link moves one flit per cycle, 33 flits per 2 KB page (32 x 64 B + the header);
    N15's flit model (ack, VC split) adds 4-8 idle cycles per page on the busiest link, all upstream starvation (merging
    packets on the same VC hold the routers before it; `isr7/wsim4.py` instrumentation), and passes 39.4-41.5 cycles
    per page on the regressed configs. Per-core stamps of the link-bound output phases (writer end - last block start -
    one subblock, per busiest-link page; exabox 258161 a08u02, 257713 a07u08): gdn_out M=2048 41.2, lm_head M=1024
    41.5, qsa_merged M=1024 40.4, l70_ff1_p2k 42.0, tiny M=1024 44.2 (212 pages, the tail weighs). WR_LINK_CYC = 41.0
    [M]; the write phase = max(busiest door x 45.8, busiest link x 41.0) from the first packed subblock. The flit model
    vs measured: gdn_out M=2048 46.1 vs 46.3 k cycles (rule at 45.8: 51.2), lm_head 71.5 vs 72.2 (79.5), qsa 34.4 vs
    34.9 (39.1). A/B on the final code (exabox 258169, a09u08, the planner's pick vs the pre-ISR-7 pick, same tensors,
    P): faster ff1_70b_tp8 M=256 -8.3 %, gdn_out M=2048 -3.6 %, ff2_70b_tp8 M=1024 -3.1 %, k512 M=4096 -2.1 %, mlp_2560
    M=2048 -1.4 %; equal (within 0.1 %) bf16_hifi2 M=1024, lm_head M=1024, lmh_odd M=2048, gdn_inproj bf16 HiFi2 / HiFi4
    M=1024 (were +5.3 / +7.0 %); slower k512 M=256 +2.7 % (1D picked over the old 2D: the model clocks the short 2D
    program at 1.046 GHz on the GLX_DEFAULT die vs 1.185 measured here, the 1D at 1.195 vs 1.224: the 2D / 1D clock
    ratio 0.875 priced vs 0.968 measured, a TDP-activity mechanism of short 2D calls, open), tiny M=1024 +1.2 % (the
    old transposed plan runs 2.5 % higher clock, priced +1.0 %; its K loop measured 15 % shorter than priced, open),
    gdn_out M=1024 +0.7 %, qsa_merged M=1024 +0.6 % (inside the 1 % band).
  - **ISR-7d (round 6): the busiest link from its eject and pass-through pages (landed, C++ + _pyref, replaces ISR-7a's
    flat WR_LINK_CYC).** ISR-7a's 41 cycles per busiest-link page was the average of two kinds of page. On a link that
    ends at a door (the busiest one in every 2D output here: a door row's last westbound hop), a page that leaves into
    that door is held by it, WR_DOOR_CYC (45.8), and a page passing through takes its 33 flit cycles (WR_FLIT_CYC =
    2048 / 64 + 1, NOC-1); the pass-through pages queue behind the eject pages (a writer's next pages wait for its
    previous ones: tt-metal's barrier per subblock and the writer's single request queue): link = eject x 45.8 + pass x
    33 (`out_write_loads` keeps every link's (eject, pass) pages, `out_write_cycles`). Stamps of link-bound output phases
    (per-core, 258161 / 257713): gdn_out M=2048 640 + 420 pages, 43.2 k cycles priced vs 43.6 k measured; lm_head
    M=1024 1024 + 672, 69.1 vs 70.4 k; qsa_merged 480 + 315, 32.4 vs 32.1 k; l70_ff1_p2k 741 + 399, 47.1 vs 47.9 k
    (ISR-7a: 43.5 / 69.5 / 32.6 / 46.7). Tried and dropped: the in-place weight's flush-only writer (AMM_OUT_PERM_WB)
    priced as sharing the link over both VCs (max(eject x 45.8, all x 33)): it fits l70_ff2_p4k in place (one
    untransposed chunk, door-bound) but its picks measured slower on a09u08 (exabox 258269, vs the a9d14ea picks):
    q27_qkvg_p2k 284.22 vs 274.88 us (+3.4 %), q27_down_p4k 655.73 vs 649.69 (+0.9 %), l70_ff2_p4k 413.25 vs 410.95
    (+0.6 %). With one rule the only Galaxy CMP pick that moves from a9d14ea's is l70_ff2_p4k in place (two chunks,
    one transposed; measured +0.65 %, 258275 a08u02); its single chunk's busiest-link bound (920 eject + 230 pass, 49.7 k) is
    not reached:
    measured compute-paced (row drift, below).
  - **ff2's bf16-Dst saving (round 6 question 2): row drift (found, not priced).** The device's plan for l70_ff2_p4k
    (in place) is one untransposed chunk, 11 x 10, pcm 13, pcn 6, ibw 14, sub 1x3, out_perm 8 (round 5's two-chunk
    analysis was the offline prepared weight's plan). The model's last block is right on the slowest core (fp32 47.2 k
    vs 49.2 k cycles, bf16 38.4 k vs 40.7 k: the saving 8.8 k vs 8.5 k). The grid rows drift: the last block starts at
    326.4 us on row 9, 334.6-337.0 on rows 0-2, 343.6-346.4 on rows 3-5 and 346.0-348.0 on rows 6-8 (stamps 257781,
    bf16 Dst; the rows' in0 DRAM reads run at different rates), so the writes of the early rows run 22 us before the
    slowest row's last block: from the earliest first subblock to the last write 57.1 k cycles, compute-paced (the
    writes end 0.7 k after the slowest core's compute). The model has one timeline (the slowest row's) and starts every
    page's write at its last block, so the busiest link's bound (920 eject + 230 pass, 49.7 k) ends 6.5 us past the
    bf16 compute end and hides the saving. Pricing it needs per-row in0 timelines (the model carries the rows' drift
    only as the read concurrency rho): open, ISR-7e. Two other explanations are refuted by a door-bound probe at the
    75 W clock (exabox 258281, a08u02, 0.80 GHz, K 512 N 4096 M 2048, one 7 x 12 chunk, per-core stamps): (a) the
    in-place weight's flush-only writer serializes like the barrier writer (busiest link 912 eject + 228 pass: 48.1 k
    cycles measured vs 49.3 k priced; both-VC sharing would be 41.8 k); (b) the door takes ~44.5 AICLK cycles per page
    at 0.80 GHz (48.1 k - 228 x 33 over 912 pages), as at 1.35 GHz: it is NoC-side, not a DRAM-side 60.4 GB/s rate.
    The prepared weight's writer on the same chunk: 58.2 k measured vs 53.5 k priced (798 eject + 513 pass; -8 %).
  - **tiny M=1024 (round 6 question 1): no 15 % K-loop gap.** The round-5 note compared microseconds at different
    clocks. Per-block stamps (258161, a08u02, 0.92 GHz) against the model at the same clock, the old transposed plan:
    in1 ready every 3.44 k cycles measured vs 3.41 k priced (the in1 path: read 1.87 k + latency 0.28 k + multicast 1.03 k
    + loop 0.2 k), compute starts 4136 / 7623 / 11076 / 14458 vs 3936 / 7241 / 11009 / 14436, compute end 19.78 k vs
    18.99 k (-4 %: the last block's reload, 5.32 k vs 4.55 k, ISR-7b). The pick loss was the output phase: its busiest
    link (128 eject + 84 pass) at ISR-7a's 41 = 8.7 k vs 8.6 k with ISR-7d, which with the clock (measured 2.5 % higher
    than the untransposed plan, priced 1.1 %) makes ISR-7d pick the old transposed plan (29.6 vs 29.7 us priced; a marginal
    price difference). Measured, the ISR-7d pick vs a9d14ea's: 29.71 vs 30.24 us (a08u02, 258275), 27.03 vs 27.25
    (a09u08, 258269).
  - **QB2 timing of TDP-limited calls is phase-locked to the firmware limiter (round 7, measurement).** On QB2 at
    125 W the A/B and CMP times of power-bound calls repeat to 0.1 us across different configs (lm_head M=2048 500.4,
    mlp_27b 667.2 / 750.6, ple_key 166.8, q27_qkvg_p2k 250.2, q27_gateup 1000.7 us). The harness ran the configs asked
    for (per-core stamps: different K blocks / subblocks per config, exabox 261172). The values are rational fractions
    of the ~1.0008 ms limiter / DMC period (1, 3/4, 2/3, 1/2, 1/3, 1/4, 1/6 of it): the call period phase-locks to the
    firmware's 1 kHz TDP loop (memory: the 996.8 us lock). It is device-side and in time, not cycles: the same values
    at 0.82-1.03 GHz AICLK, the same with 10-, 40- and 200-call replays (261190, 261199), absent for calls that are not
    TDP-limited (l8_down_p1k 122-123 us at every replay length); and a call can land locked or not from one process to
    the next (lm_head M=2048 config "new": 500.4 us at 1.000 GHz in one process, 550-555 at 0.905-0.911 in three
    others). So a QB2 A/B or CMP row of a power-bound call measures the lock state as much as the config; such rows are
    compared within a lock band only, and pricing is not fitted to them.
  - **QB2 lock-band protocol (round 7, `fp_model/isr7/lockcmp/`: lockcmp.sh + lockband.py).** For a power-bound QB2
    row: N (6) fresh processes per side (CMP: amm, tt lib_fix, b87056f) or per config (moved-pick runs), interleaved
    ABAB across processes; every run's per-call time and stamped clock recorded; lockband.py classifies each run as a
    lock band (p/q x 1000.8 us, q <= 12, within 0.08 %) or unlocked, and compares medians per band and over the unlocked
    runs. No device setting is changed. The release pass uses it for every QB2 row whose calls are TDP-limited.
  - **k512 M=4096 on QB2 (round 7, qb2-120-p01t06).** Not a parity bug: on the die C++ and _pyref pick the same plan
    at 133.02 us (two chunks 58 / 70 rows, pcm 6 / 7, pcn 16, sub 1x4, 80 cores; exabox 261206, the die's geometry
    phys x 1-5 / 10-15, anchor 5). Each chunk as its own program (exabox 261239, P): the pick 61.5 + 71.0 us priced
    61.7 + 71.3; the round-5 config 49.1 + 78.4 priced 51.9 + 83.8 (+6 %); pre-ISR-7 61.9 + 70.6 priced 63.5 + 72.4.
    Both calls together: pick 134.1-135.3, round-5 config 130.3. The round-5 config's over-price is in its output phase:
    its 80-row chunk is link-bound, and the cores' single K block starts over a 7.5 k-cycle window (the earliest first
    subblock at 15.2 k cycles, the median compute start 19.2 k, the slowest 23.3 k; stamps 261172), so its writes
    start earlier than the model's single (slowest-core) timeline places them: priced out_tail 20 k cycles past the
    compute end vs 12.7 k measured. The pick's chunks are priced right in time with offsetting errors (model clock
    1.11 vs 1.17-1.21 GHz measured, its compute cycles over by ~13 %). Same family as ISR-7e (the cores' / rows'
    start skew in the 2D K loop); not priced.
  - **gdn_inproj bf16 HiFi2 M=2048 on QB2 (round 7, qb2-120-p01t06, exabox 261339).** The pick (one transposed chunk, pcm 6
    pcn 13 ibw 10, the round-5 config; C++ = _pyref on the die, 297.58 us) vs the pre-ISR-7 pick (untransposed pcm 8
    pcn 12): three fresh processes each, unlocked, 308.8-310.7 vs 308.1-310.0 us: a tie in this session (the lock-band
    session's +2.7 % was 321.9 vs 313.5). The model prefers the pick by 2.5 %. Per-phase stamps vs the model (cycles at
    each model's clock): the pick is priced right (fill 20.6 vs 21.7 k, block 26.1 vs 25.3 k, out_tail 29.8 vs ~30 k);
    the pre-ISR-7 pick is priced high in its fill (17.0 vs 14.4 k) and its output tail (10.3 k past the compute end vs
    3.9-4.8 k: its writes are pacing-bound, 49.7 k from the median first subblock against the link rule's 1.9 + 54.0 k
    for 826 eject + 490 pass pages). Not start skew (its last blocks start within 1.5 k). The QB2 door probe (exabox
    261352, 1.19-1.25 GHz, the same chunk as 258281's) fits the rule for the prepared (barrier) writer (54.0-55.2 vs 54.2
    k) but not for the in-place one (60.5 vs 49.3 k), which matched at 0.80 GHz on Galaxy (48.1 k): a clock-dependent
    part of the eject time is not in WR_DOOR_CYC. Open; not priced.
  - **Single-K-block start skew is the same row asymmetry (round 7).** k512 M=4096's round-5 80-row chunk, compute start
    per core (exabox 261172): by grid row 16.1-17.1 k cycles (rows 0-2 = physical 2-4), 19.1-19.4 k (3-4), 20.7-21.1 k
    (5-7), 23.0 k (8), 13.8 k (9 = physical 11, a partial row); within a row the columns differ by < 0.5 k. So the skew
    is the in0 rows' read rates (ISR-7e's pattern, now at block 0 with every row reading at once), not the in1 columns
    or the multicast order; the lab probe of the same readers (258371) gives equal rows: not priceable from first
    principles yet.
  - **test_lm_identical pins the 1D config (round 7, test only).** On QB2 (11 x 10) the planner prices ACT_FAST 3 and 4
    differently and picks another 1D config for each (case 1d, M 128 K 2560 N 2048: ibw 10 vs 8; 64 cores, corner, amm
    in0): another K blocking, another fp32 summation order, so 106 (gelu) / 93 (gelu_tanh) bf16 outputs differ. It
    predates ISR-7 (the merged head 9fe39364c6a fails the same way on qb2-120-p01t06, exabox 261172) and accuracy is
    identical: vs the fp64 golden PCC 0.999998 and max abs error 0.0617 for both forms and both activations. The test
    checks the schedule, so the second run now takes the first run's 1D config (AMM_1D_IBW / _IN0 / _CORNER / _PLACE /
    _SUB via _debug.switches): QB2 241 / 241 passed (exabox 261199).
  - **Validation (round 6 final code 009fabbabc0, ISR-7d).** Parity: cost 25662 / 0, og 3438, call path 540 / 350 / 24
    on both grids GREEN; AMM_PARITY_DST16: cost 25660 / 0, og 3438, call path both grids GREEN, and the Galaxy grid with the d16 contour points GREEN; kargs 7 / 7 (6875 s). Galaxy (exabox 258275, a08u02, 75 W): 989
    passed / 5 skipped, ccl 49 / 49, trace 54 / 54 equal (glxmesh not rerun: fused collectives price without out_px,
    unchanged). Galaxy 75 W CMP (same job): every case below tt (l70_wo_p1k 0.942 with the default fp32 Dst on this
    die), vs b87056f all <= 1.005 (l70_ff2_p4k 1.005, l8_qkv_p1k 1.003, g31_up_p1k 1.002).
  - **Validation (final code a9d14eab016: ISR-7a + the GLX d16 record).** Parity: cost 25662 / 0, og 3438, call path
    540 / 350 / 24 on the QB2 and Galaxy grids GREEN; with every weight's Dst bf16 (AMM_PARITY_DST16): cost 25660 / 0,
    og 3438, call path both grids GREEN, and the Galaxy grid with the GLX "fid|d16" contour points GREEN; kargs 7 / 7.
    Galaxy (exabox 258169, a09u08, 75 W, one process per file): 989 passed / 5 skipped (automatmul 164, 1d 82, act 127,
    act_fast 241, epi 118, guard 22, l1room 11, l1s 81, mlp 17, raw 126 incl. `test_raw_bf16_dst`), ccl 49 / 49, trace
    C++ vs Python 54 / 54 equal (median 1.0003), glxmesh one process per case 142 / 142 (3b763fb on a08u20: the same
    counts). Galaxy 75 W prefill CMP (258169, ABBA): every case below tt except l70_wo_p1k with the default fp32 Dst
    (1.037 on this die, tt's bf16-Dst plan at 0.925 GHz vs 0.823; 0.936 with the model's config); vs b87056f all <= 1.006
    except q27_o_p512 1.029 (die contour spread, ISR-7c; 0.946 on a08u02, the GLX_DEFAULT die, 258194). QB2 (suite, prefill CMP, moved-pick A/B, contour): not run (no
    free bh_qb2 node; queued as exabox 257756).

### 2.26 The die's true physical columns: probed, priced and placed on (HRV, 2026-12-07)

- **Why (release-blocking).** The INT release validation on exabox qb2-120-p01t06 die 0 measured il_q27_inproj_m32 at
  1.077 of tt-metal and il_q27_inproj_m128 at 1.02 (in-process ABBA, 16 rounds, CI +-0.0005), on the same picks and the
  same tt-metal program that gave 0.963 / 0.999 on p06t01. The INT and NAT-4 trees timed identically on that die (not a
  merge regression). The die's harvest is not what the planner assumed: its physical columns came from the east DRAM
  anchor (phys_columns: anchor 6 = missing {7, 14, 16}, 7 = {14, 15, 16}, else a west / east split), and the translated
  coordinates hide the harvest.
- **Per-die data** (tt-smi ENABLED_TENSIX_COL, UMD bit order (1, 16, 2, 15, 3, 14, 4, 13, 5, 12, 6, 11, 7, 10); geo.py:
  tt-metal's DRAM anchors; exabox job 262673):

  | die | mask | harvested | logical x 0-10 -> physical column | anchor | anchor rule |
  |---|---|---|---|---|---|
  | p01t06 d0 | 0x3FEE | 1, 3 | 2, 4, 5, 6, 7, 10-15 | 5 | 1-5, 10-15: wrong for x 0-4 |
  | p01t06 d1 | 0x3FF5 | 15, 16 | 1-7, 10-13 | 7 | right |
  | p01t06 d2 | 0x3DDF | 12, 14 | 1-7, 10, 11, 13, 15 | 7 | 1-7, 10-13: wrong for x 9, 10 |
  | p01t06 d3 | 0x35FF | 11, 12 | 1-7, 10, 13, 14, 15 | 7 | 1-7, 10-13: wrong for x 8-10 |
  | p04t04 d0 | 0x3FCF | 3, 14 | 1, 2, 4-7, 10-13, 15 | 6 | missing {7, 14, 16}: wrong |

- **Decision.** probe_geometry records each logical column's physical NoC0 column (WeightLayout::phys_x) from tt-metal's
  public, harvest-aware `experimental::Device::get_worker_noc_hop_distance` on the mesh's first device: NoC0 runs east on
  the 17-column torus, so the hops (0, 0) -> (x, 0) are phys(x) - phys(0); the Tensix column set {1-7, 10-16} and
  ascending order fix phys(0) (tt-metal's east anchor breaks a tie). cost::Geometry (C++) and _cost_bands.Geometry
  (_pyref) take it whenever present (the anchor follows from it: its west column count), so BANDS / GATHER / 1D / 2D
  pricing and the 1D builder's placement use the die's real columns; the sub-device view carries its rectangle's
  columns; the field is in the content hash. The anchor rule stays for weights without the field (offline records,
  the parity sets without a die) and for a live device whose probe cannot decide: the op then warns (log_warning
  "automatmul: ... inferred from the DRAM anchor"). (The soc descriptor's translated -> NOC0 map is the direct source,
  but it is tt-metal-internal (MetalContext): ttnn ops include no internal headers.)
- **Rows.** Blackhole p300c harvests whole Tensix columns only (rows 2-11 are never moved: translated row = physical
  row, §1.9), so the columns are the whole correction.
- **Galaxy (ISR-7, bh-glx-110-a09u20, jobs 263061 / 263179, fp_model/isr7/out/int_glx/).**
  - **Harvest:** every one of the 32 chips has exactly one harvested Tensix column (13 enabled). The 12-column grid
    leaves out the easternmost enabled column. HARVESTING_STATE is 0 and there are 10 translated rows on every chip,
    so the harvest is by column only.
  - **Probe vs tt-smi:** on the 5 chips opened (0, 1, 8, 16, 31), the probed phys_x equals the tt-smi decode.
  - **The old inference:** the anchor inference was wrong on all 5. It is right only when the harvested column is 7,
    15 or 16, which is 6 of the 32 chips.
- **Parity.** fp_model/hrv/parity (INT's harness + AMM_PARITY_DIE=<DIE_TENSIX_MASK key>: every record carries phys_x,
  tt-metal's anchor following from it, on both sides); the base / d16 / Galaxy sets unchanged (no phys_x: inferred on
  both sides).
- **Pick diff, INT -> hrv** (fp_model/hrv/hrv_pickdiff.sh, pickdiff3.py; the parity set's 1434 signatures under each
  die's true columns. INT infers from the anchor and hrv uses the columns. Plus NAT-4's 70 C++-only cells):

  | die | parity set: picks moved | prices moved | NAT cells moved |
  |---|---|---|---|
  | p01t06 d0 | 7 | 86 | 0 |
  | p01t06 d1 | 0 | 0 | 0 |
  | p01t06 d2 | 9 | 71 | 0 |
  | p01t06 d3 | 9 | 84 | 0 |
  | p04t04 d0 | 2 | 45 | 0 |

  - **d1** gives the same answers because the anchor rule is right on that die.
  - **Every move is a re-rank by the geometry.** On the true columns a candidate's reader-to-bank NoC0 hops change. The
    moves are BANDS k1 / k2 / act variant, 1D ibw / pcn / place, MLP placement, and qsa_kv gather -> native 2D.
  - **Gaps are small where checkable.** Where both picks appear in the candidate lists, the two are within 1.0 % on
    either side's die model. Example: tiny / mtp_fc M <= 32, where BANDS k1's price falls 0.012-0.024 us on d0 and k2's
    does not; tiny M=128 on d2 / d3 is 9.04 vs 9.13.
- **Die 0's 7 moves measured** (exabox job F 263058, qb2-120-p01t06 d0; sigrun.py, fresh processes hrv a / INT a / tt a
  / tt b / INT b / hrv b, best of the two passes, us):

  | signature | INT | hrv | hrv / INT | tt-metal best | hrv / tt |
  |---|---|---|---|---|---|
  | lm_head M=128 L1 1D: ibw8 -> ibw5 | 52.09 | 50.48 | 0.969 | 63.81 | 0.791 |
  | mlp_bf4 M=1 fused MLP | 52.68 | 52.17 | 0.990 | - | - |
  | mtp_fc M=1 bf4-in BANDS: k2 -> k1 | 6.547 | 6.551 | 1.001 | 12.44 | 0.526 |
  | mtp_fc M=32 | 6.546 | 6.551 | 1.001 | 12.46 | 0.526 |
  | qsa_kv M=128 L1-sharded: gather -> native 2D | 12.91 | 10.52 | 0.815 | 16.57 | 0.635 |
  | tiny M=1 odt bf4: k2 -> k1 compact | 5.627 | 5.459 | 0.970 | 7.72 | 0.707 |
  | tiny M=32 | 5.617 | 5.459 | 0.972 | 7.69 | 0.710 |

  - Every move is at or below INT within the 1 % band and below tt-metal. The MLP move is hrv vs INT only, because
    tt-metal has no fused MLP.
- **Full suite on hrv** (job E 262851, p01t06 d0, hrv 3d2e1ea288e): green, including int_combos 18 / 18 and ccl 49 /
  49 with one case per process. The probe equals the tt-smi decode on all 4 dies (no fallback). CMP (73 cells)
  matches INT's job A on every cell within 0.3 %.

### 2.27 The period's floor is the dispatch with binaries (FLR, 2026-12-08)

- **Decision.** A 1D or 2D program's price is `max(period, disp_bin)`. `disp_bin` is the program's launch as dispatch_d
  writes it with its binaries (`_cost2d.dispatch_cyc(n_cfg, n_kg, True)`, §1.10 / §2.18 TRC). It was `disp`, the same
  launch with the binaries resident. The ranking stays P, the model-like context of §0.1 item 8, not P + E / 10. BANDS
  is unchanged: its one-rectangle `disp_bin` (3.07 k cycles, 2.3 us at 1.35 GHz) is below every BANDS price.
- **Mechanism.** A model's trace holds more programs per layer than the 69 KB kernel-config ring holds binaries
  (SimpleTraceAllocator re-sends a program's binaries whenever its region was evicted), so in a model every call's
  dispatch carries its binaries. dispatch_d writes one program at a time while the previous one runs. Next to
  programs of its own length, a call cannot start before its own dispatch with binaries is written. TRC's c1 contexts
  (§2.18) had P 18-60 us, above every `disp_bin`, so "a call costs P" held there. A 1D program with many kernel-group
  rectangles and a short P breaks it: rows placement has 8-9 rectangles, and its `disp_bin` is 19.6 k cycles = 14.5 us
  at 1.35 GHz.
- **Measured (job F 263058, qb2-120-p01t06 die 0, hrv 3d2e1ea288e, `fp_model/nat/r4/hrvq/scripts/trc_tra.py`).**
  - **Case and method:** tra_m32 (32 x 2048 x 2048 bf8 HiFi2, activation [K, M], transpose_a) on a prepare_weight
    strip weight, with 1D placement forced through AMM_1D_PLACE. Each A was measured alone (10 / 40-call split) and by
    its marginal cost among 6 tt-metal programs with distinct binaries, ABBA, fresh processes.
  - **Contexts:** ttev (32 x 2048 x 256j, long neighbours: cycle 187 us) and short (32 x 256 x 256j, dispatch-bound:
    cycle 41.9 us).

  | A | alone: P / E | sustained, 10 calls | ttev marginal | short marginal |
  |---|---|---|---|---|
  | near, pcn2 ibw8, 4 rectangles | 12.72 / 7.55 | 13.47 | 12.69-12.72 | 5.36 |
  | rows, pcn2 ibw16, 9 rectangles | 13.07 / 14.94 | 14.56 | 13.28-13.30 | 31.1 |
  | tt 1d_in0 g11x4 ibw8 pcn2 | 13.71-13.85 / 8.4-9.8 | 14.69 | 13.66-13.86 | 7.43-7.49 |

  - **Long neighbours:** every A costs about its P; rows pays +0.2 us.
  - **Dispatch-bound neighbours:**
    - rows costs 31 us per call. That is about its `disp_bin` (14.5) plus its own run (13). The arithmetic suggests
      the next op's dispatch did not overlap rows' run; this was not profiled.
    - near costs 5.4 us: it runs under the other ops' dispatch.
  - The floor ranks the pair as both contexts and the 10-call protocol do (near < rows < tt). It under-states rows in
    the dispatch-bound context (14.5 vs 31), a neighbour-dependent cost no per-program price carries; §4 FLR-1.
  - TRC's E is right for these programs: rows 21.0 k cycles priced (15.6 us) vs 14.9-15.2 measured on QB2 and on
    Galaxy (ISR-7 261815); near 11.1 k (8.2 us) vs 7.5.
- **What moved.** Nothing in the parity set: 1434 signatures, on the QB2 grid and on the Galaxy grid (75 W, WLAT),
  same picks and same prices. Nothing in NAT-4's 70 C++-only cells on p01t06 die 0 or the Galaxy grid. The one move is
  tra_m32 on a prepare_weight strip weight on the Galaxy grid (12 wide): rows pcn2 ibw16 (13.16 + floor 14.6) -> near
  pcn1 ibw16 (13.30). The QB2 dies already picked near pcn2 ibw8 (12.97-13.00).
  - **Galaxy, ISR-7 261815 (a09u20):** rows measured P 13.03, E 15.1-15.2, 10-call 14.55, which is 1.031 vs tt's
    1d_in0 g12x3 at 14.10-14.17. near's prediction is 13.30 + E / 10 (0.75-0.82): a tie with tt, to be measured in the
    hrv Galaxy pass. The il read-model fix may open a better strips candidate.
- **Parity.** _pyref `_mode1d.estimate` / `lower_bound` and `_cost2d.estimate` (both run() returns) match C++
  `cost1d::estimate` / `lower_bound` and `cost2d::estimate`. The parity runs are fp_model/hrv/parity with the base, d16
  and Galaxy sets.

### 2.31 The replay boundary E: what it is, whether a call pays it, and tra_m32 (DSP, 2026-12-09)

- **Question.** tra_m32's new pick (p2 ibw 16 on bh-glx-110-a09u14 chip 0) measured the same in-replay period P as the
  old pick (p2 ibw 8) but a larger replay boundary E (12.8 vs 7.4 us), so it lost 4.3 % in the 10-call contract (§2.30).
  Is E a dispatch cost that grows with ibw, and does a model's trace pay it per call?
- **Decision: no price change.** E is the boundary TRC priced (§2.18 TRC, `replay_cyc`). It does not grow with ibw, and
  a call never pays it. It stays reported as `replay10`, not priced. The ibw-dependent cost found here is a per-call
  neighbour term (below): measured, mechanism not isolated, so not priced (no fitted terms). No pick moves; no code
  changes, so parity is untouched.
- **Data.** `fp_model/dsp/` (`scripts/dsp_probe.py`, `dsp_glx.sh`, `dsp.sbatch`; analysis `dsp_an.py`, `dsp_prof_tl.py`,
  `dsp_prof_risc.py`, `dsp_prof_blk.py`; results `results/out_<job>/`). Exabox bh_110a_sc16, all chips 75 W cap
  (TDP_LIMIT_MAX 0x4b), fw 19.17.1, stamped AICLK 1.330-1.349 GHz (none throttled). Tree: the ntp staged tree
  141887b5ecf (code = this branch's base d40906ccdb6).
  - **Jobs:** 267107, 267138 and 267160 on a08u02 chip 0 (columns 1-7, 11-16); 267179 on a09u08 chips 0 (columns 1-7,
    10, 12-16) and 10. Chip 10 has a09u14 chip 0's harvest (columns 1, 3-7, 10-15, checked by the weight's `phys_x`),
    and the planner gives it the same picks (new p2 ibw 16, old p2 ibw 8).
  - **Resets:** every job reset at start, at end and in its exit trap, all rc 0.
  - **Method.** tra_m32 as cmp4's case (in-place DRAM-interleaved weight, transpose_a), one configuration per process,
    passes a / b in reverse order:
    - R-call traces for R = 1, 2, 4, 10, 20 and 40, fitted to T(R) = E + R P;
    - three contexts, each with A's marginal period P_AX - P_X: [A, X] x L for X = ttnn.add (dispatch-bound), a tt-metal
      matmul of A's length (ttbig), and six tt-metal matmuls whose binaries evict A's every call (ev, TRC's model-like
      context);
    - device-profiler runs (kernel zones only, never NoC tracing) of [A] x 2 / 10 / 40, [add, A x 10], [A, add] x 10 and
      [A, ev] x 10, on the global timeline. The go multicast is a common event on every core, so per call the span is
      the last core's end and the launch is that end -> the next go.
- **E, measured (profiler, cycles).** E = (boundary launch - in-replay launch) + (first call's span - steady span) +
  (the launch after the first call - in-replay launch).
  - **The boundary launch:**
    - automatmul 1D (blind, 4 kernel-group rectangles): 11.6-12.7 k against 1.3-1.7 k in-replay, an excess of
      10.1-11.3 k. `replay_cyc` prices 11.08 k (n_cfg 5, n_kg 4) for p1 and p2 on both harvests.
    - tt-metal 1d_in0 g12x3: 15.6-16.0 k.
    - ibw 8 and ibw 16 give the same launch to +-0.2 k on every chip.
  - **The launch after the first call:** 0.7-0.9 k, about 0.6 k shorter than in-replay.
  - **The first call's span:** -0.6 to +1.5 k against the steady span, varying by chip and configuration:
    - a08u02 c0: p2 ibw 16 +1.3 to +1.5 k, p2 ibw 8 +0.2 to +0.6 k, p1 ibw 8 0, tt +1.2 to +1.5 k;
    - a09u08 c10: p2 ibw 16 -0.6 k, p2 ibw 8 +0.3 k.
    - On a08u02 the lag builds in the second and third weight blocks (compute's in1 wait). It is the same with trace
      lengths 2 / 10 / 40, and with an add first in the replay ([add, A x 10]: A's first call lags +1.4 k). So it belongs
      to the program's first launch in a replay, not to idle time or the trace fetch.
  - **Host split, a09u08 c10 (a09u14 c0's harvest):** p2 ibw 16 E 7.9-8.9 us (fit 8.1-8.2), p2 ibw 8 7.6. The 12.8 us
    of a09u14 does not reproduce on the same harvest. a09u14 itself was held by another user's 6 h job.
  - **E's precision:** the 10/40 split has a process-to-process spread of up to +-1.3 us for these configurations (a
    10-call replay differs by 0.7-1.9 us between processes while the 40-call replay is stable). 10-call ratios inside
    ~1 % carry that noise.
- **Per call or per replay (the model's question).**
  - **The boundary is per replay.** After a different program (add, ttbig, the six ev programs), A's launch gap is
    1.0-1.7 k cycles, the in-replay value, never the boundary's 10-12 k.
  - **Marginal cost among the six ev programs** (us; a model's trace re-sends binaries every call, §2.27 FLR):

    | chip | config | 10-call | P | ev marginal | ev - P |
    |---|---|---|---|---|---|
    | a08u02 c0 | p2 ibw 8 | 15.14 | 14.40 | 14.42 | +0.02 |
    | a08u02 c0 | p2 ibw 16 | 16.00 | 15.14 | 15.54 | +0.40 |
    | a08u02 c0 | p1 ibw 8 (pick) | 14.61 | 13.95 | 13.64 | -0.31 |
    | a08u02 c0 | tt g12x3 ibw 8 | 16.61 | 15.62 | 15.37 | -0.24 |
    | a09u08 c0 | p2 ibw 8 (old) | 15.14 | 14.36 | 14.19 | -0.17 |
    | a09u08 c0 | p2 ibw 16 | 15.97 | 15.20 | 15.38 | +0.18 |
    | a09u08 c0 | p1 ibw 8 (pick) | 14.45 | 13.65 | 13.55 | -0.10 |
    | a09u08 c10 | p2 ibw 8 (old) | 13.42 | 12.65 | 12.79 | +0.14 |
    | a09u08 c10 | p2 ibw 16 (pick) | 13.69 | 12.80 | 13.62 | +0.82 |
    | a09u08 c10 | tt g12x3 ibw 8 | 14.33 | 13.30 | 13.35 | +0.05 |

  - **What a call pays:** P plus a neighbour term, never E / 10.
    - The term is +0.2 to +0.86 us for p2 ibw 16 and -0.3 to +0.25 us for ibw 8 and for tt.
    - In the ttbig context: p2 ibw 16 +0.36 on c10, ibw 8 +0.04.
    - Profiled (a08u02 c0, p2 ibw 16 among ev): A's first weight block lands about 1.1 k cycles later than back to back,
      and the launch gap is 0.6 k shorter.
  - **What it is not:** the 69 KB ring's binaries. A's own dispatch is written before its go, and its launch gap is
    normal.
  - **Not priced:** the mechanism behind the late first block (the previous program's DRAM tail, the next program's
    binaries going out during A, or the state A leaves for itself) is not isolated (DSP-1).
- **tra_m32 against the bar** (10-call us; P in brackets; tt = tt-metal 1d_in0 g12x3 ibw 8 pcn 2, NTP's tt winner;
  a08u02 also had g12x6 pcn 1 at 16.05):

  | chip | pick | pick | old (p2 ibw 8) | tt | pick / old | pick / tt |
  |---|---|---|---|---|---|---|
  | a08u02 c0 | p1 ibw 8 | 14.60-14.62 (13.95-13.98) | 15.13-15.16 (14.39-14.40) | 16.60 (15.57) | 0.965 | 0.880 |
  | a09u08 c0 | p1 ibw 8 | 14.45 (13.65) | 15.14 (14.36) | 16.58 (15.57) | 0.954 | 0.871 |
  | a09u08 c10 | p2 ibw 16 | 13.69 (12.80) | 13.42 (12.65) | 14.33 (13.30) | **1.021** | 0.955 |

  - **Where it fails:** on a09u14's harvest the pick fails "not slower than the old pick", in every context: 10-call
    +2.1 % (a09u14 +4.3 %), P +1.2 %, ev +6.5 %. The cause is the in-replay and neighbour cost of p2 ibw 16, not E.
    That is the il price's ibw 16 preference (§2.30, §4 NTP-1), outside dispatch pricing.
  - **Where it passes:** on the two other harvests the pick beats both the old pick and tt.
- **The CMP methodology** (sustained 10 same calls; not changed here).
  - E is not per call, so 10 same calls do not under-weight it. They over-weight it: E / 10 = 0.74-0.89 us per call
    (automatmul) and 1.0 us (tt), where a model pays about E / 500.
  - They also miss the per-call neighbour term above, which ranks p2 ibw 16 behind ibw 8 by 0.7 us on c10 while P ranks
    them 0.15 us apart.
  - Suggestion for MAIN, with TRC-4: report P and an ev-style marginal (A among six programs that evict its binaries)
    beside the 10-call number. Judge a close pair (inside ~1 %) by the ev marginal, which is the model-like cost and
    removes the E noise.
- **DSP-1 (open): A's first weight block is late after a foreign program, up to +1.5 k cycles, more at ibw 16.** It is
  per call in a model's trace (ev) and in the first launch of a replay. The next probe: the same contexts with A's
  binaries kept resident (X with no new binaries during A), and with X writing nothing to DRAM, to split "the next
  program's binaries during A's first block" from "the previous program's DRAM write tail".
  IBW (§2.33): not the launch spread's mechanism as far as measured; the new tra pick (ibw 8) does not pay it (ev - P
  +0.03 us on a09u20 chip 1 vs +0.75 at ibw 16).

### 2.33 The il read's block turnover: the readers' launch spread keeps every door working (IBW, 2026-12-09)

- **Question.** On a09u14's harvest the il price (§2.30) picks tra_m32's 1D pcn 2 ibw 16 over pcn 2 ibw 8 (priced 13.16
  vs 15.04 us) where the hardware measures the opposite (P 12.80 vs 12.65, ev +6.5 %, §2.31); the price lands an
  ibw-16 block every 2.35 us where the QB2 d0 replay takes ~3.1 us. Why, and what to price.
- **Decision.** Price the readers' launch spread in the il read: C++ `cost1d.cpp` (`il_groups`, `il_coupled`,
  `simulate_il`) and _pyref `_mode1d.py` (`_il_groups`, `il_coupled`, `_simulate_il`), `IL_SKEW` 740 cycles, `IL_NPH`
  4. The binding doors' rate below the fluid bound stays unpriced (NTP-1). tra_m32 on a09u14's harvest now picks pcn 2
  ibw 8 and passes the bar; one moved il_q27 pick does not (below, §4 IBW-1).
- **Data.** `fp_model/ibw/` (`scripts/`, `analysis/`, `results/out_<job>/`). Exabox bh_110a_sc16, 75 W cap
  (TDP_LIMIT_MAX 0x4b), NTP's staged tree 141887b5ecf (this branch's base code); untraced timing unless stated.
  - **267265** (bh-glx-110-a09u20; chip 1 = a09u14 chip 0's harvest, columns 1, 3-7, 10-15; chip 0 = columns 1-3, 5-7,
    10-15). Resets at start, end and in the exit trap rc 0; container removed.
    - Read replays (`il_probe.cpp` + a K-stride option, `il_lab.py`, `mk_ibw.py`): tra's blind layouts at pcn 2 ibw
      4 / 8 / 16 / 32 and pcn 1 ibw 8 / 16 / 32, free (mode 1), W 2 (mode 3) and the op's coupling (mode 5: compute
      spin = the price's block compute, in0 read from DRAM and multicast, ns0 2); variants: every block spanning all of
      K (kstride), 3 in1 slots, one bank pair's 8 readers alone. Per reader and block: start, issue end, barrier end.
      No NoC-event tracing.
    - The op, time mode (`dsp_probe.py`: R-call traces, P, 10-call, ev) for pcn 2 ibw 8 / 16 / 32, pcn 1 ibw 8 / 16 /
      32, both in0 senders, tt g12x3 ibw 8 pcn 2; two passes in opposite orders.
    - The op under the device profiler with HRV job G's reader zones (I1_RSV around the slot reservation, I1_BAR
      around the read barrier) and the compute zones, [A] x 10.
  - **267435** (bh-glx-110-a09u08; chip 10 = a09u14's harvest, chip 0 = columns 1-7, 10, 12-15): the validation below.
    Resets at start, end and in the exit trap rc 0; container removed.
- **Measured.**
  - **The read ends at nearly the same time at ibw 8, 16 and 32** (chip 1, the slowest reader's last landing, k cycles;
    free / W 2 / op coupling): pcn 2 ibw 4 18.7 / 18.9 / 25.4, ibw 8 15.8 / 15.6 / 15.7, ibw 16 15.0 / 15.0 / 14.7,
    ibw 32 14.7 / 14.7 / 14.8; pcn 1 ibw 8-32 17.5-19.1. Chip 0 within 2.5 %. The price's own read (the same fluid, no
    gate): ibw 8 16.5, ibw 16 13.5, ibw 32 13.3.
  - **In the op the reader never waits for a slot** (I1_RSV ~50 cycles every block, ibw 8 and 16) and its last block
    lands at 15.46 k (ibw 8) and 15.50 k (ibw 16) cycles from the first kernel start; ibw 16 then computes a longer last
    block (in1 landed -> pack end 1.21 k vs 0.68 k). P (us, chip 1 / chip 0): pcn 2 ibw 8 12.63 / 12.66, ibw 16 12.80 /
    12.82, ibw 32 14.28 / 14.33; pcn 1 ibw 8 13.74 / 13.75 (tt and amm in0 alike), ibw 16 14.73 / 14.72, ibw 32 15.72 /
    15.75; tt g12x3 ibw 8 pcn 2 13.30 / 13.32.
  - **Not the mechanism:** the block's address span (every block spanning all of K: ibw 16 unchanged, ibw 8 +4 %); the
    slot depth (3 in1 slots: within 1.5 % at ibw 8 and 16); a barrier cost growing with requests in flight (the issue
    is 45-50 cycles a request at every depth and the barrier waits for the door); the window between the in0 multicast
    and the weight read (the op-coupling replay ends with the free one).
  - **The launch spread** [M]: the probe's first stamp per reader (no profiler) spreads over 725-742 cycles in every
    run, for 32 and 64 readers alike, in an order fixed by the core's physical column (row 3, cycles, median of five
    dies, +-10: x 10 0, 11 123, 7 158, 6 170, 13 234, 12 247, 5 310, 15 354, 14 364, 4 459, 3 465, 2 631, 1 639; rows
    4-7 +70 to +99, row 2 +9), the same on Galaxy chips 0 / 1 (267265) and QB2 p01t06 d0 / d1 / d2 (NTP 267045). The
    profiled op spreads its kernel starts over 1.1-1.2 k.
- **Mechanism.** A door serves one request at a time, in arrival order, and each reader restarts on its own landing. The
  readers of a door start up to 740 cycles apart, so they end their blocks at different times and each one's turnover
  (its last response's half round trip + ISS0 + the first issue + the request's half round trip: 585 cycles) is covered
  by the others' queued requests: the door works through every block boundary, and the read costs the binding door's
  bytes at its rate whatever the depth. The price's fluid shares a door column between row groups in proportion; with
  every group starting at t 0, every group ends each block at one instant and every door idles for the turnover once a
  block (~570 cycles x 8 blocks at ibw 8, x 4 at ibw 16). That charge, not the read rate, made ibw 8 look 1.9 us
  slower than ibw 16. A request-level reference (`analysis/des.py`: per-reader issue, doors in arrival order, the
  measured starts) reproduces the flat read.
- **The price.** Every row group is split into IL_NPH launch-phase classes (consecutive, so a stream's groups stay
  adjacent for the merge rule) starting at IL_SKEW p / (IL_NPH - 1), each with 1 / IL_NPH of the group's requests
  (exact scaling); the in0 sender's core is the middle class (starts at 493); block 0's credits come as the receivers
  launch, the last IL_SKEW after the first: ready_0 = max(cred, IL_SKEW + one receiver's credit). IL_SKEW is the
  measured spread (start stamps, not fitted to a landing). IL_NPH 4: consecutive classes 247 cycles apart, under the
  585-cycle turnover; 4 -> 8 moves tra's prices by <= 0.05 us (0.4 %), 2 does not resolve it (ibw 8 / 16 swap). The
  lower bound is unchanged. The il read's fluid now has 4x the groups: il_head_m32's plan takes about 4x as long.
- **Held-out error** (every landing and P is held out; IL_SKEW comes from the start stamps).
  - The read alone vs the free replays (slowest reader's last landing): chip 1 pcn 2 ibw 8 / 16 / 32 old +4.9 / -10.4
    / -9.8 %, new -15.2 / -9.1 / -9.0 %; chip 0 old +6.1 / -8.4 / -8.5 %, new -14.3 / -7.1 / -7.7 %. The depth trend is
    the hardware's (the ibw 8 - ibw 16 error gap: old +15 points, new -6); the level stays ~9 % fast (the base rate,
    below). pcn 1 unchanged (-11 to -14 %); QB2 d0-d2 tra: median -9 to -10 % (old -5 to -9 %); il_q27's 65-reader
    QB2 d0 layouts at ibw 5 / 8 / 16 -3.2 / -4.7 / -3.8 % (old -4.9 / -5.5 / -3.4 %). pcn 2 ibw 4 -16 % (old -7 %):
    §4 IBW-1.
  - The op, chip 1, priced t vs P (us; t carries the period overhead, ~0.3-0.5 us above P where the span is right):

    | config | P | old t | new t |
    |---|---|---|---|
    | pcn 2 ibw 8 tt | 12.63 | 15.04 | 13.05 |
    | pcn 2 ibw 16 tt | 12.80 | 13.16 | 13.30 |
    | pcn 2 ibw 32 tt | 14.28 | 13.76 | 13.83 |
    | pcn 1 ibw 8 amm | 13.74 | 14.16 | 14.12 |
    | pcn 1 ibw 8 tt | 13.74 | 14.95 | 15.12 |
    | pcn 1 ibw 16 tt | 14.73 | 14.41 | 14.41 |
    | pcn 1 ibw 32 tt | 15.72 | 14.73 | 14.73 |

    The measured best is now the price's best (the old price ranked it last of the seven).
- **Not priced: the binding doors' rate (NTP-1).** The read's level is ~9 % fast because the row-11 doors (0 at
  (0, 11), 4 at (9, 11)) stream below the fluid bound R: chip 1's pcn 2 replays land the slowest bank's blocks at
  34.5-38.6 B/clk (a fit over ibw 8 / 16: 38.05 B/clk + 100-200 exposed cycles a block) where R = 43.96. That is the
  ibw-16 block the brief asked about (2.35 us priced, ~2.7 us at the slow door): it is short at every depth, and the
  old price hid it at ibw 8 behind the turnover charge. NTQ-1's paced door (door paced at 44.6 B/clk per response,
  per-packet flit round robin with the other row-11 door's through responses: C / (1 + w (2 C / L - 1))), tested as the
  law: the request-level reference with it is within -7 .. +6 % of tra's free replays at ibw >= 8 (Galaxy chips 0 / 1,
  QB2 d0-d2) but +0.5 .. +7 % pessimistic on il_q27's QB2 layouts. Not landed. With it tra's picks are the same and
  il_q27's move further (m32 pcn 3 ibw 4, m128 pcn 2 ibw 20 on a09u14's harvest).
- **Tried, not landed: the launch order by column** (each row group's phases spanning its own readers' measured
  offsets instead of 0 .. IL_SKEW; _pyref experiment only). It keeps il_q27_m32's old pick on chip 0's harvest
  (below) but moves other picks unmeasured (tra pcn 2 ibw 8 to the amm sender, il_q27_m32 pcn 4 ibw 5 / pcn 3 ibw 4)
  and returns il_q27_m128 to pcn 2 ibw 16, which measures 1.3-3.7 % slower than the new pick. §4 IBW-2.
- **Parity** (sandbox `/tmp/tcheda_ibw`, `ibw_parity.sh` = NTP's harness with the paths moved): il cost replay
  (`cost_trace.py --il`, the 7 NTP problems; the set is regenerated by the new price's branch and bound) 3474 / 3474
  calls bit-exact; programs + call path on the QB2 grid GREEN (1340 identical; call 960 + 350 + 24 same); call path on
  the Galaxy grid GREEN (1434); cost replay over the parity signatures 25660 / 25660 calls GREEN (the il price does not
  apply to their strip weights).
- **Pick diff** (C++ NAT cells, ntp vs this branch, the five recorded QB2 dies: `ibw_pickdiff.sh`, `pd.py`; _pyref on
  the Galaxy geometries with the 75 W record: `scripts/picks.py`). Only il weights move; il_q27_inproj_m128 and
  il_head_m32 keep their configurations on every QB2 die (prices within 0.3 %).

  | cell | die | old (ntp) | new |
  |---|---|---|---|
  | tra_m32 | Galaxy a09u14 harvest, a09u20 c0 | pcn 2 ibw 16 tt | pcn 2 ibw 8 tt |
  | tra_m32 | Galaxy a08u02 c0, a09u08 c0 | pcn 1 ibw 8 amm | unchanged |
  | il_q27_inproj_m32 | Galaxy a09u14 harvest, a09u20 c0 | pcn 3 ibw 5 tt | pcn 3 ibw 5 amm |
  | il_q27_inproj_m32 | Galaxy a08u02 c0, a09u08 c0 | pcn 2 ibw 5 tt | pcn 5 ibw 4 tt |
  | il_q27_inproj_m128 | Galaxy a09u14 harvest, a09u08 c0 | pcn 2 ibw 16 tt | pcn 3 ibw 10 tt |
  | tra_m32 | QB2 p01t06 d1-d3 | pcn 1 ibw 8 tt | pcn 2 ibw 8 tt |
  | tra_m32 | QB2 p01t06 d0, p04t04 | pcn 1 ibw 16 tt | unchanged |
  | il_q27_inproj_m32 | QB2 p01t06 d0 | pcn 3 ibw 5 tt | pcn 3 ibw 4 tt |
  | il_q27_inproj_m32 | QB2 p01t06 d1-d3 | pcn 5 ibw 8 tt | pcn 5 ibw 4 tt |
  | il_q27_inproj_m32 | QB2 p04t04 | pcn 2 ibw 5 tt | pcn 5 ibw 4 amm |

  il_head_m32 on Galaxy (_pyref): pcn 18 ibw 20 tt unchanged on a09u14's harvest (804.26 us, as before), pcn 67 ibw 1
  tt unchanged on a08u02 c0 (811.03 -> 811.09 us).
- **Validation, Galaxy** (267435, cmp4.py's sustained 10-call protocol, ABBA, us; new = this branch's pick forced on the
  tree with AMM_1D_PCN / IBW / IN0 / PLACE, the program its planner builds; old = the tree's own pick; tt = tt-metal's
  model call and interleaved-weight families, screened; P in brackets):

  | chip | case | new pick | new | old | tt best | new / tt | new / old |
  |---|---|---|---|---|---|---|---|
  | a09u08 c10 (a09u14 harvest) | tra_m32 | pcn 2 ibw 8 tt | 13.38 (12.64) | 13.97 (12.68) pcn 2 ibw 16 | 14.25 (13.29) g12x4 ibw 8 pcn 2 | 0.939 | 0.958 |
  | a09u08 c10 | il_q27_inproj_m32 | pcn 3 ibw 5 amm | 58.72 (57.91) | 58.65 (57.81) pcn 3 ibw 5 tt | 60.74 (59.58) g12x4 ibw 4 pcn 3 | 0.967 | 1.001 |
  | a09u08 c10 | il_q27_inproj_m128 | pcn 3 ibw 10 tt | 80.71 (80.35) | 83.80 (83.34) pcn 2 ibw 16 | 85.30 (84.92) g12x6 ibw 8 pcn 2 | 0.946 | 0.963 |
  | a09u08 c0 | tra_m32 | pcn 1 ibw 8 amm (unmoved) | 14.45 (13.63) | 14.45 (13.64) | 16.00 (14.88) g12x8 ibw 8 pcn 1 | 0.903 | 1.000 |
  | a09u08 c0 | il_q27_inproj_m32 | pcn 5 ibw 4 tt | 60.16 (59.41) | 59.07 (58.23) pcn 2 ibw 5 | 64.41 (63.14) g12x8 ibw 8 pcn 2 | 0.934 | **1.018** |
  | a09u08 c0 | il_q27_inproj_m128 | pcn 3 ibw 10 tt | 82.20 (81.90) | 83.31 (82.63) pcn 2 ibw 16 | 85.36 (84.90) g12x8 ibw 8 pcn 2 | 0.963 | 0.987 |

  Also 267265 (a09u20, dsp_probe, 10-call): tra_m32 pcn 2 ibw 8 13.40 / 13.41 vs pcn 2 ibw 16 13.60 / 13.58 vs tt
  14.33 / 14.38 (chips 1 / 0). AICLK 1.342-1.348 GHz at M 32, 1.033 / 1.089 at il_q27 M 128 (75 W).
- **Against the bar.** tra_m32 passes on a09u14's harvest (new / old 0.958, new / tt 0.939); on a08u02 c0 / a09u08 c0
  its pick is unmoved (a09u08 c0 14.45 us, as §2.31). il_q27_inproj m128 passes on both chips (0.963 / 0.987 vs old,
  0.946 / 0.963 vs tt) and m32 on the a09u14 harvest (1.001 vs old, the in0 sender only). **il_q27_inproj_m32 fails on
  a09u08 c0: pcn 5 ibw 4 measures 1.8 % slower than the old pcn 2 ibw 5** (still 0.934 of tt): §4 IBW-1. QB2 numbers
  needed (later): tra_m32 on p01t06 d1-d3 (pcn 2 ibw 8, the pre-NTP pick: NTP's 266968 measured it 14.63 us on d1 vs
  NTP's pcn 1 ibw 8 14.50), il_q27_inproj_m32 on p01t06 d0 (pcn 3 ibw 4), d1-d3 (pcn 5 ibw 4) and p04t04 (pcn 5 ibw 4
  amm), each against the old pick and tt's best on the same die.
- **Round 6 (2026-12-10): the door column's head-of-line, priced (§4 IBW-1 round 6).** `il_rate`'s door bound is
  IL_DOOR_GBPS (63.35, 47.1 B/clk measured) x `il_hol_frac(4)` (0.900: a column's four doors behind one request FIFO,
  8 reads accepted a door), C++ = _pyref. Picks unchanged on every recorded die for il_head_m32, tra and il_q27. il_head
  on a09u14 chip 0 (269523) fails the bar with the pick pcn 18 ibw 20 (890 us vs tt 876; pcn 45 ibw 1 857 passes): the
  unpriced step 2 (unequal per-row / per-side service the fluid does not produce) costs the many-reader configs most.
  The coupled price's non-monotonicity in compute is two steady states of the coupled loop, not one term (§4 IBW-1).
- **Round 7: a09u14 chip 1's harvest and step 2's mechanism (§4 IBW-1 round 7).** On chip 1 (269664) the tree's pick
  pcn 67 ibw 1 passes (0.97 of tt); pcn 70 ibw 2 and pcn 18 ibw 20 fail. The read's unequal service by row and side
  comes from the door holding an accepted read until its response has left (ttsim-perf's router model with that door
  reproduces il_head's per-reader ends and read ranking on three harvests); not priced: the shares miss the
  measurement error on il_q27 and the model is flit-level.
- **Round 11 (INT2): the request-level read prices the 1D il candidates in choose() (§4 IBW-1 rounds 9-11).** The read as
  requests through the NoC0 routers and the doors (`device/model/il_req.hpp`, _pyref `_il_req.py`: round robin per
  output in RTL port order, the row probe's rule R), inside `_simulate_il`'s coupled loop; choose() prices every 1D il
  candidate with it after the others, best-first by a hard whole-run bound, each run abandoned once its hard bound on T
  passes the best (C++ threads). Debug hook `1D_ILR=0`: the fluid il price (§2.30 / round 6) as before. estimate() stays
  the fluid price; `estimate_req` / `req_bound` give the request price of one config.
- **Round 12 (ILNOC1, measured offline, device A/B pending): the cross-door responses leave NoC0.** The il read's excess
  over its whole-run bound is the door's DOOR_RD = 8 accepted reads held until their responses leave the door's NIU
  (exact il_req, one change at a time on pcn 122 ibw 2 / 115 ibw 2 / 46 ibw 4 / 33 ibw 4 / 108 ibw 1 / chip 0's 81 ibw 1:
  excess 16.4 / 4.8 / 6.8 / 5.0 / 1.3 / 2.1 %; unlimited door slots 1.9 / 0.8 / 0.05 / 0.05 / 1.4 / 0.5 %; in0 slots
  + 1 / + 2, in1 slots + 1, NIU queue 40 with VC buffers 32: no change; a reader lookahead of one block: worse, up to 33
  %). The slots are held because row 11 has two doors (bank 0 at (0,11), bank 4 at (9,11), the pre-relocation views):
  on NoC0 (X then Y) bank 4's responses to readers west of x 9 wrap round through (0,11) -> (1,11), bank 0's to readers
  east of x 9 pass (9,11) -> (10,11), and each door's slots wait behind the other's packets (a door with only its own
  packets on its first link never waits: DOOR_LAT + FL = 180 <= DOOR_RD x door_cyc = 185.5 cycles at 1.349 GHz).
  - **The change (debug hook `1D_ILNOC1=1`, off by default; `mode1d_program.cpp`, kernels `mm2d_in1_sender_writer.cpp`
    under AMM_IL_NOC1, new `in0r_il.cpp`):** each receiver core reads the other side's door of the shared-row pair on
    NoC1 (Y then X, north then west), from its NoC1 RISC: west cores (physical x < 9) the east bank, east cores the west
    bank. The pair: the two banks (one of 0-3, one of 4-7) whose NoC0 endpoints share a row, from tt-metal's bank ->
    worker anchors (WeightLayout::readers, j = 0), i.e. the die's runtime DRAM view; exactly one pair or none (none:
    the program is unchanged). The NoC1 reads go through the weight's TensorAccessor on the NoC1 RISC, whose bank
    coordinates are the NoC1 endpoints of the runtime view (pre / post SYS-4948 relocation alike; nothing hard-coded).
    K1: RISCV_0 (in1 reader, writer) keeps NoC0, RISCV_1 (in0 receiver, wr_r1 writer) keeps NoC1. K2: the in0 sender
    core reads everything on NoC0 as before (its NoC1 RISC runs the linked multicast); a receiver opens no multicast.
    L1: three semaphores (ids 4-6: RISCV_0's block count, its block address, RISCV_1's count); no CB change.
  - **The handoff, per block b:** RISCV_0 reserves in1 block b, stores its address, then its count b + 1 (one hart's
    stores land in order), reads its tiles but the cross-door bank's, waits for its read barrier, then for RISCV_1's
    count >= b + 1, then pushes block b. RISCV_1 (in0r_il.cpp): reserves in0 slot b, sends its credit to the sender,
    waits for RISCV_0's count >= b + 1, issues its tiles of block b into that address, waits for the in0 data (VALID),
    pushes in0 b, waits for its read barrier, posts its count b + 1. **No deadlock under any ordering:** RISCV_1 waits
    on RISCV_0's count of block b only after its credit for b is sent (so the in0 multicast of b never waits on it);
    RISCV_0 posts that count after reserving in1 slot b, which needs compute to release in1 block b - nslot1, which
    needs in0 b - nslot1 and in1 b - nslot1, both pushed in iterations before b; RISCV_0 waits for RISCV_1's count of
    b, which needs in0 slot b (released by compute of b - nslot0: earlier blocks), the in0 VALID of b (the sender's
    multicast needs every receiver's credit of b, sent before any wait of RISCV_1 in iteration b) and RISCV_1's own
    reads of b (RISCV_0's address and count are posted before RISCV_0 waits). Every wait is on an earlier block or on
    a post the other side makes before its own wait in the same block; the counts only grow (no reset races).
  - **wr_r1 (DRAM output: the writer on RISCV_1):** in0r_il.cpp runs the output writes after its block loop, as
    in0r_wr.cpp does; its reads of every block have passed their barrier first, so writes and cross-door reads never
    interleave on that RISC (one RISC per NoC still).
  - **Offline (two-NoC exact model, fp_model/ibw/ilcf/il2.hpp: each NoC's own routers, VC buffers, links and NIUs; with
    every read on NoC0 it reproduces il_req bit for bit; NoC1 background: the in0 multicast of Mt x ibw pages per block
    over the readers' box and the credits):** the busiest link becomes each door's own first link (38.8k packets) and
    the doors bind (900k cycles); the simulator's best on all 8 recorded harvests goes from 809-835 to 685-691 us
    (-15 to -18 %); the multicast background moves T by -1.0 .. +1.8 %. With the change the whole-run bound is still
    not the price (excess 5.6 % median at ibw 1, 16-23 % at ibw >= 4; the doors then starve together: request-network
    head-of-line, VC buffers 16 -> 32 halve the ibw 4 excess; in0 slots + 1 cuts pcn 115 ibw 2's 6.9 -> 2.4 %; a reader
    lookahead still hurts): pricing is parked until the device confirms the arrangement. Pre-registered A/B predictions:
    fp_model/ibw/results/pred_ilnoc1/.

### 2.28 The 1D TDP activity, duty-proportional as 2D's: measured, not landed (ACT, 2026-12-08)

- **Proposed (not landed, see the measured picks below).** A 1D program's TDP activity counts its compute cycles at the power per cycle of its FPU duty, as 2D's
  `kernel_busy` does: busy = n x per_core x duty_k(d), per_core = Mt pcn Kt x pair cycles + nb x (c_blk + C_NOCW) +
  reload, d = 16 x phases x Mt pcn Kt / per_core (C++ `cost1d::simulate`, _pyref `_mode1d.simulate`). It counted every
  cycle at the probe's power, scaled by `power_ratio` (LoFi 1x1 only), and still does. DUTY_K would be one physical
  quantity for both modes (C++ `clk::duty_k`, _pyref `_cost2d.DUTY_K`).
- **Why (G36, HRV job J 263352, p01t06 dies 0 / 1, `fp_model/nat/r4/hrvq/scripts/act_probe.py`).** The clock probe with
  its block shape varied (sub 1x4 / 1x2 / 1x1, ibw 2, the il_q27 cores) at 77-110 cores: the power per counted cycle
  that puts each point on its die's own contour (job I's calibration) follows the FPU duty, not the subblock: ref d
  0.885 k 0.99 (table 0.99), s12 0.866 0.97-0.99 (0.98), s11 0.808 0.95 (0.95), blk 0.755 0.93-0.95 (0.93), il128 0.826
  0.91-0.94 (0.958), il32 0.618 0.69-0.71. The old 1D form under-predicts the probe shapes' clocks by up to 7 % at 110
  cores.
- **DUTY_K below the 2D range, measured** (DRM job 263485, the same probe, p01t06 dies 0 / 1 on their own contours,
  110-core points and 77-core points below 1.33 GHz; `fp_model/drm/probe/act2_probe.py`, `act2_an.py`):

  | precision | variant (pcm pcn ibw nb sub) | d | k die 0 / die 1 | table before |
  |---|---|---|---|---|
  | bf8 HiFi2 | il32b5 (1 2 5 32 1x2), m1p1 (1 1 8 20 1x1) | 0.488-0.500 | 0.582-0.592 | 0.5 (clamp) |
  | bf8 HiFi2 | il32c5 (1 3 5 32 1x3) | 0.570 | 0.664 / 0.651 | 0.602 (extrapolated) |
  | bf8 HiFi2 | il32 (1 2 8 20 1x2) | 0.618 | 0.701 / 0.700 | 0.69 (J) |
  | bf8 LoFi | il32 | 0.441 | 0.572 / 0.573 | 0.658 (extrapolated) |
  | bf8 LoFi | blk (4 8 2 32 1x4) | 0.475 | 0.719 / 0.709 | 0.691 (extrapolated) |
  | bf8 LoFi | s11 / il128 | 0.519 / 0.694 | 0.739-0.741 / 0.886-0.894 | 0.734 / 0.903 |
  | bf16 HiFi4 | il32 | 0.768 | 0.789 / 0.791 | 0.87 (extrapolated) |
  | bf16 HiFi4 | blk | 0.862 | 0.947 / 0.942 | 0.925 (extrapolated) |
  | bf16 HiFi4 | s4p1 / s11 / il128 | 0.888-0.907 | 0.927-0.945 | 0.941-0.952 |
  | bf16 HiFi2 (bf8 HiFi2's table) | il32 / blk / s11 / il128 | 0.624 / 0.757 / 0.812 / 0.831 | 0.69-0.71 / 0.92 / 0.94-0.96 / 0.92-0.94 | 0.701 / 0.94 / 0.952 / 0.96 |

  The proposed table gains bf8 HiFi2 (0.494, 0.585), (0.570, 0.657), (0.618, 0.69), (0.755, 0.94); LoFi (0.441, 0.573), (0.475,
  0.714); bf16 HiFi4 (0.768, 0.79), (0.862, 0.945). bf16 HiFi2 keeps bf8 HiFi2's table (within 2.5 % where measured).
  Shape still matters beyond duty: LoFi sub 4x1 at d 0.704 measures k 0.95-0.96 against 0.89 for il128 at 0.694 (the
  table's own LoFi (0.742, 0.95) point is a sub 1x4 shape); not priced (§4 ACT-1).
- **Pick diff** (pyref, FLR -> FLR + ACT; `fp_model/drm/probe/moved.py`): p01t06 die 0's columns, the 122 parity
  signatures with a 1D candidate within 15 % of the pick: 19 picks move, all 1D (2D prices move < 0.2 % where d < 0.80;
  no 2D pick moves). Measured (DRM job 263724, p01t06 die 0, old vs new forced through plan="1D" + AMM_1D_*, A B B A /
  B A A B in 4 fresh processes, medians of P; tt-metal's best by sigrun; `actpick.py`, `actpick_an.py`; no run
  lock-banded except one lmh_odd run):

  | signature | old -> new | new / old (P) | new / tt |
  |---|---|---|---|
  | qsa_qg bf8 M128 DRAM nat_dt (2 cells) | pcn2 ibw16 -> pcn1 ibw16 / 20 | 0.964 / 0.952 | 0.877 / 0.943 |
  | ff1_8b LoFi M256 DRAM | pcn6 ibw16 -> ibw8 | 0.972 | 0.748 |
  | gdn_inproj bf16 HiFi4 M128 L1 | in0 amm -> tt | 0.987 | 0.864 |
  | gdn_inproj bf8 M128 L1 | ibw10 -> 8 | 0.991 | 0.828 |
  | lm_head M256, ff1_8b M512 (3), gdn_inproj bf16 HiFi2 M256, lm_head M128, ff2_70b_tp8 DRAM | ibw 16 / 10 -> 8, ... | 1.003-1.012 | 0.72-0.88 |
  | bf16_hifi4 M256 L1, qsa_qg L1 (2) | ibw8 -> 6 sub 4x1; sub 1x1 -> 4x1 | 1.016-1.019 | 0.94-0.99 |
  | ple_key bf16 HiFi4 M256 L1 | ibw8 1x1 -> ibw5 4x1 | 1.030 | 0.938 |
  | ff2_70b_tp8 LoFi M256 L1, lmh_odd LoFi M256 L1 | ibw14 / 16 -> 8 | 1.040 / 1.041 | 0.77 / 0.80 |
  | qkv4k LoFi M256 L1 | ibw16 -> 8 | 1.053 | 0.862 |

  Every move stays below tt-metal, but 7 of 19 are slower than the old pick beyond the 1 % band (1.6-5.3 %): mostly LoFi
  strip reads moved from ibw 16 to 8, and sub 4x1 picks. The duty form prices the deep LoFi blocks' clock lower than
  they run, or the sub 4x1 shapes' power (§4 ACT-1) higher; the mechanism is open. **Not landed** (DESIGN record only;
  the code is on the local branch tcheda/automatmul-hrv-act).

### 2.29 The in-place interleaved weight's read rate is the row-11 response link on the die's columns (DRM, 2026-12-08)

- **Why (release-blocking).** il_q27_inproj (K 5120, N 4160 bf8 HiFi2, a plain DRAM-interleaved weight read in place,
  1D, tile by tile) is 1.077 / 1.023 of tt-metal at m32 / m128 on qb2-120-p01t06 die 0, while configurations at
  0.91-0.99 exist on every die. The 1D price takes the il read at `CH_MED` (36.75 B/clk at 1088 B) [A]: never measured in
  this pattern, the same on every die and at every depth.
- **Probe** (exabox job 263451, p01t06 dies 0 and 1, both at 1.349 GHz by a spin loop timed over two lengths; kernel
  `fp_model/drm/probe/il_probe.cpp`, runner `il_lab.py`, cases `mk_cases.py`, analysis `pan.py`, `pfluid.py`,
  `report.py`; one 1088 B request per tile, NoC0, request VC 1 as the il reader; data `fp_model/drm/results/`).
  - **One bank** (bank 1, door NoC0 (0, 2)), N readers x q requests in flight each: the door saturates at 44.6 B/clk
    (32 readers, any q: 24.4 cycles per 1088 B request); the unloaded round trip is 437 cycles. One reader never gets
    more than one response per 149 cycles from one door (q 4 and q 8: the same 7.3 B/clk), a per-(reader, door) limit.
    No 32-cycle door floor here: 8-32 readers per bank at 1088 B run 42-44.7 B/clk (§5 C43).
  - **Eight banks in il's order** (reader r's requests cycle the banks from 2 r % 8, il pcn 2's sequence; readers = the
    first N of il pcn 2's 1D placement): from N 16 / q 2 up the per-bank rate is flat in readers and depth, die 0
    37.3-38.5, die 1 33.9-36.2 B/clk: below the door, and different per die. Request VC = bank & 3: 33.0 on both dies
    (VC 1: 37.7 / 33.9). Every reader on the same addresses: the same rate (no DRAM row effect at il depth, as P1c).
  - **il replay** (the op's reader loop through the weight's TensorAccessor, barrier per block, no compute, the il
    placement): mid-stream 96-98 % of the rate below, span +4-9 % over it.
- **Mechanism: the NoC0 response links of §1.4's row-11 collision, on the die's physical columns (§2.26).** A reader's
  per-block barrier couples its banks, so every (reader, bank) flow streams at one per-bank rate r. Door 0's responses
  ((0, 11), every reader) and door 4's ((9, 11), the readers west of it, round the torus) share row 11's links; the
  busiest carries f_L = 1.45-1.65 of a bank's stream. A 1088 B response is 18 flits (17 + header): 60.44 B of payload per
  link cycle. r = min(door, 60.44 / f_L). Nothing fitted: the routes (`Geometry.path0`), the placement
  (`_mode1d.layout`), the flit count. Die 0 (columns 2, 4-7, 10-15) binds on (9, 11) -> (10, 11), dies 1-3 on (0, 11) ->
  (1, 11); the east columns that differ between dies 1-3 carry no row-11 flow.

  | | fluid r d0 / d1 (B/clk) | measured d0 / d1 |
  |---|---|---|
  | probe 8 banks, N 16 | 38.7 / 34.5 | 37.3-37.8 / 33.9-34.0 |
  | probe 8 banks, N 32-65, q 1-4 | 38.7-38.9 / 37.1-37.2 | 37.3-38.5 / 35.8-36.2 |
  | job G in situ (bank bytes / reader busy), pcn 2 ibw 5 | 38.9 / 37.1 | 40.5 / 38.4 |
  | job G, pcn 3 ibw 5 | 39.3 / 36.7 | 40.8 / 38.0 |
  | job G, pcn 5 ibw 8 | 37.4 / 39.3 | 38.1 / 40.0 |
  | il replay (G's metric), pcn 2 ibw 4 / pcn 3 ibw 5 / pcn 4 ibw 5 / pcn 5 ibw 5 | 38.9 / 39.3 / 39.3 / 37.4 (d0) | 39.4 / 39.3 / 39.1 / 37.6 |

  - The four-die sweeps' die ordering (§2.26, jobs C / E) follows: die 0 faster at pcn 2-4 and 6, dies 1-3 faster at
    pcn 5 (its 26-core box puts more of die 0's readers east of door 4), dies 1-3 identical. ISR-7's Galaxy chips
    (a09u20 0 / 16): equal at pcn 2, chip 16 slower at pcn 3 (fluid 41.4 / 40.2; measured 58.75 / 60.39 us).
- **The depth penalty: the readers' drift, coupled by the in0 window (DRM job 263485).** The sweeps' m32 time grows with
  ibw (die 0 pcn 3: ibw 5 58.4, 8 60.8, 16 62.0 us; die 1 62.1 / 64.8 / 67.1) where a rate is flat. The free replay
  shows unfair service: the same readers are last throughout (die 1 pcn 2: the west readers of physical rows 3-4), up
  to 5-13 blocks behind. The coupled replay (`il_coord.cpp`: block b starts once every reader has landed block b - W,
  as the 2-slot in0 multicast gates the op) reproduces the op: with W 2 the op's m32 time is the replay's + 1.5-3.8 k
  cycles (its dispatch, first in0 block, compute tail and writes) at pcn 2 / 3, ibw 5-16, both dies, and the depth
  penalty with it (die 0 pcn 2 ibw 5 / 8 / 16: 76.5 / 80.1 / 79.0 k cycles; die 1 81.6 / 83.7 / 84.6 k; the free replay
  is flat, 77.1-77.9 / 82.2-82.5 k). W 1 (lockstep) is 11-50 % slower; W 3 is W 2 within 2 %. The lag pins at the
  window (median lag across readers 0.9-3.6 blocks at W 2, 1.8-5.2 at W 3, against 1.5-13.3 free), but the loss is not
  a tail: when the first reader finishes, every other reader is still streaming, at the main-phase rate. The coupled
  main-phase rate falls with depth (die 0 pcn 2 W 2: 36.8 / 35.5 / 35.2 B/clk per bank at ibw 5 / 8 / 16 against the
  fluid 38.9; die 1 34.7 / 34.0 / 33.7 against 37.1). The tail-only closed form (W blocks at the laggard's end share)
  therefore does not hold; pricing the drift needs the per-reader shares at the binding links (§4 DRM-1). pcn 5 m32 is
  7.9-9.4 k cycles over its replay: not read-bound (compute, 26 cores).
- **The m128 tt in0 chain** (job 263485, profiler zones in tt_mm2d_in0_sender.cpp, `fp_model/drm/probe/
  prof_patch_in0.py`, `in0z.py`): with tt's 2-slot in0 at m128 the sender paces every block and its receivers are
  always ready (receiver-semaphore wait 44 cycles). Per block (zones on, ~190 cycles of markers; pcn 2 ibw 4 / 5 / 8):
  slot 50, page issue 847 / 994 / 1551 (44 cycles per 2 KB page + ~140), read barrier after the last issue 626 / 628 /
  538 (one round trip), multicast + flush 954 / 1126 / 1596 (priced `mc0` 911 / 1152 / 1648), rest ~220; period 2700 /
  3013 / 3976 (job G zone-free 2510 / 2816 / 3786; priced 2713 / 3085 / 3977). The price's read path carries the
  receivers' credit atomics landing at the sender during its responses (N15 `busy`, up to 64 x ATOM_TGT = 660 cycles),
  which the zones do not show on the path; its issue is 34 cycles per page against 44. Removing the credit term alone
  moves the price by -14.5..+7.5 % against G: not one term (§4 DRM-2).
- **Status.** Superseded by §2.30 (NTP prices the read with the request-merge rule and the coupling). Before it:
  recorded, not priced: `CH_MED` stayed the il price until the drift was priced (r alone lowers every il price
  but moves the picks deeper, which measure slower: die 0 m32 would pick pcn 3 ibw 8 at 1.029 of tt; experiment
  `fp_model/drm/ilsim/ilprice.py --mode fluid`).

### 2.30 The il read priced by row groups and the measured request-merge rule (NTP, 2026-12-09)

- **Why (release-blocking).** il_q27_inproj picked deep blocks that measure slower than tt-metal's best (p01t06 d0
  m128: pcn 2 ibw 16 tt 69.2 us vs tt 67.3; m32: pcn 5 ibw 8 63.0 vs 59.1), while shallow configurations beat tt
  (m32 pcn 3 ibw 5 58.3, m128 pcn 2 ibw 5 amm 61.8; four-die sweeps C / E). The CH_MED price was flat-to-falling with
  depth where the measurement rises (§2.29, §4 DRM-1).
- **The request-merge rule** [M] (exabox 266622, p01t06 d0 / d1, window probe on one door with readers in 1-6 rows of
  the il box; `fp_model/ntp/`, NTP_REPORT §2-3): a merge whose output is backed up serves its waiting (input port,
  request-VC class) streams in round robin, one request each. A row turning into the door column is one input, the
  column from the north the other; at column 0 a row is one class (1 : 1), at column 9 a row's readers west of x 9 and
  those that wrapped round the torus are two (2 : 1), so shares compound per merge from the door: 1/2, 1/4, ... at
  (0, 11); 2/3, 2/9, ... at (9, 11). Inside a stream every reader gets the same share. Not strict: a stream that cannot
  keep a request waiting gets its closed-loop rate behind the 72 requests queued below row 7 (8 door reads + 4 x 16
  flits). Nothing backs up when everything in flight fits below the first merge: the door serves in arrival order.
  Predicts 274 held-out row rates on both dies: median 2.2 %, 90th 4.6 %. VC number irrelevant; per-door VCs (bank & 3)
  flatten the row order (the earlier "bank & 3 is worse", 33.0 vs 37.7, was the probe's per-request VC register write
  in issue-bound cases, not the network).
- **The depth mechanism** [M] (exabox 266831 / 266847 / 266863, the coupled replay with the op's compute and in0
  rebuilt around the reads): the deep-block loss is the compute on the late (northern) rows gating the in0 window: +4.5
  to +6.2 us at M128 ibw 16 (as the op over its replay, +4.5 to +4.9), while the in0 multicast data into the same
  cores costs nothing (+0.0 to +0.6 us, with and without the sender's prefetch). Cross-column head-of-line blocking
  (each row's requests to one door column only, same per-column load) does not change the throughput (76.6 vs 76.8 k
  cycles at ibw 5, 79.0 vs 77.7 at 16); it weakens the row order, which with both columns is the product of two
  columns' geometric shares.
- **The price** (C++ `cost1d::simulate` / _pyref `_mode1d.simulate`, branch `il_applies`: an in-place DRAM-interleaved
  weight, page k Nt + n, one device, die geometry known): the readers' row groups (physical row, side of x 9) through
  the two door columns' request queues (request VC 1 for every door: a column's four doors are one queue of 4 r, C =
  32 + 16 x hops requests below its first merge, filled by the rule), r = min(door 60.2 GB/s, link payload / f_L) per
  bank (§2.29); issue 108 + 40.5 per request (HRV job G), round trip 437 (DRM); a time-stepped fluid (8 cycles). Each
  group's block starts once its own block k - nslot1 is computed; every group computes block k once its in1 and the in0
  flag have landed and its block k - 1 is done; the in0 sender is simulate's own chain (credits, DRAM read with the
  3-slot prefetch, multicast, flag, its own core's slots). Output phase as before. Lower bound: the bytes per bank at
  r(F_MAX). Nothing fitted; constants are measured hardware properties or counts.
- **The clock** [M] (266863: the op's own RISC-V wall clock over host time in a 600-call traced burst, `ntp_clk.py`):
  M32 p3 1.346-1.347 GHz (no throttle), M128 p2 amm ibw 5 / 8 / 16 1.326 / 1.329 / 1.335 GHz (d0), 1.325 / 1.333 /
  1.340 (d1). The default (p03t08) contour prices them at 1.242 / 1.260 / 1.283; the dies' own calibrated contours
  (HRV job I) at 1.303 / 1.312 / 1.323 with the old activity form. The il read's TDP activity now counts its cycles by
  FPU duty with ACT's measured points below the 2D range (`DUTY_K_IL`, §2.28): 1.312 / 1.309 / 1.322 calibrated. The
  1D activity of other weights is unchanged (ACT's 1D form stays unlanded, §2.28). The remaining ~1 % is §4 NTP-2.
- **Against the sweeps** (60 blind amm configurations per M, four dies, `fp_model/ntp/scripts/ntp_eval.py`): the
  planner's pick, old -> new, measured: d0 m32 60.7 -> 58.3 (the measured best; tt 59.1), m128 69.2 -> 63.8 (tt 67.3);
  d1 m32 63.2 -> 63.2 (tt 63.6), m128 70.9 -> 68.5 (tt 70.7). Rank correlation m128 0.87-0.92 -> 0.94-0.95.
- **Parity** (sandbox, `fp_model/ntp/sb/ntp_parity.sh`): il cost replay (`cost_trace.py --il`, 7 problems on d0 / d1 /
  Galaxy geometries: 3495 calls) bit-exact; programs + call path on the QB2 grid (1340 identical; 960 + 350 + 24 calls)
  and the Galaxy grid (1434 records) GREEN; cost replay over the signatures 25660 / 25660 calls GREEN.
- **Debug hook** `1D_ILQ=0` (C++ + _pyref): the CH_MED price (A / B only).
- **Pick diff** (C++ NAT cells, the five recorded dies, `fp_model/ntp/sb/ntp_pickdiff.sh`): four cells move:
  il_q27_inproj_m32 (d0: pcn 5 ibw 8 -> pcn 3 ibw 5; p04t04 -> pcn 2 ibw 5; d1-d3 unchanged), il_q27_inproj_m128 (pcn 2
  ibw 16 -> pcn 3 ibw 10 / 8), il_head_m32 (pcn 20 ibw 8 -> pcn 45 ibw 1 on d0, pcn 122 ibw 2 on d1-d3, pcn 39 ibw 1 on
  p04t04), tra_m32 (pcn 2 ibw 8 -> pcn 1 ibw 16 / 8). No parity signature moves (all strip weights).
- **Validation, QB2 p01t06** (exabox 266968, d0 / d1, one process per side, ABBA, cmp4.py's sustained protocol, us;
  old = this tree forced to 7703b19's pick; b87056f refuses the in-place weight for N % 256 != 0 and is timed on its
  prepared strips):

  | die | case | new pick | new | old | tt best | new / tt | new / old |
  |---|---|---|---|---|---|---|---|
  | d0 | il_q27_inproj_m32 | pcn 3 ibw 5 | 58.32 | 62.93 | 59.05 | 0.988 | 0.927 |
  | d0 | il_q27_inproj_m128 | pcn 3 ibw 10 | 63.89 | 69.04 | 67.83 | 0.942 | 0.925 |
  | d0 | il_head_m32 | pcn 45 ibw 1 | 858.9 | 871.0 | 869.9 | 0.987 | 0.986 |
  | d0 | tra_m32 | pcn 1 ibw 16 | 14.87 | 14.73 | 14.75 | **1.008** | **1.010** |
  | d1 | il_q27_inproj_m32 | pcn 5 ibw 8 | 61.53 | 61.55 | 63.64 | 0.967 | 1.000 |
  | d1 | il_q27_inproj_m128 | pcn 3 ibw 8 | 68.54 | 70.31 | 70.77 | 0.968 | 0.975 |
  | d1 | il_head_m32 | pcn 122 ibw 2 | 1021.7 | 907.2 | 929.1 | **1.100** | **1.126** |
  | d1 | tra_m32 | pcn 1 ibw 8 | 14.50 | 14.63 | 15.53 | 0.934 | 0.991 |

- **Validation, one Galaxy chip** (exabox 266973, bh-glx-110-a09u14 chip 0, TDP cap 75 W (TDP_LIMIT_MAX 0x4b), columns
  1, 3-7, 10-16; old = this tree with `1D_ILQ=0`, the old price and pick on this chip):

  | case | new pick | new | old (pick) | tt best | new / tt | new / old | AICLK |
  |---|---|---|---|---|---|---|---|
  | il_q27_inproj_m32 | pcn 3 ibw 5 | 58.58 | 61.62 (pcn 5 ibw 8) | 60.68 | 0.965 | 0.951 | 1.348 |
  | il_q27_inproj_m128 | pcn 2 ibw 16 | 85.05 | 87.85 (pcn 2 ibw 32) | 86.55 | 0.983 | 0.968 | 1.064 |
  | il_head_m32 | pcn 18 ibw 20 | 890.3 | 870.1 (pcn 20 ibw 10) | 876.7 | **1.016** | **1.023** | 1.339 |
  | tra_m32 | pcn 2 ibw 16 | 13.97 | 13.39 (pcn 2 ibw 8) | 14.20 | 0.983 | **1.043** | 1.348 |

  il_q27_inproj meets the bar on every die and chip (at or below tt's best and the old pick). Moved picks that regress:
  il_head_m32 on QB2 d1-d3 (pcn 122 ibw 2, 16 cores: priced 805, measured 1022; +12.6 % vs old) and on the Galaxy
  chip (pcn 18 ibw 20, 360 requests per reader per block: +2.3 %), §4 NTP-3; tra_m32 on QB2 d0 (+1.0 %) and on the
  Galaxy chip (pcn 2 ibw 16 vs ibw 8: +4.3 % vs old, still 0.983 of tt), §4 NTP-1 (the deep / short-K residual).
  b87056f refuses il_q27 and il_head in place (N tiles % 8 != 0); on its prepared strips it is faster (QB2 49.8 /
  58.5-59.8 / 724-731 us): a different weight contract.

### 2.32 The compute pipeline per subblock and per block: the pack thread's bound and the 1D partials handshake (CMO, 2026-12-09)

- **Why.** NTQ-2 (§4) saw il_head_m32's pcn 122 ibw 2 (1 x 2 subblocks, 2 K tiles a block) compute 61 subblocks x 214
  cycles + ~0.4 k a block in the op's zones against the price's 9.25 k, and read it as the pack overlapping the math
  only partly at few K tiles. Measured here without the profiler, that shape is math-bound (the price per subblock
  was right); what the price missed is (a) the pack thread binding at 1 K tile (and LoFi / short-K shapes generally)
  and (b) the 1D block's per-subblock partials handshake. Both are priced now; il_head on d1 is not fixed by them.
- **Probe** [M] (`fp_model/cmo/`, exabox **267264** (repeated as **267367**: 280 shared cases within 0.8 %, median
  0.0 %), **267377**, **267397**; QB2 qb2-120-p01t06 die 0, one core, start / end resets rc 0, no hang): `cmo_mm.cpp` =
  `mm2d_compute.cpp` reduced to the paths 1D / 2D run without an epilogue (row loop or matmul_block, PACKER_L1_ACC,
  AMM_FASTBLK, reload, the last block's output pack), the op's compute config (half-sync Dst, fp32 or bf16 Dst, the
  partials CB in the Dst format), operands resident (`cmo_feed.cpp` fills the two slots once, then only reserves /
  pushes), an outer pass loop and per-thread RISC-V wall-clock stamps (every block start, every subblock start in a
  window of blocks, block end, after the block's pops). Ablations: AMM_SKIP_MM (no unpack / math), CMO_NOPACK (wait and
  release only), CMO_NOZERO (release without the packer's ZEROACC), CMO_NOACC (no L1 accumulation). 667 configurations:
  K tiles per block 1-16, subblocks 1 x 1-8, 2 x 1-4, 4 x 1-2, LoFi / HiFi2 / HiFi3 / HiFi4, bf8 / bf4 / bf16 weights,
  fp32 / bf16 Dst, 1D (no FASTBLK) and 2D (FASTBLK), 2-96 subblocks a block, the il_head / il_q27 / tra shapes.
- **The pipeline, measured piece by piece** (cycles at 1.35 GHz, one core):
  - math per subblock = sh sw kd pairs at pair_cycles (unpack or MVMUL bound) plus the call's ~16 (commit's math-idle
    stall, Dst flip, acquire, Dst address): e.g. HiFi2 1 x 4 kd 16 2064 = 2048 + 16, 1 x 1 kd 16 528-530. The existing
    pair_cycles reproduces this (math-bound subblocks within 0-2 %).
  - the empty Dst section (acquire / commit / wait / release / CB push, no unpack, math or pack) is **67** cycles per
    subblock (64 without the ZEROACC: the clear costs 3-4, and 0-4 in full runs, not a term);
  - the pack thread per subblock (no math): fp32 partials 86 / 111 / 151 / 192 cycles for 1 / 2 / 3 / 4 tiles (L1
    accumulation off: 83 / 110 / 150 / 190), bf16 partials 86 / 103 / 126 / 143 / 163 / 183 / 232 for 1-6, 8 tiles:
    the handoff plus ~40 cycles per fp32 tile, ~20 per bf16 tile (`PACK_SUB_D32` / `PACK_SUB_D16`);
  - **the two Dst halves let math and pack overlap fully**: the subblock period is max(math, pack thread) when the math
    binds (il_head's 1 x 2 kd 2: 144 = 4 x 32 + 16 math vs 111 pack, the price's 36.1 x 4 = 144.4; 1 x 4 kd 2 272; 1 x 2
    kd 2 with 61 subblocks 144) and the pack binds when the math is short: 1 x 2 kd 1 122-126 vs math 80, 1 x 3 kd 1
    160-162 vs 112, 1 x 4 kd 1 200 vs 144, 2 x 2 kd 1 208 vs 160, 1 x 1 kd 1 84-93 vs 47 (the old price was 28-49 %
    low there);
  - **the 1D partials handshake**: without AMM_FASTBLK the unpack thread, after it issues the block's last unpack,
    waits for and pops each of the block's nsub partial subblocks (cb_wait_front + cb_pop_front: an L1 poll, a
    STALLWAIT on the unpacker and a STOREREG each) before it starts the next block. Its stamps: the pop loop grows
    20.5-22 cycles per subblock where it is exposed (1 x 1 kd 1 / 2 slopes 20.5 / 20.8, 1 x 2 kd 2 21.9: `C_POP` 20.5)
    and is hidden while the subblocks still in flight drain, two periods when the math binds (its current subblock and
    the unpacker's queued one) and four when the pack binds (also the two committed Dst halves). il_head's block: 61 x
    144 = 8784 + 1281 measured (c_blk 330 + 951 of pops) where the price had 330. 2D (AMM_FASTBLK) has no such loop:
    its block period is nsub x period within 0-40 cycles.
- **The price** (both: _pyref `_cost2d.pack_sub_cycles` / `sub_cycles` / `eff_pair_cycles` / `handshake_cycles`,
  `_mode1d.blk_fixed_cycles`; C++ `cost2d::internal::` same names, `cost1d.cpp` `blk_fixed_cycles`):
  - per subblock max(sh sw kd pair_cycles, pack_sub_cycles(sh sw, dst16)); 1D and 2D price per pair with
    eff_pair_cycles (2D through `cfg_pair_cycles`, remainder subblocks with their own width; the C++-only batched mode
    too); the TDP activity uses the same cycles;
  - 1D, nb > 2: per block c_blk (the drain and restart, unchanged) + max(0, (nsub - 1) C_POP - D), D = 4 or 2
    periods as above; nb <= 2 (no L1 accumulation) and 2D unchanged.
  - Constants: PACK_SUB_D32 / D16 and C_POP [M] (267377 / 267397); the window counts are buffer counts.
  - Debug hooks (A / B only): `AMM_DEBUG=CMO=0` (C++ and _pyref: the price before CMO, so the old pick on any die) and
    `AMM_2D_FORCE=pcm:pcn:ibw:sh:sw:gx:gy:in0:rem` (C++ only: keep only the matching 2D configurations).
- **Held out** (267397 family V, 33 shapes not used for any constant: 1 x 2-4 at kd 2-3, LoFi / HiFi3 / HiFi4, bf4 /
  bf16 weights, 2 x 2 / 4 x 1 / 2 x 1 at Mt 2-4, bf16 Dst 1 x 3-6, the il_head / il_q27 / tra shapes, FASTBLK):
  subblock period |error| median 3.3 %, 90th 9.0 %; block period median 2.3 %, 90th 7.8 %, max 17.1 % (old price 9.5 /
  33.8 / 54.4 %). All 313 full-kernel configurations: block median 2.5 %, 90th 10.2 % (old 4.6 / 32.9 %).
- **Not priced, identified** (§4 CMO-1): when the pack binds, the period is the pack thread plus 4-33 cycles (median
  10; at most 15 % of it). With L1 accumulation off (CMO_NOACC) the full kernel runs at the pack thread's own time
  (1 x 4 kd 1 bf8 190 vs 200; bf4 193 vs 221; LoFi 1 x 4 kd 2 192 vs 220): it is the packer's accumulation reads
  contending with the unpacker's reads of L1, larger for bf4 weights than for bf16 although bf4 reads fewer bytes, so
  not a byte count; the request pattern is not modelled.
- **Pick diff** (sandbox `/tmp/tcheda_cmo`, `cmo_pickdiff.sh`, `refdiff.py`): the C++ planner, ntp ecb6195 vs this
  branch, on the 70 NAT cells of each recorded die (true columns): one cell moves, il_head_m32, on p01t06 d0 (pcn 45 ibw
  1 1 x 3, priced 811.6 -> pcn 59 ibw 2 1 x 1, 816.2 us) and on p04t04 (pcn 39 ibw 1 1 x 3, 794.1 -> pcn 81 ibw 1 1 x 3,
  792.6); p01t06 d1-d3 do not move (pcn 122 ibw 2, 805.3). _pyref on the 1434 parity signatures: QB2 grid 3 picks move,
  the same 3 on each recorded die's columns (p01t06 d0-d3, p04t04), all ff1_8b (K 4096, N 14336, bf8 LoFi) 2D with L1
  I/O: M 4096 bf16 (pcm 5 pcn 12 ibw 2 1 x 4 on 10 x 9 -> pcm 4 pcn 12 ibw 4 1 x 4 on 11 x 10; 2096 -> 2122 us), M 512
  fp32 in / out (pcm 2 pcn 41 ibw 2 1 x 4 rem 1 -> pcm 2 pcn 21 ibw 4 1 x 3; 293.5 -> 295.3), M 2048 fp32 in / out
  (pcm 4 pcn 11 ibw 2 1 x 4 rem 3 -> pcm 3 pcn 15 ibw 2 1 x 3; 1233 -> 1378): LoFi at 2 K tiles, where the pack binds.
  Galaxy grid (75 W record): 10 move, all 2D LoFi / bf16 HiFi2 at M 512-4096 (ibw 2 -> 4 mostly; nat_dt ff1_8b M 2048
  fp32 L1 in0 amm -> tt, 1523 -> 1858).
- **Validation, round 2** (§4 CMO-3; the branch itself built (ddf00263c09, `/data/tcheda/cmox/tree.tar`), new = its own
  pick, old = the same build with `AMM_DEBUG=CMO=0` (the ecb6195 price, hence its pick, on the die it runs on), tt = cmp4's
  model call + interleaved families; ABBA, 10-call sustained; `fp_model/cmo/scripts/cmo_hold.sh`, `go_qb2.sh` /
  `go_glx.sh`, tables `cmo_val_an.py`; every case timed for the in-place weight (inplace) and prepared strips (prep),
  each a separate pick). A cell counts as moved when the two plans differ on that die.
  - **QB2 qb2-120-p03t06, dies 0-3** (exabox 269487; on-device candidates: il_head_m32 and the parity shapes that moved
    on any grid; 44 cell-dies checked): 11 moved. Pass 4: ff1_8b M 512 fp32 in / out L1 prep on d0-d3 (pcm 2 pcn 41
    ibw 2 1 x 4 -> pcm 2 pcn 21 ibw 4 1 x 3, 2 M chunks): new / old 0.927-0.956, new / tt 0.927-0.956. Fail 7: the same
    case inplace on d0-d3, new / old = new / tt 1.047-1.079 (old 333.6 us, the same as tt's 333.6 to 0.01 us on every
    die; new 349-360); il_head_m32 on d1-d3 (pcn 39 ibw 1 1 x 3 -> pcn 81 ibw 1 1 x 3), new / old 1.055-1.057, new / tt
    0.994-0.996. M 2048 fp32 L1 and M 4096 L1 did not move on QB2 (they ran: the I/O was allocated).
  - **Galaxy bh-glx-110-a09u14 chips 0 and 1** (exabox 268895; chip 0 columns 1, 3-7, 10-16, chip 1 1-7, 11-16; 75 W):
    30 moved cells, 28 pass (new / old 0.80-0.97, new / tt 0.74-0.96: the LoFi M 512 strips and in-place weights,
    ibw 2 -> 4; ff1_8b M 4096 L1 0.94-0.97 of old, tt 8 x slower), 2 fail on chip 1: il_head_m32 (pcn 67 ibw 1 1 x 1 ->
    pcn 70 ibw 1 1 x 2) 916.4 vs old 876.6 (1.045) and tt 908.0 (1.009); gdn_inproj bf16 M 512 DRAM prep (pcm 2 pcn 11
    ibw 2 1 x 1 on 12 x 8 -> pcm 2 pcn 12 ibw 2 1 x 2 on 11 x 8) 135.2 vs old 128.7 (1.050), tt 146.3 (0.924).
  - **The failing cells are not the compute term.** (a) il_head: both picks' compute per block is priced within the
    probe's error (pcn 67 1 x 1 kd 1: 6921 priced, ~6925 probed; pcn 81 1 x 3: 4437 vs ~4750) and is not the binding
    term (pcn 70 / 81: 593 / 563 us of compute against 916 / 883 measured). The 1D il read's coupled price (§2.30) is
    not monotonic in the compute it is coupled to: on chip 1's columns pcn 70's priced span is 811 / 806 / 913 / 797 /
    797 us for compute 448 / 465 / 501 / 520 / 542 us, and pricing CMO-1's overrun (pack 126 not 111) moves it by 0.6 us;
    so the pick lands on a dip of the read price. Measured, the new picks read slower than the old (24 / 28 readers
    with twice the columns each against 50 / 29). (b) ff1_8b M 512 fp32 L1 inplace: priced 248 us against 333-360
    measured for both picks (35-45 % low). (Corrected in round 3: the new pick's two chunks split N, not M: the weight is
    read once, the fp32 activation twice; the in-place weight is not read tile by tile but as one strip of Wb = 56
    columns per bank (out_perm), so each chunk's half of N sits in 4 of the 8 banks, where prepared strips spread every
    chunk over all 8: new prep 309-319.) (c) gdn chip 1: compute priced 1963 vs
    2052 cycles a block (probe 1958 / 2008), the measured gap (+6.5 us at the 0.800 GHz clamp) is in the 2D data
    movement of the 11 x 8 vs 12 x 8 grids (priced +0.5 us). CMO-1 (pack-bound overrun) and CMO-2 (short blocks) are not
    the cause: (c)'s new pick and (b)'s new pick are math-bound, il_head's are 13 / 27 / 35 subblocks a block, and
    pricing CMO-1 would raise the old picks more than the new ones.
  - The device-profiler zones (CMO_ZONES, 269487) cost the il_head shapes +0.5-2.5 cycles a subblock (pcn 122 1 x 2: 143.5
    -> 146; 1 x 1 kd 2: 93 -> 102): NTQ-2's 214 a subblock in the op is the op's own traffic, not the zones.
- **il_head_m32 on d1-d3 is not fixed by this** (pick unchanged: pcn 122 ibw 2, priced 804.7 -> 805.3 us; measured 1021.7
  vs old 907.2 and tt 929.1, §2.30): the op's compute there is 10.07 k cycles a block measured in isolation (80 blocks
  = 597 us at 1.35 GHz), against ~17 k a block in the op. NTQ-2's 13.5 k (61 x 214 + 0.4 k) was taken under the device
  profiler with the kernel's C_MM / C_PACK zones on every subblock (the profiled call took 1334 us against 1022
  untraced); the zones cost 2.5 of those 70 cycles (round 2, 269487). Round 3 (below) measured it: the op's compute is
  NOT slowed by its traffic; the 214 was the per-subblock zones' truncation to the first blocks. What remains is NTQ-2's
  read side, the paced binding door and the head-of-line lockstep at the column-9 turn (§4 NTQ-2), IBW's.
- **Round 3: in-op compute under traffic, il_head on QB2** (exabox 270066, qb2-120-p03t06 dies 1-3, 13 min; harvest
  columns d1 1-6, 10, 12-16; d2 1-5, 7, 11-16; d3 1, 3-7, 11-16; pcn 122 is 16 cores and fits every die; driver
  `fp_model/cmo/scripts/go_r4.sh`, data `fp_model/cmo/results/out_270066`, tables `cmo5_an.py`, `cmo_ilh_an.py`).
  - **Op markers** (`cmo_prof_patch2.py`: no per-subblock zones; a marker at every 4th K block and at each subblock of
    block nb / 2), pcn 122 ibw 2 1 x 2 forced (AMM_1D), die 1, all 16 cores, blocks 4 onward: block period 17,824
    cycles; TRISC0 waits (C_WAIT0 + C_WAIT1) 7,764 a block and is busy 10,062. The compute-only kernel on the same die
    gives 10,087 (round 1: 10.07 k): the op's compute is the isolated compute within 0.25 %. Subblock periods at block
    nb / 2: unpack 133, math 148, pack 157 (with the markers' own cycles). With AMM_DEBUG=SKIPMM=1 the block period is
    still 17,174: the read sets the block.
  - **Controlled L1-traffic probe** (`cmo_lab.py` / `cmo_drain.cpp` / `cmo_stream.cpp`, `cmo5_cases.json`, die 1, one
    core: the same compute kernel with paced NoC traffic landing in its own L1 - its NCRISC's DRAM reads, 1088 B depth
    8 at gaps 0-140 cycles or 16 KB depth 2 - or neighbour cores' writes into it, 1 x 1088 B or 1-2 x 16 KB streams;
    the achieved rates recorded). il_head's shape (math-bound, 144 a subblock): pass time +0.2 % at 31 B/clk own,
    +1.5 % at 54 B/clk remote; every thread's subblock period unchanged (143-145). A 4 x 2 mid shape (1 x 4 kd 8,
    1040): +0.5-1.5 %. A pack-bound shape (pcn 48 kd 1 1 x 2, pack 126): pack 127-128 at <= 9 B/clk, 135 at 31 B/clk
    own, 141 / 143 at 45 / 55 B/clk remote (+7 / +12 / +13.5 %): the packer's L1 writes share the port with landing
    NoC writes, the math thread does not. The op's landing rate at il_head is ~15 B/clk (265 KB a 17.8 k block): no
    term for il_head; the pack-bound sensitivity is recorded, not priced (no moved pick is pack-bound under that rate).
  - **Timing** (sustained, 10-call; tt-metal 929.1 on p01t06): pcn 122 ibw 2 1 x 2 priced 866.6 (this die's columns),
    measured 1058.9-1069.9 on d1-d3 (SKIPMM alone 1012.5-1043.2); pcn 45 ibw 1 1 x 3 priced 840.1, measured
    857.6-859.5; pcn 20 ibw 8 1 x 4 priced 819.8, measured 876.3-877.5. Configurations at or under tt exist on every die;
    the price misranks them only through the 1D il read (pcn 122 under-priced by ~200 us, 20 vs 45 inverted by 2 %).
    The compute term has nothing left to move here: il_head d1-d3 needs IBW's 1D read model.
- **Round 3: the in-place 2D read under N chunks (ff1 M 512 fp32 L1), priced.** Same job, dies 0 and 1, zones
  `cmo_prof_patch.py` (S1_RSV / S1_BAR around the in1 strip reader's slot and barrier). The CMO pick (2 N chunks of 224
  columns, pcm 2 pcn 21 ibw 4 1 x 3) runs a 5,744-cycle block in place (S1_BAR 3,224: in1-read-bound) against 4,038 on
  prepared strips (priced 4,056) and 4,955 for the old pick (S1_BAR 59). An in-place out_perm weight holds columns
  [56 b, 56 b + 56) in bank b, so a 224-column chunk's strips are in 4 banks (one door column): 243.7 KB per bank per
  block, 42.4 B/clk per door. (Round 3 priced it as DOOR_RD_BCLK = 44.6 B/AICLK from DRM 263451 and read the run's clock
  as ~1.06 GHz from _pyref's clock solve; both withdrawn in round 4, below: the run's clock is ~1.31 GHz by its program
  cycles over its sustained time, and the door is the shared model.) The in-place 2-chunk plan prices above the 1-chunk
  plan, so _pyref's in-place pick on that die's columns returns to pcm 2 pcn 41 ibw 2 1 x 4, 1 chunk (old = tt, 333.6
  measured). Prepared strips keep the 2-chunk pick (309-312 measured,
  0.93 of old). _pyref (p03t06 d0 columns) on the CMO cases, CMO on vs CMO=0: no other in-place pick moves (ff2 M 512,
  ff1 fp32-in M 512, ff1 M 2048 fp32 L1, ff1 M 4096 L1: same plans; the last two price 8-13 % higher, chunks of 150
  columns in 3 banks, unmeasured), no prepared-strip price changes. NOT done: the C++ build, parity and the NAT pick diff
  (the sandbox refuses connections); the door term is in both, unbuilt.
- **Round 4: one DRAM door model for the 1D il read and the 2D strip read** (`_noc.door_read_cycles` / C++
  `noc::door_read_cycles`, `door_hol_frac`, `T_REQ_MIN`, `DOOR_RD`, `DOOR_COLS`). Two door figures were in use: DRM
  263451's 44.6 B/clk (one bank, 8-32 readers, §5 C43) and IBW's IL_DOOR_GBPS 63.35 GB/s = 47.1 B/clk at 1.345 GHz
  (267697 / 269155: one door alone, 16 readers, 1088 B; VC 0-3 and 2 KB alignment alike). The difference is the request
  pattern: DRM's readers each stream their own contiguous region 108-217 KB from the next (16-32 far-apart streams in one
  bank: 43-45 B/clk by its 25-75 % aggregate window), IBW's 16 readers interleave one contiguous region (46.8-47.0 in the
  window where every reader streams); the clocks differ by 0.3 %, VC and alignment are excluded, both are steady-state
  windows. 63.35 GB/s is the GDDR6 channel of the shared registry (`_noc.CH_GBPS` 63.3: 16 Gb/s x 32, DRM-1 / MEAS_dm
  s10.6 / DRM-2) within 0.1 %. The model: one read of B bytes costs its door max(B / (ch_bclk(f) x door_hol_frac(k)),
  T_REQ_MIN = 18 cycles, flits(B)) AICLK cycles, k = the busy doors of its door column (banks 0-3 at NoC0 x 0, 4-7 at
  x 9), door_hol_frac = IBW round 6's column request FIFO (il_hol_frac, the same LCG; DOOR_RD = 8 accepted reads per
  door, NTP 266622: 1 / 0.945 / 0.913 / 0.900 at 1-4 doors), T_REQ_MIN from IBW 269155's 576 B (32.0 B/clk). It gives
  576 / 1088 / 2048 B one door alone 32.0 / 47.06 / 47.06 B/clk at 1.345 GHz (measured 32.0 / 46.9 / 47.4). The 2D strip
  price (`_cost2d._in1_door_us` / C++ `in1_door_us`, every column reader's strip-row requests per K block, the busiest
  door) replaces the bank occupancy at CH0_GBPS 65.6 + REQ_A_NS (AMM_DEBUG=CMO=0 keeps the occupancy). ff1 M 512 fp32
  L1 in place: the 4-door chunk prices 4.28 us a block against 5,744 cycles at ~1.31 GHz = 4.38 us (-2.5 %); the pick
  stays the 1-chunk plan (old = tt). The 1D il read (IBW's `il_rate`: IL_DOOR_GBPS x il_hol_frac(4)) takes the same
  model at integration (IL_DOOR_GBPS -> CH_GBPS, il_hol_frac -> door_hol_frac, IL_DOOR_RD -> DOOR_RD; -0.08 %).
  - **Open, not priced: far-apart streams in one bank.** DRM's 43-45 B/clk and IBW's single-bank il reader sets at
    41.5-46.0 (il_head's bank-0 pages of 8 K rows span ~2 MB) sit up to ~10 % under the model's 47.1: likely GDDR
    row / bank activity across concurrent streams. Not release-blocking unless a pick depends on it.
  - **Row conflicts in one GDDR bank: the loss is per read size, not per reads outstanding** (exabox 270197,
    qb2-120-p03t06 die 0, NoC bank 1, `fp_model/cmo/scripts/cmo_ql.py` (IBW's il_lab mode 0, bases aligned to 128 KB) and
    `mk_cmoq.py`, data `fp_model/cmo/results/out_270197`). 8 readers on logical row 0; "conf": 4 stream row A, 4 row A +
    128 KB (BH's map: l_addr[10:7] bank, [25:11] row in 64 B units: the same GDDR bank one row up), so every step's
    reads conflict in one bank; "ctrl": the same readers as one interleaved stream. Delivered B/clk (window rate) at 2 to 15
    reads in flight per reader, flat throughout: page 512 B conf 21.3-23.0 / ctrl 28.6; 1 KB 33.0-34.8 / 47.2;
    2 KB 46.4-47.3 / 47.4; 4 KB 47.4 / 47.5. The control is the shared door model (47.4 B/clk; 512 / 18 = 28.4 at the
    request floor). With conflicting rows the loss falls with the read size (-23 % at 512 B, -28 % at 1 KB, none from 2 KB)
    and does not depend on the reads outstanding: there is no knee, so this pattern does not reach the controller's queue
    capacity (the door's accepted reads or the read-to-row grouping bind first) and the queue depth stays unknown. A
    conflicting 1 KB read costs ~8 AICLK cycles more than the door model (1024 / 34.1 = 30.0 vs 21.6). To be priced from
    the controller's programmed timings (the read-only CSR dump, cmo_mcregs.py), then rerun against IBW's pr10 row probe.
  - **The controller's programmed CSRs, QB2** (exabox 270234, qb2-120-p03t06 die 0, GDDR 1; `cmo_mcregs.py`: read-only
    tt_umd noc_read32 at NoC0 (1 << 40) + 0xFC10_0000 + offset on the MRISC port, the ARC firmware's MriscRegRead32
    path; NIU_CFG_0 0xe005, AXI subordinate enable set; reset after; data `fp_model/cmo/results/out_270234`), in memory
    clocks (CK 0.5 ns at 16 Gb/s): tCCD_S = tCCD_L = 2 (bank groups off; one 64 B burst per 1 ns = 64 GB/s), tRCD_RD
    36, tRP 32, tRAS 64, tRC 94, tRRD_S = tRRD_L 9, tFAW 28, tRTP 6, RL 33; 7 column / 15 row / 4 bank bits (8 KB rows,
    16 banks), bank-group interleave 0, clamshell 1; reorder on, aggressive auto-precharge 1, AXI auto-precharge 0,
    read / write age limit 64, max CAS per activation 7 (255), single-bank refresh on, refresh period 0xe74. The queue
    depth is an RTL parameter (not a CSR).
  - **A controller model from these CSRs and the documented rules does not explain the conflict loss**
    (`fp_model/cmo/gddr/gsim.py`, `probe_sim.py`: the door's 8 accepted reads, bursts into a reorder queue, oldest ready
    row hit first, lookahead / aggressive auto-precharge, tRCD / tRP / tRAS / tRC / tRRD / tFAW / tCCD as dumped). With a
    queue of >= 32 bursts it predicts no loss from 1 KB up at >= 4 reads a door (measured -28 % at 1 KB, flat in reads
    outstanding); with a smaller queue the loss grows with the read size (8 bursts: 2 KB 35.8, 4 KB 40.5 B/clk) where
    the measured loss shrinks to nothing. So the loss is not the DRAM row timing as documented: what remains is a per-read
    cost when consecutive reads of a door change rows (~5-8 AICLK cycles at 512 B-1 KB, hidden from 2 KB), e.g. the
    AXI side (read data returned in order per AXI ID, the read reorder buffer's slots; AXI_IF CFG_AXIRD_ID_REORDER_EN /
    CFG_AXIRD_INTERLEAVE_SEL were not dumped). NOT priced; the next probe is the same conf / ctrl pattern with per-read
    landing stamps (in-order blocking would show as conf reads landing in bursts behind the row switches).
  - **Per-read landings under row conflicts** (exabox 270241, p03t06 die 0; `cmo_ql.py` mode 10 = per-read landing
    stamps in completion order, one transaction id per read in flight; `mk_cmoq2.py`, `cmoq2_an.py`, `cmoq2_bank.py`; the
    dump adds AXI_IF CFG_AXIRD_ID_REORDER_EN = 1 and CFG_AXIRD_INTERLEAVE_SEL = 0 (read data may return out of order
    across AXI IDs, but a multibeat read, once started, runs to its last beat), MPFE starve timeouts 0). The rates repeat
    270197 (conf 512 B 21-22, 1 KB 34-36, 2 KB 46-47 B/clk; ctrl 29 / 47 / 47). Each reader's reads land in issue order
    (8 / 8 readers from 1 KB; 6-7 / 8 at 512 B). The door's landing sequence alternates rows: runs of 1-2 reads of one row
    (the controller does not group the 4 readers' reads of a shared 8 KB row). Consecutive landings whose reads sit in
    the same GDDR bank on another row are 7-21 % of the pairs, and their landing gap is not longer than the other pairs':
    the loss is spread over every read, not a stall at each conflict. Mechanism not identified; no term derived. The
    measured extra per read of this pattern (conf vs ctrl) is +5.7 / +8.1 / +0.7 AICLK cycles at 512 B / 1 KB / 2 KB.
  - **The unit: GDDR-side (GB/s), settled** (exabox 270143, bh-glx-110-a09u20 chip 0, 75 W; ff1_8b M 2048 fp32 L1, the
    same 24-program plan (pcn 12 ibw 2 1 x 4, transposed, 110 cores) in place and prepared; zones with the round-4
    sampling patch). The chip's controller CSRs are identical to QB2's (same timings, refresh period 3700 CK = 1.9 us at
    16 Gb/s). The in-place programs of the last (short) M chunk run a 2,499-2,500-cycle block with compute waiting on
    in1 (C_WAIT1 ~2,000), each N chunk's strips in two or three banks with one bank's full 56 columns: 121.9 KB per bank
    per block = 48.7 B/AICLK through one door, above the 47.1 B/AICLK a NoC-side limit would allow even without the
    column FIFO. The calls' device cycles over their sustained time put the clock at 1.18-1.26 GHz, where the GDDR
    channel (63.3 GB/s x door_hol_frac) gives 2,490-2,650 cycles. The door rate is the GDDR6 channel's (16 Gb/s x 32
    bits, its own clock), as `_noc.CH_GBPS` / `ch_bclk(f)` already price it; no change.
  - **gdn_inproj M 512 DRAM prepared, Galaxy chip 22, steady state** (same job; every 4th K block sampled, 40 blocks).
    Old (12 x 8, pcn 11, 1 x 1): block 2,205 cycles; new (11 x 8, pcn 12, 1 x 2): 2,258 (chip 0, where both planners
    pick 11 x 8: 2,266-2,270). Both are in1-delivery-bound in steady state: compute waits on in1 418 (old) / 696 (new)
    cycles a block; the in0 senders prefetch 60-80 % of blocks and wait on their receivers (I0_RECV ~1,150 new);
    the early-block in0 read stalls seen in 269774 were start-up. The same 532 KB of strips a block reach the 12 row-0
    readers at 245 B/clk and the 11 at 239 B/clk; R0_BCLK (_noc.Sim, row-0 aggregate cap) has entries up to 11 readers
    (240.2), so a 12-reader grid is priced at the 11-reader cap. The price (stand-in 75 W contour, at 0.8 GHz): new
    2,217 a block (its in1 block time), old 2,052 (compute-bound: the simulated in1 stream's read-ahead lead keeps old
    compute-bound through most of its 40 blocks although its in1 block time is 2,217; measured old is in1-bound from
    block 4). Clocks 0.82-0.84 GHz (program cycles over sustained time). NOT priced: the 12-reader R0_BCLK entry
    (_noc.Sim at n = 12) and the in1 lead of the 2D simulation for short programs are the two terms; gdn passes vs tt
    (0.924) and stays off the release path.
- **Round 5: the two 2D defects named for gdn (no device job).**
  - **R0_BCLK extended to 12-14 readers, derived as before.** fp_model/pf/simtab.py's _noc.Sim (2 KB pages in
    mm2d_in0_sender's order, C_ISS in0_amm, 48 outstanding, block 96) on the die of the first n columns of
    PHYS_TENSIX_COLS (as the default 11-column die is for n <= 11; the rerun reproduces 1..11 exactly): 241.0 / 238.2 /
    249.8 B/clk at 12 / 13 / 14 (`_cost2d.R0_BCLK` = C++ `R0_BCLK`). Check: on chip 22's own columns the Sim gives 241.3
    (11 readers) / 241.7 (12); the device delivered 239 / 245 (270143). The Sim does not separate the two grids the way
    the device does (+0.2 % vs +2.5 %), so the extension leaves gdn as it was.
  - **The "in1 lead" was not a bookkeeping error.** The per-block trace of `simulate` (gdn chip 22, 0.8 GHz) shows the
    reported `period` term is the median of the C_end steps, which alternate 2,052 / ~2,950 cycles: the in0 sender's
    prefetch condition holds every other block, so A (in0 ready) binds 22 of 29 mid blocks. The mean step is 2,290
    (old) / 2,296 (new), and the totals use the full recursion, not `period` (a reported term only; no price reads
    it). Measured (270143): old 2,205, new 2,258, both in1-bound with the in0 senders mostly prefetching (60-80 % of
    sampled blocks) and waiting on their receivers. So the 2D recursion makes these two programs in0-chain-bound where
    the device is in1-delivery-bound; open (the in0 prefetch decision against the kernel's two-slot reservable check).
  - **Why chip 22 ranks new ahead.** At a fixed 0.8 GHz the CMO price ranks old ahead (130.54 vs 132.35 us, stand-in
    75 W contour). With the clock solved, new gets the higher AICLK (1.046 vs 1.009 GHz: fewer cores, less activity)
    and ranks ahead; measured, both ran 0.82-0.84 GHz (old 0.837, new 0.819). The C++ planner's margin on chip 22 was
    0.53 us (132.06 vs 131.53 under CMO=0); CMO's 1 x 1 compute (2,052 a block: 22 subblocks x the 1-tile pack 86,
    + c_blk 60 + C_NOCW 100) adds 0.64 us to old at 0.8 GHz, and the probe measured old's compute at 2,008 (round 2):
    the flip sits inside the pack table's 2 % and the clock solve. gdn passes vs tt (0.924); not changed.
  - **_pyref pick diff, 1434 signatures, R0_BCLK 1..14 vs round 4:** QB2 grid 0 moved, 0 prices > 0.1 %; Galaxy
    grid (stand-in 75 W contour) 3 moved, each a near-tie (<= 0.01 %): ff2_70b_tp8 M 4096 L1 (pcm 7 -> 6, 874.76 ->
    874.69 us), k512 M 256 DRAM (1 x 1 -> 1 x 4, 19.66 -> 19.65), lmh_odd M 4096 L1 (pcm 7 -> 6, 975.08 -> 975.01);
    37 prices fall 0.1-0.3 % (12-column grids). No measured data for those three.
- **Round 3: gdn_inproj M 512 Galaxy chip 1, NOT priced.** Bank occupancy (exabox 269774 zones, chip 22): with Kt = 80
  (Kt % 8 == 0) a block's 32 activation pages sit in 2 banks (16 each, 1,598 cycles at the door's 20.5 B/clk: the
  price's blk_in0_rd); the strips put 831-889 cycles of in1 on every bank. Old (12 x 8, pcn 11) and new (11 x 8, pcn 12)
  load each bank within 8 cycles a block of each other, so the occupancy cannot carry the measured 102-cycle period
  difference (2,330 vs 2,228). Serializing in1 and in0 at the two in0 banks (FIFO, no overlap) gives 2,429 / 2,437,
  above both measured periods (old by 9 %), so the two streams overlap there and a price would need their overlap
  share, which these zones do not give. What differs is which chain binds: old's in0 sender waits on its receivers
  (I0_RECV ~1,100, its reads prefetched: I0_READ 61), new's on its reads (I0_READ 600-1,000). A Galaxy run with the
  steady-state markers (in0 issue / landing and in1 issue stamps per block) is the next step; not run.
- **Parity** (sandbox, `cmo_parity.sh` = ntp_parity.sh on this tree; traces regenerated from _pyref): il cost replay
  3495 / 3495 bit-exact; programs + call path QB2 grid GREEN (1340 identical; 960 + 350 + 24); call path Galaxy grid
  GREEN (1434); cost replay 25665 / 25665 GREEN (25660 at ntp: choose's branch and bound visits 5 more calls); die p01t06
  programs + call path GREEN.

### 2.36 Fast planning: the planner's own time (PSF, 2026-12-11)

Goal: a whole shape's plan in about 10 ms cold on one thread for every non-il shape of the release suite, each
candidate still priced from first principles. Measured offline (no device): the planner's model files built on a Mac
against stub headers and timed over the suite's 332 runs (`cost::plan_call` / `l1s_choice`, cold = the first call in
the process; QB2 p03t06 d0 and Galaxy geometries; 10 runs in parallel, one thread each). Harness:
`scratchpad/psf` of the PSF session (`pharn.cpp`, `run.sh`, `cmp.py`; the audit's `psa` copied). Every step's check:
each run's pick printed in full (mode, P / cs / ks / variant, every 2D chunk's configuration, the 1D configuration) with
its price and every chunk's price and clock as exact hex floats, compared with the step before. "il" below = the 22
runs whose 1D il read prices run (`il_applies()`: il weights and in-place weights with Nt % 8 == 0); out of scope here
(il_req.hpp, the il path of cost1d.cpp and the il clock belong to the ILFAST work).

| step | non-il median / p90 / max (ms) | il median / p90 / max (ms) | picks and prices |
|---|---|---|---|
| base (ILFAST 8280e9a) | 232 / 1395 / 5027 | 6549 / 33131 / 146678 | - |
| 1 out_write_loads | 193 / 873 / 3021 | (not rerun) | bit-identical, 310 non-il runs |
| 2 grid branch and bound | 83 / 199 / 660 | 6539 / 31446 / 142304 | bit-identical, 332 runs |
| 3 channel rates (rule R) | 22 / 96 / 449 | 6185 / 30629 / 142060 | same picks (332); price changed on 67 + 2 runs, <= 3.6e-5 |
| 4 closed-form clock (bounds) | 22 / 87 / 261 | (as 3) | same picks (332); 86 + 2 runs moved <= 1.0e-6 |
| after 4: exact speedups (layout memo, credit caps, entry cache) | 15 / 85 / 259 (one run at a time: 14 / 78 / 242) | 6494 / 30774 / 140791 | bit-identical to 4 (332) |

**Step 1, `cost2d::out_write_loads` (exact).** It was a static `std::map` keyed by a tuple holding the die's column
vector, under a mutex. Most of its time was not the lookup but its misses: one per (chunk shape, pcm, pcn), each
walking every output tile and building `noc::route` vectors into `std::map<Link, ...>` (about 100 us on a 4k-row
shape; 15k misses on l70_ff2_p4k). Now: the key is two packed words (16-bit tile counts and a per-thread geometry id
for the column map), the memo thread-local (no lock), and a miss is computed from dense arrays: a block's pages per
bank are its rows' residues x its columns' residues mod 8, each route is one run of x hops and one run of y hops added
to cyclic difference arrays, the last hop being the eject page. Integer counts, so the loads are the same exactly
(checked against the map version on 13k random keys, and the suite's picks bit-identical).

**Step 2, the 2D chooser as an exact branch and bound (C(ii)/(iii)).** `choose` priced the candidates in the order of
their unclocked bound (stable: ties in `candidates()` order), stopping at the first bounded at or above `best x (1 +
TIE)` (or the caller's bound), skipping those whose clocked bound is above it. The same order and the same skips, with
far fewer bounds computed:
- A *grid* is one (orientation, output blocks per core, gy, gx) of `candidates()`: pcm, pcn and the cores are fixed,
  the K block, subblock, sender and read-ahead vary. `grids_of` / `grid_cfgs` enumerate exactly as `candidates()` did
  (which is now their concatenation), so a configuration's place is (its grid's order, its index in the grid).
- The grid bound `grid_lb` takes every term of `lower_bound`'s `span_at` that does not depend on what varies inside a
  grid, each at its least over it (compute at the least pair cycles over the grid's subblocks at the largest K block,
  the in1 column link and row-0 aggregate per K row, the column multicast, the in0 pages at bank balance 1, ...). All
  terms are a + b / f with a, b >= 0, so it holds at any AICLK: unclocked at F_MAX, and clocked at the clock of the
  grid's least TDP activity (busy's least over the grid: u duty_k(c / u) is piecewise linear in u, least at u_lo or a
  duty knot), solved as `lower_bound` solves it and lowered by the bisection's own tolerance (3e-4).
- One `ChunkState` per chunk shape (mt, nt, n0) per `plan`: shared by min_lb, the split pruning and every `choose` on
  it, so each candidate is bounded once (before: twice per chunk shape, plus once more in every `choose`).
- A chooser's walk merges the expanded grids' sorted candidates; a grid is expanded only when its bound reaches the
  walk's front, and passed over unexpanded when its clocked bound is at or above the threshold (all of its candidates
  would be skipped; removing skipped candidates moves neither what is priced nor where the loop stops). The threshold
  can rise (a tie-band pick with the better preference): passed grids then come back from the walk's position on.
- A split is rejected from the grid bounds' sum first (<= the sum of min_lb: the same rejection) before any of its
  chunk shapes is bounded.
- Exact speedups of `lower_bound` itself: the in1 block's strip shape and door requests prepared once per
  configuration (the clocked bisection re-evaluated them 13 times), `in0_bank_balance` memoised, the CMO hook read
  once per `debug::set` generation (it was a locked map lookup per pair-cycles call), `door_hol_frac` behind a
  per-thread copy of its memo.
Checks: in a check build every grid's two bounds were compared with every configuration's two bounds over the whole
non-il suite (no violation; the bounds are on average 0.78 / 0.82 of the configurations'); picks and prices
bit-identical on all 332 runs. l70_ff2_p4k (Galaxy, prepared): 5.03 s -> 0.12 s, 568k bounds -> 18k.

**Step 3, the weight responses' channel rates (D).** `channel_rates` (BANDS: every lower bound and every simulated
clock) shared the weight responses' NoC links by `noc::portfair`, a damped fixed point (r <- (r + offer) / 2, 40
rounds, 1e-3 B/clk): 2.6 ms a call, about 80 % of a BANDS decode shape's planning. Now `noc::rule_r`, the measured
merge rule R (DESIGN.md 2.33, IBW-1 round 10, row probe exabox 270148): every router output serves its active input
ports by flit-level round robin, so a link's capacity is water-filled over its input ports (a port gets at most what
arrives on it; what it cannot use goes to the others) and a port's grant is split over its flows in proportion to the
rates they arrive with: a port's flows keep their upstream shares downstream. Walked link by link along the routes
from the flows' demands (the channel pseudo-link first: its one port splits the channel equally); on the torus a link
can lie downstream of itself through other flows (row 11 below), so the walk repeats until no rate changes (rates
only fall; it settles in a few passes). Memoised per thread on (NoC, every reader's bank and physical core in order,
the channel cap at 1/256 B/clk): the lower bound, the clock iterations at the same clock and every variant on the same
readers share one walk. The standing request queues (ISR-6 `standing_requests`, `door_vcs`) and each reader's
response links holding them depend on neither the clock nor the rates: memoised on the readers too.

Why not portfair or max-min. Against portfair at F_MAX and F_MIN on every BANDS plan of the non-il suite (29750 plans
x 3 clocks) the per-bank rates of exact max-min filling differ by more than 0.1 B/clk on 6829 plans (worst 18 B/clk;
portfair run to 4000 rounds gives the same values as at 40, so it had converged). Mechanism: portfair's fixed point is
not unique. Galaxy bias_m32: bank 0's door (0,11) injects its 4 responses where bank 4's 3 responses pass on row 11
(link (0,11)->(1,11), two input ports); the next link (1,11)->(2,11) carries all 7 from one port. Port-fair at the
first link with flow-fair within one port at the second is satisfied by every split with bank 4's total T in [27.43,
32] B/clk: the damped iteration stops at T = 29.17 (fixed by its start and damping, not by a mechanism), max-min
filling gives 27.43 (all 7 at 64 / 7), rule R gives 32 (10.67 per bank-4 flow, 8 per bank-0 flow; bank 4's fourth
reader keeps its channel share 11.74: R is feed-forward, a flow cut downstream does not hand its channel share to
its bank's other flows). What the prices read is min(channel, the bank's summed rate): R and max-min give the same
prices on all 310 non-il runs; against portfair the picks are unchanged on all 332 runs and the price changed on 67 +
2 runs by at most 3.6e-5. Against the measured Galaxy BANDS picks (hrv_glx 263925, sustained, 63 runs): mean log(model / measured) -0.0195,
rms 0.0330 with portfair; -0.0194 / 0.0330 with max-min and with R: neither better nor worse at this data's
resolution (the BANDS prices on it are channel-bound: min(channel, bank sum) is the channel). Not in the BANDS rates:
the held-slot coupling. A flow cut downstream does not free channel share for its bank's other flows (R stays
feed-forward, coordinator 2026-12-11): its responses back up in the door's NIU and hold door read slots longer
(DOOR_RD = 8, each held until its response tail leaves), so physically the bank's other flows are slowed, the
mechanism IBW measured on the il path (2.33). It does not show on the measured BANDS cases because they are
channel-bound.

**Step 4, the clock in closed form (A), for the bounds.** `clk::curve` turns the contour of one (dtype, fid, dst16)
into linear pieces f = a + b G once (kept per thread until `use_contour` / `apply` change the contour; `clock()`
looked the contour up by string keys on every call). `clk::fixed_clock` solves f = clock(busy / (T(f) 1e3)) for a
period T that is convex and piecewise linear in 1 / f, with busy independent of f: with a monotone contour g(f) =
clock(..) - f falls with f (unique root); on a bracket where T is one line a + b / f (T at the bracket's middle in 1 / f
lies on the chord: convex, so linear on all of it) and the activity on one contour piece, the root solves 1e3 a f^2 +
(1e3 b - 1e3 alpha a - beta busy) f - 1e3 alpha b = 0; otherwise the bracket is split at the piece's end or its
middle. Used by the 2D clocked lower bound (span_at is a max of sums of a + b / f terms: replaces the 12-step
bisection on T), the grid's clocked bound (step 2; its 3e-4 allowance for the configurations' bisection dropped) and
the BANDS lower bound; a contour that is not monotone keeps the bisection. Check, every 2D configuration's clocked
bound in the non-il suite (all grids expanded in the check build): T* within the bisection's own bracket [lo, lo +
(h(T0) - T0) / 4096] every time, the largest moves |dT| / T 1.3e-4 and |df| / f 3.1e-4; the grid bounds still below
every configuration's. Picks unchanged on all 332 runs; prices move only through the estimate's starting clock (the
bound's clock is its lower bracket end): 86 non-il runs by at most 1.0e-6, 2 il runs by 2.5e-10. No TIE flip.
Not done: the estimates' clocks. `cost2d::estimate`, `cost::estimate_plan` and the 1D estimate still run
`solve_clock` over their simulations (2D: 2-12 simulations per estimate with the rho loop): their T(f) is a max-plus
recursion with mins and branches, not a known max of a + b / f terms, until step 5 replaces it by a closed form; then
`fixed_clock` applies unchanged.
Also exact in this step: door_kresp's sampled port-fair solve (`pf_cons`) on dense per-flow arrays instead of a
std::map per round (49 layouts on Galaxy q27_qkvg_p128 4.6 -> about 1.5 ms each), and the grid bounds without string
copies (the duty knots once per chunk shape).

**After step 4: exact speedups, and steps 5 and 6 not done (PSF, 2026-12-11).** Exact (bit-identical on the suite):
- `bands::layout` memoised per thread on everything it reads of the weight (grid, tile bytes, pairs, strips, NoC
  coordinates, readers) and its arguments: it was called 129 times per BANDS shape (build, variants, shape5) at 155 us;
  BANDS decode shapes about 21 -> 15 ms.
- The ISR-6 credit loop's per-stream-point rate cap precomputed per reader geometry (independent of clock and rates).
- A 2D configuration's clocked bound and estimate kept on its ChunkState entry: a later choose on the same chunk
  shape (a larger bound) reads them.
Not done:
- Step 5 (B, E, G): the 2D `simulate` (with its rho loop and JUMP), BANDS `Sim::run` and the 1D strip simulation are
  still in the planning path, so the estimates' clocks still iterate them (`solve_clock`). After the steps above the
  2D simulation is the largest remaining cost (about a third of the non-il suite's planning time; the largest 2D
  shapes run 1-3k estimates of 2-12 simulations each), the BANDS simulation and channel rates most of a BANDS shape's
  remaining 10-15 ms. door_kresp's analytic expectation F was not written: no definition of F was found in DESIGN or
  the fp_model notes, and an exact expectation over the coupled doors' K_RESP = 2 active sets is a product over
  all coupled doors' pairs (most layouts couple all 8); its Monte Carlo now costs about 1.5 ms per layout and clock.
- Step 6 (lazy BANDS build): not done as such; `build` itself got cheaper (the layout memo: about 380 -> 100 us).

portfair is kept for other callers, its iteration rewritten without per-flow allocations (bit-identical on all 29750
plans); `noc::maxmin_fill` is kept as the comparison. The rates as a closed form in the channel cap (rate_r = min(a_r
chb, b_r LINK_B)) were not built: the memo on the quantised cap already serves the lower bound and every variant.

**Step 5 (in progress): the 2D estimate's schedule in closed form (PSF, 2026-12-11).** Not yet in the planning path:
`estimate` still runs `simulate`; the closed form below is compiled only with `AMM_2D_SCHED` (the check harness).
- `blk_consts`: simulate's f- and rho-dependent setup as one struct; simulate reads it (bit-identical on all 332 runs).
- `step<T>`: simulate's loop body once, as a template. Numerically (double) it is the block equations. Symbolically
  (TV: a value and its max-plus form max_i (x_i + w_i) over the 20 time components of the state between blocks: the
  senders' RISC / stream / read-ahead times, the last three C_end / Cs_end, the last two multicast windows' starts, the
  read segments' landings) one middle block gives the period matrix M, x' = M x, its choices (branches, the
  non-max-plus terms) taken at the state it starts from.
- `sched`: the fill (blocks 0 .. max(nslot0, nslot1), the slots' first gates) and the last block by their equations;
  the middle by M: Howard's policy iteration (exact, finite) gives the cycle mean lam and a critical cycle (length L);
  the state after n middle blocks is the spectral projection x_i = alpha + h_i + n lam, alpha = max_j (x0_j + g_j),
  h / g the longest paths of M - lam from / to the critical node (for L > 1 the same on M^L, over the cycle's nodes,
  and the n mod L blocks left by the equations). The writer loop over the last block's subblocks in closed form
  (avail_j, wr_j are maxima of lines in j: largest at j = 0 or nsub - 1).
- Consistency: M is retaken at the projected state until a steady block there makes the same choices and keeps the
  structure (period 1). A sender whose choice keeps flipping (the in0 prefetch, IN1_EARLY) is slot-regulated: when it
  is not the bottleneck the others set lam and it keeps pace by mixing its choices, so lam is the always-policy's.
Check (non-il suite, every simulate call of estimate also priced by sched at its f and rho, 1.05M calls): sched with
every block by the equations equals simulate except where simulate's JUMP fired (5 % of calls, <= 2e-4: JUMP's own
extrapolation); projected: consistent period-1 cases span rms |log| 0.27 % (no prefetch) / 0.06 % (prefetch); all
0.71 %. Estimate level (sched in simulate's place, same rho loop and clock solve): 190 2D shapes, median top-10 rms
0.10 %, 28 shapes above 0.5 %. Open: the in0 prefetch's mixed regime when in0 is the bottleneck (its choices form a
balanced sequence, a prefetch every few blocks: lam is the mix's, not the always-policy's) and rho there.
- Mechanisms 1 and 2 (PF4's m, the RX_S cross terms), exact: in a steady period the window period is lam, so m(lam) =
  min(r d1 / (lam - r) (lam > 1.25 r, else r), r, ovP) and x(lam) = K min(1, wl / lam) (K = rx_s0 mc0 with wl the in1
  window, or rx_s1 mc1 with wl the in0 window). The symbolic step carries, per matrix entry, how many m and x terms lie
  on its path, so a critical cycle's equation is L lam = W0 + n_m m(lam) + n_x x(lam). Both terms are non-increasing in
  lam, so the max cycle mean Lam(lam) is, and lam = Lam(lam) has one root, the largest of the cycles' own roots. On
  each piece of the two mins the cycle's equation is linear, quadratic or cubic (both terms rational: L l^3 - (L r +
  C) l^2 + (C r - A - B) l + B r = 0, trigonometric / Cardano roots). From Lam(inf) (a lower bound), each critical
  cycle's root is <= lam*, so lam rises through them to lam* in finitely many steps. Before this the terms were read at
  a non-steady window period (a period-4 case: lam 1.359 against the simulated 1.4306, now 1.4306). Check: the
  free-policy inconsistent cases without prefetch fell from 141k to 98 calls; consistent cases' span rms 0.23 %.
- Open, mechanism 4 (the in0 prefetch's limit cycle), not closed. With in0 the bottleneck the choices are not a mix
  of two per-block costs: a rate balance (the prefetch fraction where in0's rate meets compute's) gives the
  always-policy's lam, which is low. Case (Mt 16, Kt 128, Nt 64, pcm 2, pcn 6, ibw 8, fp32 in0, f 1.35): t_blk 2.448,
  the in0 stream n tp 2.368 per block. While it prefetches, in0's stream outruns compute, and its check time's margin
  over the slot-free time Cs_end[k-2] falls by t_blk - n tp = 0.080 per block. Once it is negative the kernel's
  one-instant check fails. It does not wait: it skips the prefetch, so the next iteration reads two blocks serially
  (busy 4.74), compute stalls by 1.52 and the margin is restored. The orbit: prefetch 1,1,1,0, block
  intervals 2.448 x 3 then 3.97, lam = t_blk + stall / q = 2.83 (q = 4) against 2.448 always-prefetch. Its closed form
  is the orbit length of this margin map, q = 1 + ceil(margin after the catch-up / (t_blk - n tp)), with the stall and
  the restored margin from the catch-up iteration's equations: not yet derived. These cases (the dt_dn / dt_up fp32
  m1024 shapes, pcm 2 pcn 6 ibw 8) carry the estimate-level misses (top-10 rms up to 1.7 %).
- Superseded (2.37): the estimate is no longer a schedule of the simulation; mechanism 4 is a kernel behaviour, and
  the kernel fix (IN0_PFWAIT) removes it. The AMM_2D_SCHED code stays an offline check.

### 2.37 The 2D price as closed formulas; the in0 prefetch waits for its slot (P6, 2026-12-11)

User direction (2026-12-11): pricing a candidate by stepping through its blocks (simulate, or the step 5 max-plus
schedule of §2.36) is not acceptable. Each candidate gets a short calculation from first principles, and it is judged
against device measurements, not against the simulator. Branch `tcheda/automatmul-pf` (from psf 4f41f496377).

**The in0 prefetch (task 1): today's kernel skips it.** `mm2d_in0_sender.cpp` (psf, lines 130-141): with IN0_NSLOT > 2,
right after it issues block k's reads, the sender checks `cb_pages_reservable_at_back(cb_in0, 2 * block_tiles)` once.
If its own slot for block k + 1 is not free at that moment, it skips the prefetch. The next iteration then does
`cb_reserve_back` and reads block k + 1 after block k's multicast and flag, so that read and the multicast run one after
the other. The code comment gives the reason it does not wait: waiting would hold block k's multicast, which the whole
row waits for. That is exactly what simulate models (`own_nxt <= t`). When the sender is slightly faster than compute,
it drifts ahead until the check fails by a few cycles, which gives §2.36's 1,1,1,0 orbit. The prediction is that the
orbit is real.

Fix: debug hook `IN0_PFWAIT=1` (define `IN0_PFWAIT`). It is **off by default**: the define is absent and the program is
today's, bit for bit.
- The one-instant check stays.
- If the check fails, the sender keeps polling its own slot inside two waits: block k's read barrier (the
  `noc_async_read_barrier_with_trid` loop, written out with `ncrisc_noc_read_with_transaction_id_flushed`) and the
  receivers' `sem_s` wait. It issues the prefetch on the first poll that finds the slot free.
- Both waits come before block k's linked multicast opens, so there is no read inside an open link. Everything stays on
  the same RISC and the same NoC, with no new blocking wait.
- If the slot frees only during the multicast, the next iteration reads the block as today.

Why it closes the orbit: in the locked state the own slot frees at C_end(k - 2), while the sender still waits for block
k's reads. That holds because c0 + L0 + issue > t_blk - n tp (0.08 us in the case below). So the prefetch goes out as
soon as compute frees the slot, and the own-slot loop becomes a plain cycle.

Simulate with this rule (offline lab patch `fixsim.py`) gives these results:
- The case of §2.36 (Mt 16, Kt 128, Nt 64, pcm 2, pcn 6, ibw 8, fp32 in0) at 0.8 GHz: 83.84 -> 80.10 us, identical to
  the closed form below (80.10).
- At QB2 clocks: dt_dn fp32 -2.2 %, dt_up fp32 -3.8 %.
- bf16 in0 and ibw 4 do not move.

The device A/B is written but not run, because the TTOP sandbox was down:
- Location: `fp_model/pf/` (`pf_cases.json` holds the pre-registered predictions; `pf_ab.py`, `pf_ab.sh`, `pf_an.py`).
- Cases: dt_dn and dt_up fp32 at M 1024, as two Mt 16 chunks with pcm 2, pcn 6, ibw 8, sub (1, 2), amm, read-ahead.
  Controls: dn with bf16 in0, and dn fp32 with ibw 4.
- Pass criteria: bad cases B/A - 1 in [-5 %, -1 %], with B faster in every interleaved pair. Controls |B/A - 1| < 0.5 %.
- Hang guard: timeout -s KILL 600 per case and `tt-smi -r all` at once, never reading a hung die. Two kills stop the job.

The closed form below assumes this fixed prefetch.

**The closed form (task 2): `simple_span`, `simple_at`, `estimate`.** The 2D program is a set of loops that each run
once per K block. Each loop's cycle mean is an explicit sum of per-block terms (the `blk_consts` quantities: t_blk; the
in0 page time tp, issue `ipg`, latency L0, multicast d; the in1 block read rd1, its own floor rd1_own, issue iss1,
multicast window w1, PF4's m). The steady period is lam = max over the loops:
- compute: t_blk (+ the reload once per output block);
- in0, with prefetch: the stream n tp; the RISC, issue_next + d + loop; the issue paced by the request queue,
  (n - min(npre, Q)) tp + d + loop + c0 + L0; block k's barrier to k + 2's read, (d + loop + c0 + L0 + n tp) / 2; the
  split rest after the flag, d + pkt + c0 + L0 + nrest tp;
- in0, no prefetch: read then multicast, max(issue, c0 + L0 + n tp) + d + loop;
- in1, read-ahead: the stream rd1; the RISC, iss1 + m + w1; the pacing, m + w1 + L1 + rd1_own - q1 rd1; the two-block
  path, (m + w1 + L1 + rd1_own) / 2. No read-ahead: max(iss1, L1 + rd1) + m + w1;
- the slot loops, (t_blk + chain) / nslot: own in0 slot, its read + multicast (the sender's own compute does not wait
  for its flag); receivers' slots, sem + d + fl0; in1 slot, L1 + rd1(_own) + m + w1 + fl1;
- with nob > 1, the writer of an output block before the next one's last K block.

The terms that depend on lam are PF4's m(lam) and the RX_S cross terms rx x min(1, window / lam). Both are
non-increasing in lam, so lam = Lam(lam) has exactly one root, found by regula falsi (Illinois) on [Lam(inf),
Lam(Lam(inf))], usually in 2-5 evaluations of about 50 flops. The in0 multicast's slowdown by the next block's pages
landing during it (MC_RESP_PG) is read once from where the issue returns: pend = the pages landing after t_end + res.

Times, as max-plus over independent chains:
- Each chain delivers its first block: the fill max(A0, B0) for compute; A0 or B0 for the senders' own loops, each
  from its first-block equations.
- A slot loop (nslot s, mean mu) gates block k on block k - s. The first s blocks run at compute's pace, so the last
  block ends at fill + (j0 + 1) t_blk + (n - 1 - j0) mu, with j0 = (n - 1) mod s.
- Each chain then delivers one block per its own period, and its last block after its last interval. The last
  iteration issues no next block: in0's last interval is max(d + loop, c0 + L0 + n tp - iss_pre, the rest's path) +
  (d_last - d); if stream-bound it is n tp. in1's last interval is max(w1 + loop, L1 + rd1_own - iss1 - m); if
  stream-bound it is rd1 - m.
- C_last = the latest of: each chain's F + (n - 2) lam_c + max(last_c, t_blk) + t_blk + reload, and the slot loops'
  bounds.
- The writer's tail over the last block's subblocks is in closed form (the maxima of lines in j, at j = 0 or nsub - 1).
- out_door is as before.
- rho (IN0_CONC) is the rows' read duty, busy0 / (last_start - d - fl0). It is iterated to 0.01 like the estimate's rho
  loop, a few closed-form rounds.
- The clock is `clk::solve_clock` on T(f), as before (5e-4).

The f-independent part of blk_consts is built once per configuration (`blk_pre`: shapes, cycle counts, In1Pre, resp
overlap, writer and door cycles). `blk_at(pre, f, rho)` is a handful of divisions, with the same operations in the same
order, so simulate under `2D_SIM=1` is bit-identical to psf on all 310 non-il runs. No matrices and no stepping. The
simulation remains in the tree behind debug hook `2D_SIM=1` (A/B only, an offline tool).

**Judged on device data** (the same configuration priced both ways: the planner's pick, or the probe's forced spec;
tools in `fp_model/pf/tools`: `meas_ev.py`, `probe_ev.py`, the harness `pev.cpp`, `ev.sh`):

| set | n | simulate mean / rms log(model/meas) | closed form mean / rms |
|---|---|---|---|
| hrv_glx 263925 (nat + cmpA, 83 non-il + 3 il runs), 2D picks | 86 | +0.0111 / 0.0486 | +0.0110 / 0.0489 |
| isr7 probes (z1 e1 t1 x1 a1 b1 w1 v2 glx; q2 q4 q3 qb2), forced specs | 203 | -0.0722 / 0.1028 | -0.0722 / 0.1027 |
| of them Galaxy / QB2 | 125 / 78 | -0.0896 / 0.1103, -0.0442 / 0.0894 | -0.0895 / 0.1101, -0.0443 / 0.0894 |
| pairwise order, distinct configs of one shape, measured apart by >= 0.3 % | 36 pairs | 30 agree | 30 agree |

The two models agree to within 0.2 % on 83 of the 86 hrv runs. The other three runs are short programs (4-8 K blocks):
ws_p512 x2 and tra_m128_k4096, where the closed form is 0.3-0.6 % faster than simulate. That costs +0.0003 hrv rms.
Missing term: a startup transient that simulate has and the closed form does not. Simulate stalls a block early:
tra_m128's in1 read-ahead delivers its block 2 0.18 us after compute needs it, and ws_p512's own-slot cycle runs
through the row's B gate. The closed form runs each chain at its steady period from its first block. The large
misses are shared by both models, so they are not from this change:
- ws_p512, -11 to -15 %: the in0 reads from the width-sharded input's two shard cores; `in0_shard_cap`'s port rate is
  too fast.
- l70_ff1_p2k, +18 %, and w32_m1024, +10 %: compute-bound picks priced slow.
- The Galaxy probes, about -9 % on average.

**Picks and time** (the release suite on the Mac against stub headers, cold plan):
- Non-il: 3 picks moved of 310: q27_gateup_p4k prep, a tie at the same price; and ws_p512 on QB2 ×2, which is not
  measured on device. Prices moved on 163 runs by at most 0.43 %.
- The 22 il runs: 1 pick moved (tra_m128_k4096 inplace on QB2, not measured), prices on 5 more by at most 0.57 %.
- Every other Galaxy pick is unchanged, so it still beats tt as measured (hrv_glx 263925 is Galaxy only). The one
  Galaxy move, q27_gateup_p4k prep, is priced 1306 us against tt's measured best of 1876 us. The QB2 moves are not
  measured.
- One thread, non-il median / p90 / max: 14.8 / 79 / 246 ms (psf) -> 10.3 / 30 / 135 ms (9.9 / 31 / 133 in a second run).
- Per 2D estimate: 46 us (simulate with its rho loop and clock solve) -> about 7 us.
- What remains is the branch and bound's bounds: the 2D lower_bound (now about 0.7 us a call, 1.4M calls over the
  suite), grid_lb and out_write_loads' memo lookups, about 40 % of the suite. The 1D door_kresp is about 10 %.
- In1Pre is now memoised per thread in the lower bound. It was rebuilt on every call; the values are identical
  (310/310 bit-identical).

Next: the bounds from a per-grid prep, as blk_pre does for the estimate. The device A/B of IN0_PFWAIT is still to run;
if the kernel fix is not taken, the closed form must model the skip orbit.

### 2.38 Planning in about 10 ms: the bounds, BANDS and the 1D strip as closed forms (P7, 2026-12-11)

Goal (coordinator, from the user's direction of 2026-12-11): every non-il shape of the release suite planned in about
10 ms at p90, cold, one thread; every candidate's price a short closed-form calculation, judged against device data
(a replacement is no worse than today's model on the measured runs; matching the old simulator is not the bar). Branch
`tcheda/automatmul-pf` (from P6 313e99a7f9f). Harness: `scratchpad/p7` of the P7 session (the P6 harness: `pharn.cpp`,
`run.sh`, `cmp.py`, `pick_cmp.py`, `meas_cmp.py`; plus `modetab.py`, the timing table by the pick's mode, and
`pharn thr=1`, each repetition on a fresh thread so that it is cold, for `sample`-based profiles). Times are the
first plan in the process, 10 runs in parallel, one thread each, on the Mac against stub headers.

| step | 1D median / p90 / max (>10 ms) | BANDS | 2D | all non-il | picks and prices |
|---|---|---|---|---|---|
| base (P6 313e99a7f9f) | 7.3 / 61 / 113 (9 of 22) | 8.0 / 14.8 / 145 (35 of 122) | 14.3 / 44 / 133 (106 of 166) | 9.8 / 36 / 145 (150) | - |
| 1 the 2D bounds from per-grid terms | 5.8 / 56 / 109 (9) | 7.7 / 14.5 / 149 (35) | 5.3 / 17.2 / 118 (40) | 6.9 / 17.2 / 149 (84) | bit-identical, 332 runs |
| 2 BANDS closed form + geometry memo | 5.9 / 81 / 145 (9) * | 7.5 / 13.3 / 152 (27) | 5.3 / 16.4 / 126 (41) | 6.7 / 16.4 / 152 (77) | 310 non-il picks same (85 BANDS prices move <= 2.9 %); il: 2 BANDS variant picks move |

**Step 1, the 2D branch and bound's bounds (exact).** `lower_bound` priced each configuration from scratch: the pair
cycles (string-keyed tables), the writer table (string-keyed), `out_write_cycles` (a memo lookup, its misses a walk of
every output block's routes), the in0 bank balance (a memo, its misses a loop over every row and K column), the in1
strip shape and door requests. 1.4M calls over the suite, about 40 % of its time. Now its terms are kept by what they
depend on (`LbGrid`, one per expanded grid in the `ChunkState`):
- per grid (pcm, pcn, cores; the chunk shape): the output door (`out_write_cycles` x oscale), the writer cycles per
  subblock size, the busy cycles' byte terms;
- per K block (`LbIbw`): nb, the bank balance, the B0 / B1 bytes, the In1Pre, and the clock-dependent stream terms
  (in0 page rate and read time, both multicasts, the in1 block time) at F_MAX;
- per subblock at a K block (`LbSub`): the pair cycles, block, compute and output cycles.
A configuration's unclocked bound is then a few max / plus (`lb_span`), its clocked bound `fixed_clock` over the same
span with the stream terms evaluated at each f (`lb_clocked`). The operations are the same, in the same order, so every
bound is the same double; the public `lower_bound` builds a one-configuration LbGrid.
Other exact changes (each verified bit-identical on the suite):
- `out_write_cycles` / `out_write_pages` read only maxima over the links: a per-thread memo of the two maxima
  (`out_write_sum`) without the sorted per-link list; the walk counts a block's rows and columns by residue class mod
  8 (the columns once per block column) instead of tile by tile.
- `in0_bank_balance`: the loads by residue classes ((r mod 8)(Kt mod 8) + k mod 8), 64 products per K block instead of
  Mt x ibw increments.
- In1Pre: shared (`in1_pre_shared`, a shared_ptr memo) by the bounds and `blk_pre` (it rebuilt one per estimate); the
  door requests' flit floor precomputed and the door rate ch_bclk(f) x door_hol_frac(k) hoisted out of the request
  loop (`door_read_cycles` term by term); `segments_2d` memoised per thread.
- `duty_tab` and `pair_cycles`' 1x1 table: the last (dtype, fid) per thread; the writer tables by index (`w_row`);
  `grid_subs` without sets; the grid bound's duty at the knots once per chunk shape.
- A ChunkState entry's configuration leaves out_px empty (every configuration's is the chunk's; added back for the
  estimate and the pick), and its entries are built in the stable (bound, place) order from a sorted key list.
Checks: picks and prices bit-identical on all 310 non-il runs and all 22 il runs. Device data unchanged by construction
(hrv_glx 263925 BANDS picks: mean log(model / measured) -0.0196, rms 0.0327 over 61 non-il runs; 2D picks +0.0123 /
0.0491 over 83). What the 2D picks' planning still spends (instrumented, 2D-picked runs, 1.87 s): the bounds about a
third (lb_cfg / lb_clocked / grid_lb / out_write_sum / expand), the estimates about a fifth (simple_span, blk_at, the
clock solve), and the 1D planner that runs alongside (door_kresp 12 %). The 2D runs still above 10 ms are the large-M
prefill shapes (l70_ff1_p2k 30-41 ms, l70_ff2_p4k, q27_gateup_p4k / down_p4k 16-25 ms: about 1000 grid expansions and
2000 estimates each) and the p128-p512 shapes whose time is the 1D planner's (q27_down_p256 / o_p512 prep 68-121 ms:
door_kresp and the 1D strip simulation, steps 3 and 4).

**Step 2, BANDS: the per-block recurrences as closed forms (`Sim::closed`).** The setup of `Sim::run` (channel rates,
port phases, first-response latencies, reader classes, multicast resources) and its tails (exchange, epilogue, the
write phase) stay; what replaced `weight_block` / `forward` / `ring_iter` / `res_iter` / `mc_send` and the compute loop:
- **Weight stream** of a reader class: block b done at max(D(b), D(b mod i) + floor(b / i) L), D(b) = the port phases'
  fluid finish of b blocks after the first (`phase_finish(ph, done0, b blk)`, exact for piecewise-constant rates),
  i = min(slots, DEPTH) requests in flight, L the first-response latency (WLAT_NOC; the first fill at L1st0).
- **Forward rounds** (P >= 2), per round j of Gw blocks (a handful): the reader's last block of the round is the later
  of its stream line, the stream resumed after round j - 1's forward (FWD_SERIAL: the RISC forwards before it takes
  the next responses; first block C_RD1 behind it, then its rate), the C_RD1 issue line and, with full slots, the
  previous forward's flush (FWD_FLUSH_ONLY); the forward starts after it and after the previous one (fs_j) and takes
  npart (FWD_CYC 16K + UC_FIX) (fe_j). A partner has the round at max(fs_j + w_j, fe_j) + L_NOC, where w_j is the
  round's time on its busiest NoC0 link: its bytes plus the bytes of the other forwarders' rounds that cross that link
  while it runs, at 64 B/clk, the rounds placed where this closed form puts them (the fixed point of these interval
  equations by two substitutions; it replaces FWD_OVERLAP's previous-clock-iteration intervals, `fwd_iv`). With the
  partners' slots full, round j waits for their compute of round j - slots / Gw: one round's link time, arrival and
  compute per slots / Gw rounds.
- **Activation chunks** of a group: A(ci) = A0 + ci lam (the last partial chunk at its own period). A0: the first
  sender issues its ACT_AHEAD chunks, chunk 0 lands, the multicast starts (PRE / POST, the first ring credits) after
  the groups before it on its multicast resource. lam: the latest of the multicast plus POST, the shared resource's
  load per chunk index, the senders' page landing / S, the single sender's loop (issue return, loop top, the next
  chunk's issue, PRE) or, with S > 1, every sender's wait for each chunk, and the ring credits after the previous
  multicast (VALID_LAST / VALID_FIRST, MEMB_CRED, CRED_RET(1), CRED_RECV n, CRED_SEEN). MC_STARVE: a group's chunk waits
  for its starving groups' chunk ci + ahead.
- **Ring** (Da < NB): chunk k >= ring_c also arrives delta after the group's compute of chunk k - ring_c (credit or
  the senders' read-ahead landing, then the multicast); the chunks after k follow at lam; taken over the last ring_c
  chunks. Two passes: the ring term reads the members' compute from the first pass.
- **Compute** of a member in windows of `step` blocks (KCB when spilling): its end at window w is max_j (X_j + the
  compute of windows j..w), X_j = the later of its activation chunk and its weight block (the stream, the forward
  round, or the partner's round), taken at the steps' first and last windows (chunks, rounds), the port-phase breaks and
  the ends; with slots < NB the slot loop (L + a window's compute) per slots / step windows from the first window.
- The busy cycles and multicast bytes in closed form; the forwarders' `done[NB - 1]`, the last chunk's arrival and
  the members' compute ends hand over to the unchanged tails.
The simulation stays behind debug hook `BANDS_SIM=1` (an offline reference; `pharn bsim=1`): with it the suite's
picks and prices are bit-identical to the base.

Same plan, same clock (`BAB=1` lab patch: every BANDS estimate of the suite priced at its solved clock by both, each
from a fresh plan over four passes), closed / simulation - 1:

| regime | n | mean | rms | min / max |
|---|---|---|---|---|
| P1 ks1, activation resident | 331 | -0.0000 | 0.0002 | -0.0019 / 0 |
| P1 ks2-3 (spill), resident | 275 | +0.0008 | 0.0050 | -0.0014 / +0.039 |
| P1 ring | 35 | -0.010 | 0.035 | -0.15 / +0.042 |
| P2 resident / ring | 33 / 13 | -0.012 / -0.044 | 0.045 / 0.071 | -0.15 / +0.18 |
| P3 resident / ring | 20 / 8 | -0.057 / +0.003 | 0.064 / 0.011 | -0.088 / +0.017 |
| all | 715 | | 0.019 | |

Judged on the device (hrv_glx 263925, Galaxy, sustained; the runs whose pick is BANDS, 61 non-il): simulation mean
log(model / measured) -0.0196, rms 0.0327; closed form -0.0197, rms 0.0332; pairwise order of runs measured >= 1 %
apart 1702 / 1727 for both. 58 of the 61 move by less than 0.3 %; the three P2 prefill runs carry the difference:
notra_m128_k4096 prep -0.001 -> +0.019, q27_inproj_p128 prep -0.019 -> -0.034, q27_qkvg_p128 prep -0.047 -> -0.053.
So the closed form is slightly worse on this data (+0.0005 rms), on the forwarding (P >= 2) plans only. Missing
mechanisms, named, not fitted:
- the forward rounds' link sharing as the simulation's clock iterations grow it (FWD_OVERLAP reads the previous
  iteration's round intervals, so a round's window feeds back into the next iteration's overlap; at a fixed clock with
  fresh state the simulation's P2 prices differ from its own estimates by up to 7 %): the closed form takes the
  equations' fixed point, which sits below on the P3 resident plans (-6 %) and the q27 P2 rings;
- the ring's credit / read-ahead path when the forward rounds pace the members (the chunk following a ring gate after
  a whole round arrives together): taken as the gate plus the line period over the last ring_c chunks;
- notra_m128_k4096's aside variant: at the same clock the closed form is 4.7 % below the simulation (its partners'
  compute after the last round) yet its solved price is 2 % above the simulation's estimate, which settles at a higher
  clock through the carried door fractions u_b (hysteresis of the iterated state, not a mechanism of the device).
  Settling u_b at each clock (two passes per clock) moves nothing on the measured runs, so it is not taken.
Picks: unchanged on all 310 non-il runs (85 BANDS prices move, at most 2.9 %); every measured pick is the same
configuration, so it still beats tt as measured.
Time: the per-block part was not where BANDS spends: its time is the setup (channel rates with the rule R walk per
clock, standing requests, door VCs), the plan builds and bounds (shape5, layout, build, lower_bound) and the 1D
planner's door_kresp that runs alongside. Exact speedup with it: the die geometry per thread (`geometry_ref`, the last
16 layouts; it was rebuilt by every simulation, bound and VC assignment): BANDS median / p90 8.0 / 14.5 -> 7.5 / 13.3
ms. Not done: the lazy BANDS build (a bound from shape5 and the layout summary that is <= lower_bound for every job
needs the members' widths and the bank shares, which only the layout gives; the obvious shape5-level floor, the
weight bytes over 8 channels, is the same for every job and prunes nothing).
Il runs (22): two BANDS picks change variant: glx notra_m128_k4096 inplace P2 onerect (21.89, measured 21.35) ->
aside (22.08; its prep run picks aside in both and measures 21.67), glx t5120_m128 inplace cs 3 -> cs 2 aside (98.99 ->
98.84, not measured). (* The 1D rows of this and later steps moved with load on the shared Mac, not with the code:
the 1D path is unchanged by step 2.)

**Step 3, the 1D strip simulation: not done.** `cost1d::simulate` (the per-block strip / in0 / writer recurrence and
its strip_hol_cyc / readahead_steal terms) is still in the 1D estimate's clock solve. Steps 2 and 4 took the session.

**Step 4, door_kresp: its origin, and a deterministic price behind a hook (the Monte Carlo stays the default).**
- Origin: the K_RESP door (two responses in flight per door) came with N14 (DESIGN 2.18, "the in-program door"; the
  release commit d26741c9c8c carries it into C++; `git log -S K_RESP` finds nothing earlier in this tree). Its
  measurements: N14 stamps per-door steady block time (`fp_model/n14/door_an.py`, `fluidb2.py`; k cycles): sq4k M=128
  blind doors 0 / 4 4.10 / 3.63 measured, K=2 3.62 / 3.60, fluid 3.26, serial 4.35 / 4.15; gdn_inproj M=256 blind door
  0 8.4 measured, K=2 7.62, fluid 7.38, serial 8.42; near / rows layouts at the channel rate. "Active flows drawn by
  bytes, 32 states" is a stationary stand-in for the queue order, and K=2 is 9-12 % light on blind's gating door (open,
  N14-2). N15 moved it to the program's clock (KRESP_F_STEP grid) and to port-fair on reduced constraints.
- The deterministic form (`AMM_DEBUG KRESP=rr`, `door_kresp_impl`): the readers issue their strip rows in turn, so each
  door's queue round-robins over its readers in reader order and serves K_RESP at a time; with all doors fed by the
  same issue sweep, the doors' active responses at sweep phase s are the first K_RESP queued flows of readers >= s
  (cyclic). Each distinct active set is solved once by rule R (the channel pseudo-link first); a flow's door time is
  its bytes over its rate averaged over the phases it is active in. No random draws, no passes.
- Judged: the hrv_glx 1D picks (n 10): Monte Carlo mean -0.0030 rms 0.0798, round robin +0.0017 / 0.0802 (no better);
  7 suite picks move (glx / qb2 sub84_m32 +4-5 %, glx t5120_m128 +6.7 %, tra_m32 +-1.5 %, sub86o_m32 +1.2 %;
  none of them measured on device), and it is not faster (the sweep has as many phases as readers: rule R solves for
  each distinct set). Missing to decide it: device stamps of the coupled doors in a form the C++ planner can price
  (N14's per-door block times were taken on Python-era configurations; no C++-priced record of those layouts exists
  in `isr7` / `pf`), and the held slots (DOOR_RD = 8 read slots per door, each held until its response's tail leaves:
  a flow cut downstream holds its door's slots longer, which neither form prices). So the Monte Carlo stays the price.

**Where planning time stands after P7, and the next step.** Non-il, one thread, cold: median 6.7 ms, p90 16.4 ms,
77 of 310 runs over 10 ms. Above 10 ms: (a) the p128-p512 prefill shapes, whatever their pick, spend most of their
time in the 1D planner, door_kresp about half and the strip simulation the rest (q27_down_p256 / q27_o_p512 /
ttt8_ff1_p512 prep 64-121 ms on Galaxy); (b) the large-M 2D prefill shapes (l70_ff1_p2k 30-41 ms, l70_ff2_p4k /
q27_gateup_p4k / q27_down_p4k 16-25 ms: about 1000 grid expansions and 2000 closed-form estimates each); (c) BANDS
decode shapes at 12-18 ms, in the channel rates (rule R per clock iteration, standing requests, door VCs) and the plan
builds and bounds. Next, in order: the 1D strip estimate as a closed form (step 3) and door_kresp evaluated once per
layout instead of per clock grid point; the BANDS channel rates as a function of the channel cap (one rule R walk per
plan, not per clock); the lazy BANDS build from the layout summary.

### 2.39 Planning in about 10 ms, continued: door_kresp per layout, the 1D strip and BANDS rates (P8, 2026-12-11)

Goal as 2.38: every non-il shape of the release suite planned in about 10 ms at p90, cold, one thread; every price a
short closed-form calculation, judged against device data (a replacement no worse than today's model on the measured
runs); speed-only changes exact (bit-identical picks and prices). Branch `tcheda/automatmul-pf` (from P7 64103ee6b0c).
Harness: `scratchpad/p8` of the P8 session (P7's: `pharn` with `thr=1`, `run.sh`, `cmp.py`, `pick_cmp.py`,
`modetab.py`, `meas_bands.py`; `profagg2.py`: the instrumented build's per-function time over the runs above a
threshold). Times: the first plan in the process, 10 runs in parallel, one thread each, on the shared Mac against stub
headers (the Mac's load moves them by about 5 %).

| step | 1D median / p90 / max (>10 ms) | BANDS | 2D | all non-il | picks and prices |
|---|---|---|---|---|---|
| base (P7 64103ee6b0c) | 5.6 / 79 / 148 (9 of 22) | 7.2 / 13.5 / 157 (28 of 122) | 5.5 / 16.1 / 120 (41 of 166) | 6.7 / 16.5 / 157 (78) | - |
| a1 door_kresp per layout, portfair_finish dense | 5.8 / 68 / 116 (7) | 7.4 / 13.5 / 109 (27) | 5.4 / 16.0 / 74 (41) | 6.4 / 15.8 / 116 (75) | bit-identical, 310 + 22 runs |

**Step a1, door_kresp: what it depends on, and its clock-free part once per layout (exact).** door_kresp(layout, f)
was memoised per (layout, kresp_clock(f)): a p128-p512 prefill shape calls it for 5-9 layouts at 2-6 clock grid points
each (glx q27_down_p256 prep: 42 calls, 1.3 ms each, 55 of its 130 ms). Its dependence on f:
- the clock enters only through the channel rate chb = CH_GBPS / f (B per AICLK cycle): each bank's channel
  pseudo-link cap[b] = bb / (bb / chb + bq req_occ(bb / bq, chb)) (homogeneous in chb) and t[b] = bank bytes / cap[b];
- the NoC links' capacity is LINK_B = 64 B/clk at every clock. At 0.8 GHz chb is 79 B/clk, at 1.35 GHz 47: the
  channel caps cross the links' over the clock range, so which constraint binds changes with f. The port-fair solve is
  homogeneous only in (caps, LINK_B) together, not in the caps alone, and it is a damped iteration stopped at an
  absolute tolerance. No exact factoring of f out of it exists; it stays per clock grid point.
- Everything else is clock-free: the flows (every strip read of one K row) and their NoC0 routes, the banks' bytes and
  requests, which banks are coupled, the constraints (links with their flows by input port), and the 32 Monte Carlo
  draws. The draws are taken by the flows' weights, which with KRESP_PASSES = 1 are their bytes, not their rates
  (static_assert added). These are now built once per layout (`kresp_prep`, memoised per thread), each draw's reduced
  constraints compiled to dense arrays (the constraint's cap kept symbolic: its bank, or LINK_B); per clock only the
  32 port-fair solves run (`pf_solve`: the same operations in the same order, no allocation). door_kresp on that shape
  55 -> 23 ms.
- `noc::portfair_finish` (the event loop behind `door_fluid`, which the 1D `pref` tie-break reads at 1.35 GHz;
  6.5 ms a call, 2-6 calls on these shapes): the links' ports built once and filtered to the flows still sending at
  each landing (a port's flows keep their order; empty ports and links drop out; neither order moves a value: offers
  are minima, port totals are sorted), and a port's within-share for each of its flows from one sorted copy of its
  rates with the asking flow's value skipped, the water-filling's prefix shared by the port's flows (it was a copy and a
  sort per flow per round). It drops out of the profile (14 ms -> under 1 ms on glx q27_down_p256 prep).
Checks: picks and prices bit-identical on all 310 non-il and all 22 il runs (`cmp.py`: 0 differing). Device data
unchanged by construction.

## 3. Rejected or removed: do not retry

Each row gives the measured reason. "Off" means the code is still in the tree behind a switch.

| Approach | Measured reason | Evidence | State |
|---|---|---|---|
| **VOC wide-N 2D chunks** (`_cost2d.plan` N chunks beyond 4 until a core holds <= 16 columns, `NCH_PCN`) | Before PF's transposed 2D it measured faster on the head (p11t03 mesh: M = 2048 8746.8 -> 8010.0 us with 12 N chunks, M = 1024 4415.0 -> 4094.6 with 5) but slower at M = 512 (2004.3 -> 2069.2); with the transposed orientation the few-chunk plans win (p01t01 single die: M = 2048 4 chunks tr 8126.4 vs 11 chunks 8636.3, M = 1024 3 vs 7 chunks 4414.0 vs 4534.3, M = 512 3 vs 5 chunks 2303.5 vs 2491.6) | §2.20; `fp_model/voc/exa_p4.jsonl`, `exa_p6.jsonl`, `main1_res.jsonl` | Removed (VOC, 2026-11-26) |
| **One-block requests priced for D <= DEPTH weight rings** (R1, `piece = blk`) | Kernel-exact (wstream's piece_end stops each request at the ring's free part), but the request size is not the ring's loss: a resident strip forced to one-block requests runs 64.25 / 65.15 us vs 64.52 with 16 KB pieces (ff1_70b_tp8 M=1, p03t08 / p01t01); priced, it made D 8 2.7 us dearer through request-count round robin and moved picks the wrong way | §2.18 R1; `fp_model/r1/hw` jobs a / 236274 (`R1_WPIECE`) | Not landed |
| **ACT_RA 1 for BANDS** (R1) | Fixes the decode first chunk (ff1 M=1 D 8 64.61) but a multi-chunk resident sender then waits a full landing per chunk: mtp_fc M=128 P2 13.53 -> 14.72 us | §2.18 R1 (p03t08 job b) | 2 landed |
| **MC_RECV_SLOW on resident multicasts only while weights stream** (R1 trial `RECV_WT`) | mtp_fc M=128 P2's chunk 1 left at the linked cost (1.45 k cycles per 64 KB) while its weight readers still streamed; the factor does not apply in situ to astream_out's linked runs, ring or resident | §2.18 R1 | Replaced by `RES_LINKED` |
| **ACT_RA back to 4 for the gdn_inproj M=128 regression** (R2) | Not its cause: ACT_RA 1-4 measure 52.85-52.95 us on the resident plan and 50.47 / 50.48 (RA 2 / 4) on the ring plan; the regression is the plan (R1's tie rule) | §2.18 R2 (p03t08 job a) | Kept 2 |
| **Output gate, global** (R2: every weight reader counts itself at a gate core, which multicasts a go word; DRAM output writes wait for it) | gdn_inproj M=128 bf16 HiFi2 resident 52.94 -> 51.35 but ring 50.47 -> 51.33; HiFi4 59.58 -> 58.01 (ring 57.95); 0.06-0.4 us dearer on ff1_70b M=1, k16k M=32 / 64, gdn M=64, 0.6 on ff1_8b M=256 | §2.18 R2 (job d) | Not landed (code in `fp_model/r2/work/gate_op`) |
| **Output gate, per bank** (R2: 8-bit reader count per bank; a page waits until its bank's readers end) | resident 50.69, ring 50.96 (ring alone 50.47), HiFi4 58.30 (ring 57.95), k16k M=32 41.25 vs 40.87, gdn bf8 M=128 31.98 vs 31.80 | §2.18 R2 (job e) | Not landed; the ring's credit coupling already defers the writes where it wins |
| **Write-interleave tie rule without a ring-length bound** (R2: twin whenever wr_delay > 0) | qkv4k M=128 DRAM 63.40 -> 67.25 us, ff2_70b_tp8 M=64 68.31 -> 69.81 (ring loses by its coupling, R1-2) | §2.18 R2 (job f) | Bounded to rings of <= 3 laps |
| **WR_CHAN delay in the BANDS end alone** (R2, `WR_CHAN_PRICE`) | Prices only BANDS' writes: qkv4k M=128 / ff2_70b_tp8 M=64 DRAM move to 1D, th16 views lose to th32 at M=1 / 8, none measured better | §2.18 R2 | Off until the 1D / 2D models price their writes (§4 R2-1) |
| **One summed semaphore as a multi-phase, multi-source gate** (FusedRS1 R gate, target 2L (k + 1)) | Counts phases, not sources: a fast neighbour's P_{k+1} raise stands in for a slow neighbour's missing P_k, and nothing bounds the lag between a die's two neighbours. Die 3 delayed 200 us: 22 / 24 calls stale on dies 0-2 exactly as predicted; natural 2 / 149 fresh processes | §2.17.X6; `fp_model/x6/res/skew_pre.jsonl`, `nat_pre.jsonl` | Replaced by one gate per source worker (`XRS_GATE_PW`). Any gate with several sources over several phases: one counter per source |
| **Request VCs by a per-program colouring of the door crossing graph (or west {0,1} / east {2,3})** (N9) | Removes request head-of-line waits where doors share a VC (P13: (outstanding - 6.5) x piece time per blocked door, P14: additive, per entry link), but gdn_in M=128 P1c3 DRAM 67.96 -> 75.33 us (+10.8 %) against ff1_8b M=1 c3 -3.6 %, ff2_8b P2 D64 -1.2 %; west / east leaves as many same-VC crossings as bank & 3 offline (5080 vs 5060 over 2320 layouts) | exabox 234433 / 234476; DESIGN §2.18 N9; N10 234689 / 234966: the loss repeats on p02t05 (69.19 -> 76.64 us) and with L1 input (64.37 -> 71.83), not with the readers alone (P15) | Not landed (wstream keeps vc = bank & 3); retry only with the gdn loss explained (§2.18 N10, P17 queued) |
| **Pull-relay** (L1S `gather:pr`, relay groups feeding the sender) | Never faster than the best noswap BANDS (tiny 0 %, compact −4/−9 %); loses at long K: router ks2 +10 %, k16k +38 %, 27B 5120x1024 HiFi4 +180 %. Relay page 107 vs 73-77 cycles isolated. **Correction (P2, 2026-11-24):** the R17 / 11-18 release-vs-rc5 L1 sweep never ran pull-relay. Its L1 track calls `w.plan` + `w.run` (plain BANDS), and pull-relay was reachable only through `automatmul.matmul` (`pr_wins`). The "R17 L1 decode regressions (mtp_fc 1.35x, router 1.23x)" compared two BANDS planners. Re-measured on qb2-120-p02t05 d0 / d1, M = 1, L1 in and out (`fp_model/p1/out/sweep.jsonl`, `var.jsonl`): the release L1 track loses on its NOCSWAP picks (k16k 54.7 vs 39.3 µs, q27 19.2 vs 14.2, router d0 12.6 vs 10.3, shared_fused 7.9 vs 6.3); rc5 loses ff1_70b M=128 (cs2 93.5 vs ks2 75.5). Forced pull-relay (`pr.jsonl`) against the best BANDS: mtp_fc 8.54 (ks2 7.95) vs 7.10, shared_fused 6.30 vs 6.29, router ks2 8.79 vs 7.99, tiny 6.02 vs 6.03, ff1_70b 64.3 vs 64.5, k16k ks1 54.1 / ks2 39.4 vs 39.3, q27 ks1 40.9 / ks2 15.3 vs 14.15. **12 groups (41.8 vs 15.7 µs) is a lockstep convoy:** all relays start together and read the same page sequence (page p in L1 bank p mod 110). Evidence on qb2-120-p01t01, q27 M=8 (`fp_model/p1/out4`, `out5`; `p2_burst.py`): (1) It is device time, not a power-loop step. A burst after 0.5 s idle costs 41.7 µs per call; sustained 41.4. (2) Starting the relays 0-11 x 600 cycles apart (probe kernel `ops/relst600`) cuts the 12-group die to 25.5 µs, although the stagger adds up to 4.9 µs. On the 8-group dies the same stagger only costs (15.6 → 18.7). (3) The device-profiler build alone perturbs the timing enough to give 30.8 µs, and its traced calls show 26-35k cycles (`out2/trpr_*`, analyzer `p2_tran.py`). (4) Link sharing (P1 fluid / `_noc` model) explains only the in-kernel 1.2-1.3x of the de-synchronized run. (5) Open: why 12 relays lock into the convoy and 8 do not. | DM s10.4, s10.12, s16; RB s13-14; NRN 1, 7; L line 435-437; P2 (`fp_model/P1_HANDOVER.md`) | Removed; `gather:pr` raises ValueError. Any multi-reader design over interleaved L1: stagger or rotate each reader's page order |
| **fwd in1 placement** (2D readers in banks' endpoint rows, NoC1 forward to row 0) | Delivers 67-82 B/clk vs 260-300 for row-0 readers (fwd 130-161, fwd2 67-75). HW A/B (job 220031): +6..+187 % slower, PCC 0.76-0.98, staging CB overflowed L1, 27 + 3 tests failed. Upside ≤ +15 % read rate: "a forwarding hop cannot pay for itself" | R2 "Removed" line 602-607, W4d line 564-587; DM s14; NRN 7 | Code removed |
| 2D `ep` / `split` in1 placement | ep −1.3 % mid, ~0 prefill (only the majority share is unshared, and the multicast moves to the wrong corner). split = ep (serialized on the sender) | R2 v5 table line 479-480; C2 line 593-628 | Priced only, not enumerated |
| **Ring overlap, same RISC, unlinked** (OVL / AMM_ACT_RINGOVL) | +7..+19 % (k16k M=128 P2 DRAM 83.06 → 98.82). Cause (W9): unlinked packets re-reserve (~700 vs ~265 cycles). V1 unlinked-only reproduces the whole loss | RB s14, s15; DM s16.1, s17.1 | Removed |
| **Ring overlap, linked, reads between packets** | Hung the device 3 times (K2) | DM s16.1; RB s14 | Removed |
| **Reads by the other RISC** (RD2 / AMM_ACT_RD2) | +5..+46 %: k16k M=128 P2 +20 %, k16k M=64 ks2 L1 +39 %, bf16_hifi2 M=256 P2 L1 +46 %. **Mechanism (P1, 2026-11-24, argument only: the source is gone, so it cannot be measured):** the sender is a member, and RD2's weight RISC issued its chunk reads only "once the slot is free and flushed". The slot frees when the core's own compute pops it, and that compute waits on the same RISC's weight blocks. So the gated RISC stops refilling its 8-deep weight read-ahead and pays a DRAM first response (L_DRAM ~1.3 us ≈ 1750 cycles at 1.35 GHz) about once per chunk, on a ~2800-cycle loop (k16k M=128: +20 % measured, about +60 % bound). Spill / K-split plans pop in coarser KCB windows, which explains their larger loss. A shared trid space (1..15) with wstream's block barriers is a second possible coupling. **Ruled out with _noc:** landing and link sharing. In _noc.Sim (k16k M=128, 32 readers, 32-page bursts into a member on NoC0) the member's weight runs at 11.3 B/clk alone and 11.2 with the bursts, while the pages land at 40 B/clk. Fluid weight + pages per member eject is ≤ 43 of 64 B/clk. Landings (NoC0 port) and the multicast's L1 reads (NoC1 port) use separate ports. Evidence: `fp_model/p1/rd2_sim.py`, `st_links.py` | RB s14; DM s16.1, s17.1; W9H open 5; P1 | Removed. The P1 streamer (§2.7) avoids both couplings: an idle core with no weight stream and no own pops |
| **Relay-core reads** (a non-member core writes pages into the sender's slot) | Re-priced ≤ 1.3 % with the credit round trip binding (k16k M=128 −1.0 %), below the 3 % bar | RB s15 item 1, addendum 3; W9H | Not built |
| **Credit window** (AMM_ACT_CREDITWIN, W5) | −3.4..0 % on most shapes, but spill cs3 M=256 +13.5 / +9.9 % (CW 4), +2.8 / +1.4 % (CW 2). Model over-attributed to credits (priced −10..−15 %) | CAT W5-5; DM s10.16; B line 151-158 | Removed 2026-11-25 (S2: switch, semaphores and astream_out.cpp code) |
| **Stateful activation page reads** (set_state, pages grouped by bank) | BANDS astream: issue ~35 cycles/page, same as without; 6-10 % slower in situ with DRAM input. 2D in0 (AMM_IN0_STATEFUL): +7..+10 %. Issue is not bound by address arithmetic | CAT W5-4; M2 line 43-44; K/mm2d_in0_sender.cpp line 64-70 (before 2026-11-25) | 2D in0 path removed 2026-11-25 (S2; `xfu_in0_sender.cpp`, X4's CCL copy, keeps its own constant-0 define until SWITCHES.md step 3). wstream's stateful 16 KB weight issue stays on: A/B neutral, 0..0.3 % (§2.3, K1) |
| **Exact (bit-exact vs tt-metal) mode** | User decision 2026-11-18: accuracy, not bit-exactness. Predicted cost +1-4 % (27B), +3-21 % at K-split sites, prefill 2D +7-15 % (gdn_in 313 vs 272 us, erasing the gain over tt-metal). Unmatchable: bf16 Dst, fused SwiGLU, K split, ROWS | EX banner, §4, "Cannot be matched"; NRN 5; BV2 rule 4 | Removed (_numerics.py, amm_ttm.h, `match=`) |
| **BANKQ** (busiest DRAM bank shared by the in0/in1 streams, FIFO or processor sharing) | Priced k16k PFCAP +13.8 / +15.6 % vs 0 / −1.4 measured; cut router's gain to −1.8 % | R2 line 597-610; W4H "Trials" | Model term removed |
| **IN0_MIX** (random in0 landing order) | Split periods 7-12 % long, PFCAP k16k +5.6 %. Refuted by W7b I0_PRE: pages land after the block's own | R2 W7 item 5, W7b line 736-739; W7H | Removed |
| IN0_PAR (each segment counted as another reader) | Doubled the row's cap share, periods +6-11 % | R2 W7 "Trials removed" | Removed |
| **SFPU work split over TRISCs** | One SFPU per core, one instruction per cycle from whichever TRISC: adds nothing | R line 324-325 | Not built |
| Tile-by-tile pack/SFPU interleave | Pack is 25 cycles (1-2 % of the SFPU work), no timing change, one 1D case not bit-identical | R line 321-322; K/amm_act.h line 26-27 | Removed |
| **Dynamic NoC / both streams on NoC0** | 30-60 % slower (k16k M=64 63.5 → 84.5), needs unlinked multicasts; hang risk (K4) | R line 181 | Never |
| "split" activation form as default | 1101-1275 vs 666-740 cycles per 16 KB crossing | DM s7; R line 179 | AMM_ONERECT=0 only |
| Far-corner senders (BANDS, ROWS, tt-metal 1D (0,0)) | Torus-wrapping reservation, serialization (§1.3); start corner 4-48 % faster | DM s3, s9A; R line 575-600 | Replaced by start corner. ROWS' far (mid-rectangle) sender code removed 2026-11-25 (S2); the BANDS far order stays behind `AMM_ACT_CORNER=far` while ab_check prices the old / new / rc2 sweeps with it (SWITCHES.md step 2) |
| 2D east in0 sender as default | Wide-N prefill +1.5..+6.5 % through the east column's NoC0 writes | DM s11; R line 594-596 | Builder path and switch removed 2026-11-25 (S2); `_cost2d` still prices `cfg["in0_pos"] = "east"` for W1's sweeps but never offers it. A per-config east sender comes back only as a priced candidate |
| **FusedRS1 (residual in the matmul) for wo** | Loses at every S (wo 2048 424 vs split 394, decoupled 322): each phase serializes write tail -> transfer -> residual, ~90-100 µs per phase vs 38 µs of compute (X3 profile) | §2.17.X3 task 4, §2.17.X4 table | Kept: wins down 512-4096, priced |
| **Decoupled RS at S <= 128** | wo 128 55 vs split 44, down 128 113 vs 76: the 4-phase program's fill and tail and the 3-stage chain on a few pairs per worker | §2.17.X4 table | Priced (choose_rs picks split) |
| Decoupled RS packets as 2-tile row pairs (2 DRAM reads + 2-chunk scatter each), fixed lanes per link (2 banks per worker) | wo 2048 468 / 364 µs vs bank pairs with rotated lanes 356 (before finishers) | §2.17.X4 | Replaced |
| Decoupled RS reader with more reads in flight (32 / 48 pairs) | 340 / 349 vs 322 µs (16 pairs). X5: the RS reads take the NoC1 doors' turns from the matmul's NoC1 writers (phase 3 67 vs 53 µs at 16 vs 8 pairs); 8 is the default now, 4 lets the readers bind | §2.17.X4, §2.17.X5 | Not default (hook XRD_DEPTH; default 8) |
| Decoupled RS workers outside the matmul rows (`free2`, X5: two per free row, NoC0 senders link-disjoint) | Readers waited as long; wo 512 / 1024 / 2048 / 4096 104.1 / 197.8 / 379.1 / 813.9 vs 99.4 / 180.2 / 341.1 / 783.8 µs (down 2048 528 vs 552). The in0-multicast-row hypothesis for the NoC1 return is refuted | §2.17.X5 | Removed |
| Decoupled RS fabric header + payload as one write (X5 task 4, cb_o header pages) | ±1.2 % (wo 2048 333.8 vs 337.7, wo 1024 175.7 vs 173.8, down 1024 287.8 vs 294.4 µs; eager 277.6 vs 277.9): the sender is not the binding loop, as priced | §2.17.X5; `x5/res/merge_kernels/` | Removed (kernels kept in x5/res) |
| Split RS priced with tt-metal's RS alone (C1's table, 23.4 µs at S = 32) | That number is an RS -> RS loop whose dispatch cannot overlap (8.7-11 µs per call); behind the matmul the RS costs its run, 12.2 µs. Chose FusedRS1 at wo 32 / 128, 6 / 5 µs slower | §2.17.X5 | Replaced by the run-time table |
| `AMM_CCL_SWAP=1` as a global setting (gather workers' RISCs swapped, sender on NoC0) | Fused gdn_out 1024 203 vs 174 µs (X3) | §2.17.X3 | Debug hook CCL_SWAP (the gate-race test's timing perturbation) |
| `AMM_XRS_STASH=0` (FusedRS1 / FusedRSD re-read the activation every phase) | down 1024 236 vs 219 µs (X3 task 2) | §2.17.X3 | Switch removed (X5): stash wherever it fits |
| Decoupled RS workers in one row with NoC0 senders, or distinct rows with NoC1 senders | wo 2048 542 / 498 vs 356 (rows + NoC0); down 2048 641 / 577 vs 500-530 | §2.17.X4 placement | Priced out (choose_workers) |
| Two in0 senders per row (2D) | DRAM: +0..+5 % (both behind the same NoC1 column cap, 174 vs 177-181 B/clk). L1 −10..−21 % on a few shapes, judged not worth ~200 lines | R2 v4 line 391-396 | Not built |
| in0 senders on NoC0 / staggered over NoC1 columns | NoC0 column cap 73-83 B/clk; NoC1 cap is global (174 vs 180) | CR "Not worth doing" 1b | Not built |
| in0 sender multicasts block k before issuing k+1's reads | +31 / +34 us | CR "Not worth doing" 1e | Not built |
| Late in1 read issue; late in0 order (no prefetch before multicast) | 5-13 % slower; k16k +8 % | DM s15; R2 W4d line 636 | Rejected |
| Ramped (smaller) first K block | −8 / −17 us priced: fill is bandwidth-bound, the stall moves to block 2 | CR "Not worth doing" 7 | Not built (§5 C12) |
| Writer: k subblocks in flight; earlier writer start | 0 / −3 us (DRAM output phase bandwidth-bound); 0 / 0 | CR "Not worth doing" 2a, 2c | Not built |
| Grouping 1-tile strip rows into ≤ 16 KB requests | −1 / −2 us: the row-0 cap binds, not issue | CR "Not worth doing" 4 | Not built |
| Posted BANDS multicasts alone | −7 / −4 us | CR "Not worth doing" 5d | Not built |
| Uneven N splits (2D) | +4.4 % (lmh_odd M=1024) | DM s13 | Excluded |
| Per-width compute binaries / members' union ranges | 28-39 ranges; 2 ranges cost qsa_kv M=32 9.6 vs 7.8 us | B line 970-987 | Rejected |
| Flushing writes before every resident wstream read | Reader 13.2 us for 9.9 us of DRAM | K/wstream.cpp line 130-135 | Rejected |
| Multiple wdist senders per rectangle | ~69 us for 0.7 MB (shared links) | K/wdist.cpp line 11-12 | Rejected |
| ROWS 16-row work units; > 2 top rows on NoC1; row-major extra rows | §2.6 numbers | RW line 29-31, 79-82, 145-148 | Rejected; `AMM_ROWS_TH` / `AMM_ROWS_N1` removed 2026-11-25 (S2: ROWS_N1 = 2 constant, whole tile rows only; the astream_out ROWS_HALF code stays for the BANDS TH16 view) |
| ~~BANDS ks = 4 excluded~~ | **Refuted (QKV):** no case was recorded; qsa_kv k4 / k8 measure 5.16 / 5.04 us vs k2 6.41 (L1, M=1, main, p05t03), router M=128 L1 k5 14.21 vs 2D 15.11 | §2.18 QKV | Every ks dividing Kt up to the rows is priced |
| ROWS split weight senders (sender computes no rows; its RISCV_0 reads, RISCV_1 multicasts) | NoC0 reader: 73 vs 47 cycles per request, op slower everywhere (qsa_kv M=4096 L1 68.72 vs 61.98 us, DRAM 79.39 vs 72.77, sf DRAM 99.51 vs 92.95; exabox 239049). NoC1 reader + NoC0 multicast from the NW top-row corner: **hung NoC0** (exabox 239089; tests had passed in the same job) | §2.6, §2.18 QKV; `fp_model/qkv/hw/split_attempt/` | Removed. Do not multicast the ROWS weight on NoC0 from a top-row sender until the hang is understood |
| wdist read-ahead (`WDIST_RA` 1 / 2 / 4) on the ACT_RA-1 tree | qsa_kv M=4096 L1 59.59 / 59.73 / 60.70 vs 59.66 us, DRAM 73.46 / 73.54 / 74.45 vs 73.58; zones: wdist ends 7 k earlier but the activation (NoC0) ends 13 k later (exabox 238958) | §2.18 QKV | Hook stays (0) |
| tt-metal's 1d_in1 decomposition for ROWS (64 cores x exactly 2 row-tiles, weight multicast in blocks) | Priced, not built: ROWS on 8x8 / 11x6 / 8x10 / 10x10 grids prices 66.8-66.9 (old model) and gains nothing in the QKV model either: the two-row cores' compute (~47 k cycles) and the weight stream bind both layouts | §2.18 QKV; `fp_model/qkv/rows64.py` | Not built |
| Pure bank-major K order | M=64 up to +4 us; strided strip rows slow 2D and L1-input BANDS | B k_order line 225-236 | Removed 2026-11-25 with `prepare_weight(k_order=)` (S2: no user; TH16 was off for it). The kt8 / IN1_KPERM kernel plumbing stays, always 0, until SWITCHES.md steps 2-3 (it crosses _cost_bands / _mode1d / _ccl) |
| 1D "rows"-only placement | Cannot place enough cores at Mt = 8; caused the rc4 M=256 regressions | M1 line 67-75; W7H rc4 | Reverted to all placements |
| L1S four senders with short K or 32-row tiles | 1024x1024 6.8 → 8.9; ff1_70b_tp8 64.7 → 66.6 | L line 243-251 | Gated |
| Spill copy-out via UnpackToDestFp32 for bf16 output | Bit-identical, +1.2 % time | HW line 264-266 | Only for fp32 output (`AMM_P32` removed 2026-11-25) |
| TF32 (SrcA) K-split partial reload | Correctly-rounded share 83.4 vs 85.6 %; fp32 error 6.5e-4 vs 3.1e-4 | R line 372-377 | Replaced (`AMM_P32=0` removed 2026-11-25) |
| Hidden cached conversion of N % 256 ≠ 0 weights | Doubles DRAM silently; stale-address wrong results | R line 453-459 | Rejected |
| tt-metal's matmul_block compute kernel in 2D / 1D (`AMM_FAST_MM=0`, `tt_mm2d_compute.cpp`) | mm_fast.h's row MOP: LoFi 16.1-16.6 vs 17.3-18.3 cycles per tile pair (the MVMUL floor is 16), HiFi2 32.1 vs 34.3, HiFi4 64.1 vs 66.3; the SwiGLU fold and the remainder subblocks need automatmul's kernel | §2.8; HW mm_pair_cycles; V1 job 232595 (the FAST_MM=0 2D subsets passed, so the path was correct, only slower) | Removed 2026-11-25 (S2: switch, builder branches in _mm2d / _mode1d, the copied kernel). 8/16-row tiles and sw < sh keep matmul_block inside mm2d_compute.cpp / compute.cpp |
| exp_21f bf16-grade activation forms (`AMM_ACT_FAST=1` degree 3, `=2` degree 4; tt-llk's piecewise erf gelu) | Form H is as accurate (99.4 % of bf16 outputs correctly rounded) and cheaper per SFPU row: silu 31.4 / 35.4 (form 1 / 2) vs 20.9, sigmoid 29.4 / 33.4 vs 19.8, gelu_tanh 35.4 / 39.4 vs 24.2, SwiGLU 16.7 / 18.7 vs 11.4 per computed tile, erf gelu 75.1 vs 30.2; form 4 (co-issue) is form H bit for bit at 13 / 12 / 16 / 7.5 / 21. End to end 27B gate silu M=32 +8.5 (form 1) vs +2.5 us (H) | README "Fused activation" (QB2 p01t01 2026-11-18, jobs 220411 / 220456); §2.15 (A3, job 232591) | Removed 2026-11-25 (S2: amm_act.h code, `_hw.ACT_AB` _BF1 / _BF2 entries). Forms 0 (tt-metal's, the accuracy reference) and 3 (form H, the bit reference) stay reachable through `_debug` ACT_FAST |
| Faces 0-1 epilogue at decode instead of the rows form (`AMM_ACT_ROWS=0`) | The rows form is an exact rearrangement (bit-identical on every valid row, test_rows_form_identical) and at R <= 4 runs 1/8 of a tile's SFPU rows | §2.9 rows form; README "Fused activation" | Constant on since 2026-11-25; `_debug` ACT_ROWS=0 only as the test's reference |
| 32-row tiles at M <= 16 without the 16-row view (`AMM_TH16=0`) | F1 item 3 (QB2, 24 cases, 2026-11-24): PCC identical, the view −0.3..−1.4 us traced; +0.05..+0.18 us on three L1 cases the model misranks (2560x128, 2560x4160, 1536x5120: a pricing item for the planner, not a switch) | §2.12 F1 item 3 | Removed 2026-11-25 (S2) |
| 2D split writers (left half NoC0, right half NoC1; `AMM_2D_WR1=0`) | Left-half NoC0 writes queue behind the weight senders' NoC0 DRAM traffic: k512 M=2048 93.1 vs 70.2 us, gdn_out M=2048 130.0 vs 120.5, lm_head M=1024 311 vs 294; nothing slower than +0.6 % with every interior writer on NoC1 | DM s1 / s8; §2.4; p03t06 | Builder path removed 2026-11-25 (S2); `_cost2d C["WRITER"] = "split"` still prices w4_pairs' batch2 |
| 2D columns 0 and xe both writing on NoC0 (`AMM_2D_N0W=both`, diagnostic) | tiny M=2048: west 42.0 / west + both 42.2 / east 44.4 / east + both 43.3 us; no variant wins everywhere (qsa_kv M=1024 east + both +0.3 % vs east) | README W1 section | Removed 2026-11-25 (S2) |
| Fused MLP B gate (B-only weight readers wait for their bank's A readers; `AMM_MLP_BGATE`) and B hold (phase-B readers held until B's first chunk; `AMM_MLP_BHOLD`) | Gate: the B-only reads are held to 4.9-6.5 us, yet nothing gets faster (small 10.87, fn M=8 12.06, fn M=32 12.29, 27v M=8 109.8 us, bit-identical). Hold: changes none of the phase-B timings, so the B weight streams play no part | §2.12 F3 (exabox 233420) | Removed 2026-11-25 (S2: _mlp args / defines, mlp_wstream.cpp code) |
| wstream plain `noc_async_read` weight issue (`AMM_W_STATEFUL=0`) | Neutral: ff2_8b M=1 70.79 vs 70.58 us stateful, qkv4k M=1 56.48 = 56.48, gdn_inproj M=1 47.62 vs 47.64, ff2_8b M=128 P2 89.87 vs 89.79 | §2.3 (K1, TTOP p02t03) | Removed 2026-11-25 (S2; wstream arg 18 is unused, callers pass 1) |
| Two activation senders for a ring (non-resident) activation (`AMM_RING_SENDERS=2`) | No gain on the current tree: k16k M=64 L1 forced P2c1k1, traced, 1 sender 50.93 us vs 2 senders 51.85 (exabox 234315b, p01t01). W1's −17 % was measured on the Nov 17 code. The model orders them right (51.57 / 57.01) but over-prices 2 senders by 10 % (open, §2.18) | §2.18 (N9); `qwen38-mm-bw/fp_model/results/n9/exa234315b` | Removed 2026-11-25 (S2: constant 1) |
| A torch weight converted into tt-metal's DRAM-sharded layout (`prepare_weight(layout="dram_sharded")`) | Never faster than the strips: prefill equal (±1 %), decode +0..+5 % with >= 4 KB rows, +25 % at 2.3 KB (bf4), 1.4-2.4x slower with 1 KB rows, mid M +2..+30 %. Sharing a weight with ttnn.linear does not need it: the model's own DRAM-sharded ttnn tensor is read in place | README "Weight layout" (QB2 2026-11-10) | Removed 2026-11-25 (S2: argument and `_init_dram_sharded`); a ttnn DRAM-sharded tensor still works (`_wrap_dram_sharded`) |
| ROWS "spill-path compute ~78 cycles per pair" on the two-row cores (K1, §4 G14), and the lever built on it (two Dst-path passes per two-row core, priced −15..−20 %) | Zoned spill path (exabox 234434, qsa_kv M=4096): 34 cycles per pair, 4.35 k per 128-pair subblock pass, the Dst-path rate. K1 inferred 78 from the spans: the two-row cores wait ~35-65 k cycles for their first window (the start-up read-ahead burst, §2.18 L1), then compute | §2.18 (L1); `fp_model/l1/zspill.py` | Refuted; G14 updated |
| 1D in0 lockstep gate (multicast k waits until every core holds weight block k - 1), to keep fast weight readers within a block of the slow ones | Priced zero gain before building: in `_noc.Sim` (`fp_model/l1/sim1d_noc.py`) gdn_inproj M=256 ends 88.3 vs 88.2 k (ibw 8), 92.3 vs 92.3 k (ibw 16) cycles with / without it (the slow readers are the critical path; holding the fast ones gives them nothing in a fair-share door); hardware: 2 vs 3 in0 slots (less vs more run-ahead) at ibw 16, 86.2 vs 87.0 us. The slow readers are request head-of-line blocked (§2.18 L1): the fix is VC separation, not a gate | §2.18 (L1); exabox 234434 / 234468 | Not built |
| **Model terms refuted** (do not reintroduce) | Power-ratio clock (CP s2); PR_SUB (within the session drift, CP s9); C_CRED 1172 + 4.56 n and the lockstep credit form (holds ±40 %, DM s10.10-10.14); C_PG_ISSUE 68 "EFFECTIVE" (= 32 + flush, DM s17.2b); RING_RISC_SERIAL, RING_FLUSH_WAIT, C_CRED_FIX (W10); ring loop-top model (wrong pairs 35 → 44, W9H); FWD_LINK_SHARE (breaks P4 and ff2_8b P2, DM s16.3, s18.5); SND_RISC_SERIAL, MC_SAME_RECT_K, MC_FAR_CONC (probe-only, DM s10.2); W_NOC1_MAX (mis-orders 3 pairs); AGG_IN1_BCLK (20 / 133 wrong); aggregate in1 cap 308 GB/s; Q_RD 16 (real ~48, DM s10A); C_PG_L1 75 (barrier-loop artifact, real 34, DM s10D); MC_RESP_PG 22 alone; MC_2S by the simulated lockstep overlap (W7; not `AMM_2D_MC_2S_OV`, whose default 1 is the in1-duty form MC_RX_S 0.13 that replaced it, §2.4); T_RANGE; REQ_A 27.3 ns; RTT_W_DRAM 0.65 us; unpack 64 B/c for bf16/bf8; CH_BLIND_B 42; equal-bytes bank share (replaced by BANK_PORT_RR); MC_H_MODE=route; concurrent-page aggregate cap 60.7 B/clk; "no read issue while forwarding"; in-phase reads after slot waits (W11); C_BLK scaled by output tiles (W11); MC_RESP_Q as a hardware threshold (no 32-deep structure exists, W8) | as listed; R2; RB; CB Consts | Removed or off |
| Residual add in the matmul epilogue (M2's FPU add_tiles, F1 item 2) | Gain 0: no site in 27B or Flash-Next where a weight matmul's output feeds an add directly; every residual add follows an all-reduce / reduce-scatter. M2's 13.6 → 10.5 us site is the drafter's grouped causal conv (dflash2_tp.py `_gdc res=`), not a matmul | F1 pricing to main 2026-11-24 | Not built; revisit only if a collective is fused into automatmul |
| Several outputs from one matmul (`chunk_sizes`, F1 item 4) | Gain ~0 today: in decode M2 consumes the unsliced projection (QWEN36_GDN_SPEC_FUSED raw path); `chunk_sizes` exists only on the prefill AGMM (tp_common.py:754), which automatmul does not replace at 2048 rows | F1 pricing 2026-11-24 | Not built; cheap in the writers if automatmul takes over AG+MM |
| One per-ns rate for the 1D strip channels (CH_SHARED / CH_UNSHARED_BCLK x 1.35 / f), or all channels at the GDDR rate, or the NoC0 writer table ("n0") alone, as the fix for 1D | Priced at the measured AICLK (exabox 236317): per-ns fits lmh_odd / ff2_70b within 1.4 % but takes gdn_inproj bf16 from +0.7 / +1.0 % to -4.3 / -2.3 % (L1 -7 %); GDDR rate: lmh ibw 32 -9.6 %, L1 -11 %; "n0" alone: lmh +2.6..+5.5 %. The 1D misprice is four mechanisms that compensate (§2.18 N11) | §2.18 (N11); `fp_model/n11/chk1d_var.py`, `clkcmp.py` | Not landed |
| Read-ahead depth >= 3 blocks in the 1D in1 CB priced without the in-situ door rate (N12 `readahead_steal` with CH_SHARED_BCLK) | bf16_hifi4 3072x3072 M=256 L1: priced 3 slots +1.5 us, measured equal (73.32 / 73.32); the planner then picked ibw 12 tt, 75.14 vs 73.32 us (P27, p03t08) | §2.18 N12 | In the code under `_mode1d.N11` only |
| Zoned device profiles as evidence for in-kernel differences of 1-2 k cycles (N11 / R1, attn_70b 3 vs 2 slots) | Zones (C_WAIT0/1, R_BAR) slow the 2-slot program by ~1 k to the 3-slot span; the bare profile and stamps show the difference | §2.18 N12, P21 / P23 | Use `n12/hw/n12_bare.py` or N12_TS stamps |
| The port-fair all-flows fluid (`_mode1d.door_fluid`, `DOOR_FLUID`) as the 1D strip-read price (N13), alone or with the N11 terms | Ranks placements right (gdn_inproj near vs blind) and lowers the traced 1D error (9.0 -> 7.1 / 5.5 % mean); but door-bound small-M 1D becomes too cheap: 10 of 33 changed rc7b picks slower on p03t08 (gdn_out M=64 L1 +32 %, k512 M=64 +14 %, ff1_70b M=128 DRAM +8.6 %). The serial K_RESP = 1 door (one flow per door) fits readers alone but over-prices the program by ~8 % | §2.18 N13; `fp_model/n13/cmp_h.py`, `kresp.py`, `chk_cyc.py` | Tie-break only (landed); the price is the K_RESP = 2 door (§2.18 N14) |
| The serial door (K_RESP = 1) or the all-flows fluid as the 1D door rate (N14 re-test with per-door stamps) | Serial fits blind's gating door (sq4k M=128 4.35 vs 4.10 k per block, gdn_inproj blind 8.42 vs 8.4) but prices near / rows doors 5-9 % over the in0-paced block they meet; the fluid leaves blind's door 0 at 3.26 vs 4.10 k. Two responses per door (the response class's two buddy VC numbers at injection) is the form between them | §2.18 N14; `fp_model/n14/fluidb2.py`, `door_an.py` | K_RESP = 2 landed |
| The DRAM write door's pace on the GDDR clock (CLK's WR_DOOR_GBPS 60.4 GB/s) | In situ at 1.07 / 1.22 GHz the NoC1 write phase is 19.8 / 21.8 k cycles vs 14.5 / 15.8 k GDDR-form (18.3 / 17.5 k in AICLK cycles); the forms agree only at 1.35 GHz | §2.18 N14; `n14/wr1.py`, `wrp.py` | Replaced by WR_DOOR_CYC 45.8 |
| `_noc.REQ_A` (5 cycles per request) for the 1D strip requests | A placement-blind fit that held route sharing; with the door's route term it double counts: rows attn_70b M=64 3.28 k priced vs <= 3.03 k per block measured | §2.18 N14 | 1D uses REQ_EFF by size (MEAS_dm s10.6) |
| A uniform per-request or per-block correction for the 1D small-M under-price (CLK-4) | No constant: the miss was three mechanisms (credits, door coupling, tt L1 page loop) plus the 10-op trace's launch | §2.18 N14 | Not used |
| A blanket two-port link rate (57.5 B/clk wherever two input ports share a router output) | ab_check 43 -> 55 wrong (compact / swap BANDS plans on p03t06); restricted to door-injection merges: same 55 | §2.18 N12 | Not in the code; §4 N12-1 |
| Side-banked strip columns (bank-major, 0 1 2 3 5 6 7 4) to keep bank 0 / bank 4's row-11 streams apart in 2D in1 | Same plans, TTOP p03t08: ff1_70b_tp8 / ff2_8b / lm_head M=256 +6-8 %, ff2_70b_tp8 M=512 equal, N-chunked ff1_8b M=512 +33 %: doors fed by one or two issue-bound readers idle; the all-at-once fluid predicted -19..-33 us | §2.18 NOC; `fp_model/noc/hw/out_a` | Bank-interleaved columns stay; relocated DRAM table is the row-11 fix |
| **Row-0 page cap from _noc.Sim at K_RESP 2 for every row-0 reader** (PF / PF2: R0_BCLK 283 B/clk at 11 readers instead of 240; the transposed in0 senders and the untransposed in1 strip readers, IN1_R0AGG) | Transposed mtp_fc / qsa_kv right to 3-8 % in cycles at the stamped clock (from +15 / +11 %), but k16k -12.9 / -12.3 % and the 384 historical 2D plans under-priced: mean \|log(meas / model)\| 0.0495 -> 0.0628, median meas / model 1.011 -> 1.037, ab 49 -> 43 wrong | §2.4 PF2; `fp_model/pf2/cyc.py`, `pf2/abstat.py`, `n11/ab/ab_pf5k.csv` | Not landed (criterion: no worse mean error on the 384 plans) |
| **Door run-ahead priced by request size** (PF2: a door free for its next response once the current one's rest fits 1 KB of router buffering; row-0 cap table by request bytes 1088 / 2048 / 4352 / 8704, `_cost2d.r0_bclk(n, req)`) | ab 49 / 12 -> 42 / 10 but 2D mean \|log\| 0.0495 -> 0.0568, median 1.030; the uniform-bank strip table over-states the real strip patterns (Sim 242-258 vs 264 B/clk) | §2.4 PF2; `fp_model/pf2/simra.py`, `ratab2.py`, `realpat.py`, `pf2/trials/_cost2d_doorra.py` | Not landed |
| **Row-0 K_RESP-2 table + a half-channel cap per (door, reader) stream** (PF3, after the row-0 request-size probe) | 384 historical 2D plans: 43 / 10 wrong-way, mean \|log\| 0.0628 (the K2 table under-prices the untransposed strip readers again); the stream cap alone (per stream, per door, per reader over its banks) changes no price (49 / 12, 0.0496) | §2.4 PF3; `fp_model/pf3/trials/t1..t4`, `n11/ab/ab_pf3t*.csv` | Not landed |
| **Row-0 K_RESP-2 table for the untransposed in1 strip readers, with the geometric multicast overlap** (PF4, N16-1) | Orders exp1's 16 (point, kernel) ibw pairs right (0-1 wrong of 16) because the strip stream stops binding, but the 384 historical 2D plans go 0.0496 -> 0.0568-0.0592 (2-5 % under-priced; ab 43-47 / 11-12) | §2.4 PF4; `fp_model/pf4/trials/k2g1`, `k2g3`, `k2g3l`, `pf4/ab_k2g*.csv` | Not landed (the 384 gate) |
| **C_LOOP0 in the untransposed in1 sender loop** (PF4; PF2 tried it alone) | p04t03 zones show ~200-220 cycles per block outside issue and multicast (push, reserve, checks), but with PF4's stream and overlap terms the 384 plans go 0.0487 -> 0.0514 (desync form) / 0.0518 (K1 form) | §2.4 PF4; `pf4/trials/d1g3l`, `k1g3l` | Not landed (§4 PF4-2) |
| **Per-bank request VCs on the 2D in1 strips by default** (`_debug` 2D_WVC=bank, PF4 exp2 at the wide-pcn read-ahead points) | Neutral: lmh_odd / qkv4k / ff2_70b_tp8 / sq4k M=512 DRAM at ibw 4 and 8 within +-1 % (e.g. qkv4k ibw 4 136.0 / 134.7, ibw 8 126.9 / 128.8 us); L1's 9 large-M configs were neutral too | §2.4 PF4; `fp_model/pf4/out_e2.jsonl` | Hook only (as before) |
| **The PF2 split-grid layout with west-end row senders** (PF-3) | Both halves' NoC1 broadcast paths overlap in every row after the x wrap on the same VC number: the ISA's path-reservation flit-loss erratum (K6) | §2.4 PF3 | Never build; east-end senders only |
| **The in1 sender loop's C_LOOP0 in both orientations** (PF2) | ab 49 / 12 -> 50 / 12, 2D mean \|log\| 0.0495 -> 0.0520: the untransposed in1 constants (MC_COL_A, C_REQ_IN1 / C_REQ1_ALONE) are in situ and hold it | §2.4 PF2; `n11/ab/ab_pf2loop1all.csv` | Transposed only |
| **Removing the BANDS fixed term outright** (VOC's N14-1 trial: no T_GAP + T_START) | The 3-13 % over-price at M = 64-128 is not the whole fixed term: a call costs a 0.675 us launch gap and a 330-cycle preamble beyond the simulated span (stamps, own clocks); removing it all made ab_check 49 -> 53 wrong | §2.18 BSM; `fp_model/voc/gapcheck.sh`, `fp_model/bsm/own.py` | Replaced by the stamped terms (BSM) |
| **The head's 66 KB row stride as G29b's cause** (VOC's candidate) | The same readers and pieces on contiguous rows stream at the same rate: cs 2 681.1 vs 681.4 us, cs 3 696.9 vs 697.0 (weight stream alone, p11t03 d0) | §2.18 BSM; `fp_model/bsm/hw/rdp.cpp`, `bsm/out/probes1` | Refuted |
| **One request VC for every BANDS weight reader** (VC 1, DRAM rule D31 style) | Request head-of-line on every door: the head's stream alone 1013.6 vs 697.0 us (cs 3) | §2.18 BSM; `bsm/out/probes4` (cs3vo) | Not used |
| **Forward link sharing with every reader's round concurrent** (W10's FWD_LINK_SHARE) | Over-prices staggered rounds: ff2_8b M=128 P2 110.0 vs 90.1 measured | §2.18 BSM | Off; FWD_OVERLAP shares only rounds that overlap in time |
| **In-situ C_BLK_NOC 44 for BANDS** (BSM: compute-bound BANDS blocks measure 0-66 cycles beyond pairs x mm_pair_cycles) | Fixes gdn_out M=64 L1 (BANDS 11.46 vs 1D 12.52 measured) but ab_check 50 -> 55 wrong on the older sweeps | §2.18 BSM; `n11/ab/*_bsm3*` | Not landed (§4 BSM-5) |
| **The activation's late first chunk as the weight start burst** (BSM-2 hypothesis: the sender's pages under the 96-reader start burst) | With the weight reads skipped (BANDS_SKIP=r) the chunk arrivals are unchanged within 0.08 us (k512 M=128 / 64, gdn_out M=64 DRAM) | §2.18 BSM2; exabox 239279 | Refuted |
| **C_BLK_NOC only while the member's data still land, alone** (BSM2, MEAS_cp s4's condition) | Fixes bf16_hifi2 M=128 L1 offline but moves qsa_kv M=128 L1 from 2D (8.16 us) to BANDS k8 aside, 11.44 measured (priced 9.04) | §2.18 BSM2; `bsm2/cand_blk`, exabox 239279 | Not landed until the K split is priced (§4 BSM-5, QKV-4) |
| **REQ_A = 0 (request overhead hidden), alone** | Right for cs 2 banks without the request-tree loss (qsa_merged M=128 L1), but 47 of 100 pab picks move to unmeasured cs 2 / 3 plans while banks 0 / 1 / 4 / 6 still end 2-4 us late | §2.18 BSM2; `bsm2/cand_reqa` | With BSM2-1 (§4 BSM2-2) |
| **The per-member write queue, alone** (each link / door serves the members in ready order) | Best fit on the stamps (4.2 % vs 5.1 %) but the model's members finish together, so the queue drains after a bunch: 4 pab picks BANDS -> 1D measuring 3.8-8.2 % slower | §2.18 BSM2; `bsm2/candA` | With BSM2-1 |
| N14's per-page in0 wait behind the strip door (u1 x S1 / 2 per page, N14-7) | The wait is per block, not per page: P40 16 vs 128 pages +140 / +138 cycles (4 KB strips), one page vs 16 +176 / +192; per page it priced M=256 20 % over | §2.18 N15; `fp_model/n15/hw/p40.py`, `n15/p40an.py` | Replaced by `in0_door_wait` (once per block) + the credit term |
| The NoC1 output writes' VC = bank & 3 (the strip reads' map) | W1 on NoC1: 28.2-28.6 k cycles vs 19.0-19.8 k all on VC 1 and 16.9-17.6 k split by door side | §2.18 N15; P41 `n15/hw/p41.py` (exabox 238931) | Not used: banks 4-7 on VC 3, 0-3 on VC 1 |
| door_kresp interpolated linearly in the channel rate between 1.35 and 0.8 GHz | Off by up to 0.12 in the factor (the factor moves by up to 0.8 over that range) | §2.18 N15; `fp_model/n15/kinterp.py` | Evaluated on a 0.1 GHz grid |
| ~~A launch cost per kernel range for 1D's constant 1.2-1.4 us under-price~~ | **Refuted by N16's direct split:** N15's residual (us - priced over 374 records) mixed the span error into it; timed as a 10- and a 40-call trace, the replay boundary E follows the kernel ranges (1D 5 / 8 / 25 ranges: 8.8 / 8.5-11.5 / 19.7-21.5 k cycles per replay at M <= 128) and is the per-call residual at M = 64-128 | §2.18 N15, N16; `fp_model/n15/kr.py`, `fp_model/n16/split.py`, `n16/out/s1`, `n16/out/ab` | Priced per replay (`_mode1d.replay_us`, N16) |
| Lowering 1D's OVH_A to its own launch gap alone (0.93-1.03 us, N16) | The own span is 0.31-0.77 us above the simulated one at the same points (gdn_out / qsa_qg M=64): OVH_A (1.55-1.63 us) carries both; lowered alone it moves M = 64 picks to 1D (BSM-6's warning) | §2.18 N16; `fp_model/n16/owntl.py`, `n16/period.py` | Kept |
| Pricing the 10-call trace's replay boundary per call (N16's `replay_us`, E / TRACE_CALLS in 1D's t_us) | A model's trace pays E once per replay of hundreds of ops: measured among other ops (6 other automatmul programs re-sending binaries, tt-metal matmuls, ttnn.add) a call costs its in-replay period P within +-0.3 us at every mode and M; the 10-call ranking differed from P's at 2 of 10 c1 points; N16's share masked BANDS' in-replay over-price at M = 64-128 | §2.18 TRC; `fp_model/trc/out/c1`, `trc/out/rel` | Reported as `terms["replay10"]`, not priced |
| Merging kernel-group rectangles (fewer kernel ranges) to cut the replay boundary | ~2.0 k cycles per rectangle per replay: 0.15 us per call in the 10-call contract, nothing in a model's trace unless the dispatcher is the bottleneck; 1D rows' in-replay dispatch (8.2 us) is below every rows plan's period | §2.18 TRC | Not built |

## 4. Open questions and known gaps
- **IO-1: native bf8 / bf4 output.** CLOSED (NAT, §2.24): packed from Dst in 32x32 tiles; tiny tiles / with a bias still
  converted (NAT-5). Original note: 31 surveyed rows ask a bf8 output; matmul_io packs bf16 and typecasts (one more
  op; cost in SUPPORT_MATRIX.md "Costs"). Native: the output CB in Bfp8_b and the writers' page size from
  `tile_size(Bfp8_b, th x 32)` (1088 B at 32 rows; 544 / 272 B at 16 / 8 rows are not 64 B multiples, so DRAM pages
  are padded: the BANDS / ROWS / GATHER writers' contiguous multi-tile writes must step by the aligned page), and
  `out_scale` / `out_tile_bytes` in both cost models (`_hw.out_scale`). Probe: the conversion's measured cost at decode
  against the bytes it saves the next op.
- **IO-2: fused bias.** 7 rows (gpt-oss). matmul_io adds it after the call (`ttnn.add`, plus the activation).
  Native: a bias row CB added to Dst before the epilogue (BANDS: after all of K; 2D / 1D: last K block, as tt-metal's
  `FUSE_BIAS`), priced as one more unpack per output tile.
- **IO-3: bf8 activations unpacked directly.** CLOSED (NAT, §2.24): bf8 / bf4 / fp32 unpacked as given (32x32 tiles).
  Original note: 17 rows feed bf8 activations; matmul_io typecasts them to bf16 first,
  which doubles the activation bytes the kernels then read. Native: in0 CBs in Bfp8_b (the activation senders move
  1088 B tiles; the multicast chunking is in bytes) and the cost models' activation bytes from the input dtype.
- **IO-4: tiny-tile retile.** ttnn's device untilize returns wrong data for 8x32 and 32x16 tiles (main 21a3626,
  `fp_model/io/dbg_tiles.py` on a BH Galaxy chip, 2026-12-01: to_torch of the tensor is right, to_layout(ROW_MAJOR)
  of it is not; 16x32 is exact). So 8x32 inputs above M = 32 (or without an 8-row plan) and 32x16 inputs are refused,
  not converted. Fix in ttnn (untilize for 8-row / 16-wide tiles), then let matmul_io retile them.
- **IO-6: test_automatmul_ccl segfaults in one pytest process** CLOSED (NAT, §2.24): id(device)-keyed test weight caches
  returned a closed device's weight (a dangling mesh pointer in the call); caches now live as long as the test's device,
  and the collective calls check the weight's mesh id against the input's (ValueError). Original note: (QB2, 2026-12-02): 25 cases pass, then a segfault
  inside `matmul_reduce_scatter` at op=down-S=1024-priced; one process per case is 49 / 49. Not compared yet with the
  base tree in one process (no such run exists; the release ran ccl per case). Probe: the same single-process run on
  origin/tcheda/automatmul (GCL).
- **NAT-1: fused bias, what is left.** Fused (§2.24, NAT round 2): a row bias in any float dtype (bf16 / bf8 / bf4 /
  fp32: its CB format), interleaved or sharded (read through its TensorAccessor), with any output placement, in BANDS /
  GATHER / 2D / 1D, on prepared, in-place and tile-by-tile weights. Not fused: ROWS (the planner adds bias_add_us and
  picks another mode when it is cheaper; ROWS shares astream_out / compute.cpp with BANDS, its builder needs the bias
  CB, args and io slot), SwiGLU (tt-metal has no fused SwiGLU), a full [M, N] bias (tt-metal adds it separately too).
- **NAT-9: l70_qkv in place is 1.15x tt-metal** (§2.24): the in-place interleaved read of a weight with 5 tile columns
  per bank (N = 1280) runs 64 % slower than BANDS' price (the strips' rate). ISR's division-free in-place row reader
  (tcheda/automatmul-isr b6957ea735d) measured 0.810 of tt there on a Galaxy: not duplicated here. 1D at one row tile
  (tt-metal's best config for it) was tried as a decode candidate and not enabled (NAT-8: its price does not order it
  against BANDS reliably).
- **NAT-2: transpose_a. CLOSED (round 4, §2.24):** read in place by 1D / 2D (swapped tt-sender strides, AMM_IN0_TR);
  a sharded / tiny-tile / batched transposed input is still transposed first (as tt-metal's MC / DS / BHS). Original
  note: transpose_a (tt-metal accepts it on BH, round 3). transpose_b on a plain DRAM-interleaved [N, K] weight is read in place (round 2: swapped tile
  strides, AMM_IN1_TR). transpose_a still runs ttnn.transpose per call (tt-metal reads it natively in 1D / 2D /
  reuse: the in0 readers' tile index swap and an in0 tile transpose in compute).
- **NAT-3: batched weights [B, K, N]: the batched mode (round 3).** A weight [..., B, K, N] (DRAM interleaved, or
  DRAM height-sharded by batch) is read in place (WeightLayout batch, il); input batch b meets matrix b (matmul_io
  does not fold). Program (mm2d_program build_batched_program, an Automatmul2DChunk with bq / bg): core i = g s + x
  (s = Nt / pcn column parts, bg batch groups) computes columns [x pcn, (x + 1) pcn) of batches [g bq, (g + 1) bq),
  every core its own in0 sender (automatmul's, SKIP_MCAST, AMM_NOB = bq: batch j's rows j Mt Kt pages on; a sharded
  activation through its TensorAccessor, AMM_IN0_ACC) and its own in1 sender-writer (tile by tile with tt-metal's batch
  loop: KtNt / MtNt per batch, bcast_B 0), both one block ahead in three slots (AMM_IN1_PIPE / IN0_NSLOT 3, NAT-15);
  compute runs one phase per batch (XRS_NPH). No multicast. Priced (cost2d::plan_batched, C++ only): per K block the
  slowest of the in1 block (C_ISS1_BLK + C_REQ1_ALONE per request), the in0 pages and the compute; per batch the last
  block's compute, the activation and the output write; one first read latency per core; the cores against the DRAM
  channels (a weight height-sharded by batch: the min(8, G) banks its groups read at once, NAT-14) and, for an
  activation L1-sharded on a few cores, those cores' serving (NAT-14); period() for the launch.
  Measured: NAT_HANDOVER §8 (`fp_model/nat/bt_probe.py`, `bhs_probe.py`, `bmm_probe.py`). Not native: a fused bias;
  SwiGLU.
- **NAT-13: a sharded activation in the batched mode: CLOSED (round 3).** tt-metal's in0 sender with SKIP_MCAST is
  still not readable by GRD's launch check (program_mcasts skips SKIP_MCAST only for automatmul's own senders; the
  guard is GRD's, unchanged here), so automatmul's own sender reads a sharded activation through its TensorAccessor
  (AMM_IN0_ACC): DeepSeek's L1 height-sharded wkv_b input is read in place.
- **NAT-14: tt-metal's batched DRAM-sharded I/O: CLOSED (round 3).** The weight height-sharded by batch (WeightLayout
  bpb: whole batches per bank) and the L1 height-sharded activation / output are read and written in place. Two
  mechanisms the interleaved price missed, both priced from existing constants: a batch lives in one bank and a group
  reads its batches one after another, so min(8, G) channels serve the weight at once; and the activation's few shard
  cores serve every column core's reads one at a time (noc::T_SVC_L1 + the response's flits per 2 KB page): with
  s = Nt / pcn > 1 that serving, not DRAM, sets the time (128-head wkv_b2: pcn 1 measured 103 us, pcn 4 30 us).
  The experts shape on this I/O (B 4 padded to 8 banks) stays bank-bound (one 17.6 MB batch per bank, ~670 us);
  tt-metal refuses it.
- **NAT-4: weights read in place, what is left. CLOSED for L1 and fp32 weights (round 4, §2.24):** L1 interleaved /
  WIDTH / BLOCK_SHARDED and float32 weights are read tile by tile in place; an L1 HEIGHT_SHARDED weight is refused
  (tt-metal refuses it; automatmul's read of one gave PCC 0.017). Original note: DRAM interleaved with any N and [N, K] are read in place (round 2);
  L1-resident weights (the same TensorAccessor read works; the read is priced only for DRAM banks), fp32 weights (a
  WeightDtype and its unpack / compute cycles) and DRAM height-sharded / ND weights (batched, NAT-3) need prepare_weight.
- **NAT-5: block-float activations in tiny tiles. Round 4: native in 16x32 tiles at M <= 32 (one batch)**, the BANDS
  tiny-tile reader stepping by the buffer's aligned page size (§2.24). Still not native: block-float 16x32 above M = 32
  or with batch dims (tt-metal's 2D / 1D / reuse take 16-row in0 tiles; automatmul's 1D / 2D programs are 32-row only),
  refused rather than typecast (the typecast returns wrong data); bf16 16x32 above M = 32 is converted to 32x32 tiles
  (to_layout). Native for both: 16-row tiles in the 1D / 2D programs (in0 / out CB tile dims, matmul_block instead of the
  row loop, the planner's Mt in 16-row tiles). Original note: tt-metal accepts bf8 in 16x32 tiles on BH (8x32: refused; bf4
  16x32: runs at PCC 0.985). automatmul converted them with ttnn::typecast to bf16, which returned wrong data (PCC
  0.02 / NaN on a BH Galaxy chip): refused since round 3 (ValueError). Native needs the tiny-tile BANDS plans to read
  544 / 272 B block-float pages (not 64 B aligned: the readers' bank strides assume aligned tiles).
- **NAT-6: fused selu / softplus: native (round 3);** priced from their measured pack-thread cycles (act_probe,
  test_act_selu_softplus_cycles, QB2: tt-metal's forms run the whole tile whatever the rows: selu 1399, softplus 876
  cycles per tile) in ACT_AB (C++ and _pyref).
  fp8_e4m3 / mx formats: not tt-native on BH (no tiled tensor of them: round 3 evidence above).
- **NAT-7: untilize_out and the prefetcher; sub_device_id native (round 4, §2.24).** sub_device_id plans and runs on
  the sub-device's rectangle (1D / 2D). untilize_out and global_cb stay as below (evidence re-run in round 4:
  `fp_model/nat/accept_probe.py`). Original note: tt-metal's untilize_out returns wrong data on BH (PCC 0.07, round 3),
  so automatmul's conversion (to_layout after the call) is the only correct path. global_cb: tt-metal refuses a
  worker-sender global CB; its DRAM-prefetcher path (BH models run use_prefetcher=False) not established. sub_device_id:
  accepted by tt-metal on BH, refused by automatmul (its plans use the whole grid: planning inside a sub-device's core
  range is the change).
- **NAT-8: the NAT paths' assumed terms, measured** (round 2, `fp_model/nat/nat8_probe.py`, QB2 qb2-120-p04t03,
  tree 243e614c3c6, `fp_model/nat/results/qb2_n8/probe.jsonl`: paired whole-call differences, one feature toggled):
  - the fused bias pass (BANDS M 32 / 1D M 128 / 2D M 1024 at K 2880, N 4096): measured +0.80 / +1.24 / +0.02 us
    sustained against +0.47 / +0.45 / +0.45 priced. Within 0.8 us of the call (0.6-3 %); constants kept.
  - the native 2D route's sharded input (M 1024, K = N = 2048, L1 output, against L1 interleaved: 61.5 us measured,
    59.7 priced): height-sharded 8 cores +0.2 us (priced +0.4), block COL_MAJOR 4 x 8 +0.9, block ROW_MAJOR 8 x 4 +4.0,
    **width-sharded 8 cores +9.9** (priced +0.4). The page issue cost assumption holds (height / COL_MAJOR); the shard
    core's port is under-priced where every in0 sender reads the same shard core for a K block (width shards, and
    block shards with one K column per sender row): NAT-10.
  - sharded output writes (L1 interleaved input): block 8 x 4 -0.1 us (priced 0), **height-sharded 8 cores +16.6**
    (priced 0): every core of a grid row writes into the same output shard core (destination sharing): NAT-10.
  - the tile-by-tile weight read (il / trb): 1D within -5 / +2 % of its price (M 32 / 128); 2D over-priced 20-28 % at
    M 32 / 128 (so the planner keeps 1D there, which is also faster) and under-priced 6 % (N 4160) / 10 % ([N, K]) at
    M 1024 (the [N, K] path's matmul_block, priced with the row loop's cycles).
  - 1D at one row tile against BANDS (M 32; K x N 2560 x 4160, 4096 x 14336, 4096 x 2048, 2560 x 4096; L1 and DRAM io):
    1D measured 0.2 us faster (4096 x 14336) to 2.8 us slower than BANDS; 1D's price within -0.25 / +1.8 us, BANDS'
    within -0.9 / +0.6 us of the measurement. Too close for the prices to order them: not enabled (§2.24 round 2).
- **NAT-10: shard-core port sharing in the native 2D route. Round 4 data, not closed** (BH Galaxy a09u08, 75 W,
  `fp_model/nat/r4/price_probe.py` n10in / n10out, `r4/results/glx4/price.jsonl`; M 1024, K = N = 2048 bf8, plan 2D):
  input side: L1 interleaved in 76.9 us (priced 75.6, 88 cores); width-sharded on 4 / 8 / 16 / 32 cores and block 8 x 4
  / 4 x 8: the native 2D plan (tt sender, transposed, 64 cores, ibw 4) priced 104.5 for every shard count, measured
  104.2 / 100.0 / 98.6 / 97.9 / 97.4 / 97.3: within 0-7 % above the measurement, the shard count's effect (6 % from 4 to
  32 shard cores, the port share) not in the price but the plan is the same one, so the pick does not move. Output side
  (L1 interleaved in, height-sharded out on 4 / 8 / 16 cores): priced 77.7 / 75.6 / 75.6, measured 102.9 / 100.0 /
  93.3 (+20-33 %): the writers of a grid row into one shard core. Port time alone (the shard's bytes at LINK_B) is 8-15
  us of the 16-26 us excess; the rest is the writers' per-subblock write barriers queueing at the shared destination
  (not derived: needs per-writer stamps of the barrier waits). It does not move a pick (2D is the only native plan for
  these outputs; tt-metal refuses height-sharded outputs at M 512+, §2.24 round 2). Original note: the in0 senders reading one
  shard core per K block (in0_shard_cap prices a per-sender share of LINK_B_CLK, which the measured +9.9 us shows is not
  the binding term) and the writers of a grid row into one output shard core. Price both as a per-K-block (per output
  block) port-time term: the bytes one shard core serves (receives) per block over LINK_B_CLK x f, in the in0 (writer)
  critical path; then re-measure with the probe. tt-metal comparison for height-sharded outputs is not in the CMP yet.
- **NAT-11: the [N, K] read's bank convoy. CLOSED (round 3).** trb_n2k_m32 (M 32, K 2048, N 7168) ran 52.2 us against
  43.2 priced (Galaxy). Not the compute: with the matmul dropped (AMM_DEBUG=SKIPMM=1) the old path ran the same, so it
  was data movement. With Kt % 8 == 0, tile (k, n) of an [N, K] weight is page n Kt + k in bank k % 8: one K row of
  every column sits in one bank, and the stock read walks the block row by row, so every sender sent its pcn requests
  for row k to the same bank at the same time, then all moved to the next bank (tt-metal's 1D does the same). The
  block is now read column by column (AMM_IN1_COLREAD: consecutive K rows, consecutive banks; same CB placement).
  Measured on the Galaxy (`fp_model/nat/trb_probe.py`, `results/glx_trb`): 44.4 us at the planner's 1D ibw 8 / 45
  cores (priced 43.2), 43.5 at ibw 16; tt-metal's best 1D on the same [N, K] weight 47.2 (ibw 16, 120 cores): 0.94.
  trb_m32 (pcn 1, no convoy) 33.0 vs tt 33.3. The pricing (page-map bank loads per K block) was right once the order
  was; the matmul_block path costs nothing visible at M 32.
- **NAT-12: 1D's core count for a tile-by-tile read. Round 4: the pick is the measured best** (BH Galaxy a09u08,
  `price_probe.py` n12, forced AMM_1D_PCN): M 32, K 5120, N 31040: the pick (97 cores, ibw 16) 446.2 us, every forced
  slice width 452-474; N 62080: the pick (97 cores, pcn 20) 885.8, forced 886.9 (the same configuration) to 915.2. The
  price is 2-4 % under the measurement and nearly flat (869-879) where the measurement spreads 3 %; the 47-core pick of
  round 2 came from the tie rule, which the even bank spread for [K, N] avoids. The residual spread does not follow the
  core count monotonically (54 cores 915, 61 902, 70 903, 81 915, 89 897, 97 886, 108 910, 115 901): run-to-run and
  ibw effects of the same size, so no core-count mechanism is priced. Original note: The 62080-column head
  (M 32, K 5120, il) priced 867.8 us at 97 cores and 867.0 at 47 (0.1 % apart: the 1D tie rule then prefers fewer
  slices); measured 878.8 vs 925.7 on the same Galaxy chip (5 %). More cores issue the tile requests in parallel; the
  per-core request term (nreq_max x C_REQ_IN1) is not the binding one in either price. Measure the issue rate per
  core for one-tile requests at 40-100 cores and price it; until then cost1d keeps the even bank spread for [K, N]
  (which picked 97 cores) and uses the page-map bank loads only for [N, K].

- **NAT-15 residual (round 4): analysed, not landed.** Galaxy re-measurement after the round-3 kernel fix
  (`r4/results/glx2/bmm.jsonl`): every batched row below tt-metal (wkv_b1 0.88 / 0.87, wkv_b2 0.92 / 0.96, 128-head
  0.91 / 0.59, experts 0.79 / 0.61, interleaved / tt's batched DRAM-sharded I/O). The price's flatness across core
  counts: a per-core event model of the three RISC loops in kernel order (`fp_model/nat/r4/an/batched_model2.py`, from
  existing constants: the in1 reader's serial issue -> barrier -> push and its per-batch output write with a full ack
  per subblock, the partials reload, the activation's NoC1 row link, read-ahead taken only when compute has freed the
  slot) cuts the residual from median / max 0.16 / 1.0 to 0.08 / 0.29 on QB2 bt8 and 0.17 / 1.0 to 0.08 / 0.33 on the
  Galaxy (bt7 the same). Picks: wkv_b1 +12 -> +9 % of the measured best, wkv_b2_all +8 -> +4 %, wkv_b2 unchanged, but
  experts4_gu +0 -> +12 % (it measures 202 -> 234 us as ibw grows, which no existing term explains: request-queue depth
  or DRAM row locality). Not landed while it regresses a shape; the C++ port (236 lines, plan_batched only) is in
  `fp_model/nat/r4/an/plan_batched_nat16.diff`. Measurements that would settle it: experts G4 ibw 1 vs 15 with
  AMM_SKIP_MM (data movement or not), then the block issue split around a barrier (queue depth vs locality); stamps of
  the in0 prefetch taken / skipped and issue -> barrier cycles on wkv_b2 pcn4 G1 ibw1. Original note (round 3): Mechanism: the stock in1 read (and the in0 sender with two
  slots) waited for each block's reads before issuing the next, one read latency per block (L_RD_IN1 / L_PAGE_DRAM),
  during which the core had nothing at the channels; with every core on the same block schedule the channels idled
  with it. Measured: per extra K block +0.23-0.34 us on wkv_b2 / 128-head wkv_b2 (ibw 2 vs 4, the old kernel), the
  pick (smallest ibw, priced without that latency) 3-13 % above the best. Kernel fix: both readers one block ahead
  in three slots, across batches too (AMM_IN1_PIPE, IN0_NSLOT 3); the price drops the per-batch latency (one per core).
  QB2 after (`results/qb2_bt9`): wkv_b2 7.57 vs tt 8.45 (0.90), 128-head 38.0 vs 41.8 (0.91), wkv_b1 9.43 vs 10.49
  (0.90). Residual: the price is flat across core counts where the measurement is not (wkv_b1: 64 cores 8.1 us, 16
  cores 10.8, both priced ~6.8: the cores' own request streams and the channel time add rather than overlap there;
  not derived), so the pick is within 0-16 % of the measured best, all below tt-metal.
- **NAT-16: the L1-weight 1D price, what is left (round 4).** With the response-link and contended-landing terms
  (§2.24 round 4 L1W) the pick is the measured best, but pcn 1 / ibw 32 / tt (64 slices, 64 KB in0 blocks, a 12 x 6 box)
  is still priced 10.2 against 12.3-13.5 measured (the same plan 12.3 and 13.5 in one session), and the pcn 1 amm rows
  are priced 1.6-1.9 us over. Measurement: stamps of the per-block read barrier, credit wait, multicast flush and flag
  of the tt chain from (11, 5) into the 12 x 6 box with and without the slices' 32-tile L1 reads, and at 12 x 3.
- **NAT-17: sub_device_id decode near tie.** CLOSED (round 4, §2.24 round 4 sub-device 1D price). Before: sub84_m32 (8 x 4
  sub-device at (0, 0), M 32, K = N = 2048 bf8) picked 1D pcn 2 / ibw 8 / tt on 32 slices, priced 14.8 against 17.86
  measured, interleaved ABBA 1.0082 [1.0063, 1.0101] of tt-metal's 1D 8 x 2 / pcn 4 (17.74). After (1b081c938ad): the
  pick is pcn 4 / ibw 16 / tt on 16 slices, 17.24-17.26 us against the sweep's best 17.10 (pcn 4 / ibw 8; 1 %), ABBA
  **0.9691 [0.9690, 0.9693]**; the CMP sub-device cells 0.91-0.97 (`r4/results/glx6`). What is left: the 1D price on a
  sub-device is still 8-12 % under its measurement, flat across the plans (the pick does not depend on it).
- **IO-5: in-place reads of any interleaved weight.** CLOSED (NAT round 2, §2.24): a DRAM-interleaved weight with
  ceil(N/32) % 8 != 0 (Qwen3.8 GDN N = 4120 / 4160, the 62080-column head) and a plain [N, K] weight with transpose_b
  (DeepSeek) are read in place tile by tile through the weight's TensorAccessor (1D / 2D: tt-metal's own read).

- **GRD-1 (2026-12-02): K6 inside one broadcast chain is not enforced.** The ISA rule names "another broadcast ... from
  any initiator", which includes a chain's own previous transaction; its mitigation is to have every broadcast
  acknowledged before an unlinked one starts. The 2D / 1D / CCL in0 and in1 senders meet it: a block waits for every
  receiver's ready increment, which each receiver sends after it saw the previous block's VALID, so the previous
  tail has passed every link of the tree. The astream family and wdist do not:
  (i) S > 1 senders of a group into one rectangle: sender s + 1 reserves chunk c + 1 after chunk c's valid word reached
  it, i.e. one destination; (ii) a sender's two rectangles in turn (L1S gather groups, `AMM_ONERECT=0`): the second
  reservation follows the first's closing packet after a flush; (iii) a resident single-sender group (Da >= NB) and
  wdist: block b + 1 after a flush of block b, on the same tree. Ring groups (Da < NB) are credit-gated by every
  member, which drains chunks < c, but not (i) / (ii) inside a round. Count: K6-chain pairs in 606 of the 1474 sweep
  signatures (anchor 7; BANDS onerect 244, aside 15; GATHER 334; MLP 13), plus every (iii) chain (not counted: one
  tree). No hang has been attributed to it (every BANDS / ROWS / gather / MLP release test and benchmark; GLX-11 is a
  1D plan, whose sender is credit-gated). Refusing it would refuse every BANDS, L1S and ROWS plan. Fix candidates,
  kernel-side, each to be priced and measured: (a) wait for the previous transaction's acknowledgements before the
  next reservation (a tree round trip per chunk: ~2 + 16.06 H cycles plus the acks' return, 0.3-0.5 us at H 10-20);
  (b) S = 1 and one rectangle per group removes (i) / (ii) and leaves (iii). Coordinator's decision; reported by
  `_guards.mcast_violations(..., chains=True)`.
- **GRD-2: the pricing models' multicast trees are transposed.** `_noc.mc_tree` (both NoCs: start row, then every
  column) and `_cost_bands.reserved_links` on NoC0 (start row east, then every column south) route the fan-out with a
  row spine; the ISA's X-major broadcast (`Diagrams/Src/NoC.lua`) has a column spine at the start column and fills
  rows. Link totals per rectangle agree, so single-tree costs are unchanged; which other flows a tree shares links
  with differs (`_noc.Sim`, `mc_resources`). The guard uses the ISA tree. Re-price with it (parity) when a conflict
  term next moves.
- **REL (2026-11-27): release state and the 11-27 gap ledger.** Floors rebuilt on each die's own contour with the measured k(1) (CLK-1 / CLK-3 for the floor), the live model's split of every point's gap, the strongest-tt comparison of the live tree (ABBA, stamped AICLK, 10-call and P ratios), the pick changes since MAIN's 09:45 tree with a same-die A/B, and the hang / incident inventory: `qwen38-mm-bw/fp_model/RELEASE_STATE.md`, `qwen38-mm-bw/fp_model/ledger/LEDGER_1127.md` (tools and data `qwen38-mm-bw/fp_model/rel/`). No op code changed.
- **CLK-1: the floor's DUTY_K.** `fp_model/ledger/joint_bound_1126.py` extrapolates the live table to the floor
  kernel's duty 1: k(1) = 1.29 (bf8 LoFi) / 1.23 (bf4) / 1.06 (bf8 HiFi2) / 1.00 (bf16 HiFi4). The measured points
  (§2.10 CLK) give 1.175 / 1.172 / 1.085 / 1.036: the floor's LoFi power per cycle is over-stated by ~10 %. Most prefill
  floors sit on the 0.800 clamp either way; use the measured points for the floor (it has no in-situ duty problem).
- **CLK-2: ROWS writes.** 2D keeps its split (row 0 / column 0 on NoC0, interior NoC1): writers alone it beats
  all-NoC1 by 19-28 % (§2.18 CLK). ROWS writes from astream_out (NoC0 on most cores) spread over the whole run; its
  wdist RISC is idle after the weight distribution and could write on NoC1 (`amm_out_r1.h` pattern), but astream_out
  is shared with BANDS and under R2's edits. Price the ROWS writes with the paced form first; 2 rc7b points pick ROWS.
- **CLK-4 (closed by N14, §2.18): 1D's price vs M.** Was: on p03t08 the live 1D price is 4-9 % under at M = 64 / 128 DRAM (sq4k M=128 1D 44.2-45.8
  priced vs 48.5 measured) and 13-25 % over at M=256 (lmh_odd NoC1 120.3 vs 105.1; lm_head 1D 90.5 vs 80.0). The
  write phase is neither (NoC0 = NoC1 at M <= 128, paced within 2-3 % at M=256). Until it is found the paced write
  price stays off (§2.18 CLK) and lm_head M=256's 1D (-17.5 %) is not picked. Next: N12 per-block stamps on sq4k
  M=128 1D vs its BANDS pick.
- **CLK-5: in-situ FPU duty.** `kernel_busy` takes the duty from the compute cycles per pair; plans that wait on data
  run at another duty. The re-measured DUTY_K top points (§2.10 CLK) are right for the probe kernel but split the
  clocks of k512 M=512 ibw 8 / 16 and gdn_inproj bf16 M=4096 ibw 8 / 16 that run at the same AICLK in situ. Next: the
  in-situ duty from the zones (MVMUL cycles over the kernel span), then land the table.
  - N16: not started. The combined A/B's 233 clocked records (M = 64-512) are priced within 0.02-0.03 GHz mean |diff|
    of their measured sustained AICLK (`fp_model/n16/out/ab/times.jsonl`, `clk` vs the plan's f); the split lives at
    larger M.
- **CLK-3: per-die contours for the ledger.** `ledger/joint_bound_1126.py` / `build_ledger_1126.py` price p04t04 on
  p03t06's contour and p01t01 on 236461 + W8b; the CLK records (`fp_model/contours/*_clk.json`, §2.10) are measured on
  32-110 cores with the clamp censored. Rebuild the ledger on them.
- **R1-1: 1D in1 slots 3 vs 2 (attn_70b_tp4 M=64), N10's `_mode1d`.** ns1 3 is 3.0-4.5 % slower (L1) and 2.9-5.2 % (DRAM)
  than ns1 2 on p03t08 / p01t01, with equal device cycles under the profiler (+0.3 %). rc7a picks 3 because
  `strip_hol_cyc` adds 0.07 us to ns1 2. Find what makes the third slot cost wall time (AICLK under TDP is the
  candidate; it needs a clock reading taken without telemetry polling), price it, and re-rank ns1 (§2.18 R1).
  - N12: the loss is in the kernels (in1 CB depth >= 3 lets a saturated door serve its last-merging reader late),
    not between programs; N11's "outside the kernels" came from zoned profiles (§2.18 N12, §4 N12-4).
- **R1-2: a ring activation coupled to its slowest member.** k16k M=64 P1c1k2 Da 8: 47.4 us measured, 44.75 priced
  (= the resident Da 32's price, 43.95 measured). Credit waits of 3.7-4.9 k cycles at two chunks follow the members of
  the latest weight readers (W_READ ends 29-55 k): the unequal door shares of N9 (d_small). The 900 KB tie rule now
  avoids this case (`_bands.l1b_tie`); the price still lacks it.
- **R1-3: ring cadence.** k16k M=32 P1c1k1: 3552 cycles per chunk priced vs 3757 measured after R1's three terms.
- **R1-4 (partly closed, §2.18 R1 "port"): the compact layout's row-2 weight readers.** Port arbitration (`CH_PORT`)
  explains the bank 0 / bank 4 interaction about halfway (bank 0 with bank 4 only: 7833 priced, 8592 measured) and
  flipped mtp_fc M=32 L1 back to aside on p01t01 (6.77 us). Open: (a) the rest of that pair's loss: the shared row-11
  link delivered 57.5 B/clk to the two doors' interleaved streams, not 64; (b) bank 0's further lag with banks 1-3
  (mask 15: +720 cycles, priced 0; their requests share column 0 with bank 0's); (c) on p03t08 (anchor 6) mtp_fc M=32
  L1 still prices compact (7.97) under aside (8.52) and runs compact (8.46, = rc7a) where aside measures 7.19; and
  T_GAP_US over-prices this small program by ~1.3 us for both.
- **R1-5: `l1s_astream.cpp` still reads 4 chunks ahead** (no ACT_RA define, no after-multicast read-ahead) while
  `_cost_bands` prices ACT_AHEAD 2 for every BANDS program, L1-sharded input included.
- **R2-1: output writes against the weight streams in every mode.** `_cost_bands.wr_chan` prices BANDS' DRAM output
  pages landing in channels whose readers still stream (48.7 cycles per 2 KB page; measured 47-63, gdn bf16 M=128) but
  only as the detail `wr_delay`: `WR_CHAN_PRICE` stays off until `_mode1d` / `_cost2d` price the same mechanism for
  their writers, so the modes stay comparable. Also open: the 0-15 cycles per page above the bytes (turnaround?).
- **R2-2: the ring's two unpriced effects (retire `_bands.wr_tie`'s 3-lap bound).** A ring activation holds every member
  to the slowest member (R1-2): it defers the output writes to near the end of the weight streams (the model's ring
  delivers its last chunk at 37 us where the op's leaves at 43 us, gdn bf16 M=128) and can stall every member at each
  slot reuse (qkv4k M=128 +3.85 us, k16k M=64 +3.4, ff2_70b_tp8 M=64 +1.5). Both need the per-reader weight arrival
  timeline (far readers starve early, G35: reader (5, 4) got 30 % of its strip in the first 55 % of the op).
  - BSM: offline, the model gives the 7 pairs' full shape and 900 KB twin the same price and the same `wr_delay`
    (`fp_model/bsm/r2pairs.py`): its ring never falls behind, so neither effect can be priced until the readers' unequal
    shares are (a bank's readers finish 100s of us apart in the stamped stream probe, §2.18 BSM G29b; G35). Bound kept.
  - BSM2: the per-reader shares are the request tree's round robin (§4 BSM2-1); the 3-lap bound stays until it is priced.
- **R2-3: the ring-vs-resident tie elsewhere.** Only the 7 measured pairs back the 3-lap bound; any new shape whose
  twins tie with wr_delay > 0 near 3-4 laps is a candidate for a same-die A/B (`AMM_BANDS_L1=900` forces the twin).
- **R2-4: mtp_fc M=32 L1 on p01t01: 7.01 us** (exabox 236902, aside, the plan of R1's 6.77 in 236527). Not an R2 pick
  (L1 output: wr_delay 0, picks identical); the tree also carries N12 / N13 / VOC changes since R1. Unmeasured: rc7c
  on the same die.
  - BSM, p11t03 d0 (runC, main): amm L1 8.36 (compact pick) vs tt-metal 9.98 (`1d_in0 g10x1`): no tt win on this die;
    the DRAM-input pick runs 7.46, so the L1 pick is the slower one. Stamped: the compact layout's weight blocks land 0.9 us
    later than priced (6.68 vs 5.77 us last block, own clock). The aside / onerect variant run (`bsm/hw/cases_r6.txt`) was
    queued when p11t03 became unreachable (20:45 UTC); open.
  - BSM2, rerun on p01t01 (exabox 239279, live op): auto picks P1c1k1 aside (no compact on this die) 6.82 us, DRAM
    input 7.55, onerect 7.47, k2 7.59: the L1 pick is amm's fastest there. p11t03's slower compact pick is that die's
    compact weight reads (+0.9 us); closed for p01t01, the compact layout stays R1-4.
- **X4-1: the decoupled RS reader's NoC1 DRAM return rate.** X9 (§2.17.X9): `price_rsd` prices every placement as a
  whole call with a door term for NoC1 readers (live at wo, silent at down with XRD_RD_NOC1_US 0.11), and the
  accounting shows the return depends on the reader's row (matmul rows 0.17 us per pair, free rows ~0.05): (a) is now
  a door-and-row share. Mechanism found by X5 (§2.17.X5): the readers' NoC1
  reads and the matmul's NoC1 output writes share the NoC1 doors (~6.5 accepted per door, the rest queued per entry
  link, N9); DEPTH reads per door at DEPTH pairs in flight. DEPTH 8 now (16 stretched the matmul's last phase by
  14 us). Open: (a) price the door share in `_noc` (the matmul writers' and the readers' requests per door per phase,
  REQ_DOOR_ACC) so DEPTH and the placement come out of the model rather than an A/B; the reader's return is still the
  measured 0.11 us per pair (`_ccl.XRD_RD_NOC1_US`); (b) down's row + NoC1 placement (readers on NoC0, off the
  matmul's NoC1 doors) by the same price: X4 measured it 2-6 % faster at down 2048, `choose_workers` prices only the
  worker loops; (c) splitting the P / R reads over both RISCs' NoCs was not built: it moves half the reads off the
  NoC1 doors but onto the sender RISC (+~0.03 us per pair on a ~0.17 us loop) and NoC0's doors (the weight readers').
- **X4-3: choose_rs at wo S <= 128.** CLOSED by X5 (§2.17.X5): the split is priced with the RS's run time (its dispatch
  lands during the matmul); picks match the measured best at every 27B RS shape on p01t01.
- **X4-2: FusedRSD and odd M chunks.** CLOSED by X5: the plan search keeps chunk rows even (`rsd_mult`).
- **X5-1: why tt-metal's RS -> RS dispatch does not overlap** (launch messages 4.5 us after the previous RS ends,
  kernels 4.2 us later) while mm -> RS and RS -> mm do (12-25 us early). Suspected: the per-core kernel config ring
  holds one RS configuration, not two. Matters only to back-to-back tt-metal CCLs; probe: the ring's size vs the RS
  program's per-core config bytes (dispatch logs).
- **X5-3 (closed by X6, §2.17.X6): one FusedRS1 PCC nan** (down 1024, die 2, fresh process). The summed R gate let one neighbour's phase k + 1 stand in for the other's missing phase k; per-worker gates fixed it (0 / 56 skewed calls, 0 / 254 natural processes bad, against 22 / 24 and 2 / 149 before).
- **X5-2: the matmul's sustained clock.** X9 (§2.17.X9): the RS / AG prices now run at the call's contour clock with
  the worker loops as cycles: wo within -1.8 .. +5.4 %, fused AG gdn_out -4 .. -6 %; down still 8-14 % under (§4
  X9-3), gdn_in's full-grid 2D -17 % (open). Every RS path's price is the cold-clock pipeline; sustained on p01t01 the
  matmul alone runs 27 % slower (wo 512 68.8 vs 54.0 us profiled cold) and less so when interleaved with low-power
  work (the split's "overlap" at S >= 512). The chooser's picks are right on every 27B shape, but the absolute prices
  run 10-20 % low (§1.8 / G7).
- **X7-1: the RS paths' cost of the NoC1-door headers.** CLOSED by X8 (§2.17.X8): two mechanisms, measured per RISC.
  M1: NoC1 senders whose route shares the Ethernet row with other sender streams and the receiving router's writes to
  banks 0 / 4 lose rate inside their own write issue (die 1's backward pair on p04t03: 0.21 -> 0.28 us per packet);
  M2: NoC1 readers share the NoC1 doors with the router's R writes (FusedRSD rows + NoC0: 0.107 -> 0.134 us per pair).
  FusedRS1 now places its workers by `choose_workers` (distinct rows, NoC0 senders: no M1), which halves its cost.
- **X8-1: M1's rate.** MECHANISM FOUND by X9 (§2.17.X9): the senders' one static VC number per row-1 link, held
  by blocked 66-flit packets (8-flit VC buffers); a flit-level model reproduces X3 ethcap within 5 % and this M1 within
  4 %. Its plan-time form is §4 X9-1. Was: A NoC1 sender stream sharing an Ethernet-row link with two other sender streams and the router's
  bank-0 / 4 writes loses ~30 % of its packet rate at a link max-min leaves unsaturated (~57 of 64 B/clk): N7's open
  shared-link rate (eth_stream_times OPEN; N8's serial-loop form predicts ~+24 cycles per packet, measured ~+95). Until
  it is priced, `choose_workers` keeps the T_PKT_US cap for any shared NoC1 route (now including the router's door
  writes, `rx_door_links`), and `XRD_RD_NOC1_US` stays at its pre-X7 0.11 (M2 makes it 0.134; raising it alone would
  push FusedRSD onto the NoC1-sender placements, measured 9-19 % slower at wo). Probe: two sender streams on one row-1
  link with and without a third, and with a fabric RX stream into banks 0 / 4, per-packet busy time (x8 patch_acct).
- **X8-2: FusedRS1's sustained residual.** X9 (§2.17.X9): part was the prices' clock (each quarter-N phase's own
  clock, worker loops as us at 1.35 GHz), fixed; what is left at down is FusedRS1's chain (late R gate, 0.24-0.30 us
  per packet on the chain), §4 X9-3. Was: With the X8 placement FusedRS1 still measures +3-5 % at wo 1024 / 2048 and
  down 2048 sustained against the same placement before X7, but only +0.4 % / +1.7 % in eager single-call profiles,
  whose stream loops are unchanged. Suspect: call-to-call die skew in a trace (the ready handshake) or the clock under
  sustained load (X5-2); probe: profile a traced run of 10 calls pre / fixed with XRS_PZ.
- **X8-3: FusedAG keeps X3's placement** CLOSED by X9 (§2.17.X9): FusedAG places by `choose_workers` with the gather's
  loops (distinct rows + NoC0 where a free column exists); on p01t01 within -1 .. +1.2 % of the old placement. Was: (free row, NoC1 senders) and so M1 (X7: gdn_out +1.4-2.2 %). `choose_workers`
  with the gather's loops would put it on distinct rows with NoC0 senders where a free column exists; X3 measured the
  one-row NoC0 swap 16 % slower, distinct rows untested for the fused gather.
- **X8-4: FusedRSD with row + NoC0 senders stalls at wo 512 on the fixed kernels.** X9 (§2.17.X9): reproduced 1 in 3
  trace processes, never eager (0 / 8 calls, also under the watcher); no protocol race (from the code); hypothesis and
  its confirmation plan in §4 X9-4 (hang reproductions need the coordinator's go). The exclusion stays. Forced (XRD_PLACE=row, XRD_NOC=0),
  wo 512: no completion, twice on p04t03 (x8 04, with another session's job on the node; x8 99 alone on a fresh hold:
  240 s timeout, the device then needed a new hold); wo 2048 / down 1024 / 2048 complete in the same placement. Never
  chosen (priced a tie with row + NoC1, which wins the tie-break; measured 3-50 % slower), and since X8 excluded from
  `choose_workers`' automatic pick for FusedRSD (`exclude`). The pre-fix kernels complete the same case (x8 995, fresh hold:
  116.2 us, PCC 0.999962), so the stall comes with the NoC1-door headers. Next: the watcher on that one case (which RISC
  waits on what), pre vs fixed.
- **X9-1: M1's closed form for the plan-time chooser.** X9 found M1's mechanism (one static VC number per row-1 link held
  by blocked sender packets, §2.17.X9) and `fp_model/x9/m1/m1model.py eth_stream_times_vc` prices it (X3 ethcap within
  5 %, X8 M1 within 4 %), but by simulation (~1 min per choose_workers call). `choose_workers` keeps T_PKT_US as the
  shared-NoC1 cap (0.227 vs ~0.28 under M1). Needed: a closed form (per (link, VC number) hold time from the merge
  tree) or a cached per-geometry table built at mesh open. Probes that would settle the one assumed constant (8-flit
  per-VC buffers): a lone static-VC sender's posted 16 KB rate over >= 3 idle hops (<= 51 vs ~61 B/clk); X3 tx4 with
  the senders on VCs [1, 0, 3, 1] (204 vs 301 cycles per packet predicted). Fix candidate: the senders that share a
  row-1 link on different static VCs (router L1 writes, not DRAM: D31 does not bind); needs our own adapter send path.
- **X9-2: the p04t03 mesh contour and the RS calls' sustained AICLK.** X9 prices the fused RS calls at the contour clock
  of the call's matmul activity; p04t03 has no `_clockcal` cache (default contour used); its die 0's in-situ points sit
  2.5-5 % under it. Probe: `_clockcal.calibrate_clock` on that mesh, and AICLK read from Delta wall / Delta host inside
  test_x9's sustained trace per path.
- **X9-3: FusedRS1's chain at down (what X8-2 still is).** At 1.35 GHz the X9 price is 408 us at down 2048 against 443-485
  eager; the phase-2 R gate opens ~28 us late and the chain's transfers run 0.24-0.30 us per packet vs 0.216 priced
  (x8 eager profile, rows + NoC0), dies 1 / 3 waiting 57-62 us at RS_GATE[2]. Candidate: the NoC0 senders' routes east
  along matmul rows 6 / 7 (free column x 10, rows 6-9) share the in0 multicast's links (the M1 model can take it).
  Probe: the XRS_PZ eager profiles of all dies (exist: x8/prof) priced per stream with the in0 flows added.
- **X9-4: the row + NoC0 FusedRSD stall's mechanism (hypothesis, unconfirmed).** Reproduced 1 in 3 trace processes
  (~1e-4 .. 1e-3 per call), never eager; a protocol race is excluded from the code (§2.17.X9). Hypothesis: a
  BH-76-class controller hang at a NoC1-door tile taking NoC1 reads (VC 1) and the router's NoC1 writes (VC 2 / 3)
  since X7, likelier under the free row's response back-pressure; the chosen placements with NoC1 readers have the
  same mix (none stalled in > 10^5 traced calls). Proposed confirmation: the stalling case with only xrd_wr's R header
  back on the NoC0 door (completes if the hypothesis holds), or the readers' reads on VC 2 / 3. OPEN, not to be
  reproduced for now (coordinator, 2026-11-27: the stall wedged p04t03 past `tt-smi -r all` and the pool is short);
  free row + NoC0 stays excluded from the automatic choice.
- **X7-2: aa12bcf cannot run the fused collectives** (`ttnn.get_forwarding_link_indices` / `setup_fabric_connection`
  take no mesh argument there). A shim in `_ccl.Ring` / `eth_channels` / `die_programs` would be small; the kernels'
  fabric API (scatter + fused increment headers, `send_payload_*`) exists in aa12bcf but is untested there.
- **X7-3: fabric DRAM addresses use the sender's bank table.** Every die must have the same `dram_bank_to_noc_xy`
  (same DRAM harvesting, same relocated / non-relocated table: 27250736 picks it per die from telemetry tag 72). True on
  QB2 p300c today; tt-metal's own fabric address helper assumes the same.
- **X1: per-die Ethernet cap (QB2).** CLOSED by X3 (§2.17.X3): a NoC link. The fabric senders issue on NoC1, whose routes to the Ethernet cores converge on the Ethernet row's west-bound links; RX is uncapped, and senders on NoC0 in distinct rows run 4 x 32.75 GB/s per die. Open part: price the link share from the routes (`_noc`, N7) in place of T_PKT.

Each gap gives the suspected mechanism and the probe that would settle it.

**Dispatch (O1, §2.16):**
- Remaining host cost over ttnn.linear: ~2.5-3.5 us on 1 die (call key ~3 us, output allocation ~2 us) and ~5 us on the
  mesh.
- 2D chunked plans launch one program per chunk: +5.6 us host per extra chunk on 1 die, +11.7 us on the mesh. A
  multi-phase 2D program would make it one launch.
- A native C++ op is the upstream route to ttnn.matmul's host cost.

**Ledger** (435 points, LG Headline, 11-18): gap total 7926 us = physics 1453 + reducible 5387 + unexplained 1086. Within 10 % of the justified floor:
- decode 68-80 %;
- mid 16-20 %;
- prefill 0 % (median best/floor 1.39).

| # | Gap | Size | Suspected mechanism | Probe / fix |
|---|---|---|---|---|
| G1 | 2D in0 landing / concurrency | rc4 M=4096 ibw 4-5 underpriced (k16k 698.9 vs 741.9 us; router 151.1 vs 162.8); k16k PFCAP sign wrong | Per-bank FIFO landing with unequal banks (in flight ~PF/8), not one FIFO per sender; ill-conditioned duty fixed point (ρ* = a/(1−7a)) | Land seg0 pages in 8 bank queues, barrier at the slowest bank; then MC_RESP_PG = 2048/64 and drop MC_RESP_Q. Check vs w8_mc.py, w11_mcmp.py, k16k span at two clocks [W7H W11 item 4; R2 W11] **N2 (2026-11-24):** the per-bank straggler is reproduced in _noc.Sim (n2/sim2d.py, in-flight counts at PFCAP 0/24/32/40/48 = 36/2/5/16/29 vs W8 35/7/5/6/19); pricing it alone worsens the k16k PFCAP gain (+4.2..+7 %) because the duty form 1 + (n-1) rho under-states an active sender's share (model tpg0 80-100 vs 45-49 cycles in situ); needs the column-cap mechanism (P2) |
| G2 | In1 under the in0 burst | C_WAIT1 1027 cycles/block (k16k p0) | Per-block channel sharing; possibly DRAM row-buffer conflicts | IN1_CH_SHARE prices the mean; if needed, a DRAM-side term [R2 W8 item 3; W7H W8] |
| G3 | BANDS ring sender RISC path | RA2 gains priced 14 % slow; W10 acceptance not met (35 → 41 wrong pairs) | Credit term start point (needs the valid word's one-way time); ks2 loop-top slot gating; MC_RECV_SLOW possibly double-counted | Zone on credit arrival; per-atomic credit cost at the sender [W9H open 0-1; W10H] |
| G4 | Forward link sharing at P ≥ 2: **closed for router M=128 (BSM)** | router P4 gaps 2.6-5.4 us / 48 KB vs 2.5 priced; router M=128 P4 1.33 | BSM stamps (router M=128 DRAM P2): a 48 KB round reaches its partner 0.85 us after issue alone on its column, 1.1-5.4 us with 3 forwards on it; priced as FWD_OVERLAP (a round shares its busiest NoC0 link with the rounds that overlap it in time, from the previous clock iteration): P2 14.18 -> 15.29 (17.17), P4 16.63 -> 19.18 (18.78), ff2_8b M=128 P2 90.89 -> 91.44 (90.1) | The rest of the forward latency over port-fair (<= 1.7 us priced for the 5.4 measured): a probe of forwards alone vs with the weight responses [W10H 5; DM s16.3, s18.5; BSM] |
| G5 | Bank service exceptions | Banks 6/7 east-side readers get no row advantage; equal-byte readers finish 34-74 us apart (ff2_8b ks2) | Unknown arbitration order (x/y wrap hypothesis) | Bank 6 with west + east row readers; 8 readers on one bank, per-block barrier vs position [DM s16.3, s17.3; W9H 2] |
| G6 | Weight stream at M=64 P1 | w_end ~10 % late (72 vs ~66 us), leaks into the ring | BANK_PORT_RR vs W_BAR | Check results/w10/prof2 W_BAR [W10H 2] |
| G7 | In-situ clock | gdn_inproj M=256 cs3 ~1.34 GHz measured vs 1.243 modelled (lmh_odd / ff2_70b cs3 same family) | TDP activity of that plan mis-modelled | Two-length wall-clock AICLK in situ [W10H 1; DM s18.7] |
| G8 | Ring multicast weight-traffic slowdown | k16k 1.15-1.19, not in gdn | Receiver NoC0 load | Receivers at NoC0 load 0/5/10 B/clk at D = 55, 110 [W10H 3] |
| G9 | RA2 loss on ff2_8b M=64 P1 | +3.4 % traced while the span improves | Unknown | Traced vs profiled A/B [W10H 4; DM s18.6] |
| G10 | Multi-band / cs2-cs3 under-pricing | median 1.18; ff1_8b M=128 l1 17.3 us; ff2_8b M=128 ks2 | Lockstep ring / RISC path; C_COPY_ACC [NM] | Device-profiler zones of one band (W_PART / C_W0 / A_RDBAR); measure C_COPY_ACC [LG unexplained #13; DM s10.9] |
| G11 | L1-input swapped P2 at M=64 | +56-73 % | Unknown; basis of the kept 2D pcm = pcn = 1 rule | MEAS_dm s4 with NoCs swapped, 16 readers [RB s11] |
| G12 | M=128 balanced streams (cs3 / P2 / ks2) | +10-30 % | L1 port demand of 3 streams (MB-4: 26-44 B/clk, not 60 + 60) | L1 port probe with 3 streams [RB s11; DM s10.8] |
| G13 | Small-weight decode model-slow | 5-26 % | T_START [A] 0.2 us; kernel start unmeasured | Profiler stamp, kernel start → first wstream request [RB s11, s13; LG unexplained #4] |
| G14 | ROWS | DRAM +12-18 %, L1 +34 % (qsa_kv); per-core 3-87 us | K1 profile (2026-11-24): the end is set by the 18 two-row cores' spill-path compute (~100 k cycles for 1280 HiFi2 pairs, ~78 cycles/pair vs ~36 on the one-row Dst path), not by wdist. wdist reads run at ~105 cycles per 1 KB request even with read-ahead | Two Dst-path passes (one per row) on two-row cores instead of the spill path: priced ~46 k vs ~100 k cycles, i.e. ROWS end ~108 k → ~86-90 k (−15..−20 %). Also: the wdist per-request rate (NIU outstanding reads vs issue) [RB s7-13; DM s10.13, s10.17; LG #1] **N2:** the wdist issue loop is ~35 instructions + 1 poll per request (TTOP ELF, fp_model/n2/wdist.dis): not issue-bound; _noc.Sim gives 47 alone / 52 under the 110-reader activation load (n2/wdist_sim.py) vs ~105 measured: a ~50-cycle per-request channel-side mechanism is missing (probe P1b) | **L1 (2026-11-25):** the 78 cycles/pair is refuted (34 measured, §3); the end is the spill cores' first window (start-up burst) + 46 k cycles of compute, priced (§2.18 L1). Removing the burst is the lever: ROWS now reads ahead 1 chunk (§2.18 L1, exabox 234508: qsa_kv M=4096 L1 83.7 -> 60.6 us) **QKV (ACT_RA 1 tree):** the end is the weight stream (wdist 54-61 k cycles: 47 per read + 2.15 k multicast per block, in series) + the two-row cores' last KCB window (~12 k); activation in by 42 k (L1) [M; QKV]
| G15 | 1D read geometry | ±15-25 % (busiest channel 28-42 B/clk) | Route sharing (corr. −0.7 with the busiest link's share) | Run A with the 1D reader-to-bank maps [M1 line 53-75; R line 516] | **L1 (2026-11-25):** gdn_inproj M=256 ibw16 +10 % vs ibw8 measured, priced equal: three slow row-2 readers finish their last blocks alone (§2.18 L1). Probe: K_RESP door drag in `fp_model/l1/sim1d.py`; kernel gate keeping weight readers within one block
| G16 | 1D in1 request price | 1D uses C_REQ_IN1 66, 2D moved to IN1_CH_SHARE | Same mechanism priced differently | Port in1_req_us to 1D [W7H W11] **Closed (N2):** 1D uses in1_req_us (AMM_1D_NOC=1); w8_1d unchanged |
| G17 | mtp_fc M=64 10x2 2D | 14.59 model vs 12.77 measured | Column multicast at 10x2 | Check it [W7H W11 item 3] |
| G18 | Column multicast cost | 390 cycles / 16 KB vs 256 at link rate (row: 267); 65.5 us ledger | Unknown | Column vs row multicast by packet size / posted [LG unexplained #2] |
| G19 | First response under load | 1.3 us / 16 KB (DRM-13), 0.5 us / page vs 0.31 lone; 57.7 us ledger | Queueing | W_READ per block and A_RDBAR per role in situ [LG unexplained #3; DM s10.15] |
| G20 | L1 write cap 700 B/clk | 25.5 us | Unmeasured cause | L1 write cap vs writer count / NoC [LG unexplained #5] |
| G21 | Model residual at compute-bound points | 380.5 us (qkv4k M=4096 69.4; ff1_8b M=512 43) | Sweep-time AICLK | Per-role zones (MEAS_dm s10B) + two-length wall clock [LG unexplained #1] |
| G22 | Reducible: pipeline fill/drain | 905 us | Fill and tail | Output tail under the next chunk's fill (priced −0.9 %); not the ramped first block (§3) [LG #1; R2 v5 item 2] |
| G23 | Reducible: decomposition | 836 us (gdn_inproj M=2048 474 vs 439 at 4x26) | Planner lacks splits with fewer cores at higher TDP clock and better aspect ratio | Add the splits to the candidates [LG #2] |
| G24 | Reducible: last-block partials reload | 191 us, 758-4725 cycles / pass | Reload | Keep the last K block in Dst, pack bf16 directly [LG #4; CP s4] |
| G25 | Reducible: in0 column cap | 185 us | NoC1 column-0 cap 180 B/clk | Two in0 senders per row for L1 input; spread page reads for DRAM [LG #5] |
| G26 | Reducible: per-K-block residual after FASTBLK | ~21 + 16 / subblock | Pack syncs | Kernel that waits once per two blocks [LG #7; R2 v5 item 4] |
| G27 | Reducible: SFPU co-issue | −18 % SFPU time (~17 vs 20.9 cycles/row) | SFPLOADMACRO schedule found (16 cycles/row), not built | Hand-allocated kernel [R line 329-337] |
| G28 | Unmeasured physics | — | Endpoint port rate under throttle (DRM-11); one GDDR channel serving two tiles at 64 GB/s combined; BW_W_DRAM at low clock; CLK-19 throttle mechanism; NOC-11 4-core page-read slowdown; regen's NoC1-read wedge next to NoC1 multicasts | DRAM reads at forced ~0.9 GHz; both-NoC read of one channel; force AICLK / lower TDP [CAT DRM-11, CLK-19, NOC-11; EXP "Both NoCs"; TT s5] |
| G29 | Integration | — | **Vocabulary head: closed (VOC, §2.20).** 5120x62080 runs in one call on slot-padded weight rings (M <= 128 BANDS, M >= 256 2D), PCC 0.99996, 4-27 % faster than tt-metal's best at M = 1-128 and at M = 1024 / 2048, parity at 256 / 512 (G29c); four-die load measured (no cost at decode). Still open here: fp32 input; L1-resident weights | G29b (below) |
| G29c | Vocabulary head 2D at M = 256 / 512 | final tree, p11t03 mesh: 1415.0 / 2059.9 us vs ttnn.linear 1381.4 / 2047.1 (+2.4 / +0.6 %); p01t01 single die 1495.2 / 2392.4 vs 1495.1 / 2330.1 | 2D priced 13-18 % under at M = 512-2048 (2129 vs 2492); transposed vs untransposed and chunk count ranked by a model that misses that much | Price vs stamped 2D on the head's chunked plans (PF's tools) PF2: in cycles at the stamped clock M = 512 is priced right (2148 k vs 2150 k p11t03, 2129 k vs 2158 k p01t01; the us gap is p01t01's clock); M = 256 is in1-read bound and -15 / -7 % in cycles: the 2 KB-page row-0 table vs the chunk's 32-64 KB strip requests over unequal banks (Sim with the real segments within -5..+1 %; §2.4 PF2 G29c entry) |
| G29b | Vocabulary head column split | cs 2 / 3 picked (731.7-746.2 us), cs 1 measures 698.5 | **BSM (stream alone, BANDS reader placement, per-block stamps, p11t03 d0):** not the stride (contiguous rows stream the same) nor depth; bank 4 (door (9,11)) delivers 60-62 GB/s with 8-12 readers, the other banks 64, and its readers' shares are very unequal (cs 3: one done at 183 us, five at 694); with bank & 3 its VC 0 also holds bank 0's backlog (cs 1 tail). VC map (bank & 3) ^ (bank >> 2): head M=1 cs 2 746.3 -> 711.0 us in the op (§2.18 BSM) | Price the per-bank reader shares (request-tree round robin, G35) and the request head-of-line per VC map (`req_hol`), then choose the map per plan (BSM-3). BSM2: the shares are the request tree's round robin (§4 BSM2-1) |
| G30 | SwiGLU / fp32-output hardware numbers | Model only | ACT_CYC["SWIGLU"] estimated | test_swiglu_sfpu_cycles [GP s3] |
| G31 | K=1536 decode (27B gdn out / wo 1536x5120 bf8 HiFi2) | **Gap closed on rc5 [M]**. TTOP qb2-120-p02t03, job f1k1536, traced, rc5 vs M2's VProj on the same die: M=8 DRAM out amm 20.01 vs VProj 20.57; M=32 20.03 vs 20.55; L1 out 19.90 vs 19.67; 1024x5120 15.15 vs 14.99; 1536x2560 11.33 vs 15.27; 5120x4128 50.46 vs 50.46. All PCC equal. The 27B report's 22.2 vs 20.2 was 11-18 code on p11t03 with AMM_NOCSWAP=0 / AMM_ASIDE=0; rc5 with AMM_COMPACT=1 measures 22.71, so that run likely got a compact-like layout (not confirmed). What remains: VProj leads by 0.16-0.23 us at L1 output and on 1024x5120. Column-major finish (model write-tail bound ≤0.46 us) is the candidate; per-RISC zones in job f1rerun | f1rerun zones [F1] |
| G32 | Fused MLP exchange latency X_XCHG_US | 1.5 us predicted | write + atomic round trip + first chunk | zones H_SIGNAL / H_WAIT in job f1mlp [F1] |
| G33 | 1D output write phase (DRAM output) | NoC0: lmh_odd 34-40 k cycles; NoC1 writers alone 20.1 k vs 17.5 k paced (-13 %; p01t01 -5 %) | **Mechanism found (CLK, §2.18):** door-paced shared links (wormhole, one VC, door 45.8 cycles per page); writes moved to NoC1 for DRAM output (lmh_odd M=256 -8.0 %, ff2_70b_tp8 -9.2 %); paced price in code, off (`_mode1d.WR_PACED`, CLK-4). Open: the NoC1 residual (-13 %), the NoC0 phase that hides behind late cores at M=128 (priced -7.0 us, measured -1.7), and the in1 / in0 over-price that the price still leans on (G34) | Per-core write start (the far readers finish last, G35); then G34 |
| G34 | 1D in-situ door rate | 38-41 B/clk (cold, ~1.35 GHz) vs CH_SHARED_BCLK 34.8; bulk cores in0-paced | Part ns-bound (profile vs trace: 2-7 % fewer cycles at the throttled clock) | Same layout at two clocks; the in1 term from door bytes at the measured door rate |
| G35 | 1D far-reader gating (door 0, lmh_odd ibw 32) | last block +12.7 k cycles | Far readers of a saturated request tree; Sim(vc_buf 16) over-starves other doors | Readers-alone probe of lmh_odd's near layout, per door (door 0 vs 1) |
| G36 | Clock contour on p01t01 for offline checks | model AICLK +1.2..+10 % vs measured | p03t08 default contour; 1D TDP activity uses power_ratio, 2D DUTY_POWER | Calibrate p01t01 (`calibrate_clock`), re-price with it; then decide 1D's activity form |
| TT1-1 | ~~Comparison baseline is stale~~ **Closed: the release comparison is tt-metal main (MAIN, 2026-11-26)** | was aa12bcf (main of 2026-10-14 + local patches), tt tuned once (11-10), one key per point, tt in amm's process | §0.1 contract; tool `qwen38-mm-bw/fp_model/main/vsstrong/` (`vs_run.sh`: tuner for every point / io list missing on the current commit, then per shape-precision one amm process and one tt process back to back; rows in `fp_model/vstt` shape). Run on main 21a3626, qb2-120-p11t03 d0, live tree of 14:20 UTC (after PF's transposed 2D; `fp_model/main/runs/runC/`): 462 pairs (250 DRAM + 212 L1, every point has both sides), geomean amm/tt 0.882 (decode L1 0.939, decode DRAM 0.855, mid 0.866 / 0.847, prefill L1 0.922 / DRAM 0.875); 6 tt wins (TT1-3 x3, MAIN-2 x2, TT1-4 DRAM), 31 ties (26 decode L1 at the DRAM floor: both sides stream the weight at 470-494 GB/s, 92-97 % of 509.5; the rest small / latency-bound ops on the same grid class, all inside the 1 % band). The live tree of 09:45 (before PF; runA exabox p04t04 + runB p11t03): 0.892, 12 tt wins (TT1-3/4/5, MAIN-1) | Re-tune (`RETUNE=1`) and re-run on every tt-metal uplift; land MAIN-1 [M; MAIN, `fp_model/MAIN_HANDOVER.md`] |
| TT1-2 | ~~Op does not build on tt-metal main~~ **Closed (MAIN, 2026-11-26)** | `kernels/mm_fast.h` used `lltt` and the old `matmul_configure_addrmod` signature; `amm_act.h` used `lltt` | main's LLK changed | Ported (§2.8 "Builds on tt-metal main"): all release tests pass on main 21a3626, aa12bcf and 27250736; floors unchanged [M; MAIN] |
| TT1-3 | Narrow-N decode K-split mis-rank (qsa_kv, L1 input) | ours 5.94 / 6.35 us vs tt main 5.46 | tt splits each bank's 80 K tiles over 4 cores; our forced 4-way K split measures 5.16 us (5.5 % faster than tt) but the planner prices 1- / 2-way lower | Find the missing term in the BANDS ks price [M; TT1] **MAIN (main 21a3626, p11t03, runC):** still open: M=1 / 8 L1 5.93 (BANDS k1, 8 cores) and M=32 6.37 (k2, 90 cores) vs tt dsmc cpb4 5.47; the same point with DRAM input picks k2 on 90 cores and measures 5.70, i.e. the L1-input pick is slower than the DRAM-input one; M=64 L1 also lost (see MAIN-2) [M; MAIN] **QKV (2026-11-26): closed for qsa_kv decode / M=64.** The plan space held ks to {1, 2}; every ks dividing Kt up to the rows is now priced (§2.18 QKV): picks k8, measured (p01t01, op with QKV) M=1 / 8 L1 4.81, DRAM 4.98, M=32 5.04 / 5.37, M=64 L1 6.94 (tt dsmc 5.45 / 7.89) [M; QKV] |
| TT1-4 | router M=128 mis-rank: **closed for L1 (PF) and DRAM (BSM)** | was BANDS P4 17.41 / 17.49 us vs tt 16.09 / 16.55 | the 2D small-grid over-price was RD1_GBPS (per-reader in1 cap) + one first response per in1 block: row-0 aggregate cap (IN1_R0AGG) and AMM_IN1_EARLY (§2.4 PF) price 2D 8x4 at 15.08 (L1) / 15.10 (DRAM), measured 15.16 / 15.37; L1 now picks it (p03t08: 15.12 vs tt 17.03 same die, aa12bcf). DRAM still picks BANDS P2: priced 14.89, measured 17.53, above tt's 17.26 (a 1.6 % loss) while the 2D measures 15.34 (the BANDS forwarding-reader term, G4; VOC) | BANDS P2 price at router M=128 DRAM [M; PF, TTOP p03t08 / exabox 237276] **BSM (main 21a3626, p11t03 d0, auto picks):** FWD_OVERLAP prices P2 at 15.29, the planner picks 2D 8x4: DRAM 15.27 us (was BANDS P2 17.40; tt 17.26 in runC), L1 15.09 (was BANDS P4 17.41) |
| TT1-5 | Prefill narrow N, M on the 11-wide axis: **closed (PF)** | mtp_fc M=4096 ours 115.0 vs tt 112.6 | the transposed orientation (§2.4 PF): mtp_fc M=4096 123.7 -> 103.7, k16k M=2048 367.9 -> 317.1, router M=2048 85.9 -> 74.5, qsa_kv M=1024 29.6 -> 20.9 (p03t08) | residuals PF-1, PF-2 [M; PF] |
| PF-1 | Transposed 2D: the row-0 page cap and k16k's in1 coupling | cycles at the stamped clock (p03t08): mtp_fc M=4096 +15.1 %, M=2048 +6.0 %, qsa_kv M=1024 +11.2 %, M=2048 +8.6 %, k16k M=2048 / 4096 -4.5 / -3.4 % | PF3 probe (§2.4 PF3, 1.35 GHz): balanced row-0 streams run 256 (2 KB) / 281-293 (4-16 KB) B/clk, i.e. larger requests faster and >= 4 KB at the K_RESP-2 level; one bank per reader 190-214; a lone (door, reader) stream ~half a channel (18-26 B/clk), which `_noc.Sim` lacks (40-45); door run-ahead refuted; trials: K2 table 43 / 10 but 0.0628, the half-channel stream cap binds on no historical plan | the lone-stream mechanism (a second clock point: the same probe under a compute load that pulls AICLK to ~1.0 GHz decides DRAM-clock vs NoC-clock), then one table by request size and banks-per-reader; the k16k coupling [M; PF, PF2, PF3] |
| PF-2 | Wide-N compute-bound orientation | with 2 M blocks only: transposed picked, +3 % (burst) on lm_head / lmh_odd | the untransposed orientation's M padding (10 rows): N blocks per core (nobw) remove it; measured picks then untransposed for qkv4k / lmh_odd M=4096 (-7.5 % / -9 %); remaining lm_head M=2048 transposed +1.4 % (priced -1.5 %) | with nob / nobw off by default the untransposed chunks are picked again for these points [M; PF] |
| PF-3 | k16k prefill in0 path | transposed k16k M=2048 317 us = 1.5x its compute | PF3: PF2's west-end split layout is the K6 flit-loss condition (both NoC1 trees overlap after the x wrap with the same broadcast VC), not a wait: never build it; the east-end layout (both row senders at their halves' east ends, transposed half mirrored) prices the same gain (`pf3/hybrid_east.py`: k16k M=4096 552 vs 619, mtp_fc M=4096 92 vs 112, qsa_kv M=2048 32.6 vs 41.8) | measure an east-end sender in situ, then build the split program (two sub-grids, per-half CB indices, merged arg slots, `_bands` pass-through) [D; PF, PF2, PF3] |
| PF-5 | vs tt same die (aa12bcf, p03t08) after PF: every 2D prefill / small-grid point measured faster (0.59-0.92) except router M=128 DRAM (BANDS P2 pick 17.53 vs 17.26) | `fp_model/PF_HANDOVER.md` table | see TT1-4 | re-run against tt-metal main on qb2-p11t03 (held by MAIN all of PF's session) [M; PF] |
| MAIN-1 | A BANDS program slows every later DRAM-input 2D program in the process (prefill after decode) | qsa_kv M=2048 DRAM 2D 52.2 -> 55.5 us (+6.3 %) after one BANDS call (M=1); mtp_fc M=4096 113.5 -> 117.9 (+3.9 %), k16k M=2048 338.1 -> 344.9 (+2.0 %); wide-N / compute-bound 2D +0.4-0.5 % (sq4k 1024, lm_head 512, gdn_inproj 2048, ff2_8b 256); L1-input 2D unchanged (qsa_kv 2048 L1 36.7). Same plan (last_info identical), same L1 room and arg arena, independent of the activation's DRAM address and of the weight object; gone in a fresh process (device open re-runs noc_init) [M; MAIN, p11t03 d0, main 21a3626, `fp_model/main/remote/hist2.py`] | `wstream.cpp` issues its weight reads with `noc_async_read_one_packet_set_state<true>(.., vc)` (static request VC = the reader's colour, N9). That writes the read command buffer's NOC_CTRL, which in dedicated NoC mode no later `noc_async_read` rewrites (only DM_DYNAMIC_NOC does; noc_init sets static VC 1 once per device open). So the BANDS reader cores keep reading on VC 0/2/3 in every later program; a 2D in0 sender placed there competes with the VC its colour shares, which costs only where the in0 DRAM read is the bound (narrow N). tt-metal is not affected (mtp_fc M=4096 tt alone 111.19 vs after its DRAM-sharded runs 111.38) | **Landed in `wstream.cpp` (VOC, 2026-11-26), MAIN's measured fix:** restore NOC_CTRL = CPY + RD + RESP_MARKED + VC_STATIC + STATIC_VC(1) at the end of wstream.cpp (`fp_model/main/vcfix/wstream.cpp.fix`, 6 lines): after-BANDS qsa_kv 2048 51.74, mtp_fc 4096 113.49, k16k 2048 337.99, sq4k 1024 129.59 (= fresh). `mm2d_in1_sender_writer.cpp` (line ~416) sets a static VC the same way: restore there too. Release sweeps run decode before prefill in one process, so until the fix lands the 2D prefill narrow-N numbers carry this [M; MAIN] |
| MAIN-2 | Planner picks that regressed between the 09:45 and the 14:20 live trees (PF's transposed 2D) | same die (p11t03 d0), same tt numbers: qsa_kv M=64 L1 2D [8,2] 8.36 -> transposed [2,8] 9.13-9.19 us (tt dsmc 7.89); qsa_kv M=4096 L1 ROWS 55.08 -> 2D [11,8] 59.24-59.33 (tt 1d_in1 g11x6 51.14-51.54). Forced on the 14:20 tree: M=4096 ROWS 55.19 (priced 66.78) vs 2D [11,8] 59.23 (priced 64.08); M=64 BANDS ks2 9.05 (priced 11.53) vs transposed 9.19 (priced 9.04) [M; MAIN, `fp_model/main/remote/amm_force` out force_s2.jsonl] | M=4096: ROWS is over-priced by 21 % (G14's start-up window + spill compute) while 2D [11,8] is priced within 8 %, so the order flips; M=64: the transposed 8-row in0 multicast of a 2-tile-wide N is under-priced (PF-1's column-multicast term) | Price ROWS' end from G14's measured form; PF-1 for the transposed small grid. Below both: tt's 1d_in1 at M=4096 L1 runs 64 cores x exactly 2 row-tiles (no one-row cores, no spill path) and multicasts the 0.7 MB weight in ibw-4/5 blocks; automatmul has no layout with that shape (ROWS: 110 cores, 18 of them two-row on the spill path) **Also regressed 09:45 -> 14:20 (same die, amm still ahead of tt except lmh_odd):** M=64 picks moved from BANDS P1 to the new 1D (N14): qsa_qg DRAM 20.27 -> 24.58 (+21 %), lmh_odd DRAM 76.58 -> 84.32 (+10 %, now a tie with tt 84.96), k512 DRAM 8.43 -> 9.20, gdn_out L1 11.46 -> 12.51, lmh_odd L1 73.10 -> 76.59; 2D re-picks (PF): k512 M=2048 DRAM [11,8] ibw16 67.04 -> [11,10] 79.21 (+18 %), ff2_8b M=256 L1 ibw16 -> 7 123.68 -> 132.30, qsa_kv M=128 / 256 L1 +9 / +8 %. Full list `fp_model/main/runs/amm_snap1_vs_snap2.txt`; over all 243 pairs the 14:20 tree is 1.2 % faster (narrow-N prefill gains up to 31 %) [M; MAIN] **QKV:** M=4096 L1 ROWS priced from its measured weight stream (52.55, picked again; 59.66 vs 2D 64.39 p05t03); tt 1d_in1 still 5-7 % ahead (QKV-2). M=64 L1: K split k8 6.94-6.95 (QKV) [M; QKV] |
| MAIN-3 | Comparison protocol: process history | in one process, the order of points changes automatmul's numbers (MAIN-1: +2-6 % on narrow-N DRAM 2D after any BANDS point); tt-metal's numbers did not move with order (mtp_fc M=4096 111.19 alone vs 111.38 after its DRAM-sharded candidates). The release comparison keeps one ascending-M process per shape-precision per side (what a model's process does: decode before prefill) | mechanism MAIN-1 | after MAIN-1 lands, check with `vs_strong.py --side amm --Ms 2048` vs `--Ms 1,2048` that order no longer matters [M; MAIN] |
| QKV-1 | Swapped BANDS variants with L1 input at M >= 64 are under-priced | qsa_kv M=64 L1 P1c1k5 swap 9.48 us (priced 7.61); router M=128 L1 k2 swap 29.03-29.13 (24.16), P2 swap 28.47 (20.10); not at M <= 32 (qsa_kv k2 swap 6.41 / 6.99) | router k2 swap zones: the activation multicasts on NoC0 run ~13 B/clk (32 KB per ~2.5 k cycles), A_STREAM ends 18-28 k cycles vs 19.3 k priced | Zone the swapped activation multicast (NoC0 sender corner, aside rectangles); the measured K-split add cost (`C_COPY_ACC` ~160, §2.18 QKV) lands with it [M; QKV] |
| QKV-2 | qsa_kv M=4096 L1: tt-metal 1d_in1 g11x6 ibw4 5-7 % faster than ROWS | 56.72 vs 59.66 us (p05t03), 58.68 vs 61.98 (p01t01), 51.54 vs 55.19 (p11t03, MAIN) | ROWS waits for its weight stream (54-61 k cycles, one sender per rectangle reading 640 ~1 KB requests and multicasting in series) then computes one KCB window (12 k) on the two-row cores; tt's 64 cores end at 63-64 k, activation- and compute-bound. Split senders lost / hung NoC0 (§3) | A weight stream that does not serialize reads and multicasts on one RISC without a NoC0 multicast from a top-row sender (e.g. a NoC1 reader core feeding the NoC1 sender by unicast), smaller last blocks (priced −1..−4 %); price wdist's start-up (first blocks 5-12 k vs 4.9 k) [M; QKV] |
| QKV-3 | ROWS with DRAM input: two-row cores start late | sf M=4096 DRAM ROWS 92.95 vs 2D 88.50 us (p01t01); the two-row cores' first window lands at ~47 k cycles (one-row 30 k), then 5 windows of 13 k | Not priced: the DRAM-input wdist form (95 cycles per read, the multicast counted twice) stands in for it; with the corrected 62 the planner picked ROWS for sf DRAM (wrong by 5 %) | Price each core's first window under the DRAM activation share (processor sharing of the doors), then drop the double count [M; QKV] |
| QKV-4 | K-split picks 3-6 % slower than the best measured plan on three neighbours | router M=64 L1 k5 10.93 vs k2 10.54; shared_fused M=32 L1 k4 6.19 vs k2 6.00 (M = 1 / 8 keep the 16-row view's k1, 5.97); mtp_fc M=128 L1 k5 12.16 vs 2D 11.45 (all still ahead of tt-metal) | router: the weight stream measures 6.3-6.9 us in situ vs 5.2 priced (channel rate), which only the k5 plan's end depends on; shared_fused / mtp_fc: not located **After BSM's per-call term (T_LAUNCH_CYC + T_PRE_W_CYC + launch floor):** the K-split prices are absolute (qsa_kv M=1 L1 k8 5.11 priced / 5.04 measured, k4 5.45 / 5.16, k10 5.71 / 5.37) and the sum of measured-pick over best-measured on the QKV points falls 3.85 % (pre-QKV) -> 0.64 %; one new near-tie: qsa_kv M=64 picks k10 (6.75 vs k8 6.77 priced; measured 7.36 vs 6.95 L1, 8.26 vs 7.79 DRAM), k10's 110-core box under-priced by ~0.6 us at M=64 | Price the in-situ router weight stream (zones in `fp_model/qkv/out2/prof/rt64_*`); the k10 M=64 box (profile `out1/prof/qk32_l1_P1c1k10`) [M; QKV]. BSM2 (p01t01, forced): qsa_kv M=64 DRAM k5 8.09 / k8 7.80 / k10 8.26 us, L1 k5 9.46 (swapped) / k8 6.94 / k10 7.37; M=128 L1 k8 aside 11.44 vs 2D 8.16 (priced 9.04-9.41: the M=128 K-split tail) |
| PF-4 | Sustained prefill times quantized by the DVFS loop | qkv4k M=4096 untransposed 664.4 = 8 x 83.05 us in every window although burst 600-608; transposed 770-784 (9.3 periods) | firmware 1 ms power loop (G6); the stamp AICLK of locked runs scatters 0.89-1.04 GHz | compare locked points by burst / cycles; price the lock if it is a reproducible energy effect [M; PF] |
| PF-6 | ab_check wrong-way pairs 43 -> 49 with IN1_R0AGG | 6 pairs priced within 0.1-1 %, measured 4-7 % apart (bf16_hifi2 M=512 read-ahead ibw 16 vs 8: 88.1 vs 82.3 us) | the issue stall is request-path back-pressure (PF2); PF3 probe: in isolation a 3x deeper read-ahead backlog costs 4 % (2 KB, 72 vs 24 requests per block: 258 vs 268 B/clk), far from the in-situ +58 % late landing | the in-situ neighbours of the ibw 16 blocks (in0 pages, multicast, writes on the same doors): the probe with an in0 page stream on the same doors [M; PF, PF2, PF3] |
| PF-7 | nob / nobw hang: **reproduced, a NoC wedge; trigger narrowed to writes inside the K loop** | PF3 (exabox 239155): 3 hangs in 9 processes without stamps, always the nob plan in steady-state replay, never the auto (nobw) plan; after the hang no worker L1 answers a PCIe read on either NoC; unlinked data multicasts still hang (3 of 5); with all writes after the K loops (`pf3w`) 0 hangs in 30 nob runs (239216, other die) | not a kernel wait cycle; not linked runs; not the arg tables (238993) | confirm on one die (pf3m vs pf3w alternating, a die that hangs), then a nob writer that keeps the NoC1 door tiles free of writes while the weight reads run (a 2-block output CB written after the K loop where L1 allows, or writes on NoC0 from the non-sender cores) priced in `_cost2d`; then NOB_MAX 2 / NOBW_MAX 3 after many clean repeats. **Never read a hung die over PCIe** (p05t03 down 22:04 UTC, p11t03 ~20:45 UTC after such reads); nob / nobw stay off [M; PF, PF2, PF3] |
| PF4-1 | The read-ahead in1 sender's early issue costs at ibw 4 with wide pcn | exp1 (p04t03, same plan, AMM_2D_IN1_EARLY 1 / 0): qkv4k M=512 DRAM ibw 4 136.2 / 131.4 us (+8 % in cycles), lmh_odd M=512 177.6 / 166.2 (+11 %), at ibw 8 and on every narrower point equal (+-1-2 %); PF4's model prices early = late there (doors aggregate-bound), so qkv4k / lmh_odd / ff2_70b_tp8 M=512 still pick ibw 4 | not request HOL in N9's 1D form (`hol_waits` merge exceeds the period), not fixed by per-bank VCs (exp2 neutral) | zones of the two issue orders at qkv4k ibw 4 (bank-0 readers wait 2.4-2.6 k cycles per block at lmh_odd), then price the second block's requests, or build the early issue only where the reader's own floor binds (`rd1_own`) [M; PF4] |
| PF4-2 | The in1 sender loop's own ~200 cycles per block (untransposed) | p04t03 zones: ~220 cycles of push / reserve / checks + ~45 semaphore + ~45 barrier per block outside issue and multicast (zone marks included) | adding C_LOOP0 to the untransposed loop with PF4's terms: 384 plans 0.0487 -> 0.0514 | what offsets it in the late-issue historical sweeps (p03t06) [M; PF2, PF4] |
| PF4-3 | Row-0 request head-of-line blocking in the closed forms | PF4 door1 / door2 (p04t03): lone streams 46.5 B/clk; PF3's 11-reader one-bank pattern reproduced; per-bank VCs restore the blocked streams; `_noc.Sim(hol_acc)` reproduces the per-reader rates | the r0 tables (`R0_BCLK`, Sim without hol_acc) and the strip shares ignore it; on the in-situ strip pattern it does not show (exp2) | a row-0 table from `_noc.Sim(hol_acc)` by reader count and request size, gated on the 384 plans; the transposed in0 senders first (PF-1) [M; PF3, PF4] |
| PF-8 | 1D failures since pf3 (not PF's kernels) | test_automatmul_raw interleaved dram-512-2560-9216 PCC 0.02891 (mode 1D); the vocabulary head 5120 x 62080 M=128 plans 1D (751.5 priced, BANDS 815 on pf2) and hangs (exabox 237696 p01t01 test_automatmul, 238007 p04t04 900 s kill) | the same failure, same PCC, with PF's N-block kernel edits reverted (238007 op pf4b): `_mode1d.py` / `kernels/in0*_wr.cpp` changes after pf2 | N14 [M; PF]. Fixed by N14 (K17; no output permutation for `il`), verified on hardware by N15 (p04t03: test_automatmul 146 passed incl. vocab_head M = 1 / 32 / 128, _raw 108 passed; _raw now also forces that weight to 1D) |
| FIX-1 | ~~Collectives read any x as DRAM interleaved; call key without x's placement~~ **Closed (FIX, §2.22)** | L1-interleaved / sharded x: wrong results (AG both paths, fused RS); L1 after DRAM of one S: the other buffer type's program | x copied to DRAM interleaved for the paths that read it; key (buffer type, layout); RS K, tile, mesh, kbw checks | test_automatmul_ccl x_placement (10) + input_checks: 49 / 49 [M] |
| FIX-2 | ~~Sharded I/O priced BANDS above M = 256~~ **Closed (FIX, §2.22)** | GATHER picked at M = 512-1024 narrow N (model), unvalidated | unforced M > BANDS_MAX_M takes the converted interleaved plan | test_l1s_large_m_not_bands [M] |
| FIX-3 | ~~DRAM-sharded output: refused by GATHER (allocated only), accepted by the conversion route~~ **Closed (FIX, §2.22)** | a preallocated one was written into worker L1 | refused on entry on both routes (as the C++ port already did) | test_l1s_dram_sharded_output_refused [M] |
| FIX-4 | ~~README: bank-major K order, "N % 256"~~ **Closed (FIX)** | wording | natural K order; ceil(N / 32) % 8 == 0 | — |
| FIX-5 | ~~Preallocated output unchecked; call key by tile height and output config only~~ **Closed (FIX, §2.22)** | fp32 / wider output, 32x16-tile input replayed a memoized call | `_check_out`; key with the whole tile and the output's spec | test_automatmul output_tensor_checked, tile_width_checked [M] |
| FIX-8 | Input on another device than the weight | not checked: a memoized call would replay the weight device's programs at the input's address | a `device()` comparison per memoized call costs host time | open: check in the slow path and key on the device id if a model ever mixes devices |
| GRD-1 | Broadcast chains not acknowledged before the next reservation (K6 inside one chain) | K6-chain pairs in 606 / 1474 sweep signatures + every resident astream / wdist chain; no hang attributed | ISA NOC_CMD_PATH_RESERVE covers one's own previous transaction ("any initiator"); 2D / 1D / CCL senders are credit-gated by every receiver, astream / wdist are not | price ack-gated astream / wdist (a tree round trip per chunk), or S = 1 / one rectangle per group; decide [GRD] |

- **(N9) d_small: the resident-weight loss outside request head-of-line.** ff2_8b M=128 P2c1k1: D 64 94.05 us vs D 8
  91.51 with the head-of-line wait removed by the VC colouring (exabox 234476; 95.15 / 91.59 with vc = bank & 3); L1
  input 94.31-94.91 vs 91.04. Priced D 64 87.66 (faster). What is known:
  - DRAM input: the first block of one reader ((14, 9)) lands ~12 k cycles late. Its firmware starts ~1.2 k cycles
    after the blocking door's readers (per-core launch order, NCRISC-FW start); the wait is that door's start backlog
    x its piece time with the activation pages' channel share. Not priced: the model has no per-core launch order.
  - L1 input: bank 5's column-10 readers ((10, 3) / (10, 4)) lag up to 16.6 k (D 64) vs 6-11 k (D 8). Their response
    link (10, 3) -> (10, 4) also carries three P2 forward-write flows (~40 B/clk average, not saturated).
  - With resident readers a lag never closes (equal door shares); with a ring the pacing lets the laggard catch up.
  - Probe next: zoned D 64 L1 run with per-block W_READ stamps on the column-10 pair, forwards on / off (P = 1 vs 2).
    [M; N9]
- **(L1) 1D request head-of-line: open terms.** (a) Under one shared VC `hol_waits(merge=True)` misses the standing
  queue when readers run ahead (gdn_inproj ibw 16: 75.9 priced vs 85.6 measured; N10 P16). (b) `_noc.Sim(hol_acc=6)` puts the slowest
  readers at (1, 5) / (9, 5) / (9, 1), measured (1..3, 0), and gives +5 k instead of +19 k for ibw 16 on one VC. Probe:
  N9's two-doors-in-series case and zones of gdn_inproj ibw 16 with 1D_WVC=0 per core (exabox 234468 gd_i16a_dr).
  (c) Placements that 4 VCs cannot separate (lm_head M=256) should be priced on the crossings left and compared with
  separable placements.
  (d) lm_head M=256 DRAM: the planner picks 2D 11x8 (priced 164.9, measured 173.8 on p02t05, 234690) over 1D (priced
  169.9; with the VC map 166.2 measured on p01t01, 234508). Same-die A/B of the two needed.
- **(L1) Three picks the 2D door-balance fix made slower (exabox 234498, §2.18 L1).** Not reproduced on p02t05 (exabox
  234693): gdn_inproj bf8 M=4096 ibw 10 = 16 (500.4 / 500.4 us), bf16_hifi4 ibw 12 / 8 881.1 / 887.4 (+0.7 %),
  qsa_merged ibw 10 / 8 138.3 / 138.9 (+0.5 %); the 2D VC map changes none of them. The p01t01 gdn number ran 2 chunks.
  - gdn_inproj bf8 M=4096 (2D 11x10, 2 chunks), ibw 10 -> 16: +3.4 % (631.3 -> 652.6 us). Suspected term: the in1
    strip senders' request head-of-line queue (§2.18 N9 / L1): the 2D in1 senders read through the same
    mm2d_in1_sender_writer IN1_STRIPS path on the one default request VC, and a bigger block is a deeper per-reader
    backlog. Probe: the 1D_WVC VC split applied to the 2D in1 senders (the define is set by _mode1d only today).
  - bf16_hifi4 M=4096 (2D 11x10), ibw 12 -> 8: +1.2 % (954.1 -> 965.9). Kt = 96: ibw 12's blocks load the doors unevenly
    (balance 0.75), yet it is faster. Suspected: the per-K-block fixed cost (12 vs 8 blocks: in0 multicast reservation,
    flag, C_LOOP0) under-priced against the balance term at HiFi4, where compute hides most of the in0 stream. Probe:
    zones of both, per-block in0 read vs multicast.
  - qsa_merged M=1024 (2D 10x8), ibw 10 -> 8: +0.3 % (149.5 -> 150.0): within the session noise (two passes differ by
    up to 0.7 %). No term suspected.
- **(C1) AGMM in1 column-0 overlap and wo's -13 %.** The AGMM's flat time lies between the model's no-cap and full-cap
  bounds (gdn_in 157 / 197, measured 177). minimal_matmul with K_b = 2 (wo) runs 13 % under the model.
  - Mechanism suspected: the 9 column-0 readers' read phases only partly overlap; with small blocks the per-block A is
    hidden.
  - Probe: zones per K block in `dm_in1_sender_out.cpp` (barrier wait, forward, ready wait). [AG s9.1]
- **(C1) AGMM SwiGLU epilogue: 180 us at S <= 256 (128 output tiles), 192 us at 4096 (384 tiles).** Not per tile.
  - Mechanism suspected: it serialises with the stream at small S and overlaps at large S.
  - Probe: TRISC zones per (m, n) block. Does not change the split decision. [AG s9.1]
- **(C1) Traced cross-die wait in Flash-Next's fused GR front.** About 8 us of its 36 us.
  - Probe: a traced device profile with the fused zones. The zone header include must be fixed for the tree:
    `tools/profiler/kernel_profiler.hpp` moved to `api/debug/`. [AG s12]

- **N12-1: the door-injection link rate (LINK_B2).** Port-fair + 57.5 B/clk at a door's injection merge fits R1 job j and
  P19 b04 and the p03t08 mtp_fc M=32 L1 pick (7.63 vs 8.46 us), but ranks 12 more old-sweep pairs wrong (p03t06,
  harvest assumed). Probe: R1's bank-mask readers (`r1_mkx.py` R1_WBANKS) for the compact layout on a die with a recorded
  mask other than p03t08, plus the per-packet mechanism of the 6.5 B/clk loss (packet size sweep at one merge).
- **N12-2: small-program traced period.** mtp_fc M=32 L1 aside (P1c1k1) measured 7.19 vs priced 8.52; P1c1k2 onerect
  7.63 vs 8.18; compact 8.46 vs 7.97 (p03t08, P24). The BANDS T_GAP (1.25 us + per core) vs the N12 launch data
  (~1 us per call + 2.5 k cycles per call of replay amortisation in a 10-call trace, measured on 1D): re-derive
  T_GAP / OVH_A from N12_TS-style stamps on a BANDS program, then the mtp_fc pick.
  - BSM: re-derived from stamps on BANDS programs (§2.18 BSM: launch gap 911 cycles, preamble 330, empty program
    1.02-1.18 us + 0.07-0.13 per CB with the arg tables). The mtp_fc M=32 L1 pick (compact) is a span question (compact
    weight reads +0.9 us in situ vs priced), not the period: §4 R2-4.
- **N12-3: per-call launch and replay boundary.** 1.1-1.4 k cycles from the last core's end to the next call's
  starts (global), ~25 k cycles per `execute_trace` replay (P26, 1D attn_70b). Price period = span + launch + replay /
  calls per trace for every mode once the BANDS / 2D programs are stamped the same way.
  - BSM, BANDS on p11t03 d0 (main 21a3626 and the 0.81.1 wheel alike), own clocks: launch gap 0.67-0.68 us, replay
    ~2.35 us per execute_trace (0.84-0.95 us per call above the span); the raw-stamp 1.1-1.4 k of N12 is across cores
    (offsets, BSM-1). 1D on the same die: 0.78-1.20 us (BSM-6).
- **N12-4 (closed by N14: the live planner picks 2 in1 slots, rows, for both; DRAM measured 42.90 vs 43.92 us on p04t03): attn_70b_tp4 M=64 DRAM / L1 still picks 3 in1 slots** (live, N11 off): 44.32 vs 42.99 us DRAM, 42.34 vs
  41.07 L1 (p03t08). Fixed by the combined N11 path with `readahead_steal` (§2.18 N12); lands with G34 / G35.
- **N13-1 (closed by N14: K_RESP = 2, §2.18; residual N14-2): the 1D door rate in the program.** Strip readers alone fit the serial door (K_RESP = 1, one flow per door on
  the network, `fp_model/n13/kresp.py`: P30 and W2 within ~2-6 % for blind / rows, near +18 %); in the program the doors
  deliver more (gdn near: in1 lands 0.5-1.5 k cycles before the in0 multicast; serial form -7.9 % median) and less than
  all flows at once (`door_fluid` +3.8 / +6.2 %). Probe: N12_TS stamps of a door-bound 1D (k512 / gdn_out M=64 L1 near)
  for per-door delivery vs the two forms; then price in1 with the form that holds and re-run the 33-point A/B
  (`n13/hw/cases_h.txt`, `n13/cmp_h.py`). Also open there: the L1-input in0 block (~6.5 k stamped vs 5.7 k priced per
  64-page block at ibw 8, gdn near), which paces `near`.
- **N14-1: BANDS vs 1D at M = 64-128.** With the 1D price within ~0-3 % at the measured clock (§2.18 N14), the planner
  moves BANDS picks to 1D at M = 64 / 128 on priced margins of 1-5 %, and several measure slower on p04t03 (ab2,
  `fp_model/n14/out/ab2`): their BANDS prices are 4-13 % over the measured BANDS runs (gdn_out M=64 L1 13.06 priced /
  11.50 measured, bf16_hifi2 M=128 L1 39.69 / 37.86, gdn_inproj bf8 M=128 DRAM 33.89 / 31.91). The 1D side is right
  in those pairs to 3-6 %; the BANDS small-program period (T_GAP / OVH, N12-2 / N12-3) is the term to fix (VOC).
  - VOC (2026-11-26, offline, not fixed): at the ab2 points the BANDS simulated run (`end`, at the model clock = the
    measured 1.34-1.35 GHz) matches the measured per-call time within -2.5..+1.5 % (gdn_out M=64 L1 11.42 vs 11.50,
    gdn_inproj bf8 M=64 L1 26.95 / 26.67, DRAM 27.68 / 28.10, qsa_merged M=64 L1 23.85 / 24.15, qsa_qg M=64 DRAM 19.75 /
    20.28, ple_key M=64 L1 29.73 / 29.69, DRAM 30.49 / 30.82; `fp_model/voc/n14dec.py`, die p03t08): the excess is the
    fixed T_GAP + T_START (1.66 us) added on top, while the 1D price runs ~1.2 us under with OVH_A (N14-5). Dropping the
    BANDS fixed term outright is not it: ab_check wrong-way 49 -> 53 (slower-by-3 % 12 -> 9), rc5d 8 / 8 -> 8 / 11
    (`voc/gapcheck.sh`). Next: N12-2's probe (stamps on a BANDS program: last core's end -> next call's first core
    start, per mode), then one per-call term for BANDS / 1D / 2D.
  - BSM (2026-11-26, p11t03 d0, stamped; §2.18 BSM): the fixed term was T_GAP 1.25 + 0.0019 / core + T_START 0.2 =
    1.42-1.66 us; a call costs a 0.675 us launch gap (911 cycles, own clocks, 20-110 cores alike) and a 330-cycle
    preamble beyond the simulated span: landed (`T_LAUNCH_CYC`, `T_PRE_W_CYC`, `launch_floor`), with FWD_OVERLAP so P >= 2
    BANDS does not win on it (router / mtp_fc M=128). Pick A/B vs the live tree: 17 faster by > 0.5 % at M = 64 / 128 (qsa_qg
    M=64 DRAM -17.6 %, lmh_odd M=64 DRAM -9.2 %, k512 M=64 -7.2 %, sq4k M=128 -7.6 %, router M=128 DRAM -12.3 %, ...), one
    slower (k512 M=128 DRAM +17.6 %, = the 09:45 tree, BSM-2). Still slower than the 09:45 tree: bf16_hifi2 M=128 L1
    +6.4 % (BSM-4), gdn_out M=64 L1 +9.2 % (BSM-5), lmh_odd M=64 L1 +4.9 % (BANDS 75.4 priced vs 73.1 measured: P1c2
    weight stream, the G29b family). Not closed.
- **N14-2 (part closed by N15: evaluated at the program's clock, `kresp_clock`, §2.18 N15): the K_RESP = 2 door on blind's gating door.** 9-12 % light (sq4k M=128 blind door 0 3.62 vs 4.10 k per
  block; gdn_inproj blind 7.62 vs 8.4) and evaluated at 1.35 GHz's channel rate only (lower clocks move more bytes per
  cycle against the same links). Probe: per-door stamps of a blind layout at a forced low clock; the door's request
  queue order (FIFO by arrival) is the next refinement of the sampled states.
  - N16: not addressed; the lmh_odd M=64 blind tt stamps (N15's ab4) show it again: the slowest reader's in1 block
    6.6-6.8 k cycles vs 6.11 k priced (+9-11 %). That pick moved to BANDS (§2.18 N16).
- **N14-3: G35, 2-slot far-reader gating at ibw 32, not priced.** lmh_odd M=256 ibw 32 near: priced 6.5-12 % under
  (p01t01 / p03t08 / p04t03). The landed price no longer picks ibw 32 there (ibw 16 pcn 4, measured -3.8 % vs the old
  ibw 32 pick), so it does not move a measured pick today.
- **N14-4 (closed by N15: head-of-line between a door row's two doors on one VC; `amm_out_r1.h` writes banks 4-7 on VC 3, W1 19.3 -> 17.2 k, the link rule 17.5 k now holds; §2.18 N15; residual N15-3): NoC1 write residual in situ.** With the door pace in cycles the stamped NoC1 phase is still 8 % (lm_head
  M=256) / 20 % (lmh_odd M=256 pcn 4) longer than `write_link_pages` x 45.8; writers alone (W1) 10 %. Two doors share
  each NoC1 door row (x = 0 and 9): a page to the far door crosses the near door's router; the link rule counts it
  once per door time.
- **N14-5: the measurement protocol's launch.** Every traced 10-op call pays ~1.2 us more than OVH_A (N12 P26: per-call
  launch 1.1-1.4 k cycles + a 25 k-cycle replay boundary per trace); common to every mode, so it moves no pick, but
  priced-vs-measured comparisons must add it (`n14/pvm1d.py`, PVM_OVH=1.2).
- **N14-6: stamp sets before N14 had their output phases perturbed.** N12 / N13's N12_TS copied 16 KB per core to DRAM
  at every call's end, so cores still writing (L1 or DRAM output) were slowed by the early finishers' copies (the
  "L1-output tail" of q1c / q1e: 6-9 k cycles on a few NW cores, absent in clean stamps). N14's copy (every 16th call,
  analyse call j >= 2, env AMM_TSMOD) removes it; BRISC / NCRISC slot alignment still needs a check per record
  (`n14/rcv.py` prints both).
- **N14-7 (closed by N15: the strip door's committed bursts, 1.5 x min(S, 8 KB) per block (P40), and the receivers' credit atomics at the sender's NIU (P42); §2.18 N15. The remaining M=64 losses of the A/B are N14-1 and N15-2): 1D in0 DRAM pages under the strip load.** The tt sender's read of a block's in0 pages (multicast left ->
  read barrier) is 0.4-0.8 k cycles longer than L_PAGE_DRAM + pages x C_ISS in0_tt whatever the page count (p04t03
  stamps: qsa_qg M=64 16 pages 1.57 vs 1.16 k, k512 M=128 32 pages 2.22 vs 1.73, lm_head M=256 128 pages 5.83 vs 5.07);
  the pages queue at channels busy with the strip requests. A per-page residual wait (u1 x S1 / 2, the mirror of 2D's
  IN1_CH_SHARE) was tried: right at M=64, 20 % over at M=256 with 4 KB strip requests (mean |error| 4.8 -> 5.9 %), not
  kept. Needs the channel's arbitration between its NoC0 and NoC1 doors (FIFO vs per-door turns) measured: probe the
  in0 page latency with and without the strip readers at fixed backlog. Cost today: M=64 DRAM tt 1D under 6-17 %.
- **N15-1: the in0 multicast under the receivers' in1 responses, under-priced at 64-224 KB blocks.** Stamped sender busy
  (read done -> multicast + flag issued) vs `mcast_us` with MC_2S (`fp_model/n15/mcan.py`, N14's stamp sets): sq4k
  M=128 DRAM amm blind 64 KB 1.95 vs 1.63 k cycles, lmho M=128 DRAM tt 2.05 vs 1.85, lmh M=128 L1 tt 1.10 vs 0.95,
  lmho M=256 L1 amm 128 KB 3.71 vs 3.21, ff2_70b M=256 L1 amm 224 KB 6.08 vs 5.48; right at 32 KB (qsa_qg M=64 1.02
  vs 1.01) and at lm_head / lmho M=256 DRAM tt (6.19 vs 6.24); these are the sender's own clock (read done -> issued).
  The receivers' valid read ~125 cycles after the sender's issue, but that is a cross-core interval and carries the
  per-tile clock offsets of BSM-1 (up to ~650 cycles), so it says nothing about fl0 yet. Probe: P42's protocol with a data
  multicast and strip readers landing in the receivers, by block size.
  - N16: not addressed (no probe time; the A/B's 1D picks at M = 128-256 measure within the price's +-1 % median).
- **N15-2 (closed by N16: the 10-call trace's replay boundary, E = 6455 + 536 cycles per kernel range per replay, priced as E / TRACE_CALLS in `_mode1d.replay_us`; the in-replay period was already priced within +-1.1 us at M = 64-128; §2.18 N16): 1D measures 1.2-1.4 us above its priced period at every M.** 374 traced 1D records priced at their clock
  (`fp_model/n15/kr.py`): median residual +1.26 / +1.18 / +1.36 us at 5 / 20 / 25 kernel ranges, uncorrelated with the
  range count (-0.05) or the cores (0.10): N12-3 / N14-5's per-call launch + the 10-call trace's replay share (P26:
  1.1-1.4 k cycles + 2.5 k per call). BANDS' T_GAP + T_START (1.66 us at 110 cores) and 1D's OVH_A (1.5 + 0.0016 x
  cores) price the same thing, yet BANDS' priced runs sit 4-13 % over at M = 64-128 (N14-1): with the BANDS fix and
  the measured launch in both, the M=64 BANDS -> 1D moves that measure slower (gdn_out L1 +11.5 %, bf16_hifi2 DRAM
  +6.1 %, gdn_inproj bf8 DRAM +5.7 %) price the other way. Re-derive the launch from N12_TS stamps of a BANDS program
  in the same protocol, then price it in every mode. BSM (§4 BSM-6) measured 1D's own launch gap in its own-clock frame
  on N14's stamps: 0.78-0.86 us (L1 output) / 1.17-1.20 us (DRAM output, M=64), below OVH_A + OVH_B x cores (1.55-1.67
  us): so the 1D price is not short in its fixed term but in its span, by ~1.6-2.2 us at M=64. One part found (own
  core, NCRISC writer: first packed subblock -> end): qsa_qg M=64 DRAM 2.27 k median / 2.66 k max cycles vs 1.85 k
  priced (24 door pages x WR_DOOR_CYC + RTT_W_DRAM_CYC), k512 M=64 3.27 / 3.50 k vs 2.68 k, before the write VC split
  (§2.18 N15); with it (job4 stamps) qsa_qg 1.91 / 2.10 k: the write tail is now within 3-13 %, so the rest of the
  ~1.6-2.2 us is elsewhere in the span (fill / first block). Re-derive the 1D fixed term from own-frame stamps (BSM's
  `bsm/own1d.py`) together with the span's missing part, not one without the other (OVH_A alone down would move more
  M=64 picks to 1D).
  - N16: neither. Timed as a 10- and a 40-call trace (us_L = P + E / L) the in-replay period P is priced within -1.1..+1.1
    us at M = 64-128, and the residual is the replay boundary E (tt-metal's trace allocator: the first program of each
    replay stalls on all workers and sends its binaries), 1D 8.5-11.5 k cycles at 5-8 kernel ranges and 19.7-21.5 k at
    25, vs BANDS 3.2-4.6 k (3 ranges) and 2D 6.4-10.0 k (4-7). Inside P, OVH_A (1.55-1.63 us) = the own launch gap
    0.93-1.03 + 0.31-0.77 us of span the simulation misses (gdn_out / qsa_qg M=64, own clocks), so OVH_A is kept.
- **N15-3: the write model beyond the link rule.** The flit-level model (`fp_model/n15/wsim.py`) fits NoC1 W1 within
  1-6 % in every P41 arm (all VC 1 19.1 vs 19.0-19.8 k, row 10 alone 17.1 vs 17.6-17.9, split 16.0 vs 16.9-17.6) but is
  12-17 % under on NoC0 (30.3 vs 34-35 k: the NoC0 writes' ack / column mechanism it lacks); with the split the time
  left over the doors' 11.5 k is column head-of-line between door rows (one row alone 15.3 k). The planner keeps
  `write_link_pages` x WR_DOOR_CYC (W1 17.5 vs 16.9-17.6 k measured); a closed form of the column head-of-line is
  the next step if an in-situ DRAM-output 1D write phase misses.
  - N16: in situ at M=256 the DRAM-output write phase is paced by compute, not by the link rule: the flit model replayed
    with each writer's measured subblock-ready times (`fp_model/n16/wsim_s.py`, WS_READY; N15's ab4 stamps, p04t03)
    ends every lmh_odd M=256 writer 0.4-0.8 k cycles before its measured end (the write barrier's acks) and every
    lm_head M=256 writer too, except core (10, 6) (north of the sender), which ends 8.25 k cycles after its last
    subblock (model < 1 k): not a link / VC / door mechanism of the model (§4 N16-3). No closed form needed yet.
- **N16-1 (for PF): 2D re-picks to a smaller ibw are 3-13 % slower than the 09:45 / N14-start picks.** In the combined A/B
  (§2.18 N16) 13 of the 15 points > 3 % slower than the faster reference are 2D picks of the live `_cost2d` at a smaller
  ibw (same grid): k512 M=512 DRAM ibw 16 -> 4 26.57 vs 23.55 us, sq4k M=512 DRAM 8 -> 4 91.62 vs 84.79, qkv4k M=512 DRAM
  / L1 137.46 / 133.12 vs 129.03 / 125.87, ff2_8b M=256 L1 / DRAM 16 -> 7 144.00 / 146.46 vs 135.41 / 139.57, lmh_odd
  M=512, ff2_70b_tp8 M=512, bf16_hifi2 M=512 L1, ple_key M=256 DRAM. The live 2D model prices the two ibw within 1 %
  (ff2_8b M=256 L1: ibw 7 132.74, 16 133.92; bf16_hifi2 M=512 L1: 4 75.03, 8 75.28; `fp_model/n16/ibw2d.py`) and puts
  the larger ibw's extra in exp_in1 (38.8 vs 32.9 us), while the 09:45 model gave the larger ibw 10 us less exposure.
  Measured, the small-ibw plan runs 11.3 us over its price and the ibw-16 plan 1.5 us (ff2_8b M=256 L1, 64 vs 28 K
  blocks at 1.1 GHz): ~190 cycles per K block the model does not see. Next: 2D stamps per block at two ibw of one point (the in1 row-0 requests per block under IN1_R0AGG / EARLY).
  - PF4 (2026-11-27, §2.4 PF4): mechanism found and priced (the read-ahead sender's period is its own loop; the early
    issue saves nothing on 11-column grids; the multicast pays its worst column's own next-block responses). Same-die
    A/B: k512, sq4k DRAM / L1, ff2_8b DRAM / L1, bf16_hifi2, ple_key within 3 % of the faster reference now; qkv4k,
    lmh_odd, ff2_70b_tp8 M=512 still +3.0..+6.5 % (ibw 4: the early issue's own cost there, §4 PF4-1).
- **N16-2 (closed by TRC: one mechanism for every mode, `_cost2d.replay_cyc`, reported, not priced per call; §2.18 TRC) (for BSM2 / PF): BANDS and 2D pay the replay boundary too, unpriced.** Per replay of the 10-call trace: BANDS
  3.2-4.6 k cycles (3 kernel ranges; 0.26-0.34 us per call), 2D 6.4-6.5 k (4 ranges) / 6.8-10.0 k (7) (0.45-0.75 us per
  call); 1D prices its own (`_mode1d.replay_us`, §2.18 N16). Their per-range cost is lower than 1D's form (the
  kernels' binaries differ): price each mode's from its own kernel ranges and binaries (ELF sizes of every kernel
  variant of the A/B: `fp_model/n16/out/ab/elfsizes.txt`). Until then BANDS is favored by its share against 1D (gdn_out
  M=64 DRAM BANDS 13.40 vs 1D 13.00 us, picked BANDS).
- **N16-3: one NoC1 writer straggles in situ (lm_head M=256 DRAM 1D, p04t03).** Core (10, 6), north of the in0 sender,
  ends 8.25 k cycles after its last subblock (every other writer within 1 k, as the flit model replayed with the
  measured ready times gives: `fp_model/n16/wsim_s.py`, WS_READY): the call's span is 2.6 us over the price there. Not
  a link / VC / door mechanism of the model; probe the sender's neighbour's NoC1 writes with and without the sender's
  traffic.
- **N13-2: 2D with M chunks under L1 I/O.** ff1_8b M=512 2D [11, 8] ibw 8 chunks 2: priced 247.98, measured 275.44
  (p03t08) / 295.24 (p01t01); 1D priced 241.87, measured 249.17. Reached only when the CB room is < 1200 KB (a caller's
  L1 tensors), but then it decides 1D vs 2D.
- **BSM-1: per-tile wall clocks are offset by up to ~650 cycles** (fixed by core position; ping-pong map in
  `fp_model/bsm/out/probes3/pp.jsonl`, `bsm/hw/pingpong.cpp`). Cross-core intervals from raw stamps (N12 / N14's sender
  vs receivers, N11 P19 door timelines, R2's reader / writer overlaps) carry offset differences of this size; re-read them
  in each core's own clock or corrected by the map.
- **BSM-2: k512 M=128 DRAM BANDS P1c3 under-priced 3 us** (own span 12.24 vs simulated 9.24; 13.10 measured vs 1D
  11.14, so the BSM terms move this pick back to the 09:45 tree's BANDS). Stamped: the first activation chunk lands 1.0 us
  later than priced (the sender's 32 pages under the 96-reader start burst, cf. N14-7) and the NoC1 output writes drain
  over ~180 page-times from the first ready tile vs 104 pages on the busiest link (CLK's paced form gives 3.55 us vs
  BW_W_DRAM's 3.31: neither). Probe: the writes alone at this layout; the sender's pages with / without the readers.
  - BSM2 (2026-11-27): the write half was a door row's two NoC1 doors blocking each other on VC 1: kernel AMM_OUT_WVC
    (banks 4-7 on VC 3) measured 12.15 -> 11.23 us on p01t01 (flit model -0.90, measured -0.92); the write phase is
    priced from the routes (`write_links`). The activation half is not the weight stream (unchanged with the weight
    reads skipped): probe the first chunks' page reads and multicast alone, stamps at the read barrier. §2.18 BSM2.
- **BSM-3: request VC per bank for the weight stream.** bank & 3 vs (bank & 3) ^ (bank >> 2) in program5, 79 auto-pick
  points (`bsm/out/vcab`): the head M=1 -4.7 %, k16k M=64 P1c1k2 +1.1 / +1.5 %, the rest within 0.5 %. Choose per plan
  once request head-of-line is priced (`_cost_bands.req_hol`, N9 trial) with the per-bank reader shares (G29b).
  - BSM2: the unequal shares are the request tree's round robin behind a door's backlog (route order, nearest first;
    lmh_odd M=64 bank 4 54.6-74.3 us); bank 4's row-11 readers merge into bank 0's backlog on VC 0. Same-VC crossing
    counts do not order the maps (k16k is slower with the map that has fewer). Choose per plan with BSM2-1.
- **BSM-4: ring activation chunk period.** bf16_hifi2 M=128 L1 (P1c1, Da 8): measured 2.00 us per chunk (2 blocks, the
  weight's pace), priced 2.105; over 16 chunks the last one lands 1.5 us late and the BANDS price loses to 1D (37.11
  measured vs 1D 39.49). The W10 ring terms (G3).
  - BSM2: 2712 cycles per chunk measured vs 2807 priced, at a model clock of 1.332 GHz where the die ran 1.350
    (BSM2-3); the remaining 95 cycles need A_MC / loop zones. C_BLK_NOC while landing would pick BANDS here (38.84 vs
    1D 38.97 priced) but waits for the K split (BSM-5).
- **BSM-5: compute per K block in situ.** Compute-bound BANDS blocks measure 0-66 cycles beyond pairs x mm_pair_cycles
  (gdn_out M=64 L1 802 vs 902 priced per block); C_BLK_NOC 44 fixes gdn_out M=64 L1 but costs ab_check 50 -> 55 (§3).
  The 100 (MEAS_cp s4) came from the 2D kernel with unpaced writers; the BANDS form depends on what lands per block.
  - BSM2: per member from stamps (`bsm2/blk.py`): gdn_out M=64 L1 0 cycles over the pairs, qsa_merged M=64 L1 43-54,
    k512 M=128 DRAM 42-90, small blocks 90-180 (with a tail the stamps cannot separate). C_BLK_NOC paid only while
    data lands (`bsm2/cand_blk`) exposes qsa_kv M=128 L1 k8 aside (9.04 priced, 11.44 measured, 2D 8.16): price the
    K-split tail first (QKV-4: copy-add 164-182 cycles per tile vs C_COPY_ACC 102; 7 x 16 KB partials landing in one
    core serialize at its port), then land it.
- **BSM-6 (for N15 / PF2): the 1D / 2D per-call term.** 1D on p11t03 d0 (N14's stamps, own clocks): launch gap 0.78-0.86 us
  (L1 output; gdn_inproj M=128 DRAM 0.79), 1.17-1.20 (k512 / lmh_odd M=64 DRAM output, NoC1 writer); per call above the
  span 1.28-1.70 us. OVH_A 1.5 + 0.0016 / core is the 2D / 1D term; BANDS now uses its stamped one, so the modes'
  fixed terms are no longer the same convention: re-derive OVH_A from 1D / 2D stamps the same way.

  - N16 (1D, own clocks, live kernels on the arg tables, p04t03): launch gap 0.93-1.03 us (gdn_out M=64 L1, qsa_qg M=64
    DRAM); N15's ab4 rings (N14's start tree, NoC1-writer wrappers on per-core args) 0.94-1.78. The per-call cost
    beyond P in the 10-call protocol is the replay boundary E / 10: 1D 0.65-1.6 us, 2D 0.45-0.75, BANDS 0.26-0.34
    (§2.18 N16). 1D prices E (`_mode1d.replay_us`); BANDS (BSM2) and 2D (PF) do not yet (§4 N16-2).
- **BSM2-1: the request tree's shares (G35, G29b, BSM-3, R2-2, the per-member write queue).** A bank's readers share
  its door by request arbitration: round robin per input port at every router whose output link the door's
  backlog fills (1-flit requests, VC buffers, ~6.5 held by the door), the requests in flight elsewhere; banks whose
  requests cross on one VC (bank & 3: 0 and 4 on row 11) share one backlog. Stamps: lmh_odd M=64 DRAM bank 4 / 6
  readers 54.6-74.3 / 42.3-72.3 us in route order (priced 73.2 all), k512 M=128 bank 4 3.65-5.17. Prototype
  `fp_model/bsm2/rqtree.py` gets the order, not the coupled backlog's depth. Unlocks BSM-3's per-plan VC map, R2-2,
  the per-member write queue (`bsm2/candA`) and BSM2-2.
- **BSM2-2: REQ_A at queued requests.** Hidden at 2-3 KB pieces with 8 readers per bank (qsa_merged M=128 L1 c2: the
  REQ_A-free price fits every bank within 0.6 us, with REQ_A 2.0 us over), partly at ~1 KB with 10-12 (cs 3: +5-8 %
  over the REQ_A-free price). Lands with BSM2-1 (`bsm2/cand_reqa`).
- **BSM2-3: the TDP clock model on p11t03 d0.** Every stamped BANDS program ran at 1.346-1.350 GHz; `_cost2d.clock`
  prices them at 1.22-1.35 (qsa_merged M=128 L1 1.221, gdn_inproj M=128 DRAM 1.226, bf16_hifi2 M=128 L1 1.330). On
  p01t01 the same plans did throttle (gdn_inproj M=128 DRAM 1.18, qsa_merged M=128 DRAM 1.20): the contour is per
  die. Owner PF3 / CLK (`_clockcal`); `_activity` is BANDS's input.
- **BSM3-0 (landed 2026-11-27, coordinator): fused MLP with a DRAM output.** BSM2's `AMM_OUT_WVC` (program5, DRAM output on NoC1) reached phase B of the fused MLP, whose `_mlp._merge` accepted only AMM_FAST_MM: `amm.mlp(..., plan="fused")` with a DRAM output raised. Fix landed alone (independent of the BSM3 pricing): `_mlp._merge` passes it as AMMB_OUT_WVC; `mlp_astream.cpp` defines AMM_OUT_WVC around phase B's include only (phase A's hidden L1 writes keep the default VC). test_automatmul_mlp 16 passed on exabox 239426 (op C, same two files); fused-MLP write time with vs without the phase-B split neutral (+0.15 .. -0.72 %, job 239452). Backup of the pre-fix files: `fp_model/bsm3/mlpfix_base/`.
- **BSM3-1: small-piece cs 2 at L1 I/O is under-priced 2-6 us.** gdn_out M=64 L1 P1c2 13.53 measured vs 11.28 priced
  (P1c1 11.50 / 12.25), bf16_hifi2 M=128 L1 P1c2 43.37 vs 37.01 (P1c1 39.45 / 38.84; exabox 239427, p01t01). The
  replayed weight stream of these plans ends before the fluid bank bound (1-2 KB row pieces, REQ_A hidden), but REQ_A is
  at most ~1 us there (stamped cs 2 readers +0.3..+1.1 us late): look at compute / activation / output of cs 2 with an
  L1 activation (no stamped c2 L1 program yet). Blocks BSM3 (`fp_model/BSM3_HANDOVER.md`).
- **BSM3-2: the aside activation at M=128 DRAM.** qsa_qg P1c3 aside 30.83 measured vs 26.80 priced (P2c1 27.44 /
  26.84; base priced it 26.58 and picked P2 by 0.4 %); qsa_merged P1c2 aside 29.14 vs 29.63 with onerect 27.84 vs
  30.17 (BSM3's WR_QUEUE adds 0.8 us to onerect's output tail, not seen on hardware; its op-level evidence predates
  AMM_OUT_WVC except k512 M=128 DRAM). Family "P1 c3 [noswap,aside]" measured / model 1.05 (ab_check, 17 plans).
- **BSM3-3: planner time with the request tree.** Warm 1.31x, cold 1.70x (the vocabulary head 4.4x, 3.1 s: 8 replays
  of 20 k requests). Open: an analytic share for a door whose readers are all backlogged.
- **TRC-1 (for BSM4): BANDS' in-replay over-price at M = 64-128 decides the 1D / BANDS picks now.** Without N16's 1D replay
  share 23 of 200 rc7b picks (M = 33-512, p03t08) return to 1D. In P, 1D still loses at gdn_out M=64 L1 (11.96 vs
  11.18), bf16_hifi2 M=128 L1 (39.72 vs 37.62), sq4k M=128 DRAM (42.97 vs 41.90) (N16 s1), where BANDS is priced 12.35 /
  39.03 / 44.04. Fix BANDS' P there (BSM3-1 / BSM3-2 family), not the replay share. TRC's hardware A/B: §2.18 TRC.
- **TRC-2: E's residual by rectangle distance.** The mechanism prices every further rectangle at the same round trip;
  2D with 4 groups measures 6.9-10.1 k against 11.1 k priced (8x8 grid N=512: 7.0-8.0 k, N=256: 10.0 k), 1D rows +1.1-1.3
  k. Price each multicast round trip by the rectangle's hops from the dispatch core (NOC-19's 16.06 cycles per hop) and
  whether the binaries' DRAM read is hidden by the prefetcher's run-ahead (the profile's 747-1106-cycle gap before the
  first binaries). Reported only (E is not in t_us), so no pick depends on it.
- **TRC-3: dispatch-bound runs.** A call's dispatch hides behind the previous program only when that program runs
  longer; ttnn.add 32 x 5120 is dispatch-bound alone (7.1 k cycles of dispatch, 4.5 k of them unique per-core RTAs). A
  model with runs of short ops would see each op's dispatch with binaries (`disp_bin`: BANDS 3.1 k, 1D near 9.7 k, rows
  17.6 k cycles). Not priced (the neighbours are unknown). Since FLR (§2.27) the 1D / 2D period's floor is `disp_bin`
  (the program's own dispatch with binaries), not the cached dispatch.
- **FLR-1: the dispatch-bound context costs more than the floor.** tra_m32 1D rows among six short tt-metal ops costs
  31 us per call (about its `disp_bin` 14.5 + its run 13; the non-overlap is inferred, not profiled); near costs 5.4 (it
  runs under the other ops' dispatch). The price is per program; the neighbours decide the rest. A model-level dispatch
  schedule (sum of dispatches vs sum of runs per layer) would carry it.
- **ACT-1: power per cycle beyond the FPU duty (§2.28).** At equal duty, LoFi sub 4x1 runs at k 0.95-0.96 and the il128
  shape at 0.89 (d 0.70); DUTY_K has one curve per precision. A second activity term (pack / unpack per output tile?)
  is unmeasured.
- **DRM-1: the il read's coupled drift (§2.29); priced by NTP (§2.30), residual NTP-1.** The rate is the row-11 response link (fluid, no constant); the depth
  penalty is the readers' drift under the 2-slot in0 window with unfair service at the binding links (coupled replay W
  2 = the op within 1.5-3.8 k cycles). A price needs each reader's share at the binding links under the routers' round
  robin (the fluid's coupled rate is the upper bound; ISR-6's cycle model with ttsim's rules reproduces the depth
  penalty's size with 2-block coupling but runs 3-6 % low in rate and ~1 s per configuration). il_q27's m32 / m128 picks
  stay as they are until it is priced.
  State at the end of DRM's round (2026-12-08, `fp_model/drm/ilsim/`):
  - **Merge probe** (exabox 263861, p01t06 d0 / d1, `fp_model/drm/probe/mk_merge.py`, `merge_an.py`): bank-0 readers
    and bank-4 readers west of door 4 share row 11's eastbound links (door 0 injects at its NIU, door 4's responses
    arrive on the X input). Alone each side streams 44.5-44.9 B/clk; both saturated (q 2 or q 8) door 0 gets 20.1 and
    the through traffic 40.6, sum 60.7 = the link's payload (the route model holds): the router serves the through
    input twice per NIU turn [M]. ttsim's per-port round robin gives 30.2 / 30.2. One side light (4 readers, q 2):
    41.4 / 13.1.
  - **Event fluid** (`ilfluid.py` / `.cpp`; per-port round robin or max-min, the measured door, per-(reader, door)
    149-cycle spacing, issue, round trip): 0.80-1.15 of the free and coupled (W 1-3) replays; it streams a reader's
    banks as parallel flows, which mis-orders blocks with uneven bank splits. Rejected as the abstraction.
  - **Request-level DES** (`ildes.cpp`, ~0.5 s per configuration): readers issue in order, doors serve in arrival
    order (24.4 cycles per 1088 B, 149 per reader), responses cross links as 18-flit packets (per-input-slot round
    robin, unbounded queues), the probe's coupling release latency (~550 cycles) measured from its master stamps:
    0.91-0.97 of all 48 replays, nearly uniform, but flat in depth (its main-phase rate sits at the fluid bound).
  - **Cycle model** (ISR-6's rqsim2 with the il reader, `ilsim.cpp`; ttsim's rules, 16-flit VC buffers, wormhole):
    0.95-1.05 of the replays with the depth penalty's size, but 31-35 B/clk on the 8-bank probe where 34-38.5 is
    measured; with the measured 2:1 merge rule (`wrr 1`) it reproduces the merge probe and gets worse elsewhere
    (1.05-1.11). Door acceptance depth (8 / 16 / 64) and the low-throughput credit rule do not move it.
  - So the drift needs a link-level flow-control model (blocked 18-flit packets on finite buffers) that matches both
    the merge probe and the 8-bank probe; none of the three does. Not priced.
- **NTP-1: the il price's residual depth penalty (§2.30).** Priced with the request-merge rule, the coupled read, the
  in0 chain and every row group's compute, the il configurations still come out short at deep blocks: -5 to -14 % at
  ibw 10-20 (M128 pcn 2 amm ibw 5 / 8 / 16 on d0: +2.8 / -5.4 / -9.4 %; about 2 x t_blk missing), and the free
  replay's far rows land up to 2x later than the model. The base rate is the fluid bound (60.44 / f_L), 3-6 % above the
  replays' main phase. Measured, not yet priced: the coupled replay with the op's compute reproduces the loss (+4.5 to
  +6.2 us at M128 ibw 16) where the model gives +2 to +5. The picks it makes beat tt-metal on the measured sweeps; the
  measured best (pcn 2 ibw 4-5 amm at M128, pcn 5 ibw 5 at M32 on d1-d3) is not yet the pick.
  Short K is the same residual: tra_m32 (K 2048, 2 to 8 blocks) moves to pcn 1 ibw 16 on d0 and measures 1.0 % slower
  than the old pcn 2 ibw 8 (the price spreads the two by 9 % in the other direction).
  IBW (§2.33): the short-K ibw preference was the fluid's lockstep block turnover (every door idle ~570 cycles a block),
  now priced away by the readers' launch spread; the base-rate part (the row-11 doors below the fluid bound, ~9 %
  fast on tra's free replays at every depth) remains, with NTQ-1's paced door tested and not landed.
- **NTP-2: the il clock (§2.30).** On the dies' own contours the il read's activity (duty form, DUTY_K_IL) prices M128
  ibw 5-16 at 1.309-1.324 GHz against 1.325-1.340 measured (~1 % low); on the default contour 1.25-1.28. A power
  term beyond duty for these shapes (ACT-1) or the contour; unmeasured.
- **NTP-3: il_head_m32's pick on p01t06 d1-d3 (pcn 122 ibw 2, 16 readers) is priced 805 us and measures 1022 (§2.30).**
  The issue-saturation hypothesis is refuted [M] (exabox 267045, p01t06 d0 / d1 / d2, `fp_model/ntp/` NTP4: the il
  reader's block issue sampled with the NIU's response counter, il_probe.cpp mode 6): 16 readers at 122 / 244 / 488
  requests per block issue at 69.8 / 55.8 / 47.9-53.2 cycles per request including the block's fixed cost, exactly as
  one reader alone on an idle path (44.4 at 976); in the full replay 39.5-42.6 cycles per request; in flight up to 43-54
  per reader on the il_q27 box with no stall. No outstanding-request cap: nothing to exclude from the candidates. What
  is slow is the read itself: the replay of that layout runs 948 us on d1 (33.0 B/clk per bank, 0.82 of the fluid bound
  40.2 at f_L 1.50), its row 3 west group (7 readers) ending 18 % after the others (1220 vs 1036 k cycles), where the
  price's groups end together; the op adds 74 us of compute coupling over it (the old pick: 4 us). Across il_head's and
  tra's layouts the measured rate is 0.82-0.95 of the fluid bound and nearly flat (31-37 B/clk per bank) while the bound
  moves with f_L (35.8-40.3): the layouts the bound rates highest (f_L 1.50) are the ones the new price wrongly prefers
  (tra pcn 1, il_head pcn 122 on d1). A row-level head-of-line term (a group's requests to its second door column pass
  the first column's turn router behind those turning there) does not move the replays (prototype `ntp_block_hol.py`).
  Open: the per-layout base rate below the fluid bound (with NTP-1).
- **NTQ-1: the il read's per-layout rate and lagging group (NTP-1 / NTP-3 follow-up, 2026-12-09); NOT found, NOT
  priced.** Branch price unchanged (§2.30). Data `fp_model/ntq/` (probe exabox **267071**, p01t06 d0 / d1 / d2, start /
  end / trap resets rc 0; NTP's jobs re-analysed). Measured / established:
  - **tra_m32's regression is not the read.** The in-replay period P of the new and old picks is equal (Galaxy a09u14
    c0: p2 ibw 16 12.68 vs p2 ibw 8 12.65 us; QB2 d0: p1 ibw 16 14.06 vs p2 ibw 8 14.04); the sustained 10-call number
    differs by the replay boundary E (12.8 vs 7.4 us; 8.1 vs 6.9). Open: what makes E depend on ibw (dispatch side).
  - **The main-phase rate** (10-90 % of bytes, every coupled replay of il_head / il_q27) is 0.93-0.97 of the fluid bound
    60.44 / f_L, except il_head pcn 122 on d1 / d2 (0.89-0.90; d0 0.96). tra's whole-span shortfall is ramp and tail:
    its main phase is at the bound.
  - **pcn 122's lag is an injection limit** of the 7 readers west of x 9 in one row (issue 44-58 cycles per request vs
    39.5, an x gradient, x 7 fastest); the other 9 readers run issue-bound. It needs all three reader groups: any two
    (9-12 readers) run equal, uninjected, at 0.92-0.94 of the bound, which the block model reproduces (+-3 %). Moved to
    door-free rows 4 / 7 it persists (rows 7 / 8 with a different x pattern: x 2-3 unimpeded, x 1 / 4 starved).
  - Ruled out: per-bank imbalance (122 columns spread every reader evenly over the banks; tra's single-bank readers run
    at the bound in the main phase); a shared endpoint (the bank -> door table has 8 distinct doors); the door at the
    row's turn router (door 5 at (9, 3)) holding the row's FIFO (the lag persists in rows without a door); a per-reader
    in-flight window (Little closure: already in the block model, which fits the subsets); the row's request FIFO
    coupling its two door columns (head-of-line lockstep per group: d0 moved-row spans to +-1 %, d1 unchanged, coupled
    replays median -6.2 % vs -5.6 %); the spec's shared VC buffer (64 entries a port, 1 + 48 per VC) in ttsim's cycle
    model (no change).
  - ttsim's cycle model (`fp_model/drm/ilsim`) reproduces the coupled replays within -1..+5 % (d1 pcn 122 +0.8 %) but
    not the lagging readers nor rows 7 / 8 (-11..-18 %). In it the loss is the binding doors' NIUs (one response at a
    time, flits paced at the channel) losing cycles to the through responses at (0, 11) / (9, 11): links 85-92 % busy
    with a response queue waiting. The closed form of that (door paced at c, per-flit round robin with the through
    stream) fits the main-phase rates to 2.7 % with c 47.4 B/clk and 1 : 1, but is 9 % pessimistic with the measured
    door 44.6 and the measured 2 : 1 through priority: not a validated rule.
  - Next probe: the routers' per-VC output flit counters (BH, 0xFFB2_0500) along row 3 and columns 0 / 9 during the
    pcn 122 replay, to see where the west group's requests wait and whether response VCs starve.
- **CMO-1: the pack-bound period's contention term (§2.32); identified, NOT priced.** When the pack thread binds, the
  subblock period is the pack thread plus 4-33 cycles (median 10, at most 15 %; 108 pack-bound configurations of exabox
  267264 / 267377 / 267397). With the packer's L1 accumulation off (CMO_NOACC) it is the pack thread alone (1 x 4 kd 1
  bf8 190 vs 200, bf4 193 vs 221, bf16 190 vs 194; LoFi 1 x 4 kd 2 bf8 192 vs 220), and it is 2 cycles with bf16
  partials: the accumulation's L1 reads contend with the unpacker's. It grows from bf16 to bf8 to bf4 weights although
  bf4 reads the fewest bytes, so it is the unpacker's request pattern (exponent sections), not its bytes. Probe: the
  unpacker's L1 request count per tile by format, and the packer's read / write interleave, against these deltas.
- **CMO-2: subblocks per block <= 3 (§2.32).** il_q27_inproj_m32's d0 pick (pcn 3 ibw 5 1 x 1, 3 subblocks a block)
  measures 866 cycles a block in the compute probe against 718 priced (-17 %, the same before and after CMO): with 3
  subblocks the block's drain and restart are most of it and the steady-state period does not apply. Its op timing is at
  or below tt's best (§2.30), so the pick is not at risk; a block-start term (the first subblock's unpack -> math -> pack
  latency) would close it.
- **CMO-3: the moved picks that fail the bar (§2.32 round 2), NOT fixed.** QB2 p03t06 (269487): ff1_8b M 512 fp32 L1
  in-place weight on d0-d3 (+4.7-7.9 % vs old and tt) and il_head_m32 d1-d3 (+5.5-5.7 % vs old); Galaxy a09u14 chip 1
  (268895): il_head_m32 (+4.5 % vs old, +0.9 % vs tt) and gdn_inproj M 512 DRAM strips (+5.0 % vs old). The mechanisms
  are outside the compute term: the il read's coupled price is non-monotonic in its compute (il_head; IBW's), the
  in-place 2D read under N chunks is under-priced (ff1 fp32 L1: the chunks split N, so the weight is read once and the
  activation twice; the price read every weight through prepare_weight's 32-strip bank map, where an in-place out_perm
  weight has one strip per bank, so a chunk's weight sits in 4 of the 8 banks), the 2D 11 x 8 vs 12 x 8 data movement
  (gdn). Round 3 (in progress): the bank map is priced in both (`_cost2d.segments_2d` / C++ `segments_2d`, the 2D in1
  shape, response overlap and lower bound read Cfg out_perm); alone it raises the in-place chunk's price 1-7 % against a
  measured ~13 %. Round 3's zones (270066) found the rest: the 4 banks' doors, one door column, priced in round 4 by the
  shared door model (§2.32 round 4: GDDR channel x the column FIFO's head-of-line); _pyref's in-place ff1 fp32 L1 pick returns to the old (= tt) plan. il_head QB2: the in-op compute is
  the isolated compute (0.25 %), so nothing in the compute term moves it; IBW's 1D read. gdn: bank occupancy is equal for
  both grids, not the differential; open. Not run: the
  70-cell NAT pick diff on p03t06's dies (the host's tt-smi cannot run, so the harvest was not recorded, and the sandbox
  was down; the on-device check covered the candidates instead); p01t06 and p04t04 (held all day).
- **CMO-5: a cancelled job's container outlived it (268838, 2026-12-10).** The EXIT trap reset the Galaxy (~45 s) before
  its `docker rm`; the scancel's SIGKILL came first, and the container (`sleep` bounded only by the job's end) held the
  chips' locks for 3 h. The CMO sbatch now removes the container before the reset and bounds it by a heartbeat (the
  container exits 90 s after the batch script stops touching it). The node was rebooted by fabric_hc_self_heal at 07:44.
- **CMO-4: 1D without AMM_FASTBLK pays the partials handshake (§2.32).** il_head's pcn 122 ibw 2 block spends 951 cycles
  (9.4 %) popping 61 partial subblocks; 2D's AMM_FASTBLK (one reserve / push per block, MEAS_cp s8) removes that loop
  (the probe's FASTBLK variant of the same block: 8783 vs 10065 cycles). Enabling it in mode1d_program (and in the 1D
  price: c_blk FB and no handshake) is a kernel-protocol change that needs its correctness run; not done here (deferred
  by the coordinator). Expected compute saved per call (probe blocks x blocks, at 1.35 GHz; the call gains it only
  where compute binds): il_head pcn 122 ibw 2 1 x 2 -1282 x 80 = 76 us; pcn 59 ibw 2 1 x 1 ~-1430 x 80 = 85 us; pcn 81 /
  39 ibw 1 1 x 3 -257 x 160 = 30 us; il_q27 pcn 3 ibw 5 1 x 1 -90 x 32 = 2 us.
- **NTQ-2: il_head_m32 on p01t06 d1, router counters and op zones (2026-12-09); NOT priced.** Data `fp_model/ntq/`
  (exabox 267094 router counters, 267128 op zones; QB2 p01t06 d1 with d0 as control; start / end / trap resets rc 0).
  Probe: `il_probe.cpp` mode 9 (each reader reads its own router's per-VC output packet counters and status words by
  MMIO every 4 blocks) + `il_ctr.cpp` (a sampler core on NoC 1 reads the counters of 12 door-row / door-column routers
  every 40 k cycles, NOC_NODE_ID-checked); op zones from `ntq_cap.py` (forced AMM_1D configs, HRV job F's reader zones).
  - **The counters count packets.** Requests ride VC 1 (VC 9 after the x dateline), responses VC 6 / 7 (14 / 15 after
    it). On (0, 11) -> (1, 11) the door's own responses and the wrapped through responses share VCs 14 / 15; on
    (9, 11) -> (10, 11) the door uses 6 / 7 and the through 14 / 15.
  - **The binding links run at 90-95 %, not 100 %** (packets x 18 flits, 27.5 k-cycle windows): d1 pcn 122, all 16
    readers: (0, 11) 89-91 %, (9, 11) 94-95 % (coupled 89-93 / 87-94 %); d0: (9, 11) 94-96 %, (0, 11) 73-77 %. Door
    rates 33-35 responses / k-cycle on d1 (36-38 B/clk; fluid 40.2). A paced door (the measured 44.6 B/clk) under
    per-packet flit round robin with ONE through packet predicts these door rates within 1-3 % from the measured through
    shares; with the 2 : 1 of two through packets it is 7 % low. The flags show both through VCs held about half the
    time, so neither share is established. As a price (with the fluid's shares and the head-of-line rule below) it
    moves the coupled replays from a median -4.6 % to +1.7 % but is 3-12 % pessimistic on d0 and up to +23 % on 2-row
    subsets (mean |error| 5.5 % vs 6.6 %): not priced.
  - **Where the west group waits:** row 3's eastbound request VC 1 is held (and flagged blocked) at x 4-7 in 83-94 % of
    samples, and column 9's request VC into door 4 ((9, 10) -> (9, 11)) in 92 %; in every 2-group subset neither. The
    west group's single FIFO carries both columns' requests through the column-9 turn into that backed-up column, so its
    column-0 requests wait behind its column-9 ones (head-of-line); the other groups' column-9 requests reach (9, 3) on
    their own FIFOs (the dateline VC, the column). With the measured door rate, the block model with that lockstep
    reproduces the west group finishing last (d1 free replay -2.5 %, coupled +0.2 %); with the fluid rate it does not.
  - **The op (zones):** d1 pcn 122 ibw 2: every core's block period is 17.15 k cycles; 13 of 16 readers wait 4-5 k
    cycles a block for a free in1 slot, the west readers x 2-3 never: the op runs at the west group's in-op read
    (replay 15.3 k). d0: 15.2 k, read-bound. Compute per block, measured: 61 subblocks (1 x 2) at 214 cycles = 13.1 k
    + ~0.4 k, against the price's 9.25 k (pair_cycles 36.1 x 244 + c_blk 330 + 100): at kdepth 2 the pack of each
    subblock's 2 tiles (C_PACK 128 cycles) overlaps the 4-pair math only partly. pcn 122 at ibw 4 / 8 does not fit L1 (2
    in1 slots x ibw x 122 x 1088 B) and fell back to a 2D plan (pcn 89, 11 cores: 948 / 885 us d1 / d0).
  - Sustained, us (d1 / d0): pcn 122 ibw 2 1022.2 / 957.5, pcn 20 ibw 8 907.2 / 871.6, pcn 45 ibw 1 909.4 / 859.1.
  - **tra_m32 on the a09u14 harvest (DSP §2.31: P 12.80 vs 12.65 us, p2 ibw 16 vs 8)**: the price ranks them 13.14 vs
    15.03. Its block timeline (simulate tl, columns 1, 3-7, 10-15): ibw 8 lands a block every 1.55-1.6 us, latency-bound
    by the 2 in1 slots and one block in flight per reader (as the QB2 d0 replay: 2.2 k cycles a block); ibw 16 lands
    one every 2.35 us, i.e. 128 requests a bank at 44 B/clk with the issue hidden, where the QB2 d0 replay takes 4.2 k
    cycles (3.1 us) a block. The 2.4 us the price gives ibw 16 is its block read, ~0.9 k cycles a block short (DSP-1's
    late first block is the same size). Tra's readers each hit two fixed banks (Nt % 8 = 0). Mechanism not identified.
    **Found (IBW, §2.33):** the ibw-16 block is short at every depth (the row-11 doors' base rate); ibw 8 matched only
    because the price charged it the fluid's lockstep turnover once per block. Priced: the launch spread; tra_m32 on
    a09u14's harvest now picks pcn 2 ibw 8.
  - The Galaxy lead (readers in row 11) does not apply: on the 12 x 10 Galaxy grid pcn 18 and pcn 20 both use physical
    rows 2-10 (`mk_ntq3.py` prints the rows). The Galaxy replay that separates depth from layout (pcn 18 / 20 x ibw 20 /
    10, and tra p1 / p2 x ibw 8 / 16, chip 0 and the first chip with a09u14's harvest: `ntq3_glx.sh`) is staged in
    /data/tcheda/ntqx/scripts but did not run: a07u14's /scratch failed at staging (job 267159, no device work, exit
    reset rc 0), then bh_110a_sc16 stayed ~15 jobs deep (267163 / 267175 / 267228 cancelled while pending).
- **IBW-1: the shallow-block read under load (§2.33); step 1 (the door column's head-of-line) priced round 6, step 2 open.** With the turnover priced away, the il read at few
  requests per reader per block is priced fast: tra pcn 2 ibw 4 (8 requests a block) -16 % on its free replay;
  il_q27_m32 on a09u08 c0 pcn 5 ibw 4 (20 requests, 26 readers) -4.2 % against pcn 2 ibw 5 (10 requests, 65 readers)
  -2.1 %, so the price picks pcn 5 ibw 4 there and it measures +1.8 % against the old pick (267435: the bar fails in
  this one cell). The lockstep turnover the old price charged had stood in for this cost. The probe's barrier at tra
  ibw 4 (chip 1) ends 520-660 cycles after the block's last issue (unloaded round trip 437); the request-level
  reference with doors in arrival order also misses it (-15 %), so the extra wait is on the way (links / routers under load), not at the door.
  Next: per-request landing stamps (il_probe mode 6's NIU response counter) at ibw 2-5 with and without the other
  readers, to find where a loaded request waits.
  **Round 2 (2026-12-09, exabox 267603, bh-glx-110-a09u20 chip 1 = a09u14's harvest, chip 3 = a09u08 c0's; resets at
  start, end and in the exit trap rc 0; `fp_model/ibw/` `mk_ibw2.py`, `ibw2_glx.sh`, `analysis/lat.py`, `merge.py`;
  still NOT priced):**
  - **Not the in-flight latency.** il_probe's new per-request stamps (RT 17 / 18: each request's issue and each read
    response's arrival from the NIU's response counter, one block per reader) put a request of il_q27's pcn 5 ibw 4
    layout (26 readers, 20 requests a block) at 485-489 cycles from issue to response under the full layout, 477 alone,
    477 with its row alone (chip 1 / chip 3 alike; tra pcn 2 ibw 4 472 vs 460). The latency grows only where the doors
    queue: pcn 3 ibw 5 711-716, pcn 2 ibw 5 822 / 1162 (65 readers). The stamps double the issue cost (~90 vs 42-46
    cycles a request), which lightens the stamped block's load, so they bound the path latency, not the block period.
  - **The cost is door-side and per block.** Free replays, chip 3: pcn 5 ibw 4 81.1 k cycles, ibw 5 78.3 k; pcn 3
    ibw 4 80.5 k, ibw 5 78.5 k; pcn 2 ibw 5 79.1 k (chip 1: 80.4 / 77.5, 79.0 / 75.7, 77.6 k): per reader and block
    ~350 cycles + ~84 a request at pcn 5, i.e. about 350 of the 545-cycle turnover is exposed, where this branch's
    price exposes none and the request-level FIFO reference (`des.py`) ~70. The readers drift apart in the free replay
    (landing spread 1.1 k at block 1, 14 k at block 37: unequal shares), so the slowest reader carries the turnover.
    The delivered rate per bank is 35-37 B/clk (fluid R 38.9-39.3 on these layouts).
  - **The op, untraced 10-call** (us; chip 1 / chip 3): pcn 2 ibw 5 59.18 / 59.19, pcn 5 ibw 4 59.29 / 60.22, pcn 5 ibw
    5 59.49 / 60.37, pcn 3 ibw 5 58.67 / 60.52, pcn 3 ibw 4 58.91 / 62.45. The miss reproduces on chip 3 (pcn 5 ibw 4
    +1.7 % vs pcn 2 ibw 5; priced -0.4 %).
  - **No rate law closes it.** The request-level reference with the fluid rate is -4 .. -8 % on the five il_q27
    layouts and with NTQ-1's paced door +2.6 .. +6.1 % (it is also +2 % at ibw 4 vs ibw 5 where the hardware is +4 %);
    DRM 263861's one-side-light point (door 41.4 B/clk with 13.1 of through) is half the paced loss. The door + through
    merge probe at partial load did not load the door: mode 0's readers delivered 5.6 B/clk each at 8 in flight (4
    readers 22.5 B/clk a door), so the partial-load curve is still unmeasured; next probe: 8-12 door readers at 15 in
    flight, through readers 1-8 at 1-15.
  **Round 3 (2026-12-09): the door + through law, measured; it does not close the il read; NOT priced.** Exabox 267652
  (a09u20 chips 3 / 1) and 267697 (a09u08 chip 0 = a09u08 c0's harvest, chip 10 = a09u14's); resets at start, end and
  in the exit trap rc 0. il_probe mode 0 (`mk_ibw3.py`, `analysis/merge.py`): 10 own readers of door 0 (bank 0) or door 4
  (bank 4) at 15 in flight, crossed with 1-8 through readers (door 4's responses to readers west of x 9 / door 0's to
  readers east of it) at 1-15 in flight; each side's delivered B/clk from its readers' stamps (every 15 requests).
  - **The readers' addresses matter first.** With the own readers' streams 1 MB apart (267652) a door delivers 15.2
    B/clk, 8 such through streams 15.5; with the readers interleaved page by page over one region (267697, as an il
    read's readers are at one K row) a door delivers **47.1 B/clk** alone (the price's IL_DOOR is 44.6) on both chips.
    GDDR row locality is therefore a door-rate mechanism of its own (lead below).
  - **Door vs through (267697, both chips, doors 0 and 4 alike within 0.5):** through 2.0-7.6 B/clk: door 47.0-47.2
    (no loss); through 14.7-15.7: door 42.9-44.3 (sum 58.4-59.2); through 28.7-30.6: door 30.2-31.6 (sum 60.2-60.9);
    both saturated: door 4 30.2 / through 30.2 (1 : 1), door 0 20.1 / through 40.3 (1 : 2, the shared response-VC
    class). So the door is cut only when the injection link is full: door = min(C, L - through) with the link's payload
    L 60.44 (the fluid, within 1.5 B/clk at 97 % link load), and the saturated split is per VC class. NTQ-1's paced door
    is refuted (it predicts 43.5 B/clk at 7.6 through where 47.1 is measured).
  - **It does not close the replays.** The request-level reference with these per-door rates (doors at 47.1, each
    response link shared by its banks' streams up to 60.44: doors 0 / 4 38.1-39.3 on il_q27's layouts) is -4.6 to -8.1 %
    on the five il_q27 free replays of chip 3 (267603). The remaining loss is not door-vs-through arbitration.
  - **The drift** (landing spread 1.1 k -> 14 k cycles over 37 blocks, pcn 5 ibw 4) is unequal door rates plus each
    reader restarting on its own landing: the reference reproduces it with unequal doors (15.8 k) and not with equal ones
    (3.6 k). With the measured law the inequality is too small to give the level; the per-block ~350 exposed cycles at
    ibw 4 ride on the same slow readers.
  - **Lead (not tested): GDDR row locality vs the readers' address spread.** Drifted readers read K rows blocks apart
    (il_q27 pcn 5 ibw 4: ~0.5 MB apart in a bank after 7 blocks); scattered streams cost a door up to 3x (above), and
    the kstride replay cost ibw 8 4 %. Next probe: one door, 8-16 readers, stream separation 1-1024 pages and stream
    count, delivered B/clk; then the il replays' own address spread per block.
  **The door model (round 3, accepted as measured):** a door serves 1088 B reads at 47.1 B/clk alone; with through
  responses on its injection link, door = min(47.1, 60.44 - through) B/clk; when both saturate the link splits by
  response-VC class (door 4 1 : 1, door 0 1 : 2). It does not by itself give the il read's level.
  **Round 4 (2026-12-09/10): GDDR row locality tested; it does not close the il read; NOT priced.** Exabox 267801
  (a08u02: chip 0's device open waited on a KMD lock held by another handle, health failed, no device work; resets at
  start, after the kill and in the exit trap rc 0) and 267912 (a09u08: chip 0 = a09u08 c0's harvest, chip 10 = a09u14's;
  resets at start, end and in the exit trap rc 0). `mk_ibw4.py` / `mk_ibw4b.py`, `analysis/rows.py`, `spread.py`.
  - **The sweep** (one door, bank 2 at (0, 9), il_probe mode 0, 15 in flight, 1088 B; S streams sep pages apart, each
    stream's readers sweeping it page by page; B/clk, chip 0 / chip 10 within 1-4): all 16 readers on one stream 46.8 /
    46.9 (8 readers 47.1); S 2-16 at sep 1-64 pages 45.3-47.0; dips only at particular strides: S 2 sep 128 / 256 40.4-44.0,
    S 4 sep 1024 40.5-41.2, S 8 sep 512 / 1024 42.0-43.7 / 33.1-38.9, S 16 sep 256 / 512 38.7-44.3, and 8 readers in 8
    streams at sep 1024 28.9 (267652's 10 sequential streams 1 MB apart: 15.2). Row-buffer conflicts are real but appear
    only when several far streams alias in the controller's banks.
  - **Geometry:** not derivable from the curve as a clean row size and bank count: the dips follow particular strides
    (non-monotone in S), i.e. a hashed bank mapping. The controller's address map lives in the MRISC firmware (the open
    tt-zephyr-platforms sources expose only `gddr_ovr_bg_interleave` / `gddr_ovr_reorder_en` overrides, not the map);
    tt-isa-documentation's Blackhole pages document no DRAM controller. JEDEC GDDR6 (per channel 16 banks in 4 bank
    groups, 2 KB pages) is consistent but does not fix the hash. Not a device-derived law, so not priced.
  - **It does not explain the level.** The replays' own spread per bank (pages of the blocks in flight; `spread.py`):
    tra 60-270 KB (21-136 2 KB windows in flight), il_q27 240-760 KB (56-60), il_head 5-41 MB (34-1700). Their delivered
    rate per bank is the same 35-37 B/clk in all three (il_head 267912, chips 0 / 10: pcn 18 ibw 20 34.9 / 35.7, pcn 20
    ibw 10 36.0 / 36.5, ibw 8 36.1 / 36.7, pcn 45 ibw 1 35.4 / 36.4; il_q27 35-37 (267603); tra 35-38 (267265)), so
    the loss does not scale with address spread; on the sweep spreads up to ~1 MB cost under 5 %. The ibw 4 vs 5
    exposure and the drift are not reproduced by it either (both shallow and deep il_q27 blocks sit at 56-60 windows).
  - **il_head op, untraced 10-call (us; a09u08 chip 0 / chip 10):** pcn 45 ibw 1 854.6 / 863.4, pcn 20 ibw 8 882.1 /
    867.1, pcn 20 ibw 10 884.2 / 871.0, pcn 18 ibw 20 (the price's pick) 917.0 / 890.2: the pick is 3.7 % / 2.2 % behind
    the measured best; on the read side the same 35-37 B/clk.
  - **P1c (§2.18 N3, job 233169) is superseded in part:** it ran issue-bound at 18.2 B/clk, below any row-conflict
    effect; at the door's own rate row conflicts do cost (up to 3x for far sequential streams). For the il read they are
    not the level mechanism. NTQ-2's head-of-line lockstep at the column-9 turn is not subsumed by row locality; it stays
    a candidate together with the links' sub-payload delivery under many flows (NTQ-2: binding links at 90-95 %).
  **Round 5 (2026-12-10): request size, the build-up from one door to the il read; NOT priced.** Exabox 269155
  (a09u20 chip 3 = a09u08 c0's harvest, chip 1 = a09u14's; resets at start, end and in the exit trap rc 0; AICLK 1.345
  GHz from the probe's clock cases). 268844 / 269010 / 269137 (a09u08) ran no device work: both chips' opens waited on
  KMD locks held by containers outside this job (`mistral4-stopfix`, up 9-10 h, and `tcheda-cmo-268838`, whose job
  268838 was cancelled; plus the host's tt_telemetry_server), each health failure reset at once, rc 0.
  `mk_ibw5b.py` (il_probe RT 19 bmask: a reader issues only its tiles of the masked banks), `analysis/r5.py`, `b5.py`,
  `holcol.py`.
  - **One door (bank 2, 16 readers at 15 in flight):** 1088 B packed 46.8-47.0 B/clk at request VC 0 / 1 / 2 / 3; at a
    2 KB pitch 46.6, + 64 B 46.8; 2048 B 47.4; 576 B 32.0-32.2 (a per-request floor of ~18 cycles below ~1 KB). At 1088 B
    a door is byte-bound at ~47 B/clk whatever the alignment or VC: request size is not the level. 47.0 B/clk x 1.345 GHz
    = 63.2 GB/s against IL_DOOR_GBPS 60.2 (DRM 263451, 44.6 at 1.349): that probe's own pattern, not VC or alignment
    (the il reader set on one bank here gives 44.2-46.0, below).
  - **The build-up** (free replays of the il reader sets restricted to banks; delivered B/clk per active bank over the
    replay / the per-door bound min(47.1, max-min link share at 60.44); chip 3, chip 1 within 2 %):

    | reader set | 1 bank (0 / 4) | 2 banks, one column | 4 banks = one column | both columns |
    |---|---|---|---|---|
    | il_q27 pcn 2 ibw 5 (65) | 46.0 / 45.9 (0.976) | 44.5 / 43.6 | 40.7 / 41.1 (0.87) | 36.2-37.0 (0.92-0.94 of 39.3) |
    | il_q27 pcn 5 ibw 4 (26) | 44.2 (0.94) | 44.2 / 40.1 | 42.4 / 40.1 | 35.3-35.5 (0.90-0.91 of 38.9-39.3) |
    | il_head pcn 20 ibw 8 (97) | 41.5-42.0 (0.88-0.89) | 42.4 / 40.9 | 42.4 / 41.6 | 36.2-36.8 (0.92-0.94 of 38.3-40.2) |
    | tra pcn 2 ibw 16 (32) | 40.1-41.2 | 38.5-40.2 | 38.9-41.4 | 32.1 / 38.6 |

    (tra's 14-17 k-cycle reads carry their ~1.3 k start in these rates.)
  - **Step 1, doors added inside one column:** a column's doors share one request FIFO down the column (§2.30). With
    each door accepting IL_DOOR_RD = 8 reads (NTP 266622) at 47.1 B/clk and the merged readers' bank order random, the
    FIFO's head-of-line wait gives 47.1 / 44.5 / 42.1 B/clk per door at 1 / 2 / 4 doors (`holcol.py`); measured 46.0 /
    44.5 / 40.7 (il_q27 pcn 2) and 44.2 / 44.2 / 42.4 (pcn 5). Device-derived and within 1-4 %, but not the level: with
    both columns the response links bind first (fluid 38.3-39.3 < 42.1), and it changes only layouts whose link bound
    exceeds 42.1 (tra on a09u14's harvest, 43.96). Not landed alone.
  - **Step 2, the second column:** delivery falls to 0.90-0.94 of the link-sharing bound, on all three reader sets.
    What changes there: the row-11 links then carry both columns' doors and their readers' flows (8 doors, 26-97
    readers) where the round-3 two-door probe reached the full payload (60.2-60.9 B/clk). The loss grows with the number
    of merging flows, as NTQ-2's counters (links 90-95 % busy) and its west-group head-of-line suggest; not derived here.
  - **Single-door shortfall of the il sets** (0.88-0.94 for il_head and il_q27 pcn 5, 0.976 for pcn 2): row locality
    (il_head's bank-0 pages of 8 K rows span ~2 MB, the sweep's 8-16 far streams) and closed-loop issue (26 readers);
    small next to step 2.
  - So the 35-37 B/clk level is: door 47.1 -> (column FIFO head-of-line) ~42 -> (link sharing) 38-40 -> (merging
    flows on the links, not derived) 35-37. Nothing priced this round.
  **Round 6 (2026-12-10): step 1 priced (C++ + _pyref): the door column's request FIFO head-of-line.** `il_rate`'s
  door bound is now IL_DOOR_GBPS x il_hol_frac(4): one column's four doors share one request FIFO; a door accepts
  IL_DOOR_RD = 8 reads (NTP 266622); with the merged readers' bank order random, a read whose door is full holds the
  FIFO's head. `il_hol_frac(k)` runs that FIFO on a fixed LCG sequence (20 000 requests, integer times, identical in
  C++ and _pyref): 1 / 0.945 / 0.913 / 0.900 of the door rate at 1-4 doors (measured round 5: 0.976 / 0.94 / 0.86-0.87).
  The door rate itself is 47.1 B/clk (IL_DOOR_GBPS 63.35 at 1.345 GHz, 267697 / 269155; was 60.2 from DRM 263451's own
  pattern). Step 2 (0.90-0.94 of the link bound with both columns) stays unpriced.
  - **Held-out (free replays, unchanged data):** link-bound layouts unchanged (il_q27 a09u14 median -6.1 %, a09u08 c0
    -7.1 %); the door-bound ones improve: tra pcn 2 on a09u14's harvest ibw 8 -15.2 -> -12.0 %, ibw 16 -9.1 -> -5.9 %,
    ibw 32 -9.0 -> -5.6 %; mean |e| a09u14 0.124 -> 0.109, a09u20 c0 0.118 -> 0.103.
  - **Picks (_pyref):** il_head_m32 unchanged on every die: QB2 d1-d3 pcn 122 ibw 2 (805.2; was 804.7), d0 pcn 45 ibw 1
    (812.4), a09u14 / a09u20 c0 pcn 18 ibw 20 (804.3), a09u08 c0 pcn 67 ibw 1 (811.1); tra and il_q27 as round 1.
  - **The coupled price is not monotonic in compute; the column term does not change that.** il_head pcn 70 ibw 1 on
    a09u14 chip 1's columns (a08u02 c0's harvest), compute scaled 1.0-1.4: step 1 882 / 842 / 810 / 862 / 806 / 915 /
    917 / 858 / 795 us (ntp alike: 883 ... 901 / 906 ... 795). Source (`analysis/monotl.py`, `monogrp.py`): not one
    term but two steady states of the coupled loop. In the slow one, one row group (row 3, column-0 side) runs a block
    behind: its block-k reads enter the column FIFOs 1.7 us after the other groups' block k+1 and land 8.5 us after its
    gate (others 4.6); the in0 sender's slot needs every group's block k-2 (A_of), so all groups wait for it, and both
    columns idle 5 % of steps with every waiting group gated (fast state 0.1-0.3 %): 5.8 us a block against 4.9. Which
    state the fluid reaches depends on the start transient: halving or quartering the fluid step moves the slow band
    (compute x1.27-1.31 at step x1; x1.25-1.29 at /2; x1.20-1.29 at /4) and never removes it. Every pick above is in
    one state at all steps (QB2 d1 pcn 122 ibw 2 802.6-805.2, a09u14 pcn 18 ibw 20 793.6-795.2, pcn 45 ibw 1 809-834);
    pcn 70 ibw 1 sits in the slow state at nominal compute (892-911). Whether the device has the slow state is not
    measured: its signature is one row group's landings a block behind in a replay's per-block stamps. Not priced.
  - **il_head_m32 on Galaxy (exabox 269523, bh-glx-110-a09u14 chip 0 = GEOS a09u14, missing column 2; resets at start,
    end and in the exit trap rc 0; AICLK 1.339-1.346 GHz; sustained 10-call, two passes a / b):** the price's pick (ntp
    and ibw alike) pcn 18 ibw 20 890.0 / 890.2 us (priced 805.5), pcn 20 ibw 8 866.1 / 866.2 (813.0), pcn 45 ibw 1 856.6 /
    856.7 (825.0); tt's best (screened, 1d_in0 g12x6 ibw4 pcn27) 876.4 / 876.9. The pick is 1.016 of tt: **fails the
    bar on this die**; pcn 45 ibw 1 (0.977) and pcn 20 ibw 8 (0.988) pass. The price's error grows with the reader
    count and the block depth (-9.5 / -6.1 / -3.7 %), so it ranks the three backwards. Round 4's free replays (267912)
    carry most of it in the read alone: chip 10 pcn 18 ibw 20 -11.1 %, pcn 20 ibw 8 -7.7 %, pcn 45 ibw 1 -5.7 % (chip 0
    -7.2 / -5.0 / -6.7 %): the miss is the read (step 2) first. Chip 1 (a09u14's missing-column-10 die) did not run in
    this job (the device list took the first chip of chip 0's mask).
  - **QB2 d1's pick (pcn 122 ibw 2, CMO's 1022 us vs tt 929 on p01t06) is not a read-term miss.** NTQ-2's zones put its
    block at 17.15 k cycles with 13.5 k of compute (61 subblocks 1 x 2 at 214 cycles) against the price's 9.25 k (§2.32
    CMO's pack bound at kdepth 2). With CMO off, the ntp + ibw price undercharges this config by ~4 k cycles a block
    whatever the read term does; step 1 leaves it at 805.2.
  - **Step 2 counters (269523, il_ctr on il_q27 pcn 2 ibw 5's free replay, all banks vs column 0 only):** the sampler
    took ~64 k cycles a sample (56 node blocks of single 4-byte reads), so only whole-read totals are clean (each node's
    sample-0 capture time to the read's end; `analysis/ctr6c.py`). Busy in flits (responses 18, requests 1): row 11
    east of the doors (0, 11) 0.90, (9, 11) 0.96 (VC 6 / 7 0.63 + VC 14 / 15 0.33), falling by one column's
    responses per hop; column 0 only: (0, 11) 0.69, (9, 11) 0.39 (through only). Held / blocked fractions are not
    resolvable at this sampling. What the readers' own stamps show instead (`run 2`): **the service is unequal by row**,
    steady state (8-56 k cycles) 0.50 / 0.48 / 0.43 / 0.38-0.39 blocks per k-cycle for rows 7 / 6 / 5 / 2-4 (the fluid:
    flat 0.42-0.46), so row 7 finishes at 62-65 k and rows 2-4 at 74.5-76.7 k (fluid 67.8-73.1 k); the steady total is
    2.3 % under the fluid's and the tail, where the late rows alone cannot fill the doors, is the rest of the -4.9 %. In
    il_head's replays (267912 chip 10) the inequality is also by side: readers west of x 9 run 1.4-1.7x those east of
    it at pcn 18 / 20 (fluid equal). The fluid's merge rule (equal shares at each row merge, space-limited) does not
    produce either gradient. Not priced: the arbitration that gives these shares is not derived yet.
  **Round 7 (2026-12-10): a09u14 chip 1's harvest measured; step 2's mechanism found in the router model; NOT priced.**
  Exabox 269664 (bh-glx-110-a09u20 device 22, mask 0x1fff = a09u14 chip 1's harvest, column 10 missing; resets at
  start, end and in the exit trap rc 0; AICLK 1.331-1.347 GHz; `scripts/ibw7_val.sh`, `mk_ibw7.py`, `ntq_cap7.py`;
  data `results/out_269664`).
  - **The op, sustained 10-call, ABBA (us, a / b; C++ ntp price):** tt's best (1d_in0 g12x8 ibw4 pcn21) 908.3 / 908.1;
    the tree's own pick pcn 67 ibw 1 878.8 / 881.6 (priced 812.3; 0.968-0.971 of tt: passes); pcn 70 ibw 2 (the
    _pyref pick on this harvest with picks.py's clock, both price versions; the C++ prices it 814.8, second) 932.3 /
    933.2 (1.027: fails); pcn 45 ibw 1 857.8 / 857.3 (837.6; 0.944, the best); pcn 20 ibw 8 881.0 / 881.2 (845.3;
    0.970); pcn 18 ibw 20 915.2 / 914.8 (851.0; 1.007); pcn 70 ibw 1 918.8 / 918.7 (888.7; 1.011). The C++ picks on this
    die (its own clock contour) differ from picks.py's _pyref picks; step 1 moves no il_head price here (_pyref ntp and
    ibw equal to 0.1 us), so the release candidate's pick on chip 1 is taken to be pcn 67 ibw 1 (C++ pick diff pending).
  - **The two-state signature on the device (op zones, prof_patch.py's I1_BAR per block, last of 4 profiled calls;
    the profiler slows the op to 1.27-1.31 ms):** pcn 70 ibw 2's row-3 west group lands 1.37 blocks (median; 1.3-2.0
    over the run) behind the earliest group, the others 0-0.5; pcn 70 ibw 1's 0.52 (max 1.4). The lagging group is
    the free read's slowest (below), so the "block behind" is the read's unequal service carried into the op, not a
    fluid artifact.
  - **Step 2's mechanism: a door holds an accepted read until its response has left the door.** The flit-level model
    (`analysis/ilsim3.cpp` = DRM / NTQ's ilsim2, ttsim-perf's BH router model: per-input VC buffers with credits, round
    robin per input and per output, X then Y; + a bank mask) with the ttsim door (a read slot held a fixed 184 cycles)
    gives every row and side the same rate on every replay (flat 0.40-0.50 blocks / k-cycle) and ranks il_head's reads
    wrongly. With the door's IL_DOOR_RD = 8 slots held until the response's tail leaves the door's NIU (`hold_mode 2`;
    a discrete semantic, no constant), a slowed response injection backs the requests up the column FIFOs and the
    merges' round robin shares them unequally by injection point: the model then reproduces
    - il_head's per (row, side) reader ends on both harvests (chip 1 pcn 18 ibw 20: east readers 165-995 k vs model
      150-1030 k, west 236-1199 k vs 266-1251 k; pcn 70 ibw 2: r4E 752 / r2E 951 / r3E 1083 / r4W 908 / r3W 1230 k vs
      745 / 1011 / 1095 / 937 / 1292 k; pcn 45 ibw 1 678-1202 k vs 679-1252 k);
    - the free-read ranking on all three measured harvests (267912 chip 0 and chip 10, 269664 chip 1): pcn 18 ibw 20
      slowest of the 1D set on chips 0 / 10, pcn 70 ibw 2 slowest on chip 1 (model +10.9 % over pcn 45 ibw 1, measured
      +7.6 %; the fluid has it 5.3 % FASTER: 1069 k vs 1299 k measured, -17.7 %);
    - il_q27's column-9 row shares on all three chips (0.25-0.31 rows 2-3 .. 0.62-0.66 rows 6-7) and part of column 0's (rows 3 and 5 right, rows 2 and 6-7 off by 0.06-0.12).
    It misses: il_q27 doors 4 + 5 on chip 1 (flat 0.47-0.54 measured; the model keeps 269155's 0.56 / 0.45 rows 2-3 /
    4-7), il_q27 all banks (rows 2-3 0.20-0.22 vs 0.31-0.39), and the level (il_head all banks +4.0 to +7.2 %, il_q27
    single doors +5.8 %). **Not priced:** the shares are not within the measurement error (run to run ~1 %), and the
    mechanism lives in a flit-level model (15-60 s per il_head layout), not in a planner-speed term. What a price needs:
    the fluid's door FIFO to hold a read until its response leaves (the door rate bounded by its injection link's
    share), and the column merges' round robin by injection point instead of the merge rule's equal split of space.
  - Chip 0 against the bar (269523): the model ranks pcn 18 ibw 20's read slowest there too (1251 k vs 1231 / 1236 k);
    pcn 20 ibw 8 vs pcn 45 ibw 1 (0.5 % apart in the read) is decided in the op by the coupling (857 vs 866 us).
  **Round 8 (2026-12-10): step 2 in the fluid; three reductions tried, none accepted.** In the flit model (ilsim3,
  held-slot door) pcn 70 ibw 2 loses to door starvation, not links: every DRAM channel idles 36 % of the cycles (pcn 45
  ibw 1 29 %), the row-11 doors' NIUs send 50 % (wait on the channel 17 %, lose arbitration 18-21 %); requests sit
  behind the slow row-11 doors' held slots in the shared column / row buffers. A saturated network shows no loss: it
  is the readers' block barriers with in-order head of line. (`fp_model/ibw/analysis/`)
  - **One server per door** at its link share, merge chain from its own row (`pdfluid.py`): flat shares (the per-door
    queues never fill), spans +3 .. +10 %, rows wrong.
  - **One FIFO per door column with named doors** (the head waits while its door holds 8 reads; per-door drain;
    `colfluid.py`): pcn 70 ibw 2 1072 k vs 1299 k measured (the price 1068 k), pcn 18 ibw 20 1123 k vs 1212 k, pcn 45
    ibw 1 1125 k vs 1207 k: ranking wrong, no side difference.
  - **Well-mixed router buffers** (a buffer moves as its most constrained next hop allows, round robin per output;
    `satnet.py` saturated, `netmix.py` closed loop): no loss saturated; closed loop far too pessimistic (il_q27 column
    9 +34 %, rows flat: mixing over-couples the head of line). The in-order version (`netfluid.py`) fragments and is
    minutes a case. Decision (coordinator): a request-level discrete model in the planner's refinement (round 9).
  **Round 9 (2026-12-10): the request-level read (`analysis/ilreq.cpp`, Python twin `ilreq.py`, bit-identical).**
  Requests as units on NoC0, X then Y; per router input port two VC buffers of IL_BUF (16) and the NIU queue (ttsim's
  16 + 4); an input port offers one VC a cycle (round robin), an output grants one port a cycle (round robin in RTL
  order NIU, Y, X), except the east output of a row router: equal per reader (NTP 266622's measured row merge, §2.30):
  smooth weighted round robin, X input by the readers routed through it, NIU by its own; the dateline twin (ttsim's
  DL_TT); a hop takes NOC_HOP; doors accept while they hold fewer than IL_DOOR_RD reads, each held until its response's
  tail has left the NIU; the channel streams a read in w_tb / door rate from accept + DOOR_LAT (= IL_RT - 29 NOC_HOP -
  DELIVER: a request and its response cross one x ring and one y ring); responses are (w_tb / 64 + 1)-flit packets on
  the response links (cut-through, one link one packet at a time); readers issue at IL_ISS0 / IL_ISS into the NIU queue
  (stall when full), the block lands with its last response, the next starts on that and on the coupled loop's gate
  (_simulate_il's gate_fn). No fitted constant.
  - **Op prices** (request read in the coupled loop; us, measured in brackets): Galaxy chip 0 pcn 18 ibw 20 840-845
    [890], pcn 20 ibw 8 837 [866], pcn 45 ibw 1 836-853 [857] (pcn 18 ibw 20 last, by 0.5 %); chip 1 pcn 45 ibw 1
    867-886 [857], pcn 20 ibw 8 875 [881], pcn 18 ibw 20 870-878 [915], pcn 67 ibw 1 923 [880], pcn 70 ibw 2 922 [933];
    QB2 p03t06 d1 / d2 / d3 pcn 122 ibw 2 1010 / 1042 / 995 [1059-1070, SKIPMM 1012-1043], d1 pcn 45 ibw 1 839-907
    [858-860], pcn 20 ibw 8 852 [876-878]; p01t06 d1 pcn 122 ibw 2 993 [1022], pcn 20 ibw 8 898 [907], pcn 45 ibw 1
    905-961 [909]; d0 pcn 45 ibw 1 843-848 [859], pcn 20 ibw 8 849 [872]. The fluid had pcn 122 ibw 2 at 805-866.
  - **Free replays** (request vs measured; fluid in brackets): il_head on the Galaxy harvests -4.0 .. +3.9 % (-5 ..
    -18 %); il_q27 all banks -3.4 / -4.9 %; tra -1.1 %; il_q27 column subsets -7 .. -11 %; QB2 pcn 122 ibw 2 +10 %
    (d1) / +19 % (d0) in the free replay (the op is right: the coupled loop's gating lowers the concurrency). Open.
  - **Cost:** C++ 0.4-1.0 s an il_head candidate, ~0.03 s an il_q27 one. The refinement band (every il candidate whose
    fluid price is within the fluid's worst il underprice, 12.6 % on the Galaxy ops: fluid <= best / (1 - 0.126))
    holds 796 / 802 il_head candidates on chip 1 (321 distinct reads), 758 / 785 on QB2 d1, 132 / 518 il_q27: minutes
    a shape against the 1 s target. Reported; not wired in until the scope is decided.
  **Round 10 (2026-12-10): the merge rule open; the row probe pre-registered; the exact speedups measured.**
  - **The price ranges were candidates, not states:** pcn 45 ibw 1 at sub 1x1 vs 1x3 (padded), pcn 18 ibw 20 at 1x2
    vs 1x3. The model is deterministic (launch phases from the 740-cycle skew). On the measured subblocks chip 1 prices
    pcn 45 ibw 1 1x3 886.4 [857.5] behind pcn 18 ibw 20 1x2 878.2 [915]: a wrong order (not wired).
  - **R vs W.** Round robin per output (ttsim, R) fits Galaxy (il_head free replays -3.7 .. +1 %, the west-later side
    asymmetry; picks pcn 45 ibw 1 on chips 0 and 1) and underprices QB2 pcn 122 ibw 2 (919 vs 1022 on p01t06 d1);
    equal per reader at row merges (NTP 266622, W) fits QB2 (993-1042 vs 1022-1070; pcn 45 ahead of pcn 20 on p03t06)
    and flips Galaxy's side asymmetry. Choosing per platform would be a knob: stopped.
  - **Router documentation** (NOC_Specification "VC allocation priorities"; bh noc deepdive "iSLIP Allocation", "VC
    Buffers"): crossbar arbitration is flit-level round robin, priorities only in VC allocation (tt-metal's reads: static
    VC 1, no NOC_CMD_ARB_PRIORITY, i.e. round robin); allocation is iSLIP (2-stage round robin, pointers on a winning
    grant); an input port's VC buffers share 64 entries (1 per VC + 48, a VC up to 16). Both are ilreq options (I, P):
    with one request VC per input port iSLIP equals R, and the pool binds only where responses cross a door-row turn
    (small): neither settles R vs W; QB2's pcn 122 free replay stays +9 .. +16 % under every rule.
  - **Row probe** (`scripts/mk_ibw10.py`, `ibw10_row.sh`; exabox 270147 Galaxy chip 0 / chip 1 harvests, 270148 QB2
    p03t06 d1-d3): one row of readers, each reader one tile column (one bank), 32 reads a block, 20 blocks, into one door
    (4 or 5), one door column, or all banks; rows 4 and 3; west / east / both sides. Predictions per rule (R, W, PW, I,
    IP) written before the jobs: `results/pred10/` (13:27 UTC). Discriminating: chip 1 row 4, 12 readers into door 4:
    R x 1 178 k .. x 7 119 k; W x 1 153 k .. x 7 181 k.
  - **Exact speedups:** the full state (buffers, readers, doors, channels, links, pending responses, relative to t and
    to each reader's block) never repeats for pcn 45 ibw 1 or pcn 18 ibw 20, and only in pcn 70 ibw 2's last 8 %
    (the door channel's 23.1-cycle read time does not divide the 9-cycle step); reuse by layout covers < 1 % of the
    cost. The screen (first m blocks, then the last period) is within 1 % at 32-64 of 160 blocks (pcn 45 ibw 1: 8
    blocks +17 %, 16 +6 %, 32 +1.3 %, 64 -0.1 %). C++ 0.35-0.4 s an il_head candidate full, ~0.15 s screened; with
    780-800 il_head candidates in the band (321 layouts) a cold shape is ~120-300 s, over the 5 s fallback: reported.
  - **The merge rule: R (accepted), W refuted by the row probe** (exabox 270148, qb2-120-p03t06 d1-d3; resets and the
    container removal rc 0; `results/out_270148`, `analysis/pr10_an.py` against `results/pred10/`, written before the
    job). Row 3's west readers into door 5 (their own row), x 1 -> x 6: measured 95 94 94 89 82 72 k cycles (d1), 94 94
    92 90 84 64 (d2); R predicts 89 89 89 87 75 60 (the nearest reader fastest), W the reverse (77 .. 92); 11 readers
    into door 4 or 5: R orders them, W reverses the west side. Mean |error| over d1's cases R 0.083, W 0.099; the
    pool and iSLIP options equal R there. The device's merge is R's (round robin per output: the documented crossbar
    rule), only less steep. The probe's absolute times (one bank a reader, 139 KB apart: 4-13 % fast on one door,
    ~16 % on all banks) are GDDR row locality (`results/pr10/`, passed to CMO's door term).
  - **B&B in the standalone (`analysis/ilbb.cpp`, option (c)):** `_simulate_il`'s coupled loop (C++ port) around the
    request read, simulate's output tail and estimate's period / dispatch floor; prices bit-identical to the Python
    reference (`bbcheck.py`, il_q27 a09u14 pcn 3 ibw 4 57.468 / 57.561, pcn 3 ibw 5 57.761 / 57.362, pcn 4 ibw 4 60.119
    / 60.664, pcn 5 ibw 4 58.721 / 58.423 us at 1.35 / 1.349 GHz). Abandon test (a hard bound on C_last from now:
    every door's unaccepted reads x its channel time per read after max(now, its channel's next free); every response
    link's unsent response packets x FL after max(now, its next free); then one block of compute; every group's known
    compute + its remaining blocks x the block time + the reload): no read leaves a channel faster or crosses a link
    faster, and no block computes faster, so T >= post(bound) for every state. **The F_MAX bound is not valid:** T is
    not monotone in the clock (il_q27 pcn 3 ibw 5: 57.761 us at 1.35 GHz, 57.362 at 1.349: gating), so the B&B runs
    at the solved clock (one run, bounded in its own run). il_q27 on chip 0's harvest: 518 candidates, 516 abandoned
    (12 % of the requests issued), 2.06 s on 1 thread, 0.35 s on 8, 0.26 s on 14 (unpruned 3.1 s on 14 threads); the
    argmin (pcn 3 ibw 5, 57.362) equals the unpruned run's.
  - **il_head under B&B (rule R, the solved clock; `ORDER=bound`: best-first by each candidate's whole-run capacity
    bound, which skips every candidate whose bound reaches the best without simulating it).** The link bound (unsent
    response packets x FL on the busiest response link) brings the whole-run bound to 0.93-0.97 of T (door-only: 0.83
    on chip 0's pick); without it 67 % of the requests are simulated instead of 19 %. Picks and cold times (s at 1 / 8
    / 14 threads; the planner has no thread pool: std::thread workers, an atomic best):
    | harvest | pick (T us) | 1 | 8 | 14 | simulated |
    |---|---|---|---|---|---|
    | Galaxy chip 0 (a09u14 c0) | pcn 81 ibw 1 1x3 tt (807.6) | 124 | 26 | 10-20 | 609 / 802 |
    | Galaxy chip 1 (column 10 off) | pcn 97 ibw 1 1x1 tt (819.9) | 56 | 12 | 4-10 | 375 / 802 |
    | QB2 p01t06 d1 | pcn 115 ibw 1 1x1 tt (827.0) | 7.5 | 1.8 | 1.2-1.8 | 88 / 785 |
    | QB2 p01t06 d0 | pcn 89 ibw 1 1x1 tt (823.5) | 69 | 15 | 7-12 | 391 / 785 |
    | QB2 p03t06 d0 | pcn 115 ibw 1 1x1 tt (828.0) | - | - | 1.1 | 90 / 785 |
    | QB2 p03t06 d1 | pcn 33 ibw 1 1x3 amm (816.9) | 143 | 20 | 15-29 | 761 / 785 |
    | QB2 p03t06 d2 | pcn 33 ibw 1 1x3 amm (815.7) | 126 | 19 | 14 | 749 / 785 |
    | QB2 p03t06 d3 | pcn 97 ibw 1 1x1 amm (815.2) | 123 | 26 | 14-20 | 740 / 785 |
    The cost is the count of near-tied candidates (whole-run bound below the best: 88-90 on p01t06 d1 / p03t06 d0,
    609-761 on chip 0 and p03t06 d1-d3), each simulated to ~25-30 % of its requests before its bound passes the best;
    14-thread times vary by up to 2x with the order the threads reach the best. The argmin equals the unpruned run's on
    chip 0 and chip 1. il_q27 on chip 0: 2.1 / 0.35 / 0.26 s. Over the 5 s target except QB2 p01t06 d1 and p03t06 d0:
    the planning-time trade-off is with the user.
  - **Persisted plans (not built):** extending AMM_CACHE_DIR (today the clock contours, clock.cpp cache_dir()) to il
    plans needs a key of the op shape (Mt, Kt, Nt, dtype, fidelity, I/O, w_tb, the strip segments, the call epilogue),
    the die's harvest (enabled Tensix columns, i.e. the il_readers layout and the geometry) and the clock contour's key
    (TDP and the die's contour id), plus the model version (a hash of the cost constants and the il code), so a contour
    or model change invalidates; the plan record: the chosen 1D config and its T; written atomically per key, read
    before choose().
  - **A row-change cost at the door (sensitivity for CMO's job 270197, not priced):** +5 / +8 cycles a read that
    changes the door's 2 KB row: QB2 pcn 122 ibw 2 1030 -> 1079 / 1071 us on p03t06 d1 (measured 1059-1070), 933 ->
    995 / 1132 on p01t06 d1 (1022); il_head Galaxy free replays -3.8..+2.2 % -> -1.3..+3.6 % / +4..+11 %; il_q27 all
    banks -3 / -4 % -> -1 % / +5..9 %; but tra -1 % -> +15 / +34 %, one door -2 % -> +19 / +32 %, the pr10 probe 0.066
    -> 0.149 / 0.245 mean |error|: a flat cost per row change is refuted; the picks move within ibw 1 (chip 0 pcn 85,
    chip 1 pcn 93, p01t06 d1 pcn 150, p03t06 d1 pcn 97 at +5).
  - **Device checks queued:** 270211 (Galaxy chips 0 / 1: pcn 81 ibw 1 1x3, pcn 97 ibw 1 1x1, pcn 45 ibw 1, tt, ABBA),
    270279 (QB2 p03t06 dies 0-3: each die's pick, pcn 45 ibw 1, pcn 20 ibw 8, tt, ABBA; d0's pick is p01t06 d1's pcn
    115 ibw 1, which p03t06 d0's harvest (columns 1-7, 11-13, 15, 16; p01t06 d1: 1-7, 10-14) also picks).
  - **Round 11 (2026-12-10): INT2 and the request read in the planner.** Branch `tcheda/automatmul-int2` = ntp + ibw +
    cmo (CMO's compute on: `eff_pair_cycles`, `blk_fixed_cycles`); the il read's door from the shared door model
    (`IL_DOOR_GBPS` -> `noc::CH_GBPS` / `_noc.CH_GBPS`, `il_hol_frac` -> `door_hol_frac`, `IL_DOOR_RD` -> `DOOR_RD`).
  - **270279 measured (QB2 p03t06, round 10's R picks, ABBA, us; tt = tt-metal's best):** d1 pcn 33 ibw 1 1x3 amm
    837.2 vs tt 887.2 (0.944), d2 the same 837.6 vs 888.6 (0.943); d0 pcn 115 ibw 1 1x1 tt 1398.7 vs 928.2 (1.507), d3
    pcn 97 ibw 1 1x1 amm 1157.1 vs 887.7 (1.303); pcn 45 ibw 1 857.5-911, pcn 20 ibw 8 876-906 across the dies. The two
    1x1 failures are the compute's pack bound (CMO §2.32: 1x1 kdepth-1 blocks pcn 115 12,133 cycles, pcn 97 10,216);
    on INT2 the request price gives 1459.2 / 1229.9 (+4.3 / +6.3 %) and d1's pick 825.0 (-1.5 %).
  - **INT2 picks (request read, rule R, CMO on; standalone `analysis/ilbb.cpp` on `il_req.hpp`, all candidates at 1.349
    GHz, `ORDER=bound`; Apple M4 Pro, 10 performance + 4 efficiency cores):**
    | harvest | pick (T us) | 1 thread | 8 | 14 | runs abandoned / candidates | requests simulated |
    |---|---|---|---|---|---|---|
    | Galaxy a09u14 chip 0 | pcn 81 ibw 1 1x3 tt (809.1) | 98 s | 15.0 | 10.8 | 603 / 802 | 19 % |
    | Galaxy chip 1 (c1) | pcn 93 ibw 1 1x3 tt (826.8) | 57 | 9.3 | 6.9 | 493 / 802 | 15 % |
    | QB2 p01t06 d0 | pcn 22 ibw 1 (834.3) | 179 | 27.3 | 19.5 | 619 / 785 | 32 % |
    | QB2 p01t06 d1 | pcn 108 ibw 1 1x4 tt (834.8) | 10.3 | 2.0 | 1.5 | 126 / 785 | 4 % |
    | QB2 p03t06 d0 | pcn 108 ibw 1 1x4 tt (834.6) | 10.8 | 2.0 | 1.5 | 120 / 785 | 4 % |
    | QB2 p03t06 d1 | pcn 42 ibw 1 1x2 amm (819.6) | 156 | 24.9 | 17.6 | 741 / 785 | 33 % |
    | QB2 p03t06 d2 | pcn 27 ibw 2 1x3 amm (819.3) | 162 | 24.3 | 17.7 | 742 / 785 | 33 % |
    | QB2 p03t06 d3 | pcn 34 ibw 1 1x2 tt (822.4) | 185 | 28.6 | 20.7 | 744 / 785 | 37 % |
    The rest of the candidates are skipped by their whole-run bound. The driver is still the count of near-tied
    candidates (whole-run bound below the best); CMO's compute removes the 1x1 picks and leaves more ties on the QB2 dies
    (p03t06 d1-d3 33-37 % of the requests simulated, round 10 25-30 %). Over the 5 s target except p01t06 d1 / p03t06 d0.
    **QB2 picks measured (exabox 270443, p03t06, cmp4.py sustained, ABBA, us):** d0 pcn 108 ibw 1 1x4 tt 860.4 vs tt
    928.6 (0.927; priced 834.6, -3.0 %), d1 pcn 42 ibw 1 1x2 amm 830.7 vs 887.2 (0.936; 819.6, -1.3 %), d2 pcn 27 ibw 2
    1x3 amm 850.2 vs 888.2 (0.957; 819.3, -3.6 %), d3 pcn 34 ibw 1 1x2 tt 849.6 vs 887.7 (0.957; 822.4, -3.2 %); every
    pick also beats pcn 45 ibw 1 (857.5-911.2) and pcn 20 ibw 8 (876.3-906.3) on its die. With the Galaxy picks below,
    il_head is at or under tt on every die measured (0.927-0.957).
  - **Galaxy picks measured (exabox 270543, a09u20: device 1 has chip 0's harvest (mask 0x3ffb), device 22 chip 1's
    (0x1fff); cmp4.py sustained, ABBA, us; priced = the request price at 1.349 GHz).** Chip 0's harvest: n81 (pcn 81 ibw
    1 1x3 tt, its pick) 836.0 vs tt 876.8 (0.953; priced 809.1, -3.2 %), n93 860.7 (863.1), p45 857.1 (877.9). Chip 1's
    harvest: n93 (its pick) 858.5 vs tt 908.2 (0.945; priced 826.8, -3.7 %), p45 856.3 (864.8), n81 912.6 (895.0). Both
    picks pass the bar; on chip 1's harvest p45 measures 0.3 % under the pick (priced 4.6 % over). (270211 / 270147
    measured nothing: another user's inference-server container still held the devices on a08u02 / a09u08; the job
    script now checks the device holders read-only before any reset and stops with a LOCKED marker.)
  - **Galaxy row probe (270543, the pre-registered round 10 predictions `results/pred10`, the same cases on both
    harvests):** R again, on both: one row's west readers into its own door (r3_W_d5) R 0.063 / W 0.183 mean |error|
    (chip 0's harvest), 0.080 / 0.245 (chip 1's), R's reader order 0.50 / 0.71 rank agreement, W's 0.00 / 0.14; west + east
    into one door (r3_WE_d5) R 0.103 / 0.114, W 0.175 / 0.187; over all cases R 0.080 / 0.087, W 0.103 / 0.107 (I, IP
    = R within 0.001; PW 0.103 / 0.106). As on QB2 the measured ends run 4-12 % over every rule on one door and ~15 % on
    all banks (GDDR row locality, CMO's door term).
  - **Wired into the planner** (C++ `cost1d.cpp` `il_req_refine`, `estimate_req`, `req_bound`; _pyref `_mode1d`
    `_il_req_refine`, `estimate_req`, `req_bound`; same order of operations). choose() takes the 1D il candidates (the
    il price applies: in-place interleaved, a die geometry, 1D_ILQ on) out of its fluid branch and bound (their fluid
    lower_bound is no bound on the request price) and, after the others, (1) per candidate: its fluid estimate (the
    solved clock: the single stage; T is not monotone in the clock, §4 round 10, so nothing is bounded at F_MAX) and the
    request price's whole-run bound at that clock (`req_bound`: every door's reads x its channel read time, the busiest
    response link's packets x FL, + one block; the compute chain; through the output tail, the period and the dispatch
    floor); (2) best-first by that bound, each candidate's request run (`_simulate_il`'s coupled loop around
    `il_req::Sim` instead of `il_coupled`) abandoned at a block landing once its hard bound on T (the read's last response
    from the state: every door's unaccepted reads, every link's unsent packets; every group's known compute + remaining
    blocks) passes min(best x (1 + TIE), the caller's bound), the walk stopped once a whole-run bound does. Exact: no
    candidate whose T is within the tie of the final best is abandoned or skipped, so the result is the same on any
    number of threads and in the Python's sequential walk; then the il survivors enter choose's usual tie rule (lower
    price, then `_pref`) against the fluid best of the other candidates. C++: std::thread workers (up to
    min(16, hardware_concurrency)), an atomic best; phase 1 runs on the same workers. Plans are cached as before (in
    memory, per weight); AMM_CACHE_DIR is not extended (planning time is with the user). Debug hook `1D_ILR=0` (C++ and
    _pyref): the fluid price only. One difference from the standalone table: each candidate runs at its own fluid-solved
    clock (il_head on p03t06 d0: 1.3469-1.3500 GHz), not a common 1.349, so picks within ~0.1 % of each other can differ
    from the table's.
  - **Checks done locally (no build):** the _pyref twin `_il_req.Sim` is bit-identical to `il_req.hpp` (ilbb) on
    il_head p03t06 d0 at 1.349 GHz (pcn 108 ibw 1 834.5769838398814, pcn 22 ibw 4 875.4251026753824, pcn 34 ibw 1
    883.5803812148432 us; Python 15-60 s a candidate). The _pyref refinement's pick on il_q27_m32 (p03t06 d0's harvest)
    equals the unpruned scan of all 518 il candidates at their solved clocks (pcn 5 ibw 5 1x1 amm, 58.144 us, the only
    candidate within the tie; the fluid pick was pcn 5 ibw 4 tt 56.853): 60 request runs, 7 completed; 95 s in Python
    (unpruned 12 min; the fluid choose 3.9 s). `cost1d.cpp` passes clang -fsyntax-only -Wall -Wextra -Wshadow with stub
    tt-metal headers; it is not built.
  - **Parity set (reduced: the Python request read is ~100x the C++'s), `fp_model/ibw/sb/ibw_parity.sh`:** `il` = the 7
    NTP il problems with 1D_ILR=0 (the fluid price, every choose / estimate / lower_bound call, as NTP / CMO); `ilr` =
    `il_probs_ilr.json`: choose with the refinement (its pick, every completed `estimate_req`, every `req_bound`) on
    il_q27_m32 (p01t06 d0 and d1 harvests), tra_m32 (d0) and the bf16 HiFi4 m64 problem (d1); il_head `req_bound` /
    `estimate_req` at the fluid-solved clocks for a09u14 chip 0 (pcn 81 ibw 1 1x3 tt, pcn 45 ibw 1, pcn 20 ibw 8) and
    p03t06 d1 (pcn 42 ibw 1 1x2 amm, pcn 45 ibw 1, pcn 20 ibw 8); the harness patch `patch_ilr.py` adds the records to
    cost_trace / cost_replay / cost_compare. Not run (sandbox down); the in-op planning time is measured with the build.
- **IBW-2: the launch order by column (§2.33); measured, not landed.** The kernel starts follow the physical column
  (row 3: x 10 0, 11 123, 7 158, 6 170, 13 234, 12 247, 5 310, 15 354, 14 364, 4 459, 3 465, 2 631, 1 639 cycles; rows
  4-7 +70 to +99; five dies within +-10; x 16 never measured); its source on the dispatch side is unknown. Giving each
  row group the span of its own readers (a _pyref experiment) changes picks that are not measured (tra pcn 2 ibw 8 amm
  on a09u14's harvest, il_q27_m32 pcn 4 ibw 5 on a09u08 c0, pcn 3 ibw 4 on the harvest) and returns il_q27_m128 to the
  slower pcn 2 ibw 16. To land it: those picks measured, and the order's source (go / launch-message path) found.
- **DRM-2: the m128 tt in0 chain (§2.29).** Zone data per stage on dies 0 / 1; the price's credit-landing term and the
  per-page issue (34 vs 44 cycles) disagree with it, in opposite directions.
- **TRC-4 (for MAIN): the contract's model-like number.** Add the 40-call timing to `vs_strong.py` (P = (40 u40 - 10
  u10) / 30 per side) and report the P ratio beside the 10-call one (§0.1 item 8).
- **TRC-5 (for BSM4): wire `_cost_bands.dispatch_terms_bands(pl, f)` into the BANDS plan terms** (`_bands.plan` builds
  them); it is a report term like 1D's / 2D's, not a price.
- **TRC-6: 1D's in-replay period is under-priced at M = 128 for K = 4096.** bf16_hifi2 M=128 DRAM 1D near: P 43.08
  measured vs 40.86 priced (-2.2 us); sq4k M=128 L1: 42.70 vs 41.38 (-1.3); gdn_out M=64 L1 +0.44 over (TRC A/B,
  p01t01). N16's replay share used to hide these; the span model's door / in1 timing (N14-2 family) is the next look.
- N16-2 closed by TRC: BANDS and 2D pay the same boundary, now from one mechanism (`_cost2d.replay_cyc`) for every mode;
  none is priced per call (model-like context).
- **GLX-1 (closed by GCL, §2.23): fused collectives on a Blackhole Galaxy.** Was: `all_gather_matmul` / `matmul_reduce_scatter` refuse a
  Galaxy (NotImplementedError). Needed: N = 8 (TP8) step schedules, K ring order, XRS_NPH and RS slots generalised from
  N = 4; the TP axis as a ring needs the torus mesh graph (`single_bh_galaxy_torus_{x,y}`), else a line schedule
  (bidirectional, no wrap); links per neighbour pair and the door rules of §2.17.X7 re-checked on Galaxy routers.
- **GLX-2: BANDS P2 at M = 64-128 on 120 cores under-priced 20-27 %** (l70_qkv 2048 x 1280 L1: M=64 P2 cs2 priced
  10.92 / measured P 14.86 us, tt 1d_in0 13.55; M=128 13.57 / 17.37, tt 17.33; router M=128 with WLAT_START picks P2:
  17.73 vs ks5 15.54). Same sign and mode as QB2's router M=128 P2 (TT1-4: 14.89 / 17.5, the forwarding-reader
  term). The remaining Galaxy tt wins after WLAT_START (§2.21). Owner: BANDS / PF.
- **GLX-3: QB2 contour probes may carry the transient bias found on the Galaxy** (§2.10, §2.21): unequal start state of
  the short and long runs, and on fw >= 19.8 (gain 0.015 + derivative 0.1) a slow approach to equilibria above the
  clamp. Measure one QB2 die with `settle=True` and (1.0, 2.0) s against its stored contour; land for QB2 only with
  its price A/B.
- **GLX-4: WLAT_START (first-fill door wait at u = 1) on QB2, and launch skew.** The mechanism is device-independent;
  on QB2 it would change prices of every BANDS plan whose clock solves below F_MAX. On the Galaxy A/B it made 15 of
  23 changed picks faster (geomean 0.920) and 5 slower (router M=128 +14 %: GLX-2; qsa_kv M=64 ks8 -> ks10 +5.8 %;
  tiny M=32 L1 +4 %; g_wo / g_mlp_dn M=64-128 L1 +1.5 %). tiny's ks2 decode plans now price 10 % over: every reader
  takes the worst-case (k - 1)-piece wait, but the go signal reaches cores at different times, so the launch burst is
  smaller than the worst case. Price the burst from the launch skew (dispatch go-signal multicast order).
- **GLX-5: Galaxy physical columns in the live planner.** `phys_columns(7, 12)` guesses 1-7, 10-14; the chips have one
  harvested column (13 or 14 seen), so the columns east of it are off by one (hop latencies, link routes). Read the
  harvest mask from the cluster descriptor (`harvesting: harvest_mask`, T6_X_ORDER bit order) at install, as
  `DIE_TENSIX_MASK` does offline.
- **GLX-6: 2D cost per K block at the clamp.** ff2_70b_tp8 M=512 2D [11, 8] (exabox a08u08, `glx/ibw.sh`): ibw 2 / 4 /
  8 measured 238.2 / 220.7 / 201.1 us DRAM (217.9 / 202.0 / 192.2 L1), priced 188.4 / 188.6 / 190.9 (179.3 / 179.4 /
  180.9): ~0.9 us (~700 cycles at 0.8 GHz) per extra K block is not priced, and the planner breaks the near-tie to
  ibw 2 (tt 2D 231.7 / 209.8: a tt win at ibw 2, an automatmul win at ibw 8). Related to PF4-2 (C_LOOP0, ~200-220
  cycles measured on p04t03); find the per-block term (in1 strip read latency per block not covered by the CB depth?).
- **GLX-7: wide-N prefill.** g_lmh 5120 x 31040 bf8 HiFi2 M=4096: 2D [12, 10] in 8 N chunks priced 8827 / measured
  8826 us (exact) vs tt minimal_matmul g12x10 b8x16x8 8000 us (tt +10 %, both on the clamp). Each chunk re-streams the
  activation and pays its fill / drain; minimal_matmul blocks N inside one program. M=1024 / 2048 automatmul wins
  (2281 vs 2437, 4160 vs 4312). A plan family: 2D with in-program N blocks.
- **GLX-8: not measured on a Galaxy.** A 130 W (TTOP rack 120-D) or 170 / 190 W Galaxy (the default contour falls back to
  p03t08's 125 W one there: calibrate); a model's Galaxy run (Qwen3.8-27B TP8 with automatmul in place of its matmuls);
  the reverse-order arm of 5 sets (mtp_fc, attn_70b_tp4, bf16_hifi2, g_mlp_gu, g_mlp_dn: their passes ran before the
  inline arm existed or the job ran out of time); a same-die tt re-time of the 3 points WLAT_START turns into wins.
- **GLX-9 (tests): kargs' recorded sweep takes 26-27 min on the current tree;** `c_tests.sh` gives every file a 900 s
  pytest timeout, so kargs errors there on any host. Raise its timeout (3600 s) or trim the sweep.
- **GLX-10: DRAM output writes in short-K prefill are priced too fast** (both boxes; more on the Galaxy). k512 M=1024 /
  2048 / 4096 DRAM I/O priced / measured 0.86 / 0.85 / 0.80 on the Galaxy, 0.92 / 0.91 / 0.87 on QB2 (CLK pvm, p01t01);
  the same points with L1 I/O 0.95-1.03. k512 M=4096 writes 33.5 MB in 207 us at 0.800 GHz = 202 B/clk (QB2: 214 GB/s
  at ~1 GHz, also ~205-215 B/clk), against BW_W_DRAM 236 B/clk (the regen NoC1 static-VC-1 figure, §1.4: 205-260
  measured). g_wo 768 x 5120 M=2048 DRAM 0.84 likewise. Re-measure the 2D writers' DRAM write rate (row 0 / column 0
  on NoC0, interior NoC1) and price it per writer class.

- **GLX-11: one 1D hang on a Galaxy chip (2026-11-27), not reproducible (HNG, 2026-12-01).** `test_automatmul_bf8_lofi[dram-M=128-K=2560-N=4160]`
  hung in its first launch on bh-glx-110-a08u14 chip 0 (C++ op, release, main 21a3626, job 240836), the 21st test of one
  pytest process (20 passed before it). Plan: 1D, n 65 (pcn 2) in a 12 x 6 box, near placement, K block 20 (4 blocks), amm in0
  sender at the NoC1 start corner, nslot0 3 / nslot1 2, sub 1 x 2, DRAM output written by the in0 kernels (AMM_OUT_R1).
  Ruled out offline: a C++ / Python difference (the programs and the 1D arg tables are identical; `amm_parity`
  argtab mode now covers 1D), and harvest or p300c assumptions (every kernel NoC coordinate comes from the probed
  translated map; the guessed `phys_x` only feeds the near assignment and the price, GLX-5). Same chip, job 241396:
  the HiFi2 program (differs only in math fidelity and the weight address) and the L1-activation variant passed.
  GLX's earlier Python pass on a07u02 ran K block 8 (before WLAT_START / 75 W), not this program. Bounded reproduction
  (`cpp-op/exa/repro_batch.sh`: fresh process per launch, 60 s limit, kill + `tt-smi -glx_reset`, at most 3 hangs):
  fresh processes: a08u14 chip 0 10 / 10 (job 241635), a07u14 chip 0 10 / 10 (job 241971, plan checked: 1D K block 20,
  amm corner near); one pytest process with 240836's order up to the case (21 tests, pytest-timeout 60 s): a08u14 5 / 5
  runs (job 241970), a07u14 5 / 5 (job 241971). 0 hangs, no reset. a07u08 (harvest mask 32) was not usable: device 0
  failed to open ("Query mappings failed ... No such device") before any launch (jobs 241644 / 241910).
  HNG (2026-12-01; `cpp-op/exa/hng/`: `hng_loop.py`, `hng_batch.sh` template v2 with a reset first, `cachels.sh`,
  `qb2_loop.sh`; records `data/galaxy_hang_repro.txt`): **not a race of this program; the 2026-11-27 event is not
  reproducible.** The case was captured as a 200-call trace and replayed under three duty patterns in turn (sustained on
  the 75 W clock floor, short bursts from idle that cross the throttle, single eager launches with idle gaps; an eager
  call + PCC readback every 5 s; every PCC 0.99988), on chip 0 alone and on all 32 chips of the 8 x 4 mesh from one
  process, with the fabric idle and with FABRIC_1D initialized; plus 240836's 21-test order in one pytest process with
  a fresh (cold) JIT cache per run, as the original was, and with a warm one. Plan checked in every run: 1D, pcn 2,
  K block 20, 65 cores, amm corner, near, sub 1 x 2. Hangs 0 everywhere:

  | node, job | chip 0 traced | 32-chip mesh traced (chip-launches) | in-process 21 tests cold / warm | fresh |
  |---|---|---|---|---|
  | a07u02, 247048 | 6.84 M mixed + 19.42 M sustained | 319.6 M mixed + 209.1 M fabric up | 6 / 3 | 3 |
  | a08u14 (the hung chip), 247156 | 10.25 M mixed (+3.59 M L1 input) | 319.1 M mixed + 144.1 M fabric up | 6 / 3 | 3 |
  | QB2 p04t03 (TTOP), same plan forced (AMM_1D_*: ibw 20, amm, corner, near, 1 x 2) at LoFi | 10.11 M mixed + 18.63 M sustained | - | - | - |

  1.03 x 10^9 Galaxy chip-launches of the hung program (95 % upper bound on a per-launch hang rate: 2.9 x 10^-9;
  the original was 1 in 31 runs) and 28.7 M on a p300c die. Bisection (L1 vs DRAM output, HiFi2, K block 8, writer
  VC / NoC / flush, Python op) needs a repro rate and was not run.
  Forensics of job 240836 (no device read): (1) the run did not stall in the JIT build: a08u14's node-local cache
  holds all four kernels of the case (in1 writer brisc by its hash in 240836's log, two ncrisc builds = in0s_wr / in0r_wr by their build second, mm2d_compute trisc0-2) with
  `.elf` files dated 14:26:02, the second of the last log line; so the process stopped after compile, in launch or
  in the device wait (which of the two is unknown: no host stack was taken). (2) The node's kernel log shows no AER,
  PCIe, MCE or SMC (firmware log forwarding) message from chip 0 (0000:01:00.0) between 14:22 and the reset at 14:36.
  (3) No reset preceded the tests; the previous job on a08u14 (240729, another user, 12:46-12:49) ran NIC RDMA into
  chips' DRAM bank 0 through 2 MB KMD TLB windows (freed at its end); its state could not be recreated. Every HNG job
  resets first, so an inherited state stays untested; it is the remaining candidate with a transient chip event.
  **Status: not reproducible; HNG proposes closing it.** No code change. The harness now takes host-side stacks (faulthandler in
  process; /proc wchan / kernel stacks and a gdb backtrace without arguments before the kill) so a recurrence tells host
  from device without reading the chip. `AMM_1D=0` is not advised.

- **NOC-Q1 (closed, no change).** BANDS activation sender in row 0: priced offline (live planner + `_cost_bands`, p02t03
  and p01t01, 9 points; `fp_model/noc_answers/q1_row0.py`). Row 0 on NoC1 (west = old `far`, east end) +0..+64 % (one
  group +0-3 %, two groups +1..+64 % from wrapped routes crossing the other tree); row 0 on NoC0 = the priced swap
  +22..+104 % (NoC1 weights path-capped); a dedicated idle NoC0 sender (the only K1-legal NoC0 form) is bounded below by
  its page path through the weight doors (P7 150 vs 35.4 cycles per page: d_q >= 17.9 µs vs 14.07 call). No candidate.
  W1's measured 4-48 % (start vs far) agrees. Keep `AMM_ACT_CORNER=start`.
- **BSM5-1 (narrowed): GDDR bank conflicts ruled out for qsa_qg c3.** Command-level GDDR6 model (2 x 16-bit channels, 16
  banks / 4 BG, 4 KB page, JESD250 / K4Z80325BC timing; `fp_model/noc_answers/gddr_bank.py`) over mapping and look-ahead
  families: every family that runs the measured bf16_hifi2 M=128 P1c1 (4 strips 512 KB apart, 16 KB, served evenly, full
  rate on every door, 239569) at its measured rate serves qsa c3 even at 46.9-47.3 B/clk (<= 1 % loss vs the slow doors'
  10-16 %). Families that would split qsa c3 (no hash, <= 8 KB look-ahead) would also run that c1 ~9 % slow: refuted. The
  2 KB-stagger probe would not discriminate (needs >= 8-16 KB) and is not needed. Remaining lead: service-order-dependent
  NoC terms (one response at a time per door, `DOOR_KRESP`; request FIFOs, N10); next step a `_noc.Sim` replay of one
  qsa c3 door with even vs parking-lot service.
- **NOC-Q3 (record).** Flow control and deadlock, from the ISA: VC held until the tail crosses; 8-flit buffers (X9) so a
  66-flit packet holds ~8-9 links; same-VC packets wait whole packets even on idle links, different VCs interleave;
  dimension order removes cross-axis cycles and the dateline bit (README "Virtual channels", NOC_NODE_ID bits 26 / 27)
  breaks ring cycles; flip points not documented for BH (inferred rule N10). Request / response classes keep protocol
  deadlock out of routers; BH-76 is the endpoint case. Hangs classified: K17 malformed request, BH-76 endpoint protocol
  deadlock, X9-4 suspected BH-76 class, K2 NIU self-deadlock, K3 / K5 software-owned hold / broadcast deadlock, K6 flit
  loss; M1 slowdowns drain. Animated in the Atlas "Stalls and deadlock" section.
- **GCL-1: the multicast gather is slower than store-and-forward on compute-bound shapes** (§2.23; CCL_MC=1). Same
  chips, alternating rounds: gdn_in / attn qkv 1024-4096 +10-15 %, MLP gate|up 512-4096 +6-22 %; faster only at
  gdn_out 4096 (811 vs 925 us); and the gather lands far later than its wire-rate price (gdn_out 1024 fused priced 130,
  measured 200 us). Candidates, none measured: the routers' local writes of every multicast hop arrive on all dies at
  once early in the call (the same bytes per die as store-and-forward, but concentrated while the matmul's in0 / output
  traffic uses the NoC1 doors), the fused increment's flush at every hop (`flush_write_to_noc_pipeline` per chip), and
  the router loop at the 0.800 GHz floor (most of the Ethernet tile is on AICLK).
  Profile one gdn_in 1024 call with per-RISC accounting (X4's XRD_ACCT style) on both gathers before pricing it.
- **GCL-2: the QB2 CCL suite on the GCL branch was not run on hardware.** Exabox bh_qb2 had only the excluded nodes
  free and two sbatch submissions were refused by the session's permission classifier; every TTOP QB2 was occupied; a
  TTOP job (`gcl/ttop/qb2ccl_w.sh`: 27250736 + the branch's tree, test_automatmul_ccl.py one case per process) was
  queued as `tcheda-gcl-qb2ccl`. What holds without it: the CCL parity harness on the branch's sources (22 / 22
  signatures, 384 / 384 per-die programs equal to the reference the 49 / 49 run used) and the kernels' defaults
  reduce to the old constants without XAG_GEN; the Galaxy n = 4 rings ran the QB2 schedule (non-GEN) in every axis-1
  ring case (40+ cases).
- **GCL-3: a fused reduce-scatter on a line.** A line runs the split RS (automatmul + tt-metal's RS, Linear). The fused
  line RS: block b's partial travels a forward chain from die 0 (dies 0..b-1 summed into b) and a backward chain from
  die n - 1 (dies b+1..n-1); die r computes its forward blocks r+1..n-1 descending and its backward blocks 0..r-1
  ascending, interleaved by availability, its own block last; the link r -> r + 1 carries n - 1 - r full blocks (a ring
  link (n - 1) half blocks), so the ends bind. Not built: per-die phase tables in the 2D writers and the RS workers
  (FusedRS1's XRS_NPH loop and FusedRSD's stages follow the ring's uniform step order).
- **GCL-4: FusedRSD's bank pairs at the Galaxy model shapes.** The decoupled RS needs N / n / 32 % 8 == 0: Qwen TP8
  (5120 / 8 = 640: 20 tiles) and Llama-70B FF1 over 4 (3584 / 4 = 896: 28 tiles) do not qualify. A lane rule for
  Nbt % 8 != 0 would open it; FusedRS1 at n = 8 also prices above the split (eighth-N phases).
- **GCL-5: priced vs measured on the Galaxy.** AG fused 0.84-1.06; the in-projections from S = 1024 run 16 % over their
  price (matmul-bound at the floor clock: X5-2's sustained-clock gap); the split RS ran 0.84-0.95 under before the
  Galaxy RS table (now +27 us at q_down 1024, not re-measured). The stamped AICLK of a whole CCL call averages the
  matmul's floor with the collective's low-power tail (1.0-1.35 GHz), so it is not the matmul's clock.
- **GCL-6: 2D fabric configs.** The kernels use the 1D fabric API (LowLatency packet headers, 1-hop unicasts and 1D
  multicasts), so a mesh opened under FABRIC_2D / 2D_TORUS_* (main's Qwen3-32B Galaxy tests, ttt_compat) cannot run
  them; such a model uses tt-metal's collectives around automatmul.matmul. Porting needs the 2D header
  (HybridMeshPacketHeader, routes by (mesh, chip)).
- **GCL-7: the tt-metal side of the Galaxy comparison is the models' configs, not a tuner sweep.** Per point: the Qwen
  port's AGMM (default and its tuned table), all_gather + linear / minimal_matmul (default configs), linear /
  minimal_matmul + reduce_scatter_minimal_async, the fused MMRS with the H3 FF2 Galaxy config. A §0.1-item-3 sweep of
  AGMM / MMRS grids and blocks per shape is the next step before a release claim; no burst arm, no reverse-order
  process per S (the rounds alternate per op set).
- **GCL-8: the ring needs the torus.** The tested rack (TTOP 120-D Quad9, d01u08) is torus-cabled on both axes; whether
  the exabox `bh_110a_sc16` Galaxies are is not known (their single-galaxy QSFP ports may go to other galaxies): there
  FABRIC_1D_RING falls back per topology_mapper and the op runs whatever `_ccl.topology` reports (a line runs the line
  schedules, validated here under FABRIC_1D).

- **ISR-1 (resolved by the per-program VC map, §2.25 "ISR-1 decision"; the text below is the first round's state)**
  **bank 0 / bank 4 request coupling on row 11 (BSM-3, BSM2-1).** With
  the issue loop fixed (§2.25) the bank queues are deep and g31_qkv_sl P1c1k1 runs bank 0 (door (0,11)) 3-4 us behind the
  other banks (its readers' requests pass door 4's router on VC 0). Measured fixes (kernel A/B, p03t08): VC (bank & 3) ^
  (bank >> 2) 29.40 -> 27.30 us, bank 4 alone on VC 1 27.29, 2-4 blocks in flight 27.18-27.32; each costs 0.5-6 % on
  other cases (g31_qkv_full, l8_gateup, l8_o, q27_lmh, q27_gateup). The same coupling is CMP's loss D on the heads
  (l8_lmh; BSM: VC map -4.7 % on the head), and on the Galaxy die d05u08 it turns two column-split picks into losses
  (q27_gateup c2 65.1 us vs c1 58.3 vs tt 57.6; l8_down c2 43.6 vs c1 33.8 vs tt 33.7: bank 0's row-11 readers end 11-12
  us late) that the QB2 dies run fast (q27_gateup c2 54.5 vs c1 60.5). The loss is die-dependent: g31_qkv_sl P1c1k1 with the new kernel 29.4 us on p03t08 and on Galaxy
  d05u08 chip 0, 31.9 on p04t01 (old kernel 31.8-31.9 on p03t08 / p04t03). Price `req_hol` with the request tree's shares, then choose the VC map / depth per plan.
- **ISR-2: the door's per-response floor (T_RESP_MIN 32).** Measured only at 1.35 GHz; whether it is AICLK cycles (an
  NIU) or DRAM-side ns decides its Galaxy (0.8 GHz) value. It over-prices 12 readers of 576 B (q27_qkvg c3 25.8 vs 32
  cycles). Probe: 1 bank, 4 / 6 / 8 / 12 endpoint-row and off-row readers, 576-2304 B, at 2 clocks.
- **ISR-3 (resolved round 3 with ISR-5: the c1 tail was the output writes' NoC1 convergence; l8_o c1 10.96, c2 10.83 us
  on NoC0, priced 10.98 / 10.76): short-K tail (CMP loss C).** l8_o P1c1k1 11.83 measured vs 10.60 priced, c2 11.28 vs 10.41: the model
  under-prices both, c1 by 1.2 us (q27_o c1 12.38 vs 10.79). Profile (`fp_model/isr/out/prof_p*`): the c1 output
  writes end 1.6 us after the weight stream (c2 1.0). The price now picks c2 for l8_o / ttt8_wo (wins); the c1 tail term
  is open.
- **ISR-5 (resolved round 3, §2.25 "ISR-5 decision": the output writes' NoC1 routes; written on NoC0 now and priced on
  their routes; the text below is the second round's state): the cost of decoupling a benign pair.** door_vcs costs +0.2-0.6 us on c1 / c2 plans where bank 0 / 4's
  shared VC did no harm (g31_qkv_full, l8_gateup, l8_o, q27_o, q27_inproj; §2.25). The profiler cannot see it (zones
  invert it). Hypothesis: with the pair coupled, bank 4's farthest readers finish 4-6 us early and their output writes
  leave before the last blocks, shortening the final write burst. Pricing it needs the output tail per member.
- **ISR-6 (resolved round 5, §2.25 "ISR-6 decision": link credit saturation by three standing request queues on
  the row a door's responses use; the text below is the round 3-4 state): a door row's reader chain under c3 (request-path
  round robin).** On Galaxy
  bh-glx-120-d09u02 chip 0 (130 W, fw 19.17.1.0) the planner picks c3 for q27_gateup / g31_gateup (priced within 0.2
  us of c2) and c3 measures 63.3 / 70.0 us against c2 54.6 / 66.2. L1 stamps (`fp_model/isr/out/c3_d09u02_*`,
  `c3bank.py`): every bank ends at ~54 us except bank 2 (door NoC0 (0, 9)), whose 7 door-row readers finish strictly
  in route order (the reader nearest the door along the eastward-wrapping row 42.5 us, then 44.8, 53.5, 57.2, 60.3,
  62.1, 62.0) while its 5 column readers end at 52-54; bank 6's row shows the same order (31 -> 45 us) but ends before
  its column readers. In c2 the same rows hold 5 readers and end within 1 us. Not the output writes (writes on NoC1:
  63.1 / 70.2), not a VC coupling (bank 2's request VC forced to 0..3: 62.9-67.3 us). Reading: each router on the
  request path serves its local injection and the through traffic in turn, so upstream row readers get 1/2, 1/4, ... of
  the row input; once the column input empties the starved few cannot keep the door busy. port_phases shares a door
  input equally among its readers and caps a reader only by its issue loop (~54 B/cycle at 1728 B pieces): price
  per-router shares along each input's request tree and a reader cap bound by bytes in flight / round trip.
  Round 4 (exabox Galaxies a08u02 / a07u*, 75 W; decode at 1.35 GHz; `fp_model/isr/out/c3*_exa75*`): the same on every
  Galaxy die (q27_gateup c3 63.3-66.7 us vs c2 54.6). Per-reader progress stamps (the time each eighth of a reader's blocks
  lands): bank 2's door-row readers get almost nothing for the first 24-44 us, in route order; bank 7's two off-row
  readers on the same rows likewise until ~46 us. Only some banks' readers reading DRAM (the others skip their reads):
  bank 2 alone 54.7, every bank but 2 55.0, {2, 6} 54.9, {2, 4 / 5 / 7} 54.8-54.9, {2, 6, 4 / 5 / 7} 54.8-55.6, {2, 4,
  5, 7} 55.0, {2, 4, 5, 6, 7} 65.6: bank 2 slows only when bank 6 AND at least two of banks 4 / 5 / 7 stream. Bank 6's
  door-row-9 readers' requests run east along row 9 (with bank 2's door-row requests, through bank 2's door router) and
  then south down column 9 through doors 4 / 5 / 7. Bank 6's request VC forced to 0 / 1 / 2 / 3: 81.2 / 63.7 / 67.4 /
  66.7 (bank 2's: 62.9-67.3): no VC map removes it. Reading: column 9's door backlogs back bank 6's requests up into row
  9, which bank 2's row requests share; a request-network congestion chain, not a single-VC head-of-line. The 4-reader-
  per-input request model (REQ_TREE) and REQ_HOL with door_vcs both fail to reproduce it (offline, not landed). Open.
- **ISR-7 (closed round 5, §2.25 ISR-7): the 2D output writes' door-row head-of-line on one VC (kernel: banks 4-7 on
  VC 3) and their price on the routes; the K loop was priced right (round 4's write stamp sat at the in1 receive).**
- **ISR-7a (landed round 5, §2.25 ISR-7 "ISR-7a"): the 2D output's busiest link priced at its own rate.** The link rule
  priced the busiest link's pages at the door's 45.8 cycles; a link passes one 2 KB page per 33 flit-cycles plus the
  wormhole merge bubbles upstream, 41.0 measured (WR_LINK_CYC). Open residue: the 2D / 1D clock at small M (k512 M=256)
  and the transposed small-grid K loop (tiny M=1024): §2.25 ISR-7a.
- **ISR-7c (open, proposal for the user): each die's own contour without user action.** Today the contour is chosen
  once per device in C++ `die_contour.cpp` `new_device` (first automatmul call / prepare on that device): AMM_DIE_CONTOUR,
  else the cache `~/.cache/automatmul/contour_<chip id>.json` (`clk::resolve`, checked against the firmware bundle and
  the TDP cap), else on a Galaxy chip `default_contour(tdp)` = GLX_DEFAULT (a08u02's record), else the p03t08 default.
  `calibrate_clock(device)` (Python, `_clockcal.measure_contour`) is opt-in and writes that cache; it never runs on its
  own. Its cost per chip: Galaxy procedure (1.0 / 2.0 s runs, settle) 9 core counts x 6 precisions in ~4.3 min (exabox
  257942, d16 set), both sets ~7 min (257781); QB2 procedure (0.15 / 0.3 s) ~30 points ~1 s each + one compile per
  precision. An uncalibrated Galaxy die therefore plans on a08u02's contour; the die-to-die spread below the floor
  (a09u08 bf8 HiFi2 55 cores 0.949 vs 0.864 GHz) moves picks: q27_o_p512 (96-core pick on the floor vs b87056f's 80-core
  plan at 0.97 GHz on a09u08, 1.029) and k512 M=256 (1D vs 2D; with a09u08's own contour the planner picks the 2D plan,
  priced 18.45 us, measured 18.46). Proposal: on a device's first automatmul use with no cache entry, measure only the
  points that differ between dies and that the planner reads: the precision of that call, at the core counts between
  the cap and the floor (Galaxy 75 W: 16 / 32 / 55 / 66; the points from 77 cores up sit on the 0.800 floor on every
  die measured), with short runs (QB2 0.15 / 0.3 s, W8b: within 0.3 % median of 1 / 2 s; whether the Galaxy limiter
  settles that fast is to be measured, else 1 / 2 s: ~12 s); ~4 x 0.5 s + one compile per precision per chip, cached by chip id + firmware + TDP cap; on a mesh all chips at once (the slowest sets the mesh
  contour). It must run outside trace capture (prepare_weight or the first eager call), and an env switch turns it off.
  Same-die check on the GLX_DEFAULT die (exabox 258194, a08u02): q27_o_p512 the 96-core pick 52.73 us at 0.801 GHz vs
  the 80-core plan 54.93-55.37 at 0.88-0.90 (the pick is right on the die it is priced on); CMP there q27_o_p512 52.41
  vs b87056f 55.39 (0.946), l70_wo_p1k 49.94 vs tt 53.11 (0.940, default fp32 Dst) / b87056f 50.58 (0.987),
  l8_qkv_p1k 71.15 vs 71.02 (1.002).
- **ISR-7e (open, rounds 6-7): the grid rows' drift in the 2D K loop.** In situ the column-0 in0 senders of a 10-row
  grid read at different rates per row: l70_ff2_p4k in place (a09u08, 182 pages per block) physical row 11 6.3 k
  cycles per block (a partial row: 154 pages), rows 2-4 10.5 k, rows 5-10 14.5-16 k; l70_ff1_p2k (a07u08) rows 2-4
  5.7-9.0 k vs 5-10 9.8-11.3 k; gdn_out M=2048 (a08u02) 8.0-8.3 k vs 10.1-10.3 k; 8-row grids equal within 3 %. The
  model has one timeline (the slowest row's), so a link-bound output phase is priced later than the hardware, whose
  early rows write during the late rows' K loop (ff2's bf16-Dst saving hidden: §2.25 ISR-7d). Round 7 probe (exabox
  258371, a08u02, `isr7/lab/rowdrift.py` on fp/dm_lab's dm_read.cpp; 10 column-0 NoC1 readers with ff2's 182-page
  blocks, all reading at once): every row reads at 104-114 cycles per page, alone (in0_full) and with each added
  traffic of the K loop: the in1 strip readers prepared or in place, on logical row 0 (a NoC0 DRAM-endpoint row) or
  moved to row 5 (none), and the in1 column multicasts. None reproduces the in-situ 1.4-1.5x split between rows 2-4
  and 5-10. Two static effects are real: physical row 11 reads at 90 cycles per page (-18 %) with a full block (not
  only from its partial block), and the partial last row reads fewer pages. The 2-4 / 5-10 split is therefore not a
  door-share rule of the traffic mix; it appears only with the K loop's timing (the rows' reads in situ overlap
  partially, by the slot coupling with compute and the in1 multicast), and it is not explained from first principles
  yet. Not priced. In-situ read windows (exabox 258373, a08u02, 0.807 GHz; l70_ff2_p4k in place, the device's plan;
  per row and block: slot wait, read start, read end, receivers ready, push; `isr7/out/rw1/`): every row's reads start
  only when its CB slot frees (slot waits 12-21 k cycles a block: the K loop is compute / in1 paced, 35.2 k cycles a
  block), so each row's start is set by its own previous block. Steady blocks: physical row 11 reads first and alone
  (154 pages in 6.3 k, 41 cycles per page, 50 B/clk), rows 2-4 start ~6 k later (182 pages in 11.5-12.0 k, 63-66 per
  page, 31-32 B/clk; time-weighted 4.8-5.3 rows reading during their window), rows 5-10 ~5 k after those (14.5-16.4 k,
  80-89 per page, 23-26 B/clk; 5.7-6.5 rows reading). Hypothesis tested (each reading row gets the column cap / the
  rows reading at that moment, from the stamped start times): with a constant cap (180 B/clk, per-reader 52-64) the
  predicted read times are 20-45 % short; with the measured aggregate-vs-readers curve (50 / 111 / 164 / 180 B/clk at
  1 / 4 / 8 / 10 readers) rows 5-10 come within +1..+17 % but rows 2-4 are predicted 23-35 % slower than measured:
  while both groups read, rows 2-4 get ~32 B/clk and rows 5-10 ~24. The shares are unequal by row, not by count, and
  the routes do not explain it (every column-0 reader's NoC1 responses cross the same column-0 / column-9 links; sums
  of hops 132-148 and the largest link sharing 20-24 flows for every row, `isr7` route table in the round-7 report).
  Physical row 11's lab advantage (90 vs 105-112 cycles per page, all rows reading) is not explained by its routes
  either. Bank phase probe (exabox 258379, a08u02, same plan, both orders; kernel mod in isr7_probe.py: the in0 sender
  walks its block's k from a per-row offset, same pages and CB contents): lockstep 410.82 / 410.72 us, row-staggered
  (offset = NoC0 y % 8) 409.36 / 409.55, hashed phase 409.47 / 409.20 (-0.3 %); the block's column aggregate 118-119
  -> 124-128 B/clk (hashed 114-126), but the row-dependent shares remain (cycles per page, rows 2 .. 11: lockstep 60-69
  / 79-96 / 41, staggered 78-91 / 91-106 / 57-60): row 11 first, rows 2-4 next, rows 5-10 last, as before. So the
  lockstep bank walk is not the mechanism. ISR-7e stays open (coordinator's call: a 0.5 % pick inside the band); the
  staggered walk is not landed (no first-principles account of its 0.3 %).
- **ISR-7b: the reload's own price.** In situ the fp32 reload costs 5.2 k / 13.7 k / 13.4 k cycles at 24 / 70 / 78
  tiles vs RELOAD_PTS' 3.2 k / 10.4 k / 11.6 k (lab points, MEAS_cp s4; above 32 tiles extrapolated), and the regular
  blocks are 3-4 % over; the bf16 reload is priced as fp32 - 113 per tile, so both formats carry the same absolute
  error.
- **ISR-8 (open, round 5): the credit window's queue dynamics.** The ISR-6 price takes the standing request slots as
  full while they stand; the cycle model (`fp_model/isr6/rqsim/rqsim2.cpp`, ttsim's rules, within -4..+4 us of 30
  measured points) shows the throttling links' slots at ~0.6 of that on average and the link in low-throughput mode 20-30 %
  of the time: q27_gateup c3 is over-priced by ~8 us, g31_gateup c3 under-priced by ~3 us, QB2 c3 layouts (static fill
  at NOC_LOW: one flit per credit loop) by more. A closed form for the time-averaged occupancy (or the cycle model in the
  planner, C++ and pyref alike) would make the price exact and allow a per-plan request depth (measured to remove the
  loss).
- **ISR-9 (post-release pricing item, round 5; found by the ISR-6 grid probe, not from ISR-6): the 75 W clock of BANDS
  streams on prepared strip weights.** bf16 HiFi4 K 3072 N 3072 M 64, Galaxy (stamped AICLK, jobs 257830 / 258068): c1
  41.52 us at 1.188 GHz, priced 47.14 at 1.056; c2 42.26 at 1.177, priced 45.00 at 0.984. The cycle model is right at the
  measured clock (simulate at 1.188 / 1.177: 43.7 / 42.6 us): the miss is the clock. The busy-cycle activity (busy_cyc +
  DRAM_CYC_PER_B x DRAM bytes + NOC_CYC_PER_B x NoC bytes) on the 75 W contour (GLX_DEFAULT, a compute-saturated probe)
  gives 0.95 / 0.91 GHz at the measured activity; the measured clocks map back to 14-37 % less activity than priced
  (bf8 LoFi M 64 +14 %, bf16 HiFi2 M 64 +37 %, HiFi4 M 64 +23 %; M 32 HiFi4 runs 1.346, priced 1.231; M 128 c1 1.152,
  priced 1.113), and no single coefficient fits (the DRAM term would fit HiFi2 / HiFi4 and not LoFi). Not priced (no
  fitted factor). Release impact checked (coordinator): nothing loses to tt on these shapes (tt best same I/O, DRAM,
  pass a over ttnn's default and the interleaved families, job 258116: M 32 / 64 / 128 47.98 / 52.83 / 66.43 us vs amm
  in place 39.92 / 41.97 / 57.42, 0.83 / 0.79 / 0.86; the DRAM-I/O 1D pick of the probe, 44.50, 0.84), and the 75 W
  Galaxy CMP set shows no clock mis-pick (every decode pick priced within -4 / +4 % of its measured time at a measured
  1.35 GHz, except kv512_bf4 (ISR-4) and l70_qkv (priced 15 % high, still the pick)).
  - Measurement plan (needs the user's OK: it forces AICLK): the BANDS kernels' power per busy cycle and per DRAM byte at
    75 W, by the forced-clock true-power method (tt_umd arc_msg 0x33 holds AICLK; telemetry power at 2-3 forced clocks
    gives the dynamic power per GHz), on a Galaxy 75 W chip: the shapes above (bf16 HiFi4 / HiFi2, bf8 LoFi; K 3072 N 3072;
    M 32 / 64 / 128; c1 / c2 / c3; DRAM and L1 I/O), plus the probe kernel itself at the same clocks for the ratio. The
    price then takes per-kernel power coefficients (FPU busy cycles by fidelity, DRAM bytes, NoC bytes) instead of the
    probe's.
  - The same probe (`fp_model/isr6/exa/258068/isr6_grid_g3.jsonl`) also shows ISR-6's c3 price high on prepared strips
    (c3 measured 47.44 / 42.62 / 25.86 / 43.32 for bf16 HiFi4 M 64 / M 32, bf8 LoFi M 64, bf16 HiFi2 M 64; the model at
    the measured clock 51.85 / 49.25 / 36.47 / 50.09): ISR-8; no pick depends on it.
- **ISR-10 (open, round 5, found by the ISR-9 check; from the ISR branch's BANDS pricing, not ISR-6): prepared strips,
  bf16 HiFi4 K 3072 N 3072 M 32, DRAM I/O: the pick is c2 where c1 is faster; and M 128 c3 runs ~1 % slower than
  b87056f.** Interleaved ABBA, b87056f vs this tree, same die (a08u02, job 258128, 8 pairs, fresh process each, P):
  M 32 prepared strips c2 40.36 vs b87056f c1 39.82, +1.37 % (95 % CI +1.35 / +1.40 %); M 32 in place 0.973; M 64 in place
  / strips 0.979 / 0.975; M 128 c3 (both trees) in place +0.80 % (CI +0.53 / +1.07), strips +1.07 % (CI +0.86 / +1.28) at
  0.870 vs 0.826 GHz stamped (this tree ~6 % more cycles; mechanism open). Per-core L1 stamps of M 32 strips (job
  258139, `fp_model/isr6/exa/258139`): c1 39.92 / c2 40.54 us; the weight streams end 38.0-38.6 (c1) and 38.3-39.1 us
  (c2): c2's 768 requests of 2-4 KB per bank (c1: 144 of 16 KB) end ~0.4 us later (~0.9 cycles per request beyond
  REQ_A_RD's 0.5); the tail from the last weight block to the last output write is ~1.1 us in both, where the model has
  c1 1.35 / c2 0.97 (c1's output tail over-priced, c2's under). Priced (at the measured 1.346 GHz) c1 40.09 / c2 39.72 vs
  measured 39.92 / 40.54. Both terms need their mechanism (per-request channel cost by request size in situ; the
  output-write tail by writer count) before a price change; not changed this round.
  - Kernel bisection (coordinator; Galaxy a08u02, jobs 258157 / 258164, 4 interleaved passes, fresh process each, forced
    plans, P us @ GHz; b87 = the b87056f tree, door = this tree, bank3 = this tree with the request VC = bank & 3 as
    b87056f, nofast = this tree without the fast row loop). M128 c3 in place: b87 62.09 @ 0.836, bank3 62.20 @ 0.842,
    door 62.49 @ 0.880, nofast 63.04 @ 0.911; M128 c3 strips: 62.21 / 62.35 / 62.73 / 63.11. The cost is the per-program
    VC map (door_vcs): +0.6 / +0.8 % against b87056f, +0.2 % with bank & 3 (inside the passes' spread); fast_rows is not it
    (removing it costs more, also on strips where it is never taken: code layout). The same map is worth 4 % elsewhere
    (M32 in place c1: door 39.59 vs bank3 41.31 vs b87 41.09), so it stays; choosing the map per plan needs its cost on
    plans like this one priced (mechanism not found: the 75 W limiter runs the door_vcs program 5 % faster in AICLK and
    still 0.6 % slower in time). M32 strips: c1 b87 / bank3 / door 39.87 / 39.89 / 39.90, c2 40.95 / 40.78 / 40.57: the
    kernels are equal (c1) or faster (c2); the loss is the pick (b87056f's planner c1 39.87, this tree's c2 40.56,
    +1.7 %), i.e. the c2 / c1 price. In-situ request-size probe (M32 c1 strips, generic loop, pieces capped, P): 16 / 8 / 4
    / 2 KB 39.89 / 39.92 / 40.13 / 43.05 us (0.3 / 0.8 cycles per added request at 8 / 4 KB; 2 KB is issue-bound at the
    generic loop's 238 cycles per piece, priced). The c2 / c1 decomposition from the stamps: weight stream +0.45 us (624
    more requests per bank at ~0.7 cycles each beyond REQ_A_RD), last-block-to-last-write tail c1 1.05 / c2 0.88 us
    (priced 1.35 / 0.97), launch / period gap c1 ~0.34 / c2 ~0.68 us (110 vs 120 cores; fixed_us has no core term). Not
    priced this round.
  - Repricing round (coordinator), own-clock analysis of the M32 strips stamps (the die's per-tile wall clocks differ by up
    to ~600 cycles, so spans are taken in each core's own clock, BSM's rule): c1 / c2 slowest own span 39.06-39.13 /
    39.48 us (+0.38), weight stream own span 37.99-38.11 / 38.59 (+0.54), tail (act-kernel end after its own stream end)
    1.12-1.14 / 0.92-1.00 (priced 1.35 / 0.97). The earlier "launch gap 0.34 / 0.68 us" was a cross-core clock artefact:
    no core-count term. The dispatcher mechanism agrees: the go signal is one multicast and each worker's completion is
    one atomic increment at the dispatcher (ATOM_TGT 10.3 cycles each), +10 cores = ~100 cycles (0.08 us), and BSM measured
    the launch gap 0.67-0.68 us flat over 20-110 cores (T_LAUNCH_CYC). Per-request cost: ttsim's per-access ceil of
    16 x bytes / 759 AICLK cycles predicts the request-size probe (4 KB vs 16 KB pieces +0.21 us vs +0.24 measured) and
    0.36 of c2's +0.54 us, but it cannot be the mechanism: every tile-multiple request is a whole number of 64 B channel
    beats in the DRAM's own clock, and in-situ 1088 B rows lose ~0.9 cycles per request (44.7-45.5 of 46.9 B / clk)
    where the ceil gives 0.06. The response header (one flit per response through the door's single response stream)
    would add 1 cycle per response: fits c2 (+0.46 us) but over-predicts the probe (+0.53 vs +0.24). Neither is landed.
    Needs: per-request cost vs request size x readers per bank x issue loop, stamped in own clocks (one bank's readers
    alone), and the c1 tail per writer, before a price change.
  - Campaign (coordinator option b; Galaxy a08u20, job 258167, `fp_model/isr6/exa/258167`, `fp_model/isr6/camp.py`): one
    bank's readers alone (bank 2; every other reader skips its reads), the bank's slowest reader span in its own clock,
    2 passes, M32 bf16 HiFi4 (2.36 MB per bank; at the channel rate 37.27 us). Request size, 4 readers, generic loop
    (prepared strips c1, pieces capped): 16 / 8 / 4 KB 38.39 / 38.38 / 38.42 us (144 / 288 / 576 requests: no per-request
    cost beyond the channel within 0.05 us; 2 KB 41.38 is the generic loop's issue bound, priced). Readers per bank, fast
    row loop: prepared strips c1 / c2 / c3 (4 / 8 / 12 readers) 38.39 / 38.57 / 38.47; in place (6 KB / 2-4 KB / 2 KB rows)
    37.82 / 38.29 / 38.71. So a bank on its own loses at most 0.2-0.9 us with 8-12 readers and nothing to request size;
    the full program's c2 - c1 stream difference (+0.54 us, all banks reading) is an inter-bank effect on the request /
    response network, the ISR-6 / ISR-8 family (the cycle model with ttsim's rules has c2 +1.3 us over c1, all of it
    after the channels finish: responses still in flight), not a per-request channel cost. Nothing to land from it
    without the queue dynamics (ISR-8); recorded, stopped (coordinator).
- **ISR-4: the swap variant with small strided pieces.** kv512_bf4 k2 swap (weights on NoC1) measures 10.89 vs 9.05
  unswapped and the model priced it 8.14 with REQ_A_RD on NoC1; NoC1 reads keep REQ_A_CYC 5 (no NoC1 measurement).
- **INT-1 (2026-12-07, branch tcheda/automatmul-int): ISR-7 (d3539d952cd) and NAT-4 (b9ca2ce31a3) merged on the
  release head (4d2676ab860, ISR-6 included); decisions.** Every conflict keeps both mechanisms (merge commits list them).
  Decisions the merge had to make, where neither branch had both features:
  - A fused bias (NAT) with a caller's bf16 Dst (ISR-7): the 2D / 1D bias scratch CB (CB_BTMP) follows the Dst format
    like the partials CB (bf16 tiles with a bf16 Dst; the pass packs Dst into it and unpacks it again by the CB's
    format), and BANDS' cb_part (sized for spill or bias) follows it too. Not run on hardware.
  - The batched mode (NAT round 3, C++ only) keeps its fp32 Dst (its builder and plan_batched are unchanged): a caller's
    bf16 Dst on a batched weight is served with fp32 accumulation, priced as such.
  - ISR-7's 2D output keys (out_px / out_perm / dst16) are set on every 2D plan, NAT's native 2D route on sharded
    tensors included (C++ Planner::plan2d_kw; _pyref AutoMatmulWeight.out_kw() for plan2d and plan2d_sharded): that
    route's DRAM output is written by the same 2D writers on two VCs (AMM_OUT_WVC). Without it in _pyref the call
    parity was RED on l1s shared_fused M 128 (9.263 vs 9.244 us).
  - fp32_dest_acc_en is honoured (ISR-7) in the thin matmul with NAT's ttnn.matmul signature; the "fp32 accumulation
    always" statements (README, SUPPORT_MATRIX cells, §2.22) are updated.
  Pick diff (device-free, `fp_model/int/`: `pickdiff3.py`, `attribute.py`, the ablations of `sb/int_ablate.sh`): every
  signature priced on isr7 and on nat4 alone (the 1434 parity signatures, the 169 CMP / A-B signatures of
  `cmpsigs.py`, NAT-4's 70 C++-only cells through `natcells/`), QB2 and Galaxy grids. Every pick that moved is
  explained by a mechanism of the other branch: vs nat4, int with ISR-6's credit window and ISR-7's 2D output routes
  switched off gives nat4's picks and prices on every signature (moves: ISR-7 2D output routes, ISR-6 c3 -> c2 / c1
  on bf16 HiFi4 K3072 N3072 M64 and the gate-up decode cases, as ISR-6 / ISR-7 reported); vs isr7, int with ISR-6
  switched off gives isr7's picks except NAT's L1S route rule (native 2D against GATHER, the conversion route only
  where no 2D plan fits: qsa_kv / shared_fused M 128 native 2D; on the Galaxy grid the M 128 sharded calls that
  converted to a 1D plan now gather: six signatures). NAT-4's C++ cells: the moves (QB2 5, Galaxy 10, all 2D at M >= 1024) vanish
  with AMM_2D_OUT_LINKS=0. No unexplained move.

## 5. Contradictions between sources (latest state)

| # | Topic | Conflict | Latest / resolution |
|---|---|---|---|
| C1 | 1D default | R line 491, 548 and M1 docstring line 33 said off by default | **ON**: code `AMM_1D` default "1" (M1 line 91), "Default ON since 2026-11-18". R, M1 and B docstrings fixed 2026-11-24 (D1) |
| C2 | Switch defaults in R (W1/W4 sections) | R line 580, 589, 597, 606 say `AMM_ACT_CORNER`, `AMM_ROWS_CORNER` default far, `AMM_2D_FASTBLK` default 0; B line 136-138 and RW comments say "far (default until measured)" | Code: ACT_CORNER **start**, ROWS_CORNER **start**, FASTBLK **1** (B line 145, RW line 219, M2 line 567, C2 line 161); R18 ships them. R and the B / RW comments fixed 2026-11-24 (D1) |
| C3 | FASTBLK in the ledger | LG reducible #8 "default off in the release" | That refers to rc2 / R17 data; R18 and the code have it on |
| C4 | Pull-relay | R18 and GP list it as shipped | Removed (NRN 1, 7; L line 435) |
| C5 | Cause of 27B 42 vs 15 us | R line 182, 617: the 1x4 mesh | Die geometry: die 2's 90-core, 12-group pull-relay plan; mesh +0.1 us (RB s14, W6). The 12 relays run as a lockstep convoy over the same L1 banks: staggering their start gives 41.4 → 25.5 us (§3, P2 2026-11-24) |
| C6 | Kernel NoC labels | wstream.cpp "(NCRISC, NOC0)", astream_out / l1s_astream "(BRISC, NOC1)" | Host code assigns NoCs per plan (B noc_pair, RW ROWS_N1, L noc_pair); headers are informal |
| C7 | Multicast across the DRAM column | CAT NOC-16 and K/astream_out.cpp line 8-9, K/wdist.cpp line 6-7, RW `_grid_rects` say it must not cross; RB s8 split W/E for that reason | **Legal** (DM s7: 0 mismatches; B line 1090; onerect is the default). astream_out.cpp, wdist.cpp, RW `_grid_rects` and B comments fixed 2026-11-24 (D1). ROWS / wdist keep 2 rectangles by pricing: wdist is read-bound, and a crossing rectangle costs +5..+11 % per block (§2.6, K1) |
| C8 | Ring sender per-page issue | DM s10.16 65-73; s17.2 35-37; W9H open 1 "differs by build" | 34.2 DRAM / 32.0 L1 + 34 per row-block (DM s18.1, W10) |
| C9 | Credit round trip | 1172 + 4.56 n (s10.10); 1380 + 11 n (s17.2); 850 + 10.3 N (s17.5) | 507 + 9.8 nrecv from data-left; 850 includes the go-word's reservation (DM s18.2) |
| C10 | Dispatch per core / per range | B line 970-972 and K/compute.cpp "~1.25 us per core range, extra cores ~free (1.03 → 1.08 us)" (DSP-2/3, B5) | DM s6: ranges and runtime args free; floor 1.56 + 0.0342 × cores us (3 kernels); extra kernels or groups 1.4-2.1 us. The bounding-box decision still holds on its own measurement (9.6 vs 7.8 us) but its stated mechanism is stale. Unresolved: traced vs untraced |
| C11 | "No fitted factors" | R line 122; CB docstring | T_START 0.2 us back-solved from the decode intercept (CB line 252-253); MC_RECV_SLOW 1.2, MC_CONFLICT_K 1.04, MC_RR_SPLIT_K 1.17, MC_RESP_Q / PG remain. Listed in DESIGN_GAPS |
| C12 | First K block | LG #1 fix "smaller first K block" | Priced at −8 / −17 us only (CR "Not worth doing" 7). Pursue the output-tail overlap instead |
| C13 | Unpack rate | CAT CMP-4 / CMP-7 64 B/c | 128 B/c bf16 / bf8 (CP s7, DM s10.7) |
| C14 | DRAM request size | CAT DRM-5: 4 KB = 0.75 of 16 KB; K/wstream.cpp line 94-98 "< 16 KB loses 10-25 %"; CMP §4 A: in-place 1-2 KB rows 37 GB/s | DM s10.6: 4 KB = 1.0, 2 KB 0.99, 1 KB 0.93. The wstream comment rests on the older data; 16 KB pieces remain harmless. ISR: CMP's curve was wstream's ~238-cycle issue per row request, not the request size; division-free, 1-2 KB rows run at 0.95-0.97 of the channel (§2.24) |
| C15 | Read queue | CP s6 "stalls once the request queue is full"; release Q_RD 16 | No reader queue below ~48; stalls are path saturation (DM s10A). NIU has per-trid counters, 255 ids (W8) |
| C16 | Write cap | 236 (DM s1) vs 260 (LG floor) | DM s13: 205-260 B/clk whatever the NoC, DRAM-side ~30 B/clk per channel. WR1's −25 % is the read/write NoC0 arbitration (§1.3), not a cap change |
| C17 | in0 landing slowdown | 22 / page (W4d, W7) → MC_RESP_Q 32 + 52 (W7b) | W8: no threshold, ~30 / page; W11: per-bank queue (G1). Code keeps 32 / 52 pending G1 |
| C18 | k16k split clock | W7b −4.2 % clock | Artifact; real −0.85 % clock, −0.7 % span (W8) |
| C19 | Trace profiling | W7b / W7c: traced runs not profiled | They are; CSV written at close_device, needs TT_METAL_PROFILER_PROGRAM_SUPPORT_COUNT=2600 (W8) |
| C20 | Bank-major K order | R line 42-44 "small weights' K rows are permuted" | Opt-in; default "natural" (I line 61; B line 229-232) |
| C21 | Tiny tiles | R line 28 "M ≤ 32" | Planner picks 8/16 only at M ≤ 16; 8/16-row input is accepted up to M = 32 (B line 474-476, 816) |
| C22 | K-split exchange "NM" | B line 67-68, R line 166 | Measured (DM s9C; CB XCH_* [M]); only C_COPY_ACC is NM. B comment and R line 166 fixed 2026-11-24 (D1) |
| C23 | Multicast linking in astream_out | RB s1 "unlinked" | Linked (RB s11; code) |
| C24 | Throttle step | R17: 83.07 us multiples | Per die: 83.07 / 49.82 / 41.5 us (p03t06), 83.07 / 50.04 / 41.69 (p02t05) (LG Headline) |
| C25 | Fused activation cost | R17 / R18: ~1700 / 2800 cycles per tile | Form H per SFPU row (§2.9; NRN 4) |
| C26 | Ledger headline | R18 quotes an earlier build | LG (11-18 11:00, includes rc3h) |
| C27 | Model accuracy | R line 152: BANDS median 0.996, \|err\| 2.6 % (11-13) | Later sets: M=128 median 1.155 (RB s11); BANDS rms log 0.0858 (W10). The README headline predates W3-W10 |
| C28 | Model files | CB docstring "port of model_bands.py v2" | model_bands.py not mirrored with W10 (W10H); the branch's CB is authoritative |
| C29 | Linked multicast rule | BRIEF_MEASURE: no linked multicast in DRAM → multicast pipelines | BV2: linked allowed; never read inside an open run; always close it |
| C30 | Grid size in EXP | EXP models a 120-core part (14 columns) | QB2 dies are 11x10 = 110 (§1.9); EXP's per-half arithmetic does not map 1:1 |
| C31 | L1 budget | B L1_BUDGET5 900 KB | 1400 KB since K1, the extra room for the activation ring only (§2.3 Rings) |
| C32 | AMM_2D_IN0_EAST status | CR ranked it #2 ("high"); LG "measured mixed" | Off: wide-N losses (R line 594-596) |
| C33 | AGMM SwiGLU | AG §6.3 "not implemented" | Implemented (HW is_pair, amm_act.h AMM_SWIGLU) |
| C34 | `_l1s` docstring | "2D where the planner prefers 2D (narrow N from M = 128, M > 256)" | Code compares GATHER vs plan + conversion for any M > 32 |
| C35 | 1D stale reference | M1 enabled() cites CH1D_GBPS | Replaced by CH_SHARED_BCLK / CH_UNSHARED_BCLK (docstring fixed 2026-11-24, D1) |
| C36 | Kernel comment PFCAP | K/mm2d_in0_sender.cpp line 51 "n = 0, the default" | Host default 32 (M2 line 46); kernel comment fixed 2026-11-24 (D1) |
| C37 | reload beyond 32 tiles | C2 148 / tile [A] | CP s12 measured 168 / tile at 48 tiles; code not updated |
| C38 | Lowest clock | `_clockcal` / `_cost2d` clock solve extrapolated the TDP contour below 0.80 GHz | **Resolved (CLK):** `C["F_MIN"]` = 0.800 clamps `clock()` and `solve_clock`; probe points within 2 % of it are censored (`_cost2d.censor`); DUTY_K's top points re-measured above the clamp (§1.8, §2.10; the clamped one was right, the others measured but not landed, §4 CLK-5). Floor clamped in `ledger/joint_bound_1126.py` (its k(1) 1.29 at bf8 LoFi vs 1.175 measured, §4 CLK-1) |
| C39 | TDC limit | CAT CLK-8 / §1.8: "500 A max" | 320 A fast, 400 A filtered (table 500, clamped); TDP input is vcore power, board input a separate 550 W limit, which settles CAT CLK-14 (SRC_AUDIT row 58, 67) |
| C40 | MC_XCRED mechanism | §2.18 N7: credit atomics share "the class a path-reserved linked run holds" | ISA: a linked run reserves only its own VC numbers (broadcast class 0b10); tt-metal's credit atomics are unicast VC 1 (class 0b00). The measured wait stays priced; the cause is open (SRC_AUDIT W-2) |
| C41 | Unpack rate vs ISA | ISA UNPACR_Regular.md § Performance: x4 = 64 B/cycle (Wormhole text, not conditionalized for BH) | BH measured 64 datums/cycle (16 cycles per weight tile any format; FASTBLK c = 16.00). The model follows the measurement (SRC_AUDIT W-8; see C13) |
| C42 | 1D write phase (G33) cause | §2.18 N11: 146.7 cycles per 2 KB per door, "mechanism open" | **Resolved (CLK, §2.18):** NoC0 column / NoC1 row links paced at the door's ingest (W1 replica on p03t08: NoC0 140.9, NoC1 80.5, one door 45.8 cycles per page; exabox W1 236954 on p01t01: 135.6 / 78.1 / 45.7) |
| C43 | The door's per-response floor | §2.25 T_RESP_MIN: more than 4 readers per bank hold each 1088-1152 B response >= 32 cycles (in situ, BANDS column splits) | DRM probe (one bank, 8-32 readers, 1088 B, no other traffic): 24.4 cycles per response (44.6 B/clk). The 32 is not a door property alone; T_RESP_MIN stays where it was measured (BANDS), the il read does not use it (§2.29) |
| C44 | il_head pcn 122 ibw 2 compute per block | §4 NTQ-2: 61 subblocks x 214 + ~0.4 k = 13.5 k (op zones), "the pack overlaps the 4-pair math only partly at kdepth 2" | **Math-bound at 144 a subblock, 10.07 k a block** without the profiler on resident operands (§2.32 CMO, exabox 267264 / 267377 / 267397); the price's per-subblock 144.4 was right, its per-block 330 missed 951 cycles of partials pops (now priced). The zones themselves cost 2.5 cycles a subblock (269487). In the op with steady-state markers (270066) TRISC0 is busy 10,062 of a 17,824-cycle block, the isolated 10,087: the 214 was the per-subblock zones' truncation to the first blocks; L1 write traffic up to 54 B/clk moves a math-bound subblock <= 1.5 % |

The hardware-doc audit of every cost-model constant (class: derived / consistent / unexplained / fitted, with citations
to tt-isa-documentation, tt-regen-spec, ttsim-private and firmware) is `qwen38-mm-bw/fp_model/SRC_AUDIT.md` (SRC,
2026-11-26). Of its proposals W-1..W-10, W-1 (the 0.800 GHz clock floor, §1.8, `_cost2d.F_MIN`) and W-3 (the DRAM
write phase, C42) have landed; W-2 and W-8 are recorded as C40 / C41; the rest are open.

## 6. How to maintain this file

1. **Every agent appends its decisions to this file in the same change that makes them.** No decision lands in code,
   a default or a kernel without its entry here; a reviewer rejects a change that lacks one. Any change to a default, a layout, a NoC/RISC assignment, a buffer depth, a mode rule, a cost-model term or a kernel protocol appends or edits its entry here in the same change. That means in §2, or in §3 if it removes something.
2. **Entry format:** what is chosen; why, as a mechanism; evidence as file + section + numbers (die, job id, date). Tag constants [M], [A] or [NM].
3. **Rejections** go in §3 with the measured reason and the switch name if the code stays. Never delete a §3 row. If a later measurement overturns it, add a note and move the item to §2.
4. **Contradictions:** when a new measurement contradicts an older source, add or update the §5 row, naming the latest state. Fix the stale comment or README line in the same change if you own it.
5. **New gaps** go in §4 with the mechanism suspected and the probe that would settle it. Close a row by citing the measurement that settled it.
6. **Untraceable choices:** a choice with no recorded reason goes in `qwen38-mm-bw/fp_model/DESIGN_GAPS.md` until its evidence exists. Then move it here.
7. **Hardware rules** (§1) change only with a cited source: an erratum, a measured hang, or a measured limit.
