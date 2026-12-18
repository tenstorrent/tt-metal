# HC mix chain (hyper-connection mix): measured, floor, new design, port instructions

The reference implementation is moe_layer.cpp + tt/fused/moe_layer.py (the MoE layer half). The chain computes, per
layer half, x [B, 4*2048] fp32 -> rms-norm per stream -> d = xn @ Wd^T (8192 -> 256 + 4) -> h = silu(d/4),
inj = 2 sigmoid(d_inj/4) -> g = sigmoid(h @ Wu^T) -> block_in xm = mean_s(g_s * xn_s), multicast to the consumers.
It runs once in every one of the 80 layer-half programs per step. gdn_layer.cpp and qsa_layer.cpp still use the old
chain. hc_mix.hpp keeps the old functions unchanged and adds `hc_up_gate_b` and `red_down`.

## Measured (chip0, us from program start, test_fused_moe_layer.py, layer 0)

Stamp rows come from `python tools/mix_stages.py logs/moe_layer_ts_B{B}.npy`. "Before" is the chain as in gdn_layer
(leaders + hub, from commit a16cbe71674). "After" is HEAD.

| stage                               | before B=1 | after B=1 | after B=32 |
|-------------------------------------|-----------:|----------:|-----------:|
| HC x loaded (max)                   | 17.8 | 14.8 | 12.7 |
| HC mix weights in (max)             | 24.8 | 19.8 | 22.2 |
| hub sum of squares in               | 27.5 | 17.9 | 16.0 |
| hub norm done / r multicast         | 29.2 / 31.1 | 19.6 / 21.3 | 17.7 / 19.4 |
| HC normalize, down done (max)       | 31.6, 33.4 | 22.0, 23.7 | 23.0, 24.7 |
| dp partials sent (max)              | 39.8 | 27.5 | 31.7 |
| dp reduced (old: leaders 43.6, hub 45.7) / reducers in | 45.7 | 27.5 | 31.8 |
| silu done (old: hub, serial)        | 61.4 | 32.1 | 36.4 |
| h + inj in on the HC cores          | 63.5 | 34.7 | 39.0 |
| up/gate done (max)                  | 70.0 | 39.2 | 45.8 |
| bin sent (max)                      | 72.1 | 41.3 | 47.9 |
| xm ready on the consumers           | 77.6 | 45.1 | 51.4 |
| weights-in -> xm                    | 52.8 | 25.3 | 29.2 |
| whole MoE layer half                | 137.5 | 105.7 | 698.9 (was 732) |

B=32 before had about the same chain times as B=1 (xm ~78 us). An intermediate version, with the dp partials on NOC0,
had the B=32 dp incast take 23 us (dp sent 26 -> 49). See "dp over NOC1".

## Floor of the chain

The bytes are tiny except for the weights, so the chain is latency bound and has two parts.
1. **Weight load.** wd 36 + wu 32 bfp8 tiles per HC core = 74 KB x 64 = 4.7 MB, plus x fp32 (1 MB), nw and the consts:
   ~5.9 MB per chip, which takes 11.5 us at 512 GB/s. Measured weights-in is 19.8 us (~300 GB/s: 64 reader cores and an
   uneven bank spread). Every stage after normalize needs these weights. sumsq / norm / r are hidden under the load
   (hub norm done 19.6 = weights in 19.8).
2. **Serial chain after the weights.** There are 6 NOC hops, ~0.7-1.5 us each: r mcast -> HC, dp -> reducers,
   h -> mix hub, h mcast -> HC, bin -> mix hub, xm mcast. The compute is the down matmul (4 K tiles x 9 N tiles, ~1.8 us),
   the 64-way fp32 reduction + silu/sigmoid on the reducers (~2.6-4.6 us, SFPU fp32 adds), and up/gate
   (8 K x 4 N matmul + sigmoid + the stream mean, ~4.4 us; 6.7 us at B=32). Sum: ~6 x 1 + 1.8 + 3 + 4.4 = ~15 us.
   Floor ~11.5 + ~15 = **~27 us** from program start to xm at B=1. Measured: 45.1 us. Weights-in -> xm is 25.3 us
   against ~15 us.

Remaining gaps, largest first:
- **Weight-load bandwidth** (19.8 vs 11.5 us). Fix: spread the 64 blob reads over the 8 banks, as the experts do. The
  blob is per HC core, so give the HC cores bank-local placement or issue order.
- **Reducer adds** (2.6-4.6 us). These are 64 sequential fp32 SFPU adds per tile. Fix: tree the adds in DST, or
  pre-reduce pairs on the HC side.
- **bin -> xm** (~4 us). Fix: a 128 KB incast into the hub, then a 128 KB multicast; the HC cores could multicast their
  bin directly.
- **up/gate** (4.4 us) uses 16-row sigmoid faces at B<=16. More could come from 8-row faces / fewer re-inits.

## New design (what changed vs the gdn_layer chain)

1. **Constants by multicast.** The mix hub reads hcst (12 tiles) once and multicasts it to the HC rectangle (SEM_R += 1).
   It no longer reads per core.
2. **GO polling.** The mix hub NCRISC polls SEM_WR == 64 (all HC weights in -> multicast GO, the prefetch gate) and
   SEM_SS == 8 (the leaders' sums of squares) in one loop, so the norm is never held behind the weight wait. The HC
   NCRISC polls GO inside its MixPoll loop (stages 0 SS, 1 R needs SEM_R >= 2, 3 H needs SEM_H >= 1).
3. **Rows-limited fp32 sends** (`write_rows_f32` / `send_rows`): only rows 0..B-1, rounded up to 8, of faces 0,1 (+2,3 if
   B > 16) are written. Caveat: rows >= B of the destination keep stale values, so every consumer must be row-local.
   All mix consumers are.
4. **Parallel down reduction on 9 reducer cores** (99..107, row 9). HC core j writes its dp tile n (fp32) straight to
   reducer n, slot j (cb_rdp, 64 fp32 tiles), then increments SEM_DP on all 9 reducers. The leaders no longer reduce dp.
   Reducer n runs `hc::red_down<cb_rdp, cb_hcst, cb_rt1, cb_rh>(n, 64)`: it sums the 64 partials and scales by 1/4. For
   n < 8 it applies silu and writes h tile n (bf16). For n = 8 it computes 2 sigmoid, then 4 matmuls with P_s (cst
   4..7) -> inj tiles 0..3. Each reducer sends its result to the mix hub (h slot n or inj) with SEM_DP(hub) += 1. Reducer
   8 reads hcst itself. The hub waits SEM_DP >= 9, then does one multicast of h (8 tiles) + inj (4 tiles) to the HC
   rectangle, SEM_H += 1. (Nine concurrent multicasts from the reducers were slower: 41-52 us.)
5. **dp over NOC1** (dynamic NOC mode, `dp_noc=1`). On NOC0 (east, then south) the 64 x 9 tile incast into row 9 finished
   in column order (x=0 first, x=10 last) at ~100 GB/s aggregate: down-done -> last dp sent was 8.3 us at B=1 and 26 us
   at B=32. On NOC1 it is 3.8 us at B=1 and 7 us at B=32. Splitting by direction (`dp_noc=2`) gave 13 us. A staggered start reducer was neutral; it is
   kept. Gating the prefetch (GO) until after the reduction was also tried: neutral, reverted. So the cause is the route,
   not DRAM traffic.
6. **xm multicast split** over both RISCs of the mix hub: tiles 0..31 from NCRISC, 32..63 from BRISC, SEM_XF += 1
   each. The consumers wait SEM_XF >= 2.
7. `hc_up_gate_b(B)` uses `sigmoid_tile<VectorMode::R>` (faces 0,1 only) when B <= 16.

## Port instructions (gdn_layer / qsa_layer)

Copy the HC-mix sections of moe_layer.cpp (marked "HC mix") and the matching parts of moe_layer.py.
- **Roles.** Add `is_red` on cores 99..107 (row 9; they must be free of other work during the mix, roughly 20-35 us
  from start). The leaders (8g+2) now only sum ss.
- **CBs** (LayoutAlloc, in this order relative to the rest):
  - `hcst` (bf16 12) on HCR + MHUB + RED. It is a multicast target.
  - `r` (4), `h` (8) and `inj` (4) on HCR + MHUB. h and inj are multicast from the hub's own copies.
  - `rdp` (fp32 64), `rh` (bf16 4) and `rt1` (fp32 1) on RED only.
  - Remove `dpr` and `dl` from the leaders. Remove `ys`/`yi` if present.
  - Net L1: about -320 KB on the leaders (dpr 72 + dl 9 fp32 tiles), +270 KB on the reducers. CB ids: +3, -2.
- **Semaphores:**
  - SEM_DP: on the reducers it counts the 64 HC partials; on the mix hub it counts the 9 reducer results.
  - SEM_R on the HC cores: 1 = hcst, 2 = r.
  - SEM_H: h + inj in.
  - SEM_GO: prefetch gate. Optional if the layer has nothing to prefetch.
  - SEM_WR on the mix hub: weights in.
  - SEM_XF: count 2 (split xm).
  - The fabric connections on the mix hub still need 2 free ids each. Declare the mix-only ids on the mix hub and keep
    the rest off it, as moe_layer.py does.
- **Args.** Common args: add the A_RED table (9 x (x, y) virtual coords) and the HCR rectangle. TRISC per-core args:
  idx, used by the reducers (n = idx - 99).
- **NOC mode.** `ttnn.NOC_MODE.DM_DYNAMIC_NOC`, and send the dp writes with `noc = 1 - noc_index`, then barrier both
  NOCs before the semaphore increments. `write_rows_f32` takes the noc as its last argument. Keep the dedicated-NOC
  fallback (`dp_noc=0`) only for debugging: it costs 4 us at B=1 and 16 us at B=32.
- **TRISC.** HC: hc_sumsq, hc_normalize, hc_down_partial (unchanged), `hc_up_gate_b(B)`. Leaders: the ss sum only. Mix
  hub: hub_norm only (no hub_down). Reducers: `red_down`.
- **Accuracy.** fp32 partials and an fp32 reduction. h/inj are bf16 as before. The test result is unchanged:
  hyper-delta PCC vs the fp32 golden is 0.999824 (B=1) and 0.999835 (B=32); mixed x PCC is 0.99992.

## GDN port (gdn_layer.cpp / gdn_layer.py, done)

**What was ported**
- Reducers on GDN cores 99..107. They are idle during the mix, and the GDN cores had ~230 KB of L1 below the HC-core
  peak. `rdp` / `rh` / `rt1` are allocated last on RED; `rcs` (the 12 const tiles) sits on core 107 only.
- The reducer NCRISC takes its dp partials **before** the GDN const reads. Those reads queue behind the GO-time DRAM
  traffic until ~70 us, and with them first the h multicast slipped to 58 us.
- Rows-limited ss / ssl / dp sends, hcst multicast (SEM_R 1 = consts, 2 = r), and GO polled together with the leaders'
  sums of squares on the hub. HC NCRISC polls the mix semaphores while it waits for GO.
- `hc_up_gate_b(B)`. The hub runs `hub_norm` only.

**GDN-specific changes (measured)**
1. **HC proj/out weight reads are chunked.** They go out in 8-tile chunks with at most `rd_cap` = 8 chunks in flight
   (dynamic-NOC read counters), polling the mix in between. One big `noc_async_read` stalled the HC NCRISC: HC r was
   pushed at 37-41 us instead of 23. With caps of 8 / 16 / 32, xf was ready at 52 / 55-59 / 63-69 us.
2. **dp goes on BRISC's own NOC (`dp_noc` = 0), unlike moe_layer.** Here NCRISC's NOC carries the projection-weight
   reads. Measured dp sent: B=1 32 us on NOC0 vs 67-72 on NOC1; B=32 51 us vs 69.

**Result** (chip0, `tests/test_fused_gdn_layer.py`, all four configs PASS). Worst per-user state PCC is 0.9999996 /
0.999998 / 0.9999956 / 0.9999915 for EMB0 B1 / EMB0 B32 / EMB1 B1 / EMB1 B32; chips are identical. CB end 0x171fc0
against the lowest L1 buffer at 0x17ef80 with open_q4_mesh (+72 KB), so 52 KB is left.

| config | xf multicast before -> after (us) | hn written (end) before -> after (us) |
|---|---|---|
| EMB0 B=1 | 84.5 -> 52.6 | 166.8 -> 150.4 |
| EMB0 B=32 | 80.3 -> 74.1 | 725.4 -> 729.7 (noise; the GDN S update dominates) |
| EMB1 B=1 | 125.0 -> 98.0 | 202.1 -> 194.3 |
| EMB1 B=32 | 116.1 -> 108.6 | 763.8 -> 761.3 |

Weights-in to xf at B=1 is now ~33 us, down from 60.6 (the ~25 us expected was against xf at ~45).

**Why the end-to-end gain is smaller than the mix gain.** The projection now waits for its weights, not for xf.
Proj weights are ready at 86 us on the HC cores and 62 us on the proj-only cores. The 13.4 MB wp + 4.5 MB wo per chip
stream from GO (~21 us) at ~270 GB/s.

Next steps:
- Have the HC cores issue their wp read right after their own HC blob, not after GO.
- Move proj N tiles off the HC cores.
- Raise the DRAM efficiency of the 157 concurrent weight streams (see the bank-map note below and docs/MOE_LAYER.md).
- EMB1 additionally spends ~62 us on the embedding gather before the mix starts. Not touched here.

## Packed all-reduce at B <= 16 (allreduce.hpp, used by gdn_layer and moe_layer)

**Bound.** The fabric step cost 7.7-10.5 us: 32 packets of 2 KB per link at ~250-300 ns each. The link time per packet
is 41 ns, so per-packet overhead dominates. The fabric slot payload is 2 KB max. At B <= 8 only rows 0..7 of each bf16
partial tile are live (512 B), so 4 tiles fit in one packet, giving 8 packets per link. Expected: ~2 us plus a ~0.7 us
NOC forward, i.e. -5..7 us. At B <= 16 it is 2 tiles per packet (-3..4 us). At B > 16 it is unchanged.

**Design.**
- `ar::hc_push_packed`: HC core j writes rows < r8 of faces 0 and 1 into the gather buffer at `j * piece`, so the
  packed layout is built by the gather itself.
- `ar::fabric_send_packed`: link 0 / link 1 each send half of the 64 / g packets, each to the group's first HC core
  (the carrier), as a fused write into rb plus an increment of its global semaphore.
- `ar::hc_recv_packed`:
  - The carrier forwards the other g - 1 pieces to its neighbours' rb slots and increments their global semaphores.
  - Each core zero-fills its rr tile from MEM_ZEROS and copies its piece in. Rows >= r8 are zero; they belong to
    inactive users.
- It reuses the persistent rb and global semaphores, so no new L1 buffers were added. A neighbour's rb (par) is
  written only by its carrier in the current program.

**Measured** (yp sent -> fabric done, chip0):

| layer | before | after |
|---|---|---|
| MoE B=1 | 7.7-10.5 us | 2.9-4.6 us |
| GDN B=1 | 7.3 us | 3.0 us |

MoE B=1 end: 105.7-109.4 -> 101.9-103.4 us. Accuracy unchanged: MoE hyper delta 0.999824; GDN all four configs PASS.

## Bank map per chip (tools/bank_map.py)

`get_optimal_dram_bank_to_logical_worker_assignment` on each chip as a 1x1 submesh:

| | NOC1 (banks 0..7) | NOC0 (banks 0..7) |
|---|---|---|
| chip0 | (0,0) (0,8) (0,2) (0,5) (6,0) (6,8) (6,2) (6,5) | (0,9) (0,0) (0,7) (0,3) (6,9) (6,1) (6,6) (6,4) |
| chip1 | (0,0) (0,8) (0,2) (0,5) **(5,0) (5,8) (5,2) (5,5)** | (0,9) (0,0) (0,7) (0,3) **(5,9) (5,1) (5,6) (5,4)** |

Virtual NOC coordinates of the logical grid are identical on both chips (translated). The mesh-level call returns
chip0's map.

Consequence: on chip1 the right-hand banks 4..7 are nearest to logical column 5, not 6, because the harvested columns
differ. Every placement that uses the mesh map puts chip1's right-side readers one column off: the MoE experts
(columns 6,7) and `near_banks`. This explains the chip0 / chip1 split in the near-bank A/B (chip1 -2.5 us, chip0 +3 us).
Per-chip placement would need per-chip runtime args (the programs are already built per mesh coordinate).

## Program overhead and HC mix critical path at B=1 (job 9, step A)

**Per-program overhead** (tests/probe_launch.py, tests/probe_progspan.py):
- Dispatch of an empty 110-core program: 6.3 us. It depends strongly on how scattered the kernel groups are:

  | groups | per program |
  |---|---|
  | 8 row rectangles | 9 us |
  | 8 groups of every 8th core | 34 us |
  | 2 groups of alternate cores | 94 us |
  | GDN role sets | 29 us (15 us without the leader group) |
  | MoE role sets | 43 us (expert cells alone: 31 us) |

- With a 100 us busy kernel, all of that dispatch overlaps the running program: 103-105 us per program whatever the roles.
- Binaries of the size a fused GDN+MoE program would have (21 KB per RISC, 10 groups), alternating between two programs: +5 us per program.
- Real programs, one isolated run, chips aligned by the all-reduce exchange (one-way 5.1 us). MoE: chip1 starts 8.1 us before chip0 and
  ends 7.4 us after chip0 (it receives chip0's partial last). Traced 115.3 us vs chip0 span 94.2 us: 21 us =
  8 (start skew) + 7.4 (remote AR tail) + ~4 (dispatch gap) + ~2. GDN: 142.2 vs 124.4 us.

**HC mix critical path, MoE, B=1, chip0** (us from chip0 start): x in 12.2 (queued behind the 4.7 MB weight blob
on NCRISC), ss sent 14.4, weights in 15.9, GO 17.2 (cross-chip ss), r in 19.2, dp sent 24.8, reducers' h sent 30.1,
h mcast 32.2 (cross-chip h), bin sent 38.5, xm mcast 42.1. QSA (from the QSA agent): xf mcast 65.3. GDN: weights
19.0, bin sent 47.2, xf 66.9 (= projection weights ready: 22.6 MB per chip incl. the HC blob, floor 47.6 us).

Serial on the path: x behind the weights, then 2 cross-chip hops (ss -> r, dp -> h), with dp waiting for r.
Redesign bounds:
1. HC blob resident in L1: each program refills the next program's 74 KB/core blob in its idle DRAM window.
   This is the wd/wu CBs backed by one persistent L1 tensor shared by all programs (net L1 change zero).
   x then arrives at ~2 us and GO at ~6. GDN's projection stream starts at ~6 instead of 21, xf at ~44 instead of 67.
   MoE xm at ~31 instead of 42.
2. dp independent of r (dp = r * (x.nw).wd per row), and ss sent together with dp: one cross-chip hop instead of 2.
   MoE xm at ~25 us.

## x-first read and resident HC blob (job 10)

**x-first (`GDN_X_FIRST` / `MOE_X_FIRST`, default 0).**
- What it does: the HC cores read x, tell the hub, and the hub releases the 4.7 MB weight reads once all 64 x are in.
- Outputs are bit-identical, but it makes nothing faster. GO waits for the HC weights, and those now start one hub round trip later:
  - MoE B=1: GO 16.4 -> 18.1 us, xm 41.5 -> 43.0 us.
  - GDN B=1: bin sent 63.0k -> 65.9k ticks.
- Why: x was never on the critical path. In an isolated MoE program the last x lands at 11.2 us and the weights at 15.2 us.
- Kept off; with the resident blob it does not matter anyway.

**Resident HC blob (`QWEN4_HC_RES`, default 1; gdn_layer.py `res_place`, `link_resident`, `link_decoder`).**
- No persistent L1 tensor is used. The L1 allocator is lockstep, so a 74 KB tensor would cost 74 KB on every core, and GDN cores have 18 KB free.
- Instead every HC-mix program places its wd/wu CBs at one fixed CB-region offset on the HC cores:
  - wd at `RES_OFF = 0x12F6C0` (36 bfp8 tiles), wu right after it (32 tiles). They end 32 KB under the lowest L1 buffer; check_l1 asserts this per program.
  - A pad CB fills the space below; its last 64 B hold a tag.
  - GDN places `act` first, so that no PROJ+GDN CB lands on the HC cores above the HC stack.
- Refill and consume protocol (HC NCRISC):
  1. TRISC pops wd/wu after use. That pop is what frees the region.
  2. A linked program then reserves wd/wu again and reads the successor's blob (same p0 pages) into the region:
     - GDN: after its projection and out-proj weights are in (~62 us at B=1).
     - MoE: after its mix (`MOE_RES_AT=0`).
  3. Before exiting, it waits on a read barrier on both NOCs and writes the successor's tag.
  4. The successor uses the region only if the tag equals its own. It clears the tag either way.
- Why this is correct without special cases:
  - Layer 0, the first program after host work, and a program whose predecessor did not run all miss and read DRAM.
  - The tag is cleared on every read, so a tag left from an earlier run cannot match. Tags are also salted per process.
- One rule: link only programs that run back to back with nothing else on the HC cores between them.
  - `link_decoder` links adjacent programs within each trace and cuts at PLE, LM head and any program without support. QSA is not linked until it adopts the protocol.
  - `tests/run_res.py` runs a decoder script with the links in place; tt/fused/decoder.py does not call link_decoder yet.

**Unit results (layer self-linked, RES_SELF=1).** 64/64 hits on both chips. Outputs (hout, S, conv state) are bit-identical to RES=0 for MoE B=1/32 and GDN B=1/17/32, EMB=1 and MASK=1.

| | RES=0 | RES=1 |
|---|---|---|
| MoE B=1: HC weights in | 15.4 us | 5.8 us |
| MoE B=1: GO | 16.5 us | 6.9 us |
| MoE B=1: r mcast | 18.8 us | 11.6-15.3 us |
| MoE B=1: h | 31.2 us | 23.6-27.2 us |
| MoE B=1: xm mcast | 41.8 us | 34.0-39.3 us |
| MoE B=1: end (refill after mix) | 96.8 us | 93.6 us |
| MoE B=1: end (`MOE_RES_AT=1`, refill after the partials) | | 102.7 us (the refill lands on the tail) |
| MoE B=32: end | 627.7 us | 618.5 us |
| GDN B=1: HC weights | 26.4k ticks | 7.8k ticks |
| GDN B=1: bin sent | 63.0k ticks | 59.1k ticks |
| GDN B=1: xf | 89.0k ticks | 84.5k ticks |
| GDN B=1: end | 168.0k ticks | 159.8k ticks (-6 us) |

**Why the gain is smaller than the step A bound.**
- The chain after GO did not move up by the 10 us GO gained. The hub's r computation is done at 10.0 us, but its 4-tile r multicast to the 66 HC-rect cores now takes 1.6-5.3 us instead of 1.6 us, because it overlaps the bulk expert-weight stream that GO started.
- The later legs, dp -> reducers -> h -> bin -> xm, are unchanged at ~23 us.
- In GDN, xf is still bound by the projection weight stream: 17.9 MB from GO to ~62 us is ~320 GB/s, not the 500 GB/s floor.

**Whole model** (tests/run_res.py around time_decoder, CTX 4096, N=30 then HOST=300, seeded, QSA_LDMSEL=0; logs/res_td3.log).
- Links: trace A 1, trace B 77. QSA adopted the protocol in 48619d0c380. PLE and LM head cut the chain.

| | RES=0 | RES=1 |
|---|---|---|
| B=1 traced step | 11.934 ms | 11.643 ms (-0.29 ms, -2.4%) |
| B=1 served loop, HOST=300 | 12.313 ms | 12.065 ms |
| B=32 traced step | 41.258 ms | 41.146 ms (-0.11 ms) |
| B=32 served loop, HOST=300 | 37.554 ms | 37.443 ms |

- Final hyper state and tokens are bit-identical to RES=0:
  - B=32: all rows.
  - B=1: row 0. The rows above B are not computed at B=1 and hold junk.
- Both served loops ran 300 steps OK, so there is no ordering hazard across the trace A -> B boundary with host work in between.
