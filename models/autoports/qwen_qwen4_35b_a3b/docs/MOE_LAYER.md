# MoE layer half (fused, one program per chip)

Files: `kernels/moe_layer.cpp`, `tt/fused/moe_layer.py` (`MoeLayer(shared: GdnShared, L, li, B, hin, hout,
forced_ids=None)`, `.run(par=1)`), `tests/test_fused_moe_layer.py`. Uses `kernels/moe.hpp` (MoE stage, see
MOE_STAGE.md) and `kernels/hc_mix.hpp` unchanged. `moe.hpp` got one backward-compatible change: `Q4_MOE_D_HX` (the
h all-gather ring depth) can be set before including it; it still defaults to 4.

## Data flow
1. **HC mix** (mlp_hyper_connection of layer li), copying the gdn_layer.cpp pattern: HC core j (0..63) reads
   x tiles {s*64+j}, nw and its bank-packed blob (wd 36 + wu 32 bfp8 tiles; cached as `L{li}.moe_hc.hw` in
   PACK_CACHE), then increments sem_wr on the mix hub. Group leaders are **8g+2** (not 8g, as in gdn_layer): 8g hits
   expert core (0,0), and leader CBs (dpr 288 KB) plus expert CBs do not fit in L1. Sums of squares go to the leaders,
   then the mix hub (109), which multicasts r. Down partials go the same way; the hub multicasts h and inj. HC cores
   compute bin = mixed x tile j and send it to the hub's cb_xm slot j.
2. **xm**: the mix hub multicasts the gathered 64 tiles (128 KB) once into cb_xm of cores 0..98 (rect (0,0)-(10,8)).
   That covers all router and expert cores: the expert core placement keeps row 9 free (bank 1 and 5 put r=2 at y-1).
3. **Prefetch while the mix runs**: when all 64 HC cores have their mix weights (sem_wr = 64), the mix hub
   multicasts GO. Then the router cores read Wr (32 KB each), the MoE hub reads the selector constants, and the r=0
   expert cores read the shared expert: gate/up on BRISC (all 4 blocks in flight) and down on NCRISC. These reads
   start after the mix weights, so the mix keeps DRAM priority.
4. **MoE**: router, distributed top-k, MoE hub (108), experts and partial sums, as in MOE_STAGE.md. HC core j gets
   R fp32 partials and sums them into cb_yp (bf16).
5. **All-reduce** (as in gdn_layer.cpp): yp goes to the mix hub's cb_gg slot j. Hub NCRISC sends tiles 0..31 over
   fabric link 0 and BRISC sends 32..63 over link 1, into the other chip's HC core j receive slot rb + 2048*par, with a
   fused atomic increment of global semaphore par. The receiver waits for at least 1, then **decrements** it (no
   reset), and copies rb into cb_rr. Parity defaults to 1 (attention uses 0); the test alternates parities.
6. **Combine (exact fp32, SFPU)**: the hyper state hin/hout is fp32 TILE [64, 8192] sharded (per chip [32, 8192]).
   HC core j reads its 4 x tiles as fp32 into cb_x, which feeds the mix (FPU, tf32 inputs). NCRISC also copies them
   (local L1 read) into cb_xc, an fp32 CB in UnpackToDestFp32 mode. A separate CB is used because cb_x also feeds FPU
   binary ops. Per stream s, in DEST: yp + rr (bf16, exact), times inj_s with column broadcast (sfpu_mul_bcast_col),
   plus x_s (unpacked to DEST in fp32), all add_binary_tile on the SFPU, then packed as fp32 to hout pages s*64+j.
   No FPU srcA/srcB step, so nothing passes through tf32.

## Cores
HC 0..63; leaders 2,10,..,58; mix hub 109 (10,9); MoE hub 108 (9,9); routers x=2..5, y=0..8 (36); experts
8 banks x R=3 in columns 0,1,6,7, rows 0..8. 16 expert cores are also HC cores, and 24 router cores are HC cores
(3 of them leaders). Order of work on a core with several roles:
- NCRISC: HC reads, GO, prefetch, MixPoll, xm, MoE, partials in, all-reduce receive.
- BRISC: ss send, shared gate/up issue (r=0), dp/bin send, MoE, yp send, hout write.
- TRISC: HC mix, router or expert compute, partial sum, combine.

## L1 (CBs, LayoutAlloc, KB)
HC 1126 (also the HC+expert cores, the maximum), router/leader 980, mix hub 1132, MoE hub 594. CB placement is
checked on device (OK). The largest pieces on expert cores are gu ring 278, dn ring 209, xm 128, hx 32 (D_HX=2), acc 64.

## CB ids (51 of 64)
ts, xm, r, h, inj, hcst, cst, W, rt, pin, x (fp32), xc (fp32, unpack-to-dest), nw, wd, wu, sq, ss, xn, dp, g, bin, tmp, yp, rr, hn (fp32), hx, gu, dn,
eh, acc, po, lg, tk, rq, wr, rpo, tks, ssr, dpr, ssl, dl, hs, gg, sel, ws, p, s, fid, tok, tok2, ido (named CT args
cb_<name>, off_<name>).

## Semaphores (14 local ids + 2 fabric connections x 2 on the mix hub, + global sems from GdnShared)
| id | use (cores) |
|---|---|
| 0 | sem_ss (leaders, mix hub) |
| 1 | sem_dp (leaders, mix hub) |
| 2 | sem_r (HC rect, multicast) |
| 3 | sem_h (HC rect, multicast) |
| 4 | sem_xf (rect 0..98, xm arrival) |
| 5 | sem_go (all) |
| 6 | sem_po (HC) / sem_xg (mix hub) / sem_rp (MoE hub) |
| 7 | sem_g (mix hub) / sem_tk (MoE hub) / sem_rq (router q=0) |
| 8 | sem_wr (mix hub) / sem_rl (expert-column rects) |
| 9 | sem_rw (expert-column rects) |
| 10-11 | h ring counts |
| 12-13 | h ring credits |

Ids 2-4 and 9-13 are not declared on the mix hub, which leaves room for `setup_fabric_connection` (2 ids per link).
16 per core is the hardware limit, which is why D_HX = 2 (it was 4 in the stage test).

## Floor and measured (chip0 stamps, from program start; 1.35 GHz ticks)
Floor = MoE bytes (router 1.18 MB + (1+U) x 1.67 MB) + mlp_hc bytes (per HC core: 68 bfp8 blob tiles, fp32 x in,
bf16 nw, fp32 hout out; plus const tiles = 8.9 MB) at 512 GB/s.

| B | U | floor | measured | ratio |
|---|---|---|---|---|
| 1 | 8 | 49.1 us | 137-146 us | 2.8-3.0x |
| 32 | 146 | 499.6 us | 732 us | 1.47x |

B=1 breakdown (us):
- HC weights in 24.4, GO 25.9.
- Mix: h at HC 63.0, bin sent 71.8, xm multicast 77.1.
- Routing: logits 79.7, top-k 82.9, ids 84.3, W 89.2.
- Experts: gate/up done 95-118, partials at HC 127.6.
- All-reduce: yp sent 128.6, rr in 129.0, hout written 134.6, fabric done 137.5.

The exact fp32 combine takes ~5.6 us from rr to hout written, against ~2 us for the old bf16 FPU combine. Most of
that is per-tile re-copying of yp and rr and the unpacker reconfigs. Hoisting ys out of the stream loop would win
back ~2-3 us.

**Where the B=1 time goes:** the HC mix takes ~50 us from weights-in to xm (hc_mix.hpp chain: hub_down ~25 us,
leaders, two multicasts). That matches the attention half's mix (gdn_layer: bin sent ~75 us) and is the largest
gap. The MoE part after xm takes ~50 us against ~33 us of its own bytes. The all-reduce plus combine takes ~7-10 us.

## Accuracy (layer 0, random fp32 h; test_fused_moe_layer.py PASS at B=1 and B=32)
The pass rule is fp32 golden (fp32 h, fp32 mix, fp32 MoE, combine): hyper delta PCC > 0.999 and mixed x PCC
> 0.9999. Following the stage spec ("same routing, forced when near-tie flips"), golden rows whose own 8th/9th logit
gap is below 3e-3 take the device's ids, and any routing difference on a non-tie golden row fails the test.

| B | mixed x PCC | hyper delta PCC vs fp32 golden | max delta err / max delta | MoE out PCC (same routing) | routing |
|---|---|---|---|---|---|
| 1 | 0.999924 | 0.999829 | 1.2e-3 / 0.066 | 0.999830 | 1/1, 0 non-tie mismatches |
| 32 | 0.999927 | 0.999835 | 1.0e-2 / 0.213 | 0.999835 | 30/32 equal; the 2 others are golden near-ties; 0 non-tie mismatches |

Both chips' hout are bit-identical. The remaining error is the MoE itself (bf16 xm, bfp8 weights, HiFi2 experts,
bf16 partials before the all-reduce), not the hyper-state path.

**HC mix rebuilt (job 4):** reducers on row 9, dp over NOC1, GO polling, const multicast. xm ready is now 45.1 us at
B=1 (was 77.6) and 51.4 us at B=32. The layer half takes 105.7 us at B=1 and 698.9 us at B=32. See docs/HC_MIX.md for the
stages, the floor and the port instructions. Item 1 below is done in moe_layer.

## Critical path at B=1, xm -> end (chip0; 3 runs of HEAD: end 105.7 / 106.8 / 109.4 us)

The run-to-run noise is about +-1.5 us; most of it is in the fabric send. Stamp names are the test's `chip0 (us)` keys.
The floors use 512 GB/s (64 GB/s per bank) for DRAM and ~1 us per NOC hop.

| segment | from -> to (us) | measured | floor | what bounds it |
|---|---|---:|---:|---|
| HC mix | 0 -> xm_ready 45.1 | 45.1 | ~27 | docs/HC_MIX.md (11.5 us weight load + 6 hops + ~8 us compute) |
| router logits at the MoE hub | 45.1 -> hub_lg 47.7 | 2.6 | ~1.5 | 16 K tiles HiFi4 per router core + 3 exact partial adds |
| distributed top-8 + merge | 47.7 -> topk 51.4 | 3.7 | ~1.5 | RISC-V integer compares on 8 router cores, then the hub merge |
| routing list multicast | 51.4 -> ids_mcast 52.9 | 1.5 | 0.5 | union list + multicast to the expert columns |
| routed expert stream | 52.9 -> gu_done_max 86.4 | 33.5 | 26.2 (28.6 at 475 GB/s) | 8 routed items x 209 KB = 1.67 MB per bank; reads start only here |
| last item: h, 8-bank h all-gather, down, partials | 86.4 -> po_sent_max 96.7 | 10.3 | ~3 | the h exchange waits for the slowest bank (3.5 us), down = 64 bfp8 tiles (~4.5 us), 8 fp32 tile sends |
| HC partial sum | 96.7 -> yp_sent 98.0 | 1.3 | ~1 | |
| 2-chip all-reduce (fabric) | 98.0 -> fabric_done 105.7 | 7.7-10.5 | ~1.5 | 32 packets of 2 KB per link at ~250-300 ns per packet (link time 41 ns) |

The combine (rr_in -> hn_written) overlaps the fabric send. Its end, 102.5-105.1, is under fabric_done.

**Dependency floor.** ~27 + 3.5 + 26 + 3 + 1 + 1.5 = **~62 us at B=1**, not the 49.1 us bandwidth floor. Only ~2.2 MB of
the 25 MB per chip (router + shared expert) is independent of the activations. All 13.4 MB of routed weights wait for
the routing list, so they cannot overlap the HC mix.

**Answers to the questions.**
- **Are routed weights prefetched speculatively?** No. The stream starts at the routing-list multicast (52.9). Speculation
  has no good basis: 8 of 256 experts per token. Reusing the previous token's experts would need a hit-rate measurement
  on real text before it is worth building.
- **Does the shared expert overlap the routed stream?** Yes. Its gate/up and down weights are prefetched at GO (~21 us),
  and it is item 0 on the r=0 cores (h at ~59.5 us), computed while the routed reads run.
- **Imbalance inside a bank.** The r=0 cores carry 2 routed items and finish at ~77 us. The r=1 and r=2 cores carry 3 and
  finish at ~95. The first routed h is ready only at 72.4 (20 us after the list): all 24 cores start ~1 MB per bank of
  requests at once, so first items complete late. The aggregate is ~50 GB/s per bank (1.67 MB in 33 us), against ~59
  achievable.

**Ideas tried in this job (expected vs measured; all reverted unless noted).**

| idea | expected | measured | kept |
|---|---|---|---|
| fabric: one header per packet, non-blocking sends (no flushed header write per packet) | fabric 7.7 -> ~3 us | 10.5 us (one run; the baseline repeats at 7.7-10.5): no visible gain | reverted |
| HC blob read on BRISC from t=0, parallel with x on NCRISC (NOC0) | weights-in 19.8 -> ~15 us | x in 14.8 -> 7.8, but weights in 22.9 and ss sent delayed to 19.1 (BRISC stuck issuing the 74 KB read) | reverted |
| same, BRISC reading on NOC1 (dynamic NOC) | same | weights in 22.95 | reverted |
| bank-aware blob banks (`pack.near_banks`, reader -> nearest bank, 8 per bank), BRISC NOC0 / BRISC NOC1 / NCRISC NOC1 | weights in -> ~15 us (~475 GB/s) | 25.7 / 22.1 / chip0 23.2 and chip1 17.7 (baseline 19.6-20.2) | helper kept, `MOE_HC_NEAR=1`, off by default |

Reading of these results: distance from reader to bank is not what limits the HC weight load. The likely limit is 8
concurrent 74 KB streams per bank (64 readers in total). The expert streams reach ~50 GB/s per bank with 3 streams per
bank. One bank-aware assignment cannot be right for both chips: chip1 gained 2.5 us where chip0 lost 3 us, which points
to per-chip harvesting / bank-worker maps. I used chip 0's map for both.

**Next, with bounds (not built).**
1. **All-reduce packing at B <= 8.** Only rows < 8 of each bf16 tile (512 B) are live, so 8 tiles fit in one packet:
   8 packets per link instead of 32. Expected -5..7 us at B=1. Two ways to do it:
   - A persistent landing buffer on the remote mix hub plus a NOC forward to the 64 HC cores (+~1.5 us).
   - Scatter headers.
   The remote program may not have started yet, so the landing buffer must be persistent L1 (like rb), and that L1
   comes off every core.
2. **HC weight load with fewer streams per bank.** One reader per bank streams its bank's 592 KB contiguously and
   forwards 74 KB pieces to the 8 HC cores over the NOC. Expected weights-in 19.8 -> ~12-13 us, i.e. -7 us on xm,
   at B=1 and B=32. A DRAM microbench of streams-per-bank vs GB/s should come first to confirm the cause.
3. **Expert tail (10.3 us).** Split the last item's down over 2 cores per bank, or start the down of each bank's
   finished slices before the full 8-bank h exchange. Expected -3..5 us.
4. **Routed stream efficiency.** 50 -> ~59 GB/s per bank, expected -5 us. Candidates: bigger requests, fewer concurrent
   streams per bank, a balanced 8-items-over-3-cores split by k.

## Next steps
1. HC mix chain (~50 us at B=1): shared with the attention half (hc_mix.hpp, owned elsewhere). Overlapping
   hub_down with the leaders' sums, or putting the down-proj partial sums on more cores, is the biggest win for both
   halves.
2. Prefetch the first routed expert blocks speculatively? Not possible without routing. Instead, start the router
   on partial x: router quarter q only needs xm tiles 16q..16q+15.
3. B=32: routing takes ~60 us after xm (router 26 us at B=32); streams run at ~380 GB/s.

## Job 8: weight-stream NOC split, stream depth/placement, top-k (chip0, test_fused_moe_layer)

| change | B=1 end | B=32 end | kept |
|---|---|---|---|
| baseline (this session) | 103.4 us | 700.1 us | |
| HC blob in 8-tile chunks alternating NOC0/NOC1 (`MOE_HC_SPLIT=1`) | 99.6 (hc_w_in 20.4 -> 15.5) | | yes (default) |
| top-k rows spread over the 4 router cores of a logit tile + hub merge with list heads in registers (`MOE_TK_SPLIT=1`) | 100.4 (B=1 unchanged: 1 row) | 676.5 (routing list 97.7 -> 80.3) | yes (default) |

Tried and not kept (routed stream = ids_mcast -> gu_done_max):

| idea | B=1 routed stream | B=32 | note |
|---|---|---|---|
| gate/up blocks alternating NOC0/NOC1 (`MOE_GU_SPLIT=1`) | 33.9 -> 34.3 (30.2 with depth 2, one run) | 668-678 vs 675 | cores balance better, same total |
| gate/up depth 2/3/4 (`MOE_GU_DEPTH`) | 33.3-33.8 | 677-679 | |
| per-bank read chain, one core at a time (`MOE_GU_CHAIN=1`) | 36-37 | | worse |
| 4 expert cores per bank (`MOE_R=4`, placement: nearest free cells) | 39.3 | 805 | worse: more streams per bank |

**What limits the routed stream.** Not the NOC (both-NOC split no gain), not the read depth, not per-core compute
(R=4 would have helped; and at B=32 the r=1 cores process an item every 7.6 us while r=0/r=2 take 12-13 us). The bank
delivers ~49 GB/s at B=1 and ~36 GB/s at B=32 with 3 gate/up + 3 down streams per bank; more streams make it slower,
fewer (chain) too. A DRAM microbench of one bank (streams x request size x depth, reader position) is the next step
before any more stream changes. Per-bank floor 59-64 GB/s: B=1 stream 26-28 us (now 34), B=32 ~340 us (now 571).

**Top-k at B=32.** RISC-V L1 loads cost ~30 cycles: the per-row router scan (32 loads) and the hub merge (72 loads per
row) took 23 us and 20 us for 16 rows per RISC. Now each of the 8 RISCs of a tile takes 4 rows (64.5 - 57.8 = 7 us),
and the merge keeps list heads in registers (16 rows: 14 us, was 20). Next: spread the merge over idle cores
(routers of tile 8 / q = 1..3), each writing its rows' ids, selected logits and a bitmap to the hub: ~14 -> ~4 us.

**Expert tail (B=1, gu_done_max -> po_sent_max ~9.4 us).** Not built. Splitting the last item's down over the idle
r=0 core (r=0 finishes ~20 us early: shared + 2 routed vs 3) needs the h all-gather to also reach r=0 and half the
down weights there; bound ~-2 us at B=1 (down is ~4.5 us). A K-split of one routed item between r=0 and r=1/r=2
(balancing 8 items as 2.67 per core) bounds at ~-3.7 us.

### Job 8b: DRAM microbenchmark, gate/up NOC balance

`tests/bench_dram.py` (`kernels/bench_dram.cpp`): reader cores on the MoE expert cells, each RISC streams from its own
bank with the ReadPipe pattern (trid per block, `depth` blocks in flight). chip0, GB/s per bank (64 nominal):

| scenario | per bank | total |
|---|---|---|
| 1 core, 1 NOC, depth 1 / 4 / 8 | 28-31 / 42 / 42 | 221 / 333 / 333 |
| 2 cores, 1 NOC | 42 | 336 |
| 3 cores, 1 NOC (NOC1), depth 1 / 2 / 4 | 37-49 | ~295-300 |
| 3 cores, 1 NOC (NOC0) | 47-50 | 377 |
| 3 cores, 16 KB / 4 KB / 2 KB packets | 37-50 | ~300 |
| 4 cores, 1 NOC | 29-44 | 235 |
| 3 cores, blocks alternating NOC0/NOC1 | **62-63** | **494-504** |
| 1 core, BRISC NOC1 + NCRISC NOC0 | 58-63 | 464 |
| B=1 shape: 3 cores, gate/up 1.25 MB on NOC1 + down 0.63 MB on NOC0 | 51-56 (37.0 us) | 407 |

**Hardware fact (for hardware.md, which lives in the kit):** reads from one DRAM bank over a single NOC cap at about 42-49 GB/s,
whatever the depth, packet size (2-16 KB) or number of cores. Over both NOCs they reach about 63 GB/s per bank, about 500 GB/s per chip.
The ~475 GB/s "one reader per bank" figure holds only if the readers use both NOCs.

**Cause.** A bank's reads over one NOC cap at ~42-49 GB/s whatever the depth, packet size or number of cores.
Both NOCs together reach the bank's ~63 GB/s. The MoE stream put gate/up (2/3 of the bytes) on BRISC's NOC and down
(1/3) on NCRISC's NOC. `MOE_GU_SPLIT=1` (alternate blocks) only moved the imbalance to the other NOC
(gate/up 1/2 + down 1/3 = 5/6 on NOC0), which is why it gave nothing.

**Fix.** `gu_split = n` puts every n-th gate/up block on the other NOC. n = 4 gives 1/2 and 1/2 per NOC; n = 3 gives
5/9 and 4/9. Default: 3 at B <= 8, 4 above.

| | B=1 end | B=32 end (random tokens) |
|---|---|---|
| gu_split 0 | 100.8 us | 690.3 us |
| 4 | 97.7 | **626.1** |
| 3 | **96.5** | 634.7 |
| 2 | 98.3 | 680.2 |

Whole model, B=32, ROUTES=text (124.5 experts per layer): MoE program 601 -> 559 us, step 48.57 -> 46.90 ms (A/B, same code otherwise).
Checkpoint at HEAD (with the GDN changes): B=1 12.11 ms (MoE 117 us, attn 172 us mean); B=32 random tokens 42.60 ms
(MoE 319 us at 84 experts, attn 595 us); B=32 ROUTES=text 46.75 ms (MoE 568 us).
B=1: MoE program 122 -> 115 us, step 12.36 -> 12.11 ms.

**Remaining routed-stream gap.** At B=32 the expert cores finish 476-603 us (split 4): per-core speed differs by cell.
Item -> core assignment is fixed (i = r + t*R, the same in every bank, which the h all-gather relies on), so dynamic
stealing within a bank would also need per-item peer sets. At B=1 the r=0 cores finish ~17 us early (the shared
expert is prefetched before routing; 8 routed items over 3 cores is 3/3/2).

**Hub merge (not built).** Bound at B=32: router_sent -> topk = 14.4 us. Spreading it over 16 router cores
(one row per RISC, ~1 us) still needs the union: either the hub reads 32 rows of ids (256 L1 loads, ~6 us) or the
mergers set per-expert flags in the hub (256 inline writes, then 64 loads, ~2 us). Gain ~8-10 us per MoE layer at
B=32 (~0.4 ms per step, <1%); 0 at B=1. The GDN per-user work was the larger lever (see GDN_LAYER.md).

**Expert-tail split (not built).** At B=1 all three cores of a bank finish their last item together (9 items: the
shared one plus 8 routed, 3 per core), so splitting the last item's down over 2 cores of the bank only moves work
between busy cores. Only r=0 (free ~17 us early) could take a share, which is the K-split bound above (~-3.7 us).

## Batch invariance (SERVING_NOTES 7.2.2): cause and the cost of a fixed order (`MOE_RT_STATIC`, default 0)

**Cause.**
- The routing list is the union of all rows' experts in id order. Item i goes to expert core r = i % R of each bank, and each core accumulates its items in list order: fp32 in DST, `dn_item`. hc_sum then adds the R core partials.
- So which core gets one of a row's experts, and its position in that core's sum, depend on the other rows' experts.
- The products are bf16 x bfp8, so most of these fp32 sums are exact and the association rarely changes a bit. That is why the effect appears only in some layers, e.g. L8.

**Reproduced.** tests/test_fused_moe_layer.py `BATCHDEP=1`, B=32, random hidden:
- Rows 16.. are replaced, and rows 0..15 must not change.
- LI=8: 2/32 rows differ, max 6e-8.
- LI=0, 17, 23: no difference. With "row 5 alone" (other rows zero) there is no difference in any layer.

**Fix: `MOE_RT_STATIC=1`** (moe.hpp `union_list_static`, also used for forced routes).
- Expert e always goes to expert core e % R of its bank, in id order. The shared expert stays item 0 of core 0. Core r's item count is at rt[448 + r].
- A row's sum then has one fixed association. LI=8 BATCHDEP: 0/32 rows differ; LI=17 and 23 stay 0.
- This changes numerics (a different fixed association), so outputs are not bit-identical to STATIC=0.

**Cost.** A static map cannot balance the R cores of a bank for a given union: items per core go from ceil((U+1)/R) to the largest e % R class.

| measurement | STATIC=0 | STATIC=1 |
|---|---|---|
| Whole model B=32 ROUTES=text, traced step (logs/batchdep_moe1.log) | 45.586 ms | 46.599 ms (+1.01 ms, +2.2% of the step, ~+4.5% of the MoE time) |
| Unit B=32 end, LI=8 | 629.8 us | 672.5 us |
| Unit B=32 end, LI=17 | 552.8 us | 582.5 us |
| Unit B=32 end, LI=23 | 528.1 us | 523.5 us |
| Unit B=1 end, LI=0 | 95.1 us | 99.4 us (B=1 does not need it) |

That is over the 2% budget, so it stays off.

**Balanced map (job 11, `MOE_RT_MAP=bal`, default when STATIC=1; `mod` gives e % R).**
- moe_layer.py `rt_map(li, R)` builds the map per layer from the acc_text fp32 routes. It leaves out the 32 positions that time_decoder ROUTES=text times.
- Each expert gets the weight w_e = 1 - (1 - p_e)^32. Experts go largest first onto the least-loaded core, and core 0 starts with the shared expert.
- The map is packed 2 bits per expert into 16 common args (A_RMAP = 199). The kernel's `union_list_static` takes it as `core_of(e)`.
- Offline, the summed max items per core over the 40 layers is +9.5% over the batch-dependent list with e % R, and +7.0% with the balanced map.
- Device results (logs/job11b.log):

| measurement | STATIC=0 | STATIC=1, bal |
|---|---|---|
| Whole model B=32 ROUTES=text, traced step (two runs each) | 45.569 / 45.568 ms | 46.431 / 46.428 ms (+0.86 ms, +1.9%) |
| Whole model B=32, random tokens (not text routes) | 40.182 ms | 41.277 ms (+1.10 ms, +2.7%) |
| BATCHDEP LI=8 and LI=0 (rows 16.. replaced / row 5 alone) | | 0/32 and 0/2 rows differ |

The balanced map saves only 0.15 ms of the 1.01 ms. Most of the cost is not class imbalance: a balanced list is already +7% items on the busiest core, since with U around 125 experts the random variance stays. The 1% target is not met.

(LI=23 FAIL baseline: the same numbers at 9ed65ee9e1a. One non-tie golden routing mismatch (TIE 3e-3), so hyper delta pcc is 0.99508 against the 0.999 bound. Not new.)

(LI=23 is FAIL with both settings, see above.)

## Active-slot mask (`active=`, job 11)

`MoeLayer(..., active=mask)` takes `tt.fused.common.active_tensor` (the decoder passes it through `with_active`). The mask page goes in as common arg A_ACT = 215, and routers and the MoE hub read it at the start.

For an inactive slot b:
- **Routers:** no top-k candidates for row b.
- **Hub:** no merge for row b. Its ido is set to 0..7 and its logits to 0, so the W scatter stays in range. Nothing goes into the union: no expert reads or work for it.
- **Output:** its hout row is don't-care.

Forced routes (`route_merge`) also leave inactive rows out of the union.

Unit test (`ACT=1,2,4,8`, B=32, RES_SELF; logs/job15.log). Program end in us, chip0. Active rows were bit-identical to the all-active run in every case: with the inactive rows' inputs copied from row 0 (a subset of the routes), and with their own inputs.

| active rows | union U (LI=0 / LI=8) | LI=0 end | LI=8 end |
|---|---|---|---|
| 32 (mask all ones = no mask, bit-identical) | | 625.5 | 658.7 |
| 1 | 8 / 8 | 114.7 | 109.8 |
| 2 | 16 / 16 | 137.8 | 143.7 |
| 4 | 31 / 30 | 195.9 | 191.3 |
| 8 | 56 / 60 | 287.9 | 311.6 |

Whole model (tests/run_res.py ACTIVE=n, B=32 trace, CTX 4096; logs/job15.log, job16.log):

| ACTIVE | traced step | HOST=300 loop |
|---|---|---|
| 32 | 41.18 ms | 37.54 ms |
| 8 | 33.89 ms | 32.90 ms |
| 4 | 31.48 ms | 31.17 ms |
| 2 | 29.41 ms | 29.50 ms |
| 1 | 28.24 ms | 28.65 ms |

- All HOST=300 loops ran OK.
- With `MOE_RT_STATIC=1`, the active rows' final hyper state and tokens are bit-identical to ACTIVE=32 for n = 1 and 2, after 30 traced + 300 host steps.
- With the default map the trajectories diverge. The union changes which expert core sums which expert, which is the batch dependence described above, and argmax amplifies it over the steps. So the mask itself is exact; batched equals solo only with the static map.

## Distributed top-8 merge (`MOE_TK_MERGE`, default 1, job 11)

Before, the routers' per-tile candidate lists (8 per row) went to the MoE hub, and the hub's two RISCs merged 16 rows each serially (~0.9 us per row; 14 us at B=32).

Now:
- Row b's candidates go to router b (ridx b; NOC coordinates in common args A_RTXY = 216..279).
- Router b merges its 8 lists (`topk_merge_send`, same keys and tie rule) and writes a 96 B record to the hub's staging area (cb_tk + 128 b): selected logits, ids, and the row's bitmap.
- The hub's NCRISC and BRISC collect the odd and even rows into ido, sel and the bitmaps (`topk_collect`, plain loads).

Inactive rows (active mask) send nothing; the hub waits for popcount(active rows < B) records.

Unit test, LI=0, RES_SELF, chip0 (logs/job22.log):
- Outputs are bit-identical to MOE_TK_MERGE=0 at B=1, 8 and 32, with and without the mask (ACT=1,2).
- B=32: top-k done 71.0 -> 63.2 us, W 83.3 -> 75.4 us. The hub collect takes 3.5 us; with volatile loads it took 7.6 us.
- B=1 and B=8: no change (within noise).
- ROUTES=text uses forced routes, which bypass the top-k, so whole-model ROUTES=text steps are unchanged (45.66 ms both).
