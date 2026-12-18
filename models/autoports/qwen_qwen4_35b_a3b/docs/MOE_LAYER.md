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

## Next steps
1. HC mix chain (~50 us at B=1): shared with the attention half (hc_mix.hpp, owned elsewhere). Overlapping
   hub_down with the leaders' sums, or putting the down-proj partial sums on more cores, is the biggest win for both
   halves.
2. Prefetch the first routed expert blocks speculatively? Not possible without routing. Instead, start the router
   on partial x: router quarter q only needs xm tiles 16q..16q+15.
3. B=32: routing takes ~60 us after xm (router 26 us at B=32); streams run at ~380 GB/s.
