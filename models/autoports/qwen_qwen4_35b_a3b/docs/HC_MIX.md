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
