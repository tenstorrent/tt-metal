# t1511: lazy rescale in the dense ring SDPA kernel (notes)

## Step 1: when the sparse kernel skips the rescale (sparse_ring_streaming.hpp)
- S2 reduces each member's row max of the K piece. The step rescales (S3 alpha exp + S4 `salad_correct_fused`) only if some
  initialised row's max grew by more than `kLazyThrRaw = 16 ln2 / scale` raw logit units (growth compared as bf16 bits,
  signed int16 compare against `kLazyThrBits`). Otherwise the stored max stays and S5 subtracts it.
- Error it allows: the exp input (score - stored max) * scale is <= 16 ln2, so P <= 2^16. The fast exp saturates 0.72
  above its max, so S5 lowers LREG13 by 256 * kExpOctaves (28): P is scaled by exactly 2^-28 (cancelled at normalisation,
  exact in bf16/fp32), saturation moves to 28 ln2 + 0.72. A rescale rounds the Float32 slots to bf16 (16-bit DEST), so the
  threshold makes rescales rare (a row's first steps). No other error: lazy steps are mathematically exact.
- The growth value is read with `read_tile_value` after a PACK_DONE semaphore + `tensix_sync` (one pack->unpack sync a step).

## Step 2: why the dense port is not a switch inside the kernel (compute_streaming.hpp, 59c3debd2a7d)
1. Decision point. Dense Phase 1 pipelines per q_subblock: Q@KT(i) overlaps exp(i-1). The max reduce (`reduce_c_row_group`)
   and the exp are per q_subblock; the exp needs the final max. A per-step flag needs a pack->unpack sync after each
   q_subblock's max (inside the overlap), or a Q-chunk-wide max pass before any exp (loses the overlap).
2. What the rescale step is. `salad_correct_row` = `salad_correct_fused`: prev.out * alpha (bcast cols) L1-accumulated onto
   cur.out (where the V matmul packed this chunk), prev.sum * alpha onto cur.sum, then `pop_front(prev.out)`. A lazy skip
   saves only the multiply; the prev.out + cur.out pass stays unless the V matmul accumulates straight onto prev.out.
   The sparse kernel can skip the whole pass because P@V accumulates onto the running out slots; the dense kernel
   ping-pongs prev/cur CBs (`std::swap(prev, cur)` at the end of each K chunk, prev.out consumed row by row).
3. Granularity. Max/exp: qkt_subblock_h rows. Correction: qktv_h rows (V row group). Mixed lazy/non-lazy groups would leave
   out in two CBs, so the skip is only free when the decision is Q-chunk-wide (swap skipped, V matmul packs onto prev.out,
   cur.sum accumulates onto prev.sum). That changes the CB reserve/push contract of out_cb/prev.out/cur.out/sum for every
   caller (sdpa_standard_v2, sdpa_ring_v2, sdpa_inner_loop_step x2) and the first-iteration path.
4. Exp constant. Dense Phase 1 and Phase 2 both call `exp_packthread_tile_init`; the LREG13 shift must be applied after
   each init on the PACK thread, in lazy mode only (switch off = bit-equal).
5. Real-input CPU numerics need real Q/K/V dumps of the Flash forward; none is on disk (data/ has only embeddings and
   profile dirs). The op's CPU-side numerics is a bf16 emulation of the algorithm; it equals the sparse kernel's argument
   (lazy steps exact, rescale rounds to bf16) and was not run here.

## Status
Nothing built, nothing on a device, nothing landed. Estimated work for a correct port: CB-contract change in the dense
kernel (point 3), a per-Q-chunk growth sync (point 1), JIT iteration on blx04 (hangs likely), then the picture rows.
Gain bound (task 1501): 0.65 s (10 s clip), 1.4 s (15 s clip); the real gain is below it by the prev+cur combine pass
and the sync, not measurable without the kernel.
