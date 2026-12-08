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

## Run 5632 (12-08): design settled, dump jobs prepared
Coordinator update 09:24 EST: go; every other caller of the dense op stays byte-for-byte (a parameter only the Flash dense
path sets); numerics first on real Q/K/V at 10 s and 15 s; timing pairs on blx04 only; no exabox job.

### Facts found
- Flash dense runs `ttnn.transformer.ring_joint_scaled_dot_product_attention` (attention_minimax_h3.py ~862, `elif self.use_ring`),
  kernel compute/ring_joint_sdpa.cpp -> `sdpa_ring_v2` -> `sdpa_inner_loop_step` (compute_streaming.hpp 905-1641).
- Kernel defines are set in ring_joint_sdpa_program_factory.cpp 2467-2508 from program_config fields (one line each, e.g.
  SDPA_MIN_BLOCKED_PACK_TILES at 2490): the switch = one program_config field + one define line, set only by Flash dense.
- Kernel text is tight: task 1501 hit "Program size (75872) too large for kernel config buffer (70688)" with profile marks;
  the small 9-tile SDPA call has 3,744 B of room. The lazy code must be compiled in only under the define.

### Design: speculate + redo (keeps the Phase 1 exp/matmul overlap)
- Lazy mode, K chunk after the first: Phase 1 exps subtract prev.max (stored max) with LREG13 lowered by 256*28 (the sparse
  kernel's shift, set after the Phase 1 `exp_packthread_tile_init<true, scale_fp32, InputClamping::None>()`); row sums go
  to cur.sum as today; `reduce_c_row_group` still writes cur.max = max(prev.max, chunk max).
- After the last q_subblock max: d = cur.max - prev.max into cb_exp_max_diff, PACK_DONE rendezvous, column-max reduce to
  one tile, PACK_DONE post + tensix_sync + poll + invalidate_l1_cache on UNPACK, `read_tile_value`, signed int16 compare
  with kLazyThrBits (code of sparse_ring_streaming.hpp S2b, 600-790, copied as is; threshold kept: task 767).
- Lazy confirmed: drain exps against prev.max; V matmul L1-accumulates onto prev.out in place; cur.sum folded onto
  prev.sum; cur.max dropped; no swap, no salad_correct_row, no sub_exp_first_col_blocks.
- Growth above the threshold: pop the speculative cb_qkt_im and cur.max tiles, rerun Phase 1 against cur.max, then
  today's Phase 2 (rescale). Loop shape `for (bool spec = lazy && !is_first_iter;; spec = false) {...}`.
- First K chunk: exps against cur.max with the shifted constant, so the whole state is scaled 2^-28 (cancels in out/sum).
- The Phase 2 init at L1472 (`exp_packthread_tile_init<EXP_APPROX_MODE>()`, alpha) stays unshifted.
- Still to verify in code before building: accumulator CB page counts in ring_joint_sdpa_program_factory.cpp (in-place
  L1 accumulation onto prev.out needs wr_ptr handling as sparse's `sdpa_pack_tile_ooo`/`cb_push_back_hold_wr_ptr`),
  cb_exp_max_diff capacity >= Sq_chunk_t, how sdpa_ring_v2 (2082-2834; step call 2665-2728, swap 2741) passes
  save_out_cb/save_max_cb, mirror_cb dual-write and reduce_trigger/overlap_first_half state on a redo.

### Dump jobs (first step of the continue order)
- Drivers here: run1511.sh, drive_flash1511.py (hook under T1511_DUMP_DIR only), prep1511.sh, blx04-submit.sh (template
  copy, names only), chain1511a.sh (one job a cell through chain_job, 600 s preemptable, at most 2 jobs),
  chain1511ab.sh (10 s cell, then 15 s cell). Tree copy /home/smarton/fasth3/data/t1511/tree-59c3debd2a7d over task
  1442's build.
- Dumps: /home/smarton/fasth3/data/t1511/dump (10 s, ex4s-n243-f6-e-s44) and dump15 (15 s, ex4s-n362-f6-e-s44):
  f{1,4}_b{00,23,46}/{q,k,v,out}_r0c{0..7}.pt (bf16, first 2 local heads, the 8 ring devices) + meta.json (program
  config, chunk sizes, logical_n, kernel config); DONE.json at the end. RESULT.txt / RESULT15.txt end with `CHAIN1511A DONE`.
- Next step once the dumps are there: CPU bf16 emulation of exact against lazy (through fasth3-cpu): max and mean error of
  the op output, share of K-chunk steps over the threshold (redo rate); stop if the error is above what the sparse rule gives.
