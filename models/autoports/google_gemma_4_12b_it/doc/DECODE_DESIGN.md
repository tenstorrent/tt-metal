# Fused decode layer: design (v1)

One program per decoder layer (48 programs, built once, replayed in the decode trace), plus one LM-head program.
Everything below is per chip (one Blackhole, logical worker grid 11x10 = 110 cores, 8 DRAM banks).

## Measured inputs (scripts/probe/, 2026-12-18)
- DRAM read: 16 readers, two per bank next to it (`get_optimal_dram_bank_to_logical_worker_assignment(NOC_0)` core
  and the core below it), NOC0, 4-16 KB reads, 2-4 in flight: **~500 GB/s** (98% of 512). 8 such readers: 443 GB/s.
  Readers spread over the grid or 20+ readers: 340-360 GB/s. NOC1 readers: 190-265 GB/s.
- ttnn.matmul cannot use DRAM width-sharded weights (wrong results / TT_FATAL), so weights are DRAM interleaved
  (tt/weights.py); with N tiles a multiple of 8, bank b holds columns n = b mod 8 contiguously per K row.

## Floors (bfp8 weights 1.0625 B/elem, KV bfp8)
Per sliding layer 224.1M weights (238 MB), per full layer 241.8M (257 MB), LM head 1006.6M (1.07 GB).
Step floor at b1 ctx 32K: weights 12.65 GB + KV 0.46 GB = 13.1 GB / 512 GB/s = 25.6 ms.

## Roles
- **M cores** (16): the 8 bank-optimal workers and their y+1 neighbours (columns 0 and 7). Weight streaming
  matmuls (QKV, O, gate/up, down, LM head). M core (bank b, half h) owns the output columns n = b + 8j, j in half h
  of every matmul (bank-strided ownership; QKV q/k/v and gate/up are separate tensors, streamed back to back).
  Its NCRISC streams its weight columns for the whole layer [q|k|v|o|gate,up interleaved per K row|down] into one
  ring CB and never waits on anything but ring space, so weights prefetch through every dependency stall.
- **A cores** (the other 94): attention stage (see contract below).

## Data per M core (TH = 16 activation rows = users, tiles [16,32] bf16 = 1 KB)
xn (120 tiles, normalised input, all cores) -> QKV matmul -> q/k/v tiles to H cores -> attention ->
attn (128|256 tiles, rows = users, cols = head*hd) -> O matmul (own 7-8 cols) -> partial sum of squares ->
all-gather partials -> h_slice = x_slice + o*s*w_post -> partials -> s_pf -> hn slice -> all-gather hn (120) ->
gate/up -> act = gelu_tanh(g)*u (30 own tiles) -> all-gather act (480) -> down (own 7-8 cols) -> partials ->
x_next slice = (h + y*s*w_ff)*layer_scalar -> partials -> xn_next slice -> all-gather xn (next layer's input).
Residual slices (x, h) stay on their owner, fp32.

## Attention stage contract (A cores)
Inputs, per layer launch:
- Raw head tiles from M cores into L1 buffers on H cores (addresses from persistent L1 tensors, host-known):
  q head h (16 heads), k head g, v head g (sliding: 8 each; full: one k head, V is derived from it). Each head buffer
  holds hd/32 tiles [16, 32] bf16 in head-dim order; M cores send single tiles and increment the H core's semaphore
  `SEM_QKV` (one increment per tile; the H core waits for hd/32).
- positions int32 [32] (row b = user b, -1 = inactive) and page tables int32 per group, persistent device tensors
  written by the generator; KV cache tensors of the layer (INTERFACE.md); q_norm/k_norm weights; RoPE tables.
Work: q/k norms with weights, v norm without, RoPE (sliding: all 256 dims, pairs i,i+128; full: dims [0,64) and
[256,320), pairs i,i+256, the rest identity), K/V rows of every active user written into the paged bfp8 cache at its
position, then flash-decode attention per (user, kv group) over positions (pos-1024, pos] (sliding) or [0, pos]
(full), scale 1.0, no softcap, split over chunks on many cores and reduced.
Output: the attention output rows written into the M cores' `attn` buffer (same L1 address on all 16 M cores;
[16 rows = users, n_heads*hd] as row-major sequence of [16,32] tiles), then `SEM_ATTN` incremented on every M core
once per finished output unit; M cores wait for the count the host computes.
