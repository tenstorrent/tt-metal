# Design: Qwen4-35B-A3B on p300 (1x2 Blackhole, TP=2)

## Parallelism
TP=2 over the two chips of one p300 card (mesh 1x2). Per chip:
- GDN (30 layers): 8 of 16 qk heads, 16 of 32 v heads (chip c owns qk heads 8c..8c+7, v heads 16c..16c+15).
  in_proj_qkv / in_proj_z / in_proj_a / in_proj_b column-parallel by head, conv1d channels local, out_proj row-parallel.
- QSA (10 layers): 8 of 16 q heads (with their output gates), 1 of 2 kv heads, o_proj row-parallel.
  Indexer (q 4x128 + k 128) replicated on both chips (both need the same top-k selection).
- MoE: every expert tensor-parallel on its intermediate dim (512 -> 256 per chip): gate/up column-parallel,
  down row-parallel. Balanced at batch 1 (expert parallel would put 8 routed experts unevenly on 2 chips).
  Router and shared-expert gate replicated.
- Hyper-connection (4 streams x 2048) state replicated on both chips; HC weights replicated.
- Two all-reduces of [B, 2048] per layer (attention out, MoE out).
- LM head column-parallel (vocab split), embedding and n-gram tables on host.

## Decode: one program per layer (fused)
All 110 worker cores (11x10). Every core prefetches its slice of the layer's activation-independent weights into L1 at
program start, in stage order; compute stages run as their activations arrive, so the layer is DRAM-bound plus the
dependent tail. Routed-expert weights are read after the router. Stage epilogues run on the cores that own the
matching columns (HC gating on the cores owning hidden-column tile j of all 4 streams; GDN on one core per v-head).
Activations are full 32x32 tiles with users in rows: one kernel serves batch 1..32 (FPU is ~6x faster than the weight
stream even with 32-row tiles at batch 1).

GDN layer stages (per chip): attn HC mix (norm sums -> hub -> down proj partials -> hub -> silu/inject -> up proj ->
sigmoid gate -> gated mean) -> qkvz+ab proj (all cores) -> GDN core per v-head (conv1d+state, silu, l2norm, gates,
delta-rule recurrence on fp32 state, gated RMSNorm x silu(z)) -> out_proj (row-parallel) -> all-reduce -> HC combine ->
mlp HC mix -> router (+shared gate) -> top-8 -> experts (union of the batch's experts, per-row weights) ->
all-reduce -> HC combine -> hyper state out.

## Persistent state formats (per chip; decode batch row == state slot, 32 slots)
- Hyper state between layers: [32, 8192] bf16 TILE (replicated on both chips).
- GDN recurrent state per layer: [32 slots, 16 local v-heads, 128(k), 128(v)] fp32 TILE (16 tiles per slot-head,
  contiguous).
- GDN conv state per layer: [3, 32 slots, 4096 local channels] bf16 TILE; index 0 = oldest (t-3), 2 = newest (t-1).
  Local channel order: q (8 heads x 128), k (8 x 128), v (16 x 128).
- QSA (per layer, per chip; paged, block_size 64, page table [32 users, max_blocks] shared by all QSA layers):
  K cache [num_blocks, 1 (local kv head), 64, 256] bf16 (post k_norm, post RoPE); V cache same shape (raw v).
  Indexer raw keys [num_blocks, 1, 64, 128] bf16 (pre-norm, pre-RoPE; replicated on both chips).
  Indexer compressed keys [num_blocks, 1, 16, 128] bf16: block b of 64 tokens holds compressed keys 16b..16b+15
  (mean of 4 raw keys -> rmsnorm(1+w) -> RoPE at position 4*i), written when the 4th token of a group arrives.
- PLE (layer 1): conv state [9, 32 slots, 8192] bf16 TILE (oldest first, normed gated value); n-gram context (last 2
  token ids) kept on host per slot.

## Weight formats (per chip, TILE, DRAM interleaved; [K, N] = W^T; both prefill and decode read these)
- HC (attn_ and mlp_hyper_connection, and the final mixer): nw [32, 8192] bf16 with row 0 = 1 + hc_norm.weight
  (rows 1..31 zero); Wd [8192, 288] bfp8 = [input_mix_weight_down^T (256) | block_inject_weight^T (4) | 0 (28)];
  Wu [256, 8192] bfp8 = input_mix_weight_up^T.
- GDN: Wqkvzab [2048, 6176] bfp8 local columns q(1024) | k(1024) | v(2048) | z(2048) | b(16) | a(16);
  conv weight local [4096, 4] (q, k, v local channels); A_log, dt_bias local [16]; norm.weight [128];
  Wout [2048 (local v heads x 128), 2048] bfp8 (row-parallel, partial sums).
- QSA: Wqkvi [2048, 5248] bfp8 local columns q+gate (8 heads x [q 256 | gate 256] = 4096) | k (256) | v (256) |
  indexer q (512) + k (128) (replicated); q_norm, k_norm [256], indexer q/k layernorm [128]; Wo [2048 (8 x 256), 2048]
  bfp8 row-parallel.
- MoE: router Wr [2048, 288] bf16 = [gate.weight^T (256) | shared_expert_gate^T (1) | 0]; shared Wsgu [2048, 512]
  bfp8 = [gate_proj^T local 256 | up_proj^T local 256], Wsd [256, 2048] bfp8 local rows of down_proj^T;
  experts Wegu [256, 2048, 512] bfp8 (per expert [gate local 256 | up local 256]), Wed [256, 256, 2048] bfp8.
  Chip c's local intermediate slice = [256c, 256c+256).
- LM head [2048, 124160] bfp8 per chip (vocab split, chip c = vocab [124160c, 124160(c+1))); final mixer as HC.


## Prefill
ttnn ops (large matmuls are FPU-bound and amortize weights; program boundaries cost little relative to compute at
long chunks); GDN by ttnn chunk_gated_delta_rule; writes the decode state formats above.
