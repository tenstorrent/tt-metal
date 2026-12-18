# Decode design: one fused program per block (draft v1, lead)

Target: QB2, 4 Blackhole chips, 1x4 mesh, TP=4. Model math: [ARCH.md](ARCH.md) (from the fp32 reference work).
Floors: `tools/roofline.py`.

## Model shape that drives the design
40 blocks (from the 72-sublayer pattern): 32 GDP mixers (Gated DeltaProduct, 24 heads, k 128, v 64, 3 Householder
updates per token, fp32 state 24x64x128) and 8 sparse-MQA mixers (16 q heads x 256, 1 KV head, DSA indexer 4 heads x
128 top-2048); FFNs: 28 latent shortcut MoE (512 experts top-10, latent 768, expert hidden 4096, shared expert 4096),
4 dense squared-ReLU FFN (12288), 8 none. Residual: 3 streams x 3072 with per-sublayer read / write / retention
logits. LM head 262144 x 3072, logits fp32.

Per chip per decode step at batch 1, 32K (TP=4, bfp8 big weights): ~1.7-2.0 GB -> DRAM floor ~3.3-3.9 ms
(roofline.py prints the current number for the current dtype/sharding choices).

## Sharding (TP=4)
- GDP: 6 heads per chip. Fused input projection per chip [3072 -> q 768 | k 2304 | v 1152 | out-gate 384 | beta 18 |
  decay 6]; recurrence local per head; wo row-split [384 -> 3072] partial -> all-reduce.
- MQA: 4 q heads per chip; K/V (1 head, 256+256) and the indexer computed where needed (details in the MQA stage
  design); wo row-split partial -> all-reduce.
- Dense FFN: w1 column-split [3072 -> 3072/chip], squared-ReLU clamp, w2 row-split -> partial -> all-reduce.
- MoE: router gate column-split (128 experts/chip) + all-gather of the 512 scores; top-10 computed identically on
  every chip. Latent down-proj column-split (192/chip) + all-gather -> latent [768] on every chip. Every routed
  expert is split 4 ways along its hidden dim (w1 [768 -> 1024/chip], w2 [1024/chip -> 768]) so every chip reads
  exactly 1/4 of every selected expert whatever the routes (balanced at batch 1). Routed latent partial -> all-reduce
  (768) -> routed_expert_norm -> up-proj row-split by latent (192/chip) -> partial [3072]; shared expert w1
  column-split, w2 row-split -> partial; the two partials summed -> one all-reduce.
- Residual streams replicated on every chip (each chip applies the same reads/writes after the all-reduce).
- LM head column-split (65536 vocab/chip), device sampling over the split vocab.

## Program structure (per block, per chip)
Core roles inside one program:
- STREAMERs (~32-48 cores, placed next to the DRAM banks they read): run a table of matvec jobs
  `out[B, n_slice] = act[B, K] @ W[K, n_slice]` in the block's order. The reader (NCRISC) streams the job's weight
  slice from its DRAM bank into an L1 ring as early as space allows — all of a block's weights are activation
  independent except routed experts (which depend on the router, known early because the MoE is a *shortcut* MoE:
  it routes on the block's input streams, not on the mixer output). Compute (TRISC) waits for the job's activation
  (multicast into the streamer's activation CB by the producer, semaphore-signalled), multiplies, and the writer
  (BRISC) sends the output slice to the consumer core's L1 at the slice's offset and bumps the consumer's semaphore.
  Expert jobs take their weight address from the expert ids the router core multicasts.
- HUB core: wide-residual read (stream mix) + RMSNorm -> multicast normed activation to the streamers of the next
  job; wide-residual write after each all-reduce.
- Stage cores: GDP head cores (conv1d + l2norm + decay/beta + 3 Householder updates + o_norm + gate, state fp32 in
  DRAM, one core per head per chip), router core (scores gather, top-10, weights), MoE combine core, MQA cores
  (indexer scoring + top-k + KV gather + attention), CCL cores (fabric all-reduce / all-gather over the 1x4 line).
- Data handoff: producer NOC-writes into the consumer's CB space and increments the consumer's semaphore;
  consumer waits on the semaphore count, never on a barrier. CB ids reused by stage lifetime (64 max).

Floor of a block = max(its DRAM bytes / 512 GB/s, its non-overlappable critical path). With every activation-
independent weight prefetched, the critical path is: norm -> projection compute tail -> recurrence -> wo tail ->
all-reduce -> write/norm -> FFN tail -> all-reduce.

## Build order
1. Framework + streamer + hub + all-reduce, first on the dense-FFN sublayer (simplest), golden-tested.
2. GDP head stage; GDP block = mixer (+ dense FFN / MoE).
3. MoE (router, expert jobs, combine).
4. MQA (indexer, top-k, KV cache, attention).
5. LM head + device sampler; traced decode loop; generator + vLLM adapter.
6. Speed: per-stage timestamps vs floors; then merge blocks per program where the boundary costs.

Prefill: ttnn ops (compute-bound; fused only where boundaries cost), writing KV/indexer caches and GDP states in
the decode layout.

## Shared helpers and the prefill stage API (lead, v1)
- `tt/ckpt.py`: block table (`blocks()` -> Block(idx, mixer, ffn, mixer_sub, ffn_sub)), `linear(name)` (deployed
  fp8-rounded where a qscale exists), `mxfp4(name)` (dequantized experts), `vec(name)`, `raw(name)`; cache root
  `ckpt.CACHE` (/home/ttuser/bringup-nemochonk-claude/cache) for converted device tensors.
- Model-level prefill loop (lead, `tt/prefill.py`), per block, TP=4 with residual streams replicated:
  `h = norm(read(X))`; MoE blocks also `u = norm(read_shortcut(X))` (same X);
  `y = all_reduce(mixer_prefill(...h...))`; `X = write(X, y)`; `g = norm(read(X))`;
  `z = all_reduce(ffn_prefill(g, u))`; `X = write(X, z)`.
  Stage prefill functions take replicated bf16 activations `[1, 1, T, 3072]` (T a multiple of 32, padded rows
  masked by the caller's slicing) and return the per-chip **partial** `[1, 1, T, 3072]` before the all-reduce (the
  lead's loop does the all-reduce), updating their own caches/states in place:
  - GDP: `gdp_prefill(w, h, state, slot, start_pos)`; state = conv + fp32 recurrent state for decode.
  - MQA: `mqa_prefill(w, h, caches, page_table_row, start_pos)`.
  - MoE: `moe_prefill(w, g, u)` (routed + shared partials summed; the routed latent all-reduce is internal).
  - Weight prep per stage: `prepare_<stage>_weights(mesh, block) -> w` (cached on disk).
- Cache/state allocation (lead's `tt/model.py` calls these):
  `allocate_gdp_state(mesh, gdp_blocks, max_slots) -> {block_idx: state}` and
  `allocate_mqa_caches(mesh, mqa_blocks, num_kv_blocks, block_size) -> {block_idx: caches}`; the per-block object
  is what `gdp_prefill` / `mqa_prefill` and the decode stages receive. Prefill gets `n_valid` (rows beyond it are
  padding and must not touch state or caches).

## DRAM budget per chip (34.26 GB) and the KV layout (decided 05:30Z)
- Weights: routed experts bfp8 23.96 GB (one copy, shared by prefill and decode), other MoE 0.44 GB, GDP/MQA/dense/
  LM head ~2.5 GB, embedding (bf16, replicated for on-device lookup) 1.6 GB: ~28.5 GB.
- MQA KV + DSA indexer keys are sharded by SEQUENCE: vLLM block_size 128, chip c holds positions [32c, 32c+32) of
  every block (one 32-row tile per block per chip). 2.3 KB/token/chip -> ~1.3M tokens in ~3 GB, so the 1M context
  fits at batch 1. Replicated caches (9.3 KB/token/chip) would cap the pool at ~0.5M tokens.
  Decode: per-chip indexer scores over own positions, global top-2048 merge, per-chip partial attention over the
  selected positions it holds, flash-decoding combine across chips inside the fused program.
- MoE gate (router) and latent down projection: output-column split per chip + in-program all-gather (decode reads
  ~2 MB instead of 7.9 MB per MoE block).

## L1 contract between prefill and decode (lead decision, 11:00Z)
Prefill and decode share one process in serving; the decode step's resident L1 buffers (hub residual state X/Z,
landings, shared CCL/gather staging, prefetch rings) persist for the trace's lifetime, and tt-metal refuses any
program whose static circular buffers overlap an allocated L1 buffer.
- Decode residents live in the top 320 KB of every core's L1 (on any core: residents + prefetch ring ≤ 320 KB).
- Every prefill program (generic_op kernels and the ttnn ops we configure) keeps its static CBs below
  L1_top - 320 KB on every core it uses. Tests of prefill kernels must run with a DecodeStep built in the same
  process (or assert the CB end address) so a regression fails in the test, not in serving.
Why 320 KB: hub state + landings + shared staging measure ~244 KB at B=16; the rest is margin for the prefetch
ring on streamer cores (sized to fit, measured gain at 8-16 blocks).
