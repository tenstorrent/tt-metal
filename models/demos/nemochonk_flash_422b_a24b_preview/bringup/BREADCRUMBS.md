# Breadcrumbs: nemochonk_flash_422b_a24b_preview

## C.linear_dense.attn_norm (2026-12-18)

- `tt/norm.py:TtWideRead`: wide-residual read + RMSNorm. The stream mix runs in fp32 on the chip's [640, 3 x 1408]
  residual slice (typecast, slice per stream, multiply by the fp32 scalar sigmoid(read_logit_s), add). It is cast to
  bf16, all_gathered over axis 1 to [640, 5632], and normalised with `ttnn.rms_norm` (eps from config, HiFi4 + fp32
  acc). The output is identical on the 4 TP chips of an SP row.
- The norm weight is a TILE [1, 1, 1, 5632] bf16 tensor. With a ROW_MAJOR [1, 1, 176, 32] gamma, rms_norm stays on
  its whole-row kernel, which needs 1.65 MB of L1 and fails at H = 5632. TILE gamma enables the streaming
  large-tensor kernel.
- `tt/layout.py`: the harness boundary. `residual_to_device` maps the reference [T*3, H] layout to per-chip
  [1, 1, 640, 3 x 1408] (SP rows by (p / 640) % 8, stream-major column blocks). `full_row_to_host` reads TP column 0's
  copy back in chunk order.
- `bringup/hooks.py:_READS` also maps ffn_norm and shortcut_norm to the same module, with the FFN prefix taken from
  `block_sublayer_indices`. Those mappings are untested until their own tasks.
- Settings: `NORM_FIDELITY` (HiFi4) and `NORM_FP32_ACC` (True), both listed in MAX_PRECISION.
- Gate: pcc 0.999996, rel vs CPU 0.0025 (limit 0.0067), auto_margin_min 2.71, 12 ttnn ops, host FLOPs 0.
- Re-run: `bfw job check --task C.linear_dense.attn_norm --gate-only`.

## C.linear_dense.attention (2026-12-18)

- `tt/gdp.py:TtGdpAttention`: Gated DeltaProduct attention, SP 8 x TP 4 (10 heads per column). One fused linear
  [q | k | v | gate] (k / v channels reordered at load to (householder j, head, dim)), one fp32 linear for decay / beta
  (3 x 32-wide blocks, decay weights on j = 0 only, so g = 0 on j > 0), `qkv_causal_conv1d_silu` with the served
  conv_state on the first SP row and the previous row's last 3 pre-conv rows elsewhere (last tile row all_gathered
  over axis 0, picked by `ttnn.embedding`). Each token becomes 3 delta-rule steps (row 3t + j; q repeated, only step
  3t + 2's output kept) via a ROW_MAJOR reshape [T, 3W] -> [3T, W].
- SP: the qwen36 fold (v' = [0 | v] from [I | 0]), `chain_affine_transforms` over the rows' bf16 [A - I | B] from
  the served gdp_state (op layout [K, V] = the reference's transposed), o = O0 + U S_entry.
- `GDP_SCAN=chunk` (default): `chunk_gated_delta_rule` runs every 32-step chunk as its own sequence (batch of chunks,
  in groups of grid / 10 because the phased scan needs a core per head), the per-chunk transforms are composed by a
  Hillis-Steele scan of matmuls with fp32 operands split into bf16 hi + lo (exact). Why: the op's own chunk-to-chunk
  carry shrinks the state ~2^-11 per chunk (synthetic g = 0: A coef 0.972 after 60 chunks, 1.0002 after 1); on the
  golden that left non-decaying heads (g ~ 0) 5-16 % low after one 5120 chunk. `GDP_SCAN=row` = one op call per row.
  q / k are L2-normalised on the device (exact hi / lo head sums) and fed rank-4; no measurable change vs the op's
  in-kernel norm.
- Residual: the op's per-chunk transforms are off 0.4 % rel vs fp64 on their own inputs (prep at TF32); after one
  chunk the state is rel 0.044 vs golden, heads 13 / 17 / 26 (g ~ 0) coef 0.96 / 0.92 / 0.94. Watch the ladder's
  gdp_state; a fix is a fork of the op's prep (exact intra-chunk matmuls).
- Gate: pcc 0.99993, rel vs CPU 0.0117 (limit 0.040), bias -0.0009, auto_margin_min 2.63, 281 ttnn ops, host FLOPs 0,
  deterministic. (One op call per row: rel 0.0205, bias -0.0037, margin 1.08.)
- Not done: pad rows (actual_end: beta / g = 0), starts not a multiple of 640 (asserted), slots (one state on the
  module, `TtGdpState`, `state.to_torch()` in the reference layout).
- Re-run: `bfw job check --task C.linear_dense.attention --gate-only`.

## C.linear_dense.attn_residual (2026-12-18)

- `tt/residual.py:TtWideWrite`: the wide-residual write. out_s = stream_s * retention_s + u * write_s. It runs in fp32
  on the chip's [640, 3 x 1408] residual and its [640, 1408] column-split sublayer output: typecast, then per stream a
  slice, two scalar multiplies and an add, then concat and a cast to bf16. retention_s = 1 - max_forget *
  sigmoid(-retention_logit_s) and write_s = 2 sigmoid(write_logit_s) are fp32 Python scalars computed at load time.
  There is no collective.
- `tt/layout.py`: adds `col_split_to_device` (u in the attention's output layout) and `residual_to_host` (the
  inverse of `residual_to_device`). `bringup/hooks.py:_WRITES` / `_WriteBoundary` also map the dense layer's
  ffn_residual (ffn_connection under the FFN prefix). That mapping is untested until its task. MoE ffn_residual raises.
- Gate: pcc 0.999998, rel vs CPU 0.0017 (limit 0.0048), auto_margin_min 2.91, 16 ttnn ops, host FLOPs 0,
  deterministic.
- Re-run: `bfw job check --task C.linear_dense.attn_residual --gate-only`.

## C.linear_dense.mlp (2026-12-18)

- `tt/mlp.py:TtDenseMlp`: the dense clamped-ReLU^2 MLP. Its input is ffn_norm's full row [640, 5632], replicated over
  TP. w1 [22528, 5632] is column-parallel (5632 intermediate per TP column) and w2 is row-parallel on the same slice,
  both bfp8. The steps: linear (fp32 out), then x 1/16, accurate `ttnn.tanh`, x 16 in fp32, then typecast to bf16,
  relu and square. The second linear gives an fp32 partial [640, 5632], which a reduce_scatter over axis 1 (fp32)
  turns into [640, 1408], then a cast to bf16. The output is the column split that ffn_residual reads.
- `bringup/hooks.py`: step "mlp" goes through `_RowBoundary` (full_row_to_device -> module -> col_split_to_host).
  Weights are `layers.{fi}.ffn.ffn.w{1,2}.weight` (fi from block_sublayer_indices). The hook asserts a dense layer.
- Settings: `MLP_FIDELITY` (HiFi4) and `MLP_FP32_ACC` (True), both in MAX_PRECISION.
- Gate: pcc 0.99998, rel vs CPU 0.0057 (limit 0.0109), worst row 0.0087, bias -0.0002, auto_margin_min 1.92. The
  second inputs (layer4 / mixed / small / big) are at rel 0.0057-0.0072. 10 ttnn ops, host FLOPs 0, deterministic.
- Re-run: `bfw job check --task C.linear_dense.mlp --gate-only`.

## Reference re-check after render-tests (2026-12-18)

- render-tests failed all 70 frozen tests with the CPU reference as the module. Each one failed with
  `FileNotFoundError: golden not generated: .../goldens/nemochonk_flash_422b_a24b_preview/e6f023c762a438d9/s10240_c5120`.
  The cause: overseer commit c2a1850c (the indexer writes `ctx.extra['index_scores']`) changed `reference/model.py`.
  That changed `reference_sha256`, which moved the golden key from 620edd79bcef2f48 to e6f023c762a438d9. Only
  `key.json` was ever written under the new key, so no goldens exist for it.
- The reference itself was not wrong, so the code is unchanged. R.1 / R.2 / R.3 pass. The G.s5120 / G.s10240 /
  G.s56320 goldens have to be regenerated under the new key before render-tests runs again.
- Re-run: `bfw tasks run R.1 R.2 R.3`.

## C.dsa_moe.indexer (2026-12-18)

- `tt/indexer.py:TtDsaIndexer`: the NoPE DSA indexer (8 heads x 128, top-2048). Keys: k = layer_norm(x wk^T) (fp32
  linear + norm, then bf16) for the SP row's 640 rows, identical on the 4 TP chips. They are written by
  `update_padded_kv_cache` (cluster_axis 0, kv_actual_global = start) into the served index_key cache: bf16 TILE,
  ND-sharded [1, 1, 32, 128] ROUND_ROBIN_1D, `[slots, 1, 7040, 128]` per chip, TP-replicated. Local row l of SP row r
  holds position (l / 640) 5120 + 640 r + l % 640.
- Prefix: the slot's first C x 640 rows (C = ceil(end / 5120)) are sliced to DRAM interleaved, all_gathered over
  axis 0 and permuted [8, C, 640, 128] -> [C, 8, 640, 128], so key column = absolute position.
- Queries: mesh_partition (axis 1) gives the chip 160 rows. Then layer_norm, wq_b (bf16 out), and w = x weights_proj^T
  with the 128^-0.5 8^-0.5 scale folded in (fp32). Scores are 8 per-head matmuls (HiFi4, fp32 acc) + relu + fp32
  multiply-add. Not `indexer_score_dsa`, which sums heads in bf16.
- Causal mask: key position > query position -> -inf (`ttnn.gt` of a load-time key position row against per-chip
  query offsets for the 8 rotations m = (start / 640) % 8, + start; `ttnn.where`). Then bf16, ROW_MAJOR and
  `topk_large_indices(k=2048)`. -inf columns come out as the 0xFFFFFFFF tail, so rows p < 2048 keep exactly their
  p + 1 causal keys. Out: [1, 1, 160, 2048] uint32 per chip, in descending score order (not ascending like the
  reference).
- `bringup/hooks.py:_IndexerBoundary`: `load_state(state_prefix, start)` uploads index_key [0, start) block-cyclic
  (reset at start 0). `tt/indexer.py:topk_to_host` concatenates the shards on the host, with no device gather of
  int32 ROW_MAJOR (known issue). `index_key_to_torch(n)` reads the cache back in natural order.
- `INDEXER_WEIGHT_DTYPE` = bfloat16 (wq_b / wk / weights_proj). With bfp8 the layer0 probe failed: worst row 0.913 <
  0.925; a CPU emulation gave 0.921. bfp8 on any one of the three alone gives 0.924-0.933. With bf16 the CPU model
  gives 0.958 and the device 0.977. Also `INDEXER_FIDELITY` HiFi4 and `INDEXER_FP32_ACC` True. All three are in
  MAX_PRECISION.
- Gate: topk_overlap 0.99773, vs CPU 0.99805 (worst row 0.9927), chunk0 0.99931, layer0 0.99784 / worst 0.977,
  auto_margin_min 3.27, 66 ttnn ops, host FLOPs 0, deterministic.
- Not done: actual_end (pad keys masked at or past end, zero_padded_kv_cache); slot selection (module.slot = 0);
  starts not a multiple of 640 (asserted). For starts not a multiple of 5120, update_padded_kv_cache's offset math
  has not been checked against the gather's layout. The prefix gather reallocates each call (no persistent buffer).
- Re-run: `bfw job check --task C.dsa_moe.indexer --gate-only`.

## C.dsa_moe.attention (2026-12-18)

- `tt/dsa_attention.py:TtDsaAttention`: the NoPE sparse MQA (32 heads x 256, one shared K / V head of 256, scale
  1/16). K = x wk^T and V = x wv^T (bf16) for the SP row's 640 rows, identical on the 4 TP chips. They are typecast
  to bfp8 and written by `update_padded_kv_cache` (cluster_axis 0, kv_actual_global = start) into the served key /
  value caches: bfp8 TILE, ND-sharded [1, 1, 32, 256] ROUND_ROBIN_1D, `[slots, 1, 7040, 256]` per chip, the same
  block-cyclic layout as the indexer's index_key.
- Prefix: the first C x 640 cache rows (C = ceil(end / 5120)) are sliced, cast to bf16 and packed [v | k] (512 wide).
  They are all_gathered over axis 0, permuted to natural order and converted to ROW_MAJOR. That gives one table, with
  row = absolute position.
- Ids: the chip's top-k [1, 1, 160, 2048] uint32 (the indexer's output layout) goes to TILE and is cast to fp32. Pads
  are ids >= L or < 0, so both the 0xFFFFFFFF sentinel and -1 count. A pad becomes id 0 plus a -1e9 additive score
  mask. Per block of `DSA_ROW_BLOCK` (32) rows: `ttnn.embedding` gathers [32, 2048, 512], then a batched
  `matmul(q [1, b, 32, 256], k, transpose_b)` in fp32, x 1/16, + mask, fp32 `ttnn.softmax`, bf16 probabilities,
  `matmul` with v. The rows are all_gathered over axis 1 to [640, 8192], then multiplied by wo, which is
  column-parallel over the output hidden ([8192, 1408] per column). No collective after it.
- Not sparse_sdpa: the stock op keeps its running state in bf16 with an approximate exp (known issue), and this
  tt-metal has no sdpa fork. The gather path is exact up to bf16 operands.
- Boundary: `bringup/hooks.py:_SparseAttnBoundary`. `tt/dsa_attention.py:topk_to_device` maps the reference [T, 2048]
  (-1 pads) to the per-chip uint32 layout. `load_state(state_prefix, start)` uploads key / value [0, start)
  block-cyclic, and start 0 resets. `cache_to_torch(name, n)` reads a cache back in natural order (not used by the
  gate yet).
- Settings: `DSA_FIDELITY` (HiFi4) and `DSA_FP32_ACC` (True), both in MAX_PRECISION, plus `DSA_ROW_BLOCK` (32).
  Weights are bfp8.
- Gate: pcc 0.99991, rel vs CPU 0.0133 (limit 0.0237), worst row 0.026, ratio [0.9941, 1.0098], bias +0.0009.
  chunk0 / mixed / small / big rel 0.0149 / 0.0140 / 0.0143 / 0.0151 (limit 0.03). auto_margin_min 1.41, 112 ttnn
  ops, host FLOPs 0, deterministic.
- Not done: actual_end (`valid_global`, `zero_padded_kv_cache` pad_align 32); slot selection (module.slot = 0);
  starts that are not a multiple of 640 (asserted). The prefix gather and the K / V gathers allocate on every call
  (no persistent buffers). Each block gathers 64 MB of K / V per chip, so a perf follow-up is sparse_sdpa with a
  high-precision fork.
- Re-run: `bfw job check --task C.dsa_moe.attention --gate-only`.

## C.dsa_moe.router (2026-12-18)

- `tt/router.py:TtRouter`: the sigmoid noaux_tc router on shortcut_norm's full row [640, 5632] (the same on the 4 TP
  chips of an SP row). The steps are `ttnn.linear` with the replicated gate [5632, 512] (fp32 out, HiFi4, fp32 acc),
  then `ttnn.sigmoid` (accurate) for the scores and `ttnn.add` of the fp32 router_biases [1, 512] (logit space) for
  the keys. `ttnn.topk` k 10 runs on the fp32 keys and gives uint32 ids. Then `ttnn.gather` of the scores at the ids,
  `ttnn.sum`, and divide by (sum / 3.16). There are 8 ttnn ops and no collective.
- Out: (ids [1, 1, 640, 10] uint32, weights [1, 1, 640, 10] fp32), TILE, the same on every TP chip of a row. These
  are what the dispatch should read. The plan says uint16 ids / bf16 weights for dispatch, so the experts task
  typecasts as its ops need. `router_to_host` builds the reference's dense [T, 512] form only at the boundary
  (`bringup/hooks.py:_RouterBoundary`).
- Not moe_grouped_topk: it sorts TF32 keys (known issue). The layer-3 bias is already centred (mean ~0, range
  -1.31..1.66), and the median 10th/11th key gap is 0.012.
- `ROUTER_WEIGHT_DTYPE` = bfloat16. A CPU model on the layer-3 golden gives a mean selection overlap of 0.9949 with a
  bfp8 gate, against the 0.995 gate (fp32 gate 0.9992, bf16 logits 0.9855). `ROUTER_FIDELITY` is HiFi4 and
  `ROUTER_FP32_ACC` is True. All three are in MAX_PRECISION.
- Gate: pcc 0.999792. Vs CPU: overlap 0.99981, matched rel 6.5e-5, rowsum err 3.6e-7. Vs golden: overlap 0.99906,
  rel 0.0017. layer4 overlap 0.99961 and mixed overlap 0.99961. auto_margin_min 3.00, host FLOPs 0, deterministic.
- Re-run: `bfw job check --task C.dsa_moe.router --gate-only`.

## C.dsa_moe.latent_down (2026-12-18)

- `tt/latent.py:TtLatentDown`: one `ttnn.linear` of shortcut_norm's full row [640, 5632] with the replicated
  down_proj^T [5632, 1536] (HiFi4, fp32 acc, bf16 out). Out: the full latent row [1, 1, 640, 1536] bf16, the same on
  the 4 TP chips of an SP row, with no collective. This is the input the experts' dispatch reads.
- Boundary: `bringup/hooks.py:_FullRowBoundary` (full row in, `layout.full_row_to_host` out). Weight key is
  `layers.<attn sublayer>.routed_expert_down_proj.weight`. The linear_moe latent_down uses the same module.
- Settings: `LATENT_FIDELITY` (HiFi4), `LATENT_FP32_ACC` (True), `LATENT_WEIGHT_DTYPE` (default bfloat8_b, MAX_PRECISION
  bfloat16). The component gate models bf16 weights for an `op` step (`op` is not in tests.bfp8_kinds), giving a rel
  limit of 0.0033. With bfp8 weights the device scored rel 0.0052 (column 192 0.024 > 0.0133) and failed,
  auto_margin_min 0.56. With bf16 weights it passes. latent_up (also an `op` step) will hit the same limit.
- Gate (bf16 weight): pcc 0.9999977. vs CPU rel 0.00168 (limit 0.0033), vs golden 0.00213 (limit 0.0053). layer4 /
  mixed / small / big rel 0.0017. auto_margin_min 1.98, 1 ttnn op, host FLOPs 0.
- Re-run: `bfw job check --task C.dsa_moe.latent_down --gate-only`.

## C.dsa_moe.experts (2026-12-18)

- `tt/experts.py:TtRoutedExperts`: 2D EP on the latent, as the plan says. There are 4 dispatch groups, one per TP
  column, and the dispatch runs along axis 0. Chip (r, c) holds experts 128 c + 16 r + l. The steps are
  `masked_bincount` (ids typecast to uint16), then `offset_cumsum` (axis 0, experts_per_chip 16), then `dispatch` (z
  [1, 640, 1536], Linear, capacity 8 x 640 x min(k, 16) + 32 x 15 = 51680 rows). The dispatched buffer is converted to
  TILE bf16. Per local expert: `extract` (5120 rows, the worst case), `ttnn.linear` w1 (fp32 out), then the clamp
  16 tanh(h / 16) in fp32, a cast to bf16, relu and square, then `ttnn.linear` w2 (bf16 out), then `insert` in place.
  After the loop: `combine` (init_zeros), `post_combine_reduce` (bf16 weights, uint16 ids, the dispatch table), a
  typecast to fp32 and `ttnn.all_reduce` over axis 1. Out: [1, 1, 640, 1536] fp32, the full latent row on every chip.
  There are 209 ttnn ops.
- In: z from latent_down and (ids uint32, weights fp32) [1, 1, 640, 10] TILE, which is exactly the router's output.
  `experts.routing_to_device` turns the reference's dense [T, 512] weights into that layout, at the boundary only
  (`bringup/hooks.py:_ExpertsBoundary`).
- Expert weights are bfp8 in the checkpoint's [out, in] orientation and are read with `transpose_b=True`. A bfp8 block
  then runs along `in`, inside one MXFP4 scale block, so the dequantized values are stored exactly. Transposing on the
  host would put 16 output rows with different E8M0 scales into one block. Load time: 512 experts dequantized and
  converted, 16 x 2 sharded tensors of [8, 4, out, in].
- Settings: `EXPERTS_FIDELITY` (HiFi4) and `EXPERTS_FP32_ACC` (True), both in MAX_PRECISION. `EXPERTS_MAX_TOKENS` is
  0, meaning the worst case of 5120 rows per expert. A perf follow-up is the fused expert kernel with a clamped
  ReLU^2 activation (a fork), or a smaller row bound.
- Gate: pcc 0.999989. vs CPU: rel 0.0043 (limit 0.0135), worst row 0.011, ratio [0.9934, 1.0098], bias +0.0010. vs
  golden: rel 0.0049. layer4 / mixed / small / big rel 0.0042-0.0045. auto_margin_min 1.54, host FLOPs 0,
  deterministic (A,B,A x5 in 3.4 s).
- Not done: padding_config (actual_end) for dispatch. The full chunk is assumed.
- Re-run: `bfw job check --task C.dsa_moe.experts --gate-only`.

## C.dsa_moe.latent_up (2026-12-18)

- `tt/latent.py:TtLatentUp`: `ttnn.rms_norm` over the full latent row [640, 1536] (routed_expert_norm replicated,
  TILE gamma, eps rms_norm_eps, HiFi4 + fp32 acc, bf16 out), then one `ttnn.linear` with up_proj^T split by output
  column: chip column c holds up_proj rows [1408 c, 1408 (c + 1)) as [1536, 1408] (HiFi4, fp32 acc, bf16 out). Out:
  the column split [1, 1, 640, 1408] bf16, which is the residual's own slice, with no collective.
- In: the experts' full latent row. The experts output fp32, so the module typecasts to bf16 first (the reference
  rounds acc to bf16 before its norm). The component boundary feeds bf16 already, so the gate ran 2 ops and did not
  exercise the typecast; the swap / assemble path will.
- Boundary: `bringup/hooks.py:_RowBoundary` (full row in, `layout.col_split_to_host` out). Weight keys are
  `layers.<attn sublayer>.routed_expert_norm.weight` and `.routed_expert_up_proj.weight`. linear_moe latent_up uses
  the same module.
- Settings: it reuses `LATENT_FIDELITY`, `LATENT_FP32_ACC` and `LATENT_WEIGHT_DTYPE` (default bfloat8_b; the gate runs
  MAX_PRECISION bfloat16, as for latent_down).
- Gate (bf16 weight): pcc 0.9999949. vs CPU rel 0.00249 (limit 0.0069), vs golden 0.00328 (limit 0.0092). layer4 /
  mixed / small / big rel 0.0025. auto_margin_min 2.77, 2 ttnn ops, host FLOPs 0, deterministic.
- Re-run: `bfw job check --task C.dsa_moe.latent_up --gate-only`.

## C.dsa_moe.shared_mlp (layer 3)

- No new module: the shared expert is the same clamped ReLU^2 MLP as linear_dense mlp, so `device_component` builds
  `tt/mlp.py:TtDenseMlp` on `layers.<attn sublayer>.shared_experts.w1.weight` [7168, 5632] / `.w2.weight` [5632, 7168]
  (w1 column-parallel 1792 per column, w2 row-parallel, fp32 partial, reduce_scatter axis 1 fp32, bf16 out).
  Settings: `MLP_FIDELITY`, `MLP_FP32_ACC` (shared with the dense mlp).
- Boundary: `_RowBoundary` (ffn_norm full row in, column split [640, 1408] out). linear_moe shared_mlp uses the same branch.
- Gate: pcc 0.99996, auto_margin_min 1.67, 10 ttnn ops, host FLOPs 0.
- Re-run: `bfw job check --task C.dsa_moe.shared_mlp --gate-only`.

## C.dsa_moe.ffn_residual (layer 3)

- No new module: `tt/residual.py:TtWideWrite.__call__(h, u, u2=None)` takes an optional second sublayer output; with
  it, u = bf16(fp32(routed_out) + fp32(shared_out)) on device (the reference's rounding), then the same per-stream
  retention / write as attn_residual. The two-input path (dense ffn_residual, attn_residual) is unchanged.
- Weights: `layers.<attn sublayer>.ffn_connection.writer.*` (an MoE layer's ffn_connection sits on the attention
  sublayer, `_sublayer_prefix`). Boundary: `_MoeWriteBoundary` (residual + two column-split inputs). linear_moe
  ffn_residual takes the same branch.
- Gate: pcc 0.9999959, auto_margin_min 2.00, 20 ttnn ops, host FLOPs 0.
- Re-run: `bfw job check --task C.dsa_moe.ffn_residual --gate-only`.

## S.linear_moe.03 (layer 4: attn_norm, shortcut_norm, attention on device)

- Failing check before: swap_attention vs the CPU step rel 0.0285 (swap cap 0.02), worst row 0.079 (cap 0.05). The
  same error as the module's own component gate (0.0286, whose limit is 0.047): the GDP module, not the swap.
- Host prototype (layer-4 golden input, same algorithm in torch): exact per-chunk transforms with the device's bf16
  q / k / v / o rounding and the bf16 SP-chain gather give rel 0.0026, so the error was the op's per-chunk
  transforms (`chunk_gated_delta_rule`'s TF32 prep), compounded over ~480 chunk transforms per 5120 chunk.
- `GDP_SCAN=exact` (new default, `tt/gdp.py:_chunks_exact`): every 32-step chunk's U, O0 and [A | B] from fp32
  TTNN ops, no op call: gam = `ttnn.cumsum` of g, E = exp(clamp(gam_i - gam_j, -80, 0)) lower, N = -strict_lower(beta
  k k^T E), T = (I - N)^-1 blockwise (T = I; T += T (N o m_b) T, b = 1 .. 16), u = T beta v, w = T beta e^gam k,
  U = e^gam q - (q k^T o E) w, O0 = (q k^T o E) u, A = e^gam_C I - Kd^T w, B = Kd^T u. The scan / chain / output code
  is shared with `chunk` (`_finish_scan`). `chunk` / `row` still run the op.
- Device precision facts measured on this Blackhole (scratch tests): a bf16 x bf16 matmul at HiFi4 with fp32 acc and
  fp32 out is ~3e-4 rel off exact (2 products per output already 1.3e-4), so the hi / lo split fixes only the TF32
  operand read, not the accumulation. `ttnn.cumsum`, `ttnn.sum`, binary / clamp / exp / rsqrt on fp32 are exact to fp32
  rounding. The WY inverse as a product of nilpotent powers amplified that matmul error to T rel 0.005 on the real
  input; the blockwise form gives 3e-4 (per-chunk transforms 1e-4 .. 5e-4 vs fp64).
- Gate: PASS, pcc_swap_out 0.999991, swap_attention vs CPU rel 0.0114 (<= 0.02), worst row 0.016, swap_margin_min
  1.75, 529 attention ops, host FLOPs 0. Re-run after the change: C.linear_dense.attention rel 0.0089 (margin 2.81),
  C.linear_none.attention 0.0126 (2.59), C.linear_moe.attention 0.0115 (2.64), S.linear_none.03 margin 1.58 (was
  1.0085), S.linear_dense.03 2.03.
- Not done: the remaining 0.0114 vs the 0.0026 prototype floor is in the scan / chain / U S_entry matmuls (each
  ~3e-4); speed of `exact` vs `chunk` not measured (it adds ~250 ops per call).
- Re-run: `bfw job check --task S.linear_moe.03 --gate-only`.

## M.1 (assemble: all-device model)

- `tt/model.py:TtNemoChonkModel` (`hooks.device_model`): `embed(tokens, start=)` uploads the chunk's ids in the SP row
  order, runs `ttnn.embedding` on the TP column's [262144, 1408] bf16 slice, zeroes the pad rows (PAD_ID past the
  prompt) and copies the result into the 3 streams. `layer(i, h, start, state, end=)` runs `TtBlock` through
  `run_block`, using the reference's own `block_graph`, which is called on a namespace holding the config. Every
  boundary except in / out is freed at the block end. `final_norm` is a `TtWideRead` on the readout. `logits`
  (lm_head=True only) uses output.weight vocab-sharded over the 32 chips. `build_module` is the one place that builds
  every step's module. `device_component` now wraps it with the same boundaries.
- State (`TtModelState`): the modules own the served buffers (one slot). These are DSA key / value bfp8 and index_key
  bf16, ND [1, 1, 32, w] ROUND_ROBIN_1D, and GDP gdp_state fp32 / conv_state bf16 in DRAM. It provides `formats`,
  `cache`, `to_torch`, `load_prefix`, and `new_state` resets every module.
- actual_end: `tt/positions.py:RowOffsets` builds, at load time, each local row's offset from the chunk start for the
  8 SP rotations. `valid(start, n)` is one `ttnn.lt`. GDP multiplies g and beta by it (pad steps are identity
  transforms), and the conv tail is taken from the 3 pre-conv rows before end (`_conv_tail`: gathered last tiles, a
  gathered 64-row window, or the served conv_state). The indexer and the DSA attention zero their K / V / index_key
  rows past end before `update_padded_kv_cache`. GDP keeps `pos`, the position its state stands at. A start that is
  neither 0 nor pos raises NotImplementedError (pulled-back chunk; the server sends none with prefix reuse off).
- Ladder s10240: layer PCC >= 0.99995, rel 0.0067-0.0102, bias <= 3.2e-4, state min 0.99978, 0 host transfers,
  481 ops min per layer, chunks 11.5 s / 8.3 s. Contract: test_state_resume short_last_chunk and
  cold_mid_record_then_restart PASS (state PCC >= 0.99978, pad records zero), resume_pulled_back skipped.
  test_kv_layout fails only on index_key dtype: the frozen test wants kv_dtype (bfp8), but the owner's
  index_key_dtype answer and the gate's state_bits_index_key == 16 want bf16.
- Re-run: `bfw job check --task M.1 --gate-only`.

## M.1 attempt 2 (assemble)
- No code change. The ladder passes (pcc >= 0.99995 per layer, 0 host transfers, state_bits key/value 8, index_key 16).
  test_state_resume passes when run alone (resume_pulled_back skipped by contract).
- The gate fails only in contract test_kv_layout: it wants index_key in kv_dtype (bfp8). The owner's index_key_dtype
  answer and the ladder (state_bits_index_key == 16) want bf16. These frozen gates contradict each other; the contract
  test needs regenerating. index_key stays bf16.
- Re-run: `bfw job check --task M.1 --gate-only`; contract tests alone: `scripts/run_safe_pytest.sh models/demos/nemochonk_flash_422b_a24b_preview/tests/bringup/contract/test_state_resume.py`.

## M.1 debugger (attempt 4)
- Hypothesis: the model code is right and the gate is self-contradictory. Evidence: the ladder passes every metric,
  including `state_bits_index_key == 16` (read from `state.formats()`, ladder.py:106). The frozen
  `contract/test_kv_layout.py` builds `want = {n: answer("kv_dtype") for n in KV_NAMES}`, so it also wants
  `index_key` in bfp8. That ignores the owner's `index_key_dtype: bf16` answer, which the serving brief and the
  ladder threshold both follow. Experiment: re-ran the unchanged gate. The ladder passed again, and the only fails
  were `state.formats()['index_key'] = BFLOAT16, the answer is BFLOAT8_B` and `layer 3 index_key: dtype BFLOAT16`.
  Switching index_key to bfp8 would fail the ladder's frozen `state_bits_index_key == 16` and go against the
  owner's answer, so no code change can pass both tests.
- Framework commit 538e37f6 already fixed this in ledger_gen (per-tensor `<name>_dtype` answers). The contract
  test generator still needs the same fix, and this model's test_kv_layout.py needs regenerating.
- BLOCKED: test. No code change in this attempt.

## M.1 (attempt 5)
- The overseer regenerated contract test_kv_layout.py (and _common.py / test_runner_contract.py) so each state tensor
  is gated on its own `<name>_dtype` answer: index_key bf16, key/value bfp8. No model code changed.
- Re-ran `bfw job check --task M.1 --gate-only`: PASS. Ladder pcc_layer >= 0.99995, host transfers 0,
  test_kv_layout passes, test_state_resume 2 passed / 1 skipped (resume-inside-chunk is unreachable with reuse off).

## M.1 (attempt 6)
- No model code changed. Re-ran `bfw job check --task M.1 --gate-only`: the ladder passes every metric, but
  contract test_kv_layout fails on index_key (model bf16, test wants bfloat8_b). The committed test is still the SC.1
  version (`2c0166b5`), which gates index_key on `kv_dtype`. The overseer's per-tensor `<name>_dtype` fix was never
  committed, and attempt 5's settle reverted it as out of scope. The fix has to land in the workspace's git
  history; the model keeps index_key bf16 (owner answer `index_key_dtype: bf16`).

## K.1 (adapter, served cache, KV table)
- `tt/kv_cache.py`: the engine-owned cache (`allocate`, the adapter's allocate_kv_cache; the device model allocates a
  one-slot one when run alone). DSA layer: key / value [slots, 1, 7040, 256] bfp8, index_key [slots, 1, 7040, 128]
  bf16, ND [1, 1, 32, w] ROUND_ROBIN_1D. GDP layer, per slot (`TtGdpState`): gdp fp32 [10, 128, 64], conv bf16 RM
  [1, 3, 7040], and bf16 snapshot exports gdp_x (TILE, interleaved, 80 tile pages per chip) and conv_x [110, 192] RM
  (384 B pages: the 3 rows of 64 channels). Nothing is reallocated after allocation: modules write in place
  (update_padded_kv_cache, `ttnn.copy`, `typecast(output_tensor=)`, `copy_host_to_device_tensor` for harness loads).
- Modules take the engine's tensors (`TtDsaIndexer(cache=)`, `TtDsaAttention(key=, value=)`,
  `TtGdpAttention(states=)`) and a `slot` attribute; `TtBlock.set_slot`, `TtModelState(model, max_seq, slot)`. GDP
  keeps `pos` per slot; start 0 reads the zero state without writing.
- `tt/kv_layout.py` (torch only): record addresses and host decoders. Table configs: 0 gdp_state (Snapshot, 320 x
  2048 B, extent 10240), 1 conv_state (Snapshot, 440 x 384 B, extent 14080), 2 key / 3 value (8704 B), 4 index
  (8192 B), chunk_n_tokens 32 for all. Snapshot segment G = TP column x pages + page; device group = the column's 8
  SP chips; DSA record's group = its SP row's 4 chips. Decode must publish the same snapshot geometry.
- `tt/runtime.py`: eager, one chunk per forward; engine input masked on device (`bitwise_and(V - 1)`), per layer a
  device sync then one ack. `tt/adapter.py`: registered in ADAPTER_PATHS; `snapshot_state`, `cache_kind`,
  `read_slot_kv_and_check_pcc` (the producer now calls an adapter's hook first, no name branch);
  `PrefillModelAdapter.hf_model_path()` (PREFILL_HF_MODEL, else the default) added to the common adapter.
- `bringup/hooks.py:contract_state_pcc` reads the served exports.
- Gate: PASS. contract_checks_failed 0, acks_early 0, layout_failures 0, producer KV PCC key 0.99988 / value
  0.99993 / index_key 0.99999; contract state >= 0.99983. Runner test (tt-d-gen engine feeder): KV >= 0.99994, GDP
  state >= 0.99978, replicas equal, byte-identical over [0, 5088).
- Re-run: `bfw job check --task K.1 --gate-only`.

## K.1 rerun (decode's P/D table, agentic-models #514)
- Table = decode's 19 configs (`tt/kv_layout.py` CONFIGS): 00_k_b0..07_k_b7 / 08_v_b0..15_v_b7 (Kv, 1088 B: tile
  column j of the 8704 B record, address = record + 1088 j), 16_index_k (8192 B), all over kv_extent 1048576 on the
  DSA layers; 17_gdp_s (Snapshot, 352 tokens, 16384 B, 80 segments = 2 copies x 40 heads) and 18_gdp_conv (Snapshot,
  32 tokens, 384 B, 880 segments = 2 copies x 440 checkpoint channel groups) on the GDP layers.
- Served cache: DSA regions hold ceil(kv_extent / chunk) x 640 = 131200 rows per chip per slot (kv_extent / 8 =
  131072 misses SP rows 0..5 of the partial last chunk); setting KV_EXTENT; allocated with
  allocate_tensor_on_device + DRAMZeroFill (+ the ShardTensor2dMesh (2, None) topology). The device model alone keeps
  max_seq / 8 = 7040 rows. DSA modules take the row count from the cache they are given.
- GDP exports: two identical copies each; gdp_x [nh, 1, 64 x 128] bf16 RM (page = head h's S as the reference holds it,
  [dv, dk] row-major, bf16-rounded), conv_x [110, 1, 192] bf16 RM (page = one checkpoint channel group, 3 rows oldest
  first). `snapshot_state` reads copy 0 and asserts copy 1 byte-identical.
- Runner contract test (tt-d-gen engine feeder) PASS: KV PCC >= 0.99994, GDP state >= 0.99978, replicas and copies equal.
- Earlier gates of this rerun stopped in the framework's adapter test (32-token config stride in
  records_from_table and the ack sink's early reads; base address taken from lookup(0, 0, 0, 0) while layer 0 is
  GDP) and then at a stale freeze. The overseer fixed the framework (per-config stride and extent, base from the first
  layer that covers config 0) and re-froze K.1. The model code did not change.
- Gate after the framework fixes: PASS. Both frozen tests pass: test_contract.py and test_runner_contract.py (tt-d-gen
  engine feeder @ 50af33e3acd). contract_checks_failed 0, acks_early 0, layout_failures 0. Producer KV PCC: key 0.99988,
  value 0.99993, index_key 0.99999. Runner: KV >= 0.999936, GDP state >= 0.999775, conv >= 0.999994, byte-identical
  across slots over [0, 5088).
- Re-run: `bfw job check --task K.1 --gate-only`; runner test alone: `scripts/run_safe_pytest.sh --run-all
  models/demos/nemochonk_flash_422b_a24b_preview/tests/bringup/contract/test_runner_contract.py`.
- The runner's regression check of L.last refuses it: frozen 2026-12-18T20:42, before the framework fixes, so the
  binding is stale and it needs render-tests. Its frozen test run directly on this change: PASS (worst layer PCC
  0.999952, state 0.999856, 5/5 layers).
- Attempt 3 (2026-12-19), no code change: state.json now has L.last at FAIL (stale freeze), so the K.1 gate stops at
  `deps not PASS or DEFERRED: ['L.last']` before running any test. L.last still needs render-tests.

## K.1 job-attempt 4 (contract)
- No code change. The K.1 gate is still BLOCKED by dep L.last, whose check refuses with "frozen under another framework or thresholds: re-run render-tests" (L.last frozen.at 2026-12-18T20:42:29). L.last needs a re-freeze, then re-run: `bfw job check --task K.1 --gate-only`.

## K.1 job-attempt 5 (contract)
- L.last was re-frozen (2026-12-19T17:36:46); its stale FAIL in state.json cleared after its gate ran again
  (`bfw job check --task L.last --gate-only` → PASS, worst layer PCC 0.999952, state 0.999856).
- The workspace started clean at 07f54ac0. On that tree the K.1 gate failed with "table: 5 configs, want 19". I
  re-applied `$BRINGUP_DIR/jobs/K.1/attempt-4.patch` with no code changes (same code as attempt 2).
- `bfw job check --task K.1 --gate-only` → PASS (220 s). L.last with the patch → PASS.

## K.1 job-attempt 6 (contract): record data in decode's layout (guidance update 4)
- Table geometry unchanged (19 configs, addresses, strides, extents). Only record contents changed.
- K / V: `tt/dsa_attention.py` writes each 32-token block in decode's page view (`kv_reorder(y, _TO_PAGES)`: three
  4D row-major permutes on the device before the bfp8 typecast and update_padded_kv_cache), so tile column j of the
  record = the 1088 B page of tokens 4 j .. 4 j + 3, one face per token. `_prefix` undoes it (`_TO_ROWS`) before the
  [v | k] table. Host boundaries: `_block_cyclic` applies `kv_layout.kv_page_view`, `cache_to_torch` applies
  `kv_row_view`, so state.to_torch stays in token order. index_key unchanged.
- gdp_s: `TtGdpState.export` permutes S [nh, 64, 128] bf16 RM into TILE order (two 4D permutes) before the copies:
  page = decode's tilize_head bytes.
- gdp_conv: export pages are now [nh x 11, 1, 192], page lh x 11 + x = conv record x of local head lh
  (`_conv_part` per q / k / v slice, concat); table record r = g x 11 + x sits on TP column r / 110, page r % 110
  (`KvLayout.snapshot_record`). `GdpGeometry.record_channels` ports decode's conv_record_channels.
- Decoders: `decode_gdp_state` untiles (`untile_heads`), `decode_conv_state` uses record_channels, adapter
  read-back decodes K / V with `decode_kv_page` ([4, 256] per page). `export_to_torch` uses the same decoders.
- Host test test_decode_layout.py: 11 passed. Re-run: `bfw job check --task K.1 --gate-only`.
- Gate: `bfw job check --task K.1 --gate-only` PASS (247 s), first run. contract_checks_failed 0, acks_early 0,
  layout_failures 0; producer KV PCC key 0.99988 / value 0.99993 / index_key 0.99999. Runner test (tt-d-gen engine
  feeder @ 50af33e3acd): K / V PCC >= 0.999936, min token PCC 0.9999, decode_ref S / conv and snapshot_state >=
  0.999775, copies and replicas equal, byte-identical across slots over [0, 5088). L.last gate on this change: PASS
  (layer PCC >= 0.99995, state 0.999856).
