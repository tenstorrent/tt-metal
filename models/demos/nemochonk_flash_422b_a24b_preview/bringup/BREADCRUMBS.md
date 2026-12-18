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
