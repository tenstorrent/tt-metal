# NemoChonk-Nano-95B-A7B-Preview (Mistral 5 Nano) — exact forward math

Source of truth: Mistral's vLLM fork at `ext/mistral-vllm` (cited as `F/<path>:<line>`; `F/` = `ext/mistral-vllm/vllm/`,
`N/` = `F/models/mistral/mistral_large5/nvidia/`). Checkpoint: revision 734979ee6f2e51b194a223139ce58b00f7a6dde2,
Mistral consolidated format (params.json + 4 safetensors). Text path only. The CPU fp32 reference that implements
this document is `reference/model.py`; when the two disagree, the reference has been checked against goldens and this
file has a typo.

## 0. Global constants (params.json, converted by `F/transformers_utils/configs/mistral.py:500-646`)

| name | value | note |
|---|---|---|
| hidden D | 3072 | `dim` |
| vocab V | 262144 | untied: `tok_embeddings.weight` [V,D] BF16, `output.weight` [V,D] BF16 |
| sublayers | 72 | `hybrid_layer_pattern`, parsed into 40 **blocks** (`F/models/mistral/common/layer_pattern.py:19-52`) |
| RMSNorm eps | 1e-5 | `norm_eps` -> `rms_norm_eps`; every RMSNorm in the trunk (attention_norm, ffn_norm, shortcut_moe_pre_norm, routed_expert_norm, GDP o_norm, final norm) |
| residual streams | 3 | `residual.wide_residual.num_residuals`; `max_forget` = 0.1 |
| positional encoding | none | `nope: "nope"`; `rope_theta` unused. GDP conv/recurrence is the only position source |
| GDP | 24 qk heads x 128, 24 v heads x 64, 3 Householder updates/token, conv width 4, softplus decay, no lower bound, output gate "mamba2" | |
| MQA | 16 q heads x 256, 1 KV head, K and V head dim 256, softmax scale 256^-0.5 = 1/16 | `n_heads`, `n_kv_heads`, `head_dim` |
| DSA indexer | 4 heads x 128, top-k 2048, LayerNorm eps 1e-6, fp8 indexer, no RoPE (`rope_head_dim 0`), no ssmax | `dsa` |
| MoE | 512 routed experts, top-10, 1 shared expert, expert hidden 4096, latent 768, routed_scale 3.16, sigmoid routing renormalized, bias in **score** space | `moe` |
| dense FFN hidden | 12288 | `hidden_dim` |
| activation | clamped squared ReLU: `relu(16*tanh(x/16))^2` | `squared_relu_tanh_clamp_scale 16` |
| logits | fp32 unembedding | `unemb_logits_in_fp32` -> `head_dtype=float32` (`F/transformers_utils/configs/mistral.py:636-637`) |

### Block layout (40 blocks; `M`=GDP mixer, `*`=sparse MQA mixer, `-`=dense FFN, `E`=MoE)

Pattern `M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-`. An FFN symbol belongs to the
mixer before it; a mixer followed directly by a mixer has no FFN.

| kind | count | blocks |
|---|---|---|
| GDP + dense FFN | 4 | 0, 1, 38, 39 |
| GDP, no FFN | 8 | 2, 6, 11, 16, 21, 26, 31, 35 (always the block right before an MQA block) |
| MQA (with own indexer) + MoE | 8 | 3, 7, 12, 17, 22, 27, 32, 36 |
| GDP + MoE | 20 | 4,5, 8,9,10, 13,14,15, 18,19,20, 23,24,25, 28,29,30, 33,34, 37 |

All 8 MQA blocks have their own indexer: `dsa.sharing` is `full` exactly at the 8 `*` sublayers (5,12,21,30,39,48,57,64),
so `index_topk_pattern` is `F` for every MQA block (`F/transformers_utils/configs/mistral.py:618-631`,
`F/models/mistral/common/layer_pattern.py:105-108`). No layer shares top-k indices.

Checkpoint naming: `layers.<sublayer>.<...>`. The block of a sublayer is `blocks_of_sublayers(pattern)`
(`F/models/mistral/common/layer_pattern.py:44-52`). Mixer weights, `attention_norm`, `attention_connection.*` live at the
mixer's sublayer index. **MoE blocks store their FFN weights (ffn_norm, ffn_connection, gate, router_biases, experts,
shared_experts, latent projections, shortcut_moe_*) at the mixer's sublayer index too**; dense-FFN blocks store them at the
`-` sublayer index (1, 3, 69, 71). Name mapping: `N/model.py:234-303`.

## 1. Wide residual (3 streams) — `N/wide_residual.py`, `N/model.py:447-685, 783-831`

State between blocks: `X` [T, 3, D]. Deployed dtype: model dtype (BF16) because `residual_in_fp32` is absent from the
config (`N/model.py:700, 796-798`); the reference keeps fp32.

* Embedding: `X[t, s, :] = tok_embeddings[id_t]` for s = 0,1,2 (`N/model.py:795-798`, `repeat(1, 3)`).
* **Read** with logits `r` [3] (BF16 in the checkpoint, fp32 param): `a = sum_s sigmoid(r_s) * X[s]`
  (`N/wide_residual.py:441-444`; fused kernel `:192-196` computes sigmoid in fp32, casts the factor to the stream dtype,
  accumulates in fp32). Then `RMSNorm(a) = a * rsqrt(mean(a^2) + 1e-5) * w` (`:76-81`, output cast to BF16).
* **Write** with logits `w_l`, `ret_l` [3] and update `u` [D]:
  `X[s] <- X[s] * (1 - 0.1 * sigmoid(-ret_l[s])) + u * (2 * sigmoid(w_l[s]))` (`N/wide_residual.py:473-484`, kernel
  `:178-183`). When a write is followed by a read (always, except after the last block) the kernel fuses them; math is
  unchanged.
* Final readout: `o = RMSNorm_{norm.weight}( sum_s sigmoid(readout_r[s]) X[s] )`, `logits = output.weight @ o` in fp32
  (`N/model.py:750-768, 827-831`; `N/wide_residual.py:446-447`).

Per block b (one token; batched over tokens in prefill, everything except the mixer's recurrence/attention is per token):

1. `h = Read_{attention_connection.reader.read_logit}(X)` then RMSNorm with `attention_norm.weight` -> h [D]
   (`N/model.py:415-434`).
2. MoE blocks only, **also at block start (same X as step 1)**: `c = Read_{shortcut_moe_reader.read_logit}(X)`,
   `u = RMSNorm_{shortcut_moe_pre_norm.weight}(c)` [D] (`N/model.py:436-444`; `shortcut_moe_pos1=true` is required,
   `F/transformers_utils/configs/mistral.py:523`).
3. `y = Mixer(h)` [D] (GDP §2 or MQA §3).
4. `X <- Write_{attention_connection.writer.write_logit, attention_connection.writer.discount.retention_logit}(X, y)`
   (`N/model.py:532-575, 678`).
5. Blocks with an FFN: `g = RMSNorm_{ffn_norm.weight}(Read_{ffn_connection.reader.read_logit}(X))` with the **updated** X
   (`N/model.py:550-575`).
   * dense: `z = DenseFFN(g)` (§4).
   * MoE: `z = Routed(u) + Shared(g)` (§5; `N/model.py:653-667`, `N/moe.py:431-453`). The router and the routed experts
     see the block-start shortcut `u`, the shared expert sees `g`.
6. `X <- Write_{ffn_connection.writer.write_logit, ffn_connection.writer.discount.retention_logit}(X, z)`
   (`N/model.py:589, 673-685`).

Blocks without FFN stop after step 4. Example magnitudes: block 0 read logits [-2.95]*3; block 3 write logits
[-6.1, -4.6, -34.75] (stream 2 effectively never written by that mixer); readout [1.27, -2.84, 0.079].

## 2. GDP mixer (Gated DeltaProduct, 32 blocks) — `N/gdp.py`

Weights (all BF16, **no qscale_weight**, served in BF16 with BF16 activations: `N/fp8_scales.py:26, 159-172` adds every
GDP `self_attn.*` to the MXFP8 exclude list):

| ckpt name (`attention.`) | shape | role |
|---|---|---|
| `wq.weight` | [3072, 3072] | q: 24 heads x 128 |
| `wk.weight` | [9216, 3072] | k: 24 heads x 3 updates x 128 (row = (head*3 + j)*128 + d) |
| `wv.weight` | [4608, 3072] | v: 24 heads x 3 updates x 64 (row = (head*3 + j)*64 + d) |
| `wo_gate.weight` | [1536, 3072] | output gate z: 24 x 64 |
| `w_decay.weight` | [24, 3072] | decay logits |
| `w_beta.weight` | [72, 3072] | beta logits, row = head*3 + j |
| `q_conv1d.weight`, `k_conv1d.weight`, `v_conv1d.weight` | [3072,4], [9216,4], [4608,4] | depthwise causal conv, concatenated in that order -> [16896, 4] |
| `decay.A_log`, `decay.dt_bias` | [24], [24] BF16 (held fp32) | |
| `o_norm.weight` | [1536] | gated group RMSNorm, group 64 |
| `wo.weight` | [3072, 1536] | output projection |

Per token t of one sequence, input h_t [3072] (`N/gdp.py:1526-1573`):

1. `qkv_t = [Wq h; Wk h; Wv h]` [16896]; `z_t = Wo_gate h` [1536] (`wqkv_gate` packs q,k,v,gate: `N/gdp.py:732-738,
   1535-1542`). `dlog_t = W_decay h` [24], `blog_t = W_beta h` [72] (`N/gdp.py:742-748, 1112-1129, 1544-1555`).
2. Causal depthwise conv + SiLU over the 16896 channels, width 4, no bias:
   `c_t = silu( w[:,0]*qkv_{t-3} + w[:,1]*qkv_{t-2} + w[:,2]*qkv_{t-1} + w[:,3]*qkv_t )`, qkv_{<0} = 0 at sequence start
   (`N/gdp.py:1416-1437`; decode kernel `N/gdp_decode_prep.py:100-107`, products in fp32).
   **Conv state** per sequence: the last 3 raw (pre-conv) qkv rows, [3, 16896] (deployed: model dtype BF16;
   `N/gdp.py:868-888`). Decode: shift in qkv_t, drop the oldest.
3. Split c_t: `q` [24,128], `k` [24,3,128], `v` [24,3,64] (`N/gdp.py:938-959`). Beta logits -> [24,3]
   (`N/gdp.py:961-964`).
4. Gates in fp32 (`N/gdp.py:672-681, 930-936`; `N/gdp_log_decay.py:32-34`):
   `g_t = -exp(A_log) * softplus(dlog_t + dt_bias)` [24] (softplus linear above 20; `lower_bound` null -> no clamp);
   `beta_t = sigmoid(blog_t)` [24,3] (fp32 on purpose: "in bf16, any beta above ~0.998 rounds to 1").
5. Recurrence. State `S` [24 heads, 64 (v), 128 (k)] **fp32** (`N/gdp.py:891-902`: ssm cache dtype float32 "as the
   trainer keeps it"). Per token, the 3 Householder updates run as 3 consecutive delta-rule steps; only the first applies
   the decay and only the last reads with q (`N/gdp.py:122-148`, `:160-204` prefill, `:454-511` decode). FLA step
   semantics (`F/third_party/flash_linear_attention/ops/fused_recurrent.py:126-148`), per head:
   ```
   S <- exp(g_t) * S
   for j in 0,1,2:
       kh = k[:, j] / sqrt(sum(k[:, j]^2) + 1e-6)          # l2norm, use_qk_l2norm_in_kernel=True
       S  <- S + beta_t[j] * (v[:, j] - S @ kh) outer kh     # S @ kh : [64]
   qh = q / sqrt(sum(q^2) + 1e-6)
   o_t = S @ (qh * 128^-0.5)                                 # [64]  (scale = K^-0.5, fused_recurrent.py:645-646)
   ```
   Prefill uses the chunked kernel over the same expanded steps (`chunk_gated_delta_rule`, l2norm eps 1e-6,
   `F/third_party/flash_linear_attention/ops/l2norm.py:139-140`); on SM100 cuDNN / FlashInfer "Cake" kernels compute the
   identical recurrence (Cake applies the 3 updates without expanding, computes log-decay and beta sigmoid in fp32 itself;
   `N/gdp.py:560-639`). Decode and prefill math agree; the reference checks prefill(T) == prefill(T-k) + k decode steps.
6. Output gate (RMSNormGated, `norm_before_gate=False`, SiLU; `N/gdp.py:792-798`,
   `F/model_executor/layers/layernorm.py:294-385`): `p = o * silu(z)` [24,64];
   `p <- p * rsqrt(mean_over_64(p^2) + 1e-5) * o_norm.weight` (per head group of 64), flattened to [1536].
7. `y = Wo p` [3072].

The recurrent state (786 KB fp32 per sequence per layer) is read and written once per decode token.

## 3. Sparse MQA mixer (DSA, 8 blocks) — `N/sparse_mqa.py`, `N/indexer.py`

Weights:

| ckpt name (`attention.`) | shape | precision as served |
|---|---|---|
| `wq.weight` (+`qscale_weight` [4096,96]) | [4096, 3072] | MXFP8 weight, MXFP8 act |
| `wk.weight` (+qscale [256,96]) | [256, 3072] | MXFP8 / MXFP8 |
| `wv.weight` (+qscale [256,96]) | [256, 3072] | MXFP8 / MXFP8 |
| `wo.weight` (+qscale [3072,128]) | [3072, 4096] | MXFP8 / MXFP8 |
| `indexer.q_input_norm.{weight,bias}` | [3072] | LayerNorm (affine, with bias), eps 1e-6 |
| `indexer.wq_b.weight` (+qscale [512,96]) | [512, 3072] | MXFP8 / MXFP8 (`quantize_indexer_q_projection: true`) |
| `indexer.wk.weight` | [128, 3072] | BF16 (packed with weights_proj, `quant_config=None`, `N/indexer.py:615-622`) |
| `indexer.weights_proj.weight` | [4, 3072] | BF16 |
| `indexer.k_norm.{weight,bias}` | [128] | LayerNorm eps 1e-6 |

Per token t (absolute position within the sequence, 0-based), input h_t [3072] (`N/sparse_mqa.py:796-813`):

1. `Q = Wq h` [16, 256]; `K_t = Wk h` [256]; `V_t = Wv h` [256]. No q/k norm, no RoPE.
2. KV cache append (K_t, V_t). Deployed default cache dtype = model dtype (BF16). Optional `fp8_ds_mla` cache
   (`--kv-cache-dtype fp8_ds_mla`; params `dsa.fp8_kv_cache: true` says the model was **trained** with an FP8 KV cache):
   per token a 528-byte row `[K e4m3 x256 | V e4m3 x256 | 4 fp32 scales]`, one power-of-two scale per 128 values,
   `scale = 2^ceil(log2(amax/448))`, `q = clamp(x/scale, ±448) -> e4m3 RNE` (`N/sparse_mqa_fp8_cache.py:46-66`).
   The vLLM fork does **not** turn it on automatically (only the scale floor is read from config,
   `N/sparse_mqa.py:497-503`); the card's serve command uses the default.
3. Indexer (`N/indexer.py:657-704`), input `h` (the block's normed input, `N/sparse_mqa.py:803-810`):
   * `qI = Wq_b( LayerNorm_{q_input_norm}(h) )` -> [4, 128]
   * `kI_t = LayerNorm_{k_norm}( Wk_I h )` [128]  -> appended to the **indexer key cache** (one row per token)
   * `wI = W_weights h` [4], times `128^-0.5 * 4^-0.5` (`N/indexer.py:624`)
   * score for every cached position s <= t: `I[t,s] = sum_h wI[h] * relu( qI[h] . kI_s )`
     (`F/v1/attention/ops/rocm_aiter_mla_sparse.py:994-1040`, the reference for DeepGEMM `fp8_mqa_logits`; paged decode
     variant `:527-580`).
   * Deployed FP8 indexer (`dsa.fp8_indexer: true`): qI per head and kI per token are quantized to e4m3 with a
     power-of-two scale `2^ceil(log2(max(amax,1e-10)/448))` (`N/indexer.py:93-106, 109-166, 261-361`); the q scale is
     folded into wI, the k scale multiplies the dot product. Indexer K cache row: 128 e4m3 + 4-byte fp32 scale.
     kI is LayerNormed in fp32 then rounded to BF16 before quantization (`N/indexer.py:337-342`).
   * Selection: `top-k(I[t, 0..t], 2048)` over the causal range [0, t] (includes s = t). When t+1 <= 2048 every
     position is selected (padding entries are -1). Ties are broken by the selector kernel (implementation-defined);
     exact ties only matter when > 2048 candidates share a score, which happens if many scores are exactly 0
     (all relu terms zero) — the reference uses torch.topk on fp32 scores.
4. Attention over the selected set S_t (same set for all 16 heads, 1 KV head):
   `out[h] = sum_{s in S_t} softmax_s( Q[h] . K_s / 16 ) V_s` [16, 256] (`N/sparse_mqa.py:757`, scale `head_dim^-0.5`).
5. `y = Wo out.flatten()` [3072].

## 4. Dense FFN (4 blocks) — `N/mlp.py:72-109`

`w1.weight` [12288, 3072] + `w1.qscale_weight` [12288, 96]; `w2.weight` [3072, 12288] + qscale [3072, 384]
(ckpt `ffn.ffn.w{1,2}`). MXFP8 weights and activations. `z = W2 relu(16 tanh(W1 g / 16))^2`. The triton kernel
computes the activation in fp32 and rounds the result to BF16 (`N/mlp.py:32-35`).

## 5. Latent shortcut MoE (28 blocks) — `N/moe.py:277-453`, `N/mxfp4_routed_experts.py`

Weights (per MoE block):

| ckpt name | shape | precision as served |
|---|---|---|
| `gate.weight` | [512, 3072] BF16 | GateLinear, fp32 compute, fp32 logits (`N/moe.py:307-313`) |
| `router_biases` | [512] F32 | load-balancing bias, added in score space |
| `routed_expert_down_proj.weight` | [768, 3072] BF16 | BF16, no act quant (no qscale -> excluded, `N/fp8_scales.py:27,170-171`) |
| `experts.{0..511}.w1.weight` / `.weight_scale` | U8 [4096, 384] / U8 [4096, 24] | MXFP4 (e2m1, 2 per byte, **even element in low nibble**), e8m0 scale per 32 inputs: W1_e [4096, 768] |
| `experts.{e}.w2.weight` / `.weight_scale` | U8 [768, 2048] / U8 [768, 128] | W2_e [768, 4096] |
| `routed_expert_norm.weight` | [768] | RMSNorm eps 1e-5 |
| `routed_expert_up_proj.weight` | [3072, 768] BF16 | BF16 |
| `shared_experts.w1.weight` (+qscale [4096,96]) | [4096, 3072] | MXFP8 / MXFP8 |
| `shared_experts.w2.weight` (+qscale [3072,128]) | [3072, 4096] | MXFP8 / MXFP8 |
| `shortcut_moe_pre_norm.weight` | [3072] | RMSNorm of the shortcut read |
| `shortcut_moe_reader.read_logit` | [3] | read logits of the shortcut |

MXFP4 dequant (`F/model_executor/layers/quantization/utils/mxfp4_utils.py:247-268`): code c -> E2M1 value
`[0,.5,1,1.5,2,3,4,6,-0,-.5,-1,-1.5,-2,-3,-4,-6][c]`, times `2^(scale_byte - 127)`. Expert scale bytes span 77..122.

Math, per token (u = normed block-start shortcut, g = normed FFN read):

1. Router: `r = W_gate u` (fp32) [512]; `p = sigmoid(r)`; `key = p + router_biases`;
   `ids = top-10(key)`; `wts = p[ids] / sum(p[ids]) * 3.16` (`N/moe.py:154-192`; fused kernel `:51-102`, ties -> lower
   expert index wins, NaN keys -> +inf). Bias affects selection only, not the weights.
2. `x = W_down u` [768] (BF16).
3. For each selected expert e: `a_e = relu(16 tanh(W1_e x / 16))^2` [4096]; `y_e = W2_e a_e` [768]
   (`N/moe.py:195-199`: fallback rounds the clamped value to BF16 before squaring; SM100 CuTe kernel runs
   `w4a8` = MXFP4 weights x MXFP8 activations for both GEMMs, `N/flashinfer_cutedsl_mxfp4_moe.py:241`).
4. `r_out = sum_e wts_e * y_e` [768]; `rn = RMSNorm_{routed_expert_norm}(r_out)` (eps 1e-5); `routed = W_up rn` [3072]
   (`N/moe.py:421-429, 447-451`).
5. `shared = W2s relu(16 tanh(W1s g / 16))^2` [3072] (`N/moe.py:374-381, 452`).
6. Update `z = routed + shared` (`N/model.py:664-678`).

Router bias stats (block 3): min -0.18, max 0.049.

## 6. State kept between decode steps (per sequence)

| block kind | state | shape | deployed dtype | per-token update |
|---|---|---|---|---|
| GDP (32) | recurrent S | [24, 64, 128] (head, v, k) | fp32 | decay, 3 rank-1 delta updates (§2.5) |
| GDP (32) | conv state | [3, 16896] last raw qkv rows | BF16 (model dtype) | shift in the new raw qkv |
| MQA (8) | KV cache | per token K [256] + V [256] (1 KV head) | BF16 (or fp8_ds_mla 528 B) | append |
| MQA (8) | indexer K cache | per token kI [128] | e4m3 + fp32 scale (132 B) | append |

Memory per token of context: 8 layers x (512 x 2 B + 132 B) = 9.25 KB (BF16 KV) — 32K context = 303 MB/sequence;
GDP state per sequence: 32 x (786 KB + 101 KB BF16 conv) = 28 MB, independent of context.

## 7. Weight precision as deployed, and what the reference uses

* Linears stored as BF16 + `qscale_weight` (F32, [out, in/32], **all exact powers of two**, block 1x32): the fork converts
  them to MXFP8 at load: `W_fp8 = e4m3_RNE( clamp(W_bf16 / s, ±448) )`, dequant `W = W_fp8 * s`
  (`N/model.py:152-181, 910-976`). **The BF16 weights are NOT on the fp8 grid**: only 4-6% of elements of each such
  tensor equal their fp8 rounding (checked on 18 tensors of sublayers 1, 5, 64, 71); max |W/s| is exactly 448 in every
  tensor (scale = amax/448 snapped to a power of two by the trainer). So the deployed weight differs from the stored BF16
  by up to 2^-4 relative per element. These are the 104 trunk tensors: MQA wq/wk/wv/wo, indexer wq_b, shared experts
  w1/w2, dense FFN w1/w2. The reference uses the deployed (fp8-rounded) values by default (`weights="deployed"`), with an
  option to use raw BF16 (`weights="bf16"`) to measure the difference. Some qscale rows are tiny (2^-71) — rows of
  zeros in w1 (dead units).
* BF16 without scales (served BF16): all GDP projections + convs, indexer wk/weights_proj, gate, latent down/up,
  embeddings, lm_head (lm_head excluded from quantization, `F/transformers_utils/configs/mistral.py:330`).
* Routed experts: packed MXFP4 (exact, dequantized as above). params `moe.experts_fake_quant: "mxfp4"` says the
  experts were trained with MXFP4 fake quant, so the MXFP4 values are the trained values.

## 8. Activation fake-quant on the deployed path

params `quantization`: `qformat_act fp8_e4m3, qscheme_act BLOCK, qdynamic_act true, block 1x32, use_ue8m0`. vLLM serves
this as ModelOpt MXFP8 (`F/transformers_utils/configs/mistral.py:277-340`): every **MXFP8 linear** quantizes its input
dynamically per 1x32 block: `scale = 2^ceil(log2(amax/448))` (ue8m0, rounded up; `N/wide_residual.py:84-101`,
`F/model_executor/layers/quantization/utils/mxfp8_utils.py:40-75`), `q = e4m3_RNE(clamp(x/scale, ±448))`. Where:

| input | quantized? |
|---|---|
| MQA wq/wk/wv input (normed h) | yes (fused into the wide-read kernel) |
| MQA wo input (attention output) | yes |
| indexer wq_b input (LayerNorm(h)) | yes |
| dense FFN w1 input g, w2 input (activation) | yes |
| shared expert w1 input g, w2 input | yes |
| routed experts w1 input x (latent), w2 input a_e | yes on SM100 (CuTe w4a8); **no** on Hopper (BF16 acts, `N/mxfp4_routed_experts.py:400-404`) |
| GDP projections, gate, latent down/up, indexer wk/weights_proj, lm_head | no (BF16 / fp32) |
| indexer qI, kI | e4m3 with per-128 power-of-two scale (scoring only) |
| MQA K/V cache | no by default (BF16); e4m3 per-128 with `fp8_ds_mla` |

Everything else runs in BF16 activations on GPU (residual streams BF16, RMSNorm outputs BF16); GDP gates, state,
router logits and unembedding are fp32. Does the trained model expect the act fake-quant? The quantization block is
the trainer's QAT config (MXFP8 weights with per-block scales + dynamic MXFP8 activations), so yes for those linears;
the fork's Hopper path drops the expert activation quant, so the model is evidently meant to be robust to either. The
measured effect on our texts (fp32 activations vs. MXFP8 fake-quant at the points above) is in `reference/ACCURACY.md`.

## 9. Prefill vs decode

Identical math; prefill batches the per-token parts, runs the conv over the sequence (zero history), the GDP recurrence
over all tokens (chunked on GPU), and the indexer + sparse attention with a causal mask per query row. Chunked prefill
continues from the stored conv/recurrent state and KV/indexer caches. Every MQA query position t selects its own top-2048
from [0, t].

## 10. MTP head (out of scope now; for speculative decoding later) — `N/mtp.py`

Weights `mtp_*`: `mtp_norm_e`, `mtp_norm_h` [3072] RMSNorm ("megatron" norm strategy, `N/mtp.py:226-233`), `mtp_linear`
[3072, 6144] MXFP8, one decoder layer `mtp_layers.0` (single residual stream, sparse MQA with its own indexer,
fp8_kv_cache false, latent shortcut MoE with the same shapes), `mtp_norm` final RMSNorm; shares embeddings and lm_head
with the trunk. Per draft step (`N/mtp.py:273-297, 167-192`):
`x = mtp_linear([norm_e(embed(next_token)); norm_h(h_prev)])` where h_prev is the trunk's final normed hidden state
(`target_activation_layers "-1"`) or the previous MTP output; then a pre-norm block:
`n = RMSNorm(x)`, `a = SparseMQA(n)`, `x2 = x + a`, `m = RMSNorm(x2)`, `routed = Routed(RMSNorm_{shortcut}(x))`,
`x3 = x2 + routed + Shared(m)`; output `RMSNorm_{mtp_norm}(x3)` -> lm_head. The card serves it with
`num_speculative_tokens 3`.

## 11. Numerics that matter for kernel design

* GDP state: fp32 in training and deployment; beta in fp32 (bf16 would round beta > 0.998 to 1). A_log up to 7.8
  (exp = 2440) gives near-zero decay factors on some heads; others decay slowly (A_log -2.6). Measured sensitivity
  (bf16 state) in `reference/PRECISION.md`.
* l2norm with eps 1e-6 inside the sqrt; q scale 128^-0.5 after l2norm.
* Router: sigmoid + bias in score space, top-10 of 512; renormalize then x3.16.
* Indexer top-k: selection is discrete; small numeric differences flip marginal selections once context > 2048.
* Device matmul (measured trap): fp32-dest HiFi4 accumulation keeps about 2^-15 of the row's largest product, with
  packer_l1_acc on or off; no FPU matmul is exact fp32 (`tt/mqa/sparse_prefill/README.md`, fp8 indexer section).
* Clamped squared ReLU bounds activations at 256.
* Residual streams are BF16 on GPU; the readout and every read mix the three streams with sigmoid factors.
