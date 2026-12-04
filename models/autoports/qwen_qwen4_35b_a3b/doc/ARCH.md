# Qwen4-35B-A3B text model: facts for this port

Checkpoint: /home/ubuntu/bringup/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920
Official modeling: transformers 5.26.0 `qwen4_moe` (installed in /home/ubuntu/bringup/ref_env, separate venv;
file ref_env/lib/python3.12/site-packages/transformers/models/qwen4_moe/modeling_qwen4_moe.py).
Weights prefix: model.language_model.* (text), lm_head.weight, mtp.* (unused for now), model.visual.* (unused).

- hidden H=2048, 40 layers, vocab 248320, untied lm_head, no final RMSNorm: a final GatedResidual mixer
  (`hyper_connection_mixer`, no inject) maps the 4H stream to H, then lm_head.
- Residual stream is 4 branches (hc_count=4) -> 8192 wide per token. Embedding is repeated 4x at the start.
- Every sub-block (attention and MoE) is wrapped by a GatedResidual (GR):
    n = groupRMSNorm(r, per-2048 group, weight 1+w)  [8192]
    m = sigmoid(W_up(silu(W_down(n)/4)))             W_down [256,8192], W_up [8192,256]
    x = mean_over_4_branches(m * n)                  -> H, block input
    c = 2*sigmoid(W_inj(n)/4)                        W_inj [4,8192]
    y = block(x);  r_new = r + c_b * y (each branch b)   (r = un-normalized input stream)
- Layer types: 3x linear_attention (Gated DeltaNet) then 1x full_attention (QSA), repeated 10x (layers 3,7,..,39 are QSA).
- GDN: 16 QK heads x128, 32 V heads x128; in_proj_qkv [8192,2048] (q 2048|k 2048|v 4096), in_proj_z [4096,2048],
  in_proj_a/b [32,2048]; causal depthwise conv1d k=4 over the 8192 qkv channels + silu; l2norm q,k; q scale 1/sqrt(128);
  g = -exp(A_log)*softplus(a+dt_bias), beta = sigmoid(b); delta rule state [32 heads,128,128] fp32 (k heads repeat 2x);
  output RMSNormGated (weight w, NOT 1+w) times silu? -> config output_gate_type="sigmoid": gate=sigmoid(z); out_proj [2048,4096].
- QSA (full_attention layers): q_proj [8192,2048] -> per head (q 256 | gate 256), 16 heads; k,v [512,2048] (2 KV heads, d=256);
  q_norm/k_norm RMSNorm(1+w) per head; partial RoPE on first 64 dims (rope_theta 1e7, mrope interleave irrelevant for text:
  all 3 position grids equal); out = attn * sigmoid(gate); o_proj [2048,4096].
  Indexer: index_qk_proj [640,2048] -> 4 q heads x128 + 1 k x128; q_layernorm(1+w), rope; keys are pooled per group of 4
  tokens (mean of raw k), k_layernorm, rope at group-start position; score = sum_heads relu(q.k)/sqrt(128); top 512 groups
  (=2048 tokens) among complete groups + the incomplete tail group (<=3 tokens) are attended. Below 2048 tokens of context
  it is plain causal attention.
- MoE: 256 experts top-8, softmax then top-k then renormalize (norm_topk_prob: check config default), expert inter 512
  (gate_up_proj [256,1024,2048], down [256,2048,512]); shared expert inter 512 scaled by sigmoid(shared_expert_gate [1,2048]).
- PLE (layer index 1 only, before its attn GR): hashed bigram/trigram ids (16 heads, 128-d each -> 2048) from a 10M-row-ish
  table (128 shards, ~20B params, ~40 GB bf16), key_proj [8192,2048], value_proj [2048,2048], group norms, a gate per
  branch, dilated (dilation 3, k=4) depthwise conv over 8192 channels with silu; added to the 4H stream.
- Active params per token ~3.4B (incl. LM head 0.51B). KV per token: 10 QSA layers x (2x2x256) values + indexer 128 values
  per 4 tokens per layer. GDN state per user: 30 layers x 32x128x128 fp32 + conv states.
- Sampling defaults (generation_config): temperature 1.0, top_p 0.95, top_k 20. EOS 248046, 248044.
