# DFlash-2 drafter: semantics

`meta-models/Muse-Glimmer-1.5-30B-assistant`, 2.8B parameters, 5 layers. `drafter.py` is the fp32 reference,
`draft_accept.py` measures acceptance, `verify_drafter.py` checks the code against installed implementations.

Sources, read and not executed unless said:

- **V**: vLLM 0.32.0 in python_env: `model_executor/models/qwen3_dflash2.py`, `qwen3_dflash.py`,
  `v1/worker/gpu/spec_decode/dflash{,2}/speculator.py`, `eagle/eagle3_utils.py`. The only code with the DFlash-2 parts.
- **H**: transformers in python_env: `models/muse_glimmer_assistant`, `generation/candidate_generator.py`
  (`DFlashTokenCandidateGenerator`). DFlash without convolutions and selector; everything else is the same.
- **B**: inco.ai/blog/dflash2. **C1**: config of `incoai/Muse-Glimmer-30B-DFlash2`, the DFlash-2 drafter for Glimmer 1.0.

## One step

State: the target has run positions 0..s-1; token s (the anchor) is emitted and not yet run.

1. **Context features.** Outputs of target layers 1, 13, 25, 37, 49 (0-based; HF `hidden_states[id + 1]`): the residual
   stream after the whole layer, no final norm. Concatenated in that order: 33280 values per position. (V, H)
2. **Context.** `c = hidden_norm(fc(features))`. All norms are RMS norms, eps 1e-5, the weight is the gain itself (not 1 + w as
   in the target). (V, H)
3. **Context K/V per drafter layer.** `k = rope(k_norm(k_proj(c)))`, `v = v_proj(c)`. No input_layernorm and no convolution on
   the context: K/V are computed once per target token and cached. 8 KV heads, 32 query heads, head size 128, scale 1/sqrt(128);
   q_norm and k_norm per head. Rope theta 5e5 at absolute positions, HF half layout (pairs i, i + 64), in all five
   layers. (V, H)
4. **Block.** n = 1 + K tokens at positions s..s+K: the anchor, then K times token 201818. Embedding: the target's table **without**
   the target's rms norm, scale 1. (H says so in a comment; V shares the raw table and `input_embedding_scale` is not in
   the config.)
5. **Layer.** `h = input_layernorm(x)`; kernels `d = kernel_projection(h)` as [2 sides, 2 taps, 416 groups];
   `x += conv_1(o_proj(attention(conv_0(h))))`; the same with post_attention_layernorm, mlp_conv and the MLP
   (`down(silu(gate) * up)`). Both sides' kernels come from the same h, before the first convolution. (V)
6. **Convolution.** `out[t] = (base[side,0] + d[t,side,0]) * h[t] + (base[side,1] + d[t,side,1]) * h[t-1]`, base per channel,
   d per group of 16 consecutive channels. At the anchor (t = 0) the second term is absent: nothing crosses from the
   context or an earlier block. (V; B: "block-local and stateless")
7. **Attention.** A query sees every context position in its window and the whole block, in both directions. Window: positions
   > own - 2048 (V). H's mask is one position longer (distance <= 2048); 1 key of 2048, not resolved.
8. **Output.** `h = norm(x)` at the K mask positions; the mask at s+i predicts the token at s+i. The anchor's output is unused.
9. **Candidates.** Top 16 of `lm_head(h)` (the target's head) per position, and their unary logits.
10. **Selector.** `score[i, a, b] = unary[i, b] + sum_r pred[a, r] * (hidden_projection(h_i))_r * succ[b, r]`; a: the candidates of
    position i-1 (the anchor for i = 1), b: those of position i. (V, B)
11. **Walk.** From the anchor, position by position, over the row of the token chosen before: argmax (greedy), or a draw from
    softmax(row / T) (V's default when the request samples; the target then verifies by rejection sampling). (V)

The block length is 1 + K in V, also for K < 15; the drafter was trained with 16.

## Not confirmed

- **Scale of the unary logits.** V reads `output_multiplier` and `final_logit_softcapping` from `dflash_config`, default 1 and none.
  The 1.5 checkpoint's config has neither; C1 has 0.19611613513818404 and 20.0, the target's own transform. The ranking of
  the unary logits is the same either way; the weight of the pair term is not (5.1 times larger with the transform). Both are
  measured below. `scaled` = with the transform, `raw` = V with the checkpoint's config as it is.
- The published acceptance of the 1.5 drafter comes from comments and descriptions of vLLM PRs, on other texts (below).
