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

## Points that needed a decision

- **Scale of the unary logits: raw.** V reads `output_multiplier` and `final_logit_softcapping` from `dflash_config`, default 1
  and none. The 1.5 checkpoint's config has neither; C1 has 0.19611613513818404 and 20.0, the target's own transform. Measured on
  GPQA, K = 15, whole sample, tokens per step: raw 4.84 greedy and 5.25 sampled, with the transform 3.56 and 1.76. So the config
  is meant as it is.
- **Window edge: not confirmed.** V reaches 2047 positions back, H 2048. `drafter.py` follows V. The effect was not measured.

## Checks (`verify_drafter.py`)

Random features, 2300 positions, blocks at 700 and 2300. With the convolutions set to identity the forward equals H's model,
its window set to ours, to a relative 1e-6. Convolution and selector scores equal V's functions exactly. V's functions are taken out
of the source file: importing vllm in python_env imports ttnn.

## Acceptance (`draft_accept.py`)

Tokens per step = accepted drafts + 1. Text the target sampled at T 1.0, top_p 0.95, top_k 64. fp32 target features, fp32
drafter, block 1 + K. *Steps*: the next draft starts where the last step ended, as a server does; steps that start in the first 16
positions of a stretch of 48 are left out. *Positions*: mean over all start positions; higher, because random positions fall into easy text
more often than steps do. Greedy: argmax walk, accepted when equal to the sampled token. Sampled: expected value for drafts drawn at
T 1 with rejection sampling. 95% intervals: bootstrap over the questions.

GPQA, the 10 replies of the eval build b2, each cut to 2000 tokens, 4 stretches each (1920 positions). Most replies begin by restating
the question, which drafts almost perfectly and weighs too much in the cut texts; the first columns leave the first 300 reply tokens out
(1374 positions). That split was chosen after seeing the data.

| K | greedy, steps, after 300 | sampled, steps, after 300 | greedy, steps, all | sampled, steps, all | greedy, positions, all |
|---|---|---|---|---|---|
| 3 | 2.78 [2.52, 3.06] | 2.95 [2.70, 3.21] | 2.97 [2.74, 3.21] | 3.13 [2.92, 3.35] | 3.17 [2.96, 3.36] |
| 5 | 3.31 [2.87, 3.88] | 3.60 [3.17, 4.10] | 3.63 [3.23, 4.12] | 3.92 [3.55, 4.36] | 4.16 [3.77, 4.56] |
| 7 | 3.53 [3.00, 4.23] | 3.94 [3.39, 4.68] | 4.01 [3.52, 4.65] | 4.44 [3.93, 5.13] | 4.98 [4.42, 5.59] |
| 11 | 3.82 [3.11, 4.83] | 4.28 [3.55, 5.33] | 4.34 [3.66, 5.27] | 4.82 [4.14, 5.83] | 6.32 [5.33, 7.34] |
| 15 | 4.07 [3.20, 5.53] | 4.49 [3.63, 5.76] | 4.84 [3.96, 6.31] | 5.30 [4.40, 6.59] | 7.45 [6.02, 8.90] |

First i drafts all accepted, K = 15, greedy, all positions, %: 85 72 62 54 48 42 39 36 34 32 31 29 28 27 26. The target's own
top-1 is the sampled token at 84-92% of the model-written positions.

Without the selector (each position's argmax), steps, after 300: K = 3 2.76, 7 3.35, 15 3.85.

**Drafts drawn with the target's own random number: no gain** (`draft_coupled.py`, 2026-12-27; same prompts and starts, steps, after 300). The device draws token t by its number u(seed, t), known before the target runs: the first of the sorted
candidates whose cumulated weight exceeds u. The walk can use the same number on the drafter's scores, so where u is large it drafts the second candidate, not the first, which must fail there. Exact for the same reason as now; about 0.02 ms per cycle.
Hoped for: up to the 6 to 10 % of the sampled column. Tokens per cycle against the greedy walk [95 % over the ten prompts]:

| drafter temperature | K 15 | K 7 | K 3 | K 1 |
|---|---|---|---|---|
| greedy | 4.07 | 3.53 | 2.78 | 1.77 |
| 0.4 | x 0.975 [0.92, 1.02] | x 1.006 [0.98, 1.04] | x 0.989 [0.97, 1.01] | x 1.001 [1.00, 1.01] |
| 0.6 | x 0.957 [0.90, 1.01] | x 1.008 [0.98, 1.03] | x 0.998 [0.98, 1.02] | x 1.005 [1.00, 1.02] |
| 0.8 | x 0.945 [0.88, 1.00] | x 1.002 [0.98, 1.03] | x 1.000 [0.98, 1.02] | x 1.009 [0.99, 1.03] |
| 1.0 | x 0.938 [0.87, 1.00] | x 0.986 [0.95, 1.01] | x 0.985 [0.96, 1.01] | x 1.007 [0.99, 1.03] |

Where the target leaves its first token, the drafter's order of the others does not tell which one it takes. Estimated 1 h, took 0.7 h (study and device code; the code never ran and is not kept).

SWE-bench Pro, the first 12500 tokens of the two b2 runs (788 positions), greedy, steps: K = 3 3.01, 7 4.24, 15 5.68; tool calls alone
7 6.38, 15 10.28. Without the selector 2.97, 4.30, 5.77. Two tasks: no useful interval. Used are the turns whose prompt has the
server's token count within 8 tokens.

Published for this drafter (a comment on vLLM PR 75696, K = 15 by the model's guide): GSM8K 4.42, MATH-500 4.45, HumanEval 4.29, MT-Bench 3.05.
The 5.70 of B is for Glimmer 1.0.

bfp8 and bfp4 drafter weights were not measured here; the run was dropped when the device had measured them on the same texts.

## Files, `work/ref/draft/`

- `goldens/agent_requests.safetensors`: two 16-token blocks (starts 1370 and 2060): features, context, per layer k and v of context and
  block, kernels, convolution and matmul outputs; hidden, candidates, logits, scores [block, step, predecessor, candidate], draft.
- `fp32/NAME.safetensors`: per text ids, feats [T, 33280], the target's top 64. `d_fp32*/`: drafts per start position.
