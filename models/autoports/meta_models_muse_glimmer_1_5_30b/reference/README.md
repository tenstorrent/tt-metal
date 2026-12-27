# CPU fp32 reference

Data: `/home/ttuser/bringup-muse-opus56/work/ref/` (not in git). Code: this folder, CPU torch only.

| file | what |
|---|---|
| `model.py` | fp32 text decoder: `run_layerwise` (teacher forcing, one layer in RAM), `Model` (KV cache, prefill, batched steps) |
| `verify_hf.py` | compares `model.py` with HF's decoder layers, all 52 layers |
| `goldens.py` | writes the per-layer goldens |
| `gen_texts.py`, `score.py` | the short teacher-forcing texts (written by the model itself) and their fp32 log-probs |
| `compare.py` | TT logits against the reference: KL mean and p95, top-1, gain, per text and position bucket |
| `long_context.py`, `extend_context.py` | the same at 32768 / 131072 and 524288 tokens of context |
| `drafter.py`, `draft_accept.py`, `verify_drafter.py` | the DFlash-2 drafter in fp32, its acceptance length, checks: DRAFTER.md |
| `bfp.py`, `quant.py`, `gptq.py` | block-float simulation and the precision study: QUANT.md |

## Verified against HF (2400 tokens, real weights, fp32, all 52 layers)

KL mean 2.4e-8, max 5.9e-6, top-1 agreement 100%. HF's masks equal ours:

* full_attention layers (3, 7, ..., 51; no rope): token i sees 0..i.
* sliding_attention layers (the rest; rope theta 500000): token i sees max(0, i-2047)..i: 2048 positions **including itself**.

Chunked prefill (chunk 700) + single steps equal one-shot prefill to 1.6e-5 (logits, 4 layers).

## Facts useful for the port

* Attention scores are bounded: |q.k|/sqrt(128) <= 3.87*sqrt(128) = 43.8, so exp() cannot overflow fp32 and the softmax
  needs no max subtraction in fp32 (sum of 1M such terms still fits). In bf16/fp16 exponent terms, exp(43.8) = 1e19
  fits an 8-bit exponent, not a 5-bit one.
* q is scaled by 3.87 before rope, k is not. Input and pre-ffn norms use eps 1e-5, the two post norms 1e-8; layer norm
  weights are stored as (scale - 1), the final norm's as the scale.
* The embedding is rms-normed after lookup (can be folded into the table: `x * (mean(x^2) + 1e-5)^-0.5`).
* Logits = 20 * tanh(raw * 0.19611613513818404 / 20): monotonic, so top-1/top-k need no tanh, sampling does.
* Rope in fp32 as HF: angle = float(pos) * inv_freq. HF layout: q[..., i] pairs with q[..., i+64].

## Goldens: `/home/ttuser/bringup-muse-opus56/work/ref/goldens/{short,long}/`

`short`: one chat (question, reasoning, answer), 256 tokens at most. `long`: 3008 tokens, the sliding window is active.
`text.txt` is the decoded text. All fp32, positions start at 0. T = number of tokens.

`common.safetensors`: `ids` [T], `embedding` [T, 6656] (normed; the input of layer 0), `last_hidden` (output of layer
51), `final_norm`, `logits_raw` (lm_head output), `logits` (after multiplier and softcap). In `long` the two logits are
the last 512 positions only.

`short/all_layer_inputs.safetensors`: `layer_inputs` [52, T, 6656].

`layer_XX.safetensors` for layers 0, 1, 2, 3, 7, 27, 51 (`goldens.py --layers` for others):

| key | shape | meaning |
|---|---|---|
| `input` | [T, 6656] | layer input |
| `attn_norm` | [T, 6656] | after input_layernorm |
| `q` | [32, T, 128] | after qk-norm, 3.87 scale and rope (no rope in layers 3, 7, ...), HF rope layout |
| `k` | [2, T, 128] | after qk-norm and rope: what the KV cache holds |
| `v` | [2, T, 128] | values |
| `attn_out` | [T, 4096] | attention output, heads concatenated, before the gate |
| `attn_gate_logits` | [T, 4096] | self_attn.gate_proj(attn_norm), before sigmoid |
| `attn_gated` | [T, 4096] | attn_out * sigmoid(gate) = o_proj input |
| `attn_o` | [T, 6656] | after o_proj |
| `resid_mid` | [T, 6656] | input + post_attention_layernorm(attn_o) |
| `ffn_norm` | [T, 6656] | after pre_feedforward_layernorm |
| `ffn_gate`, `ffn_up` | [T, 19968] | mlp.gate_proj (before silu), mlp.up_proj; `short` only |
| `ffn_gated` | [T, 19968] | silu(gate) * up |
| `ffn_down` | [T, 6656] | after down_proj |
| `output` | [T, 6656] | resid_mid + post_feedforward_layernorm(ffn_down) |

## Teacher-forcing sets

`work/ref/short/`: 14 texts (reasoning, code, agentic with a real read-only tool loop), positions 0..2K, about 5.3K scored.
`work/ref/mid/`: chain_a, chain_b, chain_agent (2.8K-3.6K tokens, eval-like) and golden_long (stress text, not a bound).
`work/ref/long32k/` (`agent_32768`), `work/ref/long128k/` (`agent_131072`): an agentic session that reads source
files, exactly N tokens (`prefix` in texts.json), then a user question and the model's own answer. Prefill `ids[:N]`, then
feed `ids[N:]` one token at a time. Scored: question and answer (positions N..), and inside the prefix a user question plus
model-written answer near 8K and 16K (131072 also near 32K, 64K, 100K); those answers come from the short set, they were not
generated in this context. Tool output and the scripted tool calls are not scored. `kv_XX.safetensors`: fp32 `k`, `v` after
the prefix, `k0` = position of the first entry (sliding layers keep the last 2047). `answer.txt`: the decoded end.

| context | scored | fp32 NLL of the text | prefix time, 6 cores | peak RSS |
|---|---|---|---|---|
| 32768 | 703 at 8.9K, 636 at 17.1K, 741 at 32.8K | 0.75, 0.89, 0.53 | 44 min (12.4 tok/s) | 67 GB, mapped weight files included |
| 131072 | 703 at 8.9K, 636 at 17.1K, 635 at 32.0K, 724 at 65.1K, 636 at 100.9K, 741 at 131.1K | 0.75, 0.89, 0.69, 0.39, 0.59, 0.61 | about 3.7 h | 61 GB |
| 524288 | the 131072 rows up to 100.9K, 937 at 262.9K, 615 at 394.5K, 748 at 524.3K | 0.66, 0.43, 0.64, 0.59 | 393K new tokens in 29 h with pauses; about 22-24 h without | not recorded |

Both shorter texts share their first 32021 tokens and were computed separately: on the 1339 scored rows in common top-1 is equal everywhere, KL
at most 2.9e-4 (fp16 storage).

`extend_context.py 524288` continued the 131072 text to 524288 (`work/ref/long512k/`, `agent_524288`, 5634 rows). The turns after 262144 and
393216 are pasted from the short set; the answer after 524288 was written in this context, cut at 640 tokens. `partial/`: the text and
rows without that answer. K and V per segment: `seg_S/kv_XX.safetensors`. Computing in segments was checked against one pass on 8 layers:
log-probs equal within fp16 storage (0.016). Nothing beyond 32K was compared with HF. All long runs keep their state per layer: run
the command again to go on.

`texts.json`: [{name, kind, ids, kinds}]; `kinds` per token: 0 system, 1 user, 2 written by the model, 3 tool output (never
scored). `<name>.safetensors`: `pos` [P] (row r is the distribution after `ids[:pos[r]+1]`), `logprobs` [P, 202048] fp16,
`lse` [P] (softcapped logits = logprobs + lse).

    python compare.py work/ref/short TT_DIR     # TT_DIR/<name>.safetensors: logits [P, V], or [Q, V] with pos [Q]

or `compare.compare_text(set_dir, name, tt_logits, tt_pos)` and `compare.report({name: result})`.
