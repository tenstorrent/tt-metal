# fp32 CPU reference and goldens

Code here, data in `/home/ttuser/bringup-hy41-opus56/work/goldens/<text>/` (`HY_GOLDENS` overrides). CPU only.

| File | Use |
|---|---|
| `hy_ref.py` | layer-streamed fp32 forward, several sequences at once; `HyRef(tf=...)` transforms weights |
| `check_hf.py` | proof against HF's classes (runs in `ref/venv` with the PR tree, see its docstring) |
| `texts.py` | the fixed texts: tokens, roles, masks |
| `make_goldens.py` | `short` (resid, stages, logits), `long` (32768 + 384, resumable), `ids` (token files, see below) |
| `own_texts.py` | token files for `make_goldens.py ids` from the eval proxy's log: one-turn replies, agent conversations, the 131072 text |
| `sampler.cpp`, `sampler_check.py` | the device sampler's arithmetic on the host, its draws against softmax(logits / T) |
| `sampled.py` | were the served tokens drawn from the fp32 distribution at the serving temperature |
| `end_token.py`, `end_token_list.json` | the token after a finished JSON reply: boards against fp32, by a rule fixed beforehand |
| `goldens.py` | loader: `Golden("reason").stage(1, "top_ids")` |
| `metrics.py` | KL(ref \|\| test) mean/p95, top-1, per position bucket |
| `quant_sim.py` | simulated bfp8/bfp4 weights, `--selftest` against tt_metal's packer rules |

Texts: `reason` 2027, `code` 1899, `agentic` 1634, `mixed4k` 4096 (first 4096 tokens of `long32k`; the only short text in which
the sparse attention drops groups, needs T > 2048), `long32k` 33152 tokens. Masks are over target tokens: logits row i
predicts token i + 1. The texts are written by hand or are repo files; they are not samples of the model.

## Files per text
- `tokens.npy` int64 [T], `roles.npy` (0 template/system, 1 user, 2 assistant, 3 tool), `model_mask.npy`, `score_mask.npy`
- `resid_LL.safetensors`: `resid` [T, 4, 3072] fp32, the input of layer LL before its engram addition; `resid_42` is the last
  layer's output. The output of layer L is `resid_(L+1)`.
- `final.safetensors`: `hidden` [T, 3072], the input of lm_head. `logits.npy`: fp32 [T, 120832].
- `stage_LL.safetensors` for layers 0 (sparse attention, dense MLP), 1 (sparse, engram, MoE), 2 (sliding), 5 (sparse),
  11 (sliding, engram)
- `long32k`: `logits.npy` at `logit_positions.npy` (512 spread over 0..32511, then the last 640), `final` for all positions,
  `resid_last640_LL`, `selected.safetensors` `layer_LL` [16, 511] prior groups of the last 16 positions (-1 = none).

## Goldens from token files (text the served model wrote)
`make_goldens.py ids NAME=FILE [NAME=FILE ...] --threads 8`, then `Golden("NAME")` and `metrics.py --text NAME`.
- FILE: a .json object or .npz with `ids` [T] (the whole sequence, prompt and template included) and `mask` [T], 1 where the model wrote the
  token (its closing token too, if it generated it). A `source` string in the json is kept in `source.json` with the file's sha256.
- Written: `logits.npy` at `logit_positions.npy` (the rows that predict a masked token, i - 1 for token i, and the last row), and the files of
  `long32k`: `final` for all positions, `resid_last640_LL`, `selected`. No stages. `roles` is 2 where masked, else 1; `score_mask` = `model_mask`.
- A logits row is 483 KB: 4 GB for 8300 masked tokens.
- The same command resumes after an interruption (state every 3 layers). A name that holds another text is refused.
- Checked with the first 900 tokens of `reason` and 700 of `code`, killed at layer 24 and resumed, against the short goldens: `code`
  KL at most 2e-11. `reason` KL at most 1.3e-3 and 1 of 714 argmaxes differs: at layer 15, position 416 the 16th and 17th experts score
  0.173274353 and 0.173274338, one fp32 step apart, and the pick depends on the batch. Expect such ties in any comparison of two runs.

## The served model's own replies: `own_*`
From GPQA-10, run `gpqa10_a` (server build 2daf31a9dd6, thinking on, temperature 0.9, top_p 1), made with `own_texts.py reply`:

| Text | Item | Subject | Tokens | The model's | Of them past 2048 | Reply tokens here / served |
|---|---|---|---|---|---|---|
| `own_chem` | recZbxrocrxh9YENH | chemistry | 4237 | 4046 | 2188 | 4046 / 4070 |
| `own_quantum` | recN4DY9Q5V03glmQ, first 4096 | physics | 4096 | 3908 | 2047 | 7983 / 8037 (whole reply) |
| `own_phys` | recLB0EkQ54bYVhnd | physics | 2238 | 2023 | 189 | 2023 / 2043 |
| `own_bio` | recafnH3RRnMBXEb1 | biology | 1479 | 1211 | 0 | 1211 / 1215 |

- That log has no token ids, so the text was tokenised again. Prompts have the served length and everything decodes to the same text, but the
  replies are 0.3 to 1% shorter: the model did not always split words as the tokeniser does. These are not exactly the served ids. Logs from
  ea23d9d55b2 on have the ids, and `own_texts.py` uses them.
- Not for calibration: these four items, whole replies. Free for it from this run: recE2ihVfqEK4R9d0, recSBcGLPatKb3Ygu, recv7GsQg3f0fvB1f,
  recrHBEJJoDTV05JR, recZt4x514UQNnsgy, recZWeueB7lSPR6wN (77293 served tokens, 88% of them from the last two).
- Simulated device weights (variant A: bfp8, experts bfp4, router bf16; the rest fp32), the model's tokens only:

| Text | n | KL mean | KL p95 | Top-1 % |
|---|---|---|---|---|
| `own_chem` | 4046 | 0.0143 | 0.056 | 95.80 |
| `own_quantum` | 3908 | 0.0181 | 0.074 | 95.19 |
| `own_phys` | 2023 | 0.0121 | 0.056 | 96.74 |
| `own_bio` | 1211 | 0.0296 | 0.142 | 94.63 |
| all | 11188 | 0.0169 | 0.069 | 95.63 |
| all before / from position 2048 | 6764 / 4424 | 0.0178 / 0.0155 | 0.075 / 0.060 | 95.73 / 95.48 |

  The hand-written texts give 0.0106 / 0.057 / 97.02, so they understated the cost of the formats. 1% of the positions hold 24% of the sum.
- The boards agree with the simulation: KL mean 0.0168, top-1 95.6 (one-user program, 0e1ebf65a21), so the weight formats are the device's error.

### Are the served tokens drawn at the temperature asked for? (`sampled.py`, `sampler_check.py`, `tests/test_sampler.py`)
Under fp32 at 0.9 the served tokens are 0.0322 +- 0.0080 nats more surprising than tokens drawn from it:

| Part | Nats per token | Basis |
|---|---|---|
| device error (weight formats) | +0.0152 | the one-user program's logits; most of these tokens came from 16-user steps |
| sampler | -0.0003 +- 0.0005 | its fp32 operations on the host, 2.9 million draws from the logits of `own_*` |
| tokenising again, rest, chance | +0.0170 +- 0.0080 | remainder; needs a reply with served ids to be split |

- The noise is a hash of request seed, position and vocabulary index, a 31-bit uniform and two fp32 logarithms. Over all 2^31 uniforms its mean and
  variance equal those of Gumbel noise to 7 digits; the largest error, 0.29, is at the lowest value, which cannot win.
- On the boards: 148480 sampled draws of the one-user and the 16-user program, from real and from nearly flat logits, at 0.6, 0.9 and 1.2: every token is the one
  the host computes, chi-square within 1.6 standard deviations, excess +0.003 +- 0.003. Draws made 3% too warm fail the test. Not covered: how a
  request's temperature reaches the program.

`own_texts.py session LOG NAME=ITEM --total 33152` makes the 32K text from an agent's conversation; turns that no logged reply matches stay
unmasked. `own_texts.py prompt own_131k` has written `<work>/own/own_131k_prompt.json` (130432 tokens of repository files and a question);
`own_texts.py ask own_131k` sends it to the server and keeps the ids of the reply of at most 640 tokens. Neither text exists yet.

## Stage tensors (H = 32 heads in sparse layers, 64 in sliding ones; G = ceil(T / 4) groups)
| Name | Shape | Value |
|---|---|---|
| `engram_row_ids` | [T, 16] | rows in the layer's flat table, head offsets included; heads 0-7 bigram, 8-15 trigram |
| `engram_rows_raw`, `engram_rows` | [T, 16, 96] | stored rows; after the per-vector fp8 e4m3 round trip |
| `engram_vec` | [T, 1536] | after the per-head RMS norms |
| `engram_gates`, `engram_main`, `engram_add` | [T, 4], [T, 3072], [T, 4, 3072] | sigmoid gates; gamma * norm(value_proj); the residual added |
| `attn_hc_pre_w`, `attn_hc_post_w`, `attn_hc_out` | [T, 4], [T, 4], [T, 3072] | hyper-connection weights and the collapsed stream |
| `attn_in` | [T, 3072] | after input_layernorm |
| `q_a`, `q_a_norm` | [T, 1024] | q_a_proj output, after its norm |
| `latent` | [T, 512] | after kv_a_layernorm |
| `k_rot_pre`, `k_rot` | [T, 64] | shared rotary key before / after rope |
| `q` | [T, H, 256] | 192 plain + 64 rotated channels |
| `index_q` | [T, 16, 128] | index queries, last 64 channels rotated |
| `index_token_keys` | [T, 128] | after token_key_norm |
| `index_group_keys` | [G, 128] | pooled, normed, last 64 channels rotated at position 4g |
| `index_head_w` | [T, 16] | head weights, both 1/sqrt factors included |
| `index_scores` | [T, G] | raw scores, without the causal mask |
| `index_selected` | [T, 511] | prior groups by descending score, -1 = none; the own group is not listed |
| `attn_heads`, `attn_gate` | [T, H, 256] | output per head before the gate; sigmoid(gate) |
| `o_proj`, `attn_out` | [T, 3072] | o_proj output; after post_proj_norm |
| `resid_mid` | [T, 4, 3072] | streams after attention |
| `ffn_hc_pre_w`, `ffn_hc_post_w`, `ffn_hc_out`, `ffn_in` | as above | second hyper-connection, post_attention_layernorm |
| `router_logits`, `top_ids`, `top_w` | [T, 512], [T, 16], [T, 16] | logits; experts by descending biased score; weights after normalisation * 3.998 |
| `moe_in`, `moe_sum`, `moe_up` | [T, 1536], [T, 1536], [T, 3072] | pre_expert_proj output; weighted sum of experts; post_expert_proj output |
| `shared_out` | [T, 3072] | shared expert |
| `mlp_out` | [T, 3072] | layer 0's dense MLP before its norm |
| `ffn_out` | [T, 3072] | after combine_output_norm (layer 0: post_fc2_norm) |

## Proof against HF (fp32, eager attention, PR 50903)
- Tiny random models (6 layers, both attention types, 2 engram layers, a pad token, a non-identity lookup table), max difference
  after the last layer: index_topk 2048 / T 2400: 9.9e-4 of 22.6; index_topk 128 / T 1027: 3.7e-4 of 28.5; index_topk 64 /
  T 2400: 5.5e-4 up to layer 4, then 2.97 (rel. L2 2.9e-3) at layer 5, the last sparse layer. There 1 of 2400
  queries selects another group (scores 1.558547 and 1.558554, a tie within rounding); layers 0 and 1 select identically.
- Real layers 0, 1, 2 on 2600 tokens (552 queries with a cut prefix): max difference 9.5e-7, 1.2e-6, 5.3e-3 of 2.1; selected
  tokens identical for every query in layers 0 and 1; top-16 experts differ for 1 of 2600 tokens in layer 2 (smallest gap
  between the 16th and 17th biased score there is 3e-8), which is the 5.3e-3.
- Layers 3-41 were not compared with HF directly; they run the same code.

## Semantics that are easy to get wrong
- Engram hash multipliers are drawn from the *range* of the lookup table (max + 1 = 92620), not its length (120818). HF's
  constructor uses the length and its loading path replaces it. Mean row norm at layer 1, bigram / trigram heads: 92620
  11.07 / 9.87, 120818 8.39 / 9.12, random rows of the same heads 8.38 / 9.12, so only 92620 finds trained rows. The wrong choice costs only KL 0.10 / top-1 93% on the assistant's tokens (hand-written).
- `config.json` says `engram_fp8_embedding: false`; HF discards the flag and always does the fp8 round trip. The goldens follow HF.
  Without it: KL mean 0.0011, top-1 99.1% on the assistant's tokens (hand-written) (code + agentic).
- Engram RMS norms use eps 1.19e-7 (nn.RMSNorm's fp32 default); in a bf16 HF model the default would be 7.8e-3. All others: 1e-5.
- The own group is always recalled besides 511 prior groups, so 2045 to 2048 tokens are visible. Up to T = 2048 nothing is dropped.
- Layer numbers in the config's `engram_*` keys are 1-based (2, 12, 22, 32), and so is the seed (10007 * layer number).
- lm_head is stored in bf16 and applied in fp32 (`enable_lm_head_fp32`); it is not tied to the embedding.
- System, user and tool tokens are predicted badly by this model and react strongly to tiny changes (KL up to 5.9 from the fp8
  round trip alone). Set accuracy bounds on `model_mask`.

## Timings (Ryzen 9700X, 8 threads)
- `long32k` (33152 tokens): 4685 s with other CPU jobs running beside it, 43 to 300 s per layer; the undisturbed layers took about 45 s.
  By part: experts 1438 s, sparse attention 1438 s, attention projections 625 s, sliding attention 679 s. Peak RSS 13.7 GB.
- The fp32 model at the last 640 positions of `long32k`: top-1 61.7%, NLL 1.45 on 639 of the assistant's tokens. That answer was written by
  hand, so these numbers describe the text, not a defect.
- 131072 tokens, 6 threads on 3 cores: 7 to 9 h. Everything but the sparse attention 3.2 h (scaled from `own_*`), sparse attention 3.5 to 5.5 h
  (5.2 M query-key pairs/s measured on 131072 keys; 72% to 100% of the 103 G pairs, 72% is the share at 32K). On all 8 cores, idle: 4 to 5 h.
  Peak RSS about 31 GB: 8.0 / 9.9 / 13.7 GB at 1.6K / 12K / 33K tokens lie on a line. Disk: 3 GB, and 6.4 GB for the state while it runs.

## `own_swe32k`: the accuracy text at 32K
36864 tokens of one trajectory of `swe-short-2` (served by 9ce1b20a885 beside other users, temperature 0.9), for measuring only. Built by
`own_texts.py served`: the agent sends earlier replies back as text and the server tokenises them again, 18 of the 38 differently; here every
reply stands with the ids the model generated (their text is equal in all 38). Scored are only those, by position of the token:

| 0-2K | 2K-8K | 8K-16K | 16K-24K | 24K-30K | 30K-36K | 16K-36K | all |
|---|---|---|---|---|---|---|---|
| 0 | 274 | 1415 | 6776 | 5273 | 3771 | 15820 | 17509 |

It replaces `long32k`, whose assistant turns are written by hand, as the accuracy figure at 32768. The task (an Ansible issue) belongs to a
reported eval, so nothing may be fitted on it.

## GPTQ rounding of the experts (`gptq.py`, `gptq.cpp`, `calib_prompts.py`): second try, in progress
Gate: relative error of `moe_sum` on the golden stages at most 0.6x of plain bfp4. Error at the assistant's (hand-written) tokens:

| Layer | Plain bfp4 | GPTQ | Ratio | Ratio per text, all tokens: reason / code / agentic / mixed4k |
|---|---|---|---|---|
| 2 | 0.0928 | 0.0580 | 0.625 | 0.62 / 0.63 / 0.57 / 0.58 |
| 5 | 0.0951 | 0.0729 | 0.767 | 0.82 / 0.74 / 0.70 / 0.71 |

Layer 11 was not measured, no codes were written, no KL was simulated. Calibration: 76570 tokens in 43 sequences, none written by this model
(sources in `<work>/calib/sources.json`). Code answers were added after a first gate on layer 2 (0.675x, `code` worst), and the options were
changed after it on held-out calibration sequences of layer 2, so layer 2 is not an untouched test.
- On a sample of layer 5's experts, the down projection's part of the error falls to 0.81x of plain. Doubling the calibration data gains 2%;
  adding the other half of the same golden texts gives 0.57x (optimistic: same documents). So the text matters more than its amount.
- No useful gain: coordinate descent after the sweep, scaling hidden units or inputs to fit the exponents, reordering outputs, fitting down to
  the rounded gate_up, statistics of tokens routed to other experts.

### Second try: what it is worth (bound of 2026-12-26, before any weights were built)
Where the KL of 0.0169 comes from, simulated on own_phys + own_bio (3234 of the model's own tokens), `quant_sim.py`:

| Weights | KL mean | top-1 |
|---|---|---|
| A: as on the boards (dense bfp8, experts bfp4) | 0.0186 | 95.9 % |
| E: only the experts bfp4, everything else fp32 | 0.0183 | 96.2 % |
| C: everything bfp8 | 0.0019 | 98.9 % |

So the bfp4 experts carry nearly the whole error and bfp8 plus the router about 0.002: better bfp4 values are the only thing worth fitting.

Energy of the experts' output error against plain bfp4 (`gptq.py bound`, every 8th expert, the model's own tokens of held-out sequences;
KL goes about with this energy):

| Layer | calibrated on 34K tokens of served replies | on 77K tokens of other text (`<work>/calib`) | both |
|---|---|---|---|
| 2 | 0.370 | 0.475 | 0.365 |
| 5 | 0.487 | 0.672 | 0.480 |
| 11 | 0.374 | - | - |
| 20 | 0.746 | - | - |
| 30 | 0.556 | - | - |
| 41 | 0.436 | - | - |

Per text, calibrated on the replies: 0.32 to 0.60, except own_bio on layer 5 (0.713) and all four on layer 20 (0.70 to 0.79). Text of the same
kind as the test text is worth more than twice as much other text (layers 2 and 5). Mean ratio of the six layers 0.50, so the expected KL is
0.0169 - 0.015 x 0.50 = **about 0.0095** (the first estimate, 0.008, rested on layers 2, 5 and 11 only). It counts every layer the same, which
is not measured. The gain stays above the 0.003 that would have stopped the work. Calibration and test text come from the same eval here;
the shipped weights will not have that advantage.

### Measured with weights fitted on GPQA replies (test only, deleted): the gain does not carry over to other text
All 41 layers fitted on the 34K tokens of served GPQA replies (`gptq.py run`, 65 min at 6 threads), KL of the whole model simulated
(`quant_sim.py --variants G`), assistant's tokens, +- from a bootstrap over blocks of 64 tokens:

| Text | n | plain bfp4 | fitted | gain |
|---|---|---|---|---|
| own_chem | 4046 | 0.0143 | 0.0085 | 0.0057 +- 0.0008 |
| own_quantum | 3908 | 0.0181 | 0.0146 | 0.0035 +- 0.0009 |
| own_phys | 2023 | 0.0121 | 0.0090 | 0.0031 +- 0.0010 |
| own_bio | 1211 | 0.0296 | 0.0247 | 0.0049 +- 0.0023 |
| the four | 11188 | 0.0169 | 0.0125 | 0.0044 +- 0.0005, top-1 95.63 -> 96.09 |
| reason, code, agentic (hand-written) | 4389 | 0.0106 | 0.0102 | 0.0005 +- 0.0005 |

- The energy ratio forecast 0.0095 and the model gives 0.0125: the ratio (twelve layers, mean 0.55) is no reliable forecast of the KL.
- On other kinds of text there is no measurable gain. Whether a broad calibration text changes that is what the generated set has to show.
- Fitted weights can fail where plain ones do not: on a few prompt and tool tokens of `reason` and `agentic` the KL rises from 0.05-0.4 to 9-15;
  mean on the user's tokens of `reason` 0.13 -> 0.29. Likely cause, not tested: experts that saw few tokens (above layer 1 some saw none, median
  340 to 411 on layers 20, 30 and 41). So the gate also has to look at the largest errors, on all tokens and not only the assistant's.
- `tests/test_image.py` with the recipe: layers 2 and 20 pass, sampled tiles equal to the codes.

### Calibration text: generated, never an eval's text (`calib_prompts.py`)
No text of an eval we report may be fitted on, GPQA replies included, so the calibration text is generated: 82 prompts written here (34
science and maths questions with long reasoning, 12 code, 10 agent sessions over this repository's files at the base commit, 12 general
knowledge over the MMLU categories, 10 in German, Chinese, Spanish and French, 4 with thinking off), answered by the served build itself at the
card's sampling (temperature 0.9, top_p 1.0, reasoning_effort high except the four), 16 at a time.
- `calib_prompts.py check` searches every eval text on this machine and every golden text for a shared 8-word run: 18485 files, 6.06 M runs,
  none shared by a prompt. It covers the frozen data under `<work>/evals`, not the user's whole dataset cache, and says little about the
  three Chinese prompts (no spaces between words). Tool output and replies exist only after the run and are not checked yet.
- `serve` asks `/v1/completions` on the rendered prompt's ids, so the ids are the served ones with no second tokenisation, and it probes the
  server with one 8-token request first. It is resumable per prompt (`<dir>/replies/<id>/`); `finish` numbers them for `gptq.py calib` and
  appends the own_* goldens flagged `held_out`, so `calib_data` never fits on them while `bound` can still measure on them.
- An agent session has up to 14 turns: the model's tool calls run in a container without network or mounts (`Box`), which holds the repository's
  files at the base commit without those that `long32k` and own_131k contain. Only generated tokens are marked as the model's own.
- 10861 prompt tokens; about 150K generated is a guess, about 5 minutes of a 16-user server at 600 tokens/s.
- The fp32 pass of `gptq.py calib` costs about 2.0 ms per token and layer (91 s per layer for 45.8K tokens, held-out ones included, 6 threads
  on 3 cores): about 2 h for 80K tokens plus the 12K of own_*, about 4 h for every reply. `finish --tokens 80000` takes one reply of each kind
  in turn up to that size and leaves the rest spare. Doubling the older set gained 2%; whether that holds for this text is not measured.
- Answered on 2026-12-26 by a 16-user build that later stopped once (open defect): 82 replies, 293527 tokens, 194662 generated. They read as
  sane text: no broken characters, no repetition loop (16-token runs, compression ratio). Overlap of replies and tool output with eval and
  golden text: chat markup, licence headers and common Python idioms, and in `46_agent` eight runs of C function signatures, probably from
  code that `long32k` quotes: that session stays out of the fit.
- The caps of the first run were too small: 66 of the 68 long single prompts were cut off while still thinking. `calib_prompts.py more` continued
  them by up to 6000 tokens in the next session: 624805 tokens, 525940 generated; 28 of the 66 then ended by themselves, 38 are still cut.
- Second overlap check, on the whole sequences, against the questions of GPQA and MMLU-Pro, the SWE-bench Pro rows and the task texts of
  Terminal-Bench, and by the names of the tasks in `evals/tasklists.json`: no task's name, no question; shared 8-word runs are counting sequences,
  code idioms and one stock legal phrase.
- The fit takes about 250K tokens of it (`finish --tokens 250000`): all of it would be about 15 h of fp32 on 3 cores.

- `own_texts.py pair DIR ID=NAME` writes one generated reply twice, as the ids served and as its text tokenised again: the difference of
  their fp32 excess (`sampled.py`) is the share of the 0.032 nats that re-tokenising costs, the last part of that split still open.
- `gptq.py table` compares the table `tt/weights/image.py` decodes the codes with against `gptq.cpp` on 4096 random inputs (524288 values,
  0 differ). The first version failed on 0.7% of them: the exponent bytes 1, 2 and 255, which the packer never writes, decode differently
  there. Only 0 and 3 to 254 are compared now, and the table says so.

### The fit on generated text (recipe `gptq2`, 2026-12-26/27)
`HY_OPT='{"n0": 1500, "other": 1.0, "cap": 4000, "cap_from": 10}'`. The options were chosen on calibration replies left out of the fit (`gptq.py tune`, layers 2,
4, 10): `other` 1.0 costs the model's tokens up to 0.005 of the error energy left and gains 0.04 on prompt and tool tokens; `n0` 1500 pulls experts with few tokens
towards what all experts share.
- Layers 1-11 are fitted on 254K tokens (35 replies; the four own_* were carried along, not fitted), layers 12-41 on 133K (two of the four replies of a kind, one
  each of German and Chinese, the three short ones; `last_layer` in sources.json): the host was shared and the full set would have taken until morning. Cost on
  left-out replies: 0.409 -> 0.425 at layer 10, 0.777 -> 0.774 at layer 9; deeper layers not tested. From layer 10 on an expert is fitted on its
  4,000 tokens with the largest routing weights at most (at layer 2 such a cap cost 0.395 -> 0.447, at layer 10 nothing measurable).
- Tokens per expert (after the cap; a token counts for each of its 16 experts):

| Layer | set | fewest | median | | Layer | set | fewest | median | | Layer | set | fewest | median |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 254K | 630 | 6,987 | | 15 | 133K | 177 | 2,897 | | 29 | 133K | 7 | 2,482 |
| 2 | 254K | 676 | 6,327 | | 16 | 133K | 46 | 2,282 | | 30 | 133K | 20 | 2,418 |
| 3 | 254K | 813 | 6,709 | | 17 | 133K | 105 | 2,666 | | 31 | 133K | 37 | 2,592 |
| 4 | 254K | 899 | 6,459 | | 18 | 133K | 6 | 2,659 | | 32 | 133K | 58 | 2,529 |
| 5 | 254K | 286 | 5,749 | | 19 | 133K | 248 | 3,491 | | 33 | 133K | 68 | 2,536 |
| 6 | 254K | 303 | 5,868 | | 20 | 133K | 59 | 2,897 | | 34 | 133K | 63 | 2,445 |
| 7 | 254K | 491 | 5,783 | | 21 | 133K | 299 | 3,573 | | 35 | 133K | 43 | 2,581 |
| 8 | 254K | 333 | 6,209 | | 22 | 133K | 130 | 3,042 | | 36 | 133K | 63 | 2,594 |
| 9 | 254K | 303 | 6,106 | | 23 | 133K | 18 | 2,774 | | 37 | 133K | 46 | 2,680 |
| 10 | 254K | 299 | 4,000 | | 24 | 133K | 13 | 2,823 | | 38 | 133K | 1 | 2,930 |
| 11 | 254K | 402 | 4,000 | | 25 | 133K | 40 | 2,657 | | 39 | 133K | 48 | 2,711 |
| 12 | 133K | 193 | 3,108 | | 26 | 133K | 15 | 2,730 | | 40 | 133K | 11 | 2,484 |
| 13 | 133K | 127 | 3,202 | | 27 | 133K | 15 | 2,619 | | 41 | 133K | 60 | 2,706 |
| 14 | 133K | 203 | 3,253 | | 28 | 133K | 3 | 2,143 | |  | | |  |

- Experts with very few tokens: 17 of 20,992 have fewer than 32 (layers 18-40; one has a single token, in layer 38, and none has zero). They are fitted, not left at
  plain rounding, but hardly on their own tokens: own statistics get the weight tokens / (tokens + 1500). With one token that is 0.0007, so gate_up is
  fitted on the inputs of all tokens of the layer, and down is in effect rounded value by value, with the better of two exponents per block (0.9% of its values differ from
  that). Why that is safe, measured on all 17 (`work/jobs/few_tokens.py`): on 2,000 tokens drawn from the whole layer, almost none of them routed to these experts,
  the output error energy is 0.58 of plain bfp4's (largest 0.64), as for two ordinary experts of the same layers (0.59, largest 0.66); the error of down's
  values is 0.92 of plain, of gate_up's 1.16, as intended by the method (ordinary: 1.19). Those tokens are part of the layer's statistics, so they are not left-out text.
- More tokens for layers 12-41 (`work/jobs/more_tokens.py`, layers 14, 22, 30, 38, judged on five left-out replies): 86K against 37K tokens leave 0.467 / 0.510, 0.537 / 0.582, 0.546 / 0.590 and
  0.721 / 0.772 of plain bfp4's error energy. With an excess falling as 1 / tokens, 254K instead of 133K would bring about 0.010 more, about 0.0001 of KL on own_*, and
  unlimited tokens less than 0.0003, for 7-9 h of host time: not done.

KL to fp32, weights only (`quant_sim.py --compare A,G`), the model's own tokens, +- one standard error over blocks of 64 tokens:

| Texts | Tokens | plain | fitted | gain | top-1 |
|---|---|---|---|---|---|
| own_bio | 1211 | 0.0296 | 0.0217 | 0.0080 +- 0.0033 | 94.63 -> 96.28 |
| own_chem | 4046 | 0.0143 | 0.0094 | 0.0049 +- 0.0007 | 95.80 -> 96.56 |
| own_phys | 2023 | 0.0121 | 0.0077 | 0.0044 +- 0.0011 | 96.74 -> 97.13 |
| own_quantum | 3908 | 0.0181 | 0.0121 | 0.0060 +- 0.0008 | 95.19 -> 95.60 |
| own_*, the four | 11188 | 0.0169 | 0.0114 | 0.0055 +- 0.0006 | 95.63 -> 96.30 |
| held_*, eight generated replies outside the fit | 15474 | 0.0237 | 0.0173 | 0.0064 +- 0.0006 | 94.62 -> 95.55 |
| reason, code, agentic (hand-written) | 4389 | 0.0106 | 0.0083 | 0.0024 +- 0.0006 | 97.02 -> 97.22 |
| own_swe32k, first 24,576 tokens (6,777 of the positions past 16K) | 8466 | 0.0083 | 0.0066 | 0.0017 +- 0.0004 | 97.09 -> 97.45 |
| soak slots 10, 15, 3 (raw documents, no chat template; not in the gate) | 900 | 0.196 | 0.177 | 0.020 +- 0.033 | 94.0 -> 93.2 |

- held_*: agent, biology, chemistry, code, general (philosophy), language (French), maths, physics; first 2048 tokens each, agent 4096. Picked before any KL was
  seen, by a rule: per kind, of the replies outside the fit, one that ended by itself, the shortest first. All eight gain, 0.0023 (agent) to 0.0118 (biology).
- own_swe32k by position: the gain is 0.0019 at 2K-8K, 0.0017 at 8K-16K and 0.0017 at 16K-24K; no position is newly above KL 1. Past 24K not simulated.
- Gate: the own_* mean falls, no own_* text and no hand-written text gets worse: met. No new large error on any token (from below 0.5 to above 1): **missed**. Of the
  model's tokens 4 are new above 1 (largest 1.91) and 11 are gone (12 above 1 before, 6 after); of the prompt and tool tokens of the hand-written texts 13 are new and 51 gone, the largest
  goes from 17.4 to 29.5. Nothing is sampled at those positions; what later tokens read from them is in the KL of the model's tokens.
- In prompts and tool output of a chat this model's predictions mean little even in fp32: nll 6-12 per token there, 0.3-0.9 on its own tokens.
- Images: the default of `tt/weights/image.py` (`HY41_EXPERTS` not set or `gptq2`; `plain` for plain rounding), directory `<work>/weights/8fff61eb29_bfp8_bfp4_gptq2`. How to build them and
  to fit again: README.md of the model folder, "Weights". Everything but the experts is byte-equal to the plain images (layers 0-42).
  `tests/test_image.py`: layers 0-41 pass, sampled expert tiles equal the codes. Layer 42 fails the test's mean bound (0.306 steps, limit 0.3) in both directories
  alike, the two files being equal; largest error there 0.5 steps. The default since 2026-12-27: on the boards KL fell from 0.0169 to
  0.0114 on own_* and from 0.0134 to 0.0084 at 131,072 (REPORT.md section 4).

### Controls of a long reference
`own_131k` (131,072 tokens): the first 2,304 tokens computed alone agree on all 2,048 positions compared, KL at most 2.7e-8. The first 2,048 alone do not at 59
positions, KL up to 0.0131 (limit 0.01, so that control counts as failed): at position 1715, layer 27, the 16th and the 17th expert's scores are 4.5e-8 apart and
rounding decides. With the other expert taken there the short run gives the long run's state to 1.5e-6. Near ties of this kind are in every fp32 pass; both sides
are valid. The scored positions near 131,072 have no second run.

`own_131k_b` (128,000 tokens of prompt, a reply of 3,072): the first 2,304 tokens computed alone agree, KL mean 7.6e-6, max 5.7e-3 (limits 1e-4 and 1e-2). The
served tokens' nll is 0.790; 0.794 +- 0.016 is expected of tokens drawn from fp32 at T 0.9.

`make_goldens.py ids NAME=FILE --rows P[,P...]` (one a text) also keeps what attention holds of the rows before P; `behind` continues other replies from them.
Checked on `own_131k_b`, the reply continued from the rows before 128,000 (10 minutes) against the long pass: KL mean 1.2e-4 and 1.6e-4 in two runs, max 0.023,
top-1 99.6 to 99.7 %. That misses the 1e-4 `on_state.py --check` asks for; 6 layers alone gave 7e-7. What is known of it: one layer at a time, layers 0 to 12
add 1e-7 to 5e-7 (rounding), so the kept rows are right; from layer 13 on single rows jump and later rows read them. One of the first four jumps is a near tie
at the cut of the sparse attention's groups (3e-7 apart), the others were not traced. Noise of 3e-7 on the embeddings, between two continuations, gives 1.5e-5, a
tenth, so rounding of the input alone does not account for all of it. Good enough for the boards' bound (KL 0.020), not for differences below about 1e-3.

### The token after a finished JSON reply (2026-12-27)
In Terminal-Bench some replies go on with `</arg_value>` or `</think>` after their JSON. Does the original model do that? 34 replies without such a token
in their prompt were fixed by length and task before any computing (`end_token_list.json`). E = sum over the replies of the probability, at T 0.9, of any
special token other than the end of turn. The rule: no defect if the boards' E is at most 1.5 times fp32's, or less than 0.5 % per reply above it.

| 34 replies | E | `</arg_value>` | `</think>` | E - fp32, per reply | KL(fp32 \|\| boards), T 0.9 | mean error of p(end) |
|---|---|---|---|---|---|---|
| fp32 | 3.77 | 1.37 | 2.40 | | | |
| plain bfp4 experts, one user | 3.05 | 1.63 | 1.42 | -2.1 % +- 1.7 | 0.030 | 0.046 |
| plain, 16 users | 3.00 | 1.65 | 1.35 | -2.3 % +- 1.8 | 0.033 | 0.053 |
| gptq2, one user | 4.67 | 2.56 | 2.11 | +2.7 % +- 2.0 | 0.034 | 0.050 |
| gptq2, 16 users | 4.20 | 2.25 | 1.95 | +1.3 % +- 1.6 | 0.025 | 0.043 |

All four keep the rule: fp32 gives these tokens as much probability, so they are the model's own. The error of p(end) does not differ between the weights
(gptq2 - plain: +0.004 +- 0.020 with one user, -0.010 +- 0.014 with 16). List 1 (short prompts) holds nearly all of fp32's E (3.62 of 3.77), and nine
replies hold 98 % of it, so these 34 cannot show a difference below about 4 percentage points per reply. Over the 66 texts the boards read, the plain
weights of the eval's build expect 5.4 +- 1.7 such endings; 4 were seen. The KL is a lower bound (the boards' files keep the special tokens, the five
largest and the sum; fp32 has at least 99.85 % of its probability there).

`make_goldens.py ids ... --share` computes the rows of common beginnings once (50,048 instead of 181,784 rows; 1.8 h).

### Text the model only reads: is the swing the boards' or the model's? (2026-12-27)
long32k put behind itself: the second copy starts at 33,152 with the chat header. On positions 33,153 to 33,408 the boards' five ways to read the same tokens
(decode, chunks of 512, 256, 128, 2048) are KL 0.8 to 1.2 apart. `long32k_again` is fp32 of 33,412 tokens (positions 32,768 to 33,411; on the 384 positions it
shares with long32k: KL 7.5e-4, max 0.011). The runs below continue it from its rows before 32,768 (`work/jobs/edge.py`, `formats_131k.py`, `twice_cmp.py`).

| 256 positions | KL mean to fp32 | median | first choice the same |
|---|---|---|---|
| boards, five ways | 1.35 to 1.98, mean 1.79 | 0.51 to 0.75 | 48 to 57 % |
| fp32, noise 1e-2 on old rows and every layer's input, two seeds | 1.35, 1.49 | 0.23 | 56, 63 % |
| fp32, noise of bf16 size (1.6e-3) on the last 644 tokens, three seeds | 0.79 to 0.95 | 0.11 | 65 to 70 % |
| fp32, noise 7e-4 once, behind layer 1 | 0.69, 0.74 | 0.1 | 73 % |
| shipped formats, arithmetic fp32 | 1.88 | 0.46 | 55 % |

The rule (fixed before the runs: at least half of the boards' distance under noise of the boards' size) gives 0.79: the model's own. Noise 1e-2 makes 0.56 of the
latents' error measured on the boards (own_swe32k), the nearest size tried. The shipped formats' run is KL 0.9 to 1.1 from the boards' ways with 256 positions, as they are from each other. In
the first copy (32,768 to 33,151) the same noise gives 0.001 to 0.003.

Growth: 7e-4 to 1.6e-3 a layer becomes 3e-2 to 6e-2 behind layer 25 and stays there. From layer 13 to 25 fp32 grows 10 to 13 times (bf16 size), the boards 7.6 times.
Behind layers 5 to 21 the boards' two ways are 2 to 3 times as far apart as bf16-size noise gives; about 3e-3 a layer gives their curve.

### Written tokens: what makes the boards' distance (2026-12-27)
KL to fp32 of replies continued from fp32's rows with the device's formats, arithmetic fp32 (`formats_131k.py`; sliding and sparse rows, group keys, dense weights,
experts as shipped). The rows before the reply are fp32's, so every line is a lower bound.

| | own_131k_b, 3,071 positions | top-1 | end026, 128 | end030, 128 |
|---|---|---|---|---|
| boards | 0.0138 | 94.99 | 0.0214 | 0.0237 |
| all shipped formats | 0.0110 | 95.96 | 0.0148 | 0.0100 |
| fitted experts only | 0.0101 | 96.22 | 0.0137 | 0.0094 |
| dense only | 0.0025 | 98.11 | 0.0038 | 0.0027 |
| stored rows only | 0.0013 | 98.53 | 0.0013 | 0.0028 |
| all, but plain bfp4 experts | 0.0160 | 95.80 | 0.0168 | 0.0142 |

Fitted experts in layers 1-10 / 11-20 / 21-31 / 32-41 alone, first 1,600 tokens of own_131k_b's reply: 0.0018 / 0.0025 / 0.0040 / 0.0039 (all: 0.0090). No group stands out.
Between our own ways end026 and end030 are 0.0038 and 0.0040 apart in the mean; noise of bf16 size moves fp32 by 0.0018 on both, 0.47 and 0.45 of that (rule: open).

end026 from position 0, the weights' formats on prompt and reply (`formats_full.py`; not in it: stored rows' formats, device arithmetic), the same 128 positions:

| | KL to fp32 | top-1 | KL to the boards' decode |
|---|---|---|---|
| dense only | 0.0047 +- 0.0007 | 96.09 | 0.0202 |
| fitted experts only | 0.0199 +- 0.0035 | 94.53 | 0.0053 |
| all weights | 0.0218 +- 0.0044 | 92.97 | 0.0028 |
| all weights, half layers' output in bfp8 on the prompt's rows | 0.0226 +- 0.0042 | 90.62 | 0.0044 |
| boards, decode / 512 | 0.0215 / 0.0225 | 92.97 / 92.19 | |

So here the formats account for all of the boards' distance, and the older rows' part of it (0.0148 to 0.0218) comes from the weights' formats. Not run: the growth
table behind 8,192, and noise on own_131k_b's written tokens (both stopped before a result, the host was needed).
The scripts of this section and the one above are in `work/jobs/` (not in git), their output in `work/logs/edge_chain*.log`, `formats_layers.log`, `work/again/twice_cmp.txt`.
