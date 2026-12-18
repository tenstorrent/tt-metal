# fp32 CPU reference and goldens: google/gemma-4-12B-it (text path)

Code (committed): `fp32_ref.py` (library+CLI), `kl.py`, `make_texts.py`, `make_long.py`, `run_short.py`, `texts/*.json`.
Large outputs (not committed): `/home/ttuser/bringup-gemma4-12b-p150/work/goldens/` (this file is copied there as README.md).

Reference = HF `Gemma4UnifiedForCausalLM` (transformers 5.16.1) built from the text config of the unified checkpoint (rev 43c9d014),
every `model.language_model.*` tensor copied bf16 -> fp32 (666 tensors, `layer_scalar` buffers included; exact equality re-verified,
see `weights_verify.json`), all math in fp32 (RMSNorm, RoPE, attention, GELU-tanh, softcap 30), embedding scale = fp32 sqrt(3840)=61.9677
(a bf16 scale 62.0 changes the output distribution by KL 4.5e-6 mean, so it does not matter). Attention: SDPA for scoring, explicit
softmax(QK^T+mask)V for goldens (they agree to rel L2 <= 1.6e-5 per layer output, see `meta.json`).

Conventions: position p = input index p; its output distribution is for token p+1. A position is "scoreable" if token p+1 is
system/user/model-written (not tool output, not a `<|turn>role\n` header, not `<bos>`). Sliding window = 1024 (token i sees j with i-1024 < j <= i).

## short/<text>/  (texts: reasoning S=608, code S=570, agentic S=474, window1536 S=1536)
- `ids.pt` int64 [S]; `embeddings.pt` fp32 [S,3840] (scaled embedding = layer 0 input)
- `layer_XX.pt` (XX=00..47), dict: `input` [S,3840], `output` [S,3840] (after layer_scalar), `k` [kv_heads,S,head_dim] (after k_norm + RoPE),
  `v` [kv_heads,S,head_dim] (after v_norm; for full layers V = v_norm(raw k_proj)), `layer_type`, `layer_scalar`.
  Sliding layers: q 16 heads x 256, kv_heads 8, head_dim 256. Full layers (i%6==5): q 16 x 512, kv_heads 1, head_dim 512.
  Layers 00 and 05 also have `intermediates` (all fp32, [S, ...]): input_layernorm [S,3840]; q_raw, q_after_norm, q_after_norm_rope [S,16,hd];
  k_raw, k_after_norm, k_after_norm_rope, v_after_norm [S,kvh,hd]; attn_out_pre_oproj [S,16*hd]; o_proj, post_attention_layernorm,
  residual_after_attn, pre_feedforward_layernorm [S,3840]; gate, up, act_gate_times_up [S,15360]; down_proj, post_feedforward_layernorm,
  layer_out_before_scalar, layer_out [S,3840].
- `final_norm.pt` fp32 [S,3840]; `logits.pt` {`logprobs_fp16` [S,262144] (fp32 log-softmax of softcapped logits, stored fp16), `top1` [S]};
  `logits_last8_raw_softcapped_fp32.pt` fp32 [8,262144] (softcap*tanh(logits/softcap) of the last 8 positions); `meta.json` (agreement with HF layers, timings).
- `window1536` is the first 1536 tokens of long32k: the only per-layer golden longer than the sliding window.

## rope_tables.pt
{sliding_attention|full_attention: {cos, sin [33792, head_dim] fp32, inv_freq}}; HF layout (freqs duplicated, rotate_half pairs i <-> i+head_dim/2).
Full layers: proportional RoPE, theta 1e6, 64 non-zero frequencies exponent 2i/512 (so 64 rotated pairs per half), 192 zero (identity). Sliding: theta 1e4, all 128.

## long32k/
`scores.pt` from `python fp32_ref.py score --text long32k --positions grid:0:512:4,range:32768:33280`; dict `positions` [n] (128 on the 1-in-4 grid in [0,512),
512 at 32768..33279), `logprobs` fp16 [n,262144], `top1`, `target`, `target_lp` (fp32), `entropy`, `quant_kl` (KL cost of the fp16 storage), `scoreable_positions`.
The text (33572 tokens) is `texts/long32k.json`.

## KL for a TT run
`python kl.py --ref <goldens>/long32k/scores.pt --tt tt_scores.pt` where tt_scores.pt = torch.save({"positions": LongTensor[n], "logprobs" or "logits": [n,262144]}).

## Timings (CPU, 10 torch threads, host shared with another run; load average 30-50 on 16 cores)
- load + weight copy 37 s, exact verification of all 666 tensors 9 s; model RSS ~49 GB (+~2 GB KV at 33K tokens).
- Per-layer goldens (explicit fp32 layer path + HF cross-check): ~75 s per 600-token text, 209 s for window1536.
- Scoring: 80-140 s per 1K tokens (chunk 1024; ~22 GFLOP/token on ~160-250 GFLOP/s).  2K-token timing run: 183 s (89.6 s/1K).
  Estimate for 33,280 tokens before the long run: 33.3 x 89.6 s = ~3.0e3 s linear + 20-60 % for attention at 33K = 1.0-1.3 h.
  Actual: 2761 s = 46 min (83 s/1K; the other run's CPU load dropped during it).
- Self-checks: `python kl.py --selfcheck <scores.pt>` (KL vs itself = 0 exactly); `python tiny_chunk_check.py` (chunked DynamicCache
  scoring == one-shot past the sliding window on a tiny random model, with a window control).
- Reference sanity (code text): top-1 == next token on 65-73 % of model-written positions, mean NLL ~2.0-2.5 nats on text written by another model.
