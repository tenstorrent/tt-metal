# fp32 CPU reference and goldens (Qwen4-35B-A3B text model)

Run everything with `/home/ubuntu/bringup/ref_env/bin/python -m models.autoports.qwen_qwen4_35b_a3b.reference.<module>`
from /home/ubuntu/bringup/tt-metal. Never import ttnn; <= 12 threads (QWEN4_REF_THREADS). Outputs go to
/home/ubuntu/bringup/ref/ (QWEN4_REF_OUT). Ground truth = transformers 5.26.0 `qwen4_moe` (ref_env), fp32, bf16 weights upcast.

Files: `model.py` layer-streamed fp32 re-implementation (op for op as HF; GDN kernels are HF's own torch functions),
`weights.py` (on-demand fp32 layers, n-gram table by mmap row lookup), `tokenizer.py`, `texts.py`, `golden.py`,
`routing_stats.py`, `validate_hf.py`, `accuracy/{make_reference,score}.py`.

## Status
- [x] Validation vs unmodified HF (validate_hf.py): see below.
- [x] 1. Tokenizer helper (`tokenizer.py`)
- [x] 2. Decode goldens (P=200, P=3000; T=8)
- [x] 3. Prefill goldens (S=4096)
- [x] 4. Accuracy reference (reasoning, code, agentic, long)
- [x] 5. Routing statistics

## Validation: `python -m ...reference.validate_hf [--layers 4] [--P 2600] [--T 8]`
Reduced HF model (layers 0-3 = GDN, GDN+PLE, GDN, QSA; real weights, eager attention/experts, fp32) vs the reference:
short text logits max|d| 3.1e-6 (maxKL 1.6e-13, top-1 100%), layer streams max|d| <= 4.5e-8; P=2600 prefill + 8 single-token
steps vs one 2608-token HF forward: logits max|d| 3.2e-6, maxKL 2e-13; QSA top-k selected token sets identical for
2608/2608 queries (selection active for 557 queries). HF cached decode == HF long forward (sets identical). HF's own
n-gram rows == reference rows. Result json /home/ubuntu/bringup/ref/validate_hf.json, log validate_hf.final.log.

## 1. Tokenizer: `python -m ...reference.tokenizer`
`encode_chat(messages, tools, add_generation_prompt=, enable_thinking=...) -> (ids, cats)` uses the checkpoint's
tokenization_qwen4.py / encoding_qwen4.py (loaded as a package because trust_remote_code's import check refuses the
optional xgrammar mention). cats: system, user, assistant (model-written incl. closing <|im_end|>), tool_output,
scaffold. Supports reasoning_content, tool_calls (dict arguments), role "tool". Prints the diff vs the jinja template.

## 2. Decode goldens: `python -m ...reference.golden decode --P 200 --T 8` (also `--P 3000`)
/home/ubuntu/bringup/ref/goldens/decode_P{200,3000}_T8/: `layer_XX.pt` (dict of [T=8,...] fp32 tensors per decode step),
`cache_after_prefill/layer_XX.pt`, `final.pt`, `index.json` (keys, shapes, dtypes, `key_doc` for every key, token ids).
Text: a real chat (user pastes requests/*.py, asks for review), first P+T tokens; steps teacher-forced.
Per layer and step: stream_in; (layer 1) ple.*, stream_after_ple; attn_gr.{n,mix,x,c}; gdn.* or qsa.*; stream_mid;
moe.* (router logits, topk ids/weights, routed, shared); mlp_gr.*; stream_out. final.pt: mixer n/mix/x, logits for
positions P-1..P+T-1 (position P-1 comes from the prefill). cache_after_prefill: GDN conv [8192,4] and recurrent
[32,128,128] states, QSA K/V [2,P,256] (post norm+RoPE), indexer compressed keys [P//4,128] and raw tail keys, PLE
n-gram context (last 2 ids) and PLE conv state [8192,9].

## 3. Prefill goldens: `python -m ...reference.golden prefill --S 4096`
/home/ubuntu/bringup/ref/goldens/prefill_S4096/ (21 GB). Same keys over all 4096 positions except 8192-wide
intermediates, kept in full only for stream_in / stream_after_ple (and stream_out of the last layer, mixer.x): other
8192-wide tensors carry the suffix `@subset` and hold positions_subset (every 32nd position + the last 32; list in
index.json). stream_out of layer L (subset) == stream_in of layer L+1 (full). logits@subset only at the subset.

## 5. Routing statistics: `python -m ...reference.routing_stats` -> /home/ubuntu/bringup/ref/routing_stats.json
(a) same text, 32 consecutive tokens of the 4096-token prefill: distinct experts per layer, mean over windows, 57..108
(layer mean over layers 82; 256 experts, 256 draws if independent-uniform would be ~162). 1 token: 8. Per-layer
mean/min/max/p95 for 1, 8, 16, 32 tokens in the json.
(b) one token from each of 32 different texts (32 source files from 32 different packages, 160 tokens each, token index
uniform in 64..159, 200 draws): 81..124 distinct per layer, mean over layers 99. The 32 texts are all code/prose
about code, so real mixed traffic may touch somewhat more experts.

## 4. Accuracy reference
`python -m ...reference.accuracy.make_reference reasoning code agentic long` -> /home/ubuntu/bringup/ref/accuracy/<case>.pt
(+ `<case>.timing.json`; format in the module docstring: token_ids, categories, positions, target_ids, scored, fp16
full-vocab logits, ref_nll). Texts (texts.py, fixed, hand-written assistant turns + real source files, not model
samples): reasoning = GPQA-style physics question + ~2.3K-token thinking + answer (2645 tok); code = requests/auth.py
as the assistant's code answer (3400 tok); agentic = system+tools, user, 4 tool calls with real file contents as tool
output (1496 tool-output tokens excluded), final answer, follow-up user turn (2485 tok); long = 32768-token prompt
(user pastes requests/rich/pydantic sources) + 300 model-written review tokens (33068 tok): stored positions = the 300
response positions + 256 evenly spaced earlier positions from 2048 up (user text). Scored = system, user and
assistant targets; tool-output and role/scaffold targets are excluded.
Reference sanity (fp32 top-1 vs the text token): reasoning 78%, code 90%, agentic 53%, long 55.5%.
Scorer: `python -m ...reference.accuracy.score REF.pt TT.pt [--json out]`; TT.pt = {positions, logits[, token_ids]}
same layout (any subset of reference positions). Prints KL(fp32||tt) mean/p95 and top-1 per position bucket
(0-512, 512-1024, 1024-2048, 2048-4096, ..., 32768-65536) and per token category. Tested with synthetic noisy logits.
Timing (12 threads, other jobs on the host): short cases 190-225 s each; long 33068 tokens (chunked prefill 8192) 1245 s.
Per 8192-token chunk: GDN layers ~3.5-5 s (flat), QSA layers 7.2/11.9/16.5/20.7 s for chunks starting at 0/8K/16K/24K
(dense masked attention in the reference, ~ +4.6 s per 8K of context). Extrapolation to 131072: linear layers
30 x 16 chunks x ~4 s ~ 2000 s, QSA 10 x (16 x 7 + 4.6 x 120) ~ 6700 s -> about 2.5 h (3 h under contention);
memory < 15 GB. A sparse gather of the selected 2051 tokens would make the QSA part linear (not done).
