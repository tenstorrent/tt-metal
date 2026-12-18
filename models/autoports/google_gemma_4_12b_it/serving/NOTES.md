# Serving notes (stand-in bring-up)

Stand-in: `meta-llama/Llama-3.2-1B-Instruct` through `models/ttt_compat` (`LlamaForCausalLM`, async decode, prefix caching, chunked prefill, device sampling top_k<=32),
P300 1x2, TP=2. Scripts: serve.sh, stop_server.sh, api_tests.sh, bench_served.py, determinism_probe.py.

## Device sessions (UTC, from doc/jobs.log)
| start | end | what | result |
|---|---|---|---|
| 01:37:43 | 01:40:08 | serve.sh, stand-in Qwen2.5-1.5B | FAILED at warmup: `ttnn_decode_forward got on_device_logits=True but no on-device sampling module` (vocab 151936/2 chips > TOPK_MAX_WIDTH 65536). Fix: stand-in -> Llama-3.2-1B (128256) |
| 01:42:32 | 01:46:52 | serve.sh Llama-3.2-1B, TRACE_ALLOC_TRACKING=1 | server up in ~100 s; bench ok; 22/22 API tests passed; probe with a 3000-token prompt killed the engine: `RuntimeError: Found 2 device buffer(s) still alive before trace replay` (ttt_compat chunked prefill leaks SliceDeviceOperation/SDPA buffers while the tracker is on). Workaround for the stand-in only: `TT_METAL_TRACE_ALLOC_TRACKING=0` (serve.sh env override; default stays 1). |
| 01:47:09 | 01:55:17 | serve.sh Llama-3.2-1B, tracking 0 | probe + experiments; clean stop via stop_server.sh; no process on chips afterwards |

## Findings
- Server launch ~100 s warmup for a 1B model; `Applied TT_MODEL_CLASS_OVERRIDES` line only appears when the override env is set (gemma4 mode); stand-in uses the built-in `TTLlamaForCausalLM`.
- `pytest --output-path X` as a separate argument is taken as a test path (it loads tt-metal's conftest and fails with `No module named numpy`): api_tests.sh passes `--opt=value` forms and `--confcutdir`.
- Probe design: random token ids give near-tied logits, so any numeric noise flips greedy argmax; the probe uses natural-language token slices and resets the prefix cache
  before each phase so cached-prefix numerics cannot masquerade as batch effects.
- Stand-in probe results (greedy, 10 users): concurrent x2 identical, batched == solo PASS (cold). Cached-prefix continuation vs cold full prefill: PASS on a ~3000-token prompt
  at 2944 cached tokens in the probe's session check, but the direct experiment (P cached, then P+answer+ext) diverges at the 9th generated token while cold-vs-cold is identical;
  a cached prefix of prompt only also diverges at 9. The stand-in's chunked continuation is numerically different from its full prefill (bf16, not a proven bug). For gemma4 compare
  logits/KL, not only argmax ids, when this check differs.
- prefix cache hit rate over the whole session 47296/109230 tokens, 0 preemptions.
