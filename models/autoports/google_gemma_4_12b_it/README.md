# google/gemma-4-12B-it on a p300 (2 Blackhole chips, TP=2)

Text-only port of gemma-4-12B-it (HF revision 43c9d014b231474fa7212dbb48a762566c2b255d) for chips 0 and 1 of one p300c
card, served through vllm-tt-plugin and vLLM 0.32. Measured speed, accuracy against fp32, eval scores and every
choice behind the defaults are in [REPORT.md](REPORT.md); this file says how to run it.

## What runs where
- Decode (traced, one step per batch bucket 1 / 2 / 4 / 8 / 16): per layer three fused programs, P1 (QKV projection +
  q/k/v norms + rope, `tt/fused/pre_attn.py`), P2 (paged attention, also writes the new K/V rows for B <= 8,
  `tt/fused/attn.py`), P4 (O projection + all-reduce + norms + GeGLU MLP + all-reduce, `tt/fused/post_attn.py`), then
  the LM head with an on-device top-64 (`tt/fused/lm_head.py`) and the sampler. Kernels: `tt/kernels/`.
- Prefill (`tt/prefill.py`): chunked (4096-token chunks as served), ttnn matmuls with fused GeGLU, fused norm programs
  (PN, PQ), chunked paged SDPA; chunks of <= 1024 rows replay captured traces.
- KV cache: bfp8, paged, 64-token blocks (sliding layers keep only their 1024-token window; global layers use
  256-token blocks), laid out the way vLLM's hybrid KV manager groups the layers (`tt/kv_cache.py`).
- vLLM adapter: `tt/generator_vllm.py` (`Gemma4ForCausalLM`), registered through `TT_MODEL_CLASS_OVERRIDES`.

## Serve
```
cd /home/ttuser/bringup-gemma4-12b-p300/tt-metal
bash models/autoports/google_gemma_4_12b_it/serving/serve.sh &      # waits for the device lock, then loads (~3-5 min)
curl localhost:8011/v1/models
models/autoports/google_gemma_4_12b_it/serving/stop_server.sh <pid of serve.sh> 8011
```
Defaults: port 8011, 16 sequences, max_model_len 262144 (the model's context), KV pool 14 GB per chip (~628K tokens
in vLLM's accounting, 2.4 requests at the full length), prefill step 4096 tokens, async scheduling, prefix caching,
chunked prefill, `top_k` 64 (the card's; the device sampler covers it), reasoning parser and tool-call parser
`gemma4`. Thinking is on by default in the chat template; pass `chat_template_kwargs: {"enable_thinking": false}` to
turn it off. `REPLY_LOG=1` keeps every reply in the server log. The server runs under `scripts/devjob.sh` (device
lock, optional timeout `TIMEOUT_S` and log-silence watchdog `HANG_S`, card reset after an unclean exit; both off by
default). Every device process must inherit `TT_VISIBLE_DEVICES=0,1` and `TT_MESH_GRAPH_DESC_PATH` (serve.sh sets
them).

Sampling: greedy, temperature / top-p / top-k <= 64 and seeds run on the device; penalties and logprobs are sampled
on the host (slower per step). Multimodal inputs are rejected.

## Checks
| command | what |
|---|---|
| `python tests/test_decode_model.py` | 48-layer decode vs fp32 (KL, top-1); `DM_TIME=B:ctx,...` traced step times, `DM_TEXT=` skips accuracy |
| `python tests/test_prefill.py logits --text gpqa,code,agentic` | prefill logits vs fp32 |
| `python tests/test_prefill.py chunked` | chunked prefill equals one-shot |
| `python tests/test_prefill.py timing --lens 4096,32768` | prefill seconds and FPU utilization |
| `python tests/test_decode_layer.py 0 5` | one sliding and one global decode layer vs the fp32 goldens |
| `serving/api_tests.sh` | tt-inference-server's 22 vLLM parameter tests against a live server |
| `python serving/determinism_probe.py` | concurrent long generations, batched == solo, session reuse == cold prefill |
| `python serving/bench_served.py` | served TTFT and tokens/s (128/128 at 1, 4, 16 users; 2K / 8K / 32K prompts) |
| `python serving/long_ctx.py --tokens 240000` | one ~253K-token request, planted-fact retrieval |
| `evals/run_eval.sh <gpqa10\|gpqa198\|swe-short\|tau2> http://127.0.0.1:8011/v1 google/gemma-4-12B-it` | evals (tau2: thinking of the current step's tool-call turns kept, `--preserve-thinking on`); `python evals/scan.py` scans the replies, `python evals/accounting.py` gives served speed per eval window |

Device jobs go through `scripts/devjob.sh <timeout> <hang> <log> -- <cmd>` (one at a time; importing ttnn opens the
chips). The fp32 reference (CPU, `reference/make_goldens.py`, `reference/long_ref.py`) writes its goldens outside the tree (`reference/accuracy.py` GOLD); `tests/` probes (`probe_*.py`) are the measurements
REPORT.md cites.

## Switches (environment, all `GEMMA4_*`; defaults are the release settings)
| switch | default | meaning |
|---|---|---|
| `GEMMA4_KV_GB` | 14 | KV pool per chip, GB |
| `GEMMA4_BATCH_INVARIANT` | 0 | 1: chunks of <= 256 rows use the same matmul as long ones (a request's result then does not depend on its chunking; slower short prefill) |
| `GEMMA4_FUSED_ATTN` | 1 | P2 fused attention (0: stock SDPA decode) |
| `GEMMA4_P2_KVUPD`, `GEMMA4_P2_KVUPD_MAXB` | 1, 8 | new K/V rows written inside P2 up to this batch bucket (above: stock paged_update_cache) |
| `GEMMA4_P4_RING`, `GEMMA4_P1_RING`, `GEMMA4_P4_BLOCK`, `GEMMA4_P4_NBUF` | 32, 28, 20, 12 | weight-ring depth (blocks), block width (tiles), reads in flight; the P4 ring is sized to the server's L1 (REPORT.md, known limits) |
| `GEMMA4_PRELOAD`, `GEMMA4_PRELOAD_K`, `GEMMA4_PRELOAD_K_BIG`, `GEMMA4_PRE14_K`, `GEMMA4_PRE2_K`, `GEMMA4_PRE2_MAXB`, `GEMMA4_PRE_EARLY`, `GEMMA4_PRE2_DELAY_US` | 1, 8, 12, 12, 12, 2, 1, 14 | cross-program weight preloads (P4 -> next P1, P1 -> P4, P2 -> P4) |
| `GEMMA4_P4_GSPLIT` | 0 | P4 x / h multicast over both NoCs (-0.1 ms per step; hung once when served, off) |
| `GEMMA4_P4_AR_ROWS`, `GEMMA4_P4_ALIGN` | 1, 0 | P4 all-reduces carry only the batch's rows; alignment variant |
| `GEMMA4_LM_SPLIT` | 1 | LM-head top-64 split across cores |
| `GEMMA4_PER_BANK` | 3 | weight-streaming workers per DRAM bank |
| `GEMMA4_PREFILL_GEGLU`, `GEMMA4_PREFILL_GEGLU_MIN_M` | 1, 512 | fused GeGLU matmul for chunks of at least this many rows |
| `GEMMA4_PREFILL_PN`, `GEMMA4_PREFILL_PQ`, `GEMMA4_PN_NG` | 1, 1, 12 | fused prefill norm programs |
| `GEMMA4_PREFILL_MM_L1`, `GEMMA4_PREFILL_DOWN_BW` | 1, 8 | short-chunk matmul outputs in L1, down-projection K block |
| `GEMMA4_PREFILL_TRACE` | 1 | traced short chunks |
| `GEMMA4_SDPA_KC_S`, `GEMMA4_SDPA_KC_G` | 128, 256 | prefill SDPA K chunk (sliding, global) |
| `GEMMA4_PREFILL_RS`, `GEMMA4_PREFILL_RS_O_MIN`, `GEMMA4_PREFILL_RS_D_MIN` | 0, 512, 1024 | fused matmul + reduce-scatter (tried, off: no gain, less accurate) |
| `GEMMA4_PREFILL_MMCFG` | 0 | per-shape matmul blocking (tried, off: no gain in the model) |
| `GEMMA4_PREFILL_AR_BF8` | 0 | bfp8 all-reduce partials (tried, off: no gain, less accurate) |
| `GEMMA4_SAMPLER_TIE_LOW` | 1 | device greedy at an exact tie of the row max takes the lowest vocab id, as vLLM's host argmax (+32 µs per step) |
| `GEMMA4_PREFILL_AR_AG_MAX` | 0 | chunks of up to this many rows all-reduce as all_gather + local reduce (tried, off: faster at 256 rows but not bit-equal to all_reduce) |
| `GEMMA4_P4_2LINK` | 0 | P4 all-reduce packets over two fabric links (tried, off: no gain) |
| `GEMMA4_P4_PROF_LAYER` | unset | layer whose P4 writes stage stamps (profiling) |

## Changes outside this folder
Listed with their reasons in REPORT.md ("Changes outside the model folder"): the prefill SDPA sliding-window K-loop
narrowing on the fp32-dest kernel, minimal_matmul fused GeGLU, and two chunked-SDPA opt-ins
(`TTNN_GEMMA4_CHUNKED_SINGLE_Q`, `TTNN_GEMMA4_CHUNKED_KV_CHAINS`, set by `tt/prefill.py`). They need a rebuild of
`_ttnncpp.so` / `_ttnn.so` (`ninja -C build _ttnncpp.so _ttnn.so`). The vLLM plugin is used unchanged.
