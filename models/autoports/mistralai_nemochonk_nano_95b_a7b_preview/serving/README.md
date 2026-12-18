# Serving NemoChonk-Nano through vLLM 0.32.0 + vllm-tt-plugin

Everything here was built and tested against the stack in `STACK.md` (plugin `67e1fac`, vLLM 0.32.0). The device model does not exist yet;
`stub_adapter.py` stands in for it and is the template for `tt/generator_vllm.py`.

## Files
| file | what |
|---|---|
| `make_model_dir.py` | builds `serving/model_dir/` (config.json translated from params.json, symlinks to tekken.json / params.json). serve.sh calls it. |
| `serve.sh` | launches the server (`ADAPTER=real` default, `ADAPTER=stub` = stub adapter + fake ttnn, no device, no devjob needed) |
| `stub_adapter.py` | `NemoChonkStubForCausalLM`: implements the plugin interface, computes nothing (scripted tokens, CPU emulation of the device sampler, host/device step counters) |
| `fake_ttnn/ttnn/` | device-free `ttnn` for the stub (extends the plugin's own host stub with a fake 1x4 mesh) |
| `compat/sitecustomize.py` | in-process shim for the mistral_common defect (STACK.md) + `SERVING_DEBUG_SAMPLING=1` tracer that prints why a step went to the host sampler |
| `standin_serve.sh`, `standin_check.sh` | Llama-3.1-8B stand-in on the real mesh (device job) and the one-command check around it |
| `../tools/served_bench.py` | tokens/s per user and total, TTFT, 128/128 point, long-prompt cold TTFT, preemption / prefix-cache deltas |
| `../tools/served_probe.py` | determinism (concurrent, staggered), batched == solo, session reuse == cold prefill; exit 1 on failure |
| `../tools/api_tests.sh` | tt-inference-server's 22 API parameter tests |

## Launch
```
# real model (device job; holds all four chips until the server exits)
bash tools/devjob.sh server 36000 1800 -- bash serving/serve.sh          # PORT=... to pin it; otherwise a free port is chosen
# no device: stub adapter, tekken tokenizer, chat template, parsers, sampling routing
ADAPTER=stub PORT=8021 bash serving/serve.sh
# checks against a running server
python tools/served_bench.py --url http://127.0.0.1:PORT --model mistralai/NemoChonk-Nano-95B-A7B-Preview point128
python tools/served_bench.py ... sweep --batch 1,16 --prompt 128,4096 --out 128
python tools/served_probe.py --url ... --model ... all --long-prompt 30000 --long-out 10000
bash tools/api_tests.sh PORT mistralai/NemoChonk-Nano-95B-A7B-Preview OUTDIR
```
serve.sh knobs (env, shipped defaults): `MAX_MODEL_LEN=1048576`, `MAX_NUM_SEQS=16`, `BLOCK_SIZE=64`, `MAX_BATCHED_TOKENS=8192`,
`PREFIX_CACHING=1` (the platform silently disables it unless the class declares `supports_prefix_caching`), `TRACE_REGION`, `L1_SMALL`,
`DEVICE_TOP_K` (default top_k for requests that set none), `GEN_CONFIG` (card recipe as server default), `REASONING_PARSER`/`TOOL_PARSER`.
Flags always passed: `--config-format hf --tokenizer-mode mistral --async-scheduling --enable-chunked-prefill --enable-prompt-tokens-details`,
`--additional-config {"tt":{"sample_on_device_mode":"all",...}}`, `VLLM_SERVER_DEV_MODE=1` (for `POST /reset_prefix_cache`), `TT_METAL_TRACE_ALLOC_TRACKING=1`.
Check `Applied TT_MODEL_CLASS_OVERRIDES` in the server log (all processes).

## How vLLM 0.32.0 loads this checkpoint (decisions)
* **Config.** `--config-format mistral` cannot work: vLLM 0.32.0's `adapt_config_dict` asserts `qscheme_act in (NO_SCALES, TENSOR)` (this checkpoint has `BLOCK`),
  would route MoE+shared-expert to the MistralLarge3/DeepSeek-V3 path and adds a vision remap; Mistral's fork handles it as `MistralLarge5ForCausalLM`,
  upstream does not. vLLM is not patched. `make_model_dir.py` writes an HF-format `config.json` (`model_type: mistral` so transformers parses it,
  `architectures: [NemoChonkForCausalLM]`, whole params.json under `nemochonk_params`) next to symlinks to `tekken.json`, `params.json`; serve with
  `--config-format hf --tokenizer-mode mistral`. `hf_config.nemochonk_params` reaches `initialize_vllm_model`.
* **`num_hidden_layers` = 8** in that config.json (the full-attention blocks) because vLLM/plugin size KV from it and treat every layer as attention;
  GDP blocks keep recurrent state inside the model. True depth: `nemochonk_num_blocks` = 40 blocks (72 sublayers), pattern `hybrid_layer_pattern`.
  Verified: `allocate_kv_cache(shape=(blocks, 1, block_size, 256), bf16, num_layers=8)`.
* **Architecture registration.** `TT_MODEL_CLASS_OVERRIDES="NemoChonkForCausalLM=<module>:<Class>"` with the BARE name: the plugin registers both
  `NemoChonkForCausalLM` (needed by vLLM's `ModelConfig` validation) and `TTNemoChonkForCausalLM`. Giving only the `TT...` name fails with
  "Model architectures [...] are not supported".
* **The class must look like a vLLM generative model** or `ModelConfig` says "does not support --runner generate": `__init__` accepting a `vllm_config`
  keyword, and methods `embed_input_ids`, `forward(input_ids, positions)`, `compute_logits(hidden_states)` (raising NotImplementedError is fine).
* **Tokenizer.** tekken v15, 262144 ids, via mistral_common (`MistralTokenizer.from_file(tekken.json)`; vLLM `--tokenizer-mode mistral`). Special ids:
  `<s>`1 `</s>`2 `[INST]`3 `[/INST]`4 `[AVAILABLE_TOOLS]`5 `[/AVAILABLE_TOOLS]`6 `[TOOL_RESULTS]`7 `[/TOOL_RESULTS]`8 `[TOOL_CALLS]`9 `[SYSTEM_PROMPT]`17
  `[/SYSTEM_PROMPT]`18 `[ARGS]`32 `[CALL_ID]`33 `[THINK]`34 `[/THINK]`35 `[MODEL_SETTINGS]`36 `[/MODEL_SETTINGS]`37 `<pad>`11. EOS = 2.
* **Chat encoding.** `reasoning_effort` is forwarded by vLLM into mistral_common and encoded as `[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS]`
  after the optional `[SYSTEM_PROMPT]` / `[AVAILABLE_TOOLS]` blocks. **Absent => "high".** Prompt ends `[INST]...[/INST]`; the model itself emits `[THINK]...[/THINK]`.
  Tool turn: `[TOOL_CALLS]name[ARGS]{json}</s>` then `[TOOL_RESULTS]...[/TOOL_RESULTS]`. Assistant history with thinking uses content chunks
  `{"type":"thinking","thinking":...}` (an assistant `reasoning` key is rejected by mistral_common).
* **Parsers.** vLLM 0.32.0 has `--reasoning-parser mistral` and `--tool-call-parser mistral` (both `vllm/parser/mistral.py`); they handle `[THINK]`/`[/THINK]`
  as special tokens and `[TOOL_CALLS]name[ARGS]{...}`. Verified end to end on the stub: non-streaming and streaming split `reasoning` from `content`; a tool call
  returns `tool_calls[0].function = {name, arguments}` with `finish_reason: tool_calls`; `reasoning_tokens` counted in usage.

## Problems found that the model/serving owner has to decide
1. **mistral_common 1.13.1 breaks every chat request** (STACK.md). Shim in place; the clean fix is `mistral_common==1.12.0` (install was denied for the shared env).
2. **The mistral parsers attach a llguidance grammar to every chat request** (`vllm/parser/mistral.py::adjust_request`, "always adjust ... so the grammar factory can
   prevent special-token leakage"). The plugin treats that as structured output: `check_perform_device_sampling` returns False unless the model declares
   `supports_device_grammar` (+ `sample_deferred_decode`, DEVICE_GRAMMAR_CONTRACT.md), so **all prefill and decode steps are host-sampled** with a full
   262144-logit readback per step. Measured on the stub (`SERVING_DEBUG_SAMPLING=1`): with `--reasoning-parser mistral` (with or without the tool parser)
   `device=False` on every step; with both parsers removed `device=True`. Options: (a) implement device grammar in the real sampler (bitmask over 262144 ids);
   (b) write own thinking/tool parsers registered with `--reasoning-parser-plugin` that need no grammar (must set `skip_special_tokens=False` and parse token ids);
   (c) accept host sampling and make the readback cheap (compact/selective readback capabilities).
   **Resolved by (a)**, extended to prefill: see "Device sampling under the card setup".
3. **min_p=0.005 (the card's recipe) forces host sampling** for the whole step (`has_active_logitsprocs`: `MinPLogitsProcessor` with `min_p_count`), and an unset `top_k`
   with temperature > 0 does too (device sampler bound `max_device_top_k` = 32). `DEVICE_TOP_K=32` handles the second; min_p has no device path in the plugin
   (`TTSamplingParams` has no min_p field). To put the card recipe on the device the sampler, `TTSamplingParams` and `check_perform_device_sampling` all need min_p,
   or the recipe is served as top_k=32 / min_p dropped and the difference recorded (probability mass of the cut ranks, vllm-serving skill).
   **min_p resolved** (device min_p, plugin `supports_device_min_p`); unset top_k still needs `DEVICE_TOP_K=32` (see "Device sampling under the card setup").
4. `min_tokens` also forces host sampling (host-only logits processor); `served_bench.py` therefore uses `ignore_eos`, never `min_tokens`.
5. Prefix caching: hybrid GDP state cannot be rebuilt from KV blocks; declare `supports_prefix_caching` only with model-owned state snapshots (and
   `prefix_cache_recurrent_state_in_model: True`, see MODEL_CAPABILITIES.md) and prove cold == warm with `served_probe.py session`.

## Interface the real adapter must implement (plugin 67e1fac)
Register: class `NemoChonkForCausalLM` in `models/autoports/<model>/tt/generator_vllm.py` (serve.sh already points `TT_MODEL_CLASS_OVERRIDES` there).
```python
class NemoChonkForCausalLM:
    model_capabilities = {...}               # class AND instance; keys below
    decode_input_update_contract = 1         # plugin sends reload_inputs / reload_page_table / reload_sampling_params / reset_sampling_state
    @classmethod
    def initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None)  # mesh already open
    @classmethod
    def get_max_tokens_all_users(cls, model_name=, num_devices=, tt_data_parallel=, max_model_len=, max_num_seqs=) -> int   # KV pool in TOKENS; NOT profiled by the plugin
    @classmethod
    def get_kv_cache_spec(cls, vllm_config) -> dict[str, KVCacheSpec] | None           # optional (hybrid groups); None = one homogeneous spec
    def allocate_kv_cache(self, shape, dtype, num_layers)                              # shape=(num_blocks, heads_per_device, block_size, head_size); or allocate_kv_cache_per_layer(per_layer_specs)
    def prefill_forward(self, tokens, start_pos, prompt_lens, page_table, kv_cache, enable_trace=, empty_slots=,
                        sampling_params=None, original_prompt_lens=, prefill_sampling_mask=, page_tables_per_layer=, **kw)
    def decode_forward(self, tokens, start_pos, page_table, kv_cache, enable_trace=, read_from_device=, sampling_params=None,
                       reload_inputs=, reload_page_table=, reload_sampling_params=, reset_sampling_state=, slot_remap=None,
                       prompt_tokens=None, output_tokens=None, page_tables_per_layer=None, **kw)
    def read_decode_output(self, output, async_read=False) -> (handles, read_events)   # events are ttnn events; plugin calls ttnn.event_synchronize on them
    def process_decode_output_host(self, output, is_tokens=True) -> torch.Tensor      # [B,1] int ids if tokens else [B,1,V] logits
    def warmup_model_prefill(self, kv_cache, can_sample_on_device, enable_trace, **kw)
    def warmup_model_decode(self, kv_cache, max_batch_size, num_blocks, can_sample_on_device, enable_trace, **kw)   # num_blocks = block-table width per request
    def release_request(self, slot); def note_state_slots_moved(self, moves: dict[int,int]); def release_persistent_capture(self)   # lifecycle (GDP state is slot-owned)
```
**Prefill rows.** `tokens` is a CPU int tensor `[B, T]` holding history from position 0 to the largest chunk end; row i computes `tokens[i, start_pos[i]:prompt_lens[i]]`
at absolute cache/RoPE positions (`prompt_lens[i]` is the exclusive chunk END, not a length). Prefix-cache hits, chunked continuations and preemption resumes all
arrive this way (nonzero `start_pos`; block aligned for hits). `page_table` is `[B, max_blocks]` int32 (group 0); `page_tables_per_layer` only with several KV
groups. `empty_slots[i]` = destination device-state slot (GDP recurrent state, conv window, sampler state) of row i; it need not equal i and a continuing chunk may
land in a different slot unless `preserve_prefill_state_slots` is declared. `original_prompt_lens` (capability `supports_original_prompt_lens`) says whether a chunk is
final; with `supports_prefill_sampling_mask` the plugin passes a bool list: False rows (intermediate chunks) must update state only, not read logits or advance the sampler.
Return: with `sampling_params` (device sampling) token ids `[B,1]`; otherwise host logits `[B,1,V]` of the last position only. Rows come back in submitted order.

**Decode.** Front-packed rows; `tokens [B,1]`, `start_pos [B]` (absolute position of the input token; `-1` = inactive row, must not touch state), padded to the nearest
`tt_supported_decode_batch_sizes` (declare it) or `max_num_seqs`. `slot_remap[i]=j`: row i reads old slot j (absolute permutation, apply once, also with host sampling).
`read_from_device=False` under async scheduling: return a device handle; `read_decode_output(..., async_read=True)` starts the non-blocking copy and returns
`(handles, events)`; `process_decode_output_host` converts after the plugin synchronised the events. With async scheduling the host token/position lags the device by one step on
steady decode: keep token and position resident on device, advance them in the trace, and obey the four reload commands (`DECODE_RELOAD_CONTRACT.md`; reject the legacy `reset_batch`
kwarg; `reset_sampling_state` implies `reload_inputs`). Page table re-upload only on `reload_page_table`.

**Sampling.** `sampling_params` (a `TTSamplingParams`; per-row python lists on the device path: temperature, top_k, top_p, presence/frequency/repetition_penalty, seed (None or signed
int64), num_logprobs, enable_log_probs) is present only when the plugin chose device sampling; absent = return logits for the host sampler. The plugin chooses per STEP for the
whole batch (`TTModelRunner.check_perform_device_sampling`): host if any of: `sample_on_device_mode` unset; capability `supports_sample_on_device` false; any row with temperature>0 and
`top_k < 1` or `> max_device_top_k` (unset top_k is normalised to vocab_size, so it counts); penalties while `supports_device_penalties=False`; min_p, logit_bias, min_tokens,
bad_words, allowed_token_ids; any structured output / grammar unless `supports_device_grammar` (decode only; prefill of structured requests is always host); logprobs unless num_devices in (8,32).
**Declare `max_device_top_k` at the sampler's real bound (32 for the stock sampler); the plugin does not verify it.** Seeds: reduce signed 64-bit modulo a safe range and add the absolute
position (llama31_8b_qb2 does `% (2**31-131072-1)`); test unseeded and large seeds.
`model_capabilities` used by this plugin version (declare only what is implemented): `supports_prefix_caching`, `supports_chunked_prefill`, `supports_async_decode`,
`supports_sample_on_device`, `max_device_top_k`, `supports_device_penalties`, `supports_original_prompt_lens`, `supports_prefill_sampling_mask`, `supports_device_grammar`,
`preserve_prefill_state_slots`, `prefix_cache_recurrent_state_in_model`, `fabric_config` (`{"config": ttnn.FabricConfig.FABRIC_1D_RING, "router_config": ...}`), plus the instance attribute `tt_supported_decode_batch_sizes` (list of ints; read with getattr on the model)
Warmup must prepare every traced shape and compile everything before trace capture; `TT_METAL_TRACE_ALLOC_TRACKING=1` is exported by serve.sh.
KV: pool = `get_max_tokens_all_users` tokens (plugin adds headroom); it does not measure DRAM, so size it from measured free DRAM after load. vLLM sees 8 attention layers of
1 KV head x head_dim 256 (shape `(blocks, 1, block_size, 256)`); the DSA indexer cache and fp8 KV of the checkpoint are the adapter's own business.

**Counting host-sampled steps.** The plugin does not log them. In the real adapter count `decode_forward` calls with `sampling_params is None` (host) vs not (device) as
the stub does (`STUB_STATS_PATH` json, every 20 steps) and report the share per speed sweep and per eval.

## Evidence (2026-12-18)
**Stand-in on the real mesh: Llama-3.1-8B-Instruct, `models/demos/llama31_8b_qb2` adapter, P300x2, plugin 67e1fac / vLLM 0.32.0** (job `standin_check`, log
`runs/nemochonk-claude/joblogs/standin_check.20261218T025308Z.log`, commit `8ea0360d356`). Chat request OK ("5."); 128-in/128-out, 1 user, warm, device sampling:
TTFT 23.5 ms, 7.65 ms/token = 130.7 tokens/s/user; tt-inference-server `560d03f` API tests: **22 passed** (`results/standin_llama_api_report.json`). Async decode
active (`TT async decode: ... overlapped` lines), KV pool 135,168 tokens. No stand-in-specific failure remains. (This measures the stack, not our model.)

**Stub adapter with OUR tokenizer/parsers (no device)**: both parsers mistral, `reasoning_effort` low/high/max, tools, streaming: work (see above). API tests: 13 pass; 9 fail, all
`test_penalties` (presence/frequency/repetition x 3 prompts): class "test asks for model behaviour the stub does not have": the stub's scripted logits carry a 3+ logit margin that a
1.2/1.5 penalty cannot overturn and the replies are echoes, so there is no repetition to reduce; they run on the host sampler (penalties not device-supported) and the penalties are
applied by vLLM (the real model must be checked on the real adapter). Pass: n, max_tokens, stop, seed twice, verbatim echo, non-uniform seeding, logprobs, determinism at
temperature 0 / top_k 1 / top_p 0.01. Probes: determinism (10 concurrent, staggered), batched == solo (10), session reuse == cold (prefix caching off, so trivial) all PASS.
`results/stub_nemochonk_api_report.json` has the per-test result. Stub numbers (7 ms/token, CPU) are meaningless for speed.
Host share on the stub: with parsers on, 100% of steps host-sampled (grammar); without parsers, device-sampled whenever top_k in 1..32.

## Device sampling under the card setup (2026-12-18, serving-sampling)
Goal: with `--reasoning-parser mistral --tool-call-parser mistral --enable-auto-tool-choice` and the card recipe
(temperature 1.0 / top_p 1.0 / min_p 0.005), every prefill and decode step sampled on device with vLLM's host semantics.
Before: 100% of decode steps host-sampled on the real model (125/125, `stats_smoke.json`, job `smoke1`).

**Decision (item 1): implement the device-grammar contract, not our own parsers.** The mistral parsers' grammar is a real
sampling constraint, not only a parsing aid. Rendered for this tokenizer (`get_lark_from_jinja`, auto tool choice):
`body: think? (content | fcalls)`, `think: <[34]> content <[35]>`, `fcalls: content? (<[9]> /.+/ <[32]> %json{"type":"object"})+`,
`content: /(.|\n)+/`. Regex lexemes never match special tokens, so the mask forbids `[INST]`, `<pad>`, a second `[THINK]`,
a `[/THINK]` outside the think block and EOS before any content, and it forces tool arguments to be a JSON object (and, with
named / required tool choice or `response_format`, the schema). Parsers without a grammar would sample a different
distribution whenever the model puts mass on those tokens, so their outputs cannot be identical by construction. The
contract keeps vLLM's parsing and grammar unchanged and moves only the mask application onto the chip. The plugin contract
covers decode only (structured prefill stays on the host), so it was extended to the final prefill chunk (plugin commit
`8b578be`, documented in the plugin's DEVICE_GRAMMAR_CONTRACT.md section 4b and MODEL_CAPABILITIES.md).

**What was built**
* `models/common/sampling/tt_sampling.py` (commit `5a7f4920cf5`): `enable_min_p()`, `reset_params(min_p=)`, and `_apply_min_p` on the
  gathered candidates: keep `logit - max >= T ln(min_p)` (vLLM `MinPLogitsProcessor`: after temperature, `p >= min_p * p_max`, needs no
  normaliser). The cut is computed in fp32 on the SFPU. Offsets live in a persistent per-row tensor (trace-safe; -1e30 = off). The existing
  grammar path (`enable_device_grammar` / `update_grammar_bitmask`, the mask applied to the full logits before top-k) is used as is.
  The tt_transformers `SamplingGenerator` does not pass min_p yet; this model uses `TTSampling` directly.
* `tt/generator.py`: allocates the min_p and grammar buffers with the sampler (before any trace); a third trace (grammar-on sampler
  step); the forward is split from sampling (`forward_decode` / `sample_decode(grammar=)`); `update_grammar(mask, slots=)` (prefill rows
  are mapped to their slots); `sample_prefill(grammar=)`.
* `tt/generator_vllm.py`: capabilities `supports_device_grammar`, `supports_device_grammar_prefill`, `supports_device_min_p`.
  Deferred decode (`decode_forward(defer_device_sampling=True)` returns one opaque payload; `sample_deferred_decode` applies the captured
  sampling reload, the mask and the sampler trace) and deferred final-prefill sampling (`sample_deferred_prefill`). One pending payload,
  validation before any state change, logprobs rejected, failure latch. Stats now cover prefill too, and the file is written every step.
  `NEMOCHONK_MINP_PROBE` records the min_p mass beyond rank 32 for host-read logits.
* Plugin (`vllm-tt-plugin` commit `8b578be`): `TTSamplingParams.min_p` (input batch, condense, padded decode, slice);
  `supports_device_min_p` makes an active min_p device-eligible (other host-only processors still route to the host); deferred structured
  prefill (`prefill_forward(defer_device_sampling=True)`, then `sample_deferred_prefill` with the mask in prefill row order).
  Host suite: the same 9 pre-existing failures as the base (`test_structured_decode_submits_next_forward_before_readback`, two
  `test_sample_time_grammar` tests; they fail identically without these changes); 2533 pass; 15 new tests pass.
* Stub (`stub_adapter.py`) mirrors the device: `device_candidates()` = grammar mask, top-32 candidates, min_p, top-k, temperature,
  top-p; the same deferred contract. `STUB_DEVICE_GRAMMAR=0` / `STUB_DEVICE_MIN_P=0` restore the old host routing for A/B runs.
  `STUB_LEAK=1` makes echo scripts try to emit `[INST]`, `[SYSTEM_PROMPT]` and `<pad>` mid-content.
* `serve.sh` imports the snapjob snapshot (`$SNAP`) instead of the live tree inside device jobs. `smoke_real.sh sampling` mode;
  `card_sampling_check.py`; `check_sampler_semantics.py`; `tests/test_sampler_card.py`.

**What min_p means with the device's top-32 bound.** The device draws from the 32 best candidates (after the grammar mask). min_p is
exact on them, since the cut is relative to the maximum. Device = vLLM exactly when (a) the request has `top_k <= 32` (explicit, or the
server default `DEVICE_TOP_K=32`; the host then truncates to the same k) or (b) top_k is unset and at most 32 tokens pass min_p. An
unset top_k with temperature > 0 is still routed to the host unless the server sets `DEVICE_TOP_K=32` (vLLM semantics are kept by default).
**Measured on real logits** (job `sampling_real`, interim decode, card recipe host-sampled with `NEMOCHONK_MINP_PROBE`; 295 rows = 7 prompt
ends + 288 decode rows of reasoning text, T=1): min_p=0.005 survivors max 26, median 3. In no row did more than 32 tokens pass min_p, so
**the mass of the min_p distribution beyond rank 32 was 0 in every row**: top-32 + min_p equals vLLM's min_p on this sample. Without min_p,
the full-softmax mass beyond rank 32 is mean 4.4e-4, p99 4.6e-3, max 7.1e-2 (what `DEVICE_TOP_K=32` alone would change). Small sample:
re-measure on eval traffic.

**Known remaining difference (existing, unchanged by this work): top-k ties.** vLLM's `apply_top_k_top_p` keeps every token tied with the
k-th value; `ttnn.sampling` keeps exactly k. With bf16 logits, ties at the cut happen. On synthetic bf16 logits, 149 of 800 cases had a tie
among the top k+1 (mean total variation 1.7e-2). The real logits are peaked (median p_max 0.89), so the effect is smaller there but not
measured. Greedy uses the lowest-index tie-break on both sides.

**Evidence**
| check | where | result |
|---|---|---|
| semantics, host-only: device distribution vs vLLM's own host functions (grammar, temperature, `MinPLogitsProcessor`, `apply_top_k_top_p`) | `check_sampler_semantics.py`, `results/sampler_semantics.txt` | 531 tie-free cases (greedy or top_k <= 32, masks of density 1 / 0.5 / 0.01, min_p 0 to 0.2, T 0.6 to 1.3, top_p) match to TV 8e-8. Unset top_k reported separately |
| device sampler on the 1x4 ring (QB2Sampling, 262144 vocab), eager and traced | `tests/test_sampler_card.py`, `results/sampling/real_0806/sampler_card.txt` | 35/35: min_p boundaries (T=1 and T=2), mask across all 4 vocab shards, mask + min_p, greedy, frequencies vs the host distribution within 2.2 sigma (n=192 per config), traced replay picks up a new mask |
| stub, both parsers, `DEVICE_TOP_K=32`: chat traffic (reasoning high/low, system, tool call, tool result, streamed, ~4K-token chunked prompt), staggered, x2 | `card_sampling_check.py`, `results/sampling/stub1_*.json` | decode host_share 0 and prefill host 0 in modes temp0 (163 decode / 11 prefill steps), topk (200/14), card (234/14), card_k32 (266/14); greedy and seeded repeats identical |
| stub, card recipe as server default (`GEN_CONFIG`, requests carry no sampling fields) | `results/sampling/stub3_default.json` | 219 decode / 9 prefill steps, all device |
| stub greedy identity: device grammar vs the old host-grammar path (`STUB_DEVICE_GRAMMAR=0`) | `stub2_temp0_hostpath.json` vs `stub1_temp0.json` | 7/7 outputs identical (host path: 156/156 decode and 9/9 prefill on the host) |
| stub grammar actually acting (`STUB_LEAK=1`): device grammar vs host grammar vs no parsers | `leak_temp0_8333/8334/8335.json` | device == host on 7/7; both differ from the no-grammar run (forbidden tokens replaced by the next allowed one) |
| API tests (tt-inference-server 22), stub, both parsers | `results/sampling/api_stub_parameter_report.json` | 13 pass / 9 fail: the same 9 `test_penalties` as before (stub has no repetition to penalise). Penalties and logprobs tests are host-sampled by design (no device penalties; no logprobs under grammar) |
| served probes (completions, no grammar): determinism, batched == solo, session | `served_probe.py all` | PASS; 5705 decode + 40 prefill steps, all device |
| **real model**, job `sampling_real` (log `runs/nemochonk-claude/joblogs/sampling_real.20261218T075626Z.log`, commit 811d6617364, `NEMOCHONK_INTERIM_DECODE=1`, prefix caching off) | `results/sampling/real_0806/` | smoke A (T=0) "391", smoke B (T=0.7, top_k 20) coherent; temp0 52 decode / 8 prefill steps, topk 27/5, card_k32 27/5: **host_share 0, prefill host 0, all with grammar**; temp0 x2 identical. The card recipe with unset top_k (probe run) is host-sampled by design: 50/50 |

**Hours (estimate / actual), 2026-12-18 07:18 to 08:20 UTC**
| item | estimate | actual |
|---|---|---|
| 1 grammar: read, decide, adapter contract (decode + prefill), plugin prefill extension | 3.0 h | 0.4 h |
| 2 min_p: TTSampling, adapter, plugin routing + tests | 2.0 h | 0.25 h |
| 3 prove: stub emulation, semantics check, stub runs, API tests, probes, device test, real smoke (7 min on the boards, 10 min queue) | 2.5 h | 0.4 h |

**Remaining (estimates)**
* Product (traced) decode: re-run `smoke_real.sh sampling` without `NEMOCHONK_INTERIM_DECODE` once DecodeStep serves. This exercises
  the grammar-on sample trace and the min_p ops inside the trace on the real model (only the eager sampler + the isolated traced test ran) (0.3 h).
* Re-run the min_p probe on eval traffic (GPQA / SWE replies, long reasoning) to firm up "0 mass beyond 32" (0.3 h, rides on an eval).
* Prefix caching + device grammar together (this run had prefix caching off) (0.2 h, part of the prefix check).
* Decide whether to serve the card recipe with `DEVICE_TOP_K=32` (exact whenever <= 32 tokens pass min_p, which held in every measured row)
  or keep host sampling for unset top_k. Alternative: a plugin capability that routes "unset top_k + min_p" rows to the device (1 h).
* Top-k ties at the cut (ttnn.sampling keeps exactly k): measure on real logits; a fix needs a sampling-kernel change (2-4 h).
* Penalties remain host-only (`supports_device_penalties: False`); logprobs under grammar are host-only by plugin contract.
* Incident: at 07:26 a host-side check imported vLLM with the TT plugin enabled, which imported the real `ttnn` (no device opened, nothing
  run). Later host checks used `VLLM_PLUGINS=` and `serving/fake_ttnn`.
