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

**Remaining (estimates)** (updated 10:45 after the follow-up below)
* Product (traced) decode: re-run `smoke_real.sh sampling` without `NEMOCHONK_INTERIM_DECODE` once DecodeStep serves. This exercises
  the grammar-on sample trace, the min_p ops and the bound watch inside the trace on the real model (so far: the eager sampler on the real
  model, and the traced sampler in `test_sampler_card.py`) (0.3 h, waits for the lead's ping).
* **Known limit, not planned: top-k ties at the cut** (ttnn.sampling keeps exactly k; vLLM keeps every token tied with the k-th). Only
  requests with an explicit top_k are affected. The eval recipe (top_k unset + min_p) does not apply a top-k cut on the host, and on the
  device its k is the candidate bound. A fix needs a sampling-kernel change (2-4 h).
* The card recipe with unset top_k differs from vLLM in the rare draws where more than 32 tokens pass min_p (GPQA-style: 0.1-0.3% of draws,
  below). The 64-candidate bound is correct and ready (`NEMOCHONK_SAMPLER_CANDIDATES=64`) but costs 35 us per step (see "64 candidates"
  below). Turn it on if the measured rate matters more than 35 us per step.
* Penalties remain host-only (`supports_device_penalties: False`); logprobs are host-only (plugin contract), so `prefix_check.py` itself
  (logprobs) is host-sampled; `prefix_grammar_check.py` is its device-sampled counterpart.
* Incident: at 07:26 a host-side check imported vLLM with the TT plugin enabled, which imported the real `ttnn` (no device opened, nothing
  run). Later host checks used `VLLM_PLUGINS=` and `serving/fake_ttnn`.

### Follow-up (lead decision 08:21): unset top_k + min_p on device, on-device bound watch, prefix + grammar, GPQA-style probe
`DEVICE_TOP_K=32` is NOT a server default (it would approximate every top_k-unset request). Instead:
* **Routing** (plugin `dde6333`, capability `supports_device_min_p_unset_top_k`, needs `supports_device_min_p`): a stochastic row whose top_k
  is unset (normalised to vocab_size) and whose min_p > 0 stays on the device; unset top_k without min_p stays on the host (exact). A step
  with one such host row sends the whole batch to the host, as before. 3 new routing tests (with/without capability, min_p 0 / 0.005,
  top_k unset / 32 / 64, mixed batch); host suite: the same 9 pre-existing failures, 2562 pass.
* **Bound watch** (tt-metal `cde5f67830e`, fixes `b82d5540ee1` and `d6636cdb368`): `TTSampling` keeps a per-row flag (live row, min_p > 0,
  top_k unset or > 32) and two persistent per-row fp32 counters updated inside the sampler step (eager and in the trace): watched draws,
  and watched draws where at least 32 of the 128 gathered candidates pass the min_p cut. That condition holds exactly when at least 32
  tokens of the full vocabulary pass (each shard sends its own top 32, so the global top 32 are always among the candidates). Below it the
  device result equals vLLM's min_p distribution. "may bite" is conservative: it includes the exact case of exactly 32 survivors. The adapter
  reads the counters (`min_p_bound_counts()`, a blocking read) every 20 steps and at each request end, and writes
  `minp_unbounded_draws` / `minp_bound_may_bite` into `NEMOCHONK_STATS_PATH`. The stub mirrors it (the stub's synthetic logits have exactly
  32 tokens above the cut by construction, so its "may bite" counts are high and mean nothing).
  Two bugs found on the real model and fixed: padded decode rows were watched (first run `minp_prefix`), and `generator.set_sampling`
  padded the watch flags of rows past the batch (B=16 of 32 sampler rows) with row 0's value (second run `minp_prefix2`: about 20 watched
  draws per step with about 4 live rows). Both runs' counter numbers are void; their other results stand.
* **Checks added**: `card_sampling_check.py` mode `card` (top_k unset + min_p) must be all-device with watched draws; mode `nominp` with
  `--expect-host` must be all-host. `prefix_grammar_check.py`: prefix_check's conversation without logprobs, plus a tool-call turn, warm vs
  cold (unique cache salts), host share 0 required. `gpqa_minp_probe.py`: six GPQA-format science questions written for this probe (not GPQA
  items), reasoning high, 768 tokens: pass 1 card recipe on the device (counters), pass 2 min_p 0 on the host (`NEMOCHONK_MINP_PROBE`).
  `test_sampler_card.py`: per-row bound-watch counts for 10 / 31 / 32 / 40-in-one-shard / 100 / 40-masked-to-5 survivors, unwatched,
  greedy and min_p 0 rows (eager and traced), and "a grammar that allows one token with a logit from +20 to -90 always draws it".
  The test briefly failed on a test bug: `_apply_grammar_bitmask` adds the mask to the logits buffer in place, so sampling the same
  buffer under a second mask fails. Serving writes fresh logits before every sample, so this is a test-only constraint (noted in the test).

**Evidence (real model, interim decode, both parsers)**
| check | where | result |
|---|---|---|
| device sampler test | `results/sampling/sampler_card4.txt` (job `sampler_card4`), `results/sampling/real_1027/sampler_card.txt` | 46/46 PASS both runs (bound watch eager + traced exact per row; single allowed token always drawn, eager + traced, with and without min_p) |
| card modes, job `minp_watch3` (commit 56f93fc0147, 10:27-10:45Z) | `results/sampling/real_1027/` | temp0 54 decode / 11 prefill, topk 27/6, card_k32 27/6, **card (top_k unset + min_p) 51/6: all device, all with grammar**, 302 watched draws, 0 may bite; nominp 50/50 decode and 5/5 prefill on the host as required |
| **GPQA-style, device card recipe** (counters) | `real_1027/gpqa_minp.json` | 482 decode + 3 prefill steps, host 0; **2132 watched draws, 2 with >= 32 tokens past min_p (0.09%)**; 6/6 stop with "Answer: X", all 6 match the intended keys (B A A A A A) |
| GPQA-style, host probe (same prompts, min_p 0, real logits) | `real_1027/minp_probe.jsonl`, `gpqa_minp.json` | 2635 rows: min_p survivors median 2, p99 22, max 47; >= 32 survivors in 8 rows (0.30%), > 32 in 6. Min_p mass beyond rank 32: mean 2.8e-5, max 2.7e-2. Full-softmax mass beyond 32: mean 4.6e-4, p99 9.1e-3, max 5.2e-2 |
| earlier run `minp_prefix2` (same prompts; counters void) | `results/sampling/real_0909/` | host probe 1973 rows: > 32 survivors in 3 (max 47, min_p mass beyond 32 max 2.5e-2) |
| **prefix caching + device grammar**, job `minp_prefix2` (commit b82d5540ee1) | log `runs/nemochonk-claude/joblogs/minp_prefix2.20261218T085524Z.log`, `results/sampling/prefix_0927/prefix_grammar.json` | `prefix_check.py` PASS (warm cached 1152, cold 0, 64/64 tokens identical, max logprob diff 0.0000; host-sampled because of logprobs). `prefix_grammar_check.py` PASS: warm 1152 cached / cold 0, warm == cold text; tool turn warm 1280 cached / cold 0, identical tool call `order_crates {"district": 12, "count": 5}`; **245 decode + 6 prefill steps, host share 0, 241 + 6 with the grammar** |
| stub (both parsers, card recipe as server default, no DEVICE_TOP_K) | `results/sampling/stub4_*.json`, `stub5_*.json` | card / default / temp0 / card_k32 all device; nominp all host; prefix_grammar PASS |

**What min_p means now.** For the card recipe (top_k unset), the device draws from the min_p survivors among the 32 best tokens. That is
vLLM's distribution in every draw where fewer than 32 tokens pass min_p: 99.9% of draws on the GPQA-style prompts by the device counter,
and 99.7% by the host probe. In the rare draw where more pass (the model is unsure, p_max about 0.2-0.3), the device drops survivors
ranked 33 and below, at most 2.7% of the min_p probability mass in the measured rows. Eval runs report the rate in the stats file
(`minp_bound_may_bite / minp_unbounded_draws`).

**Hours, follow-up (estimate / actual), 08:21 to 10:45 UTC**: plugin capability + tests 1.0 h / 0.15 h; bound watch (TTSampling,
adapter, stub, device test) 1.0 h / 0.5 h; prefix + grammar on the real model 0.2 h / 0.3 h (incl. the salt fix); GPQA-style probe 0.3 h / 0.2 h;
two counter fixes and the test-bug diagnosis (not estimated) 0.5 h; device-lock queueing about 1.3 h of the wall time (four jobs).

### 64 candidates for the top_k-unset + min_p rows (lead request 10:55): correct, but rejected on cost
Built behind `NEMOCHONK_SAMPLER_CANDIDATES=64` (commit `bcad671f5b9`; stub `STUB_SAMPLER_CANDIDATES`). `TTSampling(max_top_k=64)` runs
topk(64) per vocab shard, gathers 256 candidates, and enables ttnn.sampling's existing 64-candidate variant (the process-wide opt-in
`TTNN_NANBEIGE_SAMPLING_TOP64`, added for another model). Unset top_k then clamps to 64. Explicit top_k stays at most 32 (the adapter's
`max_device_top_k` is unchanged), and the bound watch condition becomes "at least 64 candidates pass".
Job `bound64` (11:17Z, log `runs/nemochonk-claude/joblogs/bound64.20261218T104758Z.log`, evidence `results/sampling/bound64/`):

| | 32 candidates | 64 candidates |
|---|---|---|
| traced sampler step, max_batch_size 1 (grammar on, min_p + watch, 32 sampler rows) | 1650.7 us | 1685.8 us (**+35.1 us**) |
| traced sampler step, max_batch_size 16 | 1651.8 us | 1685.9 us (+34.1 us) |
| DRAM allocated per bank after capture / trace region | +119 KB / 64 KB | +70 KB / 64 KB (the 256-wide gather is 16 KB of values + 32 KB of indices per chip) |
| L1 allocator (per bank) | 2304 B allocated, 1.43 MB largest free | unchanged (the sampler's buffers are DRAM; CBs are program-local) |
| `test_sampler_card.py`, incl. wide min_p rows (20-60 survivors, spread over shards and in one shard), after the two fixes below | 62/62 PASS (job `sampler_card6`) | 62/62 PASS (same job); ranks 33+ drawn as expected (e.g. 24 vs 23.3, 16 vs 17.3) |
| real model, GPQA-style card recipe | 2 of 2132 watched draws past the bound (`minp_watch3`) | 0 of 2385 (host probe on the same run: at most 52 survivors, 15 rows with 32 or more) |

**Decision: the default stays at 32** (commit `7628591d77b`). 64 costs 35 us per sampler step, 7x the agreed ceiling of about 5 us; it
stays an opt-in. The sampler step itself is about 1.65 ms of device time at either bound, and the batch size does not change it (the
sampler always runs 32 rows). That is a large share of a decode step and worth a profile: the grammar mask expands the packed bitmask
over the full 65536-token shard on every step.

**Shipped configuration on the real model** (job `final32`, commit `0088d6e5be3`, 14:44Z, interim decode, both parsers,
`results/sampling/real_1444/`):
* `test_sampler_card` 62/62 PASS.
* All device: temp0 54 decode / 11 prefill steps, topk 27/6, card_k32 27/6, card (top_k unset + min_p) 51/6.
* nominp stays all host (50/5).
* GPQA-style card recipe: 452 decode + 3 prefill steps, host 0; **1 of 2067 watched draws past the 32 bound (0.05%)**. The host probe
  on the same prompts: 4 of 2066 rows with 32 or more survivors, max 39; min_p mass beyond rank 32 at most 2.2%.

**Two findings on the way (the first is a real sampling bug, fixed):**
* **top_p = 1.0 dropped the k-th candidate.** ttnn.sampling's nucleus cut is "cumulative bf16 probability > p". The bf16 probabilities
  can sum past 1.0 before the last kept candidate, so with p = 1.0 the k-th candidate was never drawn. `diag_sampler_rng.py` (job
  `diag_rng2`): k=32, 48 finite candidates, rank 32 drawn 0 times out of 6400 (24.7 expected). This affected every device row with
  top_p = 1.0 (the card recipe included) whenever the k-th candidate had non-negligible mass. Fix (commit `53733f9ce0c`,
  `generator.set_sampling`): top_p >= 1 is sent as 2.0, i.e. no nucleus cut, as in vLLM. After it, rank 32 is drawn 25 times
  (24.7 expected); chi2 25.3 on 31 dof (job `topp_fix`). Other users of TTSampling with top_p = 1.0 have the same exposure.
  The same mapping is now in the shared `TTSampling.reset_params` (lead decision after 15:10; commit `cccbc600de1`). Under the HEAD rule it
  went in opt-in first (`TT_SAMPLING_TOP_P_ONE_NO_CUT=1`, commit `8a898443583`). Job `topp_shared` then passed: with the flag off,
  rank 32 was drawn 0 times in 6400 (chi2 48.0). With it on, rank 32 was drawn 28 times (24.7 expected; chi2 25.3 on 31 dof). The
  mapping is the default since commit `4785088b504` (`results/sampling/topp_shared.txt`).
* My first wide-min_p test (and the first 64 verdict, "inexact") was wrong. Its four rows per configuration had overlapping seed ranges
  (777 + 13 r, advancing by 1 per draw), so they repeated each other's draws. With fresh seeds, min_p 0, min_p 0.005 and unset k give
  identical draws and chi2 25.3 (`diag_rng3`). With non-overlapping seeds the test passes at 32 and at 64.
  Sequential seeds within one row (seed + position, as served) show a mild excess: chi2 44.3 vs 25.3 on 31 dof (p about 0.06). Not
  significant, noted.

### Changes outside the model folder (for the REPORT)
| repo | commit | what |
|---|---|---|
| vllm-tt-plugin (branch bringup, local) | `8b578be` | `TTSamplingParams.min_p`; capability `supports_device_min_p` (an active min_p is device-eligible); deferred structured prefill (`supports_device_grammar_prefill`, `sample_deferred_prefill`); 15 tests; DEVICE_GRAMMAR_CONTRACT.md section 4b, MODEL_CAPABILITIES.md |
| vllm-tt-plugin | `dde6333` | capability `supports_device_min_p_unset_top_k` (unset top_k + min_p > 0 rows stay on the device); routing tests; MODEL_CAPABILITIES.md |
| tt-metal `models/common/sampling/tt_sampling.py` | `5a7f4920cf5` | `enable_min_p()`, `reset_params(min_p=)`, `_apply_min_p` (fp32 cut on the gathered candidates, persistent per-row offsets) |
| tt-metal `models/common/sampling/tt_sampling.py` | `bcad671f5b9` | `max_top_k=64` enables ttnn.sampling's 64-candidate variant (opt-in env, set when such a sampler is built); not used by default (cost) |
| tt-metal `models/common/sampling/tt_sampling.py` | `cde5f67830e` | min_p bound watch: per-row watch flag, persistent counters updated in the sampler step, `min_p_bound_counts()`, `reset_params(min_p_watch=)` |
| tt-metal `models/common/sampling/tt_sampling.py` | `cccbc600de1`, `8a898443583`, `4785088b504` | `reset_params`: top_p >= 1 is sent to ttnn.sampling as 2.0, i.e. no nucleus cut (with 1.0, the bf16 cumulative sum drops the k-th candidate). It went in opt-in, then became the default after job `topp_shared`; `TT_SAMPLING_TOP_P_ONE_NO_CUT=0` restores the old behaviour. NemoChonk's generator already does this mapping itself (`53733f9ce0c`) |
| tt-metal `models/common/sampling/tt_sampling.py` | `61fb9a03bc9` | optional `candidate_stage` hook (default None = unchanged): a model-provided replacement for the global-index ops, `_apply_min_p` and `_adjust_values_for_tiebreak` on the per-shard top-k path, used without logprobs |

## Sampler step speed (lead request after 15:10; serving-sampling)
The traced sampler step (`QB2Sampling`: grammar mask, per-chip top-32, gather, min_p, tie-break, draw; 32 rows, 4 x 65536 vocab)
took **1.65 ms**. The decode step is about 6.1 ms (B=1, 32K), so sampling was about 21% of every served token.

### Profile (job `prof_sampler`, commit `b394a6f96e4`, `tests/prof_sampler.py`)
Each segment is traced on its own and replayed 200 times. The device profiler covers one replay of the full step on chip 0.
`results/sampling/prof_sampler.txt` has the per-program table.

| segment | traced replay | programs (profiler, chip 0) |
|---|---|---|
| full step, grammar on | 1648 us | 49 programs; kernels busy 1581 us; gaps 64.5 us over 48 boundaries |
| full step, grammar off | 550 us | |
| grammar mask (`_apply_grammar_bitmask`) | 1106 us | programs 0-8: 185 + 452 + 154 + 178 + 52 + 29 + 22 + 30 + 26 = 1128 us |
| per-chip `ttnn.topk` (k=32 of 65536) | 334 us | program 9: 279 us (multi-core bitonic) |
| all-gather values + indices | 17 us | |
| global indices (typecast, add, to_memory_config, untilize) | 14 us | |
| min_p (11 ops incl. the bound watch) | 57 us | |
| tie-break (about 17 ops) | 80 us | |
| manual_seed + ttnn.sampling | 83 us | programs 47-48: 18 + 26 us, with a 31 us gap between them |

**Which ops, and dispatch vs real work:**
* **Real work (or near it): 1.41 ms of the 1.65 ms.** It is two things: the grammar mask (1.13 ms) and the top-k (0.28 ms).
* **Many small programs: about 0.24 ms.** Programs 10-48 are 39 programs. They work on [32, 128] candidates, so their compute is
  negligible. Their spans (1-7 us each, about 175 us in all) are per-program fixed cost: kernel launch, CB setup and tiny DRAM
  round trips. Gaps add about 60 us more, including 31 us before ttnn.sampling (32 single-core ranges with many CBs).

**The grammar-mask expansion guess is confirmed.** The mask is
reshape → `bitwise_right_shift` by arange → `bitwise_and` → reshape → `to_layout` → typecast → `where` → `add_`. Its first four
programs (968 us) push [32, 2048, 32] int32 row-major tensors (8 MB per chip each) through the shift, the and and the tilize. That is
65% of the step, and it serves a mask whose packed form is 256 KB per chip.

### Options and expected gains (written before building)
Expected step time after each, cumulative:

| # | option | expected | gain | status |
|---|---|---|---|---|
| 1 | **Grammar mask as one sparse in-place program** (`tt/sampler_fast.GrammarMask`, `tt/sampler_kernels/gmask.cpp`). Both RISCs of 64 cores take 16 tiles each. Each reads its mask words and fetches only the logits tiles some row restricts; it sets -inf for the 0 bits (fast paths for all-allowed and all-disallowed words) and writes those tiles back. Exact: the same -inf positions; kept logits keep their bits | mask 1128 → ≤ 15 us for llguidance-like masks, ≤ about 40 us when every tile is restricted on every row (dense random). Step → about 0.53 ms | **about 1.1 ms** | **done, default** (`03fcd687f4e`, job `gmask`): mask 1105 → 28.7 us (llguidance-like), 136 us dense, 13.7 us all-allowed; step 1648 → 570 us |
| 2 | **Block top-k from ttnn ops.** View each row as G blocks (a free reshape: same tile order), take the top-32 per block (G tile rows in parallel), view the candidates as [32, 32G], add the block offsets, take the top-32 of those, and gather their indices. Exact: the global top-32 lies in the union of the block top-32s | top-k 279 → 60-90 us. Step → about 0.33 ms | about 0.2 ms | **rejected by measurement** (job `bench_topk`): exact, but slower: 363 / 502 / 1111 / 1857 us for G = 16 / 32 / 64 / 128 vs 334 us stock. The "free" reshape costs 104 us alone (a copy program) |
| 3 | **Candidate stage in fewer programs.** min_p (11 ops), tie-break (17 ops), global indices and untilize become one or two generic_ops on the [32, 128] candidates; ttnn.sampling stays | 240 → 60-80 us. Step → about 0.15-0.18 ms | about 0.17 ms | **done, default** (`bb2cd8ded4f`, job `cand`): one program on 16 cores. Values, indices and counters are equal to the ttnn ops. Candidates 143 → 23 us; step 571 → 433 us |
| 4 | Custom per-chip top-k generic_op, with the mask folded in (one pass over the 4 MB shard; floor about 8 us) | top-k + mask 20-40 us | 40-60 us over 1 + 2 | **done, default** (`ca5dfc8f90f`; built `c3c146f203f` after 2 failed). The FPU takes per-tile row maxima as groups; a merge core per row picks the 32 best groups, then the exact top-32 of their 1024 values. Job `topk32`: exact vs torch.topk on 7 cases (randn, peaked, clustered, heavy ties, masked, constant, negative), test_sampler_card PASS with it. Job `draw2`: traced step 432 → 246 us (grammar on), 411 → 222 us (off). Implied cost about 93 us vs a 10 us floor: profiled next (job `prof2`, kernel zones) |
| 6 | **The draw inside the candidate stage** (`cand.cpp` built with `CAND_DRAW`, `CandidateStage.draw`, opt-in `NEMOCHONK_SAMPLER_DRAW=fused`; `ad17c3d884f`). It replaces manual_seed (18 us), ttnn.sampling (26 us), and the 31 us dispatch gap before ttnn.sampling. Per row: top-k of the 128 candidates, fixed-point weights 2^31 exp((v_i - v_0)/T) (Q20 values, a 257-entry 2^(-j/256) table, relative error < 1e-6), vLLM top-p (keep rank i while the mass above it is < p), and a 24-bit uniform from a hash of the row seed. The hash has no row id, so a seeded request draws the same in any slot. Host emulation `tt/sampler_draw_ref.py`. Offline (`draw_host_check.py`, 9 configs vs `host_dist` in vLLM order): kept sets equal, probabilities within 4e-7 of the host at bf16(1/T), chi2 fine over 40000 consecutive seeds, uniform 256-bin chi2 257 on 255 dof | candidates + draw about 25-30 us in one program vs 23 + 83 us | about 70-80 us | **done, default** (`b22c27c4cd1`, lead's RC flip, jobs `draw2` + `topk2`; test_draw PASS at both LocalTopK writers in topk2). Job `draw2`, `550f873ba9f`: Device token == emulation over 50 steps x 32 rows, the same on all 4 chips; through TTSampling eager and traced, 10 steps each. candidates + manual_seed + ttnn.sampling 85.6 us → candidates + draw 29.0 us; full step with LocalTopK 246 → 206.5 us (grammar on), 222 → 183 us (off). Seed traps: the same seed in two slots gives identical streams; 2^24+1 / 2^24+2, 2^31-1000 / -999 and 2^40+7 / +8 give distinct streams; 23 unseeded rows agree pairwise 0.031 (0.031 if independent); consecutive-step repeats z 0.80. test_sampler_card PASS with the draw, and with the draw + LocalTopK. One FAIL, a test artifact: flat randn x 0.3 logits tie dozens of tokens at the rank-32 bf16 value, so which tied tokens make the top-32 is arbitrary on the device and in torch.topk alike (the top-k ties limit, as ttnn.sampling). The test now uses distinct top values (`e8ee3307138`) |
| 5 | LM head emits its per-chip top-32 (framework agent's `tt/fused/lm_head.py`). This removes the logits write and read and the top-k program; the grammar mask (256 KB per chip) must then be applied inside the LM head | the top-k plus the logits round trip: 60-90 us over 1 + 2 | | a proposal for the framework agent; not built here |

### Profile after LocalTopK (job `prof3`, `9e5a92963ab`; device profiler, chip 0, traced step with LocalTopK + the draw)
| program | span | note |
|---|---|---|
| grammar mask (GrammarMask) | 130 us | prof_sampler's dense mask (30% of tokens excluded on every row); about 25 us with llguidance-like masks (test_draw) |
| LocalTopK | 139 us | zones: read 11.4, FPU row maxima 13.2, writer stage 19.1, group select 49.4, group reads 2.7, top-32 of 1024 values 53.9 us |
| all-gather values, indices | 7.1 + 7.0 us | |
| candidates + draw | 25.5 us | |
Gaps: 1.8 us over 4 boundaries. LocalTopK alone measures 143 us (stock ttnn.topk 334 us). Most of it is the merge core's serial loops
on 16-bit volatile loads (about 25-50 cycles per element), so the next cut is the merge (`topk_writer2.cpp`, job
`topk2`; expected LocalTopK 139 → 35-45 us, step about 204 → 105-110 us).

**Merge v2** (`topk_writer2.cpp`; default since `5e686129ef6`, the lead's RC flip after job `topk2` at `a00619cfb0b`).
Exact vs torch.topk on 7 cases, test_sampler_card PASS, test_draw PASS. LocalTopK 143 → 76.8 us; program span
139 → 71 us. Traced step with the draw: 203.8 → **135.6 us** with grammar on, 182.7 → **114.7 us** with grammar off
(it was 1648 us before this phase). Zones: stage 23.2 (includes the FPU wait), select 29.6, group reads 3.0, top-32
14.6 us. That is less than expected: the RISC still spends about 40 cycles per 32-bit key word.
**Merge v3** (`topk_writer3.cpp` + `topk_reader3.cpp`; default since `05676b6dfc5`, the lead's flip after job `topk3`
at `b6ad78b3eda`) splits both scans between the merge core's BRISC and NCRISC. Expected LocalTopK about 71 → 49 us.
Measured: exact vs torch.topk on 7 cases, test_sampler_card PASS, test_draw PASS. LocalTopK 76.8 → 62.5 us (program
span 54.7 us). Traced step **119.9 us** with grammar on, **101.2 us** off. test_sampler_card also PASS at the RC
defaults of that time (draw + writer 2). Zones: stage 23.1, select 20.1 / 18.9 (BRISC / NCRISC), top-32 10.0 / 9.2,
reduce 13.3, read 11.5 us. All-gathers 10.0 + 6.7 us, candidates + draw 25.4 us.
**Grammar fold** (`NEMOCHONK_SAMPLER_GMASK=fold`; default since `fdeb0114e2a`, after jobs `fold` at `37f010b7177`
and `ag1`). `FoldedMask` hands the packed
mask to LocalTopK v3 (`TK_MASK`): the reader sets -inf at the 0 bits of each 8-tile batch in L1 before the FPU reduce,
and the merge re-applies its groups' mask words to the rows it reads from DRAM. No GrammarMask program runs, and the
logits stay unmasked. It falls back to GrammarMask off the per-shard v3 path (forced argmax, multi-step reduction, a pad
before top-k) and with logprobs, whose logits would otherwise be unmasked. Expected about -20 us on grammar steps with
llguidance-like masks. **Measured -13.6 us**: traced grammar step 120.1 → 106.5 us with an llguidance-like mask (2000
excluded, 16 rows) and 230.7 → 187.6 us with a dense mask (30 % excluded, every row). Exact vs torch.topk of the masked
shards on 5 masks; test_sampler_card and test_draw PASS. It falls short of the estimate because masking in the reader
costs more than estimated. Setting -inf at each 0 bit on NCRISC is about 23 cycles per excluded token: with the dense
mask, TK-READ grows from 11.5 to 97 us and the masked LocalTopK spans 142.6 us. Sparse llguidance masks pay little of
that. A word-level masked write (two bf16 per 32-bit store) would bound the dense case at about 50 us; not built,
since real masks are sparse. `GMASK=fused` keeps GrammarMask.
**One all-gather** (`NEMOCHONK_SAMPLER_AG=one`; default since `a011858848a`, after job `ag1` at `08c4ed5dbaf`). LocalTopK v3 writes values and the
uint16 index bits as one bf16 [32, 64] (`TK_PACKED`). TTSampling (`models/common/sampling/tt_sampling.py`, opt-in hook)
calls `local_topk(packed=True)` only when the candidate stage consumes the result, and gathers once. cand.cpp reads
tiles 2t / 2t+1 (`CAND_PACKED`). Expected about -6 us per step; **measured -6.3 us** (traced step without grammar
99.3 → 93.0 us). Packed output bit-exact on 7 cases; the same tokens as two gathers over 10 parameter sets on all
chips; test_sampler_card PASS alone and with the fold; test_draw PASS. Profile with both: 3 programs (LocalTopK, one
all-gather 7.2 us, candidates + draw 24.8 us), 0.9 us of gaps. `AG=two` keeps two all-gathers.
Sampler step at these defaults: about 93 us without grammar and about 106 us with an llguidance-like mask (both
traced, test_topk32 / test_draw; the target was <= 200 us).
**Served re-run at these defaults** (job `smoke_sampling4`, `a011858848a`, `serving/smoke_real.sh sampling`, LANE=all,
traced product decode, run with NEMOCHONK_DECODE_BUCKETS=16 MAX_MODEL_LEN=65536 because serve.sh at the buckets default
dies in warm-up on an L1 clash, assigned to the framework and MQA decode agents; results
runs/nemochonk-claude/sampling/real_0225). test_sampler_card PASS. temp0, topk, card_k32 and card PASS with every decode
and prefill step on the device. Card recipe (temperature 1, top_p 1, min_p 0.005, top_k unset): 67 decode steps, 66
of them with the device grammar mask, 7 prefills, **host share 0.0**, 308 watched draws, bound may-bite 0, repeats
identical. nominp stays on the host as required (54/54). gpqa_minp PASS (2269 watched device draws, may-bite 10).

**Served B=16 gap** (job `served_prof3`, `9fb3ce75b93`, run with NEMOCHONK_DECODE_BUCKETS=16 MAX_MODEL_LEN=65536,
which is served_b16's layout; adapter timeline `NEMOCHONK_STEP_LOG`, per-request stamps `served_bench --rows-out`, split by
`tools/served_timeline.py`; data in runs/nemochonk-claude/served_prof_0307). served_b16 measured 25.13 ms/token at B=16
against 21.2 ms per generator step. Expected served step = device step 21.2 + sampler 0.1 ms ≈ 21.3 ms, if the host is
overlapped. Measured:
* Bench B=16/128: **23.09 ms/token** (3 repeats 23.6 / 22.8 / 22.9). Counting tokens instead of chunks: 23.60 / 22.65 /
  22.78; 2-4 of 16 requests got merged chunks, worth +0.03-0.1 ms.
* Steady step: decode submit interval while all 16 rows decode, **median 21.2-22.1 ms**. In the wave without a
  re-capture in that window, mean 21.13 and median 21.17 ms, equal to the device step. The host is not on the
  critical path: async decode overlaps every step, and the adapter takes 0.17 ms per step (no reloads). cProfile of the
  engine thread: 2.52 of 3.03 s waiting for the device in the plugin's finalize_decode.
* Other users' prefill inside the early users' gaps: two prefill calls of 8 rows each, about 0.73 s each; adds
  **1.06-1.08 ms/token** on average and up to 11 ms/token for the 8 users of the first call. This is what admitting 16
  simultaneous requests costs, and the bench charges it to the early users.
* First decode after the prefills: decode_forward takes 104-130 ms, of which a 50-53 ms **trace re-capture after
  every prefill** (re-captures track prefill calls 1:1; passed to the framework agent), plus input and sampling reloads.
  When it falls in the steady window it adds 0.6-0.85 ms/token.
* B=1/128 with the bucket-16 layout: 14.04 ms/token, steady 13.62 ms median, re-capture 48 ms after its prefill
  (+0.38 ms/token).
So the served step equals the device step; the remaining 1.9 ms over the generator is prefill admission (about 1.1)
plus the per-prefill re-capture and reload (about 0.7). The 2 ms that came off since served_b16 is mostly the run's
newer model and sampler (stock sampler 432 us vs about 100 us now).

**Served warm-up** (job `served_warm`, `9a7f8b040a6`, lead request after the l1ctx finding; flags
NEMOCHONK_PREFILL_BUCKETS=1 NEMOCHONK_PREFILL_P0_BUCKETS=1 NEMOCHONK_SNAP_RTCOPY=1 NEMO_MQA_EXP=kring, decode buckets 1,16,
MAX_MODEL_LEN 1M as served, MAX_NUM_SEQS 16; data runs/nemochonk-claude/served_warm_0403; rc=1 because the API suite
fails 10). Target: 0 compiles and 0 re-captures after warm-up. **Not met.**
* Warm-up wall time, start to /v1/models: **cold JIT cache 1421 s** (eager prefill warm-up 1224 s, 4072 programs; decode
  59 s; traced prefill pass 34 s), **warm JIT cache 190 s** (prefill pass 20.7 s, the P0 shape T0 8192 alone 11.9 s).
* Bench, cold-cache server: B=1 128/128 **5.46 ms/token** (steady 5.44 ms, TTFT 103 ms); B=16 128/128 **24.19 / 23.00 /
  24.89 ms/token** (steady median 22.3 / 20.9 / 21.6 ms; TTFT mean about 1.43 s = 15 rows of 128 prefilled one by one at
  about 91 ms per row).
* Mixed pass (24 requests, staggered, prompts 100-6000, 6 continuations, 3200 cached tokens): TTFT mean 566 ms, max
  1719 ms (5599-token prompt); ms/token mean 41.2, max 150.5 (rows that decode through other users' prefills).
* After warm-up, cold-cache run: **91 new programs, 89 re-captures** (b1 7/1, b16 38/4, mixed 31/24, API 14/59, end
  1/1). Warm-cache run (B=16 only): 47 / 4. Classes, from served_warmcheck (start, end) rows:
  1. The first B=16 decode after a 15-row prefill compiles **37 programs** in every server (1.43 s decode_forward,
     every process; the JIT cache does not help, the program cache is per process). Not a prefill shape: decode-side
     eager work with 16 live rows that the warm-up (all slots inactive) never runs.
  2. Prefill **tails**: the adapter splits a final chunk at its last 128-block boundary (prefix snapshot), so the
     piece gen.prefill runs starts at a block multiple and is shorter than 128: (1536, 1631), (512, 597), (128, 136),
     (4480, 4508), (3840, 3846), ... 1-3 programs each, also for a repeated start with another length ((128, 136) 2,
     (128, 191) 3, (128, 210) 1). Warm-up runs start 0 per bucket and P0 starts with full chunks only.
  3. **Short fresh prompts** (0, 21), (0, 24), (0, 25), (0, 26), (0, 43), (0, 2): 1-2 programs on first sight of the
     length, and (0, 24) compiled again in multi-row calls (slots [1, 2], [3, 4, 5], [6, 7, 8], [9..14], [15]); so a key
     beyond (start, length) (row count or slot) enters some program.
  4. **Re-captures without new programs** (59 in the API phase against 14 programs): one per decode after almost every
     prefill call, and one at decodes with no prefill where the active row count drops (5 -> 4 -> 3 -> 2: a request
     finished while others decode). The tracker reports a live post-capture buffer at those points; which op allocates
     it is what job served_diag names (below). Each costs 80-160 ms.
  B=1 waves 2-4 (same slot, same shape) re-capture 0 times, so a prefill as such does not force one.
* Prefill-admission cost at B=16 (1.06 ms/token in served_prof3): vLLM scheduling knobs, same stack. Expected: decode
  interleave off changes nothing (all 16 arrive at once, so no decode runs between the prefill calls either way);
  max_num_batched_tokens 2048 changes nothing (15 x 128 = 1920 fits one step). Measured: interleave off 24.15 / 22.87 /
  24.84 ms/token, TTFT 1.43-1.45 s; max_num_batched_tokens 2048 24.16 / 22.89 / 24.88, TTFT 1.43-1.46 s; default
  24.19 / 23.00 / 24.89. **No scheduling knob moves it**: the cost is prefill time (rows run one by one, about 91 ms per
  128-token row) that the bench charges to users who are already decoding. What moves it is batched-row prefill
  (NEMOCHONK_PREFILL_BATCH=1, opt-in in the model; prefill_bound: 16 x 128 from about 1.33 s to about 0.55 s bound, i.e.
  about -0.6 ms/token and TTFT about 1.4 -> 0.6 s), a model change and not measured served.

**API parameter tests, real model** (tt-inference-server 560d03f, 22 tests; per-test report in each run's api/).
| job, commit | setup | pass | fail | failures |
|---|---|---|---|---|
| served_fused2, `86ee98cab45` | default reasoning (high) | 11 | 11 | stop[seq0], verbatim_echo, non_uniform_seeding, 8 penalties: all empty or missing content |
| served_fused3, `cdb9d847a8d` | reasoning_effort low injected (probe) | 14 | 8 | stop[seq0], non_uniform_seeding, 6 penalties: empty content |
| served_warm, `9a7f8b040a6` | default reasoning, served_warm flags | 12 | 10 | stop[seq0], verbatim_echo, non_uniform_seeding (content None); 7 penalties (empty reply, baseline or penalized) |

served_warm's 10 are served_fused2's class, the same as REPORT.md classifies ("the test asks more than the API promises":
the model always reasons and the test's max_tokens or stop string ends inside the reasoning). No new class: every
failure message is content None or "empty reply (no non-whitespace text)", and the set is served_fused2's minus
repetition_penalty-natural_repetition, which passed here (temperature 0.1, seed-dependent reasoning length).

**Before committing a sampler kernel change:** `python3 tools/check_kernels.py` (host only, no ttnn). It fails a file
that uses DeviceZoneScoped* / DPRINT without its header, has unbalanced braces/parens/brackets, or is named in
sampler_fast.py but missing. It exists because `e8ee3307138` put a profiler zone in topk_compute.cpp without
api/debug/kernel_profiler.hpp. LocalTopK was already the default, so HEAD could not build the sampler from 19:58Z to
the fix `9e5a92963ab` (found by job prof2; the queued decode_buckets job was affected). The check flags that revision
and is clean on all 90 kernel files of the model folder. A real JIT build needs ttnn, and importing ttnn opens the
boards, so it stays a text-level check.

**Rejected:**
* **Mask on the top-k candidates, with an exact fallback.** I measured the llguidance masks the stub receives (card check, temp0:
  2496 mask rows, `results/sampling/llguidance_masks.txt`). A restricted row excludes about 2k tokens spread over the whole vocab (restricted words from 0 to 8191), and some
  rows allow only 0-1k tokens. A candidate-only mask is exact only when the excluded set misses the top candidates. That is
  data-dependent, so its fallback cannot live in a trace. Option 1 has the same cost and is always exact.
* **Only the B active rows.** The 32 rows are one tile row, so tile ops cost the same for 1 or 32 rows. Option 1 already skips
  all-allowed (inactive) rows. Building ttnn.sampling for B cores instead of 32 would save a few us at most.

### Penalties on the device: feasible, not built (lead question)
Presence, frequency and repetition penalties run on vLLM's host sampler (`supports_device_penalties: False`), so any
request that sets them makes its steps host-sampled. The evals don't set them; tt-inference-server's API tests do
(`test_penalties`, 9 cases).
* **Semantics** (vLLM, applied before temperature, min_p, top-k and top-p): repetition r on every token seen in the
  prompt or the output (logit / r if > 0, else logit * r); frequency f * count and presence pr * [count > 0] on output
  tokens only.
* **Device state per slot:** output token counts (uint16 [32, V/4] per chip, 4 MB) and a prompt bitmask
  ([32, V/32] packed, 256 KB per chip, the grammar mask's format). Both are uploaded when a request starts or resumes:
  the prompt as a bitmask, the output so far as a sparse list. Each step, the draw program increments count[row, token]
  on the chip that owns the token. That is one 2-byte read-modify-write per row, and the token is already known there.
* **Applying them:** fold into the per-chip top-k reader (LocalTopK already reads every logits tile). The reader also
  reads the counts and the prompt bits for each tile and adjusts the values before the FPU row maxima. The merge core
  re-applies the adjustment to the 32 groups it reads back. Extra traffic is 4.25 MB per chip per step, about
  10-15 us at the measured DRAM rate. This runs only in a separate "penalties" trace variant, so steps without
  penalties pay nothing.
* **Cost to build:** about 1-1.5 agent-days. That covers the kernels (counts in the draw, the penalty transform in the
  top-k reader and merge), the state upload and slot remap in the generator, the plugin capability plus its routing
  tests, and a device test vs vLLM's `apply_penalties` on the host. The sparse alternative (rewrite only the seen
  tokens' logits) is cheaper for short contexts but scales with the distinct tokens seen. A 32K-token prompt touches
  most tiles, so it is no cheaper than the dense pass.
* **Recommendation:** not now. Served eval speed doesn't depend on it. The 9 API cases stay correct on the host path,
  just slower (host share > 0 only for requests that set penalties).

