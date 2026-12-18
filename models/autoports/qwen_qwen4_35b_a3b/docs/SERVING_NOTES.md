# Serving notes: vLLM + vllm-tt-plugin for Qwen4-35B-A3B on P300 (1x2)

Stack: vLLM 0.32.0 (`+empty`, in `python_env`), vllm-tt-plugin checkout
`/home/vkovacevic/bringup-qwen4-p300/vllm-tt-plugin` at `bad51ec` (stack base on `f6fe76b`), transformers 5.16.1.
Plugin file references below are `src/vllm_tt_plugin/<file>:<line>` in that checkout; vLLM references are under
`python_env/lib/python3.12/site-packages/vllm/`.

## 1. Stand-in serving on the P300 mesh

STANDIN_RESULTS_PLACEHOLDER

## 2. Interface checklist for the Qwen4 adapter (`tt/generator_vllm.py`)

Authority: plugin `docs/MODEL_INTERFACE.md`, `MODEL_SETUP.md`, `MODEL_EXECUTION.md`, `MODEL_LIFECYCLE.md`,
`MODEL_CAPABILITIES.md`, `DECODE_RELOAD_CONTRACT.md`. Compact in-tree example of contract v1 + async decode:
`models/demos/llama31_8b_qb2/tt/generator_vllm.py` (184 lines).

### Registration
- HF architecture `Qwen4MoeForConditionalGeneration` is not registered anywhere (vLLM or plugin). Register it with
  `TT_MODEL_CLASS_OVERRIDES="TTQwen4MoeForConditionalGeneration=models.autoports.qwen_qwen4_35b_a3b.tt.generator_vllm:<Class>"`.
  The override registers both the bare and the `TT` name unconditionally (`platform.py:1520-1532`) and logs
  `Applied TT_MODEL_CLASS_OVERRIDES: ...` (check it in the engine process log too). The plugin rewrites every checkpoint
  architecture to `TT<arch>` in `check_and_update_config` (docs/MODEL_SETUP.md "Registration").
- Do not make the class `SupportsMultiModal` and do not declare vLLM's `IsHybrid`: the request path then stays text-only and
  vLLM treats the model as a plain transformer (see 3.1).
- Alternative: an `EXTRA_MODELS_DIR` bundle with `vllm_metadata.json` `{"arch": ..., "main_class": ...}`
  (`platform.py:1468`). The override is simpler for a model in tree.

### Config loading (blocker without a fix: the server does not start on the raw snapshot)
- `config.json` has `model_type: qwen4_moe`. transformers 5.16.1 and vLLM 0.32 do not know it:
  `get_config(snapshot)` raises `ValueError: ... model type qwen4_moe but Transformers does not recognize this
  architecture` (probe log `logs/serving_probe_qwen4_config.log`). There is no `auto_map` for the config, so
  `--trust-remote-code` does not help.
- The same schema exists as `qwen4_exp` (`transformers/models/qwen4_exp/configuration_qwen4_exp.py`, `Qwen4ExpConfig`
  with `Qwen4ExpTextConfig`/`Qwen4ExpVisionConfig`). Every text_config key of the checkpoint is an attribute of
  `Qwen4ExpTextConfig` (probe: no missing attributes).
- Fix that stays in the model folder: `tools/serving/make_served_config.py <snapshot> <out_dir>` writes a copy of
  `config.json` with `model_type` `qwen4_exp` / `qwen4_exp_text` / `qwen4_exp_vision` and the M-RoPE keys
  (`mrope_section`, `mrope_interleaved`) dropped from `text_config.rope_parameters`; launch with
  `--model <snapshot> --hf-config-path <out_dir>`. Verified: `get_config(out_dir)` gives `Qwen4ExpConfig`, 40 layers,
  `uses_mrope False`, architectures unchanged.
- Why drop M-RoPE: with `mrope_section` present vLLM sets `model_config.uses_mrope`, and the plugin then expects
  `prefill_forward` to return `(output, rope_deltas)` and sends `rope_deltas_all_users` on decode (MODEL_EXECUTION.md,
  "Multimodal inputs and request-specific RoPE"). For text-only positions (t = h = w) interleaved M-RoPE equals plain
  partial RoPE (rotary dim 64 of 256, theta 1e7), which is what vLLM itself does for text-only Qwen4Exp
  (`model_executor/models/config.py:894` `_strip_qwen4_exp_mrope`).
- Note for the model design: `Qwen4ExpTextConfig` rewrites `full_attention` layer types to `qwen_sparse_attention`
  (`configuration_qwen4_exp.py:180-184`): the 10 attention layers (3, 7, ..., 39) are QSA, sparse attention with an
  indexer (`indexer_n_heads 4`, `indexer_head_dim 128`, `indexer_kv_heads 1`, `indexer_compress_ratio 4`,
  `indexer_budget 2048`). The other 30 are GDN (`linear_attention`). Also `hc_count 4` (hyper-connections),
  `ple_layer_ids [2]` (n-gram PLE embedding), MTP head (1 layer).

### Class attributes
| Item | Value for Qwen4 | Why |
|---|---|---|
| `decode_input_update_contract = 1` | required | four reload commands per decode (DECODE_RELOAD_CONTRACT.md); reject a `reset_batch` kwarg |
| `model_capabilities` on class and instance | dict below | runtime sampling reads it directly (MODEL_INTERFACE.md "Minimum implementation") |
| `supports_sample_on_device` | True | otherwise `sample_on_device_mode` is rejected |
| `max_device_top_k` | the sampler's real bound (32 with the common sampler) | card recipe top_k 20 is inside it; plugin does not check the value |
| `supports_device_penalties` | False unless the device sampler implements presence/frequency/repetition penalties | default True; a penalty request would otherwise be sampled wrong on device |
| `supports_async_decode` | True (with `--async-scheduling`) | needs split submit/read, resident token+position, page-table-only refresh |
| `supports_prefix_caching` | True only with model-owned GDN snapshots | see 3.3 |
| `prefix_cache_recurrent_state_in_model` | True together with prefix caching | `platform.py:2345-2355`, `config.py:86` |
| `supports_chunked_prefill` | True | prompts > `max_num_batched_tokens` (2048 default) arrive in chunks |
| `preserve_prefill_state_slots` | True | a continuing chunk keeps the slot holding its GDN state (3.2) |
| `supports_prefill_sampling_mask` | True (recommended) | otherwise any step containing an intermediate chunk is host-sampled |
| `supports_device_grammar` | optional | structured output otherwise host-sampled |
| `tt_supported_decode_batch_sizes` | e.g. (1, 32) if both traces are captured | decode pads to the nearest prepared bucket, else to `max_num_seqs` |
| `fabric_config` | dict of `ttnn.set_fabric_config` kwargs, if the CCLs need non-default fabric | default for multi-device is FABRIC_1D |

### Methods (signatures as the plugin calls them)
- `@classmethod initialize_vllm_model(hf_config, mesh_device, max_batch_size, max_seq_len=..., tt_data_parallel=1, optimizations=None) -> adapter`
  (`loader.py`). `hf_config` is the `Qwen4ExpConfig` from `--hf-config-path`; weights must be read from
  `hf_config._name_or_path`... note: with `--hf-config-path`, `_name_or_path` is the config dir, so read the checkpoint
  path from an env var or from `vllm_config.model_config.model` (the adapter gets only `hf_config`; keep a model-folder
  env var such as `QWEN4_CKPT_DIR`, defaulting to the HF snapshot).
- `@classmethod get_max_tokens_all_users(model_name, num_devices, tt_data_parallel, max_model_len, max_num_seqs) -> int`:
  the shared KV pool in tokens; default 131072 if absent. TT does not profile memory: size it from DRAM measured free
  after weights (README "max_model_len And KV Cache Capacity").
- `allocate_kv_cache(shape, dtype, num_layers)` (or `allocate_kv_cache_per_layer(per_layer_specs)`): `shape` is
  `(num_blocks, kv_heads_per_device, block_size, head_dim)` = `(N, 1, block, 256)` for TP2 with 2 KV heads.
  `num_layers` will be 40 (all layers, see 3.1): allocate KV only for the 10 QSA layers, plus the indexer cache, both
  addressed by the same block ids so prefix-cache hits also carry the indexer keys. Return an opaque object; it comes
  back as `kv_cache`.
- `prefill_forward(tokens, start_pos, prompt_lens, page_table, kv_cache, enable_trace, empty_slots, sampling_params=None, prefill_sampling_mask=None, **kw)`:
  row i computes `tokens[i, start_pos[i]:prompt_lens[i]]` at absolute positions (`prompt_lens` is the exclusive chunk
  END, not a length); writes GDN/conv state to slot `empty_slots[i]`; returns `[B,1,V]` host logits (last token only)
  or `[B,1]` device-sampled ids. Rows have different lengths in one call (batch them, don't loop weight reads).
- `decode_forward(tokens, start_pos, page_table, kv_cache, enable_trace, read_from_device, sampling_params=None, slot_remap=None, reload_inputs, reload_page_table, reload_sampling_params, reset_sampling_state, prompt_tokens=None, output_tokens=None, **kw)`:
  `start_pos=-1` marks padding rows; apply `slot_remap` (row i reads old slot `remap[i]`, a full permutation over all
  `max_num_seqs` slots, exactly once) to GDN recurrent state, conv state, sampler seed/penalty state BEFORE the step;
  `tokens`/`start_pos` are stale when `reload_inputs=False`.
- `read_decode_output(output, async_read=True) -> (handles, events)` and
  `process_decode_output_host(handles, is_tokens) -> [B,1] ids or [B,1,V] logits` for async decode.
- `warmup_model_prefill(kv_cache, can_sample_on_device, enable_trace)`,
  `warmup_model_decode(kv_cache, max_batch_size, num_blocks, can_sample_on_device, enable_trace)`: called eager first,
  then with `enable_trace=True` (trace_mode all/decode_only). Compile everything traced here, over the vLLM-allocated cache.
- `release_request(slot)`: free model state (GDN snapshot session, sampler state) of the request in `slot`; called on
  finish and preemption (`model_runner.py:1010-1071`).
- `note_state_slots_moved({old: new})`: optional; update host-side slot ownership after an accepted remap (do not
  repeat the device gather).
- `release_persistent_capture()`: release traces while the mesh is still open (the plugin never calls a `shutdown`).
- Optional `get_kv_cache_spec(vllm_config)`: do NOT implement for Qwen4 (3.1).

## 3. Hybrid (GDN + attention) state in the plugin

### 3.1 No vLLM mamba path on TT; state is model-owned
- vLLM's hybrid machinery (MambaSpec groups, `mamba_cache_mode` "align", state inside KV blocks) is keyed on the model
  class implementing `IsHybrid`. The TT runner accepts only `AttentionSpec` / `UniformTypeKVCacheSpecs` groups
  (MODEL_SETUP.md "KV budget and specifications"). The plugin turns `mamba_cache_mode` to `none` whenever prefix caching
  is off or the model owns its recurrent state (`platform.py:312-336`, `_renormalize_mamba_cache_config`).
- With a non-hybrid TT class, `ModelConfig.get_num_layers_by_block_type(..., "attention")` returns all 40 layers
  (`vllm/config/model.py:1714-1729`), the worker builds one homogeneous `FullAttentionSpec` named `"foo"`
  (`worker.py:434-470`), and `allocate_kv_cache(shape, dtype, 40)` is called (`model_runner.py:842-860`). The KV pool is
  token-based (`get_max_tokens_all_users`), so the 40-vs-10 layer count does not change the block count; the adapter
  simply allocates 10 layers' worth. A `get_kv_cache_spec` hook naming only the 10 QSA layers would fail the
  "every attention layer must appear" check (`model_runner.py:778-794`, multi-group) / per-layer coverage
  (`model_runner.py:907-1000`).
- GDN recurrent state (per request: 32 v-heads x 128 x 128 fp32 per layer, 30 layers = 63 MB/request at fp32, 31 MB
  per chip at TP2) and conv state (kernel 4) live in model-owned device buffers indexed by a **state slot**.

### 3.2 State slots
- The runner keeps `req_id -> slot` (`model_runner.py:503-506`, comment names GDN recurrent/conv state), slots
  `0..max_num_seqs-1`.
- Prefill: `_alloc_prefill_state_slots` (`model_runner.py:1397-1444`) gives each prefill row a destination slot, passed as
  `empty_slots` (`model_runner.py:2886-2897`, `4334-4344`). Default policy prefers slot == row and skips slots held by live
  off-batch requests; a CONTINUING chunk may get a different slot than its previous chunk. With
  `preserve_prefill_state_slots=True`, `_alloc_preserved_prefill_state_slots` (`model_runner.py:293-334`) keeps continuing
  chunks in their owned slot and reserves all owners first. Qwen4 must declare it (or copy state itself).
- Decode: `_decode_state_slot_remap` (`model_runner.py:1446-1505`) builds a full permutation; `decode_forward(slot_remap=...)`
  must gather every slot-indexed state (GDN, conv, sampler) before the step. Ownership is committed only after
  `decode_forward` returns (`note_decode_state_slots_settled`, `model_runner.py:1507-1520`), then
  `note_state_slots_moved` is called. `None` = identity.
- Release: finished and preempted requests call `release_request(slot)` with the CURRENT slot (`model_runner.py:1010-1027`,
  `1029-1071`); `_release_dead_state_slots` (`model_runner.py:1365-1395`). A preempted request is resumed by re-prefilling
  prompt + generated tokens from position 0 (or from a prefix hit), writing its slot anew.
- Tests that pin the semantics: plugin `tests/test_state_slots.py` (e.g. `test_prefill_continuation_keeps_state_when_rows_change`,
  `test_remap_carries_off_batch_state`, `test_preemption_releases_its_state_slot`).

### 3.3 Prefix caching with recurrent state
- vLLM only caches attention KV blocks; it cannot rebuild GDN state at `start_pos`. The plugin's answer is
  `prefix_cache_recurrent_state_in_model=True` (MODEL_CAPABILITIES.md table; `config.py:86-101`): with
  `--enable-prefix-caching` the platform keeps plain attention prefix caching (`mamba_cache_mode=none`) and installs
  `_install_prefix_hit_clip` (`platform.py:1249-1287`), which wraps `KVCacheManager.get_computed_blocks`: if the model
  registers `vllm_tt_plugin.prefix_hit_clip(token_ids, n) -> m` (longest prefix `m <= n`, block aligned, whose GDN state
  the model can restore), the hit is truncated to `m`. Without a registered clip the hit is passed through unchanged
  (then the model must recompute the unsnapshotted part inside one step: a stall).
- Not done by the plugin: snapshotting. The model must snapshot GDN + conv state at block boundaries (e.g. at the end of
  every prefill chunk and at the prompt end) keyed by a hash of the token prefix, store them in its own DRAM pool with
  LRU eviction, and on a prefill row with `start_pos > 0` decide: (a) continuation (slot's state matches
  `tokens[:start_pos]`) -> use the slot; (b) prefix hit -> copy snapshot into `empty_slots[i]`; (c) neither -> error
  (must not happen with a correct clip). Register `prefix_hit_clip` in the adapter module at import time in EVERY
  process (the clip runs in the engine core process; the adapter module is imported there when the model class is
  resolved: verify). `prefix_hit_clip` must make the same decision the model will make, before the first chunk runs.
- `prefix_hit_clip` key: the snapshot store lives on the worker (device) side; the clip runs in the scheduler. In
  the default single-process (`uni`) executor both are one process; keep it that way, or mirror the snapshot index.
- vLLM's alternative "align" mode (state in KV blocks, `_mamba_block_aligned_split`, `scheduler.py:832-860`) is not
  usable on TT (needs MambaSpec groups).

### 3.4 Chunked prefill resume
- Scheduler-driven chunks: `start_pos` = tokens already computed; partial chunks end on 128-token boundaries
  (`tt.prefill_chunk_alignment`, default 128, `config.py:756-777`, `scheduler.py:845-870`). Default
  `max_num_batched_tokens` 2048 for `vllm serve`: a 32k prompt is 16 chunks; raise it (e.g. 8192 or 16384) for TTFT.
- Continuing chunk: same slot with `preserve_prefill_state_slots`; GDN state continues from the slot, attention KV from
  the page table. Intermediate chunks emit no token; declare `supports_prefill_sampling_mask` so such steps stay
  device-sampled.
- Decode steps are interleaved between long prefill steps (`tt.decode_interleave_*`, README Configuration).

### 3.5 Warmup / trace capture
- `TTModelRunner.warmup_model`: `warmup_model_prefill(enable_trace=False)`, `warmup_model_decode(enable_trace=False)`,
  then (trace_mode all) `warmup_model_prefill(enable_trace=True)` and `warmup_model_decode(enable_trace=True)`
  (MODEL_LIFECYCLE.md). `num_blocks` = max block-table width per request. Every program a trace uses must be compiled
  before capture; the KV/indexer cache shape and the GDN state pool shape are part of program keys. Set
  `TT_METAL_TRACE_ALLOC_TRACKING=1` and capture over the vLLM-allocated cache.

## 4. Sampling
- `generation_config.json`: temperature 1.0, top_p 0.95, top_k 20 -> every default request is device-eligible with
  `max_device_top_k=32`. Do not pass `--override-generation-config` for top_k (it would widen 20).
- Host fallback triggers: top_k < 1 or > max_device_top_k with temperature > 0; logprobs beyond what the device
  returns; penalties when `supports_device_penalties=False`; structured output without device grammar; seeded requests
  with `seeded_sampling_policy=host`. Count host-sampled decode steps in the adapter (`sampling_params is None` on a
  decode call) for REPORT.md.
- Seeds arrive as signed 64-bit; reduce on the device boundary (llama31_8b_qb2 README: modulo 2**31 - max_ctx - 1 plus
  absolute position).

## 5. Tokenizer, chat template, parsers (vLLM 0.32)
Probe: `tools/serving/probe_qwen4_vllm_config.py` (log `logs/serving_probe_qwen4_config.log`).
- vLLM has no `qwen4` tokenizer mode, reasoning parser or tool parser (`tokenizers/registry.py`, `reasoning/__init__.py`,
  `tool_parsers/__init__.py`). Qwen4 support upstream is `vllm/models/qwen4_exp` (CUDA/ROCm only, raises on other
  platforms) under architectures `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration` / `Qwen4ExpMTP`.
- `--tokenizer <snapshot> --trust-remote-code` loads `Qwen4Tokenizer` (tiktoken; `vocab_size` 248320) as
  `CachedQwen4Tokenizer`. It has no `chat_template` attribute; its `apply_chat_template` is Python-rendered (encoding_qwen4.py),
  ignores a `chat_template` kwarg, and with `tokenize=False` returns the rendered string (default system line
  "Reasoning effort is set to high.", generation prompt ends with `<think>`). vLLM's HF renderer resolves a chat template
  first, so pass `--chat-template <snapshot>/tokenizer-compat/chat_template.jinja` (same rendering; verified identical ids
  for normal text).
- `tokenizer-compat/` (fast HF tokenizer + jinja + `response_template`) gives identical ids except when message text
  contains control strings (`<think>`, `<tool_call>`, ...): the real encoder keeps them as text (`361 26003 29` for " <think>"),
  the compat/jinja path makes them control tokens (`220 248068`). Both vLLM paths (jinja render + tokenize) behave like
  compat. Exact ids would need a custom renderer; impact limited to prompts containing those literals (record it).
- Reasoning parser: `--reasoning-parser qwen3` instantiates with both tokenizers (`Qwen3ParserReasoningAdapter`); the
  `hf` reasoning parser rejects Qwen4's response_template (`reasoning_content` field unsupported).
- Tool parser: `--tool-call-parser qwen3_coder` (= `qwen3_xml`, `Qwen3EngineToolParser`, structural tag `qwen_3_coder`)
  matches Qwen4's `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>` format
  (response_template `tool_calls` in tokenizer-compat). `hf` tool parser also instantiates. Plus `--enable-auto-tool-choice`.
  Both still need one real tool call and one reasoning split checked on the served model.
- `reasoning_effort`: pass via `chat_template_kwargs` (`xhigh|high|low|off`, default high).

## 6. Known plugin defects / traps hit
DEFECTS_PLACEHOLDER
