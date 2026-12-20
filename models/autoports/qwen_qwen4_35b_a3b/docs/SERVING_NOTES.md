# Serving notes: vLLM + vllm-tt-plugin for Qwen4-35B-A3B on P300 (1x2)

Stack: vLLM 0.32.0 (`+empty`, in `python_env`), vllm-tt-plugin checkout
`/home/vkovacevic/bringup-qwen4-p300/vllm-tt-plugin` at `bad51ec` (stack base on `f6fe76b`), transformers 5.16.1.
Plugin file references below are `src/vllm_tt_plugin/<file>:<line>` in that checkout; vLLM references are under
`python_env/lib/python3.12/site-packages/vllm/`.

## 1. Stand-in serving on the P300 mesh

Stand-in: **Qwen/Qwen3-0.6B** (ungated) through the in-tree tt_transformers-compatible adapter
`models/ttt_compat/tt/generator_vllm.py:QwenForCausalLM` (the QB2 adapters in `models/demos/*_qb2` hard-require a 1x4
mesh, e.g. `llama31_8b_qb2/tt/decoder.py:34-44`; `models/tt_transformers` is empty in this tree and the plugin's built-in
Qwen3 entry points there, so the class is selected with `TT_MODEL_CLASS_OVERRIDES`). Qwen3-8B (named for P300 in
`ttt_compat/tt/model_config.py:3837`) was not used: its download ran at ~4 MB/s. The gated Llama checkpoints
(vocab 128K, which would also exercise the device sampler) were not fetched: using the stored HF token was denied.

Script: `tools/serving/standin_serve_and_bench.sh <model> <port> <users>` (server + client + clean stop in one
`devjob.sh` job). Clients: `tools/serving/client_bench.py` (chat, stream, 128/128 timing, concurrency),
`tools/serving/client_checks.py` (reasoning split, one tool call, prefix-cache reuse). Logs:
`logs/serving_standin_qwen3_0.6b{,_host,_checks,_noreasoning}.log`.

### Launch that worked (2026-12-18, plugin bad51ec, vLLM 0.32.0)
```bash
cd /home/vkovacevic/bringup-qwen4-p300/tt-metal && source python_env/bin/activate
# inherited, never changed: TT_VISIBLE_DEVICES=0,1
#   TT_MESH_GRAPH_DESC_PATH=$PWD/tt_metal/fabric/mesh_graph_descriptors/p300_mesh_graph_descriptor.textproto
export PYTHONPATH=$PWD HF_HOME=/home/vkovacevic/bringup-qwen4-p300/hf HF_HUB_OFFLINE=1
export HF_MODEL=Qwen/Qwen3-0.6B                                    # ttt_compat reads weights from here
export TT_CACHE_PATH=/home/vkovacevic/bringup-qwen4-p300/tt_cache_standin
export MESH_DEVICE=P300                                            # plugin + ttt_compat -> (1,2) mesh
export TT_METAL_TRACE_ALLOC_TRACKING=1
export TT_MODEL_CLASS_OVERRIDES="TTQwen3ForCausalLM=models.ttt_compat.tt.generator_vllm:QwenForCausalLM"
python -m vllm.entrypoints.openai.api_server --model Qwen/Qwen3-0.6B --host 127.0.0.1 --port 8712 \
  --max-model-len 8192 --max-num-seqs 32 --block-size 64 --async-scheduling --enable-prefix-caching \
  --additional-config '{"tt": {}}' \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser hermes --enable-prompt-tokens-details
```
Log confirms: `Applied TT_MODEL_CLASS_OVERRIDES` (API server and EngineCore), `Automatic prefix caching is enabled`,
`Chunked prefill enabled ... max_num_batched_tokens=2048`, fabric `FABRIC_1D` on 2 devices,
`max_tokens_all_users=131072` -> 2080 blocks of 64 (133,120 tokens), `trace_mode=all`. Healthy 25 s after launch with
warm caches (first launch: ~75 s incl. weight conversion). `sample_on_device_mode` must stay unset for this stand-in (6.1),
so every step is host-sampled (full-logit readback).

### Measured (1 user = warm, 3 reps; 128 prompt tokens, 128 output tokens, ignore_eos)
| Check | Result |
|---|---|
| chat completion | OK; with `--reasoning-parser qwen3` reasoning and content are split (`finish_reason stop`) |
| streamed completion | OK, 32 chunks for 32 tokens |
| tool call (`hermes`, `tool_choice auto`) | OK: `get_weather({"city": "Paris"})`, `finish_reason tool_calls` |
| prefix cache | 1207-token prompt repeated: `cached_tokens` 0 then 1152 (18 blocks of 64), identical greedy text |
| 1 user, greedy | TTFT 14.4 ms; 100.2 tok/s/user (9.98 ms/token) |
| 1 user, temperature 0.6, top_k 20 (host sampler) | TTFT 23.5 ms; 56.6 tok/s/user (17.7 ms/token): host top-k/top-p costs ~7.7 ms per step |
| 4 users, greedy | 93.0 tok/s/user, 364 tok/s total, TTFT mean 42 ms |
| 8 users, greedy | 87.9-91.8 tok/s/user, 672-699 tok/s total, TTFT mean 77-80 ms |
| 32 users, greedy | 41.0 tok/s/user, 1218 tok/s total, TTFT mean 251 ms / max 340 ms |
| plugin `tests/tt` (with reasoning parser) | 53 passed, 10 failed, 4 skipped: 1 test-config failure (`test_bad_words` needs `--tt-reasoning-token-budget` for a reasoning model) + an EngineCore crash (6.2) that failed the remaining 9 by connection error |
| `test_structured_output_dp1`, `test_tt_penalties`, `test_host_only_params` without reasoning parser | 14 passed |
| preemptions | 0 |

These are stand-in numbers (0.6B, host sampling) and say nothing about Qwen4 speed; they show the stack, the
P300 mesh, async scheduling, chunked prefill and prefix caching work end to end.

### Proposed Qwen4 launch (not yet run: needs the adapter)
```bash
SNAP=/home/vkovacevic/bringup-qwen4-p300/hf/hub/models--Qwen--Qwen4-35B-A3B/snapshots/c93e56b88723044caa5fb44d752795e41f7a0cc8
CFG=<model folder>/serve_config     # python tools/serving/make_served_config.py $SNAP $CFG (config.json + generation_config.json)
export MESH_DEVICE=P300 TT_METAL_TRACE_ALLOC_TRACKING=1 \
  TT_MODEL_CLASS_OVERRIDES="TTQwen4MoeForConditionalGeneration=models.autoports.qwen_qwen4_35b_a3b.tt.generator_vllm:<Class>"
python -m vllm.entrypoints.openai.api_server --model $SNAP --hf-config-path $CFG --served-model-name Qwen/Qwen4-35B-A3B \
  --tokenizer $SNAP --trust-remote-code --chat-template $SNAP/tokenizer-compat/chat_template.jinja \
  --max-model-len <fits> --max-num-seqs 32 --block-size <model's> --max-num-batched-tokens 8192 \
  --async-scheduling --enable-prefix-caching --enable-prompt-tokens-details \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --additional-config '{"tt": {"sample_on_device_mode": "all"}}'
```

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
  (`loader.py`). `hf_config` is the `Qwen4ExpConfig` loaded from `--hf-config-path`, so `hf_config._name_or_path` is
  the config dir, not the checkpoint (`get_config(self.hf_config_path or self.model, ...)`, `vllm/config/model.py:669`).
  The factory receives no `vllm_config`: take the checkpoint dir from a model-folder env var (e.g. `QWEN4_CKPT_DIR`,
  default the HF snapshot) and check it against `hf_config` (vocab 248320, 40 layers).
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
### 6.1 Stand-in adapter declares device sampling it cannot do on 1x2 (ttt_compat, model side)
`QwenForCausalLM.model_capabilities["supports_sample_on_device"]=True` (class level), but on a (1,2) mesh the model
creates no sampler when `padded_vocab/num_devices > TOPK_MAX_WIDTH` (64K; `ttt_compat/tt/model.py:276-289`,
`models/common/sampling/tt_sampling.py:46`). With `sample_on_device_mode: all` the decode warmup fails:
`AssertionError: ttnn_decode_forward got on_device_logits=True but no on-device sampling module exists`
(`logs/serving_standin_qwen3_0.6b.log`). Workaround for the stand-in: leave `sample_on_device_mode` unset.
**Consequence for Qwen4:** vocab 248320 is 124,160 per chip at TP2, also above the 64K `ttnn.topk` width, so the
common multi-device sampler path does not apply; the Qwen4 sampler needs per-chip chunked top-k (two <=64K chunks
per chip, then a 32-candidate merge) or a custom fused top-k. Keep class and instance capabilities consistent.

### 6.2 Plugin: structured output + reasoning parser kills the engine
With `--reasoning-parser qwen3`, `tests/tt/test_structured_output_dp1.py::test_dp1_full_capacity_mixes_structured_and_plain_requests`
made the EngineCore die: `RuntimeError: sample-time grammar output is absent for TT batch request IDs: ['chatcmpl-...']`
(`model_runner.py:3403-3409`, raised from `_finish_front_packed_sync_impl` `model_runner.py:3986`). The runner counts
every scheduled request with structured-output params as needing a bitmask row (`model_runner.py:2724-2742`;
decode: `structured_output.py:56-69`, `async_decode.py:1644-1650`), but vLLM sends no grammar row for a request whose
reasoning has not ended. Without a reasoning parser the same tests pass (14/14). Qwen4 always reasons, so any request
with `response_format` json/regex/choice or a `tool_choice` of `required`/named function (both are structured output)
will crash the served engine. Fix candidates: in the plugin, leave rows without a grammar row unconstrained (only
those in reasoning), with a regression test (plugin change: list it in REPORT.md); or keep eval harnesses on
`tool_choice: auto`. Not fixed here.

### 6.3 vLLM reads `generation_config.json` from `--hf-config-path`
`ModelConfig.try_get_generation_config` uses `hf_config_path or model` (`vllm/config/model.py:1823-1831`). A config dir
without `generation_config.json` silently drops the card defaults (temperature 1.0, top_p 0.95, top_k 20); unset top_k
then means "all tokens" and every step goes to the host sampler. `make_served_config.py` copies the file.

### 6.4 Other observations
- Shutdown: on SIGINT the API server force-kills the EngineCore (`Process manager: force killing remaining processes`).
  The device opened cleanly in the next jobs without a reset; `lsof /dev/tenstorrent/{0,1}` was empty afterwards.
- `tests/conftest.py` imports vLLM (-> TT platform -> ttnn). To run `tests/tt` from a second process while the
  server holds the chips, pass `--confcutdir=tests/tt` and skip `test_config.py`/`test_tile_size.py` (as the script does).
- `test_bad_words` needs `--tt-reasoning-token-budget` for reasoning models (README "Testing"), otherwise content is
  empty after 100 reasoning tokens.
- HF downloads through xet stalled on this host ("connection struggling", concurrency 1); `HF_HUB_DISABLE_XET=1` worked
  (~4 MB/s).
- Plugin defects named in the vllm-serving skill (reverse-order replacement blocks on preemption resume; prefix caching
  disabled for sliding-window configs or block table trimmed) were not hit: no preemption occurred, and Qwen4 has no
  sliding window. Re-check after the first preemption with the real model.

## 7. Qwen4 adapter and first Qwen4 serving (2026-12-18, plugin bad51ec, vLLM 0.32.0)

Adapter: `tt/generator_vllm.py:Qwen4ForCausalLM`. Offline test (no server): `tests/test_vllm_adapter.py`.
Launch + checks in one device job: `tools/serving/qwen4_serve.sh <port>` (client: `tools/serving/qwen4_checks.py`).

### Launch that worked (scaffold decode backend)
```bash
tools/devjob.sh 3600 900 logs/serve_qwen4_scaffold1.log -- \
  env QWEN4_KV_TOKENS=262144 MAX_MODEL_LEN=65536 tools/serving/qwen4_serve.sh 8731
# which runs (env inherited: TT_VISIBLE_DEVICES, TT_MESH_GRAPH_DESC_PATH):
export PYTHONPATH=$ROOT HF_HOME=/home/vkovacevic/bringup-qwen4-p300/hf HF_HUB_OFFLINE=1 MESH_DEVICE=P300 \
  TT_METAL_TRACE_ALLOC_TRACKING=1 QWEN4_DECODE_BACKEND=scaffold QWEN4_KV_TOKENS=262144 \
  TT_MODEL_CLASS_OVERRIDES="Qwen4MoeForConditionalGeneration=models.autoports.qwen_qwen4_35b_a3b.tt.generator_vllm:Qwen4ForCausalLM"
python -m vllm.entrypoints.openai.api_server --model $SNAP --hf-config-path $M/serve_config \
  --served-model-name Qwen/Qwen4-35B-A3B --tokenizer $SNAP --trust-remote-code \
  --chat-template $SNAP/tokenizer-compat/chat_template.jinja --host 127.0.0.1 --port 8731 \
  --max-model-len 65536 --max-num-seqs 32 --block-size 64 --max-num-batched-tokens 8192 \
  --async-scheduling --enable-prefix-caching --enable-prompt-tokens-details \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder \
  --additional-config '{"tt": {"trace_mode": "none", "worker_l1_size": 1386560}}'
```
Fixes against the proposed launch in section 1:
- **Override key without the `TT` prefix.** `TT_MODEL_CLASS_OVERRIDES="TTQwen4Moe...=..."` registers only the TT name
  (`platform.py:1525`: the "bare" name is derived only when the key lacks the prefix), but vLLM's `ModelConfig`
  validates the checkpoint's bare architecture before the plugin rewrites it to `TT<arch>`:
  `Model architectures ['Qwen4MoeForConditionalGeneration'] are not supported`. With the bare key both names are
  registered. (The stand-in passed only because upstream vLLM knows `Qwen3ForCausalLM`.)
- **vLLM model-protocol check.** The bare name then resolves to the adapter class, which vLLM inspects as a text
  generation model (`interfaces_base.is_text_generation_model`: `__init__(vllm_config=...)`, `embed_input_ids`,
  `forward(input_ids, positions)`, `compute_logits`), else `This model does not support --runner generate`. The
  adapter has these as stubs that raise; the plugin builds it through `initialize_vllm_model`.
- `--block-size 64` = Qwen4State block; `allocate_kv_cache` rejects any other shape than `(N, 1, 64, 256) x 40`.
- `worker_l1_size 1386560` (= 1460288 - 72 KB, what `tt/fused/common.open_q4_mesh` uses: room in the dispatcher's
  kernel-config ring for the next fused program) through `--additional-config tt.worker_l1_size`, the plugin's
  device-open parameter (`worker.py:device_params_from_tt_config`). Fabric stays the plugin default for a 2-chip
  Blackhole mesh, `FABRIC_1D`, = what `open_q4_mesh` sets.
- Scaffold: `trace_mode none` (nothing traced), no `sample_on_device_mode` (the scaffold declares no device sampler).
  Fused backend (`QWEN4_DECODE_BACKEND=fused`), as the script sets it: `{"sample_on_device_mode": "decode_only",
  "trace_mode": "decode_only", "trace_region_size": 268435456, "worker_l1_size": 1386560}` (prefill stays
  host-sampled: it returns host logits anyway).
- KV pool / max-model-len: DRAM/chip after weights 17.46 / 31.83 GiB (free 14.37); with the pool of 262144 tokens
  (4128 blocks of 64; 10 QSA layers K+V+raw+compressed indexer ~0.9 MB/block/chip) + GDN/conv/PLE state for 32 slots:
  21.95 GiB; then snapshots (<= 48 x ~32 MB) and prefill workspace (4096-row chunks). `--max-model-len 65536` was served
  (pool allows 262144 for one request, but device prefill is validated only to 32K: `logs/pf_time.log`). The fused
  backend adds its own packed weights: re-measure and lower `QWEN4_KV_TOKENS` before serving it.
- Startup: healthy 60 s after launch (weights 2.6 s from the tensor cache, prefill warmup 28 s for lengths 100 and
  2048 + a T=1 continuation).

### Checks (logs/serve_qwen4_scaffold1.log, 1 user, greedy unless noted)
| Check | Result |
|---|---|
| `/v1/models` | `Qwen/Qwen4-35B-A3B`, max_model_len 65536 |
| streamed completion, 8-word prompt, 32 tokens | 32 chunks; TTFT 1.09 s; 475 ms/token; "with the founding of the city by Romulus and Remus in 753 BC. ..." |
| streamed completion, 104-word prompt | TTFT 0.95 s; 408 ms/token |
| greedy text | "The capital of France is" -> " Paris. ..."; `def fibonacci(n):` -> correct recursive body; "Water boils at" -> " $100^\circ C$ at standard atmospheric pressure ..." |
| chat + reasoning split (`reasoning_effort: low`) | reasoning " The user asks 17*3 = 51. ...", content " 51", finish stop |
| tool call (`qwen3_coder`, `tool_choice auto`) | `get_weather({"city": "Paris"})`, finish `tool_calls` |
| prefix cache | 890-token prompt twice: cached 0 then 832 (13 blocks; GDN state restored from the snapshot at 832), identical greedy text; 1st request 46.8 s (see failures), 2nd 1.5 s |
| sampled request (card recipe from generation_config: T 1.0, top_p 0.95, top_k 20; seed) | coherent ("..., in a faraway land called the Digital Kingdom, there lived a young adventurer named Lily.") |
| preemptions | 0 |

Run 2 (`logs/serve_qwen4_scaffold2.log`, 12:20Z, final adapter: `QWEN4_SNAPSHOT_SPLIT=0`, same launch): all checks
above repeat with identical greedy texts; stream TTFT 0.44 s / 0.45 s, 214 / 209 ms/token; 4 concurrent staggered users
(16 tokens each): every text equals its solo greedy text, wall 12.4 s; the 890-token prompt now gets no prefix hit
(no snapshot inside the prompt without the split: cached 0 twice, same text), first request 17.0 s (compile), second
2.0 s. Adapter: 337 decode steps, all host-sampled (scaffold), 195 ms per row-step.

Scaffold speed (NOT Qwen4 decode speed): 277-288 ms per row-step inside the adapter (prefill at T=1, untraced, one
weight pass per user), ~410-475 ms/token served (plus the [B, 1, 248320] fp32 logits readback and host sampling).
Offline: 200-214 ms/step for 1 user once programs are compiled (`tests/test_vllm_adapter.py`).

### Decode backends and the switch
`QWEN4_DECODE_BACKEND` (read at import; the class capabilities depend on it):
- `scaffold` (default today): TEMPORARY SCAFFOLD FOR API BRING-UP. Every active decode row runs `Qwen4Prefill.prefill`
  at T=1 for its slot; logits go to the host; the plugin samples. `supports_sample_on_device=False`. Must not be
  reported as the model's decode path.
- `fused`: `FusedDecodeBackend` over `tt.fused.decoder.Qwen4Decoder` (buckets B=1 and 32, two traces per step,
  PLE rows uploaded between them, device sampler top_k <= 32, `supports_sample_on_device=True`, `max_device_top_k=32`,
  `tt_supported_decode_batch_sizes=(1, 32)`). The backend refuses to start until the decoder has the methods in
  `FusedDecodeBackend.REQUIRED` (listed in its docstring and in the report to the main agent). Switch: launch with
  `QWEN4_DECODE_BACKEND=fused` (qwen4_serve.sh then sets the device-sampling/trace config).

Both backends share: slot_remap gather of every slot-indexed tensor of Qwen4State (GDN rec by slices + concat, conv and
PLE conv via row-major slices) and of the host PLE context and token history, before the step; inactive rows
(`start_pos -1`) untouched; `decode_input_update_contract = 1` (rejects `reset_batch`).

Capabilities declared: chunked prefill, `preserve_prefill_state_slots`, `supports_prefill_sampling_mask`, prefix caching
with `prefix_cache_recurrent_state_in_model`, async decode, `supports_device_penalties=False`, `max_device_top_k=32`.
Host-sampled decode steps are counted in the adapter (`stats` log line: `host-sampled N`; with the scaffold every step).

### Prefix caching with GDN state (model-owned snapshots)
- Snapshot = GDN rec (30 x [1, 16, 128, 128] fp32, cloned), GDN conv rows, PLE conv rows, PLE n-gram context; ~32 MB
  per chip; LRU of `QWEN4_SNAPSHOTS=48`. Taken where a prefill row or chunk ends on a 64-token block boundary (the
  scheduler's intermediate chunks are 128-aligned), in the scaffold decode each time a slot crosses a block boundary,
  and at the last block boundary inside every prefill row (the row is split there; `QWEN4_SNAPSHOT_SPLIT=1`, default;
  run 2 had it off: no hit for the 890-token prompt).
- Key = token prefix hash + the physical K/V block ids the state was computed against. `vllm_tt_plugin.prefix_hit_clip`
  (registered at import; runs in the engine-core process, which with the default uni executor also holds the worker:
  verified, `clip_calls 1, clip_hits 1, clip_tokens 832` in the served run) clips vLLM's hit to the longest
  snapshotted prefix. A row with `start_pos > 0` is a continuation (slot holds exactly `tokens[:start_pos]`), a restore
  of the snapshot whose blocks equal the row's page table, or a recompute from 0 (logged as `recompute`).
- Why the block ids: see the prefill defect below. A state must only be paired with the K/V of the run that produced it.
- Offline (tests/test_vllm_adapter.py): restore into another slot is bit-exact (`tests/debug_snapshot.py`: all state
  tensors |diff| 0); restore + the snapshot run's own blocks == one-shot (KL 0); unknown blocks -> recompute == one-shot
  (KL 0); remap of two live slots then decode == one-shot (KL <= 0.009); scaffold decode steps == teacher-forced
  one-shot (KL <= 0.007); batched rows of different lengths, masked intermediate rows return placeholders.

### Failures and their class
1. **Split prefill != unsplit prefill (NOT a defect; corrected 12:50Z).** First reported as a prefill defect:
   splitting a 306-token prompt (long2304[:256] + [1000:1050]) across `prefill` calls moved its last-token distribution
   (KL 1.5-10.7 vs unsplit; `tests/debug_prefill_chunks.py`), and K/V of shared prefix positions differed between runs
   of different lengths. Main agent's analysis: runs with the same padded length are bit-exact over the shared prefix
   through all 40 layers (prefill is causal, padding does not leak); different padded shapes change op rounding, and
   this prompt amplifies bf16-level differences through MoE top-8 near-ties (the fp32 reference itself moves EOS p
   0.372 -> 0.194 under 1e-3 noise). Accuracy is judged by aggregate KL on the goldens. Consequences kept in the
   adapter: a restored state is paired only with the K/V blocks of its own run (snapshot key includes the block ids),
   which keeps every request on one consistent computation; the row split at the last block boundary is back on by
   default (`QWEN4_SNAPSHOT_SPLIT=1`) because it gives every prompt a snapshot for session reuse (run 1: 832/890
   tokens reused, identical greedy text). `tests/test_vllm_adapter.py` check 3b (strict KL vs one-shot after a
   chunked run) measures this sensitivity, not an adapter bug.
2. **Prefill compiles per padded length (model, prefill speed).** Every new prompt length (multiple of 32) compiles new
   programs: the first 890-token request took 46.8 s (the prefill itself ~0.5 s), the same prompt again 1.5 s. With
   varied prompts every request pays it until all shapes are cached. Fix in prefill (bucketed chunk lengths), not in
   the adapter.
3. **Batched prefill is a per-row loop (model).** `Qwen4Prefill` prefills one user per call; the adapter loops rows
   (each row a full weight pass). Needs a multi-row prefill in the model.
4. **Scaffold decode speed** (by design, temporary): one untraced prefill pass per active user per step.
5. **Not checked yet:** concurrency beyond 4 users, plugin `tests/tt` suite, preemption/resume, long prompts (> 2K) served,
   structured output (known plugin defect 6.2 with the reasoning parser).
6. **Process slip:** one interactive `python -c` that imported vLLM (and through the TT platform plugin ttnn) ran
   outside devjob (12:48Z, a few seconds, no device open logged). Recorded; not repeated.

### 7.1 Fused decode backend (13:00-14:00Z): NOT served yet. Two blockers, offline numbers below

Adapter (`QWEN4_DECODE_BACKEND=fused`) is on the decoder serving API (93af6724991): `Qwen4Decoder(..., logits_variant=True)`;
`exec_b(logits=True)` for host-sampled steps; `write_positions` / `write_page_table` / write_tokens only on
`reload_inputs` (page table alone on `reload_page_table`; steady steps upload nothing but the PLE rows);
`remap_slots` + `load_prefill_slot` wired. The B=32 bucket is built only if `mask_layers` holds GdnAttnLayer and
QsaAttnLayer (checked at runtime); otherwise multi-user is refused (`--max-num-seqs` > 1 raises) and only B=1
exists. Since a11c33103b4 / 7eef54296ed both are masked, so buckets are (1, 32).

DRAM per chip with prefill weights + both decoders + state: 17.46 GiB weights, 21.58 GiB with 1024 KV blocks.
At 6176 blocks of 64 (`QWEN4_KV_TOKENS=393216`, 395264 tokens) 25.89 / 31.58 GiB, 5.7 GiB left for prefill
activations (a block is ≈880 KiB/chip over the 10 QSA layers). `QWEN4_KV_TOKENS=393216` is the setting to serve with.

**Blocker 1: the decode hangs within a few steps in the adapter's step pattern.** Each step runs exec_a, then
read_tokens on chip 0, then the PLE host upload, then exec_b. Signature in every triage (logs/vllm_fused_test.log.triage,
vllm_fused_test2, serve_qwen4_fused3): 128 RISCs at gdn_layer.cpp 1032 (955 in the older build), 64 each at 917 / 680, combine 498 / 517,
`q4::ar::hc_recv_packed` allreduce.hpp:144, one core at moe_layer.cpp 763-782. vllm_fused_late (decode trace captured after the prefill, so
no buffer was allocated after capture) hangs instead in qsa_layer.cpp 1632 / 1577 / 1436, hc_recv_packed qsa_layer.cpp 206,
combine 1228 / 1247 and moe_layer.cpp 782. So the hang is a cross-chip wait. It is not the allocation hazard, since the
capture-after-prefill probe hangs too. A host `synchronize_device` after every step (`QWEN4_FUSED_SYNC=1`, now the default)
let the offline test run 39 steps, but the served run with sync on still hung after 3 decode steps. time_decoder.py
runs the same traces fine without the read and upload in between. Owner: decoder (main agent).

**Blocker 2: the plugin's trace allocation tracker refuses the replay (`TT_METAL_TRACE_ALLOC_TRACKING=1`, on in
qwen4_serve.sh).** Buffers allocated after the decode capture are still alive when the trace replays. Run 1 had 265 of them. The adapter's own
snapshots (62, device clones) are now host copies (restore = upload + fill_cache, still KL 0 in
test_vllm_adapter). The 224 left (logs/serve_qwen4_fused2a.log) are all prefill **program-cache** buffers from
programs compiled after capture: SparseMatmul with nnz = 81..98 (routing-dependent, a new program per prompt),
Slice, Embeddings, Typecast, Tilize/Untilize at new padded shapes. MODEL_LIFECYCLE.md requires prefill warmup to cover every shape
before capture. That needs the prefill MoE shapes to stop depending on routing (owner: prefill), or proof that the
decode trace holds no transient buffer. The tracker stays on, and the run with it off was labelled diagnostic (it hung, blocker 1).

Offline adapter numbers (tests/test_vllm_fused.py, 1 user, 128-token prompt, warm, logs/vllm_fused_sync.log, sync on):
TTFT (prefill of 128) 515 ms; decode 11.51 ms/step over 39 steps = 86.9 tok/s. Decoder benchmark: 11.68 ms at 4K (11.82 in REPORT).
Host time per step: 0.02 ms input upload, 0.44 ms waiting on the exec_a token read, 0.28 ms PLE n-gram ids and gather, 0.08 ms PLE
upload, gap between calls 0.05 ms. The device idles during the PLE work, ≈0.4 ms per step. Host-sampled steps 0/39.
Steady steps upload no page table (pt_only 0, steady 38). A logits-variant step gave finite [1,1,V] logits whose argmax
equals the teacher-forced prefill argmax (271). Greedy decode vs teacher-forced prefill: first divergence at
token 5, at a reference top1-top2 logit margin of 0.37, so this check FAILs (bf16-level; aggregate KL is acc_decode's job).
Floors and tier (served-speed skill, provisional because offline):
- Active parameters are 3.30 B (2.30 B dense incl. LM head + 8/256 of 32.2 B routed). Ceiling step = 5.90 ms, decode
  ceiling 169.6 tok/s. TTFT ceiling (one read of 35.0 B params) = 62.5 ms.
- Decode is 86.9 tok/s = 51 % of the ceiling. TTFT is 515 ms = 8.2× its ceiling. Tier: **FUNCTIONAL**; COMPLETE misses
  only on TTFT (needs ≤ 125 ms).
- Share of floors: decode 4.09 / 11.51 = 0.36; TTFT floor (prefill 128 = 35.8 ms + one decode step 4.09 ms = 39.8 ms) / 515 = 0.077.
- Cold TTFT at 2048 / 8192 / 32768 was not measured: the served run died first. Floors are 40.4 / 148.6 / 592.3 ms.

#### 7.1.1 Shape-stable prefill (blocker 2, prefill side; 4652b30d1a4, prefill agent)
Every prefill program now depends only on the padded chunk length Tp and, for QSA attention, a context bucket.
Token count, slot, routing, page table and (block-aligned) start position are runtime data.
- **Tp buckets** (`Qwen4Prefill.BUCKETS`): 128, 256, 512, then multiples of 512 up to `max_chunk` (4096). This is the default now
  (`QWEN4_PF_BUCKET=1`). Pad rows repeat the last token and never reach a state.
- **Context buckets** (`CTX_BUCKETS`): powers of two from 128. They set the SDPA page-table width and the sparse-mask width
  for `p0 + Tp`. The SDPA chunk start is a device tensor (`chunk_start_idx_tensor`), so K work still scales with the real context.
- **MoE**: the expert-block count is rounded up on a ladder (8 steps per octave, at most 12.5% pad blocks). Pad blocks compute
  one expert on token 0 and are never read back.
- **State slot, conv tails, last-token row, compressed indexer keys**: `kernels/prefill_pagecopy.cpp` copies or gathers
  pages at a runtime offset, or by a page list, in place of `ttnn.slice` at T/slot/page-dependent bounds.
- **Scratch block**: the QSA chunk writes all Tp rows to the paged caches. Rows past the request's last allocated block go to
  `Qwen4State.scratch_block` (= num_blocks). The caches now hold num_blocks + 1 blocks, and no page table ever names the extra one.
- **Start alignment**: the fast path needs `p0 % 64 == 0`. vLLM prefix hits are block-aligned, and the adapter's `_run` splits at block
  boundaries. Any other start still works through the old path, which compiles per offset. That path prints
  `[prefill] WARNING ... old path` and counts in `P.stats["unaligned"]`; the adapter should report the count, which must be 0 in a served run.
  The scaffold decode backend's `prefill([tok], i, pos)` hits this path; the fused backend does not.
- **Adapter call**: in `warmup_model_prefill(enable_trace=False)`, before any decode capture, call
  `self.P.warmup_shapes(max_ctx=<max_model_len>, max_chunk=<largest chunk the adapter passes, <= P.max_chunk>)`. It uses
  slot 0 with every page on the scratch block, restores the page-table row, and leaves slot 0's GDN state as junk, so the next
  request in slot 0 starts at p0 = 0 (as after server start). The current lengths loop (`QWEN4_WARMUP_LENS`) is then redundant.
- Check: `tests/debug_prefill_cache.py --warmup --max-ctx N` runs warm-up, then prefill cases at new T, slot, routing and p0. It
  prints the call sites of any program compiled after warm-up (PASS = none). Warm-up time and program count: see below.

### 7.2 Served on the fused decoder (16:26Z, logs/serve_qwen4_fused5.log; adapter at 021913a9542, frozen root)

The **fused decode backend now serves**. The trace allocation tracker stays on. The run used async decode with no host sync per step (`QWEN4_FUSED_SYNC=0`, the default) and buckets
B=1 and B=32: `mask_layers` holds GdnAttnLayer, QsaAttnLayer and PleLayer, so multi-user is allowed. It ran **12,317 served decode steps** with
0 hangs and 0 tracker errors. Host-sampled steps: **0 / 12,317**. Unaligned prefill starts (`P.stats["unaligned"]`): **0**.
`deferred_tail_tokens` was 0: vLLM's chunks were block-aligned in this run.

What it took in the adapter (my files only):
- `warmup_model_prefill` calls `P.warmup_shapes(max_ctx=max_model_len, max_chunk=P.max_chunk)` before the decode capture.
  Then it runs every slot-state op once per slot (snapshot, restore, remap gather, decoder slot load): these compile per slot index.
- Snapshots are host copies.
- The decoder slot load after prefill is done in the adapter: the raw indexer page is read through the prefill page-copy program
  at a runtime page offset. Qwen4Decoder.load_prefill_slot uses ttnn.slice at the block id, which compiles one program per block
  after capture; the tracker refused the replay (serve_qwen4_fused4.log). **Owner of decoder.py: please switch it.**
- remap_slots is called once, not once per bucket. It permutes the shared Qwen4State.idx_rawbuf, so calling it per bucket permuted it twice.
- Non-final prefill chunks that end off a block boundary defer the tail to the next chunk, so every prefill starts aligned.
- The server runs from a frozen root at one fixed path (`FROZEN_STABLE=1 tools/frozen_root.sh`), so the kernel JIT cache stays warm.

**max-model-len 65536, KV pool 6176 blocks (395,264 tokens, `QWEN4_KV_TOKENS=393216`).** DRAM is 25.89 / 31.58 GiB per chip.
Prefill warm-up at max_ctx 65536 takes 44 s with a warm JIT cache (2987 programs) and 345 s cold; server start to healthy is 100 s.
I kept 65536 for three reasons: prefill was validated to 32K (pf_job20); a 64K prompt prefills in about 55 s; and the pool holds 6 users at
the full 64K, or 32 users at 12K. A higher limit adds one context bucket per doubling, about +15 % warm-up.

**128/128 point** (1 user, warm, random token-id prompts, no prefix hit; 3 runs): TTFT **0.702 s**, **13.57 ms/token**,
**73.7 tok/s/user**.
- Ceilings: active parameters 3.30 B, so the ceiling step is 5.90 ms and the decode ceiling 169.6 tok/s; the TTFT ceiling is 62.5 ms.
  Decode = 43 % of the ceiling; TTFT = 11.2× its ceiling.
- **Tier: none.** Decode passes FUNCTIONAL (≥ 10 %), but TTFT misses FUNCTIONAL's ≤ 10× (625 ms) by 77 ms.
  COMPLETE needs ≥ 84.8 tok/s and TTFT ≤ 125 ms.
- Share of floors: decode 4.09 / 13.57 = 0.30; TTFT 39.8 ms / 702 ms = 0.057.

**Cold TTFT** (1 user): 2048 → 1.61 s, 8192 → 5.69 s, 32768 → 24.6 s. Shares of their floors (40.4 / 148.6 / 592.3 ms): 0.025 / 0.026 / 0.024.

**Served vs the decoder benchmark (11.7 ms/step, B=1):** the served step is 13.57 ms, a 1.9 ms gap. In it:
- PLE n-gram ids + gather (0.38 ms) and PLE upload (0.13 ms) run while the device idles between exec_a and exec_b.
- A token-read round trip after exec_a.
- The plugin's per-step host work. This overlaps exec_b only partly.

The host was loaded (load average 17 from two 6-core reference jobs of another agent). Offline, the same adapter's PLE step took 5 ms under that load,
against 0.3 ms earlier. Steady steps upload only the PLE rows (steady 11,869, page-table-only 385, reload 63 of 12,317).

**Served checks** (tools/serving/qwen4_checks.py, qwen4_probe.py). All functional checks pass: greedy text, chat reasoning, tool call,
prefix cache (832 of 890 cached, same text), concurrent_4 == solo. The probe:
- Determinism, 10 concurrent staggered requests run twice (one generating 3000 tokens, one a 28K-token prompt continued as a
  session): **token ids differ between runs**, first difference at token 13-267.
- Batched == solo: **differs** at token 16-100.
- Session reuse == cold: 28,096 of 28,193 tokens reused (2.5 s vs 21.7 s); **differs at token 2**. Restore vs a cold prefill changes
  the padded shapes, so this is the known rounding case.
- Cause under test: B=1 and B=32 are different programs, and a request moves between them as others join and leave
  (see 7.2.1).

**Greedy vs teacher-forced (tests/test_vllm_fused.py, after the QSA fix f98b12d158a).**
- Teacher-forced decode logits vs prefill logits, 64 positions after a 128-token prompt: KL mean 0.208, p95 1.15, top-1 84.4 %.
  This is in line with acc_decode's first-64 hand-off KL (0.097) and long dec-vs-prefill (0.12-0.15). It is above my 0.10 bound, so the test reports FAIL.
- The greedy first divergence is at token 5 (reference p 0.176 vs 0.117 for the device token, rank 1): a near tie.
- The logits-variant step's argmax equals the teacher-forced prefill's.

#### 7.2.1 Determinism: not the bucket switch; points at per-slot state left from before the first requests
In a rerun with every step on the B=32 bucket (`QWEN4_FUSED_FORCE_B32=1`, logs/serve_qwen4_fused6_b32.log), run 1 vs run 2 and run 1 vs solo
still differ, **at the same token indices as with mixed buckets**: r0 at 16, r1 at 72, r2 at 93. So switching between
B=1 and B=32 is not the cause. Run 1 is the first traffic after start-up, and the same per-request indices show up whether it is compared
with run 2 or with solo. This suggests run 1 decodes from per-slot decode state that its prefill did not reset.
- On slot 0, that state is warm-up junk: warmup_shapes leaves junk there, and so do my slot-state warm-up ops and the decode capture,
  which runs with every slot active.
- On other slots, it is a previous request's state.

Prefill rewrites gdn_rec, gdn_conv, ple_conv and the K/V and indexer pages; the adapter's slot load zeroes and refills idx_rawbuf. To check:
- whether any decoder-only per-slot tensor (QSA or other) survives a new request's prefill;
- whether run 2 == solo. The probe now prints `run2_vs_solo`; that comparison was not in these runs.

Owner: decoder / adapter jointly. Next run: probe with `run2_vs_solo`, and a run with a reset of the decoder-only per-slot state in
`after_prefill`, once that state's list is known.

#### 7.2.2 Classified (17:10Z): no state leak. Batch-composition numerics in the MoE, then divergence at near-ties
This supersedes the hypothesis in 7.2.1.

**Bit-exactness under slot reuse** (`tests/test_slot_leak.py`, logs/slot_leak1.log, adapter + fused decoder, untraced, 48
host-sampled steps after each prefill, identical prefill shapes). Rows are logit steps that are bit-identical, out of 49:

| comparison | bit-identical | greedy tokens agree |
|---|---|---|
| B=1 slot 0: X first after warm-up (a) vs X after Y used the slot (c) | 49/49 | 49/49 |
| B=1 slot 0: c vs d (repeat) | 49/49 | 49/49 |
| B=32 slot 5: X first (e) vs X after Y (g) | 49/49 | 49/49 |
| B=32 slot 5: e alone vs h, with Z decoding in slot 2 | 1/49 (max\|d\| 0.86 at step 1, 22.2 later) | 11/49 |
| B=1 slot 0 (c) vs B=32 slot 5 (e): different programs | 1/49 (max\|d\| 2.0 at step 1) | 11/49 |

- Warm-up junk and a previous request's state do not reach a new request; prefill plus `after_prefill` reset every per-slot tensor.
- The test's FAIL is the `e~h` pass condition, which I had set to bit-identical: **a row's result depends on which other rows are in the batch.**
- Top-1 minus top-2 logit margin at the first token divergence:
  - e vs h: 0.073 and 0.199;
  - c vs e: 0.227 and 0.073.
  - All are near-ties, below 0.5.

**Where the batch dependence enters** (`tests/test_batch_dep.py`, logs/batch_dep2.log): one B=32 step, run program by program, comparing slot 5's rows of both hyper buffers.
- Alone, repeated (A vs A2): identical after every one of the 81 programs compared (program 0 excluded), and the MoE expert ids are identical.
- With slot 2 active (B vs A):
  - identical through `L8.attn`;
  - first difference after **`L8.moe`, 1.5e-8** (fp32 last-bit size);
  - flat until L17, then grows: L17.moe 1.6e-4, L23.moe 0.017, L27.moe 0.065, L35 0.15;
  - slot 5's **top-8 expert ids flip in 13 of 40 MoE layers** (23, 26, 27, 29–36, 38, 39).
- So the fused MoE's output for one row depends on what the other active rows route to. The cause is probably accumulation or reduction order when rows share an expert. The attention, GDN and PLE programs are batch-invariant here.
- Owner: the MoE layer (main agent). Batch invariance is not required for correctness; it costs reproducibility.

**Served differences explained:**
- Run-to-run and batched-vs-solo differences come from batch composition per step (arrival timing), plus prefill chunking, which the plugin sets by timing. Both move the numerics at the last bit; the drift grows through the MoE layers and flips a token at the next near-tie.
- This is consistent with the first differences at varied indices (16–267) and with FORCE_B32 not changing them.
- Session warm vs cold is the same effect. The warm run starts from the restored snapshot, prefilled with a different chunking.
- I did not log the served first-divergence margins: logprobs would put the steps on the host sampler, a different path. The offline margins above are all below 0.5.
- **Class: numerics, not a defect.** To make served output reproducible, the MoE would need batch-invariant accumulation.

### 7.3 TTFT at 128/128: the adapter path is ~20 ms; served TTFT 0.271 s on a quiet host (FUNCTIONAL), 17:30-18:25Z
**Split of one 128-token request** (logs/ttft_split2.log, `QWEN4_LOG_PREFILL=1`). The adapter logs wall-clock stamps that pair with the client's send time.

| piece | time |
|---|---|
| client send to `prefill_forward` entry (HTTP, tokenize, scheduler) | 2.7 ms |
| `P.prefill` (inside prefill_forward) | 285–660 ms, typically ~500 |
| `save_snapshot` at e=128 (host copy of the slot's GDN/PLE state) | 15 ms |
| `after_prefill` (idx_rawbuf reload; 0 rows to copy at e=128) | 0.6 ms |
| `prefill_forward` exit to first token at the client (host sampling of the first token, plugin, detokenize, stream) | 1.6 ms |

- **Adapter and plugin overhead total ~20 ms.** The snapshot is the only part worth cutting: `QWEN4_SNAPSHOT_MIN` (default 1024) takes no snapshot, and no row split, below 1024 tokens.
- Sampling the first token on device would save ~1 ms: not worth it.
- **TTFT ≈ P.prefill, and the served P.prefill is 1.8–2.4× the offline one.**

Measurements:
- logs/ttft_split1.log, two servers on the same code:
  - mean TTFT 0.765 s (0.796 / 0.795 / 0.702);
  - mean TTFT 0.295 s.
- logs/ttft_split2.log:
  - `SNAPSHOT_MIN=0`: 0.50 / 0.51 / 0.50 s;
  - `SNAPSHOT_MIN=1024`: 0.68 / 0.58 / 0.29 s.
- Offline through the same adapter path (tests/test_ttft_offline.py, logs/ttft_offline1.log, decode trace captured): 128-token `prefill_forward` takes **0.264–0.289 s** quiet.
  - With a polling thread that sleeps 0.5 ms per loop: 0.271–0.275 s.
  - **With one GIL-busy Python thread: 77–79 s**, 285× slower.
- So the prefill dispatch is GIL-bound: it gives up and retakes the GIL per op, and waits up to the 5 ms switch interval whenever another thread runs Python.
- **Served check of the GIL hypothesis** (logs/served3.log, 18:21–18:24Z, decoder pinned at 9ed65ee9e1a with the adapter from HEAD).
  - `QWEN4_PREFILL_PROFILE=1` samples the engine-core threads every 2 ms during each prefill_forward. In all 118–224 samples per prefill, the three other threads were blocked: `signal-callback` (wait), `process_output_sockets` (wait) and `process_input_sockets` (zmq poll). **No thread in vLLM or the plugin competes for the GIL.**
  - With the host quiet:

| server | TTFT 128/128 (3 runs) | mean | decode |
|---|---|---|---|
| `QWEN4_SWITCH_INTERVAL=2e-5` | 0.286 / 0.274 / 0.273 s | 0.278 s | 11.89 ms/token, 84.1 tok/s |
| default switch interval | 0.277 / 0.269 / 0.266 s | **0.271 s** | 11.97 ms/token, 83.5 tok/s |

  - So the switch interval does nothing here (knob left in, off by default).
  - The earlier 0.5–0.8 s TTFTs (0.702 s in 7.2) came from **host CPU load by other jobs**: a 9-core reference process on the 16-core host, plus kernel JIT compiles. The GIL-bound prefill dispatch amplifies that load.
- **Before and after:**
  - before: 0.702 s (7.2) and 0.50–0.80 s (ttft_split1/2), all under host load;
  - after: **0.271 s on a quiet host = FUNCTIONAL** (≤ 0.625 s; COMPLETE needs ≤ 0.125 s);
  - the cut that came with it: no snapshot below 1024 tokens, −15 ms.
- Decode in the same runs: 83.5–84.1 tok/s per user, just under COMPLETE's 84.8.
- Tier at 128/128: **FUNCTIONAL** (TTFT 0.271 s = 4.3× its ceiling; decode 49% of its ceiling).
- **TTFT must be measured on a quiet host** (no CPU reference jobs running; the coordinator keeps them off during speed points). Record the load average next to any TTFT number. The prefill agent owns the 0.27 s itself; floor at 128 tokens = 39.8 ms.
- Not observed offline: `tests/test_ttft_offline.py` with a busy thread and a short switch interval. The job (logs/ttft_offline2.log) hung in decode warm-up on a snapshot with the newer decoder kernels (48619d0c380 era), and devjob reset the card. Owner: the main agent, if it reproduces.

### 7.4 Served evals on the fused decoder (decoder pinned at 9ed65ee9e1a, adapter at 91ff90417ea)
**gpqa10_fused2** (evals/runs/gpqa10_fused2, logs/served3.log, 18:23:41–18:32:55Z). Card setup:
- thinking with reasoning_effort high and preserve_thinking, sent as `chat_template_kwargs`. The server's prompt length equals the reference encoder's with these kwargs (291 and 194 tokens checked);
- T 1.0, top_p 0.95, top_k 20, min_p 0, presence 0. The server log's SamplingParams show exactly these;
- concurrency 10, 1 attempt.

**Score: 10/10 = 100% (95% Wilson 72.2–100%).**

| item | value |
|---|---|
| eval wall time | 553 s |
| finish reasons | all `stop`, 0 unparsable |
| completion tokens | 54,310: median 2,358, p90 and max 25,088 |
| served aggregate rate | 98.2 tok/s (54,310 / 553 s) |
| preemptions | 0 |
| cached prompt tokens | 0 of 4,887. Prompts are unique past the first 64-token block; with 64-token blocks, the shared system and instruction prefix is shorter than one block |
| session device time | 11.9 min (18:21:18–18:33:09Z, including a 1-min TTFT server) |

- **Reasoning budget:** the card's 262,144-token budget is capped by max-model-len 65536. The runner's clamp (835d23ea6bf; prompt length via `/tokenize`, which exists on this server) set max_tokens to 65,244–65,358 on all 10 requests.
- **Answers at the cap: 0.** The longest reply was 25,088 tokens (recZt4x514UQNnsgy). GPQA traces here stay far below ~60K, so max-model-len 65536 is not limiting gpqa10.
- **Scan:** one `loop` flag (recZWeueB7lSPR6wN). A false positive: the reasoning quotes the answer option lines (one line 18 times in 29K characters while it compares options). The content is clean and correct.
- The first attempt, gpqa10_fused1, is an infrastructure failure, not a score: all 10 requests got HTTP 400 (max_tokens 262144 > max_model_len) before the clamp fix. Kept as evals/runs/x_gpqa10_fused1_infra400.

### 7.5 Tokenization parity: the server renders text and then tokenizes, not the reference encoding (19:05Z)
`tools/serving/tok_parity.py` compares, per case:
- the reference encoding: `encoding_qwen4` via the remote `Qwen4Tokenizer`, `apply_chat_template(tokenize=True)`, reasoning_effort high, preserve_thinking;
- the Jinja compat template;
- the server: `/tokenize`, plus the chat-completions prompt ids from `return_token_ids`.

Results (logs/served4a.log; served3.log for the first version):

| case | reference | Jinja | server, /tokenize and chat path (identical) |
|---|---|---|---|
| plain chat with thinking | 38 | = | = |
| system + multi-turn with history thinking | 72 | = | = (72) once the history thinking is sent as `reasoning` |
| multi-turn tool call (bash), tool result `"42\n"` | 245 | template error (arguments as a JSON string) | 244: tool content plus the template's `\n` merge into one `\n\n` id at the boundary |
| user text containing `<\|im_end\|> <\|im_start\|> <think> </think> <tool_call> <\|endoftext\|>` | 60 (markers as plain text) | 46 | **46: the markers become real control tokens** |

**Cause.** vLLM 0.32's online chat path (`renderers/online_renderer.py` ~l.777) calls the template with `tokenize = is_mistral_tokenizer(...) or model_config.enable_prompt_embeds`.
- For Qwen4 that is False. `Qwen4Tokenizer.apply_chat_template(tokenize=False)` returns the joined text ("not the expected way to use this tokenizer"), and the engine then encodes that text with special tokens allowed.
- The `--chat-template` Jinja file is ignored by the remote tokenizer ("Ignoring unsupported apply_chat_template arguments: chat_template"). So the server already renders with encoding_qwen4, but in its text mode.
- Checked without a device (`VLLM_PLUGINS=none`, ttnn not imported): vLLM's own `get_tokenizer` + thread pool + `resolve_chat_template_kwargs`, called with `tokenize=True`, gives the reference 60 ids.

**History field.** vLLM reads an assistant message's thinking only from `reasoning`, never from `reasoning_content` (renderers/chat_utils.py); `reasoning_content` is dropped silently. The evals' DeepSWE runner sends back vLLM's own response messages, which carry `reasoning`, so preserve_thinking works there.

**Effect on the evals:**
- GPQA (single user turn, no markers): identical ids.
- DeepSWE: every tool result that ends in a newline is tokenized differently at its end, and file contents with control-token strings become control tokens.

**Fix being tested:** `--enable-prompt-embeds` makes vLLM call the template with `tokenize=True` (the reference encoder). The TT platform still rejects actual prompt_embeds inputs (platform.py:2950).
- **Verified** (logs/served5.log, 19:32–19:33Z): all four cases equal the reference on both /tokenize and the chat path (38 / 72 / 245 / 60; 0 mismatches). TTFT at 128/128 is unchanged (0.278 / 0.272 / 0.269 s); cold TTFT at 2048 is 1.42 s.
- **Now the default in qwen4_serve.sh** (c60b2ad6a39). deepswe-short and the API tests run with it. gpqa10_fused2 ran without it; its prompts are unaffected (single user turn, no markers; prompt lengths checked equal).

**Card kwargs check:** the eval requests send `chat_template_kwargs {reasoning_effort: "high", preserve_thinking: true}` (evals/common.py `CARD_CHAT_TEMPLATE_KWARGS`). The server's prompt for gpqa10 requests equals the reference's with those kwargs (291 and 194 tokens).

### 7.6 API parameter tests (tt-inference-server 024254b, llm_module/test_vllm_chat_completions.py), 19:37–19:52Z
Setup:
- the suite's own venv, `--chat-template-kwargs '{"enable_thinking": false}'`;
- server with `--enable-prompt-embeds`, decoder pinned at 9ed65ee9e1a with the adapter from 91ff90417ea (the "stable" frozen root);
- logs/served6.log, per-test report in logs/api_params1/parameter_report_vllm_chat_completions.json;
- session device time 16.3 min (19:36:06–19:52:26Z; the suite itself took 911 s).

**21 of 22 pass:** n (2), max_tokens (2), stop (2), seed_reproducibility, verbatim echo, logprobs, determinism at temperature 0 / top_k 1 / top_p 0.01 (3), and the three penalties (9).

**1 fail: `test_non_uniform_seeding`.** 32 concurrent requests with seeds 1,0,2,0,...: the 16 seed=0 requests (T 0.9, 50 tokens) gave 2 distinct outputs instead of 1. They diverge at the first list item's description: "a bright blue sky hue" vs "a bright blue sky color".
- **Class: the test asks more than the API promises.** It requires same-seed requests to agree across different batch compositions.
- The lone-request seed test (`test_seed_reproducibility`, the same seed twice) passes, and so do the three temperature-0 repeatability tests.
- The cause is the known batch-composition dependence of the fused MoE (7.2.2): rows differ at 1e-8 after L8.moe depending on their batch neighbours, and a sampled near-tie flips.
- The direct probe that the seed parameter works is the passing test_seed_reproducibility.
- Not a defect of the seed handling. It would pass with a batch-invariant MoE accumulation (owner: the MoE layer).
- To be copied to REPORT.md by its owner.

### 7.7 Served root for SWE evals: needs the prefill fix d7f8ddb0e24; HEAD validation (19:54–20:07Z)
SWE prompts exceed 2048 tokens. Without d7f8ddb0e24 (`seq_shard_axes=[0]` in indexer_score_dsa), prefill is non-causal on chip 1's sparse heads. Everything so far (gpqa10_fused2, the API tests) ran on decoder 9ed65ee9e1a; GPQA prompts are 177–291 tokens, below the 2048 threshold.

**Each eval and the commit it ran on:**
- gpqa10_fused2: 9ed65ee9e1a decoder, adapter 91ff90417ea (stable root).
- API tests: same, plus `--enable-prompt-embeds`.
- deepswe-short: not run yet; waiting for a root with the prefill fix and a clean prefill.

**HEAD afd80585975, frozen as a whole (no file mixing), logs/val7.log:**
- Decoder defaults: `QSA_LDMSEL` 0 (since 90ea70a954f), `QSA_RES_AT` 0, `link_resident` not called.
- time_decoder, no hang and no NaN/Inf in the final hyper state:
  - B=1: traced 11.95 ms, HOST=300 loop 12.29 ms/step;
  - B=32: traced 41.81 ms, HOST=300 loop 37.36 ms/step.
- **Served: fails on the first request.** The decode replay after a 128-token prefill raises "Found 2 device buffer(s) still alive before trace replay" (`ttnn.allocate_tensor_on_device`).
- Stacks (logs/val8.log, `TT_METAL_TRACE_ALLOC_TRACEBACKS=1`): both from `prefill.py:449 write_slot_rows`, the per-request slot mask (`ttnn.eq`) kept in `_req_masks`. One comes from GDN, one from PLE. New with 6eeea0571cd (the prefill state-row mask).
- Sent to the prefill agent, who owns the fix.
- d7f8ddb0e24 itself is no fallback: its `QSA_LDMSEL` default is 1, the r64/r65 hang setting.
- **Fixed by the prefill agent:** de07a3e4d38 (frees `_req_masks` at the end of `prefill()`) and a0d2b53c443 (cached constants kept only for fresh chunks).
- **HEAD 2bb5d16cddd validated, frozen as a whole** (logs/val9.log, 20:10–20:19Z, tracker on). It includes d7f8ddb0e24, a0d2b53c443 and 34ab8826a8d (the decoder links the resident HC blob).
  - time_decoder, no hang and no NaN:
    - B=1: traced 11.66 ms, HOST=300 loop 11.95 ms/step;
    - B=32: traced 40.83 ms, HOST=300 loop 37.45 ms/step.
  - Served:
    - 128/128 TTFT 0.1729 / 0.1718 / 0.1719 s and 11.77 ms/token = **85.0 tok/s per user**: decode at COMPLETE (≥ 84.8), TTFT FUNCTIONAL (≤ 0.625; COMPLETE ≤ 0.125);
    - cold TTFT: 2048 → 0.863 s, 8192 → 3.26 s;
    - tokenization parity 0 mismatches; the tracker raised nothing.
  - Host load was not recorded for this run; the coordinator keeps the CPU reference jobs off during speed points.
  - **deepswe-short runs on this root** (logs/served_ds1.log).

### 7.8 deepswe-short on HEAD 2bb5d16cddd (20:23–21:24Z, logs/served_ds1.log, evals/runs/deepswe_short_fused1)
Setup: card sampling, thinking (reasoning_effort high, preserve_thinking), mode tools (qwen3_coder parser), concurrency 2, max-model-len 65536, `--enable-prompt-embeds` (reference ids). Session device time 62.5 min (20:22:11–21:24:42Z).

**Score: 0/2 (95% Wilson 0–65.8%). Both are failures from hitting the context limit, not judged solutions:**

| task | calls | wall | exit | last call |
|---|---|---|---|---|
| kombu-single-active-consumer-priority (python) | 53 | 3674 s | RepeatedFormatError | prompt 65,054 + completion 481 = 65,535 |
| anko-default-function-arguments (go) | 23 | 3695 s | RepeatedFormatError | prompt 63,448 + completion 2,087 = 65,535 (`cut_at_cap`) |

- **Mechanism (kombu):** with ~1–2K tokens of context left, the model starts a long tool call, writing a test file, and is cut at max-model-len.
  - vLLM's tool parser then returns the call with empty arguments `{}` and finish_reason `tool_calls`, not `length`.
  - The harness sees an empty command (a format error) and resends with a 123-token error message, which shrinks the room further. Five in a row end the task.
  - So the harness labels it `RepeatedFormatError` where `ContextExceeded` is meant. The runner could treat `completion_tokens == max_model_len − prompt` as context exhaustion (evals owner).
- **Neither task was near done:** kombu was still adding tests and anko was still editing. Both used ~61 min of the 90-min task budget. **The card's 262K-token context is what these tasks need. 65536 caps SWE here, unlike GPQA (7.4: longest reply 25K).**
- **Served-speed accounting:**
  - prompt tokens 3,056,262, of which 2,924,864 came from the prefix cache (**95.7%**);
  - 0 preemptions;
  - generation 102,824 tokens in 3,695 s = 27.8 tok/s aggregate at concurrency 2. (Corrected in 7.9: tool time was under 2%; decode at the B=32 bucket and prefill recomputed from 0 took the time.)
- **Scan:** two `audit_command` flags in kombu, both benign. One is `git stash` / `stash pop` of the agent's own working tree around a check; the other is `pip install flake8`, which has no network (`--network none`). There is no fetch of a fix and no read of /tests or /solution.
- **Long agentic trajectory:** kombu's traj.json (50 messages, 38K tokens at the 20:45Z copy) went to the accuracy agent, whose reference encoding matched the served prompt_tokens on 4 calls.
- **For a decision:** to rerun with max-model-len 131072 or 262144. That trades KV-pool concurrency: `QWEN4_KV_TOKENS` 393216 holds 3 users at 131K or 1 at 262K. deepswe113 at concurrency 8 would need far more KV than this card has at full context.

### 7.9 deepswe-short's 3695 s, prefix-reuse fix, max-model-len (21:28–22:00Z)
**Where the 3695 s went.** Sources: adapter stats at shutdown in logs/served_ds1.log, and replies.jsonl / results.jsonl.
- **Decode, about 2380 s (64%).** 54,275 fused steps at 43.8 ms host-blocked per step (`call`).
  - With 2 users the decoder runs the B=32 trace (~41 ms per step), giving 1.89 tokens per step, about 22.8 tok/s per user.
  - The fix in progress is in MoE: honour the `active` mask so inactive rows stop pulling junk experts.
  - The adapter already writes the positions with pos = -1 for empty rows on every batch change (`reload_inputs` -> `write_positions`).
- **Prefill, 1231 s (33%).** 2,352,966 tokens were prefilled, although only ~131K of the 3.06M prompt tokens were uncached.
  - 62 of 79 prefill rows recomputed from position 0 (`recompute 62, block_mismatch 62, restores 11`).
  - vLLM reported 95.7% cached; about 94% of the prefill time was redundant.
- **Tool and harness, ~61 s (<2%):** agent_seconds minus the sum of LLM call seconds (kombu 50 s, anko 11 s). The verifiers took 30 s and 4 s.
- **Host gap, ~85 s (2%):** wall minus device busy.

**Cause of the recompute** (logs/served_reuse1.log, `QWEN4_SNAP_DEBUG=1`, root 987d8a8e1c0):
- Two sessions computed the same prefix concurrently (deepswe: the shared system + tools prompt of the two tasks' first calls).
- On the next turn vLLM's page table mixes blocks of both runs: one run's blocks for the leading hashes, the other's after. An example: `req blocks [1..6]..[67,68,69]` against a snapshot saved with `[36..41]..[67,68,69]`.
- The snapshot key (tokens + exact block ids) then matches no snapshot, and the row recomputes from 0.

**Fix** (5ff4bdd4cfe, `QWEN4_SNAP_XBLOCK=1` default): when no snapshot matches the blocks exactly, restore the newest snapshot of the same token prefix.
- The key is a blake2b hash of exactly `tokens[:s]` plus `s`, so the restored state covers exactly the tokens up to the restore point.
- The GDN / conv / PLE state is a function of the tokens only. The mixed blocks differ from the state's own run only at bf16 rounding of other padded shapes (failure 1 above).

**Checks** (logs/served_reuse2.log, root 5ff4bdd4cfe, 21:46–21:50Z):
- **Replay of the kombu and anko trajectories:** the first 14 calls each, concurrently. Cached 301,440 of 370,841 prompt tokens (81.3%).
  - Adapter: `restores 33, restores_xblock 2, recompute 0, continuations 8`.
  - Both xblock restores sat at the shared-prefix point: 2176 in the synthetic sessions, 1216 at anko call 2.
  - In deepswe1 the same anko calls had all recomputed from 0.
- **Resume vs cold:** the last replayed prompt, greedy, 48 tokens, the cold copy with a fresh `cache_salt`.
  - kombu: cached 19,008 vs 0, 1.9 s vs 9.8 s; tokens identical 48/48; max |dlogprob| 0.22.
  - anko: cached 49,088 vs 0, 2.0 s vs 26.7 s; tokens first differ at index 1 (dlogprob 0.09).
  - Not bit-identical: the cold prefill runs other chunk shapes than the turn-by-turn history. Same class as failure 1.
- **Offline tests/test_vllm_adapter.py, new check 3d** (mixed page table -> restore_xblock):
  - KL 0.00000 at the default `QWEN4_SNAPSHOT_MIN=1024`.
  - With `QWEN4_SNAPSHOT_MIN=0` (logs/adtest_min0.log), 3d restores the chunked run's snapshot and gives the same top-1 1242 vs 248044 that check 3b gave at 14:33, before this change (KL 7.35; the known hard prompt of failure 1).
  - The strict-KL FAILs in the default run ("chunked A" 0.051, "control" 0.065, "remapped row 1" 0.032) come from QWEN4_SNAPSHOT_MIN=1024. It stops splitting the test's ~300-token prompts, so the one-shot references run other shapes. All three pass with MIN=0.
  - The test's thresholds assume split rows; they are not an adapter regression.
  - **What "top-1 1242 vs 248044" means:** after the restore, the next-token argmax is token 1242 (`"rc"`), where the one-shot gives 248044 (`<|endoftext|>`).
    - Prompt A2 is an artificial splice (A[:256] + base[1000:1050]), and its last position is a near-tie with EOS. On a prompt of this kind, failure 1 measured the fp32 reference itself moving EOS p from 0.372 to 0.194 under 1e-3 noise.
    - The same 3b failure (KL 7.35, the same 1242) is in logs/serve_qwen4_fused2.log at 14:33, which predates XBLOCK and SNAPSHOT_MIN.
    - Restores on real traffic agree with cold prefill: the resume-vs-cold check above, and session reuse in 7.2.
    - Status: a known limit (split-shape sensitivity on a near-tie prompt), not a cache defect.

**max-model-len 262144 does not build** (logs/served_long1.log, root 2bb5d16cddd).
- Error: `qsa_layer: CBs end at 0x1be7c0 (base 0x2d7c0 + 1604.0 KB) past the lowest L1 buffer at 0x17bd80`.
- The QSA attention cores' DM scratch scales with the page-table width MB: `keys` and `cand` are keys_tiles x 4 KB each, `pt` is MB x 4 B. At B=32, G=1, so one core holds a user's whole key list.
- 131072 (MB 2048) is ~2.6 KB over as well. The fix (keys / cand out of L1, or streamed) is with the QSA owner.
- The interim is 122880 (MB 1920). The decoder builds at that width (logs/served_long2.log). Prefill warm-up then fails because `_warm_qsa` warms context bucket 131072 at p0 = 131072 - Tp, past the 1920-block page-table row (`_pages`: broadcast (0,) into (2,)). The fix is with the prefill owner.
- Other length-dependent pieces, as read:
  - The plugin's KV pool is independent of max-model-len: 393216 + 64 x 32 = 395,264 tokens, 6176 blocks.
  - CTX_BUCKETS reach 2^20.
  - The prefill rope is computed on the host per position.
- Warm-up: warmup_shapes at ctx 65536 takes 20.3 s with a warm JIT and 415 s cold (2037 programs). Above 65536 it adds 2 QSA context buckets per Tp at 122880 / 262144.

### 7.10 max-model-len 122880 served; decode buckets (21:57Z–23:05Z)
Interim length: 122880. 262144 needs the QSA key buffers out of L1 (7.9); 131072 is 2.6 KB over. The served root is **8aff7cec027**. It has the prefill warm-up page row (ca1b49bf2ca), the sliced sparse mask (8c6aa00cc90), the MoE active mask (51d63e626e0) and the GDN inactive skip.

**Decode buckets** (`QWEN4_DECODE_BUCKETS`; adapter 19f6f499195 / 8aff7cec027):
- A step runs the smallest bucket >= its batch.
- The plugin pads decode to the smallest declared bucket >= num_reqs, and `_decode_state_slot_remap` puts a batch's requests in rows and slots 0..n-1, so every bucket >= n covers them.
- A bucket change without `reload_inputs` raises. Steps per bucket are in the adapter stats.

time_decoder HOST=300 (val11 root 19f6f499195; val12 root bdd88953531, same decoder code) is clean at every bucket, no NaN. Traced / HOST ms per step at full occupancy, CTX 4096:

| B | traced (ms) | HOST (ms/step) |
|---|---|---|
| 1 | 11.70 | 12.06 |
| 2 | 12.99 | 13.36 |
| 4 | 15.63 | 15.48 |
| 8 | 19.94 | 19.16 |
| 16 | 28.88 | 26.12 |
| 32 | 43.29 | 37.96 |

**L1 limit on the number of buckets:**
- Each decoder instance after the first takes 0x3200 (12.8 KB) of L1: the per-layer global semaphores and receive slots. The lowest L1 buffer goes 0x17ef80, 0x17bd80, ...
- Prefill warm-up then leaves another ~12 KB of persistent L1. The prefill agent is moving its persistent L1 to construction time, so check_l1 sees it.
- The B=32 QSA CBs grow with the page-table width: they end at 0x177fc0 at MB 1920. For B <= 8 they end at 0x16ef80, and the GDN CBs at 0x1727c0.
- The failures, in order:
  - The 5th instance overlaps the GDN CBs by 64 B (val11, val12).
  - At 122880, 4 instances (1,2,8,32) fail check_l1 at build (val12b).
  - At 122880, 3 instances (1,2,32) build, but the first decode run then fails: `Statically allocated circular buffers ... clash with L1 buffers ... L1 buffer allocated at 1530624 and static circular buffer region ends at 1540032` (val12c, after prefill warm-up).
- Result:
  - Default 1,2,8,32, which is good for 65536.
  - At 122880 without QSA_STREAM: `QWEN4_DECODE_BUCKETS=1,32`, with about 3 KB margin.
  - With QSA_STREAM the B=32 QSA CBs end at 0x16ef80 at any length, so 1,2,8,32 fit. That is the plan for the 262144 server.

**val12d** (root 8aff7cec027, max-model-len 122880, buckets 1,32, pool 395,264 tokens; 23:02–23:05Z, logs/val12d.log): PASS. The tracker was clean (0 "still alive").
- **Memory and warm-up:** DRAM/chip 25.75 / 31.58 GiB with 3 decoders (val12c); 2 decoders is lower. Prefill warm-up at ctx 122880: 2272 programs, 435.9 s cold (val12c), 23.2 s warm.
- **128/128:** TTFT 0.175 / 0.169 / 0.171 s; 11.84 / 11.82 / 11.84 ms per token = 84.5 tok/s. Cold TTFT 2048: 0.84 s; 8192: 3.41 s. Host load 3.0.
- **Tokenization parity:** 0 server mismatches.
- **Churn check, 2 -> 5 -> 1 users** (buckets 32 -> 32 -> 1 here):
  - All 5 texts are coherent (read).
  - 1/5 is identical to solo; the others diverge at tokens 27–63. That is the batch-composition numerics class (7.2.2).
  - Steps per bucket: {1: 2342, 32: 378}.
- **Long-context check:**

| Run | Prompt (tokens) | Cached | TTFT | Decode | Result |
|---|---|---|---|---|---|
| ~100K fresh | 99,758 | 0 | 67.3 s | 29.9 tok/s | answer "MARIGOLD-417", correct |
| Resume, new question | 99,751 | 99,712 | 0.55 s | 30.1 tok/s | 200 forced decode steps at positions 99.7K-99.9K |
| ~118K fresh | 117,763 | 99,712 | 18.5 s | 30.3 tok/s | "MARIGOLD-417", correct |

  - The resume answer is a coherent per-document topic list that names the right files.
  - The ~118K request was a cached prefix plus 18K new tokens: the prefill resumed at 99,712 and ran into context bucket 131072.
  - All logprobs were finite.

### 7.11 deepswe-short at 122880: device hang in QSA B=1 decode (23:09–23:40Z, logs/served_ds2.log): no score
Setup: root 8aff7cec027, `QWEN4_DECODE_BUCKETS=1,32`, concurrency 2. Run dir: evals/runs/deepswe_short_fused2_122880 (partial).

**Before the hang:**
- kombu reached 21 calls and 42.8K tokens; anko reached 13 calls and 41.7K.
- Adapter: restores 32 (restores_xblock 28), recompute 0, prefill 81K tokens in 55 s. In 7.8 it was 2.35M tokens in 1231 s.

**The hang:**
- Trigger: a mid-flight 32 -> 1 bucket switch. This corrects a first reading that blamed anko call 14's prefill.
  - At 23:19:07Z two requests decode on B=32: anko call 13 and kombu call 22, at about 43K.
  - The last adapter stats line is at 23:19:13.5Z, at step 22800 with buckets {1: 488, 32: 22312}.
  - At 23:19:14Z anko call 13 ends. kombu continues alone on B=1 after the slot remap plus reload and write_positions.
  - The next stats line (due 200 steps later) never prints.
  - anko call 14 (re-sent after the max_tokens clamp: 79,968, so 42,912 prompt tokens) was added at 23:19:14Z but never prefilled.
- Host (py-spy, /tmp/claude-1000/s/356090432678/scratchpad/ds2_enginecore_stack.txt): EngineCore waits in `Qwen4Decoder.read_tokens` for the device sampler.
- Device (logs/served_ds2.log.triage, taken by the devjob watchdog while hung): op 155289 (trace id 1, B=1) is RUNNING on both chips; all stuck workers are in `qsa_layer`.
  - ncrisc: `flag_wait` (qsa_layer.cpp:499) / `q4::wait_sem` (common.hpp:111), via att_ncrisc:1079.
  - brisc / trisc: cb_wait_front in att_brisc:1679, att_trisc:2269 and mm_cols.
- Job: rc=125, card reset. Device time 30.5 min, about 20 of it hung. Handed to the QSA owner.
- **Root cause** (QSA owner, fixed in 9c99f39b9ac): a position-dependent deadlock in QSA's select path, not the bucket switch.
  - At B=1 (G = 43) each core chose gather-select or radix from its own page count.
  - Between 44032 and 46783 tokens (pages 689–731), cores owning 17 pages (272 keys) took the radix and the rest took the gather. Each side then waited for the other.
  - kombu crossed 44032 on B=32, which is unaffected; its first B=1 step after the switch was inside the window.
  - B=2 has the same window at 21504–22847. B >= 3 cannot hit it.
  - Fix: every core decides from the group's largest page count. Outside the window it is bit-identical to before.
  - No QSA program keeps per-user state across steps beyond qsa_pos, the page table, the caches and idx_rawbuf, so bucket switches are safe.
  - Verification: logs/qsa/r84.log. The served root for the rerun must be at or after 9c99f39b9ac.

### 7.12 Served root for the deepswe-short rerun: 867fed8083b (frozen 00:07Z)
- Contains the QSA hang fix 9c99f39b9ac (r84b: B=1 44032..46900 and B=2 21504..22900 pass; 3500 steps from 43900 without a hang; 8aff7cec027 reproduces the hang at 44100), KVSTATE for B >= 2 (d0ce231c94a, verified), HUBZLATE (verified in r84b), MOE_TK_MERGE (verified job23), GDN inactive skip + HC memo (verified job18).
- Env: `QWEN4_PF_GDNPRO=1 QWEN4_PF_ARSEM=1` (both verified before the job started: pf_job82 bit-identical + trace test, pf_job84 0 compiles / unchanged L1 after warm-up at max_ctx 122880), `QSA_STREAM=0` (= auto at 122880), and the new default-off flags pinned `MOE_XM_DIRECT=0 MOE_H_DIRECT=0 GDN_XF_DIRECT=0 GDN_H_DIRECT=0 GDN_WO_LATE=0`. Server: max-model-len 122880, `QWEN4_DECODE_BUCKETS=1,32`, KV pool 395,264 tokens.
- Session (logs/served_ds3.log): time_decoder HOST=300 at B=1 / 32 CTX 4096 and B=1 CTX 44100; served 128/128, parity, churn; deepswe-short (runs/deepswe_short_fused3_122880).

### 7.13 deepswe-short at 122880 on 867fed8083b (served_ds3, 2026-12-19 00:17-00:57Z, device 40 min)
- Root and env as in 7.12 (GDNPRO/ARSEM on, QSA_STREAM=0, buckets 1,32, MAX_MODEL_LEN 122880, KV pool 395,264 tokens), concurrency 2.
- Pre-checks: time_decoder B=1 11.65 / 12.02 ms, B=32 39.64 / 36.40 ms, B=1 CTX 44100 12.12 / 12.46 ms (traced / HOST), no NaN or hang
  at the old QSA hang position. Warm-up 2116 programs in 426.9 s. 128/128: TTFT 0.16 s, 11.76 ms/token (85.1 tok/s). Parity 0 mismatches,
  churn coherent. Lowest L1 0x17ba00, 14.9 KB above the QSA B=32 CB end.
- Result: 2/2 resolved (Wilson 34.2-100). kombu: Submitted, 56 calls, max context 76,366, wall 1382 s. anko: reward 1 but exit
  ModelRequestRejected. Its context reached 122,006 at call 68; call 69's prompt alone exceeded max_model_len 122880 (HTTP 400, nothing left
  to clamp). The fix was already in place when it was cut off. **The 122880 cap was hit**: this is the trigger for 262144 with QSA_STREAM.
- Time: wall 1768 s (3695 s before the prefix fix). 7.88M prompt tokens, 97.4% cached; 130,844 output tokens (74 tok/s aggregate at
  concurrency 2). Adapter: 147 prefill rows, 213K new tokens in 222 s; restores 121 (xblock 116), recompute 0; 0 preemptions;
  84,696 device-sampled decode steps (B1 35,758, B32 48,938), host-sampled 0. Per-step call by context: B1 10.9 ms (0-16K) to 12.4 ms (96K),
  B32 16.8 ms (0-16K) to 23.6 ms (80K); host gap 4.0 ms/step.
- scan_replies: 124 replies, 1 request_error (the rejection above), 4 audit commands in the passed anko task (`git stash` around a local
  test run: local, not a fetched fix).
- Host note: the fp32 CPU reference of the anko trajectory ran on cores 8-15 from 00:54Z (load on the host; timings here are before it).

### 7.14 262144 with QSA_STREAM=1 on 867fed8083b (val13, 2026-12-19 01:05-01:15Z, device 9.5 min, logs/val13.log)
- Env: 7.12 plus `QSA_STREAM=1 MAX_MODEL_LEN=262144`. Host was loaded (load 11-13, fp32 CPU reference on cores 8-15): the
  speed numbers below are not quiet-host numbers.
- time_decoder HOST=300: B=1 CTX 44100 12.08 / 13.54 ms; B=32 CTX 4096 39.80 / 37.50 ms; B=1 CTX 200000 12.70 / 14.28 ms
  (traced / HOST). No NaN, no hang.
- Buckets 1,2,8,32: **fail** at decode warm-up. `TT_THROW: Statically allocated circular buffers in program 5416 clash with L1
  buffers ... L1 buffer allocated at 1520768 (0x173480) and static circular buffer region ends at 1531840 (0x175fc0)`, raised from
  qsa_layer.run in warmup_model_decode. Two corrections to the plan: (a) with STREAM the B=32 QSA CB end at 262144 is 0x175fc0,
  not 0x16ef80 (the DM scratch still holds the page-table row, `pt` = ptw); (b) the lowest real L1 buffer at runtime (0x173480)
  is 0x2180 below the lowest address check_l1 sees (0x175600 with 4 decoders).
- Buckets 1,8,32: served (warm-up 2411 prefill programs in 31 s warm cache, decode warm-up 10.8 s). check_l1 lowest 0x178800.
  128/128 TTFT 0.28-0.30 s, 12.70 ms/token (loaded host); cold TTFT 2048 0.78 s, 8192 2.87 s. Parity 0 mismatches. Churn
  coherent (0/5 identical to solo; first differences at tokens 24-69). Long check PASS: fresh 99,758 TTFT 63.2 s, needle
  correct; resume (99,712 cached) TTFT 0.56-0.60 s, 200 steps, coherent; device-sampled resume 72.5 tok/s; fresh2 199,962
  (99,712 cached) TTFT 129.8 s, needle correct. 0 preemptions, recompute 0, tracker on.
- Margin for 1,8,32 after warm-up is **not measured**: if the 0x2180 untracked buffer is also there, the lowest buffer is about
  0x176680 against the 0x175fc0 CB end = about 1.7 KB, below the 2 KB rule. 1,32 by the same estimate: about 0x179880, about
  14.5 KB. Recommendation: serve 262144 with buckets 1,32 (subset of what passed) and check it in the root re-validation,
  including a B=32 burst (served B=32 decode was not exercised in val13; only its warm-up ran).

### 7.15 Long-eval root 9374bd2b5c1 (final1 / final2, 2026-12-19)
- Root: frozen 9374bd2b5c1 (79b08a1cbf3 + default-off GDN/QSA code paths, verified by job38 bit-identical to job35, + the adapter
  L1-margin check). Env: `QWEN4_PF_GDNPRO=1 QWEN4_PF_ARSEM=1 QSA_STREAM=1 QWEN4_PF_ROUTE_TILE=0 MOE_XM_DIRECT=0 MOE_H_DIRECT=0
  GDN_XF_DIRECT=0 GDN_H_DIRECT=0 GDN_XF_SPLIT=0`, everything else default (GDN_WO_LATE, GDN_CONV_EARLY, GDN_WO_AFTER_XF, QSA_WOLATE,
  QSA_FRSEL, QSA_HUBZLATE on by default). `QWEN4_DECODE_BUCKETS=1,8,32 MAX_MODEL_LEN=262144 QWEN4_KV_TOKENS=393216` (395,264-token pool),
  `--enable-log-requests --enable-log-outputs`, allocation tracker on. Verified: job38 (whole model), r89 (QSA), final1 (served).
- L1 margin (adapter, allocator memory view): 16064 B (15.7 KB) after decode warm-up and after a 28-request B=32 burst; lowest occupied
  0x176680 (the allocator sees the 0x2180 post-build buffer; check_l1's lowest 0x178800), highest CB end 0x1727c0 (GDN).
- final1 (04:05-04:24Z, quiet host): time_decoder HOST=300 B1 CTX 44100 11.61 / 11.90 ms, B32 4K 39.38 / 36.38 ms, B1 CTX 200000
  12.23 / 12.60 ms. 128/128 TTFT 0.16 s, 11.28 ms/token (88.6 tok/s); cold TTFT 2048 0.75 s, 8192 2.77 s. Parity 0 mismatches, churn
  coherent, burst 28 x 500 tokens 607 tok/s all coherent (distinct 4-gram 0.95-1.00), 100K fresh TTFT 62.4 s needle correct, resume
  TTFT 0.54 s 200 steps. My job-script L1 grep matched its own echoed command and falsely failed 1,8,32 (fell back to 1,32, stopped by
  me before gpqa198; no reset). Also `--disable-log-stats` turns off the Prometheus counters: not used (vLLM's 10 s throughput lines
  are filtered from the log instead, so the /metrics heartbeat drives the hang watchdog).
- final2 (same root/env, logs/final2.log): 128/128 TTFT 0.16 s, 11.17-11.31 ms/token; cold TTFT 2048 0.74 s, 8192 2.77 s; parity 0;
  burst 608 tok/s, 0 preemptions, all coherent; L1 margin 15.7 KB throughout. gpqa198 started 04:46:17Z (held to 04:46Z, budget rule),
  concurrency 32, card sampling (T 1.0, top_p 0.95, top_k 20, min_p 0, presence 0, reasoning_effort high), `--max-tokens 0`
  (server fills the context: cap = 262144 - prompt), out runs/gpqa198_9374bd2b5c1.

### 7.16 gpqa198 on 9374bd2b5c1 (final2, 04:46:17-07:02:42Z)
- Root / env / buckets as 7.15; concurrency 32; card sampling; `--max-tokens 0` (cap 262144 - prompt). runs/gpqa198_9374bd2b5c1.
- **Score 87.9% (174/198), 95% Wilson 82.6-91.7** (card: 86.9, setup differences in evals/README). By level: hard graduate 81.7%
  (67/82), hard undergraduate 95.2% (59/62), easy undergraduate 88.5% (46/52), post-graduate 1/1, unrated 1/1. By domain: physics
  95.3% (82/86), chemistry 82.8% (77/93), biology 78.9% (15/19).
- Finish: 198 stop, 0 request errors, 0 unparsable, 0 cap hits (max 184,674 completion tokens). scan_replies: no flags.
  long_answers: 8 replies >= 65,536 tokens (184,674 / 180,446 / 151,978 / 137,427 / 92,447 / 91,899 / 88,007 / 65,722; 4 correct),
  all with a varied tail (distinct 8-gram share 0.98-1.00) ending in a normal "Answer: X": no loops.
- Time: wall 8185 s (2.27 h). 2,043,540 completion tokens = 250 tok/s average (about 700 tok/s while 32 ran, the first ~30 min).
  Decode device-sampled 272,303 steps, host-sampled 0. Median answer 1,283 tokens, p90 27,016.
- Preemptions: 50 (KV pool 395,264 tokens; 4-5 answers past 57-100K filled it). Prefix-cache hits 0 (no shared prefixes; preempted
  requests' blocks were evicted before they resumed). Adapter prefill 1,319,852 tokens in 819 s; new prompt tokens (vLLM uncached,
  including the pre-checks) 68,184, so recompute was about 1.25M tokens (95% of prefill) and about 780 s of device time (~9.5% of wall).
- Which requests were preempted: from the adapter's decode-switch position lists (sampled only at batch changes, so approximate),
  42 resumptions at positions 2,042-172,192; all at > 2K belong to the 25 answers longer than 20K tokens. Those score 15/25 (60%) vs
  159/173 (91.9%) for the rest, but length tracks difficulty (hard graduate: 8/17 long vs 59/65 short), so this does not separate a
  preemption effect; recompute re-prefills the same tokens (prefill path, KL-bounded vs decode-built KV).

### 7.17 API suite with MOE_RT_STATIC=1 (apitest1, 2026-12-19 19:05-19:29Z, device 24 min, logs/apitest1.log)
- Root 9374bd2b5c1, eval env (7.15) + `MOE_RT_STATIC=1`, 262144, buckets 1,8,32, `--enable-prompt-embeds`; tt-inference-server
  024254b, llm_module/test_vllm_chat_completions.py, `enable_thinking: false` (setup of 7.6).
- **22/22 pass** with MOE_RT_STATIC=1 (686 s; report logs/api_params_st1). test_non_uniform_seeding alone 3/3 pass.
  Baseline MOE_RT_STATIC=0 on the same root: test_non_uniform_seeding alone **fails** (as in 7.6).
- Accuracy vs fp32 (acc_text, free routes, P=128), STATIC=1 vs STATIC=0 on the same root:
  B=1 headline KL 0.0379 vs 0.0423, p95 0.115 vs 0.124, top-1 95.1% vs 94.4%; B=32 pooled (39,360 positions) KL 0.0275 vs
  0.0285, p95 0.0743 vs 0.0749, top-1 95.95% vs 95.94%; no slot out of bounds. STATIC=1 is not worse.
- The long evals (gpqa198, deepswe113 incl. its resume) ran / run with MOE_RT_STATIC=0 (one setup for all 113 tasks).

### 7.18 deepswe113 on 9374bd2b5c1 (ds113 + ds113b resume)
- Root / env / buckets as 7.15 (MOE_RT_STATIC=0, frozen snapshot), concurrency 5, card sampling, harness defaults (as
  deepswe-short), runs/deepswe113_9374bd2b5c1. Job 1 07:05:02-19:05:02Z (12 h timeout, 80 done, 5 cut mid-flight and rerun from
  scratch, their containers removed); gap 25.5 min (API job, 7.17); job 2 (resume) 19:30:31Z-00:58:26Z (5.47 h, 33 tasks).
  Harness wall 17.47 h, end to end 17.89 h. Each job ran its own pre-checks (L1 margin 15.7 KB, 128/128, parity 0).
- **Resolved 50.4% (57/113), 95% Wilson 41.4-59.5** (card 61.8, setup differences in evals/README). By language: go 20/34,
  python 18/34, typescript 17/35, javascript 1/5, rust 1/5. Exits: 99 Submitted, 14 TimeExceeded (2 of them pass), 0 infra,
  0 context-cap rejections (max context of any call 188,502 < 262,144).
- Fetched-fix audit (all 57 passed trajectories): no git fetch/pull/clone, curl or wget; github.com hits are Go import paths and
  module cache paths; `pip install ruff` (tool) and `pip install -e . --no-deps` (the task's own /app) are local. Five tasks ran
  `git log --all`; numba's image carries remote refs, its agent searched origin/main for the feature and found nothing (rc 1) and
  wrote its own fix. **Audited score = raw score, 57/113.** scan_replies "loop" flags (3 replies: clack, katex, testem) are long
  planning replies with coherent endings, not loops.
- Serving, both jobs: 6.35M output tokens (101 tok/s over the harness wall); prompt 457.2M tokens, 416.2M (91.0%) from the prefix
  cache; prefill 41.1M new tokens in 31,522 s (8.76 h, 50% of the wall, 1,305 tok/s); 7 preemptions, recompute negligible
  (vLLM uncached prompt tokens = adapter prefill tokens within 0.1M); decode 1,537,278 steps, host-sampled 0.
- TimeExceeded (90-min agent limit), all cut while still editing / testing (last calls checked for the first 11): server wait /
  agent wall 68-100% (median 98%), max context 78-172K, 46-98K output tokens each. These reflect serving speed at concurrency 5
  (shared batch at 80-170K context plus prefill of the other agents), not loops: a difference vs the card's setup.

| task | calls | output tok | max ctx | server share | result |
|---|---|---|---|---|---|
| effect-sse-httpapi-streaming | 146 | 90,407 | 155,263 | 94% | fail |
| eicrud-keyset-pagination-cursor | 128 | 51,833 | 103,429 | 68% | fail |
| ink-grid-box-layout | 71 | 81,546 | 112,401 | 92% | fail |
| katex-multicolumn-array-spans | 54 | 89,123 | 132,761 | 100% | fail |
| kcp-go-multiplexed-kcp-streams | 59 | 56,816 | 77,795 | 84% | fail |
| kea-atomic-signal-selectors | 51 | 76,328 | 108,557 | 96% | pass |
| koota-pair-relation-tracking | 77 | 76,323 | 124,448 | 100% | fail |
| koota-query-predicates | 50 | 71,012 | 107,793 | 100% | fail |
| opa-template-string-reconstruction | 129 | 69,482 | 115,851 | 99% | fail |
| optique-conditional-option-dependencies | 87 | 70,792 | 121,748 | 99% | fail |
| oxvg-structural-selector-preservation | 114 | 69,078 | 126,147 | 98% | fail |
| scriggo-method-declarations | 115 | 98,328 | 171,812 | 100% | fail |
| skrub-duration-encoding | 63 | 46,210 | 85,414 | 77% | fail |
| sqlfmt-create-table-ddl-formatting | 62 | 88,096 | 126,259 | 99% | pass |

### 7.19 Release-state validation on 609810346f9 (MOE_RT_STATIC default)

Frozen root 609810346f9 (MOE_RT_STATIC unset: default on for B>1), eval env (QWEN4_PF_GDNPRO=1 QWEN4_PF_ARSEM=1
QSA_STREAM=1 QWEN4_PF_ROUTE_TILE=0, MOE_XM/MOE_H/GDN_XF/GDN_H_DIRECT=0, GDN_XF_SPLIT=0), quiet host (load < 4).
Logs: logs/release1.log (01:00-01:12Z), logs/release1_b32_32k.log (01:12-01:13Z). Device time ~13.5 min.

time_decoder (traced / HOST=300 served loop, ms/step):

| B | ctx | traced | HOST loop | DRAM util | note |
|---|---|---|---|---|---|
| 1 | 4096 | 11.168 | 11.503 | 0.367 | |
| 1 | 32768 | 11.525 | 11.950 | 0.358 | |
| 32 | 4096 | 45.525 | 45.993 | 0.539 | ROUTES=text (union 124.5) |
| 32 | 32768 | 49.705 | 50.130 | 0.517 | ROUTES=text, ALIAS=1 (32x32K = 1M tokens does not fit DRAM: without ALIAS the weight load OOMs) |

Served at 262144, buckets 1,8,32, port 8248:
- L1 check after warm-up (trace off and on): margin 16064 B (15.7 KB), lowest occupied 0x176680, highest CB end 0x1727c0 (gdn).
- 128/128 x3: TTFT 0.163 / 0.160 / 0.167 s, 11.247 / 11.224 / 11.289 ms/token (mean 11.253, 88.9 tok/s/user).
- Cold TTFT: 2048 tokens 0.745 s, 8192 tokens 2.775 s.
- Tokenization parity: server mismatches 0 (4 cases; jinja-only differences as before).
- burst_check 28 x 500 tokens: PASS, 601.6 tok/s aggregate, 0 preemptions, bad 0, distinct4 0.93-1.00; served B=32 step 36.6 ms at shallow context.

### 7.20 gpqa198 on the release root bcf9a1605a2 (MOE_RT_STATIC default)

Frozen root bcf9a1605a2, MOE_RT_STATIC unset (default on for B>1), eval env as 7.19, 262144, buckets 1,8,32, port 8249;
recipe of gpqa198_9374bd2b5c1 (card sampling T 1.0 / top_p 0.95 / top_k 20, reasoning high, --max-tokens 0, concurrency 32).
Device job 01:14:45-03:33Z (gpqa 01:23:49-03:31:55Z, wall 7686 s); log logs/gpqa198_release.log, run evals/runs/gpqa198_release.
L1 margin after warm-up 16064 B. Not cut: 198/198 finished before the 03:57Z stop.
- Score 88.9% (176/198), Wilson 83.8-92.5 (9374bd2b5c1: 87.9%, 174/198; card 86.9).
- Finish: 197 stop, 1 length (row 127, Biology: 2,811 prompt + 259,333 output = 262,144 context cap, tail distinct8 0.99,
  not a loop; no parsable answer, scored wrong). Completion tokens median 1,390, p90 22,128, total 1.958M; 255 tok/s.
- Answers > 64K tokens: 6 (259K cap, 184K, 170K, 112K, 91K, 78K), all varied tails (distinct8 >= 0.98).
- Preemptions 26, adapter recompute 0, request errors 0.
