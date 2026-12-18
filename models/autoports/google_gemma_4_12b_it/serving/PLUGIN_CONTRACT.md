# Plugin contract for `Gemma4UnifiedForConditionalGeneration` (text-only serving)

Stack read: vllm-tt-plugin `de09c17` (base f6fe76b), vLLM 0.32.0 in `tt-metal/python_env`. Paths below are relative to
`/home/ttuser/bringup-gemma4-12b-p300/vllm-tt-plugin/src/vllm_tt_plugin/` (plugin, "P:") or the vLLM install
(`python_env/lib/python3.12/site-packages/vllm/`, "V:"). Docs: `vllm-tt-plugin/docs/MODEL_{INTERFACE,SETUP,EXECUTION,LIFECYCLE,CAPABILITIES}.md`,
`DECODE_RELOAD_CONTRACT.md`. Closest in-tree templates: `models/autoports/aleph_alpha_kolibri_1_bf16/tt/generator_vllm.py`
(QB2, sliding+global, `_HYBRID_KV_CACHE_GROUPS_ENABLED = True`, own `get_kv_cache_spec`) and
`models/ttt_compat/tt/generator_vllm.py` (`HybridAttentionForCausalLM`, `LlamaForCausalLM` for async/prefix-cache capabilities).

## 1. Registration (and what must change)
- HF config: `architectures: ["Gemma4UnifiedForConditionalGeneration"]`, `model_type gemma4_unified`; `text_config.model_type gemma4_unified_text`.
  vLLM 0.32 ships its own `V:model_executor/models/gemma4_unified.py` (multimodal, GPU class); the TT path must NOT resolve to it.
- `TTPlatform.check_and_update_config` prefixes `TT` to every checkpoint architecture before resolving (P:platform.py, doc MODEL_SETUP.md "Registration").
  Resolve name: `TTGemma4UnifiedForConditionalGeneration`.
- Precedence: `TT_MODEL_CLASS_OVERRIDES` (P:platform.py:691 `_tt_model_class_overrides`, applied unconditionally at P:platform.py:1520-1529,
  logs `Applied TT_MODEL_CLASS_OVERRIDES: <arch> -> <target>`), then `EXTRA_MODELS_DIR` bundles (P:platform.py:1468
  `_register_models_from_extra_dir`, needs `vllm_metadata.json {"arch","main_class"}`), then the built-in map in `register_tt_models` (P:platform.py:1514).
- **Built-in map is a dangling pointer in this checkout.** P:platform.py:1687-1696 registers `Gemma4UnifiedForConditionalGeneration` and the `TT*` aliases to
  `models.demos.gemma4.tt.generator_vllm:Gemma4ForCausalLM`, and `models/demos/gemma4` was removed from this tt-metal tree. Without an override the
  server fails with an import error. serve.sh sets
  `TT_MODEL_CLASS_OVERRIDES="TTGemma4UnifiedForConditionalGeneration=models.autoports.google_gemma_4_12b_it.tt.generator_vllm:Gemma4ForCausalLM"`.
  No plugin edit is required for registration. (Optional hygiene: repoint the builtin at the autoport; not needed, would be a plugin commit.)
  The class must NOT subclass `SupportsMultiModal` (P:platform.py:1661-1686 comment): then `multimodal_config` stays unset and serving is text-only.
  Check the log line in the EngineCore subprocess too.
- Module must be importable in every vLLM process: serve.sh puts the tt-metal checkout on `PYTHONPATH`.

## 2. Class interface (P:loader.py:38 calls the factory; docs MODEL_SETUP/EXECUTION/LIFECYCLE)
```python
class Gemma4ForCausalLM:                       # no SupportsMultiModal
    decode_input_update_contract = 1           # DECODE_RELOAD_CONTRACT.md "Requirements for ... = 1"
    _HYBRID_KV_CACHE_GROUPS_ENABLED = True     # P:worker.py:818 -> adds sliding headroom + admission floor (see 3)
    model_capabilities = {                     # on the class AND the instance (runtime reads instance dict directly)
        "supports_prefix_caching": True,       # only if prefix-hit prefill is proven (start_pos>0) incl. sliding layers
        "supports_chunked_prefill": True,
        "supports_async_decode": True,         # needs read_from_device=False + read_decode_output + process_decode_output_host
        "supports_sample_on_device": True,
        "max_device_top_k": 32,                # sampler real bound; see 5
        "fabric_config": {...},                # kwargs of ttnn.set_fabric_config (P:worker.py set_fabric); 1x2: FABRIC_1D
    }
    tt_supported_decode_batch_sizes = [1, ..., 16]   # only buckets with a captured trace (P:model_runner.py:2465-2490)
    @classmethod initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None)
    @classmethod get_max_tokens_all_users(cls, model_name, num_devices, tt_data_parallel, max_model_len, max_num_seqs)  # P:worker.py:731
    @classmethod get_kv_cache_spec(cls, vllm_config) -> dict[str, KVCacheSpec]          # P:worker.py:365-420,647
    def allocate_kv_cache_per_layer(self, per_layer_specs)   # list[(shape, dtype, tensor_idx)] (P:model_runner.py:903)
    def prefill_forward(self, tokens, start_pos, prompt_lens, page_table, kv_cache, enable_trace=..., empty_slots=None,
                        page_tables_per_layer=None, sampling_params=None, **kw)   # rows have different [start,end); return last-token logits [B,1,V] or token ids
    def decode_forward(self, tokens, start_pos, page_table, kv_cache, enable_trace, read_from_device, page_tables_per_layer=None,
                       slot_remap=None, sampling_params=None, prompt_tokens=None, output_tokens=None,
                       reload_inputs=True, reload_page_table=False, reload_sampling_params=False, reset_sampling_state=False, **kw)
    def read_decode_output(self, tt_out, async_read=False) -> (handles, events)
    def process_decode_output_host(self, tt_out, is_tokens=False)
    def warmup_model_prefill(...); def warmup_model_decode(...)    # default warmup (P:model_runner.py:5046)
    def release_persistent_capture(self)                          # shutdown hook while the mesh is open
```
- Model signature reference: kolibri adapter (generator_vllm.py:40-100, 300-340). `start_pos == -1` marks an inactive decode row.
- Prefill gets `tokens[B,T]` = history from 0 to the largest chunk end, `start_pos[i]`, `prompt_lens[i]` = exclusive end; compute `tokens[i,start:end]` at absolute
  positions (prefix hits, chunk continuation, preemption resume all use this). Return only last-token logits.
- Decode with `read_from_device=False` returns the device output; async decode lags `start_pos` by one step; keep token+position on device (DECODE_RELOAD_CONTRACT.md).
- Host-sampled steps are not logged by the plugin: count them in the adapter (a `decode_forward` call without `sampling_params` returns logits) and print
  `host_sampled_steps=N total_steps=M` periodically for REPORT.md.
- Block size: the plugin passes `--block-size` to the model (kolibri hard-requires 32). For gemma4 see 3: the full-attention group's block is 4x larger.

## 3. KV cache allocation for mixed sliding / global layers (verified by simulation)
- Per-layer caches of different shapes ARE supported. Two plugin modes:
  1. **HMA off** (`_HYBRID_KV_CACHE_GROUPS_ENABLED=False` or `get_kv_cache_spec` absent): vLLM emits one `UniformTypeKVCacheSpecs` group with 48 per-layer specs
     of different shape; P:model_runner.py:931-955 gives each layer its own buffer, `tensor_idx == layer_idx`, one block table for all layers, every layer reserves
     blocks for the whole context (no sliding saving), `page_tables_per_layer` is NOT sent.
  2. **HMA on** (`_HYBRID_KV_CACHE_GROUPS_ENABLED=True`, `TTPlatform.support_hybrid_kv_cache()` is True, P:platform.py:~1821): the hook returns
     `SlidingWindowSpec`/`FullAttentionSpec` per layer, vLLM groups layers, the plugin passes `page_tables_per_layer` (one `[max_batch, max_blocks_per_req]` int
     tensor per layer, P:model_runner.py:866-900) and shared `tensor_idx` (P:model_runner.py:903-1010).
- I ran vLLM's `get_kv_cache_groups` (V:v1/core/kv_cache_utils.py) with the platform hybrid flag and `kv_cache_layout=LBNHC` on specs
  sliding = `SlidingWindowSpec(block_size=64, num_kv_heads=8, head_size=256, sliding_window=1024)` x40 and global = `FullAttentionSpec(block_size=64,
  num_kv_heads=1, head_size=512)` x8 (layers 5,11,...,47). Result (max_model_len 32768, block_size 64):
  **6 groups: 5 `SlidingWindowSpec` groups (8 layers each, block_size 64) + 1 `FullAttentionSpec` group (8 layers, block_size 256)**, every group page = 524288 B
  (global bytes: 2*8*256*64*2 = 2*1*512*256*2). Without the hybrid flag the same call returns the single `UniformTypeKVCacheSpecs`.
  So vLLM equalises page size by growing the global layers' block to 256 tokens. Layer i of every group shares tensor `tensor_idx` i (6 layers per buffer,
  disjoint block ids). The user `--block-size` (64) is the sliding block; `self.max_num_blocks_per_req` and `page_tables_per_layer` are sized with it
  (P:model_runner.py:795-805), so a global layer's table row has 4x more entries than needed (extra are never indexed).
- Per-device shape (P:model_runner.py `_kv_cache_shape`): `heads = num_kv_heads // min(devices_per_lane, num_kv_heads)`. On P300 (2 chips) sliding = `(N,4,64,256)`
  (65536 elems/block/device) and global = `(N,1,256,512)` (131072 elems/block/device: 1 kv head is replicated, not sharded). Equal page bytes globally are
  2x unequal per device under TP=2, and the stock helper `_canonical_shared_kv_shapes` (ttt_compat/generator_vllm.py:25-) raises on differing per-block
  element counts. The adapter must therefore either (a) allocate each shared buffer at `max` elems per block (wastes 2x on sliding layers' share), or
  (b) not use the plugin's shapes at all (below). `attention_k_eq_v` (global layers share K=V) means a global layer needs only one cache tensor
  logically; vLLM's spec still counts K+V, so storing one tensor is a model-side saving that the spec does not see.
- **The model may allocate its own cache.** `allocate_kv_cache_per_layer` returns an opaque object that comes back as `kv_cache` in every call
  (docs MODEL_SETUP.md "Allocation"). Only the vLLM scheduler's block accounting (the spec) constrains admission; the physical layout is the model's.
  So a model can keep sliding layers as a bounded ring (window 1024 + chunk) indexed by slot and ignore their page tables, and page only the 8 global layers.
  Constraint: the scheduler still assumes sliding groups hold blocks for `window + in-flight` tokens; prefix-cache hits for sliding layers then need the
  ring state restored, so prefix caching with a model-owned ring is NOT automatically valid (vLLM can report a hit for a block range the ring no longer holds).
  With plugin-managed paged sliding layers, prefix hits work because blocks inside the window are kept; verify with the cold-vs-warm check.
- Sliding-layer addressing: vLLM replaces out-of-window blocks by the null block (id 0) but keeps the block-table index = absolute block index; write/read
  with absolute position // block_size and rely on the window mask. The ttt_compat comment (generator_vllm.py:236-242) says the page table is zero padded past
  `sliding_window/block_size` entries and positions beyond collapse to block 0; that disabled sliding groups there. **Test this on device before trusting
  absolute addressing** (decode past position 2*window with an fp32 comparison).
- Pool size: NOT profiled. `get_max_tokens_all_users` (default 131072 if absent, P:worker.py:731-800) + output reservation + for hybrid classes
  `sliding_window * max_batch * 8` heuristic (P:worker.py:821-833) and, when a hook exists, the upstream admission floor for one `max_model_len` request
  (P:worker.py:835-870; the plugin logs a warning when it raises the pool). Device memory for the raised pool is never checked: size from measured free DRAM.
- `max_model_len` default from HF = 262144; the pool must admit one such request (floor) or the server refuses to start; pass an explicit smaller value
  (serve.sh `MAX_MODEL_LEN`) if the DRAM budget cannot hold 262144.

## 4. Parsers, template, vLLM-side behaviour (vLLM 0.32)
- Reasoning parser name `gemma4` -> `Gemma4ParserReasoningAdapter` (V:reasoning/__init__.py:55, file `gemma4_engine_reasoning_parser.py`).
- Tool parser name `gemma4` -> `Gemma4EngineToolParser` (V:tool_parsers/__init__.py:236, file `gemma4_engine_tool_parser.py`; note `functiongemma` is a different model).
  Flags: `--reasoning-parser gemma4 --enable-auto-tool-choice --tool-call-parser gemma4` (serve.sh sets them for MODEL=gemma4).
- Chat template: `chat_template.jinja` in the snapshot (also used by vLLM from tokenizer dir). Thinking is OFF by default (`enable_thinking | default(false)`, line 186);
  turn it on per request with `chat_template_kwargs {"enable_thinking": true}`: the template then emits `<|think|>` in the system turn and the model writes
  `<|channel>thought\n...<channel|>`; with thinking off it pre-fills an empty thought channel (line 384-385). API tests read `message.content`, so run them with
  thinking off (the default) and the evals with the card's setting. EOS ids: config [1,106], generation_config [1,106,50].
- Sampling defaults come from generation_config.json: temperature 1.0, top_p 0.95, **top_k 64**, `suppress_tokens` [258883, 258882] (these are logit
  suppressions in HF generate; vLLM turns them into... not applied by default: check `logit_bias`/`bad_words` handling; any host-only control moves the batch to host).
- vLLM's generic `ModelConfig` helpers return aggregates for this config (`get_num_kv_heads`=8, `get_head_size`=512, `get_sliding_window`=1024, 48 attention layers;
  transformers raises `AmbiguousGlobalPerLayerAttributeError` on `text_config.num_key_value_heads`). `get_kv_cache_spec` must read per-layer values
  from `layer_types` and the config constants (8x256 sliding / `num_global_key_value_heads`=1 x `global_head_dim`=512), never `model_config.get_head_size()`.
- vLLM 0.32 hybrid-KV note: it logs "Hybrid KV cache manager is disabled for this hybrid model" on a GPU-less platform that returns `support_hybrid_kv_cache()==False`;
  TT returns True so groups are built (confirmed above).

## 5. Sampler bound vs the card's top_k 64
- Device sampler draws from `max_top_k=32` candidates per device (models/common/sampling/tt_sampling.py:304, generator.py:859-864 clamps k<1 and k>32 to 32).
  The plugin routes by the declared `max_device_top_k` (P:model_runner.py:4142-4200): any row with temperature != 0 and `top_k < 1 or > max_device_top_k` sends
  the WHOLE batch step to the host sampler (full-logits readback). The plugin never checks that the declared value matches the op.
- Card recipe = temperature 1.0, top_p 0.95, top_k 64, and generation_config.json supplies top_k 64 to every request that omits it, so with the default
  `max_device_top_k=32` every default request is host-sampled. Options (README "Default top-k for device sampling", docs MODEL_CAPABILITIES.md):
  1. serve.sh `TOPK_DEFAULT=32` (`--override-generation-config '{"top_k": 32}'`) keeps requests on device; records a deviation from 64 (measure the fp32 reference's mass on ranks 33-64).
  2. Widen the device sampler to 64 (model + `max_top_k` in the sampler args + the C++ op + declare `max_device_top_k: 64` together; `num_gather_links = max_top_k // 32` suggests
     the width is parametrised) then serve the card recipe exactly. This is the preferred route; the plugin needs no change, the model passes `max_top_k=64` to its sampler args.
  3. `supports_device_top_k_unset` (P:model_runner.py:4196, undocumented in docs/) lets an adapter keep top_k unset (== vocab) on device with its own policy.
- **Gemma4's vocab 262144 vs the common sampler:** TOPK_MAX_WIDTH = 65536 (tt_sampling.py:46). On a multi-device mesh the stock ttt_compat check requires
  `padded_vocab // num_devices <= 65536` (models/ttt_compat/tt/model.py:271-289), which fails for 262144/2 = 131072 on P300 (and 65536 per chip on a 1x4 QB2 passes only
  exactly at the limit). On a 1x2 mesh the sampler must cut each device's 131072 shard into >=2 same-device chunks (the single-device path already does this via
  `num_single_device_vocab_splits`, tt_sampling.py:147-159); this is a model/sampler task, not a plugin change. Stand-in finding: Qwen2.5-1.5B (151936/2 = 75968 > 65536)
  crashed warmup with "on_device_logits=True but no on-device sampling module exists"; Llama-3.2-1B (128256) works.
- final_logit_softcapping = 30 must be applied before the sampler (tanh softcap) in prefill last-token logits and decode.

## 6. Where the plugin must change for gemma4
- Nothing is required to start serving. Candidates (each a model-independent plugin commit only if the defect is confirmed on device):
  - repoint or drop the dangling builtin target (P:platform.py:1687) - cosmetic given the override.
  - if absolute-position addressing of sliding page tables fails (see 3), the fix belongs in the model; the plugin's
    `_block_tables_per_layer` padding (P:model_runner.py:866-900) is documented behaviour.
  - plugin does not count host-sampled decode steps: adapter counter (see 2).
- Stand-in-observed plugin/stack traps (NOTES.md): `TT_METAL_TRACE_ALLOC_TRACKING=1` aborts a ttt_compat chunked-prefill (>2048 token prompt) server with
  "device buffer(s) still alive before trace replay" (SDPA/slice outputs left alive by chunked prefill); gemma4's chunked prefill must free its temporaries.
