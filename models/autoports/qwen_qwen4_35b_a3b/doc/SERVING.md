# Serving Qwen4-35B-A3B on QB2 through vLLM (vllm-tt-plugin)

Everything here was built and run on this host (QB2, 4x Blackhole, `MESH_DEVICE=P300x2`, mesh 1x4) before the model
exists, against a stand-in. Pins, exact commands, the interface the generator must implement, and every defect hit.

## 1. Pins (record these in REPORT.md)

| Item | Value |
|---|---|
| Stack | standalone `tenstorrent/vllm-tt-plugin` (not the old `tenstorrent/vllm` fork); checkout `/home/ubuntu/bringup/plugin` |
| Plugin commit | `1c0ef11f78ac96fad97444410fb426be6c0e40c8` (main, 2026-12-04 09:43 +0100; plugin version 0.33.0; no local edits) |
| vLLM | `0.33.0` (named by `docs/install-vllm-tt.sh`), built from the PyPI sdist with `VLLM_TARGET_DEVICE=empty`; tag `v0.33.0` = commit `4ba787ec9959e566d3b587a796dff07673324da5` |
| transformers | `5.16.1` (plugin `docs/vllm-overrides.txt` pins `>=5.16.1,<5.17.0`), tokenizers 0.23.3 |
| torch / ttnn | from tt-metal `python_env` (torch 2.11.0+cpu, ttnn built from tt-metal `c98e7d7c8db`); numpy 1.26.4 |
| Env | `/home/ubuntu/bringup/vllm_env` (uv venv, Python 3.12.14, on top of tt-metal's `python_env` site-packages through a `.pth`) |
| HF | `HF_HOME=/home/ubuntu/bringup/hf`, `HF_HUB_OFFLINE=1`; checkpoint `.../snapshots/849378c8db0d4537b7c6731738147378729d8920` |

## 2. Install (exact; about 1 minute)

```bash
cd /home/ubuntu/bringup
git clone https://github.com/tenstorrent/vllm-tt-plugin.git plugin          # commit 1c0ef11f78ac
uv venv vllm_env --python /home/ubuntu/bringup/tt-metal/python_env/bin/python3
SP=$(vllm_env/bin/python -c 'import site;print(site.getsitepackages()[0])')
# let the venv see tt-metal's ttnn/torch/numpy (site.addsitedir also processes ttnn's editable .pth finder):
echo "import site; site.addsitedir('/home/ubuntu/bringup/tt-metal/python_env/lib/python3.12/site-packages')" > $SP/zz_ttmetal_env.pth
source vllm_env/bin/activate
(cd plugin && source docs/install-vllm-tt.sh)                                 # vLLM 0.33.0 + plugin (editable)
# DEFECT workaround (see 9.1): the script was written for the tt-metal env; in a separate venv uv pulls CUDA torch
uv pip uninstall torch triton cuda-bindings cuda-pathfinder cuda-toolkit $(uv pip list | awk '/^nvidia-/{print $1}')
uv pip install tiktoken 'pytest>=8,<9'                                         # tiktoken: Qwen4 tokenizer; pytest<9: plugin tests
uv pip install -e tt-metal/models/autoports/qwen_qwen4_35b_a3b/tools/qwen4_vllm_shim   # registers the qwen4_moe HF config (9.2)
python -c "import torch;print(torch.__file__)"   # must be tt-metal python_env's torch 2.11.0+cpu
```

Never put the old `tenstorrent/vllm` fork or its bundled plugin on `PYTHONPATH`. Importing `vllm` imports `ttnn` (the
plugin entry point); that does not open the boards. Anything that opens a device or serves still goes through
`tools/devjob.sh`.
Before queueing a device job, run `python tools/ttnn_names.py <the job's python files>` (no ttnn import, no device):
it checks every ttnn name / enum member / mesh method the files and their model-folder imports use against the
bindings, so a misspelled attribute fails in seconds on the host instead of costing a board slot.

## 3. Qwen4 tokenizer, reasoning parser, tool-call parser (verified on text)

Upstream vLLM 0.33.0 has **no Qwen4 tokenizer, reasoning parser, tool parser or chat template** (only an unrelated
`Qwen4Exp*` model family under `vllm/models/qwen4_exp`; transformers 5.16.1 has `qwen4_exp` but not `qwen4_moe`).
The checkpoint ships `tokenization_qwen4.py` (tiktoken, `trust_remote_code`), `encoding_qwen4.py`, an SGLang-only
`qwen4_detector.py`, and a jinja template in `tokenizer-compat/`. What to use:

| Need | Use | Evidence |
|---|---|---|
| Tokenizer | the checkpoint's own: `--trust-remote-code` (+ `pip install tiktoken`) | loads as `Qwen4Tokenizer`, vocab 248320 |
| Chat template | `--chat-template <snapshot>/tokenizer-compat/chat_template.jinja` | the custom tokenizer has no jinja template: without this flag every chat request is a 400 "default chat template is no longer allowed" |
| Reasoning parser | `--reasoning-parser qwen3` | prompt ends `<think>`; `reasoning</think>\n\ncontent` parses to `reasoning` + `content` (non-streaming and streaming) |
| Tool-call parser | `--enable-auto-tool-choice --tool-call-parser qwen3_coder` (`qwen3_xml` is the same engine) | `<tool_call>\n<function=NAME>\n<parameter=K>\nV\n</parameter>\n</function>\n</tool_call>` is the Qwen3 XML format; typed arguments come out right (`days` integer, `zip="75001"` stays a string via the schema), non-streaming and streaming |

Checks run on text (CPU, `HF_HUB_OFFLINE=1`): for plain, system, tools, tool round trip with `reasoning_content`, and
multi-turn conversations, the jinja text equals `encoding_qwen4.py`'s text and `tok.encode(jinja_text)` equals the
encoder's token ids. One known difference: a user message containing a literal `<think>` encodes to one more id
(`<think>` becomes the control token) through the jinja path than through the encoder (README-tokenizer.md says so).
No custom parser or plugin is needed. Output of the check:

```
reasoning: ('Let me think.\nNeed weather.', '\n\nChecking.\n<tool_call>...</tool_call>')   # reasoning_content / content
qwen3_coder: tools_called=True content='Checking.' [('get_weather', '{"city": "Paris", "days": 3, "zip": "75001"}')]
streaming: reasoning and tool call identical to non-streaming
```

Defaults from `generation_config.json`: temperature 1.0, top_p 0.95, **top_k 20** (<= 32, so default-sampling requests stay on
the device sampler; do not add `--override-generation-config '{"top_k": 32}'`; the launch below pins 20 explicitly).
EOS ids 248046 and 248044. `chat_template_kwargs` `enable_thinking` / `reasoning_effort` / `preserve_thinking` are
honoured by the template. One real tool call plus one thinking reply against the real model are still to be run
(`serve_probe.py --expect-reasoning --expect-tools`) before any eval; the stub only produces noise.

## 4. Launch: one script

`tools/serve_run.sh` starts the server, waits healthy, runs `tools/serve_probe.py` (and optionally the plugin's
`tests/tt` suite), stops the server it started, and checks the boards are free. It must run under the device-job runner:

```bash
cd /home/ubuntu/bringup/tt-metal/models/autoports/qwen_qwen4_35b_a3b
tools/devjob.sh serve_qwen4 1800 tools/serve_run.sh --profile qwen4 [--tests]            # Qwen4 (skeleton now, real model later)
tools/devjob.sh serve_standin 1800 tools/serve_run.sh --profile standin [--tests]        # IFM/K2-Horizon-7B stand-in
# real-model checks: PROBE_ARGS="--expect-reasoning --expect-tools"; prefix caching: QWEN4_PREFIX_CACHING=1 PROBE_ARGS=--expect-prefix-cache
```

Logs go to `/home/ubuntu/bringup/serve_logs/<utc>_<profile>/` (`server.log`, `cmd.txt`, `probe.log`, `pytest.log`,
`reply_log.jsonl`, `steps.jsonl`). The equivalent `vllm serve` command (qwen4 profile):

```bash
source /home/ubuntu/bringup/vllm_env/bin/activate
export HF_HOME=/home/ubuntu/bringup/hf HF_HUB_OFFLINE=1 MESH_DEVICE=P300x2 TT_METAL_HOME=/home/ubuntu/bringup/tt-metal
export PYTHONPATH=$TT_METAL_HOME:$TT_METAL_HOME/ttnn:$TT_METAL_HOME/tools
export TT_METAL_TRACE_ALLOC_TRACKING=1          # before ttnn is imported
export VLLM_SERVER_DEV_MODE=1                    # POST /reset_prefix_cache (cold vs warm comparisons)
export TT_MODEL_CLASS_OVERRIDES=Qwen4TTForCausalLM=models.autoports.qwen_qwen4_35b_a3b.tt.generator_vllm:Qwen4TTForCausalLM
M=$HF_HOME/hub/models--Qwen--Qwen4-35B-A3B/snapshots/849378c8db0d4537b7c6731738147378729d8920
vllm serve --model $M --served-model-name Qwen/Qwen4-35B-A3B --trust-remote-code \
  --hf-overrides '{"architectures":["Qwen4TTForCausalLM"]}' \
  --port 8000 --max-model-len 32768 --max-num-seqs 16 --block-size 32 \
  --async-scheduling --enable-prefix-caching \
  --override-generation-config '{"top_k": 20}' \
  --enable-prompt-tokens-details --enable-log-requests --enable-log-outputs \
  --additional-config '{"tt":{"sample_on_device_mode":"all","trace_region_size":200000000,"fabric_config":"FABRIC_1D_RING"}}' \
  --chat-template $M/tokenizer-compat/chat_template.jinja \
  --reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder
```

| Flag / setting | Why |
|---|---|
| `MESH_DEVICE=P300x2` | QB2 mesh name (1x4); the plugin opens the mesh, the adapter gets it |
| `TT_MODEL_CLASS_OVERRIDES=Qwen4TTForCausalLM=...` + `--hf-overrides architectures` | own architecture name so vLLM's `Qwen4Exp*` classes are never used. Key WITHOUT `TT` prefix: the plugin then registers both `Qwen4TTForCausalLM` (what vLLM validates) and `TTQwen4TTForCausalLM` (what the platform resolves); with a `TT...` key startup fails "architectures ['Qwen4TTForCausalLM'] are not supported". Check `Applied TT_MODEL_CLASS_OVERRIDES: TTQwen4TTForCausalLM -> ...` in `EngineCore` lines |
| `--async-scheduling` | needed with `supports_async_decode`; without the capability the plugin warns and turns it off |
| `--enable-prefix-caching` | only effective when the class declares `supports_prefix_caching` (else the platform logs "Prefix caching is not supported in TT backend ..., disabling it") |
| `--additional-config '{"tt": {...}}'` | `sample_on_device_mode` (`all` or `decode_only`), `trace_mode` (`all` default / `decode_only` / `none`), `trace_region_size`, `worker_l1_size`, `l1_small_size`, `fabric_config`, `enable_model_warmup` (default true), `optimizations`, `dispatch_core_axis`, `decode_interleave_*`, `seeded_sampling_policy`. Not `--plugin-config` |
| `--max-num-seqs 16` | engine batch = `max_batch_size` given to `initialize_vllm_model`; decode buckets are chosen by the model (`tt_supported_decode_batch_sizes`); run_spec batch sizes are 1 and 16 (32 allowed by the plugin) |
| `--block-size 32` | a floor: the adapter's `get_kv_cache_spec` returns the real attention block (1024 in the skeleton, so the 0.54 MiB GDN state fits one page) |
| `--max-model-len` | per-request limit; the KV pool is set by the model's `get_max_tokens_all_users`, not by it. Must be <= pool (else startup error with the max servable length); `-1` auto-fits to ONE request |
| `--max-num-batched-tokens` | default 2048 for `vllm serve`; the chunk size when chunked prefill is on. Pass `--tt-chunked-prefill-budget <n>` to the plugin tests |
| `--enable-prompt-tokens-details` | `usage.prompt_tokens_details.cached_tokens` |
| `--enable-log-requests --enable-log-outputs` | reply log, see below |
| `--reasoning-parser qwen3 --enable-auto-tool-choice --tool-call-parser qwen3_coder` | section 3 |
| `--chat-template .../tokenizer-compat/chat_template.jinja` | section 3 |

**Reply log.** `--enable-log-requests --enable-log-outputs` writes, per response, at default log level:
`Generated response <id>: output: '<text>', finish_reason: <reason>`, and `Received request <id>: params: SamplingParams(...)`.
It does **not** write token counts (the log says "minimum log level is higher than DEBUG, only limited information");
token counts and finish reason are in each response body's `usage` and `choices[].finish_reason`. The probe also writes a
client-side `reply_log.jsonl` (id, body or assembled stream, usage, finish reason, chunk times). Join by response id
(`cmpl-...` / `chatcmpl-...`; the engine adds a random suffix to the request id, `cmpl-<x>-0-<suffix>` in plugin lines).
Streaming is not buffered: a 48-token chat stream delivered 46-48 content chunks spread over the generation time.

## 5. The interface the generator must implement (plugin docs at 1c0ef11f78ac)

Sources: `docs/MODEL_INTERFACE.md`, `MODEL_SETUP.md`, `MODEL_EXECUTION.md`, `MODEL_LIFECYCLE.md`, `MODEL_CAPABILITIES.md`,
`DECODE_RELOAD_CONTRACT.md`. Call order: platform resolves class and reads `model_capabilities` -> worker opens the mesh
(applies `fabric_config`) and sizes the KV pool -> `initialize_vllm_model` -> `allocate_kv_cache(_per_layer)` ->
warmup -> prefill/decode calls -> `release_persistent_capture` -> mesh close. The plugin pins `VLLM_USE_V2_MODEL_RUNNER=1`.

Class level (before construction):

```python
model_capabilities: dict                      # on the class AND the instance, even if empty (runtime reads it directly)
decode_input_update_contract = 1              # plugin then sends reload_* commands; reset_batch must be rejected
@classmethod get_max_tokens_all_users(cls, model_name="", num_devices=..., tt_data_parallel=1, max_model_len=None, max_num_seqs=None, **kw) -> int
        # KV pool in tokens, shared by all requests. NOT measured by the plugin (default 131072 if absent). Set from free DRAM after load.
@classmethod get_kv_cache_spec(cls, vllm_config) -> dict[str, KVCacheSpec] | None     # optional; per-layer specs
@classmethod initialize_vllm_model(cls, hf_config, mesh_device, max_batch_size, max_seq_len, tt_data_parallel=1, optimizations=None, **kw)
def __init__(self, ..., *, vllm_config=None, prefix="")   # vllm_config in the signature is required by vLLM's model detection
embed_input_ids(self, input_ids); forward(self, input_ids, positions); compute_logits(self, hidden_states)   # present, raise NotImplementedError
```

KV allocation (one of):

```python
allocate_kv_cache(self, kv_cache_shape, dtype, num_layers)          # shape=(num_blocks, heads_per_device, block_size, head_size); identical per layer
allocate_kv_cache_per_layer(self, per_layer_specs)                  # [(shape, dtype, tensor_idx) | (MambaSpec.shapes, MambaSpec.dtypes, tensor_idx)], one per layer, layer order; required with MambaSpec
zero_kv_cache_blocks(self, kv_cache=None, block_ids=())            # required with MambaSpec: zero newly allocated attention blocks before the step
```

Execution:

```python
prefill_forward(self, tokens, start_pos, prompt_lens, page_table, kv_cache, *, empty_slots=None, sampling_params=None,
                enable_trace=..., page_tables_per_layer=None, mamba_state=None, **kw)
    # tokens [B,T] int (history from position 0 to the largest chunk end); row i computes tokens[i, start_pos[i]:prompt_lens[i]]
    # at ABSOLUTE positions (prompt_lens = exclusive chunk END, not length). start_pos>0: prefix-cache hit, chunked
    # continuation, preemption resume. empty_slots[i]: destination state slot (need not be i).
    # returns host logits [B,1,V] (host sampling) or sampled ids [B,1] (device sampling; never with intermediate chunks).
    # If model_config.uses_mrope (TRUE for this checkpoint: mrope_section in rope_parameters) the return is (out, rope_deltas[B]).
decode_forward(self, tokens, start_pos, page_table, kv_cache, *, enable_trace=True, read_from_device=True, sampling_params=None,
               reload_inputs=True, reload_page_table=False, reload_sampling_params=True, reset_sampling_state=True,
               slot_remap=None, page_tables_per_layer=None, mamba_state=None, prompt_tokens=None, output_tokens=None, **kw)
    # tokens [B,1], start_pos [B] (-1 = inactive row), B = a bucket. read_from_device=False -> return an opaque handle.
    # reload_inputs=False: host tokens/start_pos are ONE STEP STALE -> use only the resident token/position; refresh page tables
    # only if reload_page_table; sampling params only if reload_sampling_params. reset_sampling_state implies reload_inputs.
    # slot_remap[i]=j: slot i takes old slot j's state (absolute permutation over all slots, apply exactly once).
read_decode_output(self, tt_out, async_read=False, **kw) -> (handle, [read_events]) if async_read else host output
process_decode_output_host(self, tt_out, is_tokens=False, **kw) -> tokens [B,1] (device sampling) or logits [B,1,V]
warmup_model_prefill(self, kv_cache=None, can_sample_on_device=..., enable_trace=..., **kw)
warmup_model_decode(self, kv_cache=None, max_batch_size=..., num_blocks=..., can_sample_on_device=..., enable_trace=..., **kw)
release_request(self, slot)                 # optional: slot-owned state of a finished/preempted request
note_state_slots_moved(self, moves: dict)   # optional: {old: new} after the plugin committed a move (decode already gathered)
release_persistent_capture(self)            # release traces while the mesh is open (no generic shutdown() hook is called)
tt_supported_decode_batch_sizes = [1, 8, 16]    # instance attribute; otherwise decode pads to max_num_seqs
```

`sampling_params` (`TTSamplingParams`): per-row lists `temperature, top_k, top_p, presence_penalty, frequency_penalty,
repetition_penalty, seed (signed 64-bit or None), num_logprobs, enable_log_probs`. Seeds arrive as signed 64-bit; the
adapter reduces them at its device boundary. A page table row can be longer than needed; unused rows are zero-filled.

`model_capabilities` keys this revision documents (default when absent):

| Key | Default | Note |
|---|---|---|
| `supports_chunked_prefill` | False | needs a prefill that resumes at `start_pos>0`; required with prefix caching on a hybrid model |
| `supports_prefill_resume_inside_kv_block` | True | False -> scheduler aligns non-final chunks to the attention block |
| `supports_prefix_caching` | False | else `--enable-prefix-caching` is disabled by the platform |
| `supports_multimodal_prefill_resume` | True | |
| `confirms_prefix_cache_hits` | False | model-side veto/trim of a hit: `confirm_prefix_cache_hit(token_ids, mm_items, num_computed_tokens) -> int` |
| `prefill_next_token_ids` | False | passes `next_token_ids` to prefill (MTP/EAGLE-style drafters) |
| `output_tokens_per_step`, `tt_adaptive_block_output`, `tt_adaptive_block_max_prompt_tokens`, `tt_block_kv_extent_tokens` | 1 / False / 0 / 0 | block-output (diffusion) models only |
| `folds_dp_into_lanes` | False | in-process lane DP |
| `supports_sample_on_device` | False | required for `sample_on_device_mode` |
| `max_device_top_k` | None | the sampler's real bound (32 here); stochastic rows with `top_k<1` or `>bound` send the WHOLE batch to the host sampler. The plugin does not check the number |
| `supports_device_penalties` | True | declare False if the device sampler has none |
| `supports_device_grammar` | False | deferred grammar sampling (`sample_deferred_decode`), see DEVICE_GRAMMAR_CONTRACT.md |
| `supports_async_decode` | False | split submit/readback and resident inputs (DECODE_RELOAD_CONTRACT.md) |
| `fabric_config` | None | dict of `ttnn.set_fabric_config` kwargs (e.g. `{"config": ttnn.FabricConfig.FABRIC_1D_RING}`); merged under launch `tt.fabric_config` |
| `supports_stage_inputs`, `supports_stage_outputs` | False | pipeline-stage models |
| `supports_spec_decode`, `spec_requirements`, `spec_hidden_handoff`, `spec_ids_are_sampled`, `supports_spec_device_mask`, `supports_async_spec_decode`, `supports_chained_spec_verify`, `supports_prefill_over_pending_spec` | False / () | speculative decoding (+ class `spec_plan`, `propose_draft_tokens`); out of scope for the first serving bring-up |
| `supports_compact_host_logits`, `supports_selective_host_readback` | False | lane-DP host-sampling reads |

Hooks that are not capability keys: `get_kv_cache_spec`, `zero_kv_cache_blocks`, `release_request`, `note_state_slots_moved`,
`release_persistent_capture`, `get_kv_transfer_layout`, `spec_plan`, `propose_draft_tokens`.

Sampling rules the model must follow: the plugin selects ONE sampling path for the submitted batch; if any row cannot use the
device sampler (penalties with `supports_device_penalties=False`, logprobs, grammar without device grammar, `top_k` outside
1..32 with temperature>0, custom logits processors, seeded requests under `seeded_sampling_policy=host`) the whole step
returns logits and is sampled on the host. An intermediate prefill chunk forces host sampling and must not advance the
device sampler. The plugin does not log host-sampled steps: the adapter writes `QWEN4_STEP_LOG` (jsonl, one line per
step with `device_sampling`) so they can be counted. Seeds: use the signed 64-bit seed reduced modulo
`2**31 - 2**20`, plus the absolute index of the sampled token, so a stream is independent of batch composition, row moves and
async timing (see model-contract skill for the two sampler bugs that garbled served output: frozen unseeded state, seeds > 2^24).

## 6. Hybrid (GDN) state, prefix caching, chunked prefill (per the plugin docs)

* **Where the recurrent state lives.** Declare it to vLLM: `get_kv_cache_spec` returns a `FullAttentionSpec` for each full-attention
  layer and a `MambaSpec` for each GDN layer (names `model.layers.<decoder index>.<module>`; GDN layers included). vLLM's hybrid
  manager then owns recurrent-state block ids exactly like attention block ids (1 attention group + 3 `MambaSpec` groups of 10 layers
  for 10 + 30 layers), all groups overlaid on one block pool; the layer at position j of each group shares the K/V buffers of
  attention layer slot j (plugin `tensor_idx`). The model reads the start state from `mamba_state.groups[g].start_blocks[row]`
  (0 = none: start from ZERO state; blocks are not zeroed by vLLM) and writes the end state to `windows[row, 0]`. Row moves need
  no state gather and completion/cancel need no release; preemption re-prefills from `start_pos` 0 (or a prefix hit). The
  `MambaSpec` page is padded to the attention page; the attention block size must be chosen so that page >= GDN state
  (fp32 [8,128,128] + conv history per device at TP4 = 0.54 MiB; K/V page = 2*block*1*256*2 B, so block 1024). Reference device
  implementation of this pattern: `models/demos/blackhole/qwen36` (`tt/kv_cache_spec.py`, `tt/gdn_block_state.py`).
* **Prefix caching and recurrent state.** `supports_prefix_caching=True` makes vLLM run `mamba_cache_mode=align` (prefix caching off
  -> mode `none`). In `align`, vLLM keeps recurrent-state blocks at block boundaries ("semantic checkpoints": the replay boundary of
  a prompt, shared-prefix junctions); a hit arrives as `start_pos` = cached length (a multiple of the attention block size, at most
  `prompt_len - 1`) with `start_blocks` naming the kept state block, which the model must read WITHOUT modifying (other requests of
  the same step may read it too). Requirements enforced at startup: `supports_chunked_prefill`; `prefix_cache_retention_interval` 0
  (default); `prefix_match_unit` == block size (a hit inside a block would need a state copy TT does not do); `MambaSpec.block_size`
  == attention block size; no single-process lane-DP; no `mamba_cache_mode=all`. With `num_prefill_checkpoint_blocks=0` vLLM ends a
  chunk at the prompt's last cacheable position (a 2500-token prompt with 1024 blocks runs as 2048 + 452); with 1 the model writes
  `checkpoint_blocks` mid-chunk and a prompt that fits a step is one chunk. Hits are block-granular, so with 1024-token blocks
  at most one cached unit per 1024 tokens. A multimodal request never reads the cache when `supports_multimodal_prefill_resume=False`.
  The plugin keeps no model-side snapshot machinery: if the model instead keeps state in its own slots (no `MambaSpec`), it must
  itself decide the match before the first chunk, key snapshots by request and token prefix (the plugin may move a request
  between rows), and declare `confirms_prefix_cache_hits`; that route is not exercised here.
* `supports_prefill_resume_inside_kv_block=False` (a prefill that can only continue at block starts) makes the scheduler chunk on
  attention-block multiples and requires `max_num_batched_tokens` >= block size.
* Async decode with GDN: the plugin sends the next step before the previous token reaches the host; device token, position and the
  page tables / `mamba_state` for the new step must be consistent. Qwen3.6's BH adapter declares `supports_async_decode=False`
  with the comment that async continuity corrupted its GDN scan: the skeleton keeps token/position resident and tests this against a
  stub; the real kernel must hold the same line.

## 7. Files (all committed under this folder)

| File | Purpose |
|---|---|
| `tt/generator_vllm.py` | adapter `Qwen4TTForCausalLM`; `QWEN4_BACKEND=real` (default) delegates to `tt/generator.py`, `stub` to the stub below |
| `tt/generator.py`, `tt/gen_core.py` | the real generator (section 10) and its host-only parts (block mapping, page-copy tables, sampler replica, seeds, DRAM plan) |
| `tools/served_check.py` | served batched == solo, session reuse == cold, seeds, TTFT / tok/s (`SERVED_CHECK=1 tools/serve_run.sh ...`) |
| `tests/serving/test_gen_core.py`, `tests/test_generator_device.py`, `tests/test_generator_e2e.py` | host checks; device state plumbing; the plugin's calls replayed offline |
| `tt/stub_model.py` | host-only stub with the real state shape (KV through page tables, GDN state in vLLM blocks, resident decode inputs, device sampler over 32 candidates, position-keyed seeds). Raises on wrong state block / null block / stale reads |
| `tools/qwen4_vllm_shim/` | `vllm.general_plugins` entry point registering the `qwen4_moe` HF config (9.2) |
| `tools/serve_run.sh`, `tools/serve_probe.py` | the one-script server lifecycle and request probe |
| `tests/serving/test_generator_vllm_host.py` | host-only adapter checks (chunked == full prefill, wrong state block raises, steady async decode ignores stale inputs, seeded draws) |

## 8. Stand-in results (what works)

All runs through `tools/devjob.sh`, logs in `/home/ubuntu/bringup/serve_logs/<utc>_<profile>/`.

| Run | Result |
|---|---|
| K2-Horizon-7B stand-in, plugin suite (`--tt-chunked-prefill-budget 2048`) | probe all pass; suite 70 pass, 1 fail (K2 token id 1 is special; stand-in artifact), 80 skipped |
| Qwen4 skeleton + stub, prefix caching off | probe all pass (async decode, device sampling, streaming, 4 concurrent streams) |
| Qwen4 skeleton + stub, `QWEN4_PREFIX_CACHING=1`, plugin suite | probe all pass incl. `--expect-prefix-cache`: 3080-token prompt repeated gives cached_tokens 3072 (block 1024), cache-hit output equals cold output, `/reset_prefix_cache` returns to cold, preemptions 0. Suite 63 pass, 11 fail, 77 skip, 165 s. Server start to healthy about 1 min, whole job 194 s |

The 11 failures are stand-in artifacts, not plugin faults: needle-recall tests (3, need a real model), penalties (5) and
mixed-params batch (1, the stub's logits are a seeded toy distribution with no real penalty response and it never emits
`</think>`/EOS), and 2 structured-output tests (see 9.9). The 77 skips are speculative tests (need `--tt-spec-k`),
`/v1/systemone`, all-vocab logprobs.

Streaming: chunks arrive incrementally (not buffered), the final chunk carries finish_reason and usage.
Reply log: `--enable-log-requests --enable-log-outputs` puts request params and output text/finish reason in the
server log; it carries NO token counts. Token counts and `cached_tokens` are in the response bodies (usage), which
`tools/serve_probe.py` records to `reply_log.jsonl`; for evals log the bodies client-side.


## 9. Plugin and stack defects / limits hit

9.1 Install: `docs/install-vllm-tt.sh` in a separate venv makes uv pull CUDA torch and nvidia-* wheels. Uninstall torch,
triton, cuda-*, nvidia-* afterwards; torch (2.11.0+cpu) then comes from the tt-metal python_env via the .pth.
9.2 `qwen4_moe` is unknown to transformers 5.16.1; the config does not load. Workaround: the `qwen4_vllm_shim` package
(`vllm.general_plugins` entry point) registers config classes (module level, so they pickle across processes).
9.3 The custom Qwen4 tokenizer (tiktoken, trust_remote_code) has no jinja chat template; vLLM refuses chat requests
("default chat template is no longer allowed"). Pass `--chat-template .../tokenizer-compat/chat_template.jinja`.
Caveat: user text containing a literal `<think>` tokenizes differently from the reference encoder.
9.4 Override key trap: `TT_MODEL_CLASS_OVERRIDES` key given WITHOUT the `TT` prefix (`Qwen4TTForCausalLM=...`) registers
both names; with the prefix only the TT name is registered and `--hf-overrides` architecture is then "not supported".
9.5 vLLM only detects a generation model whose `__init__` takes `vllm_config`; the adapter needs `vllm_config=None`.
9.6 Prefix caching over MambaSpec needs `mamba_cache_mode=align`; vLLM sets it only for architectures in
`MODELS_CONFIG_MAP`. A custom architecture name stays at mode `none` and the scheduler asserts
"Mamba prefix caching requires mamba_cache_mode='align'". Fix (done): the shim registers
`MODELS_CONFIG_MAP["Qwen4TTForCausalLM"] = MambaModelConfig` in every process. Any further custom arch name needs the same.
9.7 The K2 adapter README promises k2_horizon parsers; this plugin revision / vLLM 0.33.0 has none. For Qwen4 use
`--reasoning-parser qwen3` and `--tool-call-parser qwen3_coder` (verified on text, streaming included).
9.8 vLLM log levels give no token counts in the server log (see section 8); `import vllm` imports ttnn, so even
non-serving scripts open the boards and must go through devjob. The plugin tests pin pytest<9.
9.9 Structured output (guided JSON / grammar) is not served by the skeleton: the adapter implements neither
`enable_device_grammar`/`sample_deferred_decode` nor masks on host-sampled steps, so the stub emits token 0, xgrammar
rejects it ("grammar rejected tokens [0]"), requests 500, and in one run the engine died (EngineDeadError), taking
later tests with it. Reproduced both with and without `--reasoning-parser`, so it is not the parser (an earlier
crash "sample-time grammar output is absent for TT batch request IDs" under the qwen3 reasoning parser was seen once;
cause not isolated). The real model must implement device grammar or reject structured requests; if evals use
structured output, this is required.
9.10 The plugin suite skips 77 to 80 tests unless given `--tt-spec-k` and `--tt-chunked-prefill-budget`
(`serve_run.sh` passes the latter via PYTEST_ARGS).
9.11 The device lock is shared: a job queues behind other agents' jobs (a 1500 s job may wait before it starts).

## 10. Generator (real model): tt/generator.py behind tt/generator_vllm.py

`QWEN4_BACKEND=real` (default; `stub` = the host toy of sections 7-8). Host-only arithmetic in `tt/gen_core.py`
(tests/serving/test_gen_core.py); device plumbing checks in tests/test_generator_device.py; the plugin's calls replayed
without vLLM (solo / batched == solo / reuse == cold / seeds) in tests/test_generator_e2e.py.

**State mapping (chosen; why).**
| State | Where | vLLM side |
|---|---|---|
| QSA kv / kc (10 layers) | DeviceState paged caches, 128-token device blocks | one vLLM block (1024 tokens) = 8 device blocks; `bt[slot, 8j+k] = 8 vblock[j] + k`; `num_blocks = 8 x` vLLM blocks |
| GDN recurrent state + conv records (30 layers), between prefill chunks and for prefix reuse | vLLM `MambaSpec` blocks, physically the 1 MiB region of vLLM block b inside the kv tensor of the QSA layer whose attention spec has the same `tensor_idx` (S = 128 fp32 tiles at region pages 0..127, the 8 conv records (36 KiB) after them) | `start_blocks` (read, never written), `checkpoint_blocks`, `windows` |
| GDN state during decode | DeviceState slot rows (row i = slot i) | none: vLLM keeps no state decode reaches (retention interval 0) |
| PLE n-gram ctx + 9-row conv history at a block boundary | host dict keyed by the GDN group's block id (295 KB) | dropped when the block is given to attention (`zero_kv_cache_blocks`) |
| PLE ring (decode), decode rows (TOK/POS/CTX/sampling), QSA tail | per slot on device | `slot_remap`: host read-modify-write; GDN rows: device page copies (cycle through the null block 0 region) |

Why aliasing and not a separate state pool: vLLM accounts a GDN state block exactly like an attention block (one shared
pool; MambaSpec page padded to the attention page), so a separate pool would have to be sized for the worst case of
blocks vLLM can hand to GDN groups (any of them): up to the whole pool again (10 x 0.54 MB per block). Aliasing costs no
DRAM and keeps the 1M-context sizing a single number (tokens x 10.9 KB/chip). Moves are ONE program per event for all
30 layers (`kernels/gen/page_copy.cpp` via ttnn.generic_op, 32 cores x 2 RISCs): a cached table of entries
(src tensor, page size, page | kind, offset; dst ...; unit) built once per direction, with the event's slot / block
given as per-kind page bases in the runtime args (`gen_core.xfer_table` / `bases`); S as 4 KiB tiles, records
(4608-B rows) in 512-B units, into the 4 KiB kv pages. Decode does no state copy; copies happen
at prefill start (a hit or a later chunk: block -> slot), at every chunk end (slot -> window block, prefill checkpoints)
and on `slot_remap`. Cost per user per event: see section 11.

**Prefill.** `supports_prefill_resume_inside_kv_block=False`: non-final chunks end on 1024-token blocks, so a QSA
prefill never resumes inside an indexer group (the slot's QSA tail is empty at every chunk start). Rows run one by one
(tt/prefill.py has no multi-row call). The decode stack's L1 tensors are parked around every prefill call
(`DecodeStack.park_l1` / `restore_l1`: the prefill kernels' static CBs, e.g. the experts' ~1.2 MB, overlap them; the
restore re-allocates at the same addresses, so the captured trace stays valid; the reload decode that follows every
prefill rewrites the stream). Per row: block table row -> start state from `start_blocks` (block -> slot,
`Prefill.import_gdn_state`, PLE carry from the host dict) -> `Prefill.run` split at a checkpoint position if any ->
`write_gdn_state` -> slot -> `windows` (and checkpoint) blocks. A final chunk also writes (after the L1 restore) the slot's PLE ring row
(rotated onto the device counter) and records the n-gram context for the first decode reload.
Device sampling of the prefill's token: an exact host replica of the head's sampler (`gen_core.sample_device_rule`:
top-k order (key desc, id asc), Q31 exp2 table, top-p prefix, `rng24(seed, position)`), so a seeded stream is the same
whichever path drew a token.

**Decode.** One traced step = PLE + 40 layers + head (`DecodeStack(head=True)`), replayed non-blocking. Reload
(`reload_inputs`): DecodeState rows from host tokens/positions (n-gram context: the fresh prefill's, else the device
row's shifted context when its position matches), stream = embedding x 4 branches, block table; steady async steps
touch nothing on the host (PosSync, the step's first program, copies the head-advanced S_POS into the QSA / GDN position tensor; idle rows -1).
After each replay the rows are copied into a ring of 4 output buffers, so step N's tokens are read after step N+1 was
submitted. Host-sampled steps read the head's logits (read_logits, all chips). Buckets: one (= max_num_seqs) until
decode stacks of several B share weights (`weight_cache.share_uploads`, done; GR W_up still has NG 16/32 variants).

**Fixed shapes, warm-up, interim recapture.** The trace-allocation tracker fails a replay if any device buffer allocated
after the capture is still alive, and a program compiled for the first time keeps its binary / config buffer (16-22 KB
DRAM) for the life of the program cache. So nothing may compile after the capture. Before the capture the generator
runs these (`capture` -> `_warm_prefill`, 6-23 s):
- one prompt per prefill row bucket (`gen_core.PREFILL_BUCKETS` = 128 / 512 / 1K / 2K / 4K / 8K) plus a continuation;
- `QsaPrefill.warm` over every (row bucket, context bucket <= max_seq_len) pair (0.3 s at 8K);
- one state hand-off (write / import the GDN state, the slot <-> block copy);
- the decode output-ring copy.

Pad cost (TTFT): a chunk runs at the smallest bucket >= its length, and the pad rows are masked out of every state /
KV write. In the worst case (129 tokens -> 512) the chunk does 4x the rows; at >= 1K tokens it is under 2x.

After every prefill (`_after_prefill`): L1 allocated must equal the post-warm-up level exactly, the program-cache
entry count must not grow (every prefill shape, QSA context buckets included, is warmed), and DRAM / L1_SMALL must not
grow. The interim re-capture of the decode trace after every prefill is removed (64 ms of TTFT; a bitwise no-op per
`--cases recapture`, gen_e2e11, and handoff3). Validated by gen_e2e_norecap (B=1 / 8, all cases PASS) before the
default changed. `QWEN4_RECAPTURE_AFTER_PREFILL=1` restores the re-capture; `QWEN4_STRICT_PREFILL_CHECK=0` (bisect runs
without buckets) logs new entries instead of failing; a call that compiles always re-captures.

Served B=1 (serve_q4r_b1, snapshot 0337450aaec): probe and served_check ALL PASS. 152 tok/s per user; TTFT 1.70 s
for a 35-token prompt (L1 park / restore ~0.2 s and recapture included). Startup 67 s with a warm cache.

**Seeds.** Request seeds as unsigned 64 bit (the head's rng takes 64 bits; no reduction). Unseeded requests get a
host `secrets.randbits(64)` seed when admitted (final prefill), kept across reloads and row moves.

**DRAM / context (per chip, `gen_core.dram_plan`, allocatable 34.18 GB).** decode weights 9.0 + PLE table 10.24 + GDN slot
rows (0.54 at 32 slots) + reserve 1.5 + prefill-only weights (9.0 with its own v0 experts; ~0.5 once prefill reads the
decode expert banks, `QWEN4_PREFILL_XP_FROM_DECODE=1`). KV + GDN blocks: 10.88 KB per token.
| prefill experts | slots | KV pool tokens | max context of one request |
|---|---|---|---|
| own copy (QWEN4_PREFILL_XP_FROM_DECODE=0) | 1 / 32 | 405,504 / 358,400 | 405K / 358K (1M does not fit) |
| shared with decode (default; pf8 verified) | 1 / 32 | 1,186,816 / 1,138,688 | 1,048,576 fits; batch at 1M context: 1 |
Batch cap at long context = pool / context (e.g. 32K context: 34 users with own experts, 34+ -> 32 with shared).

## 11. Decode batch buckets (design, 2026-12-05; not built)

**Problem.** The real backend declares one decode bucket, max_num_seqs, in generator_vllm.py's
`tt_supported_decode_batch_sizes = [max_batch_size]`. So every served step replays the B=max trace, whatever the
active count. Measured at gpqa198_b16's gate: one user on the B=16 server gets 59.3 tok/s (about 16.9 ms/step, the B=16
step plus host time). On the B=8 server the same user gets 81.8 tok/s. Offline B=1 is 6.1-6.6 ms/step (152-163 tok/s).
Eval tails (one long answer left) and agent runs below full concurrency pay the B=max step.

**What the plugin already does.** It pads decode to the smallest declared bucket that holds the active count
(model_runner.py "tt_supported_decode_batch_sizes"). It puts the requests in rows 0..n-1 and passes `slot_remap`, which
gathers each request's state into its row. The generator already implements that gather: GDN rows, QSA tails (device),
PLE rings and decode rows. A bucket must only be declared once its trace is captured. Our generator may still run a
larger stack than the plugin's bucket, padding the extra rows idle, which allows hysteresis on our side.

**Design: one DecodeStack per bucket over one DeviceState.**
- *Shared:* the DeviceState (KV pool, GDN slot rows, QSA tails, decode rows and shared_pos are all 32-row or
  max-row tensors addressed by row), the PageCopier, the prefill, and every weight with the same layout.
  WC.share_uploads already dedups uploads across builds.
- *Per bucket:*
  - The GR weights in that bucket's layout. VARIANTS keys B 1 = ng16, B 8 = ng16x, B 16 = ng32x. Each costs
    17.9 MB per layer per chip (attn / mlp up + down, replicated), so **+0.72 GB per chip per extra bucket**, about
    66K KV tokens. Under QMK_GR_NOFF, B 1 loads B 8's ng16x, so {1, 8, 16} costs the same DRAM as {1, 16}.
  - The head mix_down variant.
  - The L1 stream and pools.
  - The PLE program, whose step counter is in L1 and whose ring is in DRAM with a layout of [9 NG, HV NQ 1024], so it
    depends on the bucket.
  - The trace.
- *Check before building:* programs built for B < max read row-addressed DeviceState tensors sized for max (GDN
  conv / S, QSA, build_pos_program over state.decode.t / shared_pos). Any shape-derived stride or assert on B has to
  be found first, or the DeviceState has to keep B=max row strides.
- *L1:* the B=16 stack runs with QMK_ARENA (it only fits with it). Two stacks almost certainly do not fit in L1
  together. Only the active stack is resident; the others stay parked (park_l1 / restore_l1: same addresses, so
  captured traces and runtime args stay valid).
  - *Build order:* build and capture the max stack, then park it. Build and capture each smaller stack in turn,
    parking each one. Restore the max stack.
  - Each stack's static CBs are checked against its own live L1 only, plus anything resident in every bucket
    (nothing today).
- *Switch (A → B):*
  1. Sync.
  2. `A.park_l1()`, about 5 ms (park test).
  3. Read A's PLE ring and step counter. Convert the rows of the active slots on the host to B's ring layout and
     `set_ring` them into B. The ring is a few MB per chip; estimate 10-30 ms, to measure.
  4. `B.restore_l1()`. Park tests measured 135-200 ms; that dominates.
  5. Force `reload_inputs`, so the stream r of the next step is written from the host tokens: rows can move.
  6. Replay B's trace.
  A device ring copy, and a restore that rewrites only the persistent tensors, could cut the switch later.
- *Policy and hysteresis:*
  - Going up, when more rows are active than the stack holds, the switch is immediate. It nearly always follows an
    admission, and admission already runs a prefill that parks and restores the decode stack. So the up switch rides
    on that restore: restore B instead of A, plus the ring conversion. That costs almost nothing extra.
  - Going down, the switch happens only after the active count has stayed within a smaller bucket for K consecutive
    steps. A switch costs about 0.2 s, which equals about 12 B=16 steps; B=1 saves about 10 ms per step, so it pays
    back after about 20 steps. Start with K=32. The plugin's bucket is just an upper bound; the generator runs
    `max(plugin bucket, current stack)` until the hysteresis passes.
- *Trace region:* each trace adds to trace_region_size (256 MiB today for the B=16 stack's 42 programs). Read the
  TRACE buffer use after each capture and set the region to the sum plus margin. The DRAM it takes comes out of the
  KV pool, so re-run dram_meas (QWEN4_DRAM_PEAK=1) for each bucket set and commit the new tools/dram_measured.json.
- *Gates (default off until all pass):*
  - Traced tie gate per bucket.
  - Served checks at B=8 and B=16 servers with switching forced: QWEN4_BUCKET_HYST=1 makes every count change switch.
    batched==solo across switches; reuse==cold and seeded at each bucket.
  - Speed per active count: 1 / 2-8 / 9-16.
  - dram_meas per bucket set.

**Staged estimate.** Build the generic N-stack code once.
1. {1, max} (B=16 server: {1, 16}): the stacks, ring conversion, park / restore switch, hysteresis, warm-up and
   capture of both, dram_meas. About 0.5-1 day of code and 1-2 h of device time (tie gates, served checks with
   switching, speed).
   - Gain: one active user goes from 59 to about 140 tok/s.
   - Cost: -0.72 GB per chip of pool plus the B=1 trace.
2. {1, 8, 16} on top of (1): almost no extra code. Another warm-up and capture of about 1-2 min, one more tie gate,
   and the 2-8 switch paths in the served checks: about +1 h of device time. Another 0.72 GB per chip, unless
   QMK_GR_NOFF shares ng16x.
   - Gain: 2-8 active users go from about 20 to about 13.8 ms/step (1.45x).
