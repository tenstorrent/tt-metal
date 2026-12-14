# Plan: HuggingFace Format Export for LLaMA 8B (PP MVP)

## Background

The codebase has a full HF→TTML import path (`load_from_safetensors` on
`BaseTransformer`). What's missing is the inverse: TTML→HF export.

**Primary target: LLaMA 8B PP pretraining.** This runs as
`PipelineParallelLlama` (C++) across 4 ranks (8 blocks per rank). Each rank
saves its own pkl checkpoint. The exporter must merge those pkl files offline
(no hardware required) and produce a HF-loadable directory.

The `llama_export.py` tool in `tools/` does something similar but targets the
old msgpack format and old `llama/llama/llama_block_N/...` key schema. It
cannot be reused directly.

---

## Model and config taxonomy

### Parameter key schemas

`PipelineParallelLlama` (C++) uses:

```
# Rank 0 only
pipeline_parallel_llama/tok_emb/weight
# All ranks (each holds its assigned block slice)
pipeline_parallel_llama/llama_block_{i}/attention_norm/gamma
pipeline_parallel_llama/llama_block_{i}/mlp_norm/gamma
pipeline_parallel_llama/llama_block_{i}/attention/q_linear/weight
pipeline_parallel_llama/llama_block_{i}/attention/kv_linear/weight
pipeline_parallel_llama/llama_block_{i}/attention/out_linear/weight
pipeline_parallel_llama/llama_block_{i}/mlp/w1/weight
pipeline_parallel_llama/llama_block_{i}/mlp/w2/weight
pipeline_parallel_llama/llama_block_{i}/mlp/w3/weight
# Last rank only
pipeline_parallel_llama/ln_fc/gamma
pipeline_parallel_llama/fc/weight
```

Other model classes use different prefixes / block names but are out of scope:

| Model class | Root prefix | Block name |
|---|---|---|
| `PipelineParallelLlama` (C++) | `pipeline_parallel_llama` | `llama_block_{i}` |
| `CppLlama` (C++) | `llama` | `llama_block_{i}` |
| Python `Llama` | `Llama` | `blocks/{i}` |

### `CppLlamaConfig` fields vs HF `config.json`

The PP model is configured with `CppLlamaConfig` (C++ nanobind), which uses
different field names than the Python `LlamaConfig` dataclass:

| `CppLlamaConfig` field | HF `config.json` key |
|---|---|
| `num_heads` | `num_attention_heads` |
| `num_groups` | `num_key_value_heads` |
| `embedding_dim` | `hidden_size` |
| `intermediate_dim` | `intermediate_size` |
| `num_blocks` | `num_hidden_layers` |
| `vocab_size` | `vocab_size` |
| `max_sequence_length` | `max_position_embeddings` |
| `theta` | `rope_theta` |
| `scaling_factor` | `rope_scaling.factor` |
| `high_freq_factor` | `rope_scaling.high_freq_factor` |
| `low_freq_factor` | `rope_scaling.low_freq_factor` |
| `original_context_length` | `rope_scaling.original_max_position_embeddings` |

**LLaMA 8B values** (from `configs/model_configs/llama8b.yaml`):
`num_heads=32`, `num_groups=8`, `embedding_dim=4096`, `intermediate_dim=14336`,
`num_blocks=32`, `vocab_size=128000`, `max_sequence_length=2048`,
`theta=500000.0`.

`vocab_size=128000` is already divisible by 32 (4000×32), so embedding trimming
is a no-op for 8B. The trim logic remains correct for other models.

KV split point for 8B: `8 KV heads × (4096/32 head_dim) = 1024` rows →
`k_proj [1024, 4096]`, `v_proj [1024, 4096]`.

---

## Files to create / modify

| File | Action |
|------|--------|
| `sources/ttml/ttml/models/llama/hf_exporter.py` | **Create** — core export logic |
| `sources/ttml/ttml/models/llama/__init__.py` | **Modify** — add `save_to_hf_format` to `__all__` |
| `tools/weight-utils/tt_to_hf_export.py` | **Create** — standalone CLI (primary deliverable) |
| `sources/examples/python/multihost/pipeline_parallel_training/trainer.py` | **Modify** — add per-rank checkpoint saving |

`sft_trainer.py` integration is lower priority (single-device fine-tuning, not
PP pretraining) and is deferred.

---

## 1. `hf_exporter.py` — core logic

### 1a. `_permute_proj_rows(w, n_heads)` — inverse of `_unpermute_proj_rows`

TTML interleaves Q/K rows per head: `[0, half, 1, half+1, ...]`.
HF expects grouped: `[first_half, second_half]`.

```python
def _permute_proj_rows(w: np.ndarray, n_heads: int) -> np.ndarray:
    R, C = w.shape
    D = R // n_heads
    return w.reshape(n_heads, D // 2, 2, C).transpose(0, 2, 1, 3).reshape(R, C)
```

This is the exact inverse of `_unpermute_proj_rows` in `safetensors_loader.py`.

### 1b. `_from_4d_to_2d(arr, is_norm=False)`

```
[1, 1, R, C] -> [R, C]   (linear weights)
[1, 1, 1, N] -> [N]      (RMSNorm gamma, when is_norm=True)
```

### 1c. `_normalize_config(config) -> dict`

Accepts either `CppLlamaConfig` or Python `LlamaConfig` and returns a plain dict
with canonical names. Detected by presence of `num_heads` attribute (C++) vs
`num_attention_heads` (Python). Also normalizes `rope_scaling` into a sub-dict or
`None`.

### 1d. `_build_hf_state_dict(params, cfg) -> dict[str, np.ndarray]`

`params`: `dict[str, np.ndarray]` squeezed to 2D/1D. All ranks' keys merged.
`cfg`: normalized config dict from `_normalize_config`.

Prefix-agnostic matching: detect prefix from keys at runtime (supports
`pipeline_parallel_llama/`, `llama/`, `Llama/`). Block matching handles both
`llama_block_{i}` (C++) and `blocks/{i}` (Python).

| Source key (suffix) | HF tensor name | Transform |
|---|---|---|
| `tok_emb/weight` | `model.embed_tokens.weight` | Trim to `vocab_size` rows |
| `ln_fc/gamma` | `model.norm.weight` | Already 1D after `_from_4d_to_2d` |
| `fc/weight` | `lm_head.weight` | Skip if `weight_tying` |
| `…block_{i}/attention_norm/gamma` | `model.layers.{i}.input_layernorm.weight` | 1D |
| `…block_{i}/mlp_norm/gamma` | `model.layers.{i}.post_attention_layernorm.weight` | 1D |
| `…block_{i}/attention/q_linear/weight` | `model.layers.{i}.self_attn.q_proj.weight` | `_permute_proj_rows(w, num_attention_heads)` |
| `…block_{i}/attention/kv_linear/weight` | `k_proj.weight` + `v_proj.weight` | Split axis 0 at `num_key_value_heads * head_dim` |
| `…block_{i}/attention/out_linear/weight` | `self_attn.o_proj.weight` | shape only |
| `…block_{i}/mlp/w1/weight` | `mlp.gate_proj.weight` | shape only |
| `…block_{i}/mlp/w3/weight` | `mlp.up_proj.weight` | shape only |
| `…block_{i}/mlp/w2/weight` | `mlp.down_proj.weight` | shape only |

### 1e. `_build_hf_config_dict(cfg) -> dict`

```json
{
  "architectures": ["LlamaForCausalLM"],
  "model_type": "llama",
  "hidden_size": ...,
  "intermediate_size": ...,
  "num_hidden_layers": ...,
  "num_attention_heads": ...,
  "num_key_value_heads": ...,
  "vocab_size": ...,
  "max_position_embeddings": ...,
  "rope_theta": ...,
  "rope_scaling": null,
  "tie_word_embeddings": false,
  "torch_dtype": "bfloat16",
  "transformers_version": "4.40.0"
}
```

`intermediate_size` when `None`: `int(8/3 * hidden_size)` rounded up to nearest 256.

When `rope_scaling` is not `None`, emit:
```json
"rope_scaling": {
  "factor": ...,
  "high_freq_factor": ...,
  "low_freq_factor": ...,
  "original_max_position_embeddings": ...,
  "rope_type": "llama3"
}
```

### 1f. `save_to_hf_format(merged_params, output_dir, config, tokenizer_source=None)`

```python
def save_to_hf_format(
    merged_params: dict[str, np.ndarray],   # all ranks merged, numpy float32
    output_dir: str | os.PathLike,
    config,                                  # CppLlamaConfig or Python LlamaConfig
    tokenizer_source: str | os.PathLike | None = None,
) -> None:
```

`merged_params` is already in numpy — extraction from live tensors and rank
merging happens in the caller (CLI or trainer). This keeps the function
hardware-free and independently testable.

Steps:
1. `cfg = _normalize_config(config)`
2. Squeeze each array via `_from_4d_to_2d`
3. `state_dict = _build_hf_state_dict(params, cfg)`
4. `safetensors.numpy.save_file(state_dict, output_dir / "model.safetensors")`
5. Write `config.json` from `_build_hf_config_dict(cfg)`
6. Write `generation_config.json`: `{"do_sample": true, "temperature": 0.6, "top_p": 0.9}`
7. If `tokenizer_source`: copy `tokenizer.json`, `tokenizer_config.json`, `special_tokens_map.json`

---

## 2. `__init__.py` — Modify

```python
from .hf_exporter import save_to_hf_format

__all__ = [..., "save_to_hf_format"]
```

---

## 3. Add checkpoint saving to PP training loop

`sources/examples/python/multihost/pipeline_parallel_training/trainer.py`
currently has no checkpoint saving. Add:

```python
def save_checkpoint(model, step: int, checkpoint_dir: str, rank: int) -> None:
    import pickle, os
    os.makedirs(checkpoint_dir, exist_ok=True)
    path = os.path.join(checkpoint_dir, f"step_{step}_rank_{rank}.pkl")
    state = {}
    for name, param in model.parameters().items():
        state[name] = param.to_numpy(ttnn.DataType.FLOAT32)
    with open(path, "wb") as f:
        pickle.dump({"step": step, "rank": rank, "model_state": state}, f)
```

Convention: `checkpoint_dir/step_{step}_rank_{rank}.pkl`. All ranks save
independently; the exporter merges them offline.

Call this in the training loop whenever `step % save_interval == 0`.

---

## 4. `tools/weight-utils/tt_to_hf_export.py` — CLI tool

```
python tt_to_hf_export.py \
  --checkpoint-dir ./checkpoints/step_5000 \
  --model-config configs/model_configs/llama8b.yaml \
  --output-dir ./exported_hf_model \
  --tokenizer-source /path/to/original/hf/model
```

`--checkpoint-dir` scans for `step_*_rank_*.pkl` files. Alternatively,
`--checkpoint` (repeatable) accepts explicit per-rank pkl paths.

Steps:
1. Parse `transformer_config` section from YAML to build a config namespace.
2. Load each rank pkl: `state = pickle.load(f)["model_state"]`.
3. Merge all rank state dicts (PP ranks own disjoint keys — no conflicts for
   PP-only runs).
4. For PP+TP: gather TP shards using the hardcoded sharding map below.
5. `save_to_hf_format(merged_params, output_dir, config, tokenizer_source)`.

### TP gather (PP+TP, deferred until needed)

```python
_COLUMN_PARALLEL_SUFFIXES = {
    "attention/q_linear/weight",
    "attention/kv_linear/weight",
    "mlp/w1/weight",
    "mlp/w3/weight",
}
_ROW_PARALLEL_SUFFIXES = {
    "attention/out_linear/weight",
    "mlp/w2/weight",
}
# Everything else (norms, embeddings) — replicated, take shard 0
```

Column-parallel: `np.concatenate(shards, axis=0)`.
Row-parallel: `np.concatenate(shards, axis=1)`.

For the initial 8B E2E test (PP4, TP1), TP gathering is a no-op.

---

## Edge cases

| Case | Handling |
|------|---------|
| **Weight tying** | Skip `lm_head.weight`; set `tie_word_embeddings: true` in config.json |
| **Vocab padding** | Trim embedding rows to `vocab_size`. For LLaMA 8B (128000 = 32×4000) this is a no-op |
| **`intermediate_size` is None** | `int(8/3 * hidden_size)` rounded up to nearest 256 |
| **4D tensors** | Squeeze `[1,1,R,C]→[R,C]` before transforms |
| **PP rank merging** | Disjoint keys — simple dict update, no conflict handling needed |
| **PP+TP** | Gather TP shards first, then treat as single-device |

---

## Testing & verification

### Step 1 — Q/K permutation round-trip (CPU only, no hardware)

```python
w = np.random.randn(num_heads * head_dim, hidden).astype(np.float32)
assert np.allclose(w, _permute_proj_rows(_unpermute_proj_rows(w, num_heads), num_heads), atol=1e-6)
```

### Step 2 — KV split round-trip (CPU only)

```python
k, v = np.random.randn(...), np.random.randn(...)
kv = np.concatenate([k, v], axis=0)
k2, v2 = np.split(kv, 2, axis=0)
assert np.allclose(k, k2) and np.allclose(v, v2)
```

### Step 3 — LLaMA 8B shape correctness (CPU only, synthetic weights)

Build a synthetic `merged_params` in PP key schema with correct shapes for 8B,
call `_build_hf_state_dict`, verify:
- `model.embed_tokens.weight` → `(128000, 4096)`
- `model.layers.0.self_attn.q_proj.weight` → `(4096, 4096)`
- `model.layers.0.self_attn.k_proj.weight` → `(1024, 4096)`
- `model.layers.0.self_attn.v_proj.weight` → `(1024, 4096)`
- `model.layers.0.mlp.gate_proj.weight` → `(14336, 4096)`

### Step 4 — Round-trip fidelity with TinyLlama (requires hardware)

```
HF TinyLlama → load_from_safetensors() → TTML model → save_to_hf_format() → exported/
compare exported vs original: max abs diff < 0.01
```

Implemented in `tests/python/test_hf_exporter.py` (`TestRoundTripFidelity`). Run with:

```bash
export TINYLLAMA_HF_DIR=/path/to/tinyllama/snapshot
python -m pytest tt-train/tests/python/test_hf_exporter.py -v
```

### Step 5 — HF `transformers` load + forward pass

```python
model = AutoModelForCausalLM.from_pretrained("./exported/", torch_dtype=torch.bfloat16)
out = model(**tok("Hello!", return_tensors="pt"))
assert out.logits.shape[-1] == vocab_size
```

### Step 6 — Logit agreement (TinyLlama gold standard)

```python
max_diff = (original(**inputs).logits - exported(**inputs).logits).abs().max().item()
assert max_diff < 0.05
```

### Step 7 — CLI smoke test with real LLaMA 8B checkpoint

```bash
python tools/weight-utils/tt_to_hf_export.py \
  --checkpoint-dir ./checkpoints/step_5000 \
  --model-config configs/model_configs/llama8b.yaml \
  --output-dir /tmp/llama8b_hf \
  --tokenizer-source /path/to/llama8b_hf

python -c "
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained('/tmp/llama8b_hf/')
print('params:', sum(p.numel() for p in m.parameters()))
"
```

---

## Implementation order

1. ✅ `hf_exporter.py` — core logic; Steps 1–3 pass without hardware
2. ✅ `__init__.py` update — `save_to_hf_format` added to `__all__`
3. ✅ `tt_to_hf_export.py` CLI — merges rank pkls, calls exporter
4. ✅ Checkpoint saving in `trainer.py` — enables the full E2E flow
5. ✅ `tests/python/test_hf_exporter.py` — Steps 1–4 passing (TinyLlama round-trip verified on hardware)
6. ✅ Steps 5–6 tests added (`test_transformers_load_and_forward`, `test_logit_agreement`) ← requires `TINYLLAMA_HF_DIR` + device
7. ⬜ Step 7 — CLI smoke test with real LLaMA 8B checkpoint (manual) ← **next**

---

## Out of scope (for now)

- `sft_trainer.py` `save_hf_format` integration
- `DistributedLlama` TP-only export
- Python `Llama` class export
