# Plan: HuggingFace Format Export for LLaMA Models

## Background

The codebase already has a full HF→TTML import path (`safetensors_loader.py`). What's
missing is the inverse: TTML→HF export. The `llama_export.py` tool in `tools/` does
this, but only for the old msgpack checkpoint format using the old
`llama/llama/llama_block_N/...` key schema. The Python model now uses
`Llama/blocks/{i}/...` keys (as seen in `safetensors_loader.py`), so that tool cannot be
reused directly.

---

## Files to Create / Modify

| File | Action |
|------|--------|
| `sources/ttml/ttml/models/llama/hf_exporter.py` | **Create** — core export logic |
| `sources/ttml/ttml/models/llama/__init__.py` | **Modify** — add `save_to_hf_format` to `__all__` |
| `sources/ttml/ttml/trainers/sft_trainer.py` | **Modify** — add `save_hf_format` option to `SFTConfig` |
| `tools/weight-utils/tt_to_hf_export.py` | **Create** — standalone CLI tool |

---

## 1. `sources/ttml/ttml/models/llama/hf_exporter.py` — New file, core logic

This is the exact inverse of `safetensors_loader.py`.

### 1a. `_permute_proj_rows(w, n_heads)` — inverse of `_unpermute_proj_rows`

TTML stores Q/K weights in interleaved layout per head: `[0, half, 1, half+1, ...]`.
HF expects grouped layout per head: `[first_half, second_half]`.

The reshape/transpose logic already exists in `tools/weight-utils/llama_export.py` in the
`unpermute_proj()` function — reuse that exact numpy approach:

```python
def _permute_proj_rows(w: np.ndarray, n_heads: int) -> np.ndarray:
    R, C = w.shape
    D = R // n_heads
    # TTML interleaved [n_heads, D//2, 2, C] -> HF grouped [n_heads, 2, D//2, C]
    return w.reshape(n_heads, D // 2, 2, C).transpose(0, 2, 1, 3).reshape(R, C)
```

### 1b. `_from_4d_to_2d(arr, is_norm=False)` — shape conversion

```
TTML linear weight : [1, 1, rows, cols] -> HF: [rows, cols]
TTML RMSNorm gamma : [1, 1, 1,    N   ] -> HF: [N]
```

### 1c. `_build_hf_state_dict(params, config)` — parameter name mapping

| TTML parameter name | HF tensor name | Transform |
|---|---|---|
| `Llama/tok_emb/weight` | `model.embed_tokens.weight` | Trim padded rows to `vocab_size` |
| `Llama/ln_fc/gamma` | `model.norm.weight` | Flatten to 1D |
| `Llama/fc/weight` | `lm_head.weight` | Skip if `weight_tying == Enabled` |
| `Llama/blocks/{i}/attention_norm/gamma` | `model.layers.{i}.input_layernorm.weight` | Flatten to 1D |
| `Llama/blocks/{i}/mlp_norm/gamma` | `model.layers.{i}.post_attention_layernorm.weight` | Flatten to 1D |
| `Llama/blocks/{i}/attention/q_linear/weight` | `model.layers.{i}.self_attn.q_proj.weight` | `_permute_proj_rows(w, num_attention_heads)` |
| `Llama/blocks/{i}/attention/kv_linear/weight` | `model.layers.{i}.self_attn.k_proj.weight` + `...v_proj.weight` | Split along axis 0 at `num_key_value_heads * head_dim` |
| `Llama/blocks/{i}/attention/out_linear/weight` | `model.layers.{i}.self_attn.o_proj.weight` | Shape only |
| `Llama/blocks/{i}/mlp/w1/weight` | `model.layers.{i}.mlp.gate_proj.weight` | Shape only |
| `Llama/blocks/{i}/mlp/w3/weight` | `model.layers.{i}.mlp.up_proj.weight` | Shape only |
| `Llama/blocks/{i}/mlp/w2/weight` | `model.layers.{i}.mlp.down_proj.weight` | Shape only |

### 1d. `_build_hf_config_dict(config)` — generate `config.json`

All fields map 1:1 from `LlamaConfig`. `intermediate_size` when `None` is computed as
`int(8/3 * hidden_size)` rounded up to the nearest 256, matching LLaMA conventions.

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

When `LlamaRopeScalingConfig.scaling_factor != 0.0`, emit:
```json
"rope_scaling": {
  "factor": ...,
  "high_freq_factor": ...,
  "low_freq_factor": ...,
  "original_max_position_embeddings": ...,
  "rope_type": "llama3"
}
```

### 1e. `save_to_hf_format(model, output_dir, config, tokenizer_source=None)` — public API

```python
def save_to_hf_format(
    model: AbstractModuleBase,
    output_dir: str | os.PathLike,
    config: LlamaConfig,
    tokenizer_source: str | os.PathLike | None = None,
) -> None:
```

Steps:
1. Call `model.parameters()` to get the parameter dict.
2. Extract each tensor via `param.to_numpy(ttnn.DataType.FLOAT32)` (the same pattern
   used in `sft_trainer.py:_save_checkpoint`).
3. Run `_build_hf_state_dict()` to produce a `dict[str, np.ndarray]` in HF layout.
4. Write weights with `safetensors.numpy.save_file(state_dict, output_dir / "model.safetensors")`.
5. Write `config.json` from `_build_hf_config_dict()`.
6. Write `generation_config.json` with sensible defaults (`do_sample=True`, `temperature=0.6`, `top_p=0.9`).
7. If `tokenizer_source` is provided, copy `tokenizer.json`, `tokenizer_config.json`,
   and `special_tokens_map.json` from that directory.

---

## 2. `sources/ttml/ttml/models/llama/__init__.py` — Modify

Add one import and one export entry:

```python
from .hf_exporter import save_to_hf_format

__all__ = [
    ...,
    "save_to_hf_format",
]
```

---

## 3. `sources/ttml/ttml/trainers/sft_trainer.py` — Modify

### Add to `SFTConfig`:

```python
save_hf_format: bool = False
hf_tokenizer_source: Optional[str] = None  # path to directory containing HF tokenizer files
```

### Modify `_save_checkpoint`:

After writing the existing pickle checkpoint, if `self.config.save_hf_format` is `True`
and the model is a `Llama` instance, also call:

```python
hf_dir = os.path.join(self.config.checkpoint_dir, f"hf_step_{self.step}")
save_to_hf_format(
    self.model,
    hf_dir,
    self.model.config,
    tokenizer_source=self.config.hf_tokenizer_source,
)
```

This is fully additive — the pickle checkpoint is still written so training can resume.

---

## 4. `tools/weight-utils/tt_to_hf_export.py` — New standalone CLI tool

A command-line converter for post-training use (offline, no hardware required):

```
python tt_to_hf_export.py \
  --checkpoint checkpoints/step_1000.pkl \
  --model-config configs/model_configs/tinyllama.yaml \
  --output-dir ./exported_hf_model \
  --tokenizer-source /path/to/original/hf/model
```

Steps performed:
1. Load `LlamaConfig` from the YAML file.
2. Instantiate `Llama(config)`.
3. Load the pickle checkpoint into the model's parameters.
4. Call `save_to_hf_format()`.

---

## Edge Cases

| Case | Handling |
|------|---------|
| **Weight tying** | When `weight_tying == WeightTyingType.Enabled`, export only `model.embed_tokens.weight` from `tok_emb`. Skip `lm_head.weight` in the state dict. Set `tie_word_embeddings: true` in `config.json`. HF `transformers` will tie the weights on load. |
| **Vocab padding** | TTML pads embedding rows to a multiple of 32. Trim to `config.vocab_size` before writing. |
| **`intermediate_size` is None** | Compute `int(8/3 * hidden_size)` rounded up to nearest 256 for `config.json`. |
| **Tensor extraction** | Use `param.to_numpy(ttnn.DataType.FLOAT32)` (same as `sft_trainer.py`). If the param has a `.tensor` attribute (wrapped `Parameter`), access `.tensor` first. |
| **Distributed models** | The single-device Python `Llama` class only. The distributed `models/distributed/llama.*` has sharded weights and is out of scope for this plan. |

---

## What Can Be Reused As-Is

| Existing code | Reuse |
|---|---|
| `safetensors_loader.py:_unpermute_proj_rows()` | Mirror its logic in `_permute_proj_rows()`. The numpy reshape/transpose in `llama_export.py:unpermute_proj()` is the exact inverse and can be copied verbatim. |
| `safetensors_loader.py:_to_bf16_4d()` | The inverse `_from_4d_to_2d()` squeezes dims 0 and 1 and optionally flattens for norms. |
| `sft_trainer.py:_save_checkpoint` pattern | `tensor.to_numpy(ttnn.DataType.FLOAT32)` is the correct way to extract numpy arrays from TTML tensors. |
| `LlamaConfig` dataclass | All fields map 1:1 to HF `config.json`. No new config schema needed. |
| `safetensors.numpy.save_file` | Already a dependency (used by the loader). No new packages needed. |

---

## Testing & Verification

The goal is to confirm that a round-trip HF → TTML → HF produces weights identical (or
numerically equivalent) to the originals, and that a `transformers` pipeline can load and
run the exported model.

### Step 1 — Round-trip weight fidelity (unit test)

**Location:** `tests/python/test_hf_exporter.py`

Using TinyLlama (`TinyLlama/TinyLlama_v1.1`) as the known-good reference because its
weights are small enough to hold in CPU memory easily.

```
HF weights  -->  load_from_safetensors()  -->  TTML model
                                                    |
                                          save_to_hf_format()
                                                    |
                                           exported/ dir
                                                    |
                                    load exported safetensors as numpy
                                                    |
                                   compare vs original HF safetensors
```

Assertions:
- `config.json` fields match HF original (hidden_size, num_heads, vocab_size, etc.)
- Every tensor in the exported `model.safetensors` is present in the original HF file.
- Max absolute difference (`np.max(np.abs(original - exported))`) is below `1e-3` for
  bfloat16 precision. This threshold accounts for the TTML bfloat16 TILE layout round-trip.
- `model.embed_tokens.weight.shape == (vocab_size, hidden_size)` — padding removed.
- `k_proj.weight.shape == (num_kv_heads * head_dim, hidden_size)` — correct split.

### Step 2 — Verify Q/K permutation is its own inverse

Isolated unit test with a small synthetic weight matrix:

```python
w = np.random.randn(num_heads * head_dim, hidden_size).astype(np.float32)
w_unpermuted = _unpermute_proj_rows(w, num_heads)   # HF -> TTML
w_repermuted = _permute_proj_rows(w_unpermuted, num_heads)  # TTML -> HF
assert np.allclose(w, w_repermuted, atol=1e-6)
```

This test is fast (CPU only) and doesn't require hardware.

### Step 3 — Verify KV split is the inverse of KV concatenation

```python
k = np.random.randn(num_kv_heads * head_dim, hidden_size).astype(np.float32)
v = np.random.randn(num_kv_heads * head_dim, hidden_size).astype(np.float32)
kv_concat = np.concatenate([k, v], axis=0)           # TTML representation
k_split, v_split = np.split(kv_concat, 2, axis=0)    # export split
assert np.allclose(k, k_split, atol=1e-6)
assert np.allclose(v, v_split, atol=1e-6)
```

### Step 4 — HF `transformers` end-to-end load test

After exporting, load with `transformers` and run a forward pass:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
import torch

model = AutoModelForCausalLM.from_pretrained("./exported/", torch_dtype=torch.bfloat16)
tok = AutoTokenizer.from_pretrained("./exported/")

inputs = tok("Hello, world!", return_tensors="pt")
with torch.no_grad():
    out = model(**inputs)
assert out.logits.shape == (1, inputs["input_ids"].shape[1], config.vocab_size)
```

This catches missing keys in `config.json`, wrong architecture name, and tokenizer
incompatibilities.

### Step 5 — Logit agreement test (gold-standard)

This is the strongest test: load the original HF model and the exported model, run both
on the same prompt, and compare logits.

```python
original = AutoModelForCausalLM.from_pretrained("TinyLlama/TinyLlama_v1.1", torch_dtype=torch.bfloat16)
exported = AutoModelForCausalLM.from_pretrained("./exported/", torch_dtype=torch.bfloat16)

with torch.no_grad():
    logits_orig = original(**inputs).logits
    logits_exp  = exported(**inputs).logits

# Expect very close agreement — only bfloat16 round-trip error
max_diff = (logits_orig - logits_exp).abs().max().item()
assert max_diff < 0.05, f"Logit max diff too large: {max_diff}"
```

Acceptable threshold is ~0.05 in bfloat16 (the two round-trips through bf16 TILE layout
can introduce small numerical drift).

### Step 6 — SFT trainer integration test

Verify that `save_hf_format=True` in `SFTConfig` actually writes a loadable HF checkpoint
during a short training run:

```python
config = SFTConfig(
    ...,
    max_steps=2,
    checkpoint_interval=1,
    checkpoint_dir="./test_ckpts",
    save_hf_format=True,
    hf_tokenizer_source="/path/to/tinyllama",
)
trainer = SFTTrainer(model, config, ...)
trainer.train()

# Verify both checkpoint types exist
assert os.path.exists("./test_ckpts/step_1.pkl")
assert os.path.exists("./test_ckpts/hf_step_1/model.safetensors")
assert os.path.exists("./test_ckpts/hf_step_1/config.json")

# Verify the HF checkpoint loads
AutoModelForCausalLM.from_pretrained("./test_ckpts/hf_step_1/")
```

### Step 7 — CLI tool smoke test

```bash
python tools/weight-utils/tt_to_hf_export.py \
  --checkpoint test_ckpts/step_1.pkl \
  --model-config configs/model_configs/tinyllama.yaml \
  --output-dir /tmp/tt_to_hf_out \
  --tokenizer-source /path/to/tinyllama

# Check outputs
ls /tmp/tt_to_hf_out/
# Expected: model.safetensors config.json generation_config.json tokenizer*.json

python -c "
from transformers import AutoModelForCausalLM
m = AutoModelForCausalLM.from_pretrained('/tmp/tt_to_hf_out/')
print('Loaded OK, params:', sum(p.numel() for p in m.parameters()))
"
```

---

## Distributed Model Support

The distributed model (`DistributedLlama` in `models/distributed/llama.*`) uses
Megatron-style tensor parallelism. Weights are sharded across TP ranks. Exporting to HF
format requires gathering the shards first, but the rest of the export logic is identical
to the single-device path once that is done.

### How weights are sharded

From `modules/distributed/linear.hpp`, there are two linear layer types:

| Layer type | Which LLaMA weights | Shard axis | Gather axis |
|---|---|---|---|
| `ColumnParallelLinear` | q_linear, kv_linear, gate_proj (w1), up_proj (w3) | Output dim (rows) | `axis=0` |
| `RowParallelLinear` | out_linear, down_proj (w2) | Input dim (cols) | `axis=1` |
| Replicated (not sharded) | RMSNorm gamma, embeddings (vocab-parallel is optional) | — | No gather needed |

Each rank holds a slice of shape `[full_rows / tp_degree, full_cols]` (column-parallel)
or `[full_rows, full_cols / tp_degree]` (row-parallel). Gathering means concatenating
the numpy slices from all ranks.

### What needs to be added

**1. Gather utility: `_gather_tp_weight(shards, layer_type)`**

```python
def _gather_tp_weight(shards: list[np.ndarray], is_column_parallel: bool) -> np.ndarray:
    axis = 0 if is_column_parallel else 1
    return np.concatenate(shards, axis=axis)
```

`shards` is a list of numpy arrays, one per TP rank, already extracted via
`to_numpy(ttnn.DataType.FLOAT32)` and squeezed to 2D.

**2. Multi-rank parameter extraction**

The exporter needs a list of `DistributedLlama` model instances (one per rank) or a way
to access each rank's shard of every parameter. The simplest interface:

```python
def save_distributed_to_hf_format(
    models: list[AbstractModuleBase],   # one model per TP rank
    output_dir: str | os.PathLike,
    config: LlamaConfig,
    tokenizer_source: str | os.PathLike | None = None,
) -> None:
```

All `models[i].parameters()` are iterated in lock-step and the shards for each parameter
are concatenated with the appropriate axis before passing to `_build_hf_state_dict`.

**3. Hardcoded sharding map for LLaMA**

Because the TP sharding pattern for LLaMA is fixed (defined by `DistributedGroupedQueryAttention`
and `DistributedLlamaMLP`), the gather axis per parameter name can be hardcoded:

```python
_COLUMN_PARALLEL_SUFFIXES = {
    "attention/q_linear/weight",
    "attention/kv_linear/weight",
    "mlp/w1/weight",   # gate_proj
    "mlp/w3/weight",   # up_proj
}
_ROW_PARALLEL_SUFFIXES = {
    "attention/out_linear/weight",
    "mlp/w2/weight",   # down_proj
}
# Everything else (norms, embeddings) is replicated — take from rank 0 only
```

**4. Single-writer output**

Only rank 0 should write the output files. The function can accept a `rank: int = 0`
parameter and early-return on non-zero ranks, or the caller can guard it.

### Q/K permutation with TP

The Q projection is column-parallel: each rank holds `(num_heads / tp_degree)` heads.
`_permute_proj_rows` is per-head, so it works correctly on the shard *before* or *after*
gathering — but it is simpler and less error-prone to **gather first, then permute** on
the full weight. The same applies to K inside kv_linear.

### What does NOT change

After the gather step, the gathered weights have the same shape as single-device weights.
All of the following reuse the single-device path unchanged:
- `_permute_proj_rows` for Q/K
- KV split logic
- `_from_4d_to_2d` shape conversion
- `_build_hf_config_dict`
- Safetensors file writing
- Tokenizer copying

### Testing distributed export

**Step D1 — Shape correctness after gather**

Given `tp_degree=2`, verify that gathered weight shapes match the single-device model:

```python
single_model = Llama(config)
dist_models = [DistributedLlama(config) for _ in range(tp_degree)]
# ... load same weights split across dist_models ...

for name, param in single_model.parameters().items():
    single_arr = param.to_numpy(ttnn.DataType.FLOAT32).squeeze()
    shards = [dist_models[r].parameters()[name].to_numpy(...).squeeze() for r in range(tp_degree)]
    gathered = _gather_tp_weight(shards, is_column_parallel=name in _COLUMN_PARALLEL_SUFFIXES)
    assert gathered.shape == single_arr.shape, f"Shape mismatch for {name}"
```

**Step D2 — Numerical equivalence with single-device export**

Load the same HF checkpoint into both a `Llama` and a `DistributedLlama` (with `tp=1`
as a degenerate case), export both, and diff the resulting safetensors files:

```python
# tp=1 distributed export should be identical to single-device export
assert np.allclose(single_export[key], dist_export[key], atol=1e-5)
```

**Step D3 — Logit agreement via `transformers`**

Same as Step 5 in the single-device testing section — compare logits from the original
HF model against the distributed-exported model. The logit threshold is the same (`< 0.05`)
since the only error source is bf16 round-tripping.
