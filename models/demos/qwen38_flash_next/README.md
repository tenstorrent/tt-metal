<!-- template-version: 4 -->

# Qwen3.8-Flash-Next

Qwen3.8-Flash-Next (`model_type: qwen4_exp`) is a hybrid Gated DeltaNet / gated full-attention model with a 512-expert sparse MoE in every layer. On top of the Qwen3.5/3.6 skeleton it adds four parallel residual streams (hyper-connections), a hashed n-gram embedding injected in one layer (PLE), a sparse-attention indexer (QSA) on the full-attention layers, and a sigmoid GDN output gate. This directory implements text-only inference on a Blackhole Galaxy (32 × P150) with TT-NN, reusing the GDN and attention blocks of [`models/demos/blackhole/qwen36`](../blackhole/qwen36).

**Status: bring-up in progress.** The building blocks below are implemented and tested against the HF reference. The full model, the demo and the serving integration are not done yet.

## Variants

| Variant | HuggingFace card |
|---|---|
| Qwen3.8-Flash-Next | [Qwen/Qwen3.8-Flash-Next](https://huggingface.co/Qwen/Qwen3.8-Flash-Next) |

## Tested Configurations

No CI configuration yet. The tests below pass with random weights, the block tests on a 32-chip Blackhole Galaxy simulator (ttsim v1.10.9) and the decoder layer tests on a 32-chip Blackhole Galaxy:

| Test | Mesh | Result |
|---|---|---|
| TP-axis all-reduce / all-gather | 8×4 | exact match |
| MoE dispatch / combine (512 experts, top-10) | 8×4 | exact match |
| GDN prefill (128 tokens), 2D TP | 8×4 | PCC ≥ 0.99 vs HF |
| MoE router (64 experts, 32 tokens) | 8×4 | same experts and weights as HF |
| Full MoE block (64 experts, 32 tokens) | 8×4 | PCC ≥ 0.99 vs a torch transcription of the HF block |
| Hyper-connections + final mixer (17, 32, 100, 128 tokens) | 8×4 | PCC ≥ 0.999 vs HF |
| Attention prefill, 2D TP | 8×4 | hardware only [^attn] |
| Decoder layer 0: GDN + hyper-connections + MoE (64 experts), prefill 128 tokens + 3 decode steps | 8×4 | PCC ≥ 0.99 vs HF (residual 0.999997, GDN ≥ 0.9997, MoE ≥ 0.9998) |
| Decoder layer 3: gated attention + hyper-connections + MoE (64 experts), prefill 64 tokens + 3 decode steps | 8×4 | PCC ≥ 0.99 vs HF (residual ≥ 0.999997, attention ≥ 0.9994, MoE ≥ 0.9998); hardware only [^attn] |
| Decoder layer 1: PLE + GDN + hyper-connections + MoE (64 experts), prefill 128 tokens + 3 decode steps | 8×4 | PCC ≥ 0.99 vs HF (residual ≥ 0.99997, GDN ≥ 0.9996, MoE ≥ 0.9996) |

## Code Support Matrix

What the *code* in this directory supports, independent of what CI exercises.

Legend: 🟢 fully supported · 🟡 supported with known issues / limitations · 🔴 not supported · — not applicable

| Component | Galaxy (8×4 logical mesh on the 4×8 torus) |
|---|:-:|
| Config and per-layer streaming weight loading | 🟢 |
| Gated DeltaNet (sigmoid gate), 2D TP | 🟢 |
| Gated full attention, 2D TP | 🟡 [^qsa] [^attn] |
| Expert-parallel MoE + shared expert | 🟢 |
| Hyper-connections | 🟢 |
| N-gram embedding + PLE | 🟡 [^ple] |
| Decoder layer (PLE + hyper-connections + GDN / attention + MoE) | 🟡 [^layer] |
| YaRN 1M context | 🔴 |
| Full model / demo / vLLM serving | 🔴 |

[^attn]: Implemented; not testable on the simulator: the SDPA kernel packs with L1 accumulation in its softmax row reductions regardless of the compute config, which ttsim does not model (`Disable_pack_zero_flags`). The attention tests are skipped there.
[^layer]: `tt/decoder_layer.py` (`Qwen38FlashNextDecoderLayer`). Attention layers need `max_seq_len` ≤ the QSA indexer budget [^qsa].
[^ple]: One user per mesh row (`max_batch_size` 1). Tested inside the decoder layer (layer 1), with a small random n-gram table instead of the real one.
[^qsa]: Without the QSA indexer, which is exact for contexts up to 2048 tokens (the indexer keeps every token below its budget).

## Prerequisites

- Cloned [tt-metal](https://github.com/tenstorrent/tt-metal) with submodules.
- TT-Metalium / TT-NN installed: see [INSTALLING.md](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md).
- transformers with `qwen4_exp` (the HF reference the tests compare against). It is not in a release yet, so install it from main (tt-metal uses [`uv`](https://docs.astral.sh/uv/)):
  ```
  uv pip install -r models/demos/qwen38_flash_next/requirements.txt
  ```
- HuggingFace access, or `HF_HOME` populated and `HF_HUB_OFFLINE=1`. The tests read only the config and tokenizer (~23 MB), not the weights.

## How to Run

### Host tests (no device)

```bash
pytest models/demos/qwen38_flash_next/tests/test_weight_loading.py
```

### Block tests on a Blackhole Galaxy (8×4)

`TT_MESH_GRAPH_DESC_PATH` defaults to the 4×8 torus descriptor (`single_bh_galaxy_torus_xy_graph_descriptor.textproto`). The tests are skipped on systems with fewer than 32 chips.

```bash
pytest models/demos/qwen38_flash_next/tests/test_galaxy_collectives.py
pytest models/demos/qwen38_flash_next/tests/test_galaxy_gdn_attention.py
pytest models/demos/qwen38_flash_next/tests/test_galaxy_moe.py
pytest models/demos/qwen38_flash_next/tests/test_galaxy_decoder_layer.py
```

## Details

- **Entry points:** none yet. `tt/decoder_layer.py` (`Qwen38FlashNextDecoderLayer`) assembles one decoder layer from the building blocks: `tt/moe.py` (`Qwen38MoE`) and the qwen36 TP blocks `TPGatedDeltaNet` / `TPAttention`, configured by `tt/model_config.py` (`Qwen38FlashNextModelArgs`).
- **Parallelism (logical mesh 8×4):** tensor parallel 4 along mesh axis 1 for GDN, attention and the shared expert. Data parallel 8 along axis 0, where each row serves its own users. Routed experts are expert parallel over all 32 chips, with dispatch/combine along axis 0 and one all-reduce along axis 1.
- **Weights:** read straight from safetensors, never through the HF model. `Qwen38FlashNextModelArgs.checkpoint()` streams them layer by layer: `layer(i)` and `globals()` are lazy (a tensor is read only when looked up), and `ngram_table()` reads n-gram rows through a memory map instead of loading the 102 GB table. A hub id is snapshotted without weights; shards are downloaded on demand. `load_state_dict()` loads the first `n_layers` eagerly, for small runs.
- **Architecture:**
  - 48 layers: 3 Gated DeltaNet layers per gated full-attention layer.
  - GDN output gate `sigmoid` (`output_gate_type`).
  - 24 query / 2 KV heads, head dim 256, partial RoPE (0.25) with text-only M-RoPE. KV heads are replicated to one per TP device.
  - MoE: 512 experts, top-10, softmax router with renormalised weights, sigmoid-gated shared expert.
- **Tests:** compare every chip's output against the official HF `qwen4_exp` modules (`tests/hf_reference.py`) with seeded bf16 random weights. Each mesh row gets its own input.

## Notes

- Device weights are cached under `$TT_CACHE_PATH/BHGLX/tensor_cache_bfp8_mesh8x4/layers.<i>/` (`args.layer_cache_dir(i)`). Once cached, the MoE loads its weights from the cache without reading the experts from the checkpoint.
