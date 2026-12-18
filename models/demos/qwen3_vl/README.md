# Qwen3-VL

## Introduction
This codebase includes the Qwen3 family of models and currently supports the model variants:
- Qwen3-VL-32B: [Qwen/Qwen3-VL-32B](https://huggingface.co/Qwen/Qwen3-VL-32B-Instruct)

## Prerequisites
- Cloned [tt-metal repository](https://github.com/tenstorrent/tt-metal) for source code
- Installed: [TT-Metalium™ / TT-NN™](https://github.com/tenstorrent/tt-metal/blob/main/INSTALLING.md)
- Install additional python dependencies:

```
pip install -r models/demos/qwen3_vl/requirements.txt
```

## How to Run
For a single user example:
```
MESH_DEVICE=<device_name> HF_MODEL=<model_name> pytest models/demos/qwen3_vl/demo/demo.py -k 'batch-1'
```

**Notes:**
- `<model_name>` is the HuggingFace model repo string, e.g. `Qwen/Qwen3-VL-3B-Instruct`
- `<device_name>` is the TT device string, e.g. `N150`, `N300`, `T3K`, `P150`
- `-k` is the pytest filter; to run a specific test, use `-k <test_name>`; additional test names are listed in `models/demos/qwen3_vl/demo/demo.py`
- different model variants are supported on different devices:

| Model Variant      | `<model_name>` (HF_MODEL)                   | `<device_name>` (MESH_DEVICE) |
|--------------------|---------------------------------------------|-------------------------------|
| Qwen3-VL-32B     | Qwen/Qwen3-VL-32B-Instruct                | `T3K`                         |
| Qwen3-VL-4B      | Qwen/Qwen3-VL-4B-Instruct                 | `N150`, `P150`                |

## vLLM sampling

Qwen3-VL uses CPU sampling by default. For Qwen3-VL-32B on T3K with 32 slots, set `tt.sample_on_device_mode` to `"decode_only"` in vLLM's additional configuration to sample decode tokens on the device. Prefill returns logits. The paired plugin sends per-row `min_p` to the device on ordinary decode. Structured output keeps the batch on the CPU. The loader rejects `"all"` and device requests that would need the legacy bounded sampler. Qwen3-VL keeps synchronous scheduling and reloads the next token from the host on every step.

## Details
- On the first execution of each model, TTNN will create weight cache files for that model, to speed up future runs.
These cache files only need to be created once for each model and each weight (i.e. new finetuned weights will need to be cached) and will be stored accordingly to the machine you are running the models.
