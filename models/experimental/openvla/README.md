# OpenVLA - Vision-Language-Action Model

OpenVLA (Open Vision-Language-Action) is a 7B parameter vision-language-action model for robot manipulation tasks.
This implementation supports N150/P150 and N300 (2 devices).

## Model Architecture

OpenVLA combines:
- **DINOv2** (ViT-L/14): Self-supervised vision transformer for visual features
- **SigLIP** (ViT-SO400M/14): Contrastive vision-language model for semantic features
- **LLaMA-2-7B**: Language model backbone for action prediction
- **Projector**: Linear layers to project visual features to LLM space

## Supported Hardware

| Device | Configuration | Precision |
|--------|--------------|-----------|
| P150/N150 | 1 device | Default Performance Mode |
| N300 | 2 devices (1x2 mesh) | BF16 attention, BFP8 FFN |
| T3K | 8 devices | Full BF16 |

## Usage

### Prerequisites

1. Download OpenVLA weights from HuggingFace:
```bash
# Default: downloads to ~/openvla_weights/
bash models/experimental/openvla/references/setup_openvla_weights.sh

# Or specify custom path
bash models/experimental/openvla/references/setup_openvla_weights.sh /path/to/weights

# Set environment variable
export OPENVLA_WEIGHTS=<path_to_openvla_weights>
```

### Running Tests

```bash
# DINOv2 PCC tests (uses pretrained weights from TIMM)
pytest models/experimental/openvla/tests/test_dinov2_pcc.py -v

# SigLIP PCC tests (uses pretrained weights from TIMM)
pytest models/experimental/openvla/tests/test_siglip_pcc.py -v

# Vision backbone tests (uses random weights, no download needed)
pytest models/experimental/openvla/tests/test_openvla_vision_pcc.py -v

# Accuracy against the Hugging Face reference; the checkpoint tests skip without OPENVLA_WEIGHTS
MESH_DEVICE=N150 HF_MODEL=meta-llama/Llama-2-7b-hf OPENVLA_WEIGHTS=<path_to_openvla_weights> \
    pytest models/experimental/openvla/tests/test_openvla_accuracy.py -v
```

### Run Demo (TTNN Single Inference)

```bash
# P150/N150 (1 device)
MESH_DEVICE=P150 HF_MODEL=meta-llama/Llama-2-7b-hf OPENVLA_WEIGHTS=<path_to_openvla_weights> \
    python models/experimental/openvla/demo/demo.py

# N300 (2 devices)
MESH_DEVICE=N300 HF_MODEL=meta-llama/Llama-2-7b-hf OPENVLA_WEIGHTS=<path_to_openvla_weights> \
    python models/experimental/openvla/demo/demo.py
```

### PyTorch Reference Benchmark

```bash
# Run FPS benchmark (CPU)
python models/experimental/openvla/references/run_pytorch_openvla.py --benchmark

# Run FPS benchmark (CUDA)
python models/experimental/openvla/references/run_pytorch_openvla.py --benchmark --device cuda
```

## Environment Variables

| Variable | Description | Default |
|----------|-------------|---------|
| `OPENVLA_WEIGHTS` | Path to downloaded weights | Required |
| `HF_MODEL` | Must be `meta-llama/Llama-2-7b-hf` | Required |
| `HF_TOKEN` | HuggingFace token for Llama-2 access | Required |
| `MESH_DEVICE` | Device type: `N300`, `T3K`, `TG` | Auto-detect |

> **Note**: Llama-2 requires access permission from Meta. Request access at [meta-llama/Llama-2-7b-hf](https://huggingface.co/meta-llama/Llama-2-7b-hf), then create an HF token at [huggingface.co/settings/tokens](https://huggingface.co/settings/tokens).

### Run Full Model Test

```bash
export OPENVLA_WEIGHTS=<path_to_openvla_weights>
export HF_MODEL=meta-llama/Llama-2-7b-hf
export HF_TOKEN=<your_huggingface_token>
pytest models/experimental/openvla/tt/open_vla.py::test_openvla_model -v
```

## Precision Notes

- Precision is auto-selected based on device (see table above)

## Accuracy Tests

`tests/test_openvla_accuracy.py` compares against openvla/openvla-7b (revision 47a0ec7f). The feature and logits
tests run the timm towers of `PrismaticVisionBackbone` and transformers' `LlamaForCausalLM` on CPU in float32, on a
fixed 224x224 test pattern and the prompt `In: What action should the robot take to pick up the red block?\nOut:`.
The `predict_action` test uses action tokens from the HF model in bfloat16 on CPU, made by
`references/generate_reference_actions.py`.

| Test | Tolerance | ttsim Wormhole | N150 |
|------|-----------|----------------|------|
| Q/K attention scores after key mapping, random weights (host only) | PCC > 0.9999 | host only | host only |
| SigLIP features, random weights | PCC > 0.99 | 0.998 | 0.998 |
| DINOv2 features, checkpoint weights | PCC > 0.97 | 0.981 | 0.980 |
| SigLIP features, checkpoint weights | PCC > 0.97 | 0.988 | 0.987 |
| Logits after 2 decoder layers, BOS + 256 patches + prompt | PCC > 0.97, TT top-1 in reference top-5 | 0.996, same top-1 | 0.996, same top-1 |
| `predict_action`, four prompts on three solid-color images (the third prompt, 288 positions, makes every decode step write past its KV-cache blocks) | all returned tokens are action tokens, actions are their de-normalized bin centers; with the reference tokens fed back in, at every step TT top-1 is within 6 logits of HF's best and each motion dimension differs from HF's by at most a tenth of its q01 to q99 range; where only HF's token is within 6 logits, the gripper opens or closes like HF's and the action is HF's | not run | all four cases pass; with the reference tokens fed back in, the largest motion error is 0.0049 (z in `gray_grab_cup`, limit 0.0066) and the gripper opens or closes like HF's in all four |
| `predict_action` token order and non-action tokens (host only) | returns the language model's generated tokens in order, decoded in that order; on device an end-of-sequence or other non-action token raises | host only | host only |
| Language model decode order and page table (host only, device calls stubbed) | prefill token first, each decode step takes the previous token, the decode page table covers every position written and starts with the prefill's blocks | host only | host only |

The `predict_action` test reads the config and `norm_stats` from the `OPENVLA_WEIGHTS` snapshot, so it should be revision 47a0ec7f (`references/setup_openvla_weights.sh` downloads that revision).

The motion limits, computed from the `bridge_orig` statistics in the checkpoint, are 0.0057, 0.0083, 0.0066, 0.0163, 0.0171 and 0.0411 for x, y, z, roll, pitch and yaw (25 of the 255 action bins). The gripper action is 0 for close and 1 for open, split at 0.5. In the `orange_red_block` case HF has both gripper tokens within 6 logits, so its gripper is printed but not checked. HF clearly opens the gripper in the two blue cases and closes it in `gray_grab_cup`, so a gripper stuck either way fails. The greedy output is not compared with HF's: on the N150 it was the same in the two blue cases, while in the other two it took another token within the 6 logits and then went past the 25-bin limit (84 bins off in yaw in `orange_red_block`, 40 in z in `gray_grab_cup`).

## Known Issues

1. **Token 31872 Inflation**: With BFP8 LM head output, token 31872 can get inflated logits. Multi-device meshes write the LM head's logits in BF16; a single N150/P150 keeps BFP8 logits, so it can still happen there.

## References

- [OpenVLA Paper](https://arxiv.org/abs/2406.09246)
- [OpenVLA GitHub](https://github.com/openvla/openvla)
- [HuggingFace Model](https://huggingface.co/openvla/openvla-7b)
