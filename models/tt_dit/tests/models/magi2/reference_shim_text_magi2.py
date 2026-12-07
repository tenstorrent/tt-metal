# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

# SPDX-License-Identifier: Apache-2.0

"""Reference for the MAGI-2 text encoder test: HF `Qwen3_5TextModel`, the class SandAI-org/MAGI-2-preview @ f68a0f9
(inference/model/qwen35.py) loads, built from the MAGI-2 `text_encoder/config.json` (sand-ai/MAGI-2-preview) with
fewer layers and random seeded weights."""

from __future__ import annotations

import copy
import json
from pathlib import Path

import torch

# sand-ai/MAGI-2-preview text_encoder/config.json
_LAYER_TYPES = (["linear_attention"] * 3 + ["full_attention"]) * 16
MAGI2_TEXT_ENCODER_CONFIG = {
    "architectures": ["Qwen3_5ForConditionalGeneration"],
    "image_token_id": 248056,
    "model_type": "qwen3_5",
    "text_config": {
        "attention_bias": False,
        "attention_dropout": 0.0,
        "attn_output_gate": True,
        "dtype": "bfloat16",
        "eos_token_id": 248044,
        "full_attention_interval": 4,
        "head_dim": 256,
        "hidden_act": "silu",
        "hidden_size": 5120,
        "initializer_range": 0.02,
        "intermediate_size": 17408,
        "layer_types": _LAYER_TYPES,
        "linear_conv_kernel_dim": 4,
        "linear_key_head_dim": 128,
        "linear_num_key_heads": 16,
        "linear_num_value_heads": 48,
        "linear_value_head_dim": 128,
        "max_position_embeddings": 262144,
        "mlp_only_layers": [],
        "model_type": "qwen3_5_text",
        "mtp_num_hidden_layers": 1,
        "mtp_use_dedicated_embeddings": False,
        "num_attention_heads": 24,
        "num_hidden_layers": 64,
        "num_key_value_heads": 4,
        "rms_norm_eps": 1e-06,
        "use_cache": True,
        "vocab_size": 248320,
        "mamba_ssm_dtype": "float32",
        "rope_parameters": {
            "mrope_interleaved": True,
            "mrope_section": [11, 11, 10],
            "rope_type": "default",
            "rope_theta": 10000000,
            "partial_rotary_factor": 0.25,
        },
    },
    "tie_word_embeddings": False,
    "transformers_version": "4.57.0.dev0",
    "video_token_id": 248057,
    "vision_config": {
        "deepstack_visual_indexes": [],
        "depth": 27,
        "hidden_act": "gelu_pytorch_tanh",
        "hidden_size": 1152,
        "in_channels": 3,
        "initializer_range": 0.02,
        "intermediate_size": 4304,
        "model_type": "qwen3_5",
        "num_heads": 16,
        "num_position_embeddings": 2304,
        "out_hidden_size": 5120,
        "patch_size": 16,
        "spatial_merge_size": 2,
        "temporal_patch_size": 2,
    },
    "vision_end_token_id": 248054,
    "vision_start_token_id": 248053,
}


def write_checkpoint_config(ckpt_dir: Path, num_layers: int) -> Path:
    """A checkpoint dir holding only config.json (the MAGI-2 config cut to the first `num_layers` layers): enough
    for Qwen36ModelArgs and for the reference config."""
    config = copy.deepcopy(MAGI2_TEXT_ENCODER_CONFIG)
    config["text_config"]["num_hidden_layers"] = num_layers
    config["text_config"]["layer_types"] = _LAYER_TYPES[:num_layers]
    ckpt_dir = Path(ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.json").write_text(json.dumps(config, indent=2))
    return ckpt_dir


def build_reference(ckpt_dir: Path, seed: int = 0):
    """fp32 Qwen3_5TextModel with HF's initialisation, except: norm weights perturbed (HF initialises the zero-centred
    norms to 0, which would hide a wrong +1); DeltaNet A_log / dt_bias ~ N(0, 1) as qwen36's random_gdn_state_dict
    (HF's A up to 16 gives per-token decays near exp(-20), far from trained); every weight rounded to bf16 so the
    device gets the same values."""
    from transformers import Qwen3_5TextModel
    from transformers.models.qwen3_5 import Qwen3_5TextConfig

    config = Qwen3_5TextConfig.from_pretrained(str(ckpt_dir))
    torch.manual_seed(seed)
    model = Qwen3_5TextModel(config).float().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("norm.weight"):
                p.add_(0.1 * torch.randn_like(p))
            elif name.endswith(("linear_attn.A_log", "linear_attn.dt_bias")):
                p.copy_(torch.randn_like(p))
            p.copy_(p.to(torch.bfloat16).float())
    return model
