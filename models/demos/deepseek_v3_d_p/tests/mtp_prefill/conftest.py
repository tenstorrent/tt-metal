# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Fixtures for the GLM-5.3 and GLM-5.4 MTP prefill tests.

Weight axis follows ``tests/dflash_prefill/conftest.py``: an indirect ``use_pretrained`` fixture with
the resource fixtures hanging off it. The ``variant`` axis picks the checkpoint; a test without it gets GLM-5.3's.
The ground truth is the CPU reference in reference/glm_5_3, which GLM-5.4's MTP layer shares.
"""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32.reference import pretrained_mla_weights
from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32.weights import _dequant_fp8
from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import GLM53Config, glm_5_3_hf_config
from models.demos.deepseek_v3_d_p.reference.glm_5_4.checkpoint import GLM54Checkpoint
from models.demos.deepseek_v3_d_p.reference.glm_5_4_config import glm_5_4_hf_config
from models.demos.deepseek_v3_d_p.tests._reuse import cached_host
from models.demos.deepseek_v3_d_p.tests.conftest import _resolve_config_only
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.mtp_config import MTPConfig
from models.demos.deepseek_v3_d_p.tt.mtp_prefill.utils import MTP_TENSOR_SUFFIXES, load_mtp_state_dict
from models.tt_transformers.tt.load_checkpoints import load_hf_state_dict_filtered

HF_ENV = "GLM53_HF_MODEL"
DEFAULT_GLM53_PATH = "/mnt/weka/model-weights/llm/zai-org/GLM-5.3-fp8-aca966e4"


def glm53_checkpoint_path() -> str | None:
    """The GLM-5.3 checkout, from ``$GLM53_HF_MODEL`` or the adapter's default. None if absent."""
    path = os.environ.get(HF_ENV) or DEFAULT_GLM53_PATH
    return path if os.path.exists(os.path.join(path, "config.json")) else None


def mtp_checkpoint_path(variant) -> str | None:
    """The checkpoint holding ``variant``'s MTP layer. None if absent."""
    if variant.name != "glm_5_4":
        return glm53_checkpoint_path()
    path = variant.hf_model_path
    return path if os.path.exists(os.path.join(path, "config.json")) else None


def _require_checkpoint(variant) -> str:
    path = mtp_checkpoint_path(variant)
    if path is None:
        env = variant.env_var if variant.name == "glm_5_4" else HF_ENV
        pytest.skip(f"set {env} to a checkpoint directory with config.json and the MTP weights")
    return path


def random_mtp_state_dict(cfg: MTPConfig, seed: int = 42) -> dict:
    """Seeded random MTP weights, same conventions as the GLM block test's helpers.

    ``eh_proj`` is generated in HF layout ``[H, 2H]``, un-transposed, as the checkpoint stores it.
    """
    g = torch.Generator().manual_seed(seed)
    h = cfg.hidden_size

    def _gain():
        return (torch.randn(h, generator=g) * 0.1 + 1.0).to(torch.bfloat16)

    return {
        "enorm": _gain(),
        "hnorm": _gain(),
        "eh_proj": (torch.randn(h, 2 * h, generator=g) * (2 * h) ** -0.5).to(torch.bfloat16),
        "shared_head_norm": _gain(),
    }


@pytest.fixture
def use_pretrained(request) -> bool:
    """Weight axis: ``random`` = seeded weights, no checkpoint; ``pretrained`` = the variant's real MTP
    tensors. INDIRECT -- every test using the fixtures below MUST parametrize it:
    ``@pytest.mark.parametrize("use_pretrained", [False, True], ids=["random", "pretrained"], indirect=True)``.
    """
    return request.param


@pytest.fixture
def mtp_cfg(variant, use_pretrained) -> MTPConfig:
    """The device ``MTPConfig``. Pretrained reads (and verifies against) the checkpoint; random builds
    it from ``glm_5_3_hf_config()`` so the leg runs with no checkpoint at all."""
    if not use_pretrained:
        return MTPConfig.from_hf_config(glm_5_3_hf_config())
    path = _require_checkpoint(variant)
    if variant.name == "glm_5_4":
        return MTPConfig.from_hf_config(GLM54Checkpoint(path).config)
    return MTPConfig.from_pretrained(path)


@pytest.fixture
def config_only(variant, use_pretrained, mtp_cfg):
    """The variant's HF config. GLM-5.4's adapter reads its own from the released checkpoint, so the random leg takes
    the built-in one. Through ``mtp_cfg``, a pretrained case without its checkpoint skips before that read."""
    if variant.name == "glm_5_4" and not use_pretrained:
        return glm_5_4_hf_config()
    return _resolve_config_only(variant.name)


@pytest.fixture
def mtp_state_dict(variant, use_pretrained, mtp_cfg) -> dict:
    """The four MTP tensors in HF layout, fed identically to the device module and the CPU reference.

    Pretrained opens only the shards that hold them, not the layer's MLA or its 256 fp8 experts.
    """
    if not use_pretrained:
        return random_mtp_state_dict(mtp_cfg)
    path = _require_checkpoint(variant)

    def _load():
        if variant.name == "glm_5_4":
            prefix = f"model.language_model.layers.{mtp_cfg.mtp_layer_idx}."
            return GLM54Checkpoint(path).tensors(
                {name: prefix + suffix for suffix, name in MTP_TENSOR_SUFFIXES.items()}
            )
        sd = load_mtp_state_dict(path, layer_idx=mtp_cfg.mtp_layer_idx)
        return {k: v.to(torch.bfloat16) for k, v in sd.items()}

    return cached_host(("mtp_state_dict", path, mtp_cfg.mtp_layer_idx), _load)


_PROJ = ("gate_proj", "up_proj", "down_proj")


def glm_layer_state_dict(config, model_dir: str, layer_idx: int, num_routed_experts: int) -> dict:
    """One GLM decoder layer's real weights, in ``TtPrefillBlock``'s state_dict format.

    The experts and the MLA projections are fp8 with a per-block scale, undone here so one set of
    bf16 tensors feeds both the device and the CPU reference.
    """
    model_dir = str(model_dir)
    prefix = f"model.layers.{layer_idx}."

    weight_map = json.load(open(Path(model_dir) / "model.safetensors.index.json"))["weight_map"]
    shards = sorted({v for k, v in weight_map.items() if k.startswith(f"{prefix}self_attn.")})
    assert shards, f"no self_attn tensors for layer {layer_idx} in {model_dir}"
    mla_weights = pretrained_mla_weights(
        config, layer=layer_idx, checkpoint_path=[str(Path(model_dir) / s) for s in shards]
    )

    norms = load_hf_state_dict_filtered(model_dir, [f"{prefix}input_layernorm.", f"{prefix}post_attention_layernorm."])
    raw = load_hf_state_dict_filtered(model_dir, [f"{prefix}mlp."])

    def _pop(key):
        t = raw.pop(key)
        if t.dtype == torch.float8_e4m3fn:
            t = _dequant_fp8(t, raw.pop(f"{key}_scale_inv"))
        return t.to(torch.bfloat16)

    return {
        "attn_norm_weight": norms[f"{prefix}input_layernorm.weight"].to(torch.bfloat16),
        "mla_weights": mla_weights,
        "ffn_norm_weight": norms[f"{prefix}post_attention_layernorm.weight"].to(torch.bfloat16),
        "gate_weights": {
            "weight": raw.pop(f"{prefix}mlp.gate.weight").to(torch.bfloat16),
            "e_score_correction_bias": raw.pop(f"{prefix}mlp.gate.e_score_correction_bias").float(),
        },
        "routed_expert_weights": [
            {p: _pop(f"{prefix}mlp.experts.{e}.{p}.weight") for p in _PROJ} for e in range(num_routed_experts)
        ],
        "shared_expert_weights": {p: _pop(f"{prefix}mlp.shared_experts.{p}.weight") for p in _PROJ},
    }


@pytest.fixture
def mtp_layer_state_dict(variant, use_pretrained, mtp_cfg, config_only) -> dict | None:
    """The MTP layer's own DECODER-block weights: MLA + indexer, both norms, the 256-expert MoE.

    ``None`` on the random leg, so a test can carry both weight options on one axis and hand the
    result to a helper that builds seeded weights when it is None.
    """
    if not use_pretrained:
        return None
    path = _require_checkpoint(variant)
    layer_idx = mtp_cfg.mtp_layer_idx

    def _load():
        if variant.name == "glm_5_4":
            return GLM54Checkpoint(path).layer(layer_idx)
        return glm_layer_state_dict(config_only, path, layer_idx, GLM53Config.NUM_ROUTED_EXPERTS)

    return cached_host(("mtp_layer_state_dict", path, layer_idx), _load)


@pytest.fixture
def mtp_config_and_glm_config(mtp_cfg):
    """``(MTPConfig, glm_5_3_hf_config)`` pair with matching hidden size, for tests that need both."""
    config = glm_5_3_hf_config()
    assert config.hidden_size == mtp_cfg.hidden_size == GLM53Config.EMB_SIZE
    return mtp_cfg, config
