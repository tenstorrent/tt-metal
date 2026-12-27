# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared Mistral Large 4 stage geometry and synthetic weights."""

import json
import math
from pathlib import Path

import pytest
import torch

from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.common.prefill.runners.runner_utils import SP_AXIS, TP_AXIS
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import torus_x_device_params
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_fabric_payload_size
from models.demos.deepseek_v3_d_p.tt.runners.adapters import mistral_large_4

MANIFEST = Path(mistral_large_4.__file__).parents[1] / "manifests" / "mistral_large_4_4x4.json"


def manifest_env() -> dict:
    return json.loads(MANIFEST.read_text(encoding="utf-8"))["env"]


def stage_params(first: int = 0, count: int = 35, **overrides) -> PrefillRunParams:
    """A stage as the runner builds it from the manifest (runner defaults for the rest)."""
    env = manifest_env()
    fields = dict(
        mesh_shape=(int(env["PREFILL_SP"]), int(env["PREFILL_TP"])),
        num_layers=count,
        first_layer_idx=first,
        is_first_rank=first == 0,
        is_last_rank=first + count == MistralLarge4Config.NUM_LAYERS,
        max_seq_len=int(env["PREFILL_MAX_SEQ_LEN"]),
        chunk_size=int(env["PREFILL_CHUNK_SIZE"]),
        num_users=int(env["PREFILL_NUM_USERS"]),
        capacity_factor=8,
        num_links=2,
        gate_mode_name="GPT_DEVICE",
        kv_only_last_layer=first + count == MistralLarge4Config.NUM_LAYERS,
        weight_cache_path=None,
        sp_axis=SP_AXIS,
        tp_axis=TP_AXIS,
        tp_shard_kv=env["PREFILL_TP_SHARD_KV"] == "1",
        use_trace=env["PREFILL_USE_TRACE"] == "1",
    )
    fields.update(overrides)
    return PrefillRunParams(**fields)


ML4_FABRIC_PAYLOAD = moe_block_fabric_payload_size(
    mistral_large_4.MistralLarge4Adapter(), MistralLarge4Config.FABRIC_PAYLOAD_SIZE
)
MESH_SHAPE = (4, 4)

ML4_STAGE_4X4 = pytest.mark.parametrize(
    "mesh_device,device_params",
    [
        pytest.param(
            MESH_SHAPE,
            torus_x_device_params(
                fabric_payload_size=ML4_FABRIC_PAYLOAD, l1_small_size=MistralLarge4Config.L1_SMALL_SIZE
            ),
            marks=pytest.mark.requires_mesh_topology(mesh_shape=MESH_SHAPE, topology="mesh-4x4"),
            id="torus-x-4x4",
        ),
    ],
    indirect=True,
)

# (hidden_size, num_attention_heads, chunk, valid tokens per chunk). "reduced" runs a full and a
# half-padded chunk; "ml4" is the model's width, head count and 4x4-stage chunk (640 rows per chip
# group), with a second chunk that attends to the first through the cache.
DIRECT_Q_CASES = {
    "reduced": (1536, 16, 640, [640, 320]),
    "ml4": (MistralLarge4Config.EMB_SIZE, MistralLarge4Config.NUM_ATTENTION_HEADS, 2560, [2560, 2560]),
    # A sparse (indexer) layer's reduced case: sparse attention holds every head on each chip, 32 at least.
    "reduced-sparse": (1536, 32, 1024, [1024, 1024]),
}


def direct_q_config_weights(case, layer_idx=0):
    """(config, weights) for a direct-Q case: Mistral Large 4's attention config without SSMax and LeRoPE, and
    seeded random weights in the HF attention's key names and shapes for layer `layer_idx`. The config keeps the
    model's per-layer schedules: layer 0 is a RoPE layer, layer 3 a NoPE layer, whose q is nope only and whose
    latent has no rope part (HF MistralLarge4TextAttention)."""
    hidden_size, num_heads, _, _ = DIRECT_Q_CASES[case]
    config = mistral_large_4_hf_config()
    config.hidden_size = hidden_size
    config.num_attention_heads = num_heads
    config.ssmax_scaling = False
    config.lerope = False
    config.attention_dropout = 0.0  # read by the reference attention only
    qk_head_dim = config.qk_nope_head_dim + config.qk_rope_head_dim
    uses_rope = config.no_rope_layers[layer_idx]
    rope_dim = config.qk_rope_head_dim if uses_rope else 0
    nope_dim = qk_head_dim - rope_dim
    generator = torch.Generator().manual_seed(4)

    def linear(out_features, in_features):
        return (torch.randn(out_features, in_features, generator=generator) * 0.02).to(torch.bfloat16)

    weights = {
        "q_proj.weight": linear(num_heads * qk_head_dim, hidden_size),
        "kv_a_proj_with_mqa.weight": linear(config.kv_lora_rank + rope_dim, hidden_size),
        "kv_a_layernorm.weight": torch.ones(config.kv_lora_rank, dtype=torch.bfloat16),
        "kv_b_proj.weight": linear(num_heads * (nope_dim + config.v_head_dim), config.kv_lora_rank),
        "o_proj.weight": linear(hidden_size, num_heads * config.v_head_dim),
    }
    return config, weights


def ssmax_lerope_config_weights(case, layer_idx=0):
    """direct_q_config_weights with the model's SSMax and LeRoPE on: a per-head scale and bias and the model's
    alpha, seeded over the ranges of the released checkpoint (scale -0.08..0.17, bias 0.9..1.2, exp(alpha)
    0.70..2.54), so the factor falls and rises with position across heads."""
    config, weights = direct_q_config_weights(case, layer_idx)
    config.ssmax_scaling = True
    config.lerope = True
    generator = torch.Generator().manual_seed(8)

    def uniform(n, low, high):
        return torch.empty(n).uniform_(low, high, generator=generator)

    config.lerope_alpha = uniform(config.qk_rope_head_dim // 2, math.log(0.70), math.log(2.54))
    weights["softmax_scaling.scale"] = uniform(config.num_attention_heads, -0.08, 0.17).to(torch.bfloat16)
    weights["softmax_scaling.bias"] = uniform(config.num_attention_heads, 0.9, 1.2).to(torch.bfloat16)
    return config, weights


# case -> (ssmax_lerope_config_weights' case, which sets the hidden width and attention heads; index_topk). "ml4" is
# the model's top-k and 4x4-stage chunk; "reduced" keeps the model's 32 x 128 indexer heads.
_CASES = {"reduced": ("reduced-sparse", 256), "ml4": ("ml4", MistralLarge4Config.INDEX_TOPK)}
INDEXER_CHUNKS = 2


def indexer_layer_weights(config, layer, seed):
    """(oracle weights, device weights) of `layer`: ssmax_lerope_config_weights' attention, plus the indexer's
    tensors under HF names, seeded by `seed`. The device dict names k_norm's bias as ttMLA's cache does."""
    _, weights = ssmax_lerope_config_weights(_CASES[config.case][0], layer)
    weights = dict(weights)
    if config.indexer_types[layer] == "full":
        g = torch.Generator().manual_seed(seed)
        hidden, heads, width = config.hidden_size, config.index_n_heads, config.index_head_dim

        def linear(out_features, in_features):
            return (torch.randn(out_features, in_features, generator=g) * 0.02).to(torch.bfloat16)

        def around(n, centre, std):
            return (centre + std * torch.randn(n, generator=g)).to(torch.bfloat16)

        weights.update(
            {
                "indexer.q_input_norm.weight": around(hidden, 1.0, 0.1),
                "indexer.q_input_norm.bias": around(hidden, 0.0, 0.3),
                "indexer.wq_b.weight": linear(heads * width, hidden),
                "indexer.softmax_scaling.scale": torch.empty(heads).uniform_(-0.08, 0.17, generator=g).bfloat16(),
                "indexer.softmax_scaling.bias": torch.empty(heads).uniform_(0.9, 1.2, generator=g).bfloat16(),
                "indexer.wk.weight": linear(width, hidden),
                "indexer.k_norm.weight": around(width, 1.0, 0.1),
                "indexer.k_norm.bias": around(width, 0.0, 0.1),
                "indexer.weights_proj.weight": linear(heads, hidden),
            }
        )
    device = dict(weights)
    if "indexer.k_norm.bias" in device:
        device["indexer.k_norm_bias.weight"] = device.pop("indexer.k_norm.bias")
    return weights, device


def indexer_config(case):
    weights_case, topk = _CASES[case]
    config, _ = ssmax_lerope_config_weights(weights_case)
    chunk = DIRECT_Q_CASES[weights_case][2]
    config.case = case
    config.index_topk = topk
    config.max_seq_len = INDEXER_CHUNKS * chunk
    return config, chunk


def ml4_layer_config_weights(layer, *, case="ml4"):
    """Config and device weights for a sparse ML4 layer. The perf gate uses the full-size default."""
    config, _ = indexer_config(case)
    return config, indexer_layer_weights(config, layer, seed=100 + layer)[1]
