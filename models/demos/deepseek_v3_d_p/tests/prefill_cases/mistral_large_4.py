# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Shared Mistral Large 4 stage geometry and synthetic weights."""

import math
from functools import partial

import torch

from models.demos.common.prefill.adapter import PrefillRunParams
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tests.fabric_profiles import stage_mesh_4x4
from models.demos.deepseek_v3_d_p.tests.prefill_cases import StageProfile
from models.demos.deepseek_v3_d_p.tt.moe_impl import moe_block_fabric_payload_size
from models.demos.deepseek_v3_d_p.tt.runners.adapters import mistral_large_4

KV_PACKED_BYTES = 656
KV_RECORD_BYTES = 32 * 704
STAGE = StageProfile(
    "mistral_large_4",
    (35, 37),
    slots={1: 5},
    planes=1,
    relay=False,
    verify=False,
    payload=6144,
    small_l1=5696,
    capacity=8,
    gate="GPT_DEVICE",
)
manifest_env = STAGE.env


def stage_params(first: int = 0, count: int = 35, **overrides) -> PrefillRunParams:
    last = first + count == MistralLarge4Config.NUM_LAYERS
    fields = dict(
        first_layer_idx=first, num_layers=count, is_first_rank=first == 0, is_last_rank=last, kv_only_last_layer=last
    )
    return STAGE.params(0, **(fields | overrides))


RUNTIME_MOE_IMPL = None


def stage_slots(adapter, hf, params):
    adapter.check_binding(params, hf)
    return params.num_users


def invalid_stage_params(params):
    yield dict(sp_axis=1, tp_axis=0), "runs on 4x4 tray-half stages"


def stage_cache_layout(adapter, hf, p, state):
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import full_indexer_rank

    start, end = p.first_layer_idx, p.first_layer_idx + p.num_layers
    kv = p.num_users * p.num_layers
    index = p.num_users * (full_indexer_rank(hf, end) - full_indexer_rank(hf, start))
    return kv, index, ((kv * KV_RECORD_BYTES + index * 4 * 1088) // 32) * (p.max_seq_len // 16 // 8), (), (), []


def build_runtime(adapter, params, monkeypatch):
    """The startup suite checks the checkpoint and cache. Here exercise the runner configuration only."""
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mla import MLAPrefillAdapter
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    calls = []
    monkeypatch.setattr(TtPrefillRuntime, "_build_model", lambda self, state: calls.append(self.config.first_layer_idx))
    rt = MLAPrefillAdapter.build_runtime(
        adapter, mesh_device=object(), hf_config=adapter.load_hf_config(), params=params
    )
    return rt, calls, [params.first_layer_idx]


ML4_FABRIC_PAYLOAD = moe_block_fabric_payload_size(
    mistral_large_4.MistralLarge4Adapter(), MistralLarge4Config.FABRIC_PAYLOAD_SIZE
)
MESH_SHAPE = (4, 4)

ML4_STAGE_4X4 = stage_mesh_4x4(
    payload=ML4_FABRIC_PAYLOAD, l1_small_size=MistralLarge4Config.L1_SMALL_SIZE, name="torus-x-4x4"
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


CACHE_DIR = "mistral_large_4_bh_16dev/4x4"
CACHE_ERROR = RuntimeError
MISSING_MARKER = "Missing or invalid ML4 cache identity"


def claim_cache(source, directory, arch):
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import ML4Checkpoint
    from models.demos.deepseek_v3_d_p.tt.runners.mistral_large_4_weights import check_cache_identity

    mesh = SimpleNamespace(shape=MESH_SHAPE, arch=lambda: arch)
    check_cache_identity(ML4Checkpoint(source), directory, mesh, 0, initialize=True)
    return directory


OUTPUT_FIELDS = ("kv",)


def worker_probe(monkeypatch, field, extents, width):
    """Keep the last-layer selection and CI verdict real, simulating only device readback."""
    from types import SimpleNamespace

    from models.demos.deepseek_v3_d_p.tt.runners import output_check

    kv = SimpleNamespace(storage=SimpleNamespace(shape=(6 * STAGE.slots[width],)))

    seen = []

    def count(cache, mesh, *, layer, num_layers, **kwargs):
        seen.append((cache is kv, layer, num_layers, kwargs["slot_extents"]))
        return int(field is not None), sum(extents.values())

    monkeypatch.setattr(output_check, "count_nonfinite_rows", count)

    return SimpleNamespace(kvpe=kv), STAGE.slots[width], seen, [(True, 5, 6, extents)], ["cache_layer=5"]


def reference_cases():
    import os

    import pytest

    from models.demos.deepseek_v3_d_p.tests.ml4_trace import MOCK, needs_checkpoint, needs_trace

    # Dense, RoPE MoE with own/shared indexer, NoPE KV source and full consumer.
    quick = (0, 1, 17, 35, 39)
    layers = range(MistralLarge4Config.NUM_LAYERS) if os.getenv("ML4_TRACE_ALL_LAYERS") == "1" else quick
    for i in layers:
        marks = [
            needs_checkpoint,
            needs_trace,
            pytest.mark.timeout(900),
            pytest.mark.skipif(MOCK, reason="device test"),
        ]
        if i not in quick:
            marks.append(pytest.mark.slow)
        yield STAGE.device_case(ml4_replay, i, 1, id=f"L{i}-chunks3", marks=marks)


def ml4_replay(*args):
    from models.demos.deepseek_v3_d_p.tests.ml4_layer import recorded_layer

    return recorded_layer(*args)


def trace_cases():
    import pytest

    from models.demos.deepseek_v3_d_p.tests.ml4_trace import MOCK, needs_trace, trace_stage
    from models.demos.deepseek_v3_d_p.utils.kv_cache_utils import MlaKvCacheFormat

    marks = (needs_trace, pytest.mark.timeout(1200), pytest.mark.skipif(MOCK, reason="device test"))
    # Cover embedding, NoPE, full and shared indexers, and the L35 -> L39 KV handoff.
    for first, n in ((0, 4), (35, 5)):
        formats = [MlaKvCacheFormat.SCALED_FP8]
        if first == 0:
            formats.append(MlaKvCacheFormat.BF16_RM)
        yield STAGE.device_case(
            [partial(trace_stage, first=first, count=n, cache_format=fmt) for fmt in formats],
            id=f"F1-L{first}-{first+n-1}",
            trace_region_size=256 << 20,
            marks=marks,
        )
    yield STAGE.device_case(
        [], id="F4", marks=(pytest.mark.skip(reason="The Mistral Large 4 manifest serves F1 only"),)
    )


def completion_runtime():
    from models.demos.deepseek_v3_d_p.tt.tt_prefill_runtime import TtPrefillRuntime

    return TtPrefillRuntime
