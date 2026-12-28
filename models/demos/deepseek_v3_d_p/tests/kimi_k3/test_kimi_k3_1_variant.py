# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Kimi-K3.1 is a variant of the Kimi-K3 code path, not a copy of it.

``PREFILL_MODEL=kimi_k3_1`` must build K3's stack with K3.1's config, and must not pick up anything
recorded against the K3 checkpoint; its runner manifest deploys it as K3's does. Hardware-free: no mesh,
no weights.
"""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

import ttnn
from models.demos.common.prefill.adapter import get_adapter
from models.demos.common.prefill.runners.runner_utils import compute_layer_split
from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import KimiK31Config
from models.demos.deepseek_v3_d_p.tests.kimi_k3.k31_stage import (
    CHUNK_4X4,
    MANIFEST_4X4_USERS,
    MAX_SEQ_LEN,
    MESH_4X4,
    NUM_STAGES,
    NUM_STAGES_4X4,
    PP4_USERS,
    STAGE0_4X4_ESTIMATED_USERS,
)
from models.demos.deepseek_v3_d_p.tt.kimi_k3.transformer import TtKimiK3Transformer
from models.demos.deepseek_v3_d_p.tt.mla.indexer import resolve_has_indexer
from models.demos.deepseek_v3_d_p.tt.moe.init_helpers import ExpertMapping
from models.demos.deepseek_v3_d_p.tt.moe_block.moe_block_ffn import (
    MoEBlockFfnOptions,
    TtMoEBlockFfn,
    host_weights,
    placed_sources,
)
from models.demos.deepseek_v3_d_p.tt.runners.adapters.kimi_k3 import KimiK3Adapter

K3 = get_adapter("kimi_k3")
K31 = get_adapter("kimi_k3_1")
MANIFESTS = Path(__file__).resolve().parents[2] / "tt/runners/manifests"

# K3-checkpoint artifacts: each would silently feed K3 weights, goldens or a K3 drafter into a K3.1 run.
_K3_ARTIFACTS = (
    "hf_model_default",
    "ttnn_cache_default",
    "prefill_trace_default",
    "test_prefill_trace_default",
    "kda_golden_default",
    "mla_trace_defaults",
    "dflash_model_default",
    "dflash_golden_default",
    "default_local_path",
    "hf_repo_id",
    "env_var",
    "ttnn_cache_env",
    "ref_cache_env",
    "mla_ref_cache_env",
)


def test_kimi_k3_1_runs_on_the_k3_code_path():
    assert isinstance(K31, KimiK3Adapter) and K31.name == "kimi_k3_1" and K31.model_config is KimiK31Config
    assert K31.transformer_cls is TtKimiK3Transformer
    # Inherited, not re-implemented: a K3 fix to any of these reaches K3.1.
    for method in ("build_runtime", "allocate_kv_cache", "layer_split_boundaries", "load_hf_config"):
        assert getattr(type(K31), method) is getattr(KimiK3Adapter, method), method


def test_only_kimi_k3_1_config_carries_the_indexer():
    k3, k31 = K3.load_hf_config(), K31.load_hf_config()
    assert not resolve_has_indexer(k3)
    assert resolve_has_indexer(k31)
    assert (k31.index_topk, k31.index_n_heads, k31.index_head_dim, k31.index_rope_dim) == (2048, 32, 128, 0)
    assert k31.num_hidden_layers == k3.num_hidden_layers == KimiK31Config.NUM_LAYERS


@pytest.mark.parametrize("attr", _K3_ARTIFACTS)
def test_kimi_k3_1_inherits_no_k3_artifact(attr):
    assert getattr(K31, attr) != getattr(K3, attr)


def test_kimi_k3_1_flags():
    # DFlash2 for K3.1 attaches only with a checkpoint in DFLASH_HF_MODEL; K3's DSpark defaults are not inherited.
    assert K31.supports_dflash and K31.dflash_model_default == ""
    assert K31.dflash_golden_default and K31.dflash_golden_default != K3.dflash_golden_default
    assert K31.dflash_partial_separate_plane  # partial travels as its own D2D segment (zero-copy) instead of 2H width
    assert not K31.passes_indexer_indices  # every DSA layer runs its own indexer
    assert K31.reference_attention_cls is None  # no K3.1 CPU reference; K3's MLA has no indexer


def test_kimi_k3_1_indexer_k_norm_uses_its_rms_norm_eps():
    """vLLM's KimiK3DSAIndexerKNorm takes config.rms_norm_eps (1e-5); DS-V3.2 / GLM keep the reference's 1e-6.
    The CPU reference reads the same config field the device indexer does."""
    from models.demos.deepseek_v3_d_p.reference.cpu_deepseek_v32.reference import _model_args_from_hf
    from models.demos.deepseek_v3_d_p.reference.deepseek_v3_2_config import deepseek_v32_hf_config
    from models.demos.deepseek_v3_d_p.reference.glm_5_3_config import glm_5_3_hf_config
    from models.demos.deepseek_v3_d_p.reference.kimi_k3_1_config import kimi_k3_1_hf_config

    k31 = kimi_k3_1_hf_config()
    assert k31.index_k_norm_eps == KimiK31Config.RMS_NORM_EPS == 1e-5
    assert _model_args_from_hf(k31, 5120).index_k_norm_eps == 1e-5
    for config in (deepseek_v32_hf_config(), glm_5_3_hf_config()):
        assert not hasattr(config, "index_k_norm_eps")
        assert _model_args_from_hf(config, 5120).index_k_norm_eps == 1e-6


def _manifest_env(name: str) -> dict[str, str]:
    return json.loads((MANIFESTS / f"{name}.json").read_text())["env"]


def test_kimi_k3_1_manifest_deploys_k31_as_k3_is_deployed(monkeypatch):
    """`kimi_k3_1.json` is `kimi_k3.json` with K3.1's model, user count and kvpe format; nothing else differs.

    K3.1 declares K3's layout: 4x4 stages (two per galaxy, SP=4, TP=4, 2560-token chunks), so
    the 93 layers run as eight stages on the adapter's AttnRes split boundaries, twelve layers each and nine on the
    last. The 8x4 layout stays reachable through run_multirank_pcc.sh's *_8x4 configs, which export it.
    """
    k3, k31 = _manifest_env("kimi_k3"), _manifest_env("kimi_k3_1")
    layout = {"PREFILL_SP", "PREFILL_TP", "PREFILL_CHUNK_SIZE"}
    assert {k: k31.get(k) for k in layout} == {k: k3[k] for k in layout}, "K3.1 declares K3's 4x4 layout"
    sp, tp = int(k31["PREFILL_SP"]), int(k31["PREFILL_TP"])
    assert int(k31["PREFILL_CHUNK_SIZE"]) == CHUNK_4X4
    assert (sp, tp) == MESH_4X4
    # PREFILL_HF_MODEL: K3 names its checkpoint (it keys K3's weight cache); K3.1's is the adapter default.
    own = {"PREFILL_MODEL", "PREFILL_HF_MODEL", "PREFILL_NUM_USERS", "PREFILL_SCALED_FP8_KV_CACHE"}
    assert "PREFILL_HF_MODEL" not in k31, "K3.1 must not inherit K3's checkpoint"
    assert {k: v for k, v in k31.items() if k not in own} == {k: v for k, v in k3.items() if k not in own}
    assert get_adapter(k31["PREFILL_MODEL"]) is K31

    # The runner maps PREFILL_SCALED_FP8_KV_CACHE=1 onto the sparse format the adapter declares.
    assert k31["PREFILL_SCALED_FP8_KV_CACHE"] == "1"

    monkeypatch.delenv("PREFILL_PP_LAYER_COUNTS", raising=False)
    num_layers = int(k31["PREFILL_NUM_LAYERS"])
    split = compute_layer_split(num_layers, NUM_STAGES_4X4, K31.layer_split_boundaries(num_layers))
    assert split == [(first, 12) for first in range(0, 84, 12)] + [(84, 9)]
    # The *_8x4 configs' PP4: one 8x4 stage per galaxy, 0-23 / 24-47 / 48-71 / 72-92.
    split = compute_layer_split(num_layers, NUM_STAGES, K31.layer_split_boundaries(num_layers))
    assert split == [(0, 24), (24, 24), (48, 24), (72, 21)]

    # The context must be whole 2560-token chunks.
    assert int(k31["PREFILL_MAX_SEQ_LEN"]) == MAX_SEQ_LEN and MAX_SEQ_LEN % CHUNK_4X4 == 0
    # The 4x4 slots sit below stage 0's estimated capacity, which stages 4-6 of SC4 do not reach (MANIFEST_4X4_USERS).
    assert int(k31["PREFILL_NUM_USERS"]) == MANIFEST_4X4_USERS < STAGE0_4X4_ESTIMATED_USERS
    assert MANIFEST_4X4_USERS > PP4_USERS


def test_balanced_expert_placement_is_opt_in_for_4x4_stages(monkeypatch):
    monkeypatch.delenv("TT_PREFILL_BALANCED_EXPERTS", raising=False)
    assert K31.moe_block_expert_chips(1, 4, 4) is None
    monkeypatch.setenv("TT_PREFILL_BALANCED_EXPERTS", "1")
    assert K31.moe_block_expert_chips(1, 8, 4) is None
    assert K31.moe_block_expert_chips(1, 2, 8) is None
    assert K31.moe_block_expert_chips(KimiK31Config.NUM_LAYERS - 1, 4, 4) is None  # (KV-only: its MoE never runs)
    per_chip = KimiK31Config.NUM_ROUTED_EXPERTS // 16
    for layer in range(1, KimiK31Config.NUM_LAYERS - 1):
        chips = K31.moe_block_expert_chips(layer, 4, 4)
        assert [chips.count(c) for c in range(16)] == [per_chip] * 16, f"layer {layer}"


@pytest.mark.parametrize("sp_axis", [0, 1])
def test_moe_layer_takes_the_balanced_placement(monkeypatch, sp_axis):
    """The layer's order puts each expert on its listed chip, and the router rows and biases follow that order."""
    monkeypatch.setenv("TT_PREFILL_BALANCED_EXPERTS", "1")
    mesh = SimpleNamespace(shape=(4, 4))
    ffn = TtMoEBlockFfn(mesh, KimiK31Config, 1, options=MoEBlockFfnOptions(sp_axis=sp_axis))
    chips = torch.tensor(K31.moe_block_expert_chips(1, 4, 4))
    num_experts = KimiK31Config.NUM_ROUTED_EXPERTS
    assert ffn.placed
    assert torch.equal(chips[ffn.expert_order], torch.arange(16).repeat_interleave(num_experts // 16))

    ids = torch.arange(num_experts).float()
    checkpoint = SimpleNamespace(
        moe_block_nonrouted_weights=lambda layer_idx, hf_config: {"router_weight": ids[:, None], "router_bias": ids}
    )
    weights = host_weights(1, checkpoint, ffn.expert_order)
    assert torch.equal(weights["router_weight"][:, 0].long(), ffn.expert_order)
    assert torch.equal(weights["router_bias"].long(), ffn.expert_order)


@pytest.mark.parametrize("mesh_shape, sp_axis", [((4, 4), 0), ((4, 4), 1), ((4, 2), 0), ((2, 4), 1), ((8, 4), 0)])
def test_placed_sources_put_each_expert_on_its_chip(monkeypatch, tmp_path, mesh_shape, sp_axis):
    """On cache files whose shards hold their expert's id: the block's chip n (SP row * TP + TP column) must get
    expert_order[n * per_chip + le]. The mesh positions are written out here, not taken from the code under test."""
    (rows, cols), per_chip = mesh_shape, 3
    coords = [(r, c) for r in range(rows) for c in range(cols)]
    sp, tp = (rows, cols) if sp_axis == 0 else (cols, rows)
    cached = ExpertMapping.create_global_expert_idx_table(
        experts_per_chip=per_chip, dispatch_group_size=sp, num_dispatch_groups=tp
    )
    for le in range(per_chip):
        ids = [int(cached[c, r, le] if sp_axis == 0 else cached[r, c, le]) for r, c in coords]
        shards = [ttnn.from_torch(torch.full((1, 1, 32, 32), i), dtype=ttnn.uint32) for i in ids]
        for proj in ("gate", "up", "down"):
            name = f"layer_1.routed_expert.local_{le}_{proj}_dtype_BFLOAT4_B_layout_TILE.tensorbin"
            ttnn.dump_tensor(tmp_path / name, ttnn.from_host_shards(shards, ttnn.MeshShape(*mesh_shape)))

    monkeypatch.setattr(ttnn, "to_device", lambda tensor, *args, **kwargs: tensor)
    order = torch.randperm(len(coords) * per_chip, generator=torch.Generator().manual_seed(0))
    sources = placed_sources(SimpleNamespace(shape=mesh_shape), 1, per_chip, tmp_path, order, sp_axis)
    placed = sources(range(per_chip))
    assert len(placed) == 3 * per_chip
    for s, tensor in enumerate(placed):
        got = [int(ttnn.to_torch(t).unique()) for t in ttnn.get_device_tensors(tensor)]
        chips = [r * tp + c if sp_axis == 0 else c * tp + r for r, c in coords]
        assert got == [int(order[chip * per_chip + s // 3]) for chip in chips]
