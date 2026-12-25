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

import pytest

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
