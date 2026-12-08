# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Mistral Large 4 runtime start-up from its weight cache: what the start-up completeness check asks of a cache.

The runtime (TtPrefillRuntime._build_model) is cache-only for this model: it asks
``TtPrefillTransformer.check_cache_complete`` (with the model's config) and refuses an incomplete cache instead of
loading placeholders. These host tests pin that check against hand-written file names of what the ML4 build
(tt/runners/mistral_large_4_weights.py) writes:

* a layer that attends to another layer's KV (39, 43, ..., 71) needs no KV branch;
* a MoE layer needs only its routed experts (the MoE block reads router and shared expert from the checkpoint);
* a ``full`` indexer layer needs its indexer tensorbins (TtIndexer's own check), a ``shared`` one none;
* a first stage needs the embedding table;
* every one of those files is needed: one missing makes the cache incomplete.

Plus the adapter's start-up: LeRoPE alpha from the checkpoint, and no pending entry for this item. Host-only; no mesh.
"""

from __future__ import annotations

import types
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import INDEX_FILE, ML4Checkpoint
from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config, mistral_large_4_hf_config
from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer
from models.demos.deepseek_v3_d_p.tt.runners.adapters import mistral_large_4
from models.demos.deepseek_v3_d_p.tt.runners.adapters.mistral_large_4 import MistralLarge4Adapter
from models.demos.deepseek_v3_d_p.tt.tt_prefill_block import TtPrefillBlock
from models.demos.deepseek_v3_d_p.tt.tt_prefill_transformer import TtPrefillTransformer

CONFIG = mistral_large_4_hf_config()
EXPERTS_PER_CHIP = 8  # 128 experts over a 4x4 stage
BF16_RM, BF8_TILE, BF16_TILE = (
    "_dtype_BFLOAT16_layout_ROW_MAJOR",
    "_dtype_BFLOAT8_B_layout_TILE",
    "_dtype_BFLOAT16_layout_TILE",
)
EMBEDDING = "embed_weight_dtype_BFLOAT16_layout_ROW_MAJOR.tensorbin"
SHARED_INDEXER_LAYERS = {17, 18, 21, 22, 69, 70}  # "F" * 17 + "SSFF" * 13 + "SSF"
KV_SHARING_LAYERS = set(range(39, 72, 4))


def _build_files(layer: int) -> set[str]:
    """Hand-written: the files the ML4 build writes for a layer on a 4x4 SP-axis-0 stage (names as on the real
    cache), without indexer tensorbins."""
    files = {f"layer_{layer}.attn_norm_weight{BF16_RM}", f"layer_{layer}.ffn_norm_weight{BF16_RM}"}
    files |= {f"layer_{layer}.mla.{n}{BF8_TILE}" for n in ("q_proj", "wkv_b1", "wkv_b2", "o_proj")}
    files |= {f"layer_{layer}.mla_repl.{n}{BF8_TILE}" for n in ("wkv_b1", "wkv_b2")}
    files.add(f"layer_{layer}.mla.ssmax{BF16_TILE}")
    if layer not in KV_SHARING_LAYERS:
        files |= {f"layer_{layer}.mla.kv_a_layernorm{BF16_RM}", f"layer_{layer}.mla.kv_a_proj_with_mqa{BF8_TILE}"}
    if layer == 0:
        files |= {f"layer_0.ffn.{p}_proj{BF8_TILE}" for p in ("gate", "up", "down")}
    else:
        files |= {
            f"layer_{layer}.routed_expert.local_{le}_{p}_dtype_BFLOAT4_B_layout_TILE.tensorbin"
            for le in range(EXPERTS_PER_CHIP)
            for p in ("gate", "up", "down")
        }
    return {name if name.endswith(".tensorbin") else name + ".tensorbin" for name in files}


@pytest.fixture
def indexer_cache(monkeypatch):
    """TtIndexer.check_cache_complete stubbed (its file names belong to TtIndexer and its own tests): records the
    prefixes it is asked about and answers ``complete`` for each."""
    asked: list[str] = []
    state = types.SimpleNamespace(asked=asked, complete=True)

    def check(cache_path, cache_name_prefix, *args, **kwargs):
        asked.append(cache_name_prefix)
        return state.complete

    monkeypatch.setattr(TtIndexer, "check_cache_complete", staticmethod(check))
    return state


def _cache(tmp_path: Path, files) -> Path:
    for name in files:
        (tmp_path / name).touch()
    return tmp_path


def _start_up_check(cache: Path, first_layer: int, num_layers: int = 1, *, hf_config=CONFIG) -> bool:
    """The check as TtPrefillRuntime._build_model calls it for a stage of this model."""
    return TtPrefillTransformer.check_cache_complete(
        cache,
        num_layers,
        EXPERTS_PER_CHIP,
        first_k_dense=MistralLarge4Config.NUM_DENSE_LAYERS,
        first_layer_idx=first_layer,
        is_first_rank=first_layer == 0,
        model_cfg=MistralLarge4Config,
        hf_config=hf_config,
    )


def test_the_schedules_the_test_names_by_hand_are_the_configs():
    assert {i for i, t in enumerate(CONFIG.indexer_types) if t == "shared"} >= SHARED_INDEXER_LAYERS
    assert {i for i, s in enumerate(CONFIG.kv_source_layers) if s != i} == KV_SHARING_LAYERS


# 0 dense + embedding, 1 MoE, 3 NoPE, 17 shared indexer, 35 KV source, 39 and 71 attend to layer 35's KV.
LAYERS = (0, 1, 3, 17, 35, 39, 71)


@pytest.mark.parametrize("layer", LAYERS)
def test_start_up_accepts_exactly_what_the_build_writes(tmp_path, indexer_cache, layer):
    files = _build_files(layer) | ({EMBEDDING} if layer == 0 else set())
    assert _start_up_check(_cache(tmp_path, files), layer)
    # The indexer is asked about on a "full" layer only.
    assert indexer_cache.asked == ([] if layer in SHARED_INDEXER_LAYERS else [f"layer_{layer}.mla"])
    for name in sorted(files):
        if ".mla_repl." in name:
            continue  # (written beside the TP-sharded wkv_b files; the start-up check reads the TP-sharded ones)
        (tmp_path / name).unlink()
        assert not _start_up_check(tmp_path, layer), f"layer {layer}: complete without {name}"
        (tmp_path / name).touch()


@pytest.mark.parametrize("layer", (1, 17, 39))
def test_full_indexer_layer_needs_its_indexer_files(tmp_path, indexer_cache, layer):
    indexer_cache.complete = False
    assert _start_up_check(_cache(tmp_path, _build_files(layer)), layer) == (layer in SHARED_INDEXER_LAYERS)


def test_a_stage_of_several_layers(tmp_path, indexer_cache):
    files = {EMBEDDING} | _build_files(0) | _build_files(1)
    assert _start_up_check(_cache(tmp_path, files), 0, 2)
    assert not _start_up_check(tmp_path, 0, 3), "layer 2 is not in the cache"


def test_without_the_config_the_check_cannot_waive_the_kv_branch(tmp_path, indexer_cache):
    """A caller that passes no hf_config gets the old answer: a KV-sharing layer looks incomplete (no kv_a), the safe
    side; it never accepts a cache the runtime would then fill with placeholders."""
    cache = _cache(tmp_path, _build_files(39))
    assert _start_up_check(cache, 39) and not _start_up_check(cache, 39, hf_config=None)


def test_moe_block_only_is_the_only_moe_difference(tmp_path, indexer_cache):
    """Only this config states MOE_BLOCK_ONLY; the same config without it still asks for TtMoe's gate and shared
    expert."""
    from models.demos.deepseek_v3_d_p.utils.fast_cache_checker import init_checker, report_and_clear

    cache = _cache(tmp_path, _build_files(1))
    not_block_only = type("NotBlockOnly", (MistralLarge4Config,), {"MOE_BLOCK_ONLY": False})
    init_checker(cache)
    try:
        assert TtPrefillBlock.check_cache_complete(
            cache, 1, False, EXPERTS_PER_CHIP, model_cfg=MistralLarge4Config, hf_config=CONFIG
        )
        assert not TtPrefillBlock.check_cache_complete(
            cache, 1, False, EXPERTS_PER_CHIP, model_cfg=not_block_only, hf_config=CONFIG
        )
    finally:
        report_and_clear()


# ---------------------------------------------------------------------------------------------------------------
# The adapter's start-up
# ---------------------------------------------------------------------------------------------------------------


def test_no_pending_entry_for_runtime_start_up():
    assert not [item for item, _ in mistral_large_4.PENDING_FEATURES if item.endswith("5nmd.2.21")]


def test_start_up_is_cache_only():
    assert MistralLarge4Adapter.builds_missing_weight_cache is False


def test_set_lerope_alpha_keeps_a_given_value_and_ignores_other_models():
    adapter = MistralLarge4Adapter()
    given = mistral_large_4_hf_config()
    given.lerope_alpha = [0.5] * 32
    adapter.set_lerope_alpha(given)
    assert given.lerope_alpha == [0.5] * 32
    other = types.SimpleNamespace(lerope=False, lerope_alpha=None)
    adapter.set_lerope_alpha(other)
    assert other.lerope_alpha is None


@pytest.mark.skipif(
    not (Path(MistralLarge4Adapter().hf_model_path) / INDEX_FILE).is_file(), reason="no Mistral Large 4 checkpoint"
)
def test_set_lerope_alpha_from_the_checkpoint():
    adapter = MistralLarge4Adapter()
    config = mistral_large_4_hf_config()
    assert config.lerope_alpha is None
    adapter.set_lerope_alpha(config)
    expected = ML4Checkpoint(adapter.hf_model_path).tensor("lerope.alpha").float()
    assert torch.equal(torch.tensor(config.lerope_alpha), expected) and expected.shape == (32,)
