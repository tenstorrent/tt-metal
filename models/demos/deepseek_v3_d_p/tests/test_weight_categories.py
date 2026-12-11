# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""CPU-only tests of the prefill runner's weight-cache helpers and chunk-size env (no device, no checkpoint)."""

import os

import pytest

from models.demos.deepseek_v3_d_p.tt.runners import weight_categories as wc


def test_format_missing_summarises_layer_ranges():
    assert (
        wc.format_missing({wc.EMBEDDING: [-1], wc.MOE_GATE: [3, 4, 5]}) == "embedding, moe_gate (layers 3..5, 3 total)"
    )


def test_chunk_size_env_selects_chunk_and_default_is_one_place(monkeypatch):
    from models.demos.deepseek_v3_d_p.utils import chunk_config

    monkeypatch.delenv("PREFILL_CHUNK_SIZE", raising=False)
    assert chunk_config.prefill_chunk_tokens() == chunk_config.DEFAULT_PREFILL_CHUNK_TOKENS
    monkeypatch.setenv("PREFILL_CHUNK_SIZE", "2560")
    assert chunk_config.prefill_chunk_tokens() == 2560
    monkeypatch.setenv("PREFILL_CHUNK_SIZE", "")
    assert chunk_config.prefill_chunk_tokens() == chunk_config.DEFAULT_PREFILL_CHUNK_TOKENS


def test_checkpoint_available_needs_a_safetensors_index(tmp_path):
    assert not wc.checkpoint_available("")
    assert not wc.checkpoint_available(tmp_path)  # config-only directory
    (tmp_path / "model.safetensors.index.json").write_text("{}")
    assert wc.checkpoint_available(tmp_path)


_OPT_OUT = (
    "deepseek_v4_pro",
    "deepseek_v4_flash",
    "glm_5_4",
    "kimi_k3",
    "kimi_k3_1",
    "mistral_large_4",
    "mistral_small_4",
)


def _mla_adapters():
    pytest.importorskip("ttnn")
    from models.demos.deepseek_v3_d_p.tt.runners.adapters.mla import MLAPrefillAdapter

    def walk(cls):
        for sub in cls.__subclasses__():
            yield sub
            yield from walk(sub)

    import importlib
    import pkgutil

    import models.demos.deepseek_v3_d_p.tt.runners.adapters as pkg

    for module in pkgutil.iter_modules(pkg.__path__):  # the package __init__ imports only some of them
        importlib.import_module(f"{pkg.__name__}.{module.name}")

    return [c for c in walk(MLAPrefillAdapter) if getattr(c, "name", None)]


def test_mla_adapters_build_missing_cache_by_default_except_the_known_opt_outs():
    adapters = _mla_adapters()
    assert adapters
    for cls in adapters:
        assert cls.builds_missing_weight_cache == (cls.name not in _OPT_OUT), cls.name


def test_checkpoint_layout_matches_the_reader_for_enabled_adapters():
    """The reader hard-codes the DeepSeek-V3 HF key layout; check it against every enabled adapter's checkpoint that is
    readable on this host (skipped elsewhere)."""
    checked = 0
    for cls in _mla_adapters():
        path = os.environ.get("PREFILL_HF_MODEL") or cls.hf_model_default
        if not cls.builds_missing_weight_cache or not wc.checkpoint_available(path):
            continue
        weight_map = wc._Checkpoint(path).weight_map
        for key in (
            "model.embed_tokens.weight",
            "model.norm.weight",
            "lm_head.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.0.post_attention_layernorm.weight",
            "model.layers.0.mlp.gate_proj.weight",
        ):
            assert key in weight_map, f"{cls.name}: {key} not in {path}"
        assert any(k.startswith("model.layers.0.self_attn.") for k in weight_map), cls.name
        checked += 1
    if not checked:
        pytest.skip("no enabled adapter's checkpoint is readable on this host")


def _missing(hf_config, model_cfg, cache_path, num_layers=4):
    return wc.missing_trunk_categories(
        cache_path,
        num_layers=num_layers,
        first_layer_idx=0,
        experts_per_chip=8,
        model_cfg=model_cfg,
        routed_expert_weights_dtype=None,
        is_first_rank=True,
        is_last_rank=False,
        mtp_levels=0,
        kv_only_last_layer=False,
        hf_config=hf_config,
    )


def test_missing_cache_lists_every_category_of_a_deepseek_rank(tmp_path):
    """No cache dir: every piece of a first rank's layers 0..3 (DeepSeek V3.2: 3 dense layers, then MoE) is missing."""
    pytest.importorskip("ttnn")
    from models.demos.deepseek_v3_d_p.reference.deepseek_v3_2_config import DeepseekV32Config, deepseek_v32_hf_config

    missing = _missing(deepseek_v32_hf_config(), DeepseekV32Config, tmp_path / "absent")
    assert missing == {
        wc.EMBEDDING: [-1],
        wc.NORMS: [0, 1, 2, 3],
        wc.MLA: [0, 1, 2, 3],
        wc.DENSE_FFN: [0, 1, 2],
        wc.MOE_GATE: [3],
        wc.SHARED_EXPERTS: [3],
        wc.ROUTED_EXPERTS: [3],
    }


@pytest.mark.parametrize("kv_a_dtype, mla_complete", [("BFLOAT8_B", True), ("BFLOAT16", False)])
def test_mla_cache_counts_the_layer_files_with_kv_a_at_its_dtype(tmp_path, kv_a_dtype, mla_complete):
    """A DeepSeek V3.2 layer-0 cache holding both norms, the q_lora MLA files and the indexer's is complete only when
    kv_a_proj_with_mqa is at bf8, the dtype this model loads it at; a bf16 file is another weight."""
    pytest.importorskip("ttnn")
    from models.demos.deepseek_v3_d_p.reference.deepseek_v3_2_config import DeepseekV32Config, deepseek_v32_hf_config
    from models.demos.deepseek_v3_d_p.tt.mla.indexer import TtIndexer

    tile = "_layout_TILE.tensorbin"
    names = [f"layer_0.{norm}_weight_dtype_BFLOAT16_layout_ROW_MAJOR.tensorbin" for norm in ("attn_norm", "ffn_norm")]
    names += [f"layer_0.mla.{n}_dtype_BFLOAT16_layout_ROW_MAJOR.tensorbin" for n in ("q_a_layernorm", "kv_a_layernorm")]
    names += [f"layer_0.mla.{n}_dtype_BFLOAT8_B{tile}" for n in ("q_a_proj", "q_b_proj", "wkv_b1", "wkv_b2", "o_proj")]
    names.append(f"layer_0.mla.kv_a_proj_with_mqa_dtype_{kv_a_dtype}{tile}")
    names += [glob.replace("*", "layout_TILE") for glob in TtIndexer.cache_globs("layer_0.mla")]
    for name in names:
        (tmp_path / name).touch()

    missing = _missing(deepseek_v32_hf_config(), DeepseekV32Config, tmp_path, num_layers=1)
    assert missing == {wc.EMBEDDING: [-1], wc.DENSE_FFN: [0], **({} if mla_complete else {wc.MLA: [0]})}


@pytest.mark.parametrize(
    "feature, attrs",
    [
        ("direct Q", {"q_lora_rank": None}),
        ("SSMax", {"ssmax_scaling": True}),
        ("KV sharing", {"kv_source_layers": [0, 1, 1, 3]}),
    ],
)
def test_missing_cache_check_refuses_mla_features_it_cannot_check(tmp_path, expect_error, feature, attrs):
    """Its file lists are the q_lora layout with a KV branch per layer: such a model must stay cache-only."""
    pytest.importorskip("ttnn")
    from models.demos.deepseek_v3_d_p.reference.deepseek_v3_2_config import DeepseekV32Config, deepseek_v32_hf_config

    hf_config = deepseek_v32_hf_config()
    vars(hf_config).update(attrs)
    with expect_error(ValueError, feature):
        _missing(hf_config, DeepseekV32Config, tmp_path)


def test_missing_cache_check_refuses_mistral_large_4(tmp_path, expect_error):
    pytest.importorskip("ttnn")
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import (
        MistralLarge4Config,
        mistral_large_4_hf_config,
    )

    with expect_error(ValueError, r"direct Q .*SSMax.*KV sharing.*cache-only"):
        _missing(mistral_large_4_hf_config(), MistralLarge4Config, tmp_path)
