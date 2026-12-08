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


def test_mla_cache_complete_wants_q_proj_only_from_a_direct_q_model(tmp_path):
    """A model whose config states no q_lora (Q_LORA_RANK None) is complete with `q_proj` and without the q_lora
    weights; a q_lora model is the reverse. Either cache must read as incomplete for the other kind of model."""
    pytest.importorskip("ttnn")
    from models.demos.deepseek_v3_d_p.reference.mistral_large_4_config import MistralLarge4Config
    from models.demos.deepseek_v3_d_p.reference.mistral_small_4_config import MistralSmall4Config
    from models.demos.deepseek_v3_d_p.tt.mla import ttMLA
    from models.demos.deepseek_v3_d_p.utils import fast_cache_checker

    def complete(model_cfg):
        fast_cache_checker.init_checker(tmp_path)
        try:
            return wc._mla_cache_complete(tmp_path, "layer_0", 0, model_cfg, None, 4)
        finally:
            fast_cache_checker.report_and_clear()

    for name in ttMLA.weight_names(direct_q=True):
        (tmp_path / f"layer_0.mla.{name}_dtype_x.tensorbin").touch()
    # kv_a_proj_with_mqa counts only at the dtype the model loads it at (KV_A_PROJ_BF16).
    (tmp_path / "layer_0.mla.kv_a_proj_with_mqa_dtype_x.tensorbin").unlink()
    (tmp_path / "layer_0.mla.kv_a_proj_with_mqa_dtype_BFLOAT8_B_layout_TILE.tensorbin").touch()
    (tmp_path / "layer_0.mla.ssmax_dtype_x.tensorbin").touch()
    assert not complete(MistralLarge4Config)  # a bfloat8_b kv_a_proj is not this model's bfloat16 one
    (tmp_path / "layer_0.mla.kv_a_proj_with_mqa_dtype_BFLOAT16_layout_TILE.tensorbin").touch()
    (tmp_path / "layer_0.mla.ssmax_dtype_x.tensorbin").unlink()
    assert not complete(MistralLarge4Config)  # the model has SSMax (SSMAX_SCALING): its weight is part of the cache
    (tmp_path / "layer_0.mla.ssmax_dtype_x.tensorbin").touch()
    assert complete(MistralLarge4Config)
    assert not complete(MistralSmall4Config)

    q_proj = tmp_path / "layer_0.mla.q_proj_dtype_x.tensorbin"
    q_proj.unlink()
    assert not complete(MistralLarge4Config)

    for name in ttMLA.weight_names():
        (tmp_path / f"layer_0.mla.{name}_dtype_x.tensorbin").touch()
    assert complete(MistralSmall4Config)
    assert not complete(MistralLarge4Config)  # a q_lora cache holds no q_proj


_OPT_OUT = ("deepseek_v4_pro", "deepseek_v4_flash", "kimi_k3", "kimi_k3_1", "mistral_large_4", "mistral_small_4")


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
