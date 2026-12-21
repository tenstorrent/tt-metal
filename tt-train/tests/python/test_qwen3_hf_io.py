# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3-specific HF config parsing/patching, checkpoint diagnostics, and RoPE negative-control tests.

Shared Qwen3/NanoGPT export, logits parity, missing-tensor, and tied-embedding tests live in ``test_model_hf_io.py``.
"""

from __future__ import annotations

import dataclasses
import importlib
import json
import sys
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

from bf16_ulp import assert_within_bf16_ulp
from hf_io_test_helpers import (
    QWEN3_HEAD_DIM as HEAD_DIM,
    QWEN3_HEADS as HEADS,
    QWEN3_HIDDEN as HIDDEN,
    QWEN3_INTERMEDIATE as INTERMEDIATE,
    QWEN3_KV_HEADS as KV_HEADS,
    QWEN3_LAYERS as LAYERS,
    QWEN3_LOGITS_MAX_ULP as LOGITS_MAX_ULP,
    QWEN3_LOGITS_P99_ULP as LOGITS_P99_ULP,
    QWEN3_ROPE_THETA as ROPE_THETA,
    QWEN3_SEQ as SEQ,
    QWEN3_VOCAB as VOCAB,
    assert_hf_spec_root_contract,
    hf_qwen3,
    ttml_causal_logits,
    ttml_qwen3_config as ttml_config,
)
from llama_safetensors_helpers import save_checkpoint
from ttml.formats import hf
from ttml.formats.hf import HfCheckpoint
from ttml.models import RunnerType, WeightTyingType
from ttml.models.qwen3 import (
    Qwen3,
    Qwen3Config,
    Qwen3RopeScalingConfig,
    create_qwen3_config_from_hf,
    load_from_safetensors,
    patch_hf_config,
)
from ttml.models.qwen3.hf_format import _check_checkpoint

_BASE_HF_DICT = {
    "model_type": "qwen3",
    "vocab_size": VOCAB,
    "hidden_size": HIDDEN,
    "intermediate_size": INTERMEDIATE,
    "num_hidden_layers": LAYERS,
    "num_attention_heads": HEADS,
    "num_key_value_heads": KV_HEADS,
    "head_dim": HEAD_DIM,
    "rms_norm_eps": 1e-5,
    "rope_theta": 250000.0,
    "rope_scaling": None,
}


# ---------------------------------------------------------------------------
# Device-free: Qwen3Config.from_hf / create_qwen3_config_from_hf / patch_hf_config
# ---------------------------------------------------------------------------


def test_qwen3_patch_hf_config_syncs_fields_sliding_window_and_rope(expect_error):
    transformers = pytest.importorskip("transformers")
    cfg = ttml_config(tied=False)
    assert_hf_spec_root_contract(Qwen3, cfg, "ln_fc/weight", expect_error)

    hf_cfg = {
        "tie_word_embeddings": True,
        "vocab_size": 999,
        "num_hidden_layers": LAYERS + 2,
        "layer_types": ["full_attention"] * (LAYERS + 2),
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
    }
    patch_hf_config(cfg, hf_cfg)
    assert hf_cfg["tie_word_embeddings"] is False
    assert hf_cfg["vocab_size"] == VOCAB and hf_cfg["num_hidden_layers"] == LAYERS
    assert "layer_types" not in hf_cfg
    assert hf_cfg["rope_parameters"]["rope_theta"] == ROPE_THETA
    assert transformers.Qwen3Config(**hf_cfg).num_hidden_layers == LAYERS

    dual_q3 = {
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "rope_scaling": {"rope_type": "default"},
    }
    patch_hf_config(dataclasses.replace(cfg, rope_theta=500000.0), dual_q3)
    assert dual_q3["rope_scaling"] is None and "rope_theta" not in dual_q3
    assert transformers.Qwen3Config(**dual_q3).rope_parameters["rope_theta"] == 500000.0

    sw_cfg = {
        "use_sliding_window": True,
        "layer_types": ["full_attention", "sliding_attention"],
        "hidden_act": "gelu",
    }
    patch_hf_config(cfg, sw_cfg)
    assert sw_cfg["use_sliding_window"] is False and "layer_types" not in sw_cfg and sw_cfg["hidden_act"] == "silu"

    minimal_cfg: dict = {}
    scaled = dataclasses.replace(
        cfg, rope_scaling=Qwen3RopeScalingConfig(scaling_factor=8.0, original_context_length=8192)
    )
    patch_hf_config(scaled, minimal_cfg)
    assert "attention_bias" not in minimal_cfg
    assert minimal_cfg["rope_theta"] == ROPE_THETA and minimal_cfg["rope_scaling"]["factor"] == 8.0
    assert transformers.Qwen3Config(**minimal_cfg).rope_parameters["rope_theta"] == ROPE_THETA

    legacy_theta_10k: dict = {}
    patch_hf_config(dataclasses.replace(cfg, rope_theta=10000.0), legacy_theta_10k)
    assert legacy_theta_10k["rope_theta"] == 10000.0

    biased_cfg = dataclasses.replace(ttml_config(tied=False, bias=True), rms_norm_eps=1e-5)
    biased_hf: dict = {"attention_bias": False}
    patch_hf_config(biased_cfg, biased_hf)
    assert biased_hf["attention_bias"] is True and biased_hf["rms_norm_eps"] == 1e-5


def test_qwen3_config_from_hf_parses_path_mapping_and_v4_v5_rope(tmp_path, expect_error):
    transformers = pytest.importorskip("transformers")

    # Path (dir and file), Mapping, and transformers.Qwen3Config all parse identically.
    cfg_file = tmp_path / "config.json"
    cfg_file.write_text(json.dumps(_BASE_HF_DICT), encoding="utf-8")
    from_dir = Qwen3Config.from_hf(tmp_path, SEQ)
    from_file = Qwen3Config.from_hf(cfg_file, SEQ)
    from_map = Qwen3Config.from_hf(_BASE_HF_DICT, SEQ)
    from_ns = create_qwen3_config_from_hf(SimpleNamespace(**_BASE_HF_DICT), SEQ)
    expected_base = Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=VOCAB,
        max_position_embeddings=SEQ,
        rms_norm_eps=1e-5,
        attention_bias=False,
        rope_theta=250000.0,
        weight_tying=WeightTyingType.Disabled,
    )
    assert from_dir == from_file == from_map == from_ns == expected_base

    tied_biased = Qwen3Config.from_hf(
        {**_BASE_HF_DICT, "tie_word_embeddings": True, "attention_bias": True},
        SEQ,
        attention_dropout=0.1,
    )
    assert (
        tied_biased.weight_tying == WeightTyingType.Enabled
        and tied_biased.attention_bias is True
        and tied_biased.attention_dropout == 0.1
    )
    mem_eff = create_qwen3_config_from_hf(_BASE_HF_DICT, SEQ, runner_type=RunnerType.MemoryEfficient)
    assert mem_eff.runner_type == RunnerType.MemoryEfficient

    bad_json = tmp_path / "bad.json"
    bad_json.write_text("[]", encoding="utf-8")
    with expect_error(ValueError, "must contain a JSON object"):
        Qwen3Config.from_hf(bad_json, SEQ)

    v5_hf_cfg = transformers.Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=VOCAB,
        rope_parameters={
            "rope_type": "llama3",
            "rope_theta": 500000.0,
            "factor": 8.0,
            "original_max_position_embeddings": 8192,
            "high_freq_factor": 4.0,
            "low_freq_factor": 1.0,
        },
    )
    parsed_v5 = create_qwen3_config_from_hf(v5_hf_cfg, SEQ)
    assert parsed_v5.rope_theta == 500000.0
    assert parsed_v5.rope_scaling == Qwen3RopeScalingConfig(
        scaling_factor=8.0, original_context_length=8192, high_freq_factor=4.0, low_freq_factor=1.0
    )

    v4_llama3 = {
        **_BASE_HF_DICT,
        "rope_scaling": {
            "rope_type": None,
            "type": "llama3",
            "factor": 16.0,
            "original_max_position_embeddings": 4096,
            "high_freq_factor": 5.0,
            "low_freq_factor": 2.0,
        },
    }
    assert Qwen3Config.from_hf(v4_llama3, SEQ).rope_scaling == Qwen3RopeScalingConfig(
        scaling_factor=16.0, original_context_length=4096, high_freq_factor=5.0, low_freq_factor=2.0
    )

    # Null rope_theta / rms_norm_eps / head_dim / num_key_value_heads default cleanly.
    assert (
        Qwen3Config.from_hf(
            {**_BASE_HF_DICT, "rope_parameters": {"rope_type": None, "rope_theta": None}}, SEQ
        ).rope_theta
        == 250000.0
    )
    assert (
        Qwen3Config.from_hf(
            {**_BASE_HF_DICT, "rope_theta": None, "rope_parameters": {"rope_type": "default", "rope_theta": None}}, SEQ
        ).rope_theta
        == 1000000.0
    )
    assert Qwen3Config.from_hf({**_BASE_HF_DICT, "head_dim": None}, SEQ).head_dim == HIDDEN // HEADS
    null_defaults = Qwen3Config.from_hf(
        {**_BASE_HF_DICT, "rms_norm_eps": None, "num_key_value_heads": None, "attention_bias": None}, SEQ
    )
    assert (
        null_defaults.rms_norm_eps == 1e-6
        and null_defaults.num_key_value_heads == HEADS
        and null_defaults.attention_bias is False
    )
    assert (
        Qwen3Config.from_hf(
            {
                **_BASE_HF_DICT,
                "rope_theta": 500000.0,
                "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
                "rope_scaling": {"rope_type": "default"},
            },
            SEQ,
        ).rope_theta
        == 500000.0
    )


@pytest.mark.parametrize(
    ("patch", "error_cls", "message"),
    [
        ({"model_type": "llama"}, ValueError, "not a Qwen3 checkpoint"),
        ({"quantization_config": {"quant_method": "fp8"}}, ValueError, "quantized checkpoints"),
        ({"hidden_act": "gelu"}, ValueError, "hidden_act 'gelu' is not supported"),
        ({"use_sliding_window": True}, ValueError, "sliding-window attention is not supported"),
        (
            {"layer_types": ["full_attention", "sliding_attention"]},
            ValueError,
            "sliding-window attention is not supported",
        ),
        ({"rope_parameters": "yarn"}, TypeError, "rope_parameters must be a mapping or None"),
        ({"rope_scaling": "yarn"}, TypeError, "rope_scaling must be a mapping or None"),
        ({"rope_parameters": {"rope_type": "yarn", "factor": 4.0}}, ValueError, "rope type 'yarn' is not supported"),
        ({"rope_parameters": {"rope_type": ""}}, ValueError, "rope type '' is not supported"),
        (
            {"rope_scaling": {"rope_type": "default", "type": "yarn", "factor": 4.0}},
            ValueError,
            "conflicting rope_type",
        ),
        ({"rope_scaling": {"rope_type": "default", "factor": 40.0}}, ValueError, "unrecognized rope scaling config"),
        ({"rope_scaling": {"factor": 4.0}}, ValueError, "unrecognized rope scaling config"),
        ({"rope_parameters": {"factor": 4.0}}, ValueError, "unrecognized rope scaling config"),
        (
            {"rope_parameters": {"full_attention": {"rope_type": "yarn"}}},
            ValueError,
            "unrecognized rope scaling config",
        ),
        (
            {
                "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000.0},
                "rope_scaling": {"rope_type": "yarn", "factor": 4.0},
            },
            ValueError,
            "rope type 'yarn' is not supported",
        ),
        (
            {
                "rope_scaling": {},
                "rope_parameters": {"rope_type": "yarn", "rope_theta": 1_000_000.0, "factor": 4.0},
            },
            ValueError,
            "rope type 'yarn' is not supported",
        ),
        ({"rope_parameters": {"rope_type": "llama3", "factor": 8.0}}, ValueError, "requires positive 'factor'"),
        (
            {"rope_parameters": {"rope_type": "llama3", "factor": 0.0, "original_max_position_embeddings": 8192}},
            ValueError,
            "requires positive 'factor'",
        ),
        (
            {"rope_parameters": {"rope_type": "llama3", "factor": False, "original_max_position_embeddings": 8192}},
            ValueError,
            "requires positive 'factor'",
        ),
        (
            {"rope_parameters": {"rope_type": "llama3", "factor": 8.0, "original_max_position_embeddings": 0}},
            ValueError,
            "requires positive 'factor'",
        ),
        (
            {
                "rope_parameters": {
                    "rope_type": "llama3",
                    "factor": float("nan"),
                    "original_max_position_embeddings": 8192,
                }
            },
            ValueError,
            "requires positive 'factor'",
        ),
        (
            {
                "rope_parameters": {
                    "rope_type": "llama3",
                    "factor": 8.0,
                    "original_max_position_embeddings": 8192,
                    "low_freq_factor": 4.0,
                    "high_freq_factor": 2.0,
                }
            },
            ValueError,
            "low_freq_factor < high_freq_factor",
        ),
        ({"rope_theta": -1.0}, ValueError, "rope_theta must be a finite positive"),
        ({"rms_norm_eps": 0.0}, ValueError, "rms_norm_eps must be a finite positive"),
        ({"num_attention_heads": 0, "head_dim": None}, ValueError, "num_attention_heads must be positive"),
        ({"hidden_size": None, "head_dim": None}, TypeError, "hidden_size must be int"),
        ({"num_attention_heads": 4, "num_key_value_heads": 3}, ValueError, "must be divisible by num_key_value_heads"),
        ({"head_dim": 63}, ValueError, "head_dim must be even"),
        ({"layer_types": ["full_attention", "linear_attention"]}, ValueError, "unsupported layer_types"),
        ({"layer_types": "sliding_attention"}, TypeError, "layer_types must be an iterable"),
        ({"layer_types": {"full_attention": "sliding_attention"}}, TypeError, "layer_types must be an iterable"),
        ({"layer_types": {}}, TypeError, "layer_types must be an iterable"),
        ({"layer_types": bytearray(b"sliding_attention")}, TypeError, "layer_types must be an iterable"),
        ({"attention_bias": "false"}, TypeError, "attention_bias must be bool or None"),
        ({"tie_word_embeddings": "false"}, TypeError, "tie_word_embeddings must be bool or None"),
        (
            {
                "rope_parameters": {
                    "rope_type": "llama3",
                    "factor": 8.0,
                    "original_max_position_embeddings": 8192,
                    "partial_rotary_factor": 0.5,
                }
            },
            ValueError,
            "unrecognized llama3 rope scaling keys",
        ),
        (
            {"hidden_size": 65, "num_attention_heads": 4, "head_dim": None},
            ValueError,
            "divisible by num_attention_heads",
        ),
    ],
)
def test_qwen3_config_from_hf_rejects_invalid_configs(expect_error, patch, error_cls, message):
    with expect_error(error_cls, message):
        Qwen3Config.from_hf({**_BASE_HF_DICT, **patch}, SEQ)


def test_qwen3_shim_export_wrapper_checkpoint_diagnostics_and_bias_guard(tmp_path, monkeypatch, expect_error):
    cfg = ttml_config(tied=False)
    sys.modules.pop("ttml.models.qwen3.safetensors_loader", None)
    with pytest.warns(DeprecationWarning, match="ttml.models.qwen3.hf_format"):
        shim = importlib.import_module("ttml.models.qwen3.safetensors_loader")

    captured_export: list[tuple] = []
    monkeypatch.setattr(hf, "export", lambda m, out_dir, **kw: (captured_export.append((m, out_dir, kw)) or out_dir))
    fake_wrapper = SimpleNamespace(parameters=lambda: {"Wrapper/ln_fc/weight": None})
    with pytest.warns(DeprecationWarning, match="export_hf_model is deprecated"):
        ret = shim.export_hf_model(fake_wrapper, cfg, tmp_path / "shim_out", hf_source_dir=tmp_path)
    assert ret == str(tmp_path / "shim_out")
    assert captured_export[0][2]["hf_source_dir"] == tmp_path and captured_export[0][2]["dtype"] == ml_dtypes.bfloat16
    assert "Wrapper/ln_fc/weight" in captured_export[0][2]["spec"](["Wrapper/ln_fc/weight"]).ttml_names
    with pytest.warns(DeprecationWarning, match="export_hf_model is deprecated"):
        shim.export_hf_model(fake_wrapper, cfg, tmp_path / "shim_out2", hf_source_dir=tmp_path / "missing_src")
    assert captured_export[1][2]["hf_source_dir"] is None

    # _check_checkpoint diagnostics: q_norm mismatch, k_proj mismatch, non-divisible rows.
    for sub, tensors, msg in (
        (
            "bad_norm",
            {
                "model.layers.0.self_attn.q_proj.weight": np.zeros((HEADS * HEAD_DIM, HIDDEN), np.float32),
                "model.layers.0.self_attn.k_proj.weight": np.zeros((KV_HEADS * HEAD_DIM, HIDDEN), np.float32),
                "model.layers.0.self_attn.q_norm.weight": np.zeros((HEAD_DIM // 2,), np.float32),
            },
            f"Set head_dim={HEAD_DIM // 2}",
        ),
        (
            "bad_k",
            {
                "model.layers.0.self_attn.q_proj.weight": np.zeros((HEADS * HEAD_DIM, HIDDEN), np.float32),
                "model.layers.0.self_attn.k_proj.weight": np.zeros((KV_HEADS * (HEAD_DIM // 2), HIDDEN), np.float32),
            },
            f"num_key_value_heads.*set head_dim={HEAD_DIM // 2}",
        ),
        (
            "bad_nondiv",
            {"model.layers.0.self_attn.q_proj.weight": np.zeros((HEADS * HEAD_DIM + 1, HIDDEN), np.float32)},
            f"Adjust num_attention_heads and head_dim so they multiply to {HEADS * HEAD_DIM + 1}",
        ),
    ):
        d = tmp_path / sub
        d.mkdir()
        save_checkpoint(d, tensors)
        with HfCheckpoint(d) as ckpt, expect_error(RuntimeError, msg):
            _check_checkpoint(ckpt, cfg)

    # prepare_load refuses shipped attention biases when attention_bias=False and uncovered params.
    untied_names = frozenset(Qwen3.hf_spec(cfg).ttml_names)
    bias_dir = tmp_path / "shipped_bias"
    bias_dir.mkdir()
    save_checkpoint(
        bias_dir,
        {
            "model.layers.0.self_attn.q_proj.weight": np.zeros((HEADS * HEAD_DIM, HIDDEN), np.float32),
            "model.layers.0.self_attn.k_proj.weight": np.zeros((KV_HEADS * HEAD_DIM, HIDDEN), np.float32),
            "model.layers.0.self_attn.q_proj.bias": np.zeros((HEADS * HEAD_DIM,), np.float32),
        },
    )
    untied_spec = Qwen3.hf_spec(cfg, untied_names)
    with HfCheckpoint(bias_dir) as ckpt, expect_error(RuntimeError, "attention bias tensor"):
        untied_spec.prepare_load(ckpt, untied_names, untied_spec)

    tied_spec = Qwen3.hf_spec(ttml_config(tied=True), untied_names)
    ok_dir = tmp_path / "ok_shapes"
    ok_dir.mkdir()
    save_checkpoint(
        ok_dir,
        {
            "model.layers.0.self_attn.q_proj.weight": np.zeros((HEADS * HEAD_DIM, HIDDEN), np.float32),
            "model.layers.0.self_attn.k_proj.weight": np.zeros((KV_HEADS * HEAD_DIM, HIDDEN), np.float32),
        },
    )
    with HfCheckpoint(ok_dir) as ckpt, expect_error(RuntimeError, "no rule feeds.*Qwen3/tok_emb/weight"):
        tied_spec.prepare_load(ckpt, untied_names, tied_spec)


# ---------------------------------------------------------------------------
# Device: Qwen3-specific error diagnostics & RoPE negative control
# ---------------------------------------------------------------------------


@pytest.mark.requires_device
def test_a_config_with_the_wrong_head_dim_names_the_fix(tmp_path, expect_error):
    hf_qwen3(tmp_path, tied=False)
    config = dataclasses.replace(ttml_config(tied=False), head_dim=HEAD_DIM * 2)
    with expect_error(RuntimeError, f"set head_dim={HEAD_DIM}"):
        load_from_safetensors(Qwen3(config), tmp_path, config)


@pytest.mark.requires_device
def test_kv_head_mismatch_is_refused_not_zero_padded(tmp_path, expect_error):
    """A smaller-KV checkpoint must be refused rather than silently zero-padding V in kv_proj."""
    source = tmp_path / "source"
    hf_qwen3(source, tied=False)
    bigger_kv_model = Qwen3(dataclasses.replace(ttml_config(tied=False), num_key_value_heads=KV_HEADS * 2))
    with expect_error(RuntimeError, "canonical shape.*does not match expected 2-D"):
        load_from_safetensors(bigger_kv_model, source, ttml_config(tied=False))


@pytest.mark.requires_device
def test_logits_check_catches_unpermuted_rope(tmp_path, monkeypatch, expect_error):
    """Negative control: skipping Q/K RoPE unpermute fails the ULP bound."""
    from ttml.formats import _spec as formats_spec_mod

    ids, expected = hf_qwen3(tmp_path, tied=False)
    monkeypatch.setattr(formats_spec_mod, "unpermute_proj_rows", lambda w, _heads, _rotary=None: w)
    model = Qwen3(ttml_config(tied=False))
    load_from_safetensors(model, tmp_path)
    got = ttml_causal_logits(model, ids, SEQ, VOCAB)
    with expect_error(AssertionError, "unpermuted RoPE: ulp="):
        assert_within_bf16_ulp(got, expected, "unpermuted RoPE", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0)
