# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3's HF table (``ttml.models.qwen3.hf_format`` / ``Qwen3.hf_spec``), against checkpoints ``transformers`` saves.

Loading and exporting both read the table, so a round trip alone would pass with a mapping wrong in both directions;
the logits test against ``transformers`` is what pins the mapping itself (the RoPE permutes, the fused ``[K; V]``,
the QK-norm order, and attention biases).
"""

from __future__ import annotations

import dataclasses
import importlib
import sys
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

import ttml.distributed_checkpointing as dcp
import ttnn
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
    assert_hf_reloaded_matches,
    assert_hf_spec_root_contract,
    hf_qwen3,
    ttml_causal_logits,
    ttml_qwen3_config as ttml_config,
)
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir
from ttml.formats import hf
from ttml.formats.hf import HfCheckpoint
from ttml.models.qwen3 import (
    Qwen3,
    Qwen3RopeScalingConfig,
    create_qwen3_config_from_hf,
    load_from_safetensors,
    patch_hf_config,
)
from ttml.models.qwen3.hf_format import _check_checkpoint

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_numpy = pytest.importorskip("safetensors.numpy")

CASES = [(False, False), (True, False), (False, True)]
IDS = ["untied", "tied", "untied_bias"]


@pytest.mark.parametrize("tied,bias", CASES, ids=IDS)
def test_the_spec_names_every_tensor_transformers_saves(tmp_path, tied, bias):
    """Device-free: ``Qwen3.hf_spec`` and a ``save_pretrained`` checkpoint agree on every name and shape."""
    hf_qwen3(tmp_path, tied, bias)
    saved = {name: value.shape for name, value in read_safetensors_dir(tmp_path).items()}
    spec = Qwen3.hf_spec(ttml_config(tied, bias))
    held = {ref.name: ref.shape for rule in spec.rules for ref in rule.target.tensors}
    assert held == saved


def test_create_qwen3_config_from_hf_and_patch_hf_config(expect_error):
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
    assert hf_cfg["vocab_size"] == VOCAB
    assert hf_cfg["num_hidden_layers"] == LAYERS
    assert "layer_types" not in hf_cfg
    assert hf_cfg["rope_parameters"]["rope_theta"] == ROPE_THETA
    assert transformers.Qwen3Config(**hf_cfg).num_hidden_layers == LAYERS

    # Dual-key rope_parameters + default rope_scaling clears rope_scaling and does not inject top-level rope_theta.
    dual_q3 = {
        "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
        "rope_scaling": {"rope_type": "default"},
    }
    patch_hf_config(dataclasses.replace(cfg, rope_theta=500000.0), dual_q3)
    assert dual_q3["rope_scaling"] is None
    assert "rope_theta" not in dual_q3
    assert transformers.Qwen3Config(**dual_q3).rope_parameters["rope_theta"] == 500000.0

    # Sliding-window attention and non-silu hidden_act are cleared/synced to match TTML Qwen3's full-attention SwiGLU.
    sw_cfg = {
        "use_sliding_window": True,
        "layer_types": ["full_attention", "sliding_attention"],
        "hidden_act": "gelu",
    }
    patch_hf_config(cfg, sw_cfg)
    assert sw_cfg["use_sliding_window"] is False
    assert "layer_types" not in sw_cfg
    assert sw_cfg["hidden_act"] == "silu"

    # Omitted attention_bias matching HF's False default is not injected; transformers' Qwen3Config defaults
    # rope_theta to 10_000.0 (both v4 and v5) while TTML's Qwen3Config defaults to 1_000_000.0, so write rope_theta
    # explicitly under the legacy schema.
    minimal_cfg: dict = {}
    scaled = dataclasses.replace(
        cfg,
        rope_scaling=Qwen3RopeScalingConfig(scaling_factor=8.0, original_context_length=8192),
    )
    patch_hf_config(scaled, minimal_cfg)
    assert "attention_bias" not in minimal_cfg
    assert minimal_cfg["rope_theta"] == ROPE_THETA
    assert minimal_cfg["rope_scaling"]["rope_type"] == "llama3"
    assert minimal_cfg["rope_scaling"]["factor"] == 8.0
    assert transformers.Qwen3Config(**minimal_cfg).rope_parameters["rope_theta"] == ROPE_THETA

    legacy_theta_10k: dict = {}
    patch_hf_config(dataclasses.replace(cfg, rope_theta=10000.0), legacy_theta_10k)
    assert legacy_theta_10k["rope_theta"] == 10000.0
    assert transformers.Qwen3Config(**legacy_theta_10k).rope_parameters["rope_theta"] == 10000.0

    dual_theta_10k = {
        "rope_parameters": {"rope_type": "default", "rope_theta": 500000.0},
        "rope_scaling": {"rope_type": "default"},
    }
    patch_hf_config(dataclasses.replace(cfg, rope_theta=10000.0, rope_scaling=scaled.rope_scaling), dual_theta_10k)
    assert dual_theta_10k["rope_theta"] == 10000.0
    assert transformers.Qwen3Config(**dual_theta_10k).rope_parameters["rope_theta"] == 10000.0

    # attention_bias=True and non-default rms_norm_eps must be synced.
    biased_cfg = dataclasses.replace(ttml_config(tied=False, bias=True), rms_norm_eps=1e-5)
    biased_hf: dict = {"attention_bias": False}
    patch_hf_config(biased_cfg, biased_hf)
    assert biased_hf["attention_bias"] is True
    assert biased_hf["rms_norm_eps"] == 1e-5

    # create_qwen3_config_from_hf reads v5 rope_parameters (default & llama3) and v4 rope_scaling fallback.
    v5_hf_cfg = transformers.Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=VOCAB,
        rope_parameters={"rope_type": "default", "rope_theta": 500000.0},
    )
    assert create_qwen3_config_from_hf(v5_hf_cfg, SEQ).rope_theta == 500000.0

    v5_llama3_cfg = transformers.Qwen3Config(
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
    parsed_v5_llama3 = create_qwen3_config_from_hf(v5_llama3_cfg, SEQ)
    assert parsed_v5_llama3.rope_theta == 500000.0
    assert parsed_v5_llama3.rope_scaling == Qwen3RopeScalingConfig(
        scaling_factor=8.0, original_context_length=8192, high_freq_factor=4.0, low_freq_factor=1.0
    )

    yarn_hf_cfg = transformers.Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=VOCAB,
        rope_parameters={
            "rope_type": "yarn",
            "rope_theta": ROPE_THETA,
            "factor": 4.0,
            "original_max_position_embeddings": 32768,
        },
    )
    with expect_error(ValueError, "rope type 'yarn' is not supported"):
        create_qwen3_config_from_hf(yarn_hf_cfg, SEQ)

    # v4 fallback, attention_bias defaulting to False, and null rope_theta / rope_type / incomplete llama3 guards.
    v4_default = SimpleNamespace(
        vocab_size=VOCAB,
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        rms_norm_eps=1e-5,
        rope_theta=250000.0,
        rope_scaling=None,
    )
    parsed_v4_default = create_qwen3_config_from_hf(v4_default, SEQ)
    assert parsed_v4_default.rope_theta == 250000.0
    assert parsed_v4_default.attention_bias is False
    assert parsed_v4_default.rope_scaling == Qwen3RopeScalingConfig()

    v4_llama3 = SimpleNamespace(
        **{
            **v4_default.__dict__,
            "rope_scaling": {
                "rope_type": None,
                "type": "llama3",
                "factor": 16.0,
                "original_max_position_embeddings": 4096,
                "high_freq_factor": 5.0,
                "low_freq_factor": 2.0,
            },
        }
    )
    parsed_v4_llama3 = create_qwen3_config_from_hf(v4_llama3, SEQ)
    assert parsed_v4_llama3.rope_scaling == Qwen3RopeScalingConfig(
        scaling_factor=16.0, original_context_length=4096, high_freq_factor=5.0, low_freq_factor=2.0
    )

    null_theta = SimpleNamespace(**{**v4_default.__dict__, "rope_parameters": {"rope_type": None, "rope_theta": None}})
    assert create_qwen3_config_from_hf(null_theta, SEQ).rope_theta == 250000.0
    all_null_theta = SimpleNamespace(
        **{**v4_default.__dict__, "rope_theta": None, "rope_parameters": {"rope_type": "default", "rope_theta": None}}
    )
    assert create_qwen3_config_from_hf(all_null_theta, SEQ).rope_theta == 1000000.0

    incomplete_llama3 = SimpleNamespace(
        **{**v4_default.__dict__, "rope_parameters": {"rope_type": "llama3", "factor": 8.0}}
    )
    with expect_error(ValueError, "requires positive 'factor' and positive int 'original_max_position_embeddings'"):
        create_qwen3_config_from_hf(incomplete_llama3, SEQ)

    for bad_rp in (
        {"rope_type": "llama3", "factor": 0.0, "original_max_position_embeddings": 8192},
        {"rope_type": "llama3", "factor": False, "original_max_position_embeddings": 8192},
        {"rope_type": "llama3", "factor": 8.0, "original_max_position_embeddings": 0},
        {"rope_type": "llama3", "factor": float("nan"), "original_max_position_embeddings": 8192},
    ):
        with expect_error(ValueError, "requires positive 'factor'"):
            create_qwen3_config_from_hf(SimpleNamespace(**{**v4_default.__dict__, "rope_parameters": bad_rp}), SEQ)

    with expect_error(ValueError, "low_freq_factor < high_freq_factor"):
        create_qwen3_config_from_hf(
            SimpleNamespace(
                **{
                    **v4_default.__dict__,
                    "rope_parameters": {
                        "rope_type": "llama3",
                        "factor": 8.0,
                        "original_max_position_embeddings": 8192,
                        "low_freq_factor": 4.0,
                        "high_freq_factor": 2.0,
                    },
                }
            ),
            SEQ,
        )

    with expect_error(ValueError, "rope type '' is not supported"):
        create_qwen3_config_from_hf(
            SimpleNamespace(**{**v4_default.__dict__, "rope_parameters": {"rope_type": ""}}), SEQ
        )
    # Dual-key rope_scaling takes precedence over rope_parameters (matching transformers v5); non-mapping raises TypeError.
    with expect_error(ValueError, "rope type 'yarn' is not supported"):
        create_qwen3_config_from_hf(
            SimpleNamespace(
                **{
                    **v4_default.__dict__,
                    "rope_parameters": {"rope_type": "default", "rope_theta": 1_000_000.0},
                    "rope_scaling": {"rope_type": "yarn", "factor": 4.0},
                }
            ),
            SEQ,
        )
    # Empty rope_scaling={} does not mask YaRN in rope_parameters; typeless scaling dicts are rejected;
    # non-empty rope_scaling without rope_theta falls back to top-level rope_theta (matching transformers v5).
    with expect_error(ValueError, "rope type 'yarn' is not supported"):
        create_qwen3_config_from_hf(
            SimpleNamespace(
                **{
                    **v4_default.__dict__,
                    "rope_scaling": {},
                    "rope_parameters": {"rope_type": "yarn", "rope_theta": 1_000_000.0, "factor": 4.0},
                }
            ),
            SEQ,
        )
    for bad_rope in (
        {"rope_scaling": {"factor": 4.0}},
        {"rope_parameters": {"factor": 4.0}},
        {"rope_parameters": {"full_attention": {"rope_type": "yarn", "factor": 4.0}}},
    ):
        with expect_error(ValueError, "unrecognized rope scaling config"):
            create_qwen3_config_from_hf(SimpleNamespace(**{**v4_default.__dict__, **bad_rope}), SEQ)
    assert (
        create_qwen3_config_from_hf(
            SimpleNamespace(
                **{
                    **v4_default.__dict__,
                    "rope_theta": 500000.0,
                    "rope_parameters": {"rope_type": "default", "rope_theta": 10000.0},
                    "rope_scaling": {"rope_type": "default"},
                }
            ),
            SEQ,
        ).rope_theta
        == 500000.0
    )
    with expect_error(TypeError, "rope_parameters must be a mapping or None"):
        create_qwen3_config_from_hf(SimpleNamespace(**{**v4_default.__dict__, "rope_parameters": "yarn"}), SEQ)
    with expect_error(ValueError, "sliding-window attention is not supported"):
        create_qwen3_config_from_hf(SimpleNamespace(**{**v4_default.__dict__, "use_sliding_window": True}), SEQ)
    with expect_error(ValueError, "sliding-window attention is not supported"):
        create_qwen3_config_from_hf(
            SimpleNamespace(**{**v4_default.__dict__, "layer_types": ["full_attention", "sliding_attention"]}), SEQ
        )
    with expect_error(ValueError, "hidden_act 'gelu' is not supported"):
        create_qwen3_config_from_hf(SimpleNamespace(**{**v4_default.__dict__, "hidden_act": "gelu"}), SEQ)
    assert (
        create_qwen3_config_from_hf(SimpleNamespace(**{**v4_default.__dict__, "head_dim": None}), SEQ).head_dim
        == HIDDEN // HEADS
    )


def test_qwen3_shim_ranks_wrapper_dispatch_and_checkpoint_guards(tmp_path, monkeypatch, expect_error):
    cfg = ttml_config(tied=False)

    sys.modules.pop("ttml.models.qwen3.safetensors_loader", None)
    with pytest.warns(DeprecationWarning, match="ttml.models.qwen3.hf_format"):
        shim = importlib.import_module("ttml.models.qwen3.safetensors_loader")
    assert shim.load_from_safetensors is load_from_safetensors
    assert shim.patch_hf_config is patch_hf_config

    # Wrapper modules (no hf_spec attribute) work when config is passed to load_from_safetensors or export_hf_model.
    captured_export: list[tuple] = []
    monkeypatch.setattr(hf, "export", lambda m, out_dir, **kw: (captured_export.append((m, out_dir, kw)) or out_dir))
    fake_wrapper = SimpleNamespace(parameters=lambda: {"Wrapper/ln_fc/weight": None})
    with pytest.warns(DeprecationWarning, match="export_hf_model is deprecated"):
        ret = shim.export_hf_model(fake_wrapper, cfg, tmp_path / "shim_out", hf_source_dir=tmp_path)
    assert ret == str(tmp_path / "shim_out")
    assert len(captured_export) == 1
    assert captured_export[0][2]["hf_source_dir"] == tmp_path
    assert captured_export[0][2]["dtype"] == ml_dtypes.bfloat16
    export_spec = captured_export[0][2]["spec"](["Wrapper/ln_fc/weight"])
    assert "Wrapper/ln_fc/weight" in export_spec.ttml_names
    with pytest.warns(DeprecationWarning, match="export_hf_model is deprecated"):
        shim.export_hf_model(fake_wrapper, cfg, tmp_path / "shim_out2", hf_source_dir=tmp_path / "missing_src")
    assert captured_export[1][2]["hf_source_dir"] is None
    assert captured_export[1][2]["dtype"] == ml_dtypes.bfloat16

    load_calls: list[tuple] = []
    monkeypatch.setattr(hf, "load", lambda m, p, **kw: load_calls.append((m, p, kw)) or "ok")
    assert load_from_safetensors(fake_wrapper, tmp_path, ranks=[0]) == "ok"
    assert load_from_safetensors(fake_wrapper, tmp_path, cfg, ranks=[0]) == "ok"
    assert load_calls[0] == (fake_wrapper, tmp_path, {"ranks": [0]})
    assert load_calls[1][2]["ranks"] == [0]
    load_spec = load_calls[1][2]["spec"](["Wrapper/ln_fc/weight"])
    assert "Wrapper/ln_fc/weight" in load_spec.ttml_names

    # _check_checkpoint diagnostics: q_norm mismatch, k_proj mismatch, non-divisible rows fallback.
    bad_norm = tmp_path / "bad_norm"
    bad_norm.mkdir()
    safetensors_numpy.save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": np.zeros((HEADS * HEAD_DIM, HIDDEN), np.float32),
            "model.layers.0.self_attn.k_proj.weight": np.zeros((KV_HEADS * HEAD_DIM, HIDDEN), np.float32),
            "model.layers.0.self_attn.q_norm.weight": np.zeros((HEAD_DIM // 2,), np.float32),
        },
        str(bad_norm / "model.safetensors"),
    )
    with HfCheckpoint(bad_norm) as ckpt:
        with expect_error(RuntimeError, f"Set head_dim={HEAD_DIM // 2}"):
            _check_checkpoint(ckpt, cfg)

    bad_k = tmp_path / "bad_k"
    bad_k.mkdir()
    safetensors_numpy.save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": np.zeros((HEADS * HEAD_DIM, HIDDEN), np.float32),
            "model.layers.0.self_attn.k_proj.weight": np.zeros((KV_HEADS * (HEAD_DIM // 2), HIDDEN), np.float32),
        },
        str(bad_k / "model.safetensors"),
    )
    with HfCheckpoint(bad_k) as ckpt:
        with expect_error(RuntimeError, f"num_key_value_heads.*set head_dim={HEAD_DIM // 2}"):
            _check_checkpoint(ckpt, cfg)

    bad_nondiv = tmp_path / "bad_nondiv"
    bad_nondiv.mkdir()
    safetensors_numpy.save_file(
        {"model.layers.0.self_attn.q_proj.weight": np.zeros((HEADS * HEAD_DIM + 1, HIDDEN), np.float32)},
        str(bad_nondiv / "model.safetensors"),
    )
    with HfCheckpoint(bad_nondiv) as ckpt:
        with expect_error(
            RuntimeError, f"Adjust num_attention_heads and head_dim so they multiply to {HEADS * HEAD_DIM + 1}"
        ):
            _check_checkpoint(ckpt, cfg)

    # prepare_load refuses uncovered parameters (e.g. tied config applied to an untied model).
    untied_names = frozenset(Qwen3.hf_spec(cfg).ttml_names)
    tied_spec = Qwen3.hf_spec(ttml_config(tied=True), untied_names)
    assert tied_spec.prepare_load is not None
    ok_shapes = tmp_path / "ok_shapes"
    ok_shapes.mkdir()
    safetensors_numpy.save_file(
        {
            "model.layers.0.self_attn.q_proj.weight": np.zeros((HEADS * HEAD_DIM, HIDDEN), np.float32),
            "model.layers.0.self_attn.k_proj.weight": np.zeros((KV_HEADS * HEAD_DIM, HIDDEN), np.float32),
        },
        str(ok_shapes / "model.safetensors"),
    )
    with HfCheckpoint(ok_shapes) as ckpt:
        with expect_error(RuntimeError, "no rule feeds.*Qwen3/tok_emb/weight"):
            tied_spec.prepare_load(ckpt, untied_names, tied_spec)


@pytest.mark.requires_device
@pytest.mark.parametrize("tied,bias", CASES, ids=IDS)
def test_an_export_reproduces_the_checkpoint_it_was_loaded_from(tmp_path, tied, bias):
    source = tmp_path / "source"
    hf_qwen3(source, tied, bias)
    model = Qwen3(ttml_config(tied, bias))
    result = load_from_safetensors(model, source, model.config)
    assert result.left_at_init == () and result.unused == (), result
    if not tied:
        embedding = model.parameters()["Qwen3/tok_emb/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(-1, HIDDEN)
        assert embedding.shape[0] == 128, "premise: untied embedding is padded to a tile"
        assert not embedding[VOCAB:].any(), "padding rows must be zeros"
    export = hf.export(model, tmp_path / "export", hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(export), read_safetensors_dir(source))
    assert (export / "config.json").read_bytes() == (source / "config.json").read_bytes()
    assert export == tmp_path / "export"
    assert_hf_reloaded_matches(transformers.Qwen3ForCausalLM, export, source, dtype=torch.bfloat16)


@pytest.mark.requires_device
@pytest.mark.parametrize("tied,bias", CASES, ids=IDS)
def test_logits_match_transformers(tmp_path, tied, bias):
    ids, expected = hf_qwen3(tmp_path, tied, bias)
    model = Qwen3(ttml_config(tied, bias))
    load_from_safetensors(model, tmp_path, model.config)
    got = ttml_causal_logits(model, ids, SEQ, VOCAB)
    assert_within_bf16_ulp(got, expected, "logits vs HF", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0)


@pytest.mark.requires_device
@pytest.mark.parametrize("tied,bias", CASES, ids=IDS)
def test_a_dcp_checkpoint_exports_offline(tmp_path, tied, bias):
    source = tmp_path / "source"
    hf_qwen3(source, tied=tied, bias=bias)
    model = Qwen3(ttml_config(tied=tied, bias=bias))
    load_from_safetensors(model, source)
    dcp.save(str(tmp_path / "ckpt"), model=model)
    out = hf.export_from_checkpoint(tmp_path / "ckpt", (Qwen3, model.config), tmp_path / "export", hf_source_dir=source)
    assert out == tmp_path / "export"
    assert_same_tensors(read_safetensors_dir(out), read_safetensors_dir(source))
    assert (out / "config.json").read_bytes() == (source / "config.json").read_bytes()


@pytest.mark.requires_device
def test_a_checkpoint_missing_a_tensor_is_refused_before_anything_is_written(tmp_path, expect_error):
    source = tmp_path / "source"
    hf_qwen3(source, tied=False)
    tensors = read_safetensors_dir(source)
    del tensors["model.layers.1.self_attn.v_proj.weight"]
    for path in source.glob("*.safetensors"):
        path.unlink()
    safetensors_numpy.save_file(tensors, str(source / "model.safetensors"))
    model = Qwen3(ttml_config(tied=False))
    before = {name: param.to_numpy(ttnn.DataType.FLOAT32) for name, param in model.parameters().items()}
    with expect_error(RuntimeError, "model.layers.1.self_attn.v_proj.weight"):
        load_from_safetensors(model, source, model.config)
    for name, param in model.parameters().items():
        assert np.array_equal(param.to_numpy(ttnn.DataType.FLOAT32), before[name]), name


@pytest.mark.requires_device
def test_a_config_with_the_wrong_head_dim_names_the_fix(tmp_path, expect_error):
    hf_qwen3(tmp_path, tied=False)
    config = dataclasses.replace(ttml_config(tied=False), head_dim=HEAD_DIM * 2)  # RoPE wants a multiple of 32
    with expect_error(RuntimeError, f"set head_dim={HEAD_DIM}"):
        load_from_safetensors(Qwen3(config), tmp_path, config)


@pytest.mark.requires_device
def test_an_untied_checkpoint_is_refused_for_a_tied_model(tmp_path, expect_error):
    hf_qwen3(tmp_path, tied=False)
    model = Qwen3(ttml_config(tied=True))
    with expect_error(RuntimeError, "weight_tying=Disabled"):
        load_from_safetensors(model, tmp_path, model.config)


@pytest.mark.requires_device
def test_tied_checkpoint_with_identical_lm_head_loads(tmp_path):
    source = tmp_path / "source"
    hf_qwen3(source, tied=True)
    tensors = read_safetensors_dir(source)
    tensors["lm_head.weight"] = tensors["model.embed_tokens.weight"].copy()
    with_head = tmp_path / "with_head"
    with_head.mkdir()
    safetensors_numpy.save_file(tensors, str(with_head / "model.safetensors"))
    model = Qwen3(ttml_config(tied=True))
    result = load_from_safetensors(model, with_head, model.config)
    assert result.left_at_init == ()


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
    load_from_safetensors(model, tmp_path, model.config)
    got = ttml_causal_logits(model, ids, SEQ, VOCAB)
    with expect_error(AssertionError, "unpermuted RoPE: ulp="):
        assert_within_bf16_ulp(got, expected, "unpermuted RoPE", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0)
