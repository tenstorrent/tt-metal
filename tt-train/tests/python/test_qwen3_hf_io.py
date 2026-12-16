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

import numpy as np
import pytest

import ttnn
import ttml
import ttml.distributed_checkpointing as dcp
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
    hf_qwen3,
    ttml_qwen3_config as ttml_config,
)
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir
from ttml.common.utils import build_causal_mask
from ttml.formats import hf
from ttml.formats.hf import HfCheckpoint, LoadResult
from ttml.models.qwen3 import (
    Qwen3,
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


def test_hf_spec_guards_config_sync_and_q_norm_mismatch(tmp_path, monkeypatch, expect_error):
    cfg = ttml_config(tied=False)
    assert not hasattr(cfg, "hf_spec") and not hasattr(cfg, "hf_layout") and not hasattr(cfg, "patch_hf_config")
    with expect_error(TypeError, "iterable of parameter names"):
        Qwen3.hf_spec(cfg, "Qwen3/tok_emb/weight")
    with expect_error(TypeError, "parameter_names elements must be str"):
        Qwen3.hf_spec(cfg, [123])  # type: ignore[list-item]
    with expect_error(ValueError, "non-empty"):
        Qwen3.hf_spec(cfg, [""])
    with expect_error(TypeError, "root must be str or None"):
        Qwen3.hf_spec(cfg, root=42)  # type: ignore[arg-type]
    with expect_error(ValueError, "non-empty"):
        Qwen3.hf_spec(cfg, root="")

    assert "Custom/ln_fc/weight" in Qwen3.hf_spec(cfg, root="Custom").ttml_names
    assert (
        "Wrapper/backbone/ln_fc/weight"
        in Qwen3.hf_spec(cfg, ["Wrapper/backbone/ln_fc/weight", "Adapter/lora_a"]).ttml_names
    )
    assert "Explicit/ln_fc/weight" in Qwen3.hf_spec(cfg, ["Qwen3/ln_fc/weight"], root="Explicit").ttml_names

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
    reloaded_cfg = transformers.Qwen3Config(**hf_cfg)
    assert reloaded_cfg.num_hidden_layers == LAYERS

    # Omitted attention_bias matching HF's False default must not be injected;
    # create_qwen3_config_from_hf must read rope_theta from transformers v5 rope_parameters.
    from ttml.models.qwen3 import Qwen3RopeScalingConfig, create_qwen3_config_from_hf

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

    # v5 llama3 rope_parameters and v4 rope_scaling fallback (both default and llama3).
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

    from types import SimpleNamespace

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
    assert parsed_v4_default.rope_scaling == Qwen3RopeScalingConfig()

    v4_llama3 = SimpleNamespace(
        **{
            **v4_default.__dict__,
            "rope_scaling": {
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
    assert callable(Qwen3.hf_spec(cfg).patch_hf_config)

    # attention_bias=True and non-default rms_norm_eps must be synced.
    biased_cfg = dataclasses.replace(ttml_config(tied=False, bias=True), rms_norm_eps=1e-5)
    biased_hf: dict = {"attention_bias": False}
    patch_hf_config(biased_cfg, biased_hf)
    assert biased_hf["attention_bias"] is True
    assert biased_hf["rms_norm_eps"] == 1e-5

    import importlib
    import sys

    import ttml.models.qwen3.hf_format as qwen3_hf_mod

    assert "LoadResult" in dir(qwen3_hf_mod) and qwen3_hf_mod.LoadResult is LoadResult
    sys.modules.pop("ttml.models.qwen3.safetensors_loader", None)
    with pytest.warns(DeprecationWarning, match="ttml.models.qwen3.hf_format"):
        shim = importlib.import_module("ttml.models.qwen3.safetensors_loader")
    assert shim.load_from_safetensors is load_from_safetensors
    assert shim.patch_hf_config is patch_hf_config
    assert "LoadResult" in dir(shim) and shim.LoadResult is LoadResult
    captured: list[tuple] = []
    monkeypatch.setattr(hf, "export", lambda m, out_dir, **kw: (captured.append((m, out_dir, kw)) or out_dir))
    fake_model = SimpleNamespace(parameters=lambda: {"Qwen3/ln_fc/weight": None})
    with pytest.warns(DeprecationWarning, match="export_hf_model is deprecated"):
        ret = shim.export_hf_model(fake_model, cfg, tmp_path / "shim_out", hf_source_dir=tmp_path)
    assert ret == str(tmp_path / "shim_out")
    assert len(captured) == 1 and captured[0][2]["hf_source_dir"] == tmp_path

    # load_from_safetensors forwards ranks= for both config=None and explicit config.
    load_calls: list[tuple] = []
    monkeypatch.setattr(hf, "load", lambda m, p, **kw: load_calls.append((m, p, kw)) or "ok")
    assert load_from_safetensors(fake_model, tmp_path, ranks=[0]) == "ok"
    assert load_from_safetensors(fake_model, tmp_path, cfg, ranks=[0]) == "ok"
    assert load_calls == [
        (fake_model, tmp_path, {"ranks": [0]}),
        (fake_model, tmp_path, {"spec": (type(fake_model), cfg), "ranks": [0]}),
    ]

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
            _check_checkpoint(ckpt, ttml_config(tied=False))

    # _check_checkpoint covers k_proj mismatch and non-divisible rows fallback hint.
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
            _check_checkpoint(ckpt, ttml_config(tied=False))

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
            _check_checkpoint(ckpt, ttml_config(tied=False))

    # prepare_load refuses uncovered parameters (e.g. tied config applied to an untied model).
    untied_names = frozenset(Qwen3.hf_spec(ttml_config(tied=False)).ttml_names)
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
    assert_same_tensors(read_safetensors_dir(tmp_path / "export"), read_safetensors_dir(source))
    assert (tmp_path / "export" / "config.json").read_bytes() == (source / "config.json").read_bytes()
    assert export == tmp_path / "export"

    reloaded = transformers.Qwen3ForCausalLM.from_pretrained(tmp_path / "export", dtype=torch.bfloat16)
    original = transformers.Qwen3ForCausalLM.from_pretrained(source, dtype=torch.bfloat16)
    assert reloaded.state_dict().keys() == original.state_dict().keys()
    for (name, got), (ref_name, expected) in zip(
        reloaded.state_dict().items(), original.state_dict().items(), strict=True
    ):
        assert name == ref_name
        assert torch.equal(got, expected), name


@pytest.mark.requires_device
@pytest.mark.parametrize("tied,bias", CASES, ids=IDS)
def test_logits_match_transformers(tmp_path, tied, bias):
    ids, expected = hf_qwen3(tmp_path, tied, bias)
    model = Qwen3(ttml_config(tied, bias))
    load_from_safetensors(model, tmp_path, model.config)
    model.eval()
    logits = model(
        ttml.autograd.Tensor.from_numpy(
            ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
        ),
        build_causal_mask(SEQ, device=True),
    )
    got = logits.to_numpy(ttnn.DataType.FLOAT32).reshape(SEQ, -1)[:, :VOCAB]
    ttml.autograd.AutoContext.get_instance().reset_graph()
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
    model.eval()
    logits = model(
        ttml.autograd.Tensor.from_numpy(
            ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
        ),
        build_causal_mask(SEQ, device=True),
    )
    got = logits.to_numpy(ttnn.DataType.FLOAT32).reshape(SEQ, -1)[:, :VOCAB]
    ttml.autograd.AutoContext.get_instance().reset_graph()
    with expect_error(AssertionError, "unpermuted RoPE"):
        assert_within_bf16_ulp(got, expected, "unpermuted RoPE", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0)
