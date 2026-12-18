# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""GPT-2's HF table (``ttml.models.nanogpt.hf_format`` / ``NanoGPT.hf_spec``), against checkpoints ``transformers`` saves.

Base weights use ``GPT2LMHeadModel.save_pretrained``'s ``transformer.`` prefix so tied and untied exports load in both
``transformers`` v4 and v5; the loader also accepts unprefixed hub checkpoints.
"""

from __future__ import annotations

import importlib
import json
import sys
from types import SimpleNamespace

import ml_dtypes
import numpy as np
import pytest

import ttml
import ttml.distributed_checkpointing as dcp
import ttnn
from bf16_ulp import assert_within_bf16_ulp
from hf_io_test_helpers import (
    GPT2_EMBD as EMBD,
    GPT2_HEADS as HEADS,
    GPT2_LAYERS as LAYERS,
    GPT2_LOGITS_MAX_ULP as LOGITS_MAX_ULP,
    GPT2_LOGITS_P99_ULP as LOGITS_P99_ULP,
    GPT2_POSITIONS as POSITIONS,
    GPT2_VOCAB as VOCAB,
    assert_hf_reloaded_matches,
    assert_hf_spec_root_contract,
    hf_gpt2,
    ttml_causal_logits,
    ttml_nanogpt_config as nanogpt_config,
)
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir
from ttml.formats import WeightRule, hf
from ttml.formats.hf import HfCheckpoint, HfSpec, LoadResult
from ttml.models import WeightTyingType
from ttml.models.nanogpt import (
    NanoGPT,
    NanoGPTConfig,
    load_from_safetensors,
    load_gpt2_from_safetensors,
    patch_hf_config,
)
from ttml.models.nanogpt.hf_format import _build_rules

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_numpy = pytest.importorskip("safetensors.numpy")


def saved_weights(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The weights ``save_pretrained`` writes, excluding attention-mask buffers."""
    return {name: value for name, value in tensors.items() if not name.endswith((".attn.bias", ".attn.masked_bias"))}


# ---------------------------------------------------------------------------
# Device-free tests for NanoGPT hf_spec, prepare_load, config sync & shim
# ---------------------------------------------------------------------------


def test_hf_spec_guards_shim_and_prepare_load(tmp_path, monkeypatch, expect_error):
    cfg = nanogpt_config()
    assert load_from_safetensors is load_gpt2_from_safetensors
    assert_hf_spec_root_contract(NanoGPT, cfg, "ln_f_gamma", expect_error)

    with expect_error(TypeError, "vocab_size"):
        NanoGPT.hf_spec(cfg, vocab_size=0)  # type: ignore[call-arg]
    with expect_error(ValueError, "positive"):
        _build_rules(cfg, vocab_size=0)
    with expect_error(ValueError, "positional_embedding_type"):
        NanoGPT.hf_spec(nanogpt_config(positional_embedding_type="learned"))  # type: ignore[arg-type]
    with expect_error(ValueError, "positional_embedding_type"):
        patch_hf_config(nanogpt_config(positional_embedding_type="learned"), {})  # type: ignore[arg-type]

    sys.modules.pop("ttml.models.nanogpt.safetensors_loader", None)
    with pytest.warns(DeprecationWarning, match="ttml.models.nanogpt.hf_format"):
        shim = importlib.import_module("ttml.models.nanogpt.safetensors_loader")
    assert shim.load_from_safetensors is load_from_safetensors
    assert shim.load_gpt2_from_safetensors is load_gpt2_from_safetensors
    assert shim.patch_hf_config is patch_hf_config

    # load_from_safetensors forwards ranks= and works on wrapper modules when config is passed.
    load_calls: list[tuple] = []
    monkeypatch.setattr(hf, "load", lambda m, p, **kw: load_calls.append((m, p, kw)) or "ok")
    fake_wrapper = SimpleNamespace()
    assert load_from_safetensors(fake_wrapper, tmp_path, ranks=[0]) == "ok"
    assert load_from_safetensors(fake_wrapper, tmp_path, cfg, ranks=[0]) == "ok"
    assert NanoGPT.load_from_safetensors(fake_wrapper, tmp_path, ranks=[0]) == "ok"
    assert load_calls[0] == (fake_wrapper, tmp_path, {"ranks": [0]})
    assert load_calls[1][2]["ranks"] == [0]
    assert "Wrapper/ln_f_gamma" in load_calls[1][2]["spec"](["Wrapper/ln_f_gamma"]).ttml_names
    assert load_calls[2] == (fake_wrapper, tmp_path, {"ranks": [0]})

    # _prepare_load host guards: empty names, missing/non-2D/0-row wte, bad wpe, uncovered params, untied padding.
    spec = NanoGPT.hf_spec(cfg)
    assert spec.prepare_load is not None
    param_names = frozenset(spec.ttml_names)

    no_wte = tmp_path / "no_wte"
    no_wte.mkdir()
    safetensors_numpy.save_file(
        {"transformer.ln_f.weight": np.zeros((EMBD,), np.float32)}, str(no_wte / "m.safetensors")
    )
    with HfCheckpoint(no_wte, canonical_name=spec.canonical_name) as ckpt:
        with expect_error(RuntimeError, "model has no parameters"):
            spec.prepare_load(ckpt, frozenset(), spec)
        with expect_error(RuntimeError, "no wte.weight"):
            spec.prepare_load(ckpt, param_names, spec)

    bad_wte = tmp_path / "bad_wte"
    bad_wte.mkdir()
    safetensors_numpy.save_file(
        {"transformer.wte.weight": np.zeros((VOCAB,), np.float32)}, str(bad_wte / "m.safetensors")
    )
    with HfCheckpoint(bad_wte, canonical_name=spec.canonical_name) as ckpt:
        with expect_error(RuntimeError, "wte.weight: expected a 2-D tensor"):
            spec.prepare_load(ckpt, param_names, spec)

    zero_wte = tmp_path / "zero_wte"
    zero_wte.mkdir()
    safetensors_numpy.save_file(
        {"transformer.wte.weight": np.zeros((0, EMBD), np.float32)}, str(zero_wte / "m.safetensors")
    )
    with HfCheckpoint(zero_wte, canonical_name=spec.canonical_name) as ckpt:
        with expect_error(RuntimeError, "wte.weight: expected a positive vocab size"):
            spec.prepare_load(ckpt, param_names, spec)

    bad_wpe = tmp_path / "bad_wpe"
    bad_wpe.mkdir()
    safetensors_numpy.save_file(
        {
            "transformer.wte.weight": np.zeros((VOCAB, EMBD), np.float32),
            "transformer.wpe.weight": np.zeros((POSITIONS, EMBD // 2), np.float32),
        },
        str(bad_wpe / "m.safetensors"),
    )
    with HfCheckpoint(bad_wpe, canonical_name=spec.canonical_name) as ckpt:
        with expect_error(RuntimeError, "wpe.weight: has shape"):
            spec.prepare_load(ckpt, param_names, spec)

    # Parameter coverage check catches tied config against an untied model.
    untied_names = frozenset(NanoGPT.hf_spec(nanogpt_config(tied=False)).ttml_names)
    good_wte = tmp_path / "good_wte"
    good_wte.mkdir()
    safetensors_numpy.save_file(
        {
            "transformer.wte.weight": np.zeros((VOCAB - 8, EMBD), np.float32),
            "transformer.wpe.weight": np.zeros((POSITIONS, EMBD), np.float32),
        },
        str(good_wte / "m.safetensors"),
    )
    with HfCheckpoint(good_wte, canonical_name=spec.canonical_name) as ckpt:
        with expect_error(RuntimeError, "no rule feeds.*NanoGPT/tok_emb/weight"):
            spec.prepare_load(ckpt, untied_names, spec)

        # Untied model with smaller-vocab checkpoint allows row padding on both tok_emb/weight and fc/weight.
        untied_spec = NanoGPT.hf_spec(nanogpt_config(tied=False))
        assert untied_spec.prepare_load is not None
        plan = untied_spec.prepare_load(ckpt, untied_names, untied_spec)
        assert set(plan.allow_row_padding) == {"NanoGPT/tok_emb/weight", "NanoGPT/fc/weight"}


def test_patch_hf_config_branches(tmp_path, expect_error):
    # Untied source -> tied model flips tie_word_embeddings to True, updates n_positions + n_ctx and architecture dims.
    hf_config = {
        "tie_word_embeddings": False,
        "n_positions": 128,
        "n_ctx": 128,
        "vocab_size": VOCAB + 16,
        "n_embd": 128,
        "n_layer": 4,
        "n_head": 4,
        "n_inner": 512,
    }
    patch_hf_config(nanogpt_config(tied=True, block_size=32), hf_config)
    assert hf_config["tie_word_embeddings"] is True
    assert hf_config["n_positions"] == 32
    assert hf_config["n_ctx"] == 32
    assert hf_config["vocab_size"] == VOCAB
    assert hf_config["n_embd"] == EMBD
    assert hf_config["n_layer"] == LAYERS
    assert hf_config["n_head"] == HEADS
    assert hf_config["n_inner"] == 4 * EMBD

    # Bumping vocab_size above source config.json is refused so zero-padded LM-head rows are not exported as real tokens.
    with expect_error(ValueError, "zero-padded LM-head rows"):
        patch_hf_config(nanogpt_config(tied=True), {"vocab_size": VOCAB - 8})

    # Stale n_ctx is updated even when n_positions already matches block_size;
    # omitted n_positions matching HF's 1024 default is not injected.
    stale_ctx = {"n_positions": 32, "n_ctx": 128}
    patch_hf_config(nanogpt_config(block_size=32), stale_ctx)
    assert stale_ctx["n_ctx"] == 32
    default_pos: dict = {}
    patch_hf_config(nanogpt_config(block_size=1024), default_pos)
    assert "n_positions" not in default_pos

    # Fixed positional embeddings and bias=False are refused on export (both patch_hf_config and hf.write).
    fixed_cfg = nanogpt_config(block_size=32, positional_embedding_type="fixed")
    with expect_error(ValueError, "no fixed sinusoidal positional embedding mode"):
        patch_hf_config(fixed_cfg, {"n_positions": 512, "n_ctx": 512})
    fixed_out = tmp_path / "fixed_write"
    with expect_error(ValueError, "no fixed sinusoidal positional embedding mode"):
        hf.write([], NanoGPT.hf_spec(fixed_cfg), fixed_out, dtype=np.float32)
    assert not fixed_out.exists()

    no_bias_cfg = nanogpt_config(bias=False)
    with expect_error(ValueError, "requires LayerNorm biases"):
        patch_hf_config(no_bias_cfg, {})
    no_bias_out = tmp_path / "no_bias_write"
    with expect_error(ValueError, "requires LayerNorm biases"):
        hf.write([], NanoGPT.hf_spec(no_bias_cfg), no_bias_out, dtype=np.float32)
    assert not no_bias_out.exists()
    assert NanoGPT.hf_spec(nanogpt_config()).ignored_key_suffixes == (".attn.bias", ".attn.masked_bias")


def test_the_spec_names_every_weight_transformers_saves(tmp_path):
    """Device-free: ``NanoGPT.hf_spec`` and a ``save_pretrained`` checkpoint agree on every name and shape."""
    hf_gpt2(tmp_path)
    saved = {name: value.shape for name, value in saved_weights(read_safetensors_dir(tmp_path)).items()}
    spec = NanoGPT.hf_spec(nanogpt_config())
    held = {ref.name: ref.shape for rule in spec.rules for ref in rule.target.tensors}
    assert held == saved


def test_spec_variants_bias_false_and_fixed_pos():
    no_bias_names = set(NanoGPT.hf_spec(nanogpt_config(bias=False)).ttml_names)
    assert "NanoGPT/ln_f_beta" not in no_bias_names
    assert "NanoGPT/blocks/0/ln1/beta" not in no_bias_names
    # Linear layers in MultiHeadAttention and GPTMLP always carry biases.
    assert "NanoGPT/blocks/0/attention/qkv_linear/bias" in no_bias_names
    assert "NanoGPT/blocks/0/mlp/fc1/bias" in no_bias_names

    fixed_names = set(NanoGPT.hf_spec(nanogpt_config(positional_embedding_type="fixed")).ttml_names)
    assert "NanoGPT/pos_emb/weight" not in fixed_names


# ---------------------------------------------------------------------------
# Device tests
# ---------------------------------------------------------------------------


@pytest.mark.requires_device
def test_an_export_reproduces_the_checkpoint_it_was_loaded_from(tmp_path):
    """Conv1D weights come back transposed to [in, out] and the vocab without padding, bit for bit."""
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config())
    result = load_gpt2_from_safetensors(model, source, model.config)
    assert result.left_at_init == (), result
    export = hf.export(model, tmp_path / "export", hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(export), saved_weights(read_safetensors_dir(source)))
    assert (export / "config.json").read_bytes() == (source / "config.json").read_bytes()
    assert_hf_reloaded_matches(transformers.GPT2LMHeadModel, export, source, dtype=torch.bfloat16)


@pytest.mark.requires_device
def test_unprefixed_hub_checkpoint_loads_and_truncates_wpe(tmp_path):
    """Hub GPT-2 files omit ``transformer.`` and may ship ``.attn.bias`` / ``.attn.masked_bias`` buffers;
    ``_canonical_name`` normalizes them, ``ignored_key_suffixes`` ignores mask buffers, and ``wpe`` is cut."""
    source = tmp_path / "source"
    hf_gpt2(source)
    hub = tmp_path / "hub"
    hub.mkdir()
    unprefixed = {
        name.removeprefix("transformer."): value for name, value in saved_weights(read_safetensors_dir(source)).items()
    }
    for i in range(LAYERS):
        unprefixed[f"h.{i}.attn.bias"] = np.ones((1, 1, POSITIONS, POSITIONS), np.float32)
        unprefixed[f"h.{i}.attn.masked_bias"] = np.array(-1e4, np.float32)
    safetensors_numpy.save_file(unprefixed, str(hub / "model.safetensors"))

    model = NanoGPT(nanogpt_config(block_size=32))
    result = load_gpt2_from_safetensors(model, hub, model.config)
    assert result.left_at_init == () and result.unused == (), result
    wpe = unprefixed["wpe.weight"].astype(np.float32)
    got = model.parameters()["NanoGPT/pos_emb/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(32, EMBD)
    assert np.array_equal(got, wpe[:32])


@pytest.mark.requires_device
@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_logits_match_transformers(tmp_path, tied):
    """Forward logits parity against transformers pins every transpose (including square c_proj)."""
    ids, expected = hf_gpt2(tmp_path, tied=tied)
    model = NanoGPT(nanogpt_config(tied=tied))
    load_gpt2_from_safetensors(model, tmp_path, model.config)
    got = ttml_causal_logits(model, ids, POSITIONS, VOCAB)
    assert_within_bf16_ulp(got, expected, "logits vs HF", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0)


@pytest.mark.requires_device
def test_bias_false_model_refuses_ln_biases_on_load_and_refuses_export(tmp_path, expect_error):
    """Loading a GPT-2 checkpoint with LN biases into bias=False is refused; bias-free checkpoints load, and
    exporting bias=False to HF GPT-2 is refused."""
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config(bias=False))
    before = {k: p.to_numpy(ttnn.DataType.FLOAT32) for k, p in model.parameters().items()}
    with expect_error(RuntimeError, "LayerNorm bias tensor"):
        load_gpt2_from_safetensors(model, source, model.config)
    for k, arr in before.items():
        assert np.array_equal(model.parameters()[k].to_numpy(ttnn.DataType.FLOAT32), arr), k

    # A checkpoint without LN biases loads cleanly into bias=False, while HF export is refused.
    no_ln_bias_dir = tmp_path / "no_ln_bias"
    no_ln_bias_dir.mkdir()
    stripped = {
        k: v
        for k, v in saved_weights(read_safetensors_dir(source)).items()
        if not k.endswith((".ln_f.bias", ".ln_1.bias", ".ln_2.bias"))
    }
    safetensors_numpy.save_file(stripped, str(no_ln_bias_dir / "model.safetensors"))
    result = load_gpt2_from_safetensors(model, no_ln_bias_dir, model.config)
    assert result.left_at_init == () and result.unused == ()
    for out, src_arg in ((tmp_path / "export_with_src", source), (tmp_path / "export_no_src", None)):
        with expect_error(ValueError, "requires LayerNorm biases"):
            hf.export(model, out, hf_source_dir=src_arg)
        assert not out.exists()


@pytest.mark.requires_device
def test_an_untied_model_starts_its_head_from_the_embedding(tmp_path):
    hf_gpt2(tmp_path)
    model = NanoGPT(nanogpt_config(tied=False))
    load_gpt2_from_safetensors(model, tmp_path, model.config)
    params = model.parameters()
    head = params["NanoGPT/fc/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(VOCAB, EMBD)
    embedding = params["NanoGPT/tok_emb/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(-1, EMBD)
    assert embedding.shape[0] == 128, "premise: the untied embedding is padded to a tile"
    assert np.array_equal(head, embedding[:VOCAB])
    assert not embedding[VOCAB:].any(), "the padding rows are zeros"


@pytest.mark.requires_device
def test_a_shorter_block_size_keeps_the_first_positions_and_updates_config(tmp_path):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config(block_size=32))
    load_gpt2_from_safetensors(model, source, model.config)
    wpe = read_safetensors_dir(source)["transformer.wpe.weight"].astype(np.float32)
    got = model.parameters()["NanoGPT/pos_emb/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(32, EMBD)
    assert np.array_equal(got, wpe[:32])
    out = hf.export(model, tmp_path / "export", hf_source_dir=source)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["n_positions"] == 32
    if "n_ctx" in cfg:
        assert cfg["n_ctx"] == 32
    reloaded = transformers.GPT2LMHeadModel.from_pretrained(out, dtype=torch.bfloat16)
    assert tuple(reloaded.transformer.wpe.weight.shape) == (32, EMBD)


@pytest.mark.requires_device
@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_padded_vocab_loads_with_zero_rows_and_refuses_bumping_source_vocab_on_export(tmp_path, expect_error, tied):
    """Loading a smaller-vocab GPT-2 checkpoint (like 50257 -> 50304) zero-pads trailing rows, while exporting over
    the smaller source config.json is refused so padded zero LM-head rows are not exported as real tokens."""
    source = tmp_path / "source"
    hf_gpt2(source, tied=True)
    padded_cfg = NanoGPTConfig(
        vocab_size=VOCAB + 8,
        block_size=POSITIONS,
        n_embd=EMBD,
        n_layer=LAYERS,
        n_head=HEADS,
        dropout=0.0,
        weight_tying=WeightTyingType.Enabled if tied else WeightTyingType.Disabled,
    )
    model = NanoGPT(padded_cfg)
    result = model.load_from_safetensors(source)
    assert isinstance(result, LoadResult) and result.left_at_init == ()
    src_wte = read_safetensors_dir(source)["transformer.wte.weight"].astype(np.float32)
    fc_w = model.parameters()["NanoGPT/fc/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(VOCAB + 8, EMBD)
    assert np.array_equal(fc_w[:VOCAB], src_wte)
    assert not fc_w[VOCAB:].any(), "head padding rows must be zeros"
    if not tied:
        emb_w = model.parameters()["NanoGPT/tok_emb/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(-1, EMBD)
        assert np.array_equal(emb_w[:VOCAB], src_wte)
        assert not emb_w[VOCAB:].any(), "embedding padding rows must be zeros"

    export_dir = tmp_path / "export"
    with expect_error(ValueError, "zero-padded LM-head rows"):
        hf.export(model, export_dir, hf_source_dir=source)
    assert not export_dir.exists()


@pytest.mark.requires_device
def test_tied_checkpoint_with_identical_lm_head_loads(tmp_path):
    source = tmp_path / "source"
    hf_gpt2(source, tied=True)
    tensors = saved_weights(read_safetensors_dir(source))
    tensors["lm_head.weight"] = tensors["transformer.wte.weight"].copy()
    with_head = tmp_path / "with_head"
    with_head.mkdir()
    safetensors_numpy.save_file(tensors, str(with_head / "model.safetensors"))
    model = NanoGPT(nanogpt_config(tied=True))
    result = model.load_from_safetensors(with_head)
    assert isinstance(result, LoadResult) and result.left_at_init == ()


@pytest.mark.requires_device
def test_fixed_positional_embedding_loads_and_refuses_export(tmp_path, expect_error):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config(positional_embedding_type="fixed"))
    result = load_gpt2_from_safetensors(model, source, model.config)
    assert result.left_at_init == ()
    assert "transformer.wpe.weight" in result.unused
    src_wte = read_safetensors_dir(source)["transformer.wte.weight"].astype(np.float32)
    loaded_wte = model.parameters()["NanoGPT/fc/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(VOCAB, EMBD)
    assert np.array_equal(loaded_wte, src_wte)

    for out, src_arg in ((tmp_path / "export_with_src", source), (tmp_path / "export_no_src", None)):
        with expect_error(ValueError, "no fixed sinusoidal positional embedding mode"):
            hf.export(model, out, hf_source_dir=src_arg)
        assert not out.exists()


@pytest.mark.requires_device
def test_f16_multishard_checkpoint_loads(tmp_path):
    source = tmp_path / "source"
    hf_gpt2(source)
    tensors = saved_weights(read_safetensors_dir(source))
    items = [(k, v.astype(np.float16)) for k, v in tensors.items()]
    mid = len(items) // 2
    sharded = tmp_path / "sharded"
    sharded.mkdir()
    safetensors_numpy.save_file(dict(items[:mid]), str(sharded / "model-00001-of-00002.safetensors"))
    safetensors_numpy.save_file(dict(items[mid:]), str(sharded / "model-00002-of-00002.safetensors"))
    model = NanoGPT(nanogpt_config())
    result = load_gpt2_from_safetensors(model, sharded, model.config)
    assert result.left_at_init == () and result.unused == ()
    out = hf.export(model, tmp_path / "export")
    expected_bf16 = {k: v.astype(np.float32).astype(ml_dtypes.bfloat16) for k, v in items}
    assert_same_tensors(read_safetensors_dir(out), expected_bf16)


@pytest.mark.requires_device
def test_logits_check_catches_untransposed_conv1d_and_qk_swap(tmp_path, expect_error):
    """Negative controls: untransposed c_proj weights and swapped Q/K thirds of c_attn both trip the ULP bound."""
    ids, expected = hf_gpt2(tmp_path, tied=True)
    model = NanoGPT(nanogpt_config(tied=True))
    spec = NanoGPT.hf_spec(model.config, model.parameters())
    broken_rules = tuple(
        (
            WeightRule.one_to_one(r.ttml.tensors[0].name, r.target.tensors[0].name, r.target.tensors[0].shape)
            if r.ttml.tensors[0].name.endswith("out_linear/weight")
            else r
        )
        for r in spec.rules
    )
    hf.load(model, tmp_path, spec=HfSpec(rules=broken_rules))
    got = ttml_causal_logits(model, ids, POSITIONS, VOCAB)
    with expect_error(AssertionError, "untransposed c_proj: ulp="):
        assert_within_bf16_ulp(
            got, expected, "untransposed c_proj", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0
        )

    # Swap Q and K columns in every c_attn.weight / c_attn.bias.
    swapped = {k: v.copy() for k, v in saved_weights(read_safetensors_dir(tmp_path)).items()}
    for i in range(LAYERS):
        w_key = f"transformer.h.{i}.attn.c_attn.weight"
        b_key = f"transformer.h.{i}.attn.c_attn.bias"
        q_w, k_w, v_w = np.split(swapped[w_key], 3, axis=1)
        swapped[w_key] = np.concatenate([k_w, q_w, v_w], axis=1)
        q_b, k_b, v_b = np.split(swapped[b_key], 3, axis=0)
        swapped[b_key] = np.concatenate([k_b, q_b, v_b], axis=0)
    swapped_dir = tmp_path / "qk_swapped"
    swapped_dir.mkdir()
    safetensors_numpy.save_file(swapped, str(swapped_dir / "model.safetensors"))
    load_gpt2_from_safetensors(model, swapped_dir, model.config)
    got_swapped = ttml_causal_logits(model, ids, POSITIONS, VOCAB)
    with expect_error(AssertionError, "swapped Q/K: ulp="):
        assert_within_bf16_ulp(
            got_swapped, expected, "swapped Q/K", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0
        )


@pytest.mark.requires_device
def test_a_dcp_checkpoint_exports_offline(tmp_path):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config(tied=False))
    load_gpt2_from_safetensors(model, source, model.config)
    dcp.save(str(tmp_path / "ckpt"), model=model)
    live = read_safetensors_dir(hf.export(model, tmp_path / "live"))
    offline = read_safetensors_dir(
        hf.export_from_checkpoint(tmp_path / "ckpt", (NanoGPT, model.config), tmp_path / "offline")
    )
    assert_same_tensors(offline, live)
    assert "lm_head.weight" in offline, "an untied model writes its own head"


@pytest.mark.requires_device
def test_an_untied_export_says_its_head_is_its_own(tmp_path):
    """GPT-2's config ties the head to wte. An untied model writes its own trained head, so the config copied next to
    it, live and offline, says it is untied, and transformers reloads the distinct head values."""
    source = tmp_path / "source"
    hf_gpt2(source)
    assert json.loads((source / "config.json").read_text())["tie_word_embeddings"] is True, "premise"
    model = NanoGPT(nanogpt_config(tied=False))
    load_gpt2_from_safetensors(model, source, model.config)
    distinct_head = np.random.default_rng(42).standard_normal((1, 1, VOCAB, EMBD)).astype(np.float32) * 0.2
    ttml.autograd.assign_numpy(model.parameters()["NanoGPT/fc/weight"], distinct_head)
    live = hf.export(model, tmp_path / "live", hf_source_dir=source)
    dcp.save(str(tmp_path / "ckpt"), model=model)
    offline = hf.export_from_checkpoint(
        tmp_path / "ckpt", (NanoGPT, model.config), tmp_path / "offline", hf_source_dir=source
    )
    for export in (live, offline):
        assert json.loads((export / "config.json").read_text())["tie_word_embeddings"] is False, export
        reloaded = transformers.GPT2LMHeadModel.from_pretrained(export, dtype=torch.bfloat16)
        assert reloaded.lm_head.weight is not reloaded.transformer.wte.weight
        head = torch.from_numpy(read_safetensors_dir(export)["lm_head.weight"].astype(np.float32)).to(torch.bfloat16)
        assert torch.equal(reloaded.lm_head.weight, head)
        assert not torch.equal(reloaded.lm_head.weight, reloaded.transformer.wte.weight)


@pytest.mark.requires_device
def test_nanogpt_load_error_paths(tmp_path, expect_error):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config())
    before = {k: p.to_numpy(ttnn.DataType.FLOAT32) for k, p in model.parameters().items()}

    # Missing HF tensor refused atomically.
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    partial_tensors = saved_weights(read_safetensors_dir(source))
    del partial_tensors["transformer.h.0.mlp.c_proj.weight"]
    safetensors_numpy.save_file(partial_tensors, str(incomplete / "model.safetensors"))
    with expect_error(RuntimeError, "the checkpoint lacks tensors the model needs"):
        load_gpt2_from_safetensors(model, incomplete, model.config)
    for k, arr in before.items():
        assert np.array_equal(model.parameters()[k].to_numpy(ttnn.DataType.FLOAT32), arr), k

    # Untied checkpoint refused atomically for a tied model.
    untied_source = tmp_path / "untied"
    hf_gpt2(untied_source, tied=False)
    with expect_error(RuntimeError, "weight_tying=Disabled"):
        load_gpt2_from_safetensors(model, untied_source, model.config)
    for k, arr in before.items():
        assert np.array_equal(model.parameters()[k].to_numpy(ttnn.DataType.FLOAT32), arr), k

    # Checkpoint vocab larger than config.vocab_size refused atomically.
    small_vocab_cfg = NanoGPTConfig(
        vocab_size=VOCAB - 8,
        block_size=POSITIONS,
        n_embd=EMBD,
        n_layer=LAYERS,
        n_head=HEADS,
        dropout=0.0,
        weight_tying=WeightTyingType.Enabled,
    )
    small_model = NanoGPT(small_vocab_cfg)
    small_before = {k: p.to_numpy(ttnn.DataType.FLOAT32) for k, p in small_model.parameters().items()}
    with expect_error(RuntimeError, "does not fit the model's vocab_size"):
        load_gpt2_from_safetensors(small_model, source, small_vocab_cfg)
    for k, arr in small_before.items():
        assert np.array_equal(small_model.parameters()[k].to_numpy(ttnn.DataType.FLOAT32), arr), k

    # Fewer positions than block_size refused atomically.
    long_cfg = nanogpt_config(block_size=POSITIONS * 2)
    long_model = NanoGPT(long_cfg)
    long_before = {k: p.to_numpy(ttnn.DataType.FLOAT32) for k, p in long_model.parameters().items()}
    with expect_error(RuntimeError, "fewer than the model's block_size"):
        load_gpt2_from_safetensors(long_model, source, long_cfg)
    for k, arr in long_before.items():
        assert np.array_equal(long_model.parameters()[k].to_numpy(ttnn.DataType.FLOAT32), arr), k
