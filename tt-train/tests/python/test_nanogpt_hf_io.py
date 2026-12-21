# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""NanoGPT (GPT-2)-specific HF load/export tests: Conv1D transpose, unprefixed hub checkpoints, ``wpe`` truncation,
padded vocab, ``bias=False``, and ``positional_embedding_type="fixed"``.

Shared Qwen3/NanoGPT export, logits parity, missing-tensor, and tied-embedding tests live in ``test_model_hf_io.py``.
"""

from __future__ import annotations

import json
from types import SimpleNamespace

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
    assert_hf_spec_root_contract,
    assert_params_unchanged,
    hf_gpt2,
    snapshot_params,
    ttml_causal_logits,
    ttml_nanogpt_config as nanogpt_config,
)
from llama_safetensors_helpers import read_safetensors_dir, save_checkpoint
from ttml.formats import WeightRule, hf
from ttml.formats.hf import HfCheckpoint, HfSpec, LoadResult
from ttml.models import WeightTyingType
from ttml.models.nanogpt import NanoGPT, NanoGPTConfig, load_from_safetensors, patch_hf_config
from ttml.models.nanogpt.hf_format import _build_rules


def saved_weights(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The weights ``save_pretrained`` writes, excluding attention-mask buffers."""
    return {name: value for name, value in tensors.items() if not name.endswith((".attn.bias", ".attn.masked_bias"))}


# ---------------------------------------------------------------------------
# Device-free tests for NanoGPT hf_spec, prepare_load & config sync
# ---------------------------------------------------------------------------


def test_hf_spec_guards_and_prepare_load(tmp_path, monkeypatch, expect_error):
    cfg = nanogpt_config()
    assert_hf_spec_root_contract(NanoGPT, cfg, "ln_f_gamma", expect_error)

    with expect_error(TypeError, "vocab_size"):
        NanoGPT.hf_spec(cfg, vocab_size=0)  # type: ignore[call-arg]
    with expect_error(ValueError, "positive"):
        _build_rules(cfg, vocab_size=0)
    with expect_error(ValueError, "positional_embedding_type"):
        NanoGPT.hf_spec(nanogpt_config(positional_embedding_type="learned"))  # type: ignore[arg-type]
    with expect_error(ValueError, "positional_embedding_type"):
        patch_hf_config(nanogpt_config(positional_embedding_type="learned"), {})  # type: ignore[arg-type]

    # Bound method NanoGPT.load_from_safetensors forwards ranks=.
    load_calls: list[tuple] = []
    monkeypatch.setattr(hf, "load", lambda m, p, **kw: load_calls.append((m, p, kw)) or "ok")
    fake_model = SimpleNamespace()
    assert NanoGPT.load_from_safetensors(fake_model, tmp_path, ranks=[0]) == "ok"
    assert load_calls == [(fake_model, tmp_path, {"ranks": [0]})]

    # _prepare_load host guards: empty names, missing/non-2D/0-row wte, bad wpe, uncovered params, untied padding.
    spec = NanoGPT.hf_spec(cfg)
    assert spec.prepare_load is not None
    param_names = frozenset(spec.ttml_names)

    for sub, tensors, err_msg, names_arg in (
        ("no_wte", {"transformer.ln_f.weight": np.zeros((EMBD,), np.float32)}, "model has no parameters", frozenset()),
        ("no_wte2", {"transformer.ln_f.weight": np.zeros((EMBD,), np.float32)}, "no wte.weight", param_names),
        ("bad_wte", {"transformer.wte.weight": np.zeros((VOCAB,), np.float32)}, "expected a 2-D tensor", param_names),
        ("zero_wte", {"transformer.wte.weight": np.zeros((0, EMBD), np.float32)}, "positive vocab size", param_names),
        (
            "bad_wpe",
            {
                "transformer.wte.weight": np.zeros((VOCAB, EMBD), np.float32),
                "transformer.wpe.weight": np.zeros((POSITIONS, EMBD // 2), np.float32),
            },
            "wpe.weight: has shape",
            param_names,
        ),
    ):
        d = tmp_path / sub
        d.mkdir()
        save_checkpoint(d, tensors)
        with HfCheckpoint(d, canonical_name=spec.canonical_name) as ckpt, expect_error(RuntimeError, err_msg):
            spec.prepare_load(ckpt, names_arg, spec)

    untied_names = frozenset(NanoGPT.hf_spec(nanogpt_config(tied=False)).ttml_names)
    good_wte = tmp_path / "good_wte"
    good_wte.mkdir()
    save_checkpoint(
        good_wte,
        {
            "transformer.wte.weight": np.zeros((VOCAB - 8, EMBD), np.float32),
            "transformer.wpe.weight": np.zeros((POSITIONS, EMBD), np.float32),
        },
    )
    with HfCheckpoint(good_wte, canonical_name=spec.canonical_name) as ckpt:
        with expect_error(RuntimeError, "no rule feeds.*NanoGPT/tok_emb/weight"):
            spec.prepare_load(ckpt, untied_names, spec)
        untied_spec = NanoGPT.hf_spec(nanogpt_config(tied=False))
        plan = untied_spec.prepare_load(ckpt, untied_names, untied_spec)
        assert set(plan.allow_row_padding) == {"NanoGPT/tok_emb/weight", "NanoGPT/fc/weight"}


def test_patch_hf_config_and_export_compat_guards(tmp_path, expect_error):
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
    assert hf_config == {
        "tie_word_embeddings": True,
        "n_positions": 32,
        "n_ctx": 32,
        "vocab_size": VOCAB,
        "n_embd": EMBD,
        "n_layer": LAYERS,
        "n_head": HEADS,
        "n_inner": 4 * EMBD,
    }

    with expect_error(ValueError, "zero-padded LM-head rows"):
        patch_hf_config(nanogpt_config(tied=True), {"vocab_size": VOCAB - 8})

    stale_ctx = {"n_positions": 32, "n_ctx": 128}
    patch_hf_config(nanogpt_config(block_size=32), stale_ctx)
    assert stale_ctx["n_ctx"] == 32
    default_pos: dict = {}
    patch_hf_config(nanogpt_config(block_size=1024), default_pos)
    assert "n_positions" not in default_pos

    for cfg, msg, out_name in (
        (
            nanogpt_config(block_size=32, positional_embedding_type="fixed"),
            "no fixed sinusoidal positional embedding mode",
            "fixed_write",
        ),
        (nanogpt_config(bias=False), "requires LayerNorm biases", "no_bias_write"),
    ):
        with expect_error(ValueError, msg):
            patch_hf_config(cfg, {"n_positions": 512, "n_ctx": 512})
        out = tmp_path / out_name
        with expect_error(ValueError, msg):
            hf.write([], NanoGPT.hf_spec(cfg), out, dtype=np.float32)
        assert not out.exists()

    assert NanoGPT.hf_spec(nanogpt_config()).ignored_key_suffixes == (".attn.bias", ".attn.masked_bias")


def test_spec_variants_bias_false_and_fixed_pos():
    no_bias_names = set(NanoGPT.hf_spec(nanogpt_config(bias=False)).ttml_names)
    assert "NanoGPT/ln_f_beta" not in no_bias_names and "NanoGPT/blocks/0/ln1/beta" not in no_bias_names
    assert "NanoGPT/blocks/0/attention/qkv_linear/bias" in no_bias_names
    assert "NanoGPT/blocks/0/mlp/fc1/bias" in no_bias_names

    fixed_names = set(NanoGPT.hf_spec(nanogpt_config(positional_embedding_type="fixed")).ttml_names)
    assert "NanoGPT/pos_emb/weight" not in fixed_names


# ---------------------------------------------------------------------------
# Device: NanoGPT-specific features, error atomicity & negative controls
# ---------------------------------------------------------------------------


@pytest.mark.requires_device
def test_unprefixed_hub_checkpoint_loads_and_truncates_wpe(tmp_path):
    """Hub GPT-2 files omit ``transformer.`` and may ship ``.attn.bias`` / ``.attn.masked_bias`` buffers."""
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
    save_checkpoint(hub, unprefixed)

    model = NanoGPT(nanogpt_config(block_size=32))
    result = load_from_safetensors(model, hub)
    assert result.left_at_init == () and result.unused == (), result
    wpe = unprefixed["wpe.weight"].astype(np.float32)
    got = model.parameters()["NanoGPT/pos_emb/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(32, EMBD)
    assert np.array_equal(got, wpe[:32])


@pytest.mark.requires_device
def test_bias_false_model_refuses_ln_biases_on_load_and_refuses_export(tmp_path, expect_error):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config(bias=False))
    before = snapshot_params(model)
    with expect_error(RuntimeError, "LayerNorm bias tensor"):
        load_from_safetensors(model, source)
    assert_params_unchanged(model, before)

    no_ln_bias_dir = tmp_path / "no_ln_bias"
    no_ln_bias_dir.mkdir()
    stripped = {
        k: v
        for k, v in saved_weights(read_safetensors_dir(source)).items()
        if not k.endswith((".ln_f.bias", ".ln_1.bias", ".ln_2.bias"))
    }
    save_checkpoint(no_ln_bias_dir, stripped)
    result = load_from_safetensors(model, no_ln_bias_dir)
    assert result.left_at_init == () and result.unused == ()
    for out, src_arg in ((tmp_path / "export_with_src", source), (tmp_path / "export_no_src", None)):
        with expect_error(ValueError, "requires LayerNorm biases"):
            hf.export(model, out, hf_source_dir=src_arg)
        assert not out.exists()


@pytest.mark.requires_device
def test_an_untied_model_starts_its_head_from_the_embedding(tmp_path):
    hf_gpt2(tmp_path)
    model = NanoGPT(nanogpt_config(tied=False))
    load_from_safetensors(model, tmp_path)
    params = model.parameters()
    head = params["NanoGPT/fc/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(VOCAB, EMBD)
    embedding = params["NanoGPT/tok_emb/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(-1, EMBD)
    assert embedding.shape[0] == 128 and np.array_equal(head, embedding[:VOCAB]) and not embedding[VOCAB:].any()


@pytest.mark.requires_device
def test_a_shorter_block_size_keeps_the_first_positions_and_updates_config(tmp_path):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config(block_size=32))
    load_from_safetensors(model, source)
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
    assert np.array_equal(fc_w[:VOCAB], src_wte) and not fc_w[VOCAB:].any()
    if not tied:
        emb_w = model.parameters()["NanoGPT/tok_emb/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(-1, EMBD)
        assert np.array_equal(emb_w[:VOCAB], src_wte) and not emb_w[VOCAB:].any()

    export_dir = tmp_path / "export"
    with expect_error(ValueError, "zero-padded LM-head rows"):
        hf.export(model, export_dir, hf_source_dir=source)
    assert not export_dir.exists()


@pytest.mark.requires_device
def test_fixed_positional_embedding_loads_and_refuses_export(tmp_path, expect_error):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config(positional_embedding_type="fixed"))
    result = load_from_safetensors(model, source)
    assert result.left_at_init == () and "transformer.wpe.weight" in result.unused
    src_wte = read_safetensors_dir(source)["transformer.wte.weight"].astype(np.float32)
    loaded_wte = model.parameters()["NanoGPT/fc/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(VOCAB, EMBD)
    assert np.array_equal(loaded_wte, src_wte)

    for out, src_arg in ((tmp_path / "export_with_src", source), (tmp_path / "export_no_src", None)):
        with expect_error(ValueError, "no fixed sinusoidal positional embedding mode"):
            hf.export(model, out, hf_source_dir=src_arg)
        assert not out.exists()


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
    save_checkpoint(swapped_dir, swapped)
    load_from_safetensors(model, swapped_dir)
    got_swapped = ttml_causal_logits(model, ids, POSITIONS, VOCAB)
    with expect_error(AssertionError, "swapped Q/K: ulp="):
        assert_within_bf16_ulp(
            got_swapped, expected, "swapped Q/K", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0
        )


@pytest.mark.requires_device
def test_an_untied_export_says_its_head_is_its_own(tmp_path):
    """An untied model writes its own trained head, so config.json says tie_word_embeddings=False live & offline."""
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")

    source = tmp_path / "source"
    hf_gpt2(source)
    assert json.loads((source / "config.json").read_text())["tie_word_embeddings"] is True, "premise"
    model = NanoGPT(nanogpt_config(tied=False))
    load_from_safetensors(model, source)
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
def test_vocab_and_position_limits_are_refused_atomically(tmp_path, expect_error):
    source = tmp_path / "source"
    hf_gpt2(source)

    for cfg, msg in (
        (
            NanoGPTConfig(
                vocab_size=VOCAB - 8,
                block_size=POSITIONS,
                n_embd=EMBD,
                n_layer=LAYERS,
                n_head=HEADS,
                dropout=0.0,
                weight_tying=WeightTyingType.Enabled,
            ),
            "does not fit the model's vocab_size",
        ),
        (nanogpt_config(block_size=POSITIONS * 2), "fewer than the model's block_size"),
    ):
        model = NanoGPT(cfg)
        before = snapshot_params(model)
        with expect_error(RuntimeError, msg):
            load_from_safetensors(model, source)
        assert_params_unchanged(model, before)
