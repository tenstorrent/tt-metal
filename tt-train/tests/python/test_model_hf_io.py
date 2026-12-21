# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Shared HF load/export parity tests parametrized across Qwen3 and NanoGPT (GPT-2)."""

from __future__ import annotations

import importlib
import sys
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import pytest

import ttml.distributed_checkpointing as dcp
import ttnn
from bf16_ulp import assert_within_bf16_ulp
from hf_io_test_helpers import (
    GPT2_EMBD,
    GPT2_POSITIONS,
    GPT2_VOCAB,
    LOGITS_MAX_ULP,
    LOGITS_P99_ULP,
    QWEN3_HIDDEN,
    QWEN3_SEQ,
    QWEN3_VOCAB,
    assert_params_unchanged,
    hf_gpt2,
    hf_qwen3,
    snapshot_params,
    ttml_causal_logits,
    ttml_nanogpt_config,
    ttml_qwen3_config,
)
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir, save_checkpoint
from ttml.formats import hf
from ttml.models.nanogpt import (
    NanoGPT,
    load_from_safetensors as load_nanogpt,
    load_gpt2_from_safetensors,
    patch_hf_config as patch_nanogpt_config,
)
from ttml.models.qwen3 import (
    Qwen3,
    load_from_safetensors as load_qwen3,
    patch_hf_config as patch_qwen3_config,
)


def _strip_ignored(tensors: dict[str, np.ndarray], suffixes: tuple[str, ...]) -> dict[str, np.ndarray]:
    if not suffixes:
        return tensors
    return {k: v for k, v in tensors.items() if not k.endswith(suffixes)}


@dataclass(frozen=True)
class ModelCase:
    id: str
    model_cls: type
    make_config: Callable[[], Any]
    write_hf: Callable[[Any], tuple[np.ndarray, np.ndarray]]
    load_fn: Callable[..., Any]
    seq: int
    vocab: int
    hidden: int
    tied: bool
    embed_ttml_key: str
    hf_embed_key: str
    missing_tensor: str
    ignored_suffixes: tuple[str, ...] = ()
    check_untied_tile_pad: bool = False


MODEL_CASES = [
    ModelCase(
        id="qwen3_untied",
        model_cls=Qwen3,
        make_config=lambda: ttml_qwen3_config(tied=False, bias=False),
        write_hf=lambda d: hf_qwen3(d, tied=False, bias=False),
        load_fn=load_qwen3,
        seq=QWEN3_SEQ,
        vocab=QWEN3_VOCAB,
        hidden=QWEN3_HIDDEN,
        tied=False,
        embed_ttml_key="Qwen3/tok_emb/weight",
        hf_embed_key="model.embed_tokens.weight",
        missing_tensor="model.layers.1.self_attn.v_proj.weight",
        check_untied_tile_pad=True,
    ),
    ModelCase(
        id="qwen3_tied",
        model_cls=Qwen3,
        make_config=lambda: ttml_qwen3_config(tied=True, bias=False),
        write_hf=lambda d: hf_qwen3(d, tied=True, bias=False),
        load_fn=load_qwen3,
        seq=QWEN3_SEQ,
        vocab=QWEN3_VOCAB,
        hidden=QWEN3_HIDDEN,
        tied=True,
        embed_ttml_key="Qwen3/fc/weight",
        hf_embed_key="model.embed_tokens.weight",
        missing_tensor="model.layers.1.self_attn.v_proj.weight",
    ),
    ModelCase(
        id="qwen3_untied_bias",
        model_cls=Qwen3,
        make_config=lambda: ttml_qwen3_config(tied=False, bias=True),
        write_hf=lambda d: hf_qwen3(d, tied=False, bias=True),
        load_fn=load_qwen3,
        seq=QWEN3_SEQ,
        vocab=QWEN3_VOCAB,
        hidden=QWEN3_HIDDEN,
        tied=False,
        embed_ttml_key="Qwen3/tok_emb/weight",
        hf_embed_key="model.embed_tokens.weight",
        missing_tensor="model.layers.1.self_attn.v_proj.weight",
        check_untied_tile_pad=True,
    ),
    ModelCase(
        id="gpt2_tied",
        model_cls=NanoGPT,
        make_config=lambda: ttml_nanogpt_config(tied=True),
        write_hf=lambda d: hf_gpt2(d, tied=True),
        load_fn=load_nanogpt,
        seq=GPT2_POSITIONS,
        vocab=GPT2_VOCAB,
        hidden=GPT2_EMBD,
        tied=True,
        embed_ttml_key="NanoGPT/fc/weight",
        hf_embed_key="transformer.wte.weight",
        missing_tensor="transformer.h.0.mlp.c_proj.weight",
        ignored_suffixes=(".attn.bias", ".attn.masked_bias"),
    ),
    ModelCase(
        id="gpt2_untied",
        model_cls=NanoGPT,
        make_config=lambda: ttml_nanogpt_config(tied=False),
        write_hf=lambda d: hf_gpt2(d, tied=False),
        load_fn=load_nanogpt,
        seq=GPT2_POSITIONS,
        vocab=GPT2_VOCAB,
        hidden=GPT2_EMBD,
        tied=False,
        embed_ttml_key="NanoGPT/tok_emb/weight",
        hf_embed_key="transformer.wte.weight",
        missing_tensor="transformer.h.0.mlp.c_proj.weight",
        ignored_suffixes=(".attn.bias", ".attn.masked_bias"),
        check_untied_tile_pad=True,
    ),
]


# ---------------------------------------------------------------------------
# Device-free shared contract tests (spec coverage, deprecated shims & ranks=)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("case", MODEL_CASES, ids=[c.id for c in MODEL_CASES])
def test_spec_names_every_weight_transformers_saves(tmp_path, case: ModelCase):
    case.write_hf(tmp_path)
    saved = {
        name: value.shape
        for name, value in _strip_ignored(read_safetensors_dir(tmp_path), case.ignored_suffixes).items()
    }
    spec = case.model_cls.hf_spec(case.make_config())
    held = {ref.name: ref.shape for rule in spec.rules for ref in rule.target.tensors}
    assert held == saved


@pytest.mark.parametrize(
    ("shim_name", "import_shim", "target_mod", "load_fn", "patch_fn", "cfg_fn", "anchor", "extra_alias"),
    [
        (
            "ttml.models.qwen3.safetensors_loader",
            lambda: importlib.import_module("ttml.models.qwen3.safetensors_loader"),
            "ttml.models.qwen3.hf_format",
            load_qwen3,
            patch_qwen3_config,
            lambda: ttml_qwen3_config(tied=False),
            "ln_fc/weight",
            None,
        ),
        (
            "ttml.models.nanogpt.safetensors_loader",
            lambda: importlib.import_module("ttml.models.nanogpt.safetensors_loader"),
            "ttml.models.nanogpt.hf_format",
            load_nanogpt,
            patch_nanogpt_config,
            ttml_nanogpt_config,
            "ln_f_gamma",
            "load_gpt2_from_safetensors",
        ),
    ],
    ids=["qwen3", "nanogpt"],
)
def test_deprecated_shims_and_ranks_wrapper_dispatch(
    tmp_path, monkeypatch, shim_name, import_shim, target_mod, load_fn, patch_fn, cfg_fn, anchor, extra_alias
):
    cfg = cfg_fn()
    sys.modules.pop(shim_name, None)
    with pytest.warns(DeprecationWarning, match=target_mod):
        shim = import_shim()
    assert shim.load_from_safetensors is load_fn
    assert shim.patch_hf_config is patch_fn
    if extra_alias is not None:
        assert getattr(shim, extra_alias) is load_fn
        assert load_gpt2_from_safetensors is load_nanogpt

    load_calls: list[tuple] = []
    monkeypatch.setattr(hf, "load", lambda m, p, **kw: load_calls.append((m, p, kw)) or "ok")
    fake_wrapper = SimpleNamespace()
    assert load_fn(fake_wrapper, tmp_path, ranks=[0]) == "ok"
    assert load_fn(fake_wrapper, tmp_path, cfg, ranks=[0]) == "ok"
    assert load_calls[0] == (fake_wrapper, tmp_path, {"ranks": [0]})
    assert load_calls[1][2]["ranks"] == [0]
    assert f"Wrapper/{anchor}" in load_calls[1][2]["spec"]([f"Wrapper/{anchor}"]).ttml_names


# ---------------------------------------------------------------------------
# Device shared parity tests (export, logits, missing tensor, tied/untied)
# ---------------------------------------------------------------------------


@pytest.mark.requires_device
@pytest.mark.parametrize("case", MODEL_CASES, ids=[c.id for c in MODEL_CASES])
def test_live_and_offline_export_and_logits_match_transformers(tmp_path, case: ModelCase):
    source = tmp_path / "source"
    ids, expected = case.write_hf(source)
    model = case.model_cls(case.make_config())
    result = case.load_fn(model, source)
    assert result.left_at_init == () and result.unused == (), result

    if case.check_untied_tile_pad:
        embedding = model.parameters()[case.embed_ttml_key].to_numpy(ttnn.DataType.FLOAT32).reshape(-1, case.hidden)
        assert embedding.shape[0] == 128, "premise: untied embedding is padded to a tile"
        assert not embedding[case.vocab :].any(), "padding rows must be zeros"

    got = ttml_causal_logits(model, ids, case.seq, case.vocab)
    assert_within_bf16_ulp(got, expected, "logits vs HF", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0)

    expected_tensors = _strip_ignored(read_safetensors_dir(source), case.ignored_suffixes)
    live = hf.export(model, tmp_path / "live", hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(live), expected_tensors)
    assert (live / "config.json").read_bytes() == (source / "config.json").read_bytes()

    dcp.save(str(tmp_path / "ckpt"), model=model)
    offline = hf.export_from_checkpoint(
        tmp_path / "ckpt", (case.model_cls, model.config), tmp_path / "offline", hf_source_dir=source
    )
    assert_same_tensors(read_safetensors_dir(offline), expected_tensors)
    assert (offline / "config.json").read_bytes() == (source / "config.json").read_bytes()


@pytest.mark.requires_device
@pytest.mark.parametrize(
    "case",
    [MODEL_CASES[0], MODEL_CASES[3]],
    ids=["qwen3", "gpt2"],
)
def test_missing_tensor_refused_atomically(tmp_path, expect_error, case: ModelCase):
    source = tmp_path / "source"
    case.write_hf(source)
    tensors = _strip_ignored(read_safetensors_dir(source), case.ignored_suffixes)
    del tensors[case.missing_tensor]
    incomplete = tmp_path / "incomplete"
    incomplete.mkdir()
    save_checkpoint(incomplete, tensors)

    model = case.model_cls(case.make_config())
    before = snapshot_params(model)
    with expect_error(RuntimeError, case.missing_tensor):
        case.load_fn(model, incomplete)
    assert_params_unchanged(model, before)


@pytest.mark.requires_device
@pytest.mark.parametrize(
    ("tied_case", "untied_writer"),
    [
        (MODEL_CASES[1], lambda d: hf_qwen3(d, tied=False)),
        (MODEL_CASES[3], lambda d: hf_gpt2(d, tied=False)),
    ],
    ids=["qwen3", "gpt2"],
)
def test_tied_model_refuses_untied_checkpoint_and_accepts_identical_lm_head(
    tmp_path, expect_error, tied_case: ModelCase, untied_writer
):
    untied_dir = tmp_path / "untied"
    untied_writer(untied_dir)
    model = tied_case.model_cls(tied_case.make_config())
    before = snapshot_params(model)
    with expect_error(RuntimeError, "weight_tying=Disabled"):
        tied_case.load_fn(model, untied_dir)
    assert_params_unchanged(model, before)

    tied_dir = tmp_path / "tied"
    tied_case.write_hf(tied_dir)
    tensors = _strip_ignored(read_safetensors_dir(tied_dir), tied_case.ignored_suffixes)
    tensors["lm_head.weight"] = tensors[tied_case.hf_embed_key].copy()
    with_head = tmp_path / "with_head"
    with_head.mkdir()
    save_checkpoint(with_head, tensors)
    result = tied_case.load_fn(model, with_head)
    assert result.left_at_init == ()
