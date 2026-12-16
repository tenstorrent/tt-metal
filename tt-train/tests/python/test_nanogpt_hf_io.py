# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""GPT-2's HF table (``ttml.models.nanogpt.hf_format`` / ``NanoGPT.hf_spec``) and shared ``ttml.formats.hf`` reader tests.

Base weights use ``GPT2LMHeadModel.save_pretrained``'s ``transformer.`` prefix so tied and untied exports load in both
``transformers`` v4 and v5; the loader also accepts unprefixed hub checkpoints.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import ttnn
import ttml
import ttml.distributed_checkpointing as dcp
from bf16_ulp import assert_within_bf16_ulp
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir
from ttml.common.utils import build_causal_mask
from ttml.formats import (
    CustomTransform,
    TensorRef,
    Transpose,
    WeightRule,
    apply_to_target,
    apply_to_ttml,
)
from ttml.formats import hf
from ttml.formats.hf import HfCheckpoint, HfSpec, LoadResult
from ttml.models import WeightTyingType
from ttml.models.nanogpt import (
    NanoGPT,
    NanoGPTConfig,
    load_from_safetensors,
    load_gpt2_from_safetensors,
    patch_hf_config,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_numpy = pytest.importorskip("safetensors.numpy")

EMBD = 64
HEADS = 2
LAYERS = 2
VOCAB = 120  # not a multiple of 32: an untied embedding is padded to 128 rows
POSITIONS = 64

# BF16 logit parity bounds against transformers float32 reference (a wrong Conv1D transpose exceeds hundreds of ULP).
LOGITS_MAX_ULP = 32.0
LOGITS_P99_ULP = 8.0


def hf_gpt2(directory, tied: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """Save a small random ``GPT2LMHeadModel`` into *directory* in bf16; return a prompt and HF's float32 logits."""
    config = transformers.GPT2Config(
        n_embd=EMBD,
        n_head=HEADS,
        n_layer=LAYERS,
        vocab_size=VOCAB,
        n_positions=POSITIONS,
        tie_word_embeddings=tied,
        resid_pdrop=0.0,
        embd_pdrop=0.0,
        attn_pdrop=0.0,
    )
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(config).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn_like(param) * 0.1)
    model.to(torch.bfloat16).save_pretrained(directory)
    model.float()
    ids = np.random.default_rng(7).integers(0, VOCAB, (1, POSITIONS))
    with torch.no_grad():
        return ids, model(torch.from_numpy(ids)).logits[0].numpy()


def nanogpt_config(
    tied: bool = True,
    block_size: int = POSITIONS,
    bias: bool = True,
    positional_embedding_type: str = "trainable",
) -> NanoGPTConfig:
    return NanoGPTConfig(
        vocab_size=VOCAB,
        block_size=block_size,
        n_embd=EMBD,
        n_layer=LAYERS,
        n_head=HEADS,
        dropout=0.0,
        bias=bias,
        positional_embedding_type=positional_embedding_type,
        weight_tying=WeightTyingType.Enabled if tied else WeightTyingType.Disabled,
    )


def saved_weights(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The weights ``save_pretrained`` writes, excluding attention-mask buffers."""
    return {name: value for name, value in tensors.items() if not name.endswith((".attn.bias", ".attn.masked_bias"))}


# ---------------------------------------------------------------------------
# Device-free tests for ttml.formats.hf reader primitives & NanoGPT hf_spec
# ---------------------------------------------------------------------------


def test_transposed_rule_validation_and_roundtrip(expect_error):
    with expect_error(ValueError, "2-D"):
        WeightRule.one_to_one("b", "bias", (8,), transforms=(Transpose(),))
    rule = WeightRule.one_to_one("p", "c_attn.weight", (4, 12), transforms=(Transpose(),))
    assert rule.ttml.tensors[0].shape == (12, 4)
    src = np.arange(48, dtype=np.float32).reshape(4, 12)
    assembled = apply_to_ttml({"c_attn.weight": src}, rule)["p"]
    assert assembled.shape == (12, 4)
    np.testing.assert_array_equal(assembled, src.T)
    recovered = apply_to_target({"p": assembled}, rule)
    np.testing.assert_array_equal(recovered["c_attn.weight"], src)


def test_apply_to_ttml_validates_missing_and_bad_transform(expect_error):
    rule = WeightRule.fuse("p", (TensorRef("a", (2, 4)), TensorRef("b", (2, 4))))
    with expect_error(RuntimeError, "missing from values"):
        apply_to_ttml({"a": np.zeros((2, 4))}, rule)
    with expect_error(RuntimeError, "has shape"):
        apply_to_ttml({"a": np.zeros((3, 4)), "b": np.zeros((2, 4))}, rule)

    bad_shape_rule = WeightRule.one_to_one(
        "p", "a", (2, 4), transforms=(CustomTransform(lambda a: a[:, :2], lambda a: a),)
    )
    with expect_error(RuntimeError, "block has shape"):
        apply_to_ttml({"a": np.zeros((2, 4))}, bad_shape_rule)


def test_hf_checkpoint_error_paths_and_multishard_native_dtypes(tmp_path, expect_error):
    empty = tmp_path / "empty"
    empty.mkdir()
    with expect_error(FileNotFoundError, "No .safetensors"):
        HfCheckpoint(empty)

    collide = tmp_path / "collide"
    collide.mkdir()
    safetensors_numpy.save_file(
        {"wte.weight": np.zeros((4, 4), np.float32), "transformer.wte.weight": np.zeros((4, 4), np.float32)},
        str(collide / "model.safetensors"),
    )
    with expect_error(RuntimeError, "collides"):
        HfCheckpoint(collide, canonical_name=lambda n: n.removeprefix("transformer."))

    quant = tmp_path / "quant"
    quant.mkdir()
    safetensors_numpy.save_file({"w": np.zeros((4, 4), np.int8)}, str(quant / "model.safetensors"))
    with HfCheckpoint(quant) as ckpt:
        with expect_error(RuntimeError, "I8"):
            ckpt.shape("w")

    # Multi-shard reading preserves each tensor's native float dtype instead of upcasting to float32.
    shards = tmp_path / "shards"
    shards.mkdir()
    a = np.arange(8, dtype=np.float16).reshape(2, 4)
    b = np.arange(8, dtype=np.float32).reshape(2, 4)
    safetensors_numpy.save_file({"a": a}, str(shards / "model-00001-of-00002.safetensors"))
    safetensors_numpy.save_file({"b": b}, str(shards / "model-00002-of-00002.safetensors"))
    with HfCheckpoint(shards) as ckpt:
        assert ckpt["a"].dtype == np.float16
        assert ckpt["b"].dtype == np.float32
        np.testing.assert_array_equal(ckpt["a"], a)
        np.testing.assert_array_equal(ckpt["b"], b)


def test_hf_spec_guards_and_alias(tmp_path, monkeypatch, expect_error):
    from types import SimpleNamespace

    from ttml.models.nanogpt.hf_format import _build_rules

    cfg = nanogpt_config()
    assert not hasattr(cfg, "hf_spec") and not hasattr(cfg, "hf_layout") and not hasattr(cfg, "patch_hf_config")
    assert load_from_safetensors is load_gpt2_from_safetensors
    assert patch_hf_config is not None
    with expect_error(TypeError, "iterable of parameter names"):
        NanoGPT.hf_spec(cfg, "NanoGPT/fc/weight")
    with expect_error(TypeError, "parameter_names elements must be str"):
        NanoGPT.hf_spec(cfg, [123])  # type: ignore[list-item]
    with expect_error(ValueError, "non-empty"):
        NanoGPT.hf_spec(cfg, [""])
    with expect_error(TypeError, "root must be str or None"):
        NanoGPT.hf_spec(cfg, root=42)  # type: ignore[arg-type]
    with expect_error(ValueError, "non-empty"):
        NanoGPT.hf_spec(cfg, root="")
    with expect_error(TypeError, "vocab_size"):
        NanoGPT.hf_spec(cfg, vocab_size=0)  # type: ignore[call-arg]
    with expect_error(ValueError, "positive"):
        _build_rules(cfg, vocab_size=0)

    assert "Custom/ln_f_gamma" in NanoGPT.hf_spec(cfg, root="Custom").ttml_names
    assert (
        "Wrapper/backbone/ln_f_gamma"
        in NanoGPT.hf_spec(cfg, ["Wrapper/backbone/ln_f_gamma", "Adapter/lora_a"]).ttml_names
    )
    assert "Explicit/ln_f_gamma" in NanoGPT.hf_spec(cfg, ["NanoGPT/ln_f_gamma"], root="Explicit").ttml_names
    assert callable(NanoGPT.hf_spec(cfg).patch_hf_config)

    import importlib
    import sys

    import ttml.models.nanogpt.hf_format as nanogpt_hf_mod

    assert "LoadResult" in dir(nanogpt_hf_mod) and nanogpt_hf_mod.LoadResult is LoadResult
    sys.modules.pop("ttml.models.nanogpt.safetensors_loader", None)
    with pytest.warns(DeprecationWarning, match="ttml.models.nanogpt.hf_format"):
        shim = importlib.import_module("ttml.models.nanogpt.safetensors_loader")
    assert shim.load_from_safetensors is load_from_safetensors
    assert shim.load_gpt2_from_safetensors is load_gpt2_from_safetensors
    assert shim.patch_hf_config is patch_hf_config
    assert "LoadResult" in dir(shim) and shim.LoadResult is LoadResult

    # load_from_safetensors and NanoGPT.load_from_safetensors forward ranks=.
    load_calls: list[tuple] = []
    monkeypatch.setattr(hf, "load", lambda m, p, **kw: load_calls.append((m, p, kw)) or "ok")
    fake_model = SimpleNamespace()
    assert load_from_safetensors(fake_model, tmp_path, ranks=[0]) == "ok"
    assert load_from_safetensors(fake_model, tmp_path, cfg, ranks=[0]) == "ok"
    assert NanoGPT.load_from_safetensors(fake_model, tmp_path, ranks=[0]) == "ok"
    assert load_calls == [
        (fake_model, tmp_path, {"ranks": [0]}),
        (fake_model, tmp_path, {"spec": (type(fake_model), cfg), "ranks": [0]}),
        (fake_model, tmp_path, {"ranks": [0]}),
    ]

    # _prepare_load host guards: empty parameter_names, missing/non-2D wte, bad wpe, uncovered params, untied padding.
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


def test_patch_hf_config_branches():
    # Untied source -> tied model flips tie_word_embeddings to True, updates n_positions + n_ctx and architecture dims.
    hf_config = {
        "tie_word_embeddings": False,
        "n_positions": 128,
        "n_ctx": 128,
        "vocab_size": 100,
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

    # Stale n_ctx is updated even when n_positions already matches block_size;
    # omitted n_positions matching HF's 1024 default is not injected.
    stale_ctx = {"n_positions": 32, "n_ctx": 128}
    patch_hf_config(nanogpt_config(block_size=32), stale_ctx)
    assert stale_ctx["n_ctx"] == 32
    default_pos: dict = {}
    patch_hf_config(nanogpt_config(block_size=1024), default_pos)
    assert "n_positions" not in default_pos

    # Fixed positional embeddings leave existing n_positions/n_ctx untouched.
    fixed_pos = {"n_positions": 512, "n_ctx": 512}
    patch_hf_config(nanogpt_config(block_size=32, positional_embedding_type="fixed"), fixed_pos)
    assert fixed_pos["n_positions"] == 512 and fixed_pos["n_ctx"] == 512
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
    hf.export(model, tmp_path / "export", hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(tmp_path / "export"), saved_weights(read_safetensors_dir(source)))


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
    model.eval()
    logits = model(
        ttml.autograd.Tensor.from_numpy(
            ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
        ),
        build_causal_mask(POSITIONS, device=True),
    )
    got = logits.to_numpy(ttnn.DataType.FLOAT32).reshape(POSITIONS, -1)[:, :VOCAB]
    ttml.autograd.AutoContext.get_instance().reset_graph()
    assert_within_bf16_ulp(got, expected, "logits vs HF", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0)


@pytest.mark.requires_device
def test_transformers_loads_the_export(tmp_path):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config())
    load_gpt2_from_safetensors(model, source, model.config)
    hf.export(model, tmp_path / "export", hf_source_dir=source)
    reloaded = transformers.GPT2LMHeadModel.from_pretrained(tmp_path / "export", dtype=torch.bfloat16)
    original = transformers.GPT2LMHeadModel.from_pretrained(source, dtype=torch.bfloat16)
    assert reloaded.state_dict().keys() == original.state_dict().keys()
    for (name, got), (ref_name, expected) in zip(
        reloaded.state_dict().items(), original.state_dict().items(), strict=True
    ):
        assert name == ref_name
        assert torch.equal(got, expected), name


@pytest.mark.requires_device
def test_bias_false_model_loads_and_exports(tmp_path):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config(bias=False))
    result = load_gpt2_from_safetensors(model, source, model.config)
    assert result.left_at_init == (), result
    out = hf.export(model, tmp_path / "export", hf_source_dir=source)
    exported = read_safetensors_dir(out)
    assert "transformer.ln_f.bias" not in exported
    assert "transformer.h.0.attn.c_attn.bias" in exported
    expected = {
        k: v
        for k, v in saved_weights(read_safetensors_dir(source)).items()
        if not k.endswith((".ln_f.bias", ".ln_1.bias", ".ln_2.bias"))
    }
    assert_same_tensors(exported, expected)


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
def test_padded_vocab_export_updates_config_and_reloads(tmp_path, tied):
    """Loading a smaller-vocab GPT-2 checkpoint (like 50257 -> 50304) and exporting updates vocab_size in config.json."""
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
    out = hf.export(model, tmp_path / "export", hf_source_dir=source)
    assert json.loads((out / "config.json").read_text())["vocab_size"] == VOCAB + 8
    reloaded = transformers.GPT2LMHeadModel.from_pretrained(out, dtype=torch.bfloat16)
    original = transformers.GPT2LMHeadModel.from_pretrained(source, dtype=torch.bfloat16)
    wte = reloaded.transformer.wte.weight
    assert tuple(wte.shape) == (VOCAB + 8, EMBD)
    assert torch.equal(wte[:VOCAB], original.transformer.wte.weight)
    assert not wte[VOCAB:].any(), "vocab padding rows must be zeros"
    if not tied:
        head = reloaded.lm_head.weight
        assert tuple(head.shape) == (VOCAB + 8, EMBD)
        assert torch.equal(head[:VOCAB], original.transformer.wte.weight)
        assert not head[VOCAB:].any(), "head padding rows must be zeros"


@pytest.mark.requires_device
def test_export_without_hf_source_dir_leaves_existing_config_json_untouched(tmp_path):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config(tied=False))
    load_gpt2_from_safetensors(model, source, model.config)
    out = tmp_path / "export"
    out.mkdir()
    sentinel = b'{"tie_word_embeddings": true, "sentinel": true}\n'
    (out / "config.json").write_bytes(sentinel)
    hf.export(model, out, hf_source_dir=None)
    assert (out / "config.json").read_bytes() == sentinel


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
def test_fixed_positional_embedding_loads_and_exports(tmp_path):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config(positional_embedding_type="fixed"))
    result = load_gpt2_from_safetensors(model, source, model.config)
    assert result.left_at_init == ()
    assert "transformer.wpe.weight" in result.unused
    out = hf.export(model, tmp_path / "export", hf_source_dir=source)
    exported = read_safetensors_dir(out)
    assert "transformer.wpe.weight" not in exported
    expected = {k: v for k, v in saved_weights(read_safetensors_dir(source)).items() if k != "transformer.wpe.weight"}
    assert_same_tensors(exported, expected)


@pytest.mark.requires_device
def test_f16_multishard_checkpoint_loads(tmp_path):
    import ml_dtypes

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
def test_logits_check_catches_untransposed_conv1d(tmp_path, expect_error):
    """Negative control: leaving square c_proj weights untransposed fails the ULP bound."""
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
    model.eval()
    logits = model(
        ttml.autograd.Tensor.from_numpy(
            ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
        ),
        build_causal_mask(POSITIONS, device=True),
    )
    got = logits.to_numpy(ttnn.DataType.FLOAT32).reshape(POSITIONS, -1)[:, :VOCAB]
    ttml.autograd.AutoContext.get_instance().reset_graph()
    with expect_error(AssertionError, "untransposed c_proj"):
        assert_within_bf16_ulp(
            got, expected, "untransposed c_proj", LOGITS_MAX_ULP, LOGITS_P99_ULP, p99_floor_binades=0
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
    # Give fc/weight distinct values from wte so reload proves lm_head.weight was actually loaded.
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
def test_a_tied_export_keeps_the_config_it_was_loaded_with(tmp_path):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config())
    load_gpt2_from_safetensors(model, source, model.config)
    export = hf.export(model, tmp_path / "export", hf_source_dir=source)
    assert (export / "config.json").read_bytes() == (source / "config.json").read_bytes()


@pytest.mark.requires_device
def test_load_hf_error_paths_and_left_at_init(tmp_path, expect_error):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config())

    # Untied checkpoint refused for a tied model.
    untied_source = tmp_path / "untied"
    hf_gpt2(untied_source, tied=False)
    with expect_error(RuntimeError, "weight_tying=Disabled"):
        load_gpt2_from_safetensors(model, untied_source, model.config)

    # Checkpoint vocab larger than config.vocab_size refused.
    small_vocab_cfg = NanoGPTConfig(
        vocab_size=VOCAB - 8,
        block_size=POSITIONS,
        n_embd=EMBD,
        n_layer=LAYERS,
        n_head=HEADS,
        dropout=0.0,
        weight_tying=WeightTyingType.Enabled,
    )
    with expect_error(RuntimeError, "does not fit the model's vocab_size"):
        load_gpt2_from_safetensors(NanoGPT(small_vocab_cfg), source, small_vocab_cfg)

    # Fewer positions than block_size refused.
    with expect_error(RuntimeError, "fewer than the model's block_size"):
        load_gpt2_from_safetensors(
            NanoGPT(nanogpt_config(block_size=POSITIONS * 2)), source, nanogpt_config(block_size=POSITIONS * 2)
        )

    # Unknown parameter in spec refused.
    with expect_error(RuntimeError, "does not have"):
        hf.load(model, source, spec=HfSpec(rules=(WeightRule.one_to_one("NanoGPT/nonexistent/weight", "x", (1,)),)))

    # Checkpoint tensor shape mismatch refused.
    with expect_error(RuntimeError, "model's config implies"):
        hf.load(
            model,
            source,
            spec=HfSpec(rules=(WeightRule.one_to_one("NanoGPT/ln_f_gamma", "transformer.ln_f.weight", (EMBD + 1,)),)),
        )

    # 1-D row-vector canonical shape mismatch refused.
    bad_1d = tmp_path / "bad_1d"
    bad_1d.mkdir()
    safetensors_numpy.save_file({"g": np.zeros((EMBD // 2,), np.float32)}, str(bad_1d / "model.safetensors"))
    with expect_error(RuntimeError, "canonical shape"):
        hf.load(model, bad_1d, spec=HfSpec(rules=(WeightRule.one_to_one("NanoGPT/ln_f_gamma", "g", (EMBD // 2,)),)))

    # 2-D fewer-rows mismatch refused by default when not opted into allow_row_padding.
    short_wpe = tmp_path / "short_wpe"
    short_wpe.mkdir()
    safetensors_numpy.save_file(
        {"wpe": np.zeros((POSITIONS // 2, EMBD), np.float32)}, str(short_wpe / "model.safetensors")
    )
    with expect_error(RuntimeError, "canonical shape.*does not match expected 2-D"):
        hf.load(
            model,
            short_wpe,
            spec=HfSpec(rules=(WeightRule.one_to_one("NanoGPT/pos_emb/weight", "wpe", (POSITIONS // 2, EMBD)),)),
        )

    # Partial spec leaves unmapped parameter at init and reports it.
    omitted = "NanoGPT/ln_f_gamma"
    full_spec = NanoGPT.hf_spec(model.config, model.parameters())
    partial_spec = HfSpec(rules=tuple(r for r in full_spec.rules if r.ttml.tensors[0].name != omitted))
    before_gamma = model.parameters()[omitted].to_numpy(ttnn.DataType.FLOAT32)
    result = hf.load(model, source, spec=partial_spec)
    assert result.left_at_init == (omitted,)
    assert np.array_equal(model.parameters()[omitted].to_numpy(ttnn.DataType.FLOAT32), before_gamma)

    # 2-D column mismatch refused atomically before any parameter (including an earlier valid one) is written.
    bad_dir = tmp_path / "bad_cols"
    bad_dir.mkdir()
    safetensors_numpy.save_file(
        {"g": np.full((EMBD,), 7.0, np.float32), "w": np.zeros((VOCAB, EMBD // 2), np.float32)},
        str(bad_dir / "model.safetensors"),
    )
    bad_spec = HfSpec(
        rules=(
            WeightRule.one_to_one("NanoGPT/ln_f_gamma", "g", (EMBD,)),
            WeightRule.one_to_one("NanoGPT/fc/weight", "w", (VOCAB, EMBD // 2)),
        )
    )
    before_gamma_atomic = model.parameters()["NanoGPT/ln_f_gamma"].to_numpy(ttnn.DataType.FLOAT32)
    before_fc = model.parameters()["NanoGPT/fc/weight"].to_numpy(ttnn.DataType.FLOAT32)
    with expect_error(RuntimeError, "canonical shape.*does not match expected 2-D"):
        hf.load(model, bad_dir, spec=bad_spec)
    assert np.array_equal(model.parameters()["NanoGPT/ln_f_gamma"].to_numpy(ttnn.DataType.FLOAT32), before_gamma_atomic)
    assert np.array_equal(model.parameters()["NanoGPT/fc/weight"].to_numpy(ttnn.DataType.FLOAT32), before_fc)
