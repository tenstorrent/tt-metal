# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""GPT-2's HF table (``ttml.models.nanogpt.hf_layout``) and shared ``ttml.models.hf_layout`` reader tests.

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
from ttml.models import WeightTyingType
from ttml.models.hf_layout import (
    HfCheckpoint,
    HfTensor,
    HfTensors,
    LoadResult,
    assemble_hf_tensors,
    load_hf,
    split_hf_tensors,
)
from ttml.models.nanogpt import (
    NanoGPT,
    NanoGPTConfig,
    export_hf_checkpoint,
    export_hf_model,
    hf_layout,
    load_from_safetensors,
    load_gpt2_from_safetensors,
)
from ttml.models.nanogpt.safetensors_loader import _update_config_json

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
# Device-free tests for ttml.models.hf_layout reader primitives & NanoGPT layout
# ---------------------------------------------------------------------------


def test_hf_tensor_transposed_validation_and_roundtrip(expect_error):
    with expect_error(ValueError, "2-D"):
        HfTensor("bias", (8,), transposed=True)
    held = HfTensors((HfTensor("c_attn.weight", (4, 12), transposed=True),))
    assert held.expected_2d_shape == (12, 4)
    src = np.arange(48, dtype=np.float32).reshape(4, 12)
    assembled = assemble_hf_tensors({"c_attn.weight": src}, held)
    assert assembled.shape == (12, 4)
    np.testing.assert_array_equal(assembled, src.T)
    recovered = split_hf_tensors(assembled, held)
    np.testing.assert_array_equal(recovered["c_attn.weight"], src)


def test_assemble_hf_tensors_validates_missing_and_bad_transform(expect_error):
    held = HfTensors(
        (HfTensor("a", (2, 4)), HfTensor("b", (2, 4))),
        from_hf=lambda a, b: [a],  # wrong block count
        to_hf=lambda a, b: [a, b],
    )
    with expect_error(RuntimeError, "missing from values"):
        assemble_hf_tensors({"a": np.zeros((2, 4))}, held)
    with expect_error(RuntimeError, "has shape"):
        assemble_hf_tensors({"a": np.zeros((3, 4)), "b": np.zeros((2, 4))}, held)
    with expect_error(RuntimeError, "from_hf returned 1 blocks"):
        assemble_hf_tensors({"a": np.zeros((2, 4)), "b": np.zeros((2, 4))}, held)

    bad_shape_held = HfTensors(
        (HfTensor("a", (2, 4)),),
        from_hf=lambda a: [a[:, :2]],  # wrong block shape
        to_hf=lambda a: [a],
    )
    with expect_error(RuntimeError, "block has shape"):
        assemble_hf_tensors({"a": np.zeros((2, 4))}, bad_shape_held)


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


def test_hf_layout_guards_and_alias(expect_error):
    assert load_from_safetensors is load_gpt2_from_safetensors
    with expect_error(TypeError, "iterable of parameter names"):
        hf_layout(nanogpt_config(), "NanoGPT/fc/weight")
    with expect_error(ValueError, "positive"):
        hf_layout(nanogpt_config(), vocab_size=0)


def test_update_config_json_branches(tmp_path):
    # Untied source -> tied model flips tie_word_embeddings to True, updates n_positions + n_ctx and vocab_size.
    out = tmp_path / "out"
    out.mkdir()
    (out / "config.json").write_text(
        json.dumps({"tie_word_embeddings": False, "n_positions": 128, "n_ctx": 128, "vocab_size": 100})
    )
    _update_config_json(nanogpt_config(tied=True, block_size=32), out)
    updated = json.loads((out / "config.json").read_text())
    assert updated["tie_word_embeddings"] is True
    assert updated["n_positions"] == 32
    assert updated["n_ctx"] == 32
    assert updated["vocab_size"] == VOCAB


def test_the_layout_names_every_weight_transformers_saves(tmp_path):
    """Device-free: the table and a ``save_pretrained`` checkpoint agree on every name and shape."""
    hf_gpt2(tmp_path)
    saved = {name: value.shape for name, value in saved_weights(read_safetensors_dir(tmp_path)).items()}
    held = {t.name: t.shape for tensors in hf_layout(nanogpt_config()).values() for t in tensors.tensors}
    assert held == saved


def test_layout_variants_bias_false_and_fixed_pos():
    layout_no_bias = hf_layout(nanogpt_config(bias=False))
    assert "NanoGPT/ln_f_beta" not in layout_no_bias
    assert "NanoGPT/blocks/0/ln1/beta" not in layout_no_bias
    # Linear layers in MultiHeadAttention and GPTMLP always carry biases.
    assert "NanoGPT/blocks/0/attention/qkv_linear/bias" in layout_no_bias
    assert "NanoGPT/blocks/0/mlp/fc1/bias" in layout_no_bias

    layout_fixed = hf_layout(nanogpt_config(positional_embedding_type="fixed"))
    assert "NanoGPT/pos_emb/weight" not in layout_fixed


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
    export_hf_model(model, tmp_path / "export", hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(tmp_path / "export"), saved_weights(read_safetensors_dir(source)))


@pytest.mark.requires_device
def test_unprefixed_hub_checkpoint_loads_and_truncates_wpe(tmp_path):
    """Hub GPT-2 files omit ``transformer.``; ``_canonical_name`` normalizes them on load (including wpe cut)."""
    source = tmp_path / "source"
    hf_gpt2(source)
    hub = tmp_path / "hub"
    hub.mkdir()
    unprefixed = {
        name.removeprefix("transformer."): value for name, value in saved_weights(read_safetensors_dir(source)).items()
    }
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
    export_hf_model(model, tmp_path / "export", hf_source_dir=source)
    reloaded = transformers.GPT2LMHeadModel.from_pretrained(tmp_path / "export", dtype=torch.bfloat16)
    original = transformers.GPT2LMHeadModel.from_pretrained(source, dtype=torch.bfloat16)
    for (name, got), (_, expected) in zip(reloaded.state_dict().items(), original.state_dict().items()):
        assert torch.equal(got, expected), name


@pytest.mark.requires_device
def test_bias_false_model_loads_and_exports(tmp_path):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config(bias=False))
    result = load_gpt2_from_safetensors(model, source, model.config)
    assert result.left_at_init == (), result
    out = export_hf_model(model, tmp_path / "export", hf_source_dir=source)
    exported = read_safetensors_dir(out)
    assert "transformer.ln_f.bias" not in exported
    assert "transformer.h.0.attn.c_attn.bias" in exported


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
    out = export_hf_model(model, tmp_path / "export", hf_source_dir=source)
    cfg = json.loads((out / "config.json").read_text())
    assert cfg["n_positions"] == 32
    if "n_ctx" in cfg:
        assert cfg["n_ctx"] == 32
    reloaded = transformers.GPT2LMHeadModel.from_pretrained(out, dtype=torch.bfloat16)
    assert tuple(reloaded.transformer.wpe.weight.shape) == (32, EMBD)


@pytest.mark.requires_device
def test_padded_vocab_export_updates_config_and_reloads(tmp_path):
    """Loading a smaller-vocab GPT-2 checkpoint (like 50257 -> 50304) and exporting updates vocab_size in config.json."""
    source = tmp_path / "source"
    hf_gpt2(source)
    padded_cfg = NanoGPTConfig(
        vocab_size=VOCAB + 8,
        block_size=POSITIONS,
        n_embd=EMBD,
        n_layer=LAYERS,
        n_head=HEADS,
        dropout=0.0,
        weight_tying=WeightTyingType.Enabled,
    )
    model = NanoGPT(padded_cfg)
    result = model.load_from_safetensors(source)
    assert isinstance(result, LoadResult) and result.left_at_init == ()
    out = export_hf_model(model, tmp_path / "export", hf_source_dir=source)
    assert json.loads((out / "config.json").read_text())["vocab_size"] == VOCAB + 8
    reloaded = transformers.GPT2LMHeadModel.from_pretrained(out, dtype=torch.bfloat16)
    assert tuple(reloaded.transformer.wte.weight.shape) == (VOCAB + 8, EMBD)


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
    export_hf_model(model, out, hf_source_dir=None)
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
    out = export_hf_model(model, tmp_path / "export", hf_source_dir=source)
    assert "transformer.wpe.weight" not in read_safetensors_dir(out)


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


@pytest.mark.requires_device
def test_logits_check_catches_untransposed_conv1d(tmp_path):
    """Negative control: leaving square c_proj weights untransposed fails the ULP bound."""
    ids, expected = hf_gpt2(tmp_path, tied=True)
    model = NanoGPT(nanogpt_config(tied=True))
    layout = hf_layout(model.config, model.parameters())
    broken_layout = {
        name: (
            HfTensors((HfTensor(held.tensors[0].name, held.tensors[0].shape, transposed=False),))
            if name.endswith("out_linear/weight")
            else held
        )
        for name, held in layout.items()
    }
    load_hf(model, broken_layout, tmp_path)
    model.eval()
    logits = model(
        ttml.autograd.Tensor.from_numpy(
            ids.reshape(1, 1, 1, -1).astype(np.uint32), ttnn.Layout.ROW_MAJOR, ttnn.DataType.UINT32
        ),
        build_causal_mask(POSITIONS, device=True),
    )
    got = logits.to_numpy(ttnn.DataType.FLOAT32).reshape(POSITIONS, -1)[:, :VOCAB]
    ttml.autograd.AutoContext.get_instance().reset_graph()
    with pytest.raises(AssertionError):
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
    live = read_safetensors_dir(export_hf_model(model, tmp_path / "live"))
    offline = read_safetensors_dir(export_hf_checkpoint(tmp_path / "ckpt", model.config, tmp_path / "offline"))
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
    live = export_hf_model(model, tmp_path / "live", hf_source_dir=source)
    dcp.save(str(tmp_path / "ckpt"), model=model)
    offline = export_hf_checkpoint(tmp_path / "ckpt", model.config, tmp_path / "offline", hf_source_dir=source)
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
    export = export_hf_model(model, tmp_path / "export", hf_source_dir=source)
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

    # Unknown parameter in layout refused.
    with expect_error(RuntimeError, "does not have"):
        load_hf(model, {"NanoGPT/nonexistent/weight": HfTensors((HfTensor("x", (1,)),))}, source)

    # Checkpoint tensor shape mismatch refused.
    with expect_error(RuntimeError, "model's config implies"):
        load_hf(model, {"NanoGPT/ln_f_gamma": HfTensors((HfTensor("transformer.ln_f.weight", (EMBD + 1,)),))}, source)

    # 1-D row-vector canonical shape mismatch refused.
    bad_1d = tmp_path / "bad_1d"
    bad_1d.mkdir()
    safetensors_numpy.save_file({"g": np.zeros((EMBD // 2,), np.float32)}, str(bad_1d / "model.safetensors"))
    with expect_error(RuntimeError, "canonical shape"):
        load_hf(model, {"NanoGPT/ln_f_gamma": HfTensors((HfTensor("g", (EMBD // 2,)),))}, bad_1d)

    # 2-D fewer-rows mismatch refused by default when not opted into allow_row_padding.
    short_wpe = tmp_path / "short_wpe"
    short_wpe.mkdir()
    safetensors_numpy.save_file(
        {"wpe": np.zeros((POSITIONS // 2, EMBD), np.float32)}, str(short_wpe / "model.safetensors")
    )
    with expect_error(RuntimeError, "does not fit canonical shape"):
        load_hf(model, {"NanoGPT/pos_emb/weight": HfTensors((HfTensor("wpe", (POSITIONS // 2, EMBD)),))}, short_wpe)

    # Partial layout leaves unmapped parameter at init and reports it.
    partial_layout = hf_layout(model.config, model.parameters())
    omitted = "NanoGPT/ln_f_gamma"
    del partial_layout[omitted]
    before_gamma = model.parameters()[omitted].to_numpy(ttnn.DataType.FLOAT32)
    result = load_hf(model, partial_layout, source)
    assert result.left_at_init == (omitted,)
    assert np.array_equal(model.parameters()[omitted].to_numpy(ttnn.DataType.FLOAT32), before_gamma)

    # 2-D column mismatch refused atomically before any parameter (including an earlier valid one) is written.
    bad_dir = tmp_path / "bad_cols"
    bad_dir.mkdir()
    safetensors_numpy.save_file(
        {"g": np.full((EMBD,), 7.0, np.float32), "w": np.zeros((VOCAB, EMBD // 2), np.float32)},
        str(bad_dir / "model.safetensors"),
    )
    bad_layout = {
        "NanoGPT/ln_f_gamma": HfTensors((HfTensor("g", (EMBD,)),)),
        "NanoGPT/fc/weight": HfTensors((HfTensor("w", (VOCAB, EMBD // 2)),)),
    }
    before_gamma_atomic = model.parameters()["NanoGPT/ln_f_gamma"].to_numpy(ttnn.DataType.FLOAT32)
    before_fc = model.parameters()["NanoGPT/fc/weight"].to_numpy(ttnn.DataType.FLOAT32)
    with expect_error(RuntimeError, "does not fit canonical shape"):
        load_hf(model, bad_layout, bad_dir)
    assert np.array_equal(model.parameters()["NanoGPT/ln_f_gamma"].to_numpy(ttnn.DataType.FLOAT32), before_gamma_atomic)
    assert np.array_equal(model.parameters()["NanoGPT/fc/weight"].to_numpy(ttnn.DataType.FLOAT32), before_fc)


def test_deepseek_has_no_hf_io_and_says_what_to_use(expect_error):
    from ttml.models import deepseek

    for call in (
        lambda: deepseek.load_from_safetensors(None, "dir"),
        lambda: deepseek.export_hf_model(None, "dir"),
        lambda: deepseek.export_hf_checkpoint("ckpt", None, "dir"),
    ):
        with expect_error(NotImplementedError, "ttml.distributed_checkpointing"):
            call()
