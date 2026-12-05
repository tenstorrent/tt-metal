# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""GPT-2's HF table (``ttml.models.nanogpt.hf_layout``), against checkpoints ``transformers`` saves.

``save_pretrained`` names GPT-2 tensors ``transformer.h.0...``; the hub files and the export name them ``h.0...``.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

import ttnn
import ttml
import ttml.distributed_checkpointing as dcp
from ttml.models import WeightTyingType
from ttml.models.nanogpt import (
    NanoGPT,
    NanoGPTConfig,
    export_hf_checkpoint,
    export_hf_model,
    hf_layout,
    load_gpt2_from_safetensors,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_numpy = pytest.importorskip("safetensors.numpy")

EMBD = 64
HEADS = 2
LAYERS = 2
VOCAB = 120  # not a multiple of 32: an untied embedding is padded to 128 rows
POSITIONS = 64


def hf_gpt2(directory) -> None:
    """Save a small random, tied ``GPT2LMHeadModel`` into *directory* in bf16."""
    config = transformers.GPT2Config(
        n_embd=EMBD, n_head=HEADS, n_layer=LAYERS, vocab_size=VOCAB, n_positions=POSITIONS, tie_word_embeddings=True
    )
    torch.manual_seed(0)
    model = transformers.GPT2LMHeadModel(config).eval()
    with torch.no_grad():
        for param in model.parameters():
            param.copy_(torch.randn_like(param) * 0.1)
    model.to(torch.bfloat16).save_pretrained(directory)


def nanogpt_config(tied: bool = True, block_size: int = POSITIONS) -> NanoGPTConfig:
    return NanoGPTConfig(
        vocab_size=VOCAB,
        block_size=block_size,
        n_embd=EMBD,
        n_layer=LAYERS,
        n_head=HEADS,
        dropout=0.0,
        weight_tying=WeightTyingType.Enabled if tied else WeightTyingType.Disabled,
    )


def read_dir(directory) -> dict[str, np.ndarray]:
    tensors = {}
    for path in sorted(directory.glob("*.safetensors")):
        tensors.update(safetensors_numpy.load_file(str(path)))
    return tensors


def hub_names(tensors: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """The weights as the hub files name them: no ``transformer.`` prefix, no attention-mask buffers."""
    return {
        name.removeprefix("transformer."): value
        for name, value in tensors.items()
        if not name.endswith((".attn.bias", ".attn.masked_bias"))
    }


def assert_same_tensors(got, expected):
    assert sorted(got) == sorted(expected)
    for name, value in expected.items():
        assert (got[name].dtype, got[name].shape) == (value.dtype, value.shape), name
        assert got[name].tobytes() == value.tobytes(), f"{name}: other values than the checkpoint's"


def test_the_layout_names_every_weight_transformers_saves(tmp_path):
    """Device-free: the table and a ``save_pretrained`` checkpoint agree on every name and shape."""
    hf_gpt2(tmp_path)
    saved = {name: value.shape for name, value in hub_names(read_dir(tmp_path)).items()}
    held = {t.name: t.shape for tensors in hf_layout(nanogpt_config()).values() for t in tensors.tensors}
    assert held == saved


@pytest.mark.requires_device
def test_an_export_reproduces_the_checkpoint_it_was_loaded_from(tmp_path):
    """Conv1D weights come back transposed to [in, out] and the vocab without padding, bit for bit."""
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config())
    result = load_gpt2_from_safetensors(model, source, model.config)
    assert result.left_at_init == (), result
    export_hf_model(model, tmp_path / "export", hf_source_dir=source)
    assert_same_tensors(read_dir(tmp_path / "export"), hub_names(read_dir(source)))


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
def test_a_shorter_block_size_keeps_the_first_positions(tmp_path):
    hf_gpt2(tmp_path)
    model = NanoGPT(nanogpt_config(block_size=32))
    load_gpt2_from_safetensors(model, tmp_path, model.config)
    wpe = read_dir(tmp_path)["transformer.wpe.weight"].astype(np.float32)
    got = model.parameters()["NanoGPT/pos_emb/weight"].to_numpy(ttnn.DataType.FLOAT32).reshape(32, EMBD)
    assert np.array_equal(got, wpe[:32])


@pytest.mark.requires_device
def test_a_dcp_checkpoint_exports_offline(tmp_path):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config(tied=False))
    load_gpt2_from_safetensors(model, source, model.config)
    dcp.save(str(tmp_path / "ckpt"), model=model)
    live = read_dir(export_hf_model(model, tmp_path / "live"))
    offline = read_dir(export_hf_checkpoint(tmp_path / "ckpt", model.config, tmp_path / "offline"))
    assert_same_tensors(offline, live)
    assert "lm_head.weight" in offline, "an untied model writes its own head"


@pytest.mark.requires_device
def test_an_untied_export_says_its_head_is_its_own(tmp_path):
    """GPT-2's config ties the head to wte. An untied model writes its own head, so the config copied next to it, live
    and offline, says it is untied, and transformers loads the head as a weight of its own."""
    source = tmp_path / "source"
    hf_gpt2(source)
    assert json.loads((source / "config.json").read_text())["tie_word_embeddings"] is True, "premise"
    model = NanoGPT(nanogpt_config(tied=False))
    load_gpt2_from_safetensors(model, source, model.config)
    live = export_hf_model(model, tmp_path / "live", hf_source_dir=source)
    dcp.save(str(tmp_path / "ckpt"), model=model)
    offline = export_hf_checkpoint(tmp_path / "ckpt", model.config, tmp_path / "offline", hf_source_dir=source)
    for export in (live, offline):
        assert json.loads((export / "config.json").read_text())["tie_word_embeddings"] is False, export
    reloaded = transformers.GPT2LMHeadModel.from_pretrained(live, dtype=torch.bfloat16)
    assert reloaded.lm_head.weight is not reloaded.transformer.wte.weight
    head = torch.from_numpy(read_dir(live)["lm_head.weight"].astype(np.float32)).to(torch.bfloat16)
    assert torch.equal(reloaded.lm_head.weight, head)


@pytest.mark.requires_device
def test_a_tied_export_keeps_the_config_it_was_loaded_with(tmp_path):
    source = tmp_path / "source"
    hf_gpt2(source)
    model = NanoGPT(nanogpt_config())
    load_gpt2_from_safetensors(model, source, model.config)
    export = export_hf_model(model, tmp_path / "export", hf_source_dir=source)
    assert (export / "config.json").read_bytes() == (source / "config.json").read_bytes()


def test_deepseek_has_no_hf_io_and_says_what_to_use(expect_error):
    from ttml.models import deepseek

    for call in (
        lambda: deepseek.load_from_safetensors(None, "dir"),
        lambda: deepseek.export_hf_model(None, "dir"),
        lambda: deepseek.export_hf_checkpoint("ckpt", None, "dir"),
    ):
        with expect_error(NotImplementedError, "ttml.distributed_checkpointing"):
            call()
