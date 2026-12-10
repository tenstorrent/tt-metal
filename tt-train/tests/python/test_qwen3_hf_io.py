# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Qwen3's HF table (``ttml.models.qwen3.hf_layout``), against checkpoints ``transformers`` saves.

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
from llama_safetensors_helpers import assert_same_tensors, read_safetensors_dir
from ttml.common.utils import build_causal_mask
from ttml.models import WeightTyingType
from ttml.models.qwen3 import (
    Qwen3,
    Qwen3Config,
    export_hf_checkpoint,
    export_hf_model,
    hf_layout,
    load_from_safetensors,
)

torch = pytest.importorskip("torch")
transformers = pytest.importorskip("transformers")
safetensors_numpy = pytest.importorskip("safetensors.numpy")

HIDDEN = 64
HEADS = 4
KV_HEADS = 2
HEAD_DIM = 32
LAYERS = 2
INTERMEDIATE = 128
VOCAB = 120  # not a multiple of 32: the untied embedding is padded to 128 rows
SEQ = 32
ROPE_THETA = 1_000_000.0

# BF16 logit parity bounds against transformers float32 reference (a broken RoPE/QK-norm/KV mapping exceeds hundreds of ULP).
LOGITS_MAX_ULP = 32.0
LOGITS_P99_ULP = 8.0


def hf_qwen3(directory, tied: bool, bias: bool = False):
    """Save a small random ``Qwen3ForCausalLM`` into *directory* in bf16; return a prompt and HF's float32 logits."""
    config = transformers.Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=VOCAB,
        max_position_embeddings=SEQ,
        attention_bias=bias,
        tie_word_embeddings=tied,
        rope_parameters={"rope_type": "default", "rope_theta": ROPE_THETA},
    )
    torch.manual_seed(0)
    model = transformers.Qwen3ForCausalLM(config).eval()
    with torch.no_grad():
        for name, param in model.named_parameters():
            if name.endswith("norm.weight"):
                param.copy_(torch.rand_like(param) + 0.5)  # distinct gains, so a misordered norm shows
            else:
                param.copy_(torch.randn_like(param) * HIDDEN**-0.5)
    model.to(torch.bfloat16).save_pretrained(directory)
    model.float()
    ids = np.random.default_rng(7).integers(0, VOCAB, (1, SEQ))
    with torch.no_grad():
        return ids, model(torch.from_numpy(ids)).logits[0].numpy()


def ttml_config(tied: bool, bias: bool = False) -> Qwen3Config:
    return Qwen3Config(
        hidden_size=HIDDEN,
        intermediate_size=INTERMEDIATE,
        num_hidden_layers=LAYERS,
        num_attention_heads=HEADS,
        num_key_value_heads=KV_HEADS,
        head_dim=HEAD_DIM,
        vocab_size=VOCAB,
        max_position_embeddings=SEQ,
        attention_bias=bias,
        rope_theta=ROPE_THETA,
        weight_tying=WeightTyingType.Enabled if tied else WeightTyingType.Disabled,
    )


CASES = [(False, False), (True, False), (False, True)]
IDS = ["untied", "tied", "untied_bias"]


@pytest.mark.parametrize("tied,bias", CASES, ids=IDS)
def test_the_layout_names_every_tensor_transformers_saves(tmp_path, tied, bias):
    """Device-free: the table and a ``save_pretrained`` checkpoint agree on every name and shape."""
    hf_qwen3(tmp_path, tied, bias)
    saved = {name: value.shape for name, value in read_safetensors_dir(tmp_path).items()}
    layout = hf_layout(ttml_config(tied, bias))
    held = {tensor.name: tensor.shape for tensors in layout.values() for tensor in tensors.tensors}
    assert held == saved


@pytest.mark.requires_device
@pytest.mark.parametrize("tied,bias", CASES, ids=IDS)
def test_an_export_reproduces_the_checkpoint_it_was_loaded_from(tmp_path, tied, bias):
    source = tmp_path / "source"
    hf_qwen3(source, tied, bias)
    model = Qwen3(ttml_config(tied, bias))
    result = load_from_safetensors(model, source, model.config)
    assert result.left_at_init == () and result.unused == (), result
    export = export_hf_model(model, model.config, tmp_path / "export", hf_source_dir=source)
    assert_same_tensors(read_safetensors_dir(tmp_path / "export"), read_safetensors_dir(source))
    assert (tmp_path / "export" / "config.json").read_bytes() == (source / "config.json").read_bytes()
    assert export == str(tmp_path / "export")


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
@pytest.mark.parametrize("tied", [True, False], ids=["tied", "untied"])
def test_a_dcp_checkpoint_exports_offline(tmp_path, tied):
    source = tmp_path / "source"
    hf_qwen3(source, tied=tied)
    model = Qwen3(ttml_config(tied=tied))
    load_from_safetensors(model, source, model.config)
    dcp.save(str(tmp_path / "ckpt"), model=model)
    out = export_hf_checkpoint(tmp_path / "ckpt", model.config, tmp_path / "export")
    assert out == tmp_path / "export"
    assert_same_tensors(read_safetensors_dir(out), read_safetensors_dir(source))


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
