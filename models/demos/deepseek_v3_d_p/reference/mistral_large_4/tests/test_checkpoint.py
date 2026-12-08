# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""The host checkpoint reader against the real Mistral Large 4 checkpoint (host only, a few small reads)."""

import json
import struct

import pytest
import torch
from safetensors.torch import save_file

from models.demos.deepseek_v3.utils.hf_model_utils import dequantize_weight_tensor
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.checkpoint import (
    INDEX_FILE,
    QUANT_BLOCK,
    ML4Checkpoint,
    dequantize_fp8_blocks,
)
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.tests.real_checkpoint import REAL_LAYERS, open_checkpoint
from models.demos.deepseek_v3_d_p.reference.mistral_large_4.tests.reduced import reduced_text_config


@pytest.fixture(scope="module")
def checkpoint() -> ML4Checkpoint:
    return open_checkpoint()


def test_dequantize_fp8_blocks_hand_values(expect_error):
    """Each scale entry multiplies one 128 x 128 block; a ragged last block uses the last scale entry."""
    weight = torch.ones(QUANT_BLOCK + 1, 2 * QUANT_BLOCK).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.5, 2.0], [4.0, 8.0]])
    dequantized = dequantize_fp8_blocks(weight, scale, torch.float32)
    assert dequantized[0, 0] == 0.5 and dequantized[QUANT_BLOCK - 1, QUANT_BLOCK - 1] == 0.5
    assert dequantized[0, QUANT_BLOCK] == 2.0 and dequantized[QUANT_BLOCK, 0] == 4.0
    assert dequantized[QUANT_BLOCK, 2 * QUANT_BLOCK - 1] == 8.0
    with expect_error(ValueError, "block scale shape"):
        dequantize_fp8_blocks(weight, scale[:1], torch.float32)


def test_reader_reads_a_written_checkpoint(tmp_path, expect_error):
    """Byte-range reads, dequantization, name mapping and embedding rows on a checkpoint written here."""
    config = {"text_config": reduced_text_config(8)}
    generator = torch.Generator().manual_seed(0)
    fp8 = (torch.randn(130, 256, generator=generator) * 20).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0.25, 0.5], [1.0, 2.0]])
    embedding = torch.randn(7, 6, generator=generator).to(torch.bfloat16)
    tensors = {
        "layers.0.feed_forward.w1.weight": fp8,
        "layers.0.feed_forward.w1.qscale_weight": scale,
        "tok_embeddings.weight": embedding,
        "lerope.alpha": torch.randn(32, generator=generator).to(torch.bfloat16),
    }
    # Two shards, so a tensor's offsets are resolved within its own shard.
    shards = {"consolidated-00001-of-00002.safetensors": list(tensors)[:2]}
    shards["consolidated-00002-of-00002.safetensors"] = list(tensors)[2:]
    for shard, names in shards.items():
        save_file({name: tensors[name] for name in names}, tmp_path / shard)
    weight_map = {name: shard for shard, names in shards.items() for name in names}
    (tmp_path / INDEX_FILE).write_text(json.dumps({"metadata": {}, "weight_map": weight_map}))
    (tmp_path / "config.json").write_text(json.dumps(config))

    reader = ML4Checkpoint(tmp_path, dtype=torch.float32)
    expected = fp8.float() * scale.repeat_interleave(128, 0)[:130].repeat_interleave(128, 1)
    assert torch.equal(reader.tensor("layers.0.feed_forward.w1.weight"), expected)
    assert torch.equal(reader.lerope_alpha(), tensors["lerope.alpha"].float())
    token_ids = torch.tensor([[6, 0], [3, 3]])
    assert torch.equal(reader.embedding(token_ids), embedding.float()[token_ids])
    with expect_error(IndexError, "outside vocabulary"):
        reader.embedding(torch.tensor([7]))
    with expect_error(KeyError, "feed_forward.w2"):
        reader.tensor("layers.0.feed_forward.w2.weight")


def test_dequantization_equals_the_repos_fp8_dequantizer(checkpoint):
    """One real fp8 weight: this reader and the repo's block dequantizer give the same values in bf16 and fp32."""
    name = "layers.0.attention.indexer.wq_b"
    raw, scale = checkpoint._read(f"{name}.weight"), checkpoint._read(f"{name}.qscale_weight")
    assert raw.dtype == torch.float8_e4m3fn and scale.dtype == torch.float32
    ours = checkpoint.tensor(f"{name}.weight")
    assert ours.dtype == torch.float32 and ours.shape == raw.shape
    for dtype in (torch.float32, torch.bfloat16):
        theirs = dequantize_weight_tensor(raw, scale, (QUANT_BLOCK, QUANT_BLOCK), dtype=dtype)
        assert torch.equal(ours.to(dtype), theirs)
    # The scales are powers of two, so bfloat16 holds every dequantized value exactly.
    assert torch.equal(scale.log2(), scale.log2().round())
    assert torch.equal(ours.to(torch.bfloat16).float(), ours)


def test_index_matches_shard_headers(checkpoint):
    """Every tensor the index assigns to the small unquantized shard is in that shard's header, and no other."""
    shard = "consolidated-00053-of-00054.safetensors"
    with open(checkpoint.directory / shard, "rb") as handle:
        (header_len,) = struct.unpack("<Q", handle.read(8))
        header = json.loads(handle.read(header_len))
    header.pop("__metadata__", None)
    indexed = {name for name in checkpoint.native_names() if checkpoint._shard_of[name] == shard}
    assert indexed == set(header)


@pytest.mark.parametrize("layer", REAL_LAYERS)
def test_layer_attention_tensors_follow_the_schedules(checkpoint, layer):
    """Each covered layer has exactly the attention tensors its schedule implies, with the implied shapes."""
    dims = checkpoint.dims
    weights = checkpoint.attention(layer)  # raises when the tensor set differs from the schedule
    nope_width = dims.qk_head_dim - dims.rope_dim(layer)
    expected = {
        "q_proj.weight": (dims.num_heads * dims.qk_head_dim, dims.hidden_size),
        "kv_b_proj.weight": (dims.num_heads * (nope_width + dims.v_head_dim), dims.kv_lora_rank),
        "o_proj.weight": (dims.hidden_size, dims.num_heads * dims.v_head_dim),
        "softmax_scaling.scale": (dims.num_heads,),
        "softmax_scaling.bias": (dims.num_heads,),
    }
    if not dims.shares_kv(layer):
        expected["kv_a_proj_with_mqa.weight"] = (dims.kv_lora_rank + dims.rope_dim(layer), dims.hidden_size)
        expected["kv_a_layernorm.weight"] = (dims.kv_lora_rank,)
    if dims.runs_indexer[layer]:
        expected.update(
            {
                "indexer.q_input_norm.weight": (dims.hidden_size,),
                "indexer.q_input_norm.bias": (dims.hidden_size,),
                "indexer.wq_b.weight": (dims.index_n_heads * dims.index_head_dim, dims.hidden_size),
                "indexer.softmax_scaling.scale": (dims.index_n_heads,),
                "indexer.softmax_scaling.bias": (dims.index_n_heads,),
                "indexer.wk.weight": (dims.index_head_dim, dims.hidden_size),
                "indexer.k_norm.weight": (dims.index_head_dim,),
                "indexer.k_norm.bias": (dims.index_head_dim,),
                "indexer.weights_proj.weight": (dims.index_n_heads, dims.hidden_size),
            }
        )
    assert {name: tuple(tensor.shape) for name, tensor in weights.items()} == expected
    assert all(tensor.dtype == torch.float32 and torch.isfinite(tensor).all() for tensor in weights.values())


def test_every_layer_has_the_tensors_its_schedule_implies(checkpoint):
    """From the index alone, over all 72 layers: KV-sharing layers own no latent projection, top-k reusing
    layers own no indexer, the first layer is dense and the others carry 128 routed experts and a shared one."""
    dims = checkpoint.dims
    for layer in range(dims.num_layers):
        names = set(checkpoint.native_names(f"layers.{layer}."))
        prefix = f"layers.{layer}."
        assert (f"{prefix}attention.wkv_a_with_mqa.weight" in names) != dims.shares_kv(layer), layer
        assert (f"{prefix}attention.indexer.wk.weight" in names) == dims.runs_indexer[layer], layer
        assert (f"{prefix}feed_forward.w1.weight" in names) != dims.is_moe[layer], layer
        assert (f"{prefix}gate.weight" in names) == dims.is_moe[layer], layer
        if dims.is_moe[layer]:
            routed = {name.split(".")[3] for name in names if name.startswith(f"{prefix}experts.")}
            assert routed == {str(expert) for expert in range(dims.n_routed_experts)}, layer
            assert f"{prefix}shared_experts.w2.weight" in names, layer
        assert not any("bias" in name and "norm" not in name for name in names), layer


def test_model_level_tensors(checkpoint):
    dims = checkpoint.dims
    assert checkpoint.lerope_alpha().shape == (dims.qk_rope_head_dim // 2,)
    assert checkpoint.final_norm().shape == (dims.hidden_size,)
    rows = checkpoint.embedding(torch.tensor([[1, 2, dims.vocab_size - 1]]))
    assert rows.shape == (1, 3, dims.hidden_size) and torch.isfinite(rows).all()
    assert not torch.equal(rows[0, 0], rows[0, 1])
