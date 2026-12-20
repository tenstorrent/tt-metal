# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only tests of the V4.1 prefill checkpoint boundary."""

import json
import os
from pathlib import Path

import pytest
import torch
from safetensors.torch import save_file

from models.demos.deepseek_v3_d_p.tt.deepseek_v41.checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.weights import CHECKPOINT_INDEX


@pytest.fixture
def checkpoint(tmp_path):
    config = dict(
        model_type="deepseek_v41_text",
        num_hidden_layers=40,
        num_nextn_predict_layers=3,
        candidate_source_layer_id=20,
        compress_ratios=[0, 0] + [2] * 18 + [1] * 20 + [0] * 3,
        kv_source_layer_ids=[2, 20],
        index_source_layer_ids=[2, 20],
        engram_layer_ids=[1],
        n_routed_experts=2,
    )
    (tmp_path / "config.json").write_text(json.dumps({"text_config": config}))
    return PrefillCheckpoint(tmp_path)


def test_prefill_inventory(checkpoint, expect_error):
    names = checkpoint.names
    assert {key for key in names if key.startswith("layers.20.")} == {
        "layers.20.hc_attn_base",
        "layers.20.hc_attn_scale",
        "layers.20.hc_attn_fn",
        "layers.20.attn_norm.weight",
        "layers.20.attn.compressor.wkv.weight",
        "layers.20.attn.compressor.norm.weight",
        "layers.20.attn.indexer.wk.weight",
        "layers.20.attn.indexer.k_norm.weight",
    }
    assert {
        "embed.weight",
        "layers.1.engram.embed.scale",
        "layers.2.attn.compressor.wgate.weight",
        "layers.2.attn.indexer.wq_b.scale",
        "layers.19.ffn.shared_experts.w3.scale",
    } <= names
    for key in (
        "head.weight",
        "norm.weight",
        "layers.21.attn_norm.weight",
        "layers.0.ffn.gate.bias_vl",
        "layers.0.engram.wkv.weight",
        "layers.8.attn.indexer.wk.weight",
        "layers.3.attn.compressor.wkv.weight",
        "layers.0.ffn.experts.2.w1.weight",
        "layers.20.attn.wkv.weight",
    ):
        assert key not in names
        with expect_error(ValueError, key):
            checkpoint.load(key)
    with expect_error(ValueError, "EngramLookup"):
        checkpoint.load("layers.1.engram.embed.weight")


def test_partial_shards(checkpoint, tmp_path, expect_error):
    dense = "layers.2.attn.wkv"
    expert = "layers.2.ffn.experts.1.w2"
    plain = "layers.20.attn.indexer.wk.weight"
    weights = {
        dense + ".weight": torch.tensor([[3.0]]).to(torch.float8_e4m3fn),
        expert + ".weight": torch.full((1, 16), 0x21, dtype=torch.int8),
        plain: torch.tensor([[7]], dtype=torch.bfloat16),
    }
    scales = {
        dense + ".scale": torch.tensor([[2.0]]).to(torch.float8_e8m0fnu),
        expert + ".scale": torch.tensor([[4.0]]).to(torch.float8_e8m0fnu),
    }
    save_file(weights, tmp_path / "weights.safetensors")
    save_file(scales, tmp_path / "scales.safetensors")
    index = dict.fromkeys(weights, "weights.safetensors") | dict.fromkeys(scales, "scales.safetensors")
    index["layers.2.ffn.experts.0.w1.weight"] = "missing.safetensors"
    index["layers.2.ffn.experts.0.w1.scale"] = "missing.safetensors"
    (tmp_path / CHECKPOINT_INDEX).write_text(json.dumps({"weight_map": index}))

    result = checkpoint.load(*weights)
    assert result.keys() == weights.keys()
    torch.testing.assert_close(result[plain], weights[plain])
    torch.testing.assert_close(result[dense + ".weight"], torch.tensor([[6.0]]))
    torch.testing.assert_close(result[expert + ".weight"], torch.tensor([[2.0, 4.0]] * 16).reshape(1, 32))
    with expect_error(FileNotFoundError, "missing.safetensors"):
        checkpoint.load("layers.2.ffn.experts.0.w1.weight")


def test_missing_index(checkpoint, expect_error):
    with expect_error(FileNotFoundError, CHECKPOINT_INDEX):
        checkpoint.load("embed.weight")


def test_missing_scale(checkpoint, tmp_path, expect_error):
    index = {"layers.0.attn.wo_a.weight": "weights.safetensors"}
    (tmp_path / CHECKPOINT_INDEX).write_text(json.dumps({"weight_map": index}))
    with expect_error(ValueError, "layers.0.attn.wo_a.scale"):
        checkpoint.load("layers.0.attn.wo_a.weight")


def test_flash_checkpoint():
    if not os.getenv("DSV41_HF"):
        pytest.skip("Set DSV41_HF to the Flash checkpoint directory")
    root = Path(os.environ["DSV41_HF"])
    checkpoint = PrefillCheckpoint(root)
    index = json.loads((root / CHECKPOINT_INDEX).read_text())["weight_map"]
    # Full blocks consume all text weights except the vision-language router bias.
    full = {
        name
        for name in index
        if name.startswith("layers.") and int(name.split(".")[1]) < 20 and not name.endswith(".bias_vl")
    }
    assert checkpoint.names <= index.keys()
    assert {name for name in checkpoint.names if not name.startswith("layers.20.")} == full | {"embed.weight"}
    dense = "layers.2.attn.indexer.wq_b.weight"
    expert = "layers.0.ffn.experts.383.w2.weight"
    head = "layers.20.attn.indexer.wk.weight"
    shapes = {dense: (4096, 1280), expert: (5120, 2304), head: (128, 512)}
    values = checkpoint.load(*shapes)
    assert {k: v.shape for k, v in values.items()} == shapes
    assert all(torch.isfinite(v).all() for v in values.values())
