# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""Host checks for standalone attention references without a checkpoint or a serving adapter."""

import pytest
import torch

from models.demos.deepseek_v3_d_p.reference.attention_ops import (
    AttentionConfig,
    DeepseekV4Attention,
    DeepseekV4RotaryEmbedding,
)
from models.demos.deepseek_v3_d_p.tests.operator_shapes import FlashShape, ProShape
from models.demos.deepseek_v3_d_p.tests.pcc.v4_test_utils import v4_reference_config


@pytest.mark.parametrize("shape,rank,groups,heads", [(FlashShape, 1024, 8, 64), (ProShape, 1536, 16, 128)])
def test_attention_dimensions(shape, rank, groups, heads):
    cfg = v4_reference_config(shape)
    assert (cfg.q_lora_rank, cfg.o_groups, cfg.num_attention_heads) == (rank, groups, heads)
    assert cfg.index_topk == shape.INDEX_TOPK


@pytest.mark.parametrize("kind", ["sliding_attention", "compressed_sparse_attention", "heavily_compressed_attention"])
@torch.no_grad()
def test_attention_reference_without_model(kind):
    cfg = AttentionConfig(
        hidden_size=256,
        num_attention_heads=4,
        num_hidden_layers=1,
        layer_types=[kind],
        q_lora_rank=128,
        o_groups=2,
        index_topk=16,
        max_position_embeddings=2048,
    )
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(42)
        layer = DeepseekV4Attention(cfg, 0).eval()
        for param in layer.parameters():
            param.normal_(0, 0.01)
        x = torch.randn(1, 256, cfg.hidden_size)
        positions = torch.arange(256)[None]
        mask = torch.triu(torch.full((1, 1, 256, 256), -1e9), 1)
        rope = DeepseekV4RotaryEmbedding(cfg)
        embeddings = {key: rope(x, positions, layer_type=key) for key in ("main", "compress")}
        result = layer(x, embeddings, positions, mask)[0]
        assert result.shape == x.shape
        assert torch.isfinite(result).all()
