# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os
from pathlib import Path

import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tests.measure.accuracy import assert_equal
from models.demos.deepseek_v3_d_p.tt.tt_parallel_embedding import TtParallelEmbedding
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_checkpoint import PrefillCheckpoint
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_embedding import TtV41Embedding


def _check(op: TtV41Embedding, ids: torch.Tensor, expected: torch.Tensor, pre: torch.Tensor) -> None:
    tokens = ttnn.from_torch(
        ids[None, None], device=op.embedding.mesh_device, dtype=ttnn.uint32, layout=ttnn.ROW_MAJOR_LAYOUT
    )
    streams, pending = op(tokens)
    assert_equal(expected[None, None], ttnn.to_torch(streams), name="streams")
    assert_equal(pre[None, None], ttnn.to_torch(pending), name="pending pre")


def test_embedding(device, expect_error) -> None:
    weight = torch.arange(128).reshape(4, 32).bfloat16()
    embedding = TtParallelEmbedding(device, *weight.shape, torch_weight=weight)
    with expect_error(ValueError, "tile-aligned"):
        TtV41Embedding(embedding, 31)
    op = TtV41Embedding(embedding, 32)
    with expect_error(ValueError, "local_tokens"):
        op(ttnn.from_torch(torch.zeros(1, 1, 64, dtype=torch.int32), device=device, dtype=ttnn.uint32))
    ids = torch.tensor([3, 0, 0, 1] * 8)
    for tokens in (ids, ids.flip(0), ids):
        rows = weight[tokens].float()
        _check(op, tokens, torch.cat([rows] * 4, dim=-1), torch.tensor([[1.0, 0.0, 0.0, 0.0]] * 32))


def test_embedding_frozen(device) -> None:
    chunk = Path(os.environ["DSV41_GOLDEN_CHUNK"])
    with safe_open(chunk / "model.safetensors", framework="pt") as taps:
        ids = taps.get_slice("tokens")[:32]
    with safe_open(chunk / "layer_00.safetensors", framework="pt") as taps:
        layer_input = taps.get_slice("in")[:32]
    weight = PrefillCheckpoint(Path(os.environ["DSV41_HF"])).load("embed.weight")["embed.weight"]
    embedding = TtParallelEmbedding(device, *weight.shape, torch_weight=weight)
    _check(TtV41Embedding(embedding, len(ids)), ids, layer_input[:, :-4], layer_input[:, -4:])
