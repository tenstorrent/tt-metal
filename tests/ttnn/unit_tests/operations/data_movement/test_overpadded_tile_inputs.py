# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""transpose(1, 2) and nlp_create_qkv_heads on interleaved TILE inputs padded past the next tile boundary.

Both size their output from the logical shape but count their work from the padded shape, so they
rebuild such an input on the default tile grid first.
"""

import pytest
import torch

import ttnn


def _tile(device, t, padded_shape):
    return ttnn.tilize_with_val_padding(ttnn.from_torch(t, dtype=ttnn.bfloat16, device=device), padded_shape, 7.0)


def _put(device, t):
    return ttnn.from_torch(t, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)


@pytest.mark.parametrize(
    "shape, padded_shape",
    [
        ([1, 2, 32, 32], [1, 2, 64, 32]),
        ([1, 2, 32, 32], [1, 2, 32, 64]),
        ([1, 2, 32, 32], [2, 2, 32, 32]),
        ([2, 32, 32], [2, 64, 64]),
    ],
    ids=["rows", "cols", "outer", "rank3"],
)
def test_transpose_hc_overpadded_input(device, shape, padded_shape):
    values = (torch.arange(torch.Size(shape).numel()) % 127).reshape(shape).to(torch.bfloat16)
    dims = (len(shape) - 3, len(shape) - 2)
    result = ttnn.transpose(_tile(device, values, padded_shape), *dims)
    assert torch.equal(ttnn.to_torch(result), values.transpose(*dims))


@pytest.mark.parametrize(
    "padded_shape", [[1, 1, 64, 192], [1, 1, 32, 224], [1, 1, 64, 224]], ids=["rows", "cols", "both"]
)
def test_nlp_create_qkv_heads_overpadded_fused_input(device, padded_shape):
    t = torch.cat([torch.full((1, 1, 32, 32), h + 1.0) for h in range(6)], dim=3).to(torch.bfloat16)
    outputs = ttnn.experimental.nlp_create_qkv_heads(
        _tile(device, t, padded_shape), num_heads=2, num_kv_heads=2, transpose_k_heads=False
    )
    for index, got in enumerate(outputs):
        ref = t[..., 64 * index : 64 * index + 64].reshape(1, 32, 2, 32).transpose(1, 2)
        assert torch.equal(ttnn.to_torch(got), ref)


@pytest.mark.parametrize("overpadded_input", ["q", "kv"])
def test_nlp_create_qkv_heads_overpadded_split_inputs(device, overpadded_input):
    q = torch.cat([torch.full((1, 1, 32, 32), h + 1.0) for h in range(2)], dim=3).to(torch.bfloat16)
    kv = torch.cat([torch.full((1, 1, 32, 32), h + 3.0) for h in range(4)], dim=3).to(torch.bfloat16)
    q_tensor = _tile(device, q, [1, 1, 64, 64]) if overpadded_input == "q" else _put(device, q)
    kv_tensor = _tile(device, kv, [1, 1, 64, 128]) if overpadded_input == "kv" else _put(device, kv)
    outputs = ttnn.experimental.nlp_create_qkv_heads(
        q_tensor, kv_tensor, num_heads=2, num_kv_heads=2, transpose_k_heads=False
    )
    refs = (q, kv[..., :64], kv[..., 64:])
    for got, section in zip(outputs, refs):
        assert torch.equal(ttnn.to_torch(got), section.reshape(1, 32, 2, 32).transpose(1, 2))
