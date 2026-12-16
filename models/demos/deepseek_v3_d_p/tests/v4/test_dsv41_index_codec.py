# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

import os
import struct
from pathlib import Path

import pytest
import torch
from safetensors import safe_open

import ttnn
from models.demos.deepseek_v3_d_p.tt.v4.dsv41_index_codec import pack_index_rows, unpack_index_rows


def test_index_rows(expect_error) -> None:
    values = torch.zeros(4, 128, dtype=torch.uint8)
    # Shared step 1/64. Half steps round to even in both directions.
    values[1, :4] = torch.tensor([0x38, 0x04, 0x8C, 0x01])
    values[1, 16] = 0x01
    values[3].fill_(255)
    scales = torch.tensor([[0.5], [1.0], [2.0], [float("nan")]])
    rows = pack_index_rows(values, scales, valid_rows=3)
    assert bytes(rows[1].tolist()) == bytes(values[1].tolist()) + struct.pack("<f", 1.0) + bytes(60)
    assert rows[2, 131] == 64 and not rows[3].any()
    expected = torch.zeros(3, 128)
    expected[0, 0] = 1
    expected[0, 2] = -(2**-5)
    expected[0, 16] = 2**-9
    assert torch.equal(unpack_index_rows(rows, start=1, end=4), expected)
    rows[1] = rows[3]
    assert not unpack_index_rows(rows, start=1, end=2).any()
    assert unpack_index_rows(rows, start=2, end=2).shape == (0, 128)
    with expect_error(ValueError, "range"):
        unpack_index_rows(rows, start=-1, end=2)
    with expect_error(ValueError, "valid_rows"):
        pack_index_rows(values, scales, valid_rows=5)


def _raw(tensor: ttnn.Tensor) -> torch.Tensor:
    host = tensor.cpu()
    return torch.from_dlpack(host.host_buffer().get_shard(ttnn.MeshCoordinate(0, 0))).view(torch.uint8).clone()


def test_stock_index_rows(device) -> None:
    if not os.getenv("DSV41_GOLDEN_CHUNK"):
        pytest.skip("Set DSV41_GOLDEN_CHUNK for real index keys")
    keys = []
    for layer in (2, 20):
        with safe_open(
            Path(os.environ["DSV41_GOLDEN_CHUNK"]) / f"layer_{layer:02}.safetensors", framework="pt"
        ) as taps:
            keys.append(taps.get_slice("compressed")[:32, 512:].bfloat16())
    x = torch.cat(keys)
    cast = ttnn.experimental.deepseek_prefill.per_token_cast_to_fp8
    values, scales = cast(ttnn.from_torch(x, layout=ttnn.TILE_LAYOUT, device=device), round_scale_to_power_of_two=False)
    raw = _raw(values).reshape(64, 128)
    scale = _raw(scales).reshape(64, 4)
    expected_scale = x.float().abs().amax(1, keepdim=True) * (1 / 448)
    assert torch.equal(scale, expected_scale.view(torch.uint8))
    rows = pack_index_rows(raw, scale.view(torch.float32), valid_rows=63)
    assert torch.equal(rows[:63, :132], torch.cat([raw, scale], dim=1)[:63])
    assert not rows[:, 132:].any() and not rows[63].any()

    decoded = raw[16:63].view(torch.float8_e4m3fn).float() * expected_scale[16:63]
    expected = ttnn.to_torch(ttnn.from_torch(decoded, dtype=ttnn.bfloat8_b, layout=ttnn.TILE_LAYOUT))
    assert torch.equal(unpack_index_rows(rows, start=16, end=63), expected)
