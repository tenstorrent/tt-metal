# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Exact CPU checks for V4.1 checkpoint and activation codecs."""

import math
import os
from pathlib import Path

import pytest
import torch

from models.demos.deepseek_v3_d_p.tt.deepseek_v41 import codecs as codecs
from models.demos.deepseek_v3_d_p.tt.deepseek_v41.weights import load_checkpoint_tensors


def test_dense_partial_blocks_and_e8m0_limits():
    weight = torch.ones(33, 35).to(torch.float8_e4m3fn)
    scale = torch.tensor([[0, 126], [128, 254]], dtype=torch.uint8).view(torch.float8_e8m0fnu)
    result = codecs.dequant_fp8(weight, scale)
    assert result.shape == weight.shape
    assert result[31:, 31:33].tolist() == [[2.0**-127, 0.5], [2, 2.0**127]]


def test_expert_nibbles_and_row_scales():
    packed = torch.tensor([0x10, 0x32, 0x54, 0x76, 0x98, 0xBA, 0xDC, 0xFE], dtype=torch.uint8)
    scales = torch.tensor([[1, 2], [4, 0.5]]).to(torch.float8_e8m0fnu)
    result = codecs.dequant_fp4(packed.view(torch.int8).repeat(2, 4), scales)
    grid = torch.tensor([0, 0.5, 1, 1.5, 2, 3, 4, 6])
    block = torch.cat((grid, -grid)).repeat(2)
    expected = torch.stack((torch.cat((block, 2 * block)), torch.cat((4 * block, block / 2))))
    assert torch.equal(result, expected)
    assert result[0, 8].signbit()


def test_fp8_rounding_and_scale_transition():
    x = torch.zeros(2, 64)
    x[0, :5] = torch.tensor([448, -432, 1.0625, 1.1875, 2**-9])
    x[0, 32:34] = torch.tensor([448.00003, 2**-9])
    x[1, 0] = 2**-31
    result = codecs.fp8_round_trip(x)
    assert result[0, :5].tolist() == [448, -448, 1, 1.25, 2**-9]
    assert result[0, 32:34].tolist() == [448, 0]
    assert torch.equal(result[1], x[1])


def test_index_fp4_ties_and_adjacent_groups():
    x = torch.zeros(2, 32, dtype=torch.bfloat16)
    x[0, :8] = torch.tensor([0.25, -0.75, 1.25, -1.75, 2.5, -3.5, 5, -6])
    x[1, :2] = torch.tensor([6.25, 0.5])
    result = codecs.index_fp4_round_trip(x.reshape(1, 1, 64))
    assert result.shape == (1, 1, 64) and result.dtype == torch.float32
    assert result[0, 0, :8].tolist() == [0, -1, 1, -2, 2, -4, 4, -6]
    assert result[0, 0, 32:34].tolist() == [6, 0]


def test_compressed_kv_scale_floor_rounding_and_saturation():
    x = torch.zeros(3, 16)
    x[:, 0] = torch.tensor([2**-10, 7.6, -3000])
    result = codecs.kv_fp4_round_trip(x.flatten())
    assert result[::16].tolist() == [2**-10, 7.5, -2688]


def test_reject_misaligned_groups(expect_error):
    with expect_error(ValueError, "divisible"):
        codecs.index_fp4_round_trip(torch.ones(2, 16))
    with expect_error(ValueError, "scale"):
        codecs.dequant_fp4(torch.zeros(2, 16, dtype=torch.int8), torch.ones(1, 1).to(torch.float8_e8m0fnu))


@pytest.mark.parametrize("prefix", ["layers.2.attn.wq_a", "layers.2.ffn.experts.0.w1"])
def test_checkpoint_blocks(prefix):
    if not os.getenv("DSV41_HF"):
        pytest.skip("Set DSV41_HF to the V4.1 checkpoint")
    names = [f"{prefix}.weight", f"{prefix}.scale"]
    tensors = load_checkpoint_tensors(Path(os.environ["DSV41_HF"]), names)
    weight, scale = (tensors[name] for name in names)
    expert = ".experts." in prefix
    decode = codecs.dequant_fp4 if expert else codecs.dequant_fp8
    result = decode(weight[:64, : 32 if expert else 64], scale[: 64 if expert else 2, :2])
    # Scalar oracle reads the exponent byte directly, independently of Torch's E8M0 cast.
    exponents = scale.view(torch.uint8)
    for row in (0, 31, 32, 63):
        for col in range(64):
            if expert:
                code = (int(weight[row, col // 2]) >> (4 * (col % 2))) & 15
                value = (0, 0.5, 1, 1.5, 2, 3, 4, 6)[code & 7] * (-1 if code & 8 else 1)
            else:
                value = float(weight[row, col])
            exponent = int(exponents[row if expert else row // 32, col // 32]) - 127
            assert result[row, col].item() == math.ldexp(value, exponent)
