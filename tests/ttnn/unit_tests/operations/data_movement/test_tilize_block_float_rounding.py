# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn


def _source_values(kind, shape):
    torch.manual_seed(0)
    if kind == "randn":
        return torch.randn(shape)
    if kind == "wide_range":
        # Values that share a 16-value block span many exponents.
        return torch.randn(shape) * torch.pow(2.0, torch.randint(-20, 21, shape).float())
    if kind == "ties":
        # Integers below 16: in a block whose largest value is in [8, 16) the bfloat4_b step is 2, so the odd
        # integers are exact ties.
        return torch.randint(-15, 16, shape).float()
    if kind == "round_up_to_max":
        # Every value rounds up to 2, past the largest magnitude, so it has to clamp. 1 + 127/128 is exact in bfloat16.
        return torch.full(shape, 1.9921875) * torch.where(torch.rand(shape) < 0.5, -1.0, 1.0)
    if kind == "max_rounds_to_next_power_of_two":
        # The largest value of each block is just below 1. The packer on its own rounds it up to 1, which doubles the
        # step of the whole block.
        x = torch.rand(shape) * 0.9
        x[..., 0::16] = 0.99609375
        return x * torch.where(torch.rand(shape) < 0.5, -1.0, 1.0)
    if kind == "zeros_and_small":
        x = torch.randn(shape)
        x[torch.rand(shape) < 0.3] = 0.0
        x[torch.rand(shape) < 0.2] *= 1e-12
        return x
    raise ValueError(kind)


def _host(x, dtype, layout=ttnn.TILE_LAYOUT):
    return ttnn.to_torch(ttnn.from_torch(x, dtype=dtype, layout=layout)).float()


@pytest.mark.parametrize("input_dtype", [ttnn.bfloat16, ttnn.float32])
@pytest.mark.parametrize(
    "kind", ["randn", "wide_range", "ties", "round_up_to_max", "max_rounds_to_next_power_of_two", "zeros_and_small"]
)
@pytest.mark.parametrize("shape", [(1, 1, 64, 128), (1, 2, 32, 32), (1, 1, 4096, 64)])
@pytest.mark.parametrize("use_multicore", [True, False])
def test_tilize_to_bfloat4_b_matches_from_torch(device, input_dtype, kind, shape, use_multicore):
    # Quantize to the input dtype on the host first, so device and host start from the same values.
    x = _host(_source_values(kind, shape), input_dtype, ttnn.ROW_MAJOR_LAYOUT)
    t = ttnn.from_torch(x, dtype=input_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    result = ttnn.tilize(t, dtype=ttnn.bfloat4_b, use_multicore=use_multicore)
    assert result.dtype == ttnn.bfloat4_b
    expected = _host(x, ttnn.bfloat4_b)
    actual = ttnn.to_torch(result).float()
    assert torch.equal(actual, expected), f"{int((actual != expected).sum())} of {actual.numel()} values differ"


@pytest.mark.parametrize("input_dtype", [ttnn.bfloat16, ttnn.float32])
def test_tilize_to_bfloat4_b_keeps_row_norm(device, input_dtype):
    # Truncation shrinks the norm of unit-RMS rows by about 13%; rounding to nearest keeps it within 1%.
    torch.manual_seed(0)
    x = _host(torch.randn(1, 1, 64, 128), input_dtype, ttnn.ROW_MAJOR_LAYOUT)
    t = ttnn.from_torch(x, dtype=input_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    actual = ttnn.to_torch(ttnn.tilize(t, dtype=ttnn.bfloat4_b)).float()
    ratio = actual.norm(dim=-1) / x.norm(dim=-1)
    assert (ratio.mean() - 1).abs() < 0.01, f"mean row norm ratio {ratio.mean():.4f}"


@pytest.mark.parametrize("output_dtype", [ttnn.bfloat16, ttnn.float32, ttnn.bfloat8_b])
@pytest.mark.parametrize("input_dtype", [ttnn.bfloat16, ttnn.float32])
def test_tilize_other_outputs_unchanged(device, input_dtype, output_dtype):
    # Only a bfloat4_b output takes the rounding path. bfloat16 and float32 outputs stay exact; bfloat8_b stays
    # within one step of the host packer (the packer rounds it, with ties away from zero).
    torch.manual_seed(0)
    x = _host(torch.randn(1, 1, 64, 128), input_dtype, ttnn.ROW_MAJOR_LAYOUT)
    t = ttnn.from_torch(x, dtype=input_dtype, layout=ttnn.ROW_MAJOR_LAYOUT, device=device)
    actual = ttnn.to_torch(ttnn.tilize(t, dtype=output_dtype)).float()
    expected = _host(x, output_dtype)
    if output_dtype == ttnn.bfloat8_b:
        step = x.reshape(-1, 16).abs().amax(dim=-1, keepdim=True) / 64
        assert ((actual - expected).reshape(-1, 16).abs() <= step).all()
    else:
        assert torch.equal(actual, expected)
