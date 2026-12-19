# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


@pytest.mark.parametrize("dtype", [torch.int32, torch.float32, torch.bfloat16])
def test_scalar_divided_by_tensor(device, dtype):
    denominator = torch.tensor([2, -4, 8, -16], dtype=dtype).repeat(32, 8)
    tt_denominator = ttnn.from_torch(denominator, layout=ttnn.TILE_LAYOUT, device=device)

    actual = ttnn.to_torch(3 / tt_denominator)

    torch.testing.assert_close(actual, 3 / denominator)


def test_large_float_divided_by_bfloat16_tensor(device):
    denominator = torch.full((32, 32), 2.0, dtype=torch.bfloat16)
    tt_denominator = ttnn.from_torch(denominator, layout=ttnn.TILE_LAYOUT, device=device)

    actual = ttnn.to_torch(3.4e38 / tt_denominator)

    torch.testing.assert_close(actual, torch.full_like(denominator, 1.7e38))
