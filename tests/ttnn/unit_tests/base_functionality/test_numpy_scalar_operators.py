# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import operator

import numpy as np
import pytest
import torch

import ttnn


@pytest.mark.parametrize("scalar", [np.float32(2.0), np.float64(2.0), np.int64(2)])
@pytest.mark.parametrize("op", [operator.eq, operator.ne, operator.lt, operator.le, operator.gt, operator.ge])
def test_numpy_scalar_on_the_left_compares_elementwise(device, scalar, op):
    torch_tensor = torch.tensor([[1.0, 2.0, 3.0, 4.0]])
    tensor = ttnn.from_torch(torch_tensor, dtype=ttnn.bfloat16, layout=ttnn.TILE_LAYOUT, device=device)

    output = op(scalar, tensor)

    assert isinstance(output, ttnn.Tensor)
    assert torch.equal(ttnn.to_torch(output).bool(), op(scalar.item(), torch_tensor))
