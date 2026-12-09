# SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn
import tt_lib.fallback_ops as fallback_ops
from models.common.utility_functions import (
    comp_allclose_and_pcc,
    comp_pcc,
)
from loguru import logger
import pytest


@pytest.mark.parametrize(
    "input_shape, output_shape, on_device",
    (
        (torch.Size([1, 3, 6, 4]), torch.Size([3, 1, 3, 8]), True),
        (torch.Size([1, 3, 6, 4]), torch.Size([3, 1, 3, 8]), False),
        (torch.Size([1, 2, 64, 32]), torch.Size([2, 4, 128, 4]), True),
        (torch.Size([1, 2, 64, 32]), torch.Size([2, 4, 128, 4]), False),
    ),
)
def test_reshape_fallback(input_shape, output_shape, on_device, device):
    torch.manual_seed(1234)

    x = torch.randn(input_shape).bfloat16().float()
    pt_out = torch.reshape(x, output_shape)

    # Test on host RM
    t0 = ttnn.from_torch(x, dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT)
    if on_device:
        t0 = t0.to(device)

    t1 = fallback_ops.reshape(t0, *output_shape)

    output = t1.cpu().to(ttnn.ROW_MAJOR_LAYOUT).to_torch()
    comp_pass, _ = comp_pcc(pt_out, output, 0.9999)
    _, comp_out = comp_allclose_and_pcc(pt_out, output)
    logger.debug(comp_out)
    assert comp_pass


def test_reshape_fallback_uint16_keeps_values_above_int16_max():
    values = torch.tensor([0, 1, 32767, 40000, 65535], dtype=torch.uint16)
    tensor = ttnn.from_torch(values, dtype=ttnn.uint16)
    result = fallback_ops.reshape(tensor, 1, 1, 1, 5, output_on_device=False, output_layout=ttnn.ROW_MAJOR_LAYOUT)

    assert result.dtype == ttnn.uint16
    torch.testing.assert_close(ttnn.to_torch(result).reshape(-1), values, rtol=0, atol=0)
