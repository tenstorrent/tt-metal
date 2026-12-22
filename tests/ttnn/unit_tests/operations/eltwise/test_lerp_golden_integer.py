# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn


def test_lerp_golden_supports_int32_tensor_weight():
    lerp_golden = ttnn.get_golden_function(ttnn.lerp)
    input_tensor = torch.tensor([1, -10, 7, 10], dtype=torch.int32)
    end_tensor = torch.tensor([5, 4, -1, -10], dtype=torch.int32)
    weight = torch.tensor([0, 1, 2, 3], dtype=torch.int32)

    output = lerp_golden(input_tensor, end_tensor, weight)

    expected = input_tensor + weight * (end_tensor - input_tensor)
    assert torch.equal(output, expected)


def test_lerp_golden_keeps_float_weights():
    lerp_golden = ttnn.get_golden_function(ttnn.lerp)
    input_tensor = torch.tensor([1.0, -10.0, 7.0, 10.0])
    end_tensor = torch.tensor([5.0, 4.0, -1.0, -10.0])
    weight = torch.tensor([0.0, 1.0, 0.25, 3.0])

    output = lerp_golden(input_tensor, end_tensor, weight)

    assert torch.equal(output, torch.lerp(input_tensor, end_tensor, weight))
