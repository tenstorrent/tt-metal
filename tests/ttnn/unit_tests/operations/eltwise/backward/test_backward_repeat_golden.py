# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def _repeat_bw_golden_inputs():
    input_tensor = torch.tensor([[[[1.0, 2.0, 3.0, 4.0]]]], dtype=torch.float32, requires_grad=True)
    grad_tensor = torch.ones((1, 1, 1, 8), dtype=torch.float32)
    return input_tensor, grad_tensor


def test_repeat_bw_golden_positional():
    input_tensor, grad_tensor = _repeat_bw_golden_inputs()
    golden = ttnn.get_golden_function(ttnn.repeat_bw)
    output = golden(grad_tensor, input_tensor, (1, 1, 1, 2))
    result = output[0] if isinstance(output, (list, tuple)) else output
    expected = torch.tensor([[[[2.0, 2.0, 2.0, 2.0]]]], dtype=torch.float32)
    assert torch.equal(result, expected)


def test_repeat_bw_golden_accepts_shape_keyword():
    input_tensor, grad_tensor = _repeat_bw_golden_inputs()
    golden = ttnn.get_golden_function(ttnn.repeat_bw)
    output = golden(grad_tensor, input_tensor, shape=(1, 1, 1, 2))
    result = output[0] if isinstance(output, (list, tuple)) else output
    expected = torch.tensor([[[[2.0, 2.0, 2.0, 2.0]]]], dtype=torch.float32)
    assert torch.equal(result, expected)
