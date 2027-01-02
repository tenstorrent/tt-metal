# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def _inputs(seed=1):
    torch.manual_seed(seed)
    grad = torch.rand(2, 2, dtype=torch.float32)
    input_tensor = torch.rand(2, 2, dtype=torch.float32, requires_grad=True)
    tensor1 = torch.rand(2, 2, dtype=torch.float32, requires_grad=True)
    tensor2 = (torch.rand(2, 2, dtype=torch.float32) + 1.0).requires_grad_(True)
    return grad, input_tensor, tensor1, tensor2


def test_addcmul_bw_golden_optional_outputs():
    grad, input_tensor, tensor1, tensor2 = _inputs()
    golden = ttnn.get_golden_function(ttnn.addcmul_bw)
    full = golden(grad, input_tensor, tensor1, tensor2, 0.5)
    assert len(full) == 3 and all(output is not None for output in full)
    grad, input_tensor, tensor1, tensor2 = _inputs()
    output = golden(grad, input_tensor, tensor1, tensor2, 0.5, are_required_outputs=[True, False, True])
    assert len(output) == 3
    assert output[0] is not None and output[1] is None and output[2] is not None


def test_addcdiv_bw_golden_optional_outputs():
    grad, input_tensor, tensor1, tensor2 = _inputs()
    golden = ttnn.get_golden_function(ttnn.addcdiv_bw)
    full = golden(grad, input_tensor, tensor1, tensor2, 0.5)
    assert len(full) == 3 and all(output is not None for output in full)
    grad, input_tensor, tensor1, tensor2 = _inputs()
    output = golden(grad, input_tensor, tensor1, tensor2, 0.5, are_required_outputs=[False, True, False])
    assert len(output) == 3
    assert output[0] is None and output[1] is not None and output[2] is None


def test_lerp_bw_golden_optional_outputs():
    golden = ttnn.get_golden_function(ttnn.lerp_bw)
    grad, input_tensor, end_tensor, weight = _inputs()
    output = golden(grad, input_tensor, end_tensor, weight, are_required_outputs=[True, False, True])
    assert len(output) == 3
    assert output[0] is not None and output[1] is None and output[2] is not None
    grad, input_tensor, end_tensor, _ = _inputs()
    output = golden(grad, input_tensor, end_tensor, 0.25, are_required_outputs=[False, True])
    assert len(output) == 2
    assert output[0] is None and output[1] is not None


def test_where_bw_golden_optional_outputs():
    torch.manual_seed(2)
    grad = torch.rand(2, 2, dtype=torch.float32)
    condition = torch.tensor([[0.0, 1.0], [1.0, 0.0]], dtype=torch.float32)
    true_value = torch.rand(2, 2, dtype=torch.float32, requires_grad=True)
    false_value = (torch.rand(2, 2, dtype=torch.float32) + 1.0).requires_grad_(True)
    golden = ttnn.get_golden_function(ttnn.where_bw)
    output = golden(grad, condition, true_value, false_value, are_required_outputs=[True, False])
    assert len(output) == 2
    assert output[0] is not None and output[1] is None
