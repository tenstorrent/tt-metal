# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def _inputs():
    grad = torch.tensor([[1.0, 2.0], [3.0, 4.0]], dtype=torch.float32)
    predicate = torch.tensor([[1.0, 0.0], [0.0, 1.0]], dtype=torch.float32)
    true_value = torch.tensor([[10.0, 20.0], [30.0, 40.0]], dtype=torch.float32, requires_grad=True)
    false_value = torch.tensor([[-1.0, -2.0], [-3.0, -4.0]], dtype=torch.float32, requires_grad=True)
    return grad, predicate, true_value, false_value


def _assert_where_bw_gradients(grad, predicate, output):
    assert len(output) == 2
    assert torch.equal(output[0], torch.where(predicate != 0, grad, torch.zeros_like(grad)))
    assert torch.equal(output[1], torch.where(predicate != 0, torch.zeros_like(grad), grad))


def test_where_bw_golden_accepts_public_keyword_names():
    golden = ttnn.get_golden_function(ttnn.where_bw)
    grad, predicate, true_value, false_value = _inputs()
    output = golden(
        grad_tensor=grad,
        input_tensor_a=predicate,
        input_tensor_b=true_value,
        input_tensor_c=false_value,
    )
    _assert_where_bw_gradients(grad, predicate, output)


def test_where_bw_golden_positional_control():
    golden = ttnn.get_golden_function(ttnn.where_bw)
    grad, predicate, true_value, false_value = _inputs()
    output = golden(grad, predicate, true_value, false_value)
    _assert_where_bw_gradients(grad, predicate, output)
