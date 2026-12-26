# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

ttnn = pytest.importorskip("ttnn")
CASES = [
    ("atanh_bw", 0.5, {}),
    ("asin_bw", 0.5, {}),
    ("asinh_bw", 0.5, {}),
    ("sin_bw", 0.5, {}),
    ("sinh_bw", 0.5, {}),
    ("log10_bw", 2.0, {}),
    ("log1p_bw", 0.5, {}),
    ("erfc_bw", 0.5, {}),
    ("ceil_bw", 0.5, {}),
    ("softsign_bw", 0.5, {}),
    ("hardshrink_bw", 0.2, {"lambd": 0.5}),
    ("softshrink_bw", 0.2, {"lambd": 0.5}),
    ("leaky_relu_bw", 0.5, {"negative_slope": 0.01}),
    ("elu_bw", 0.5, {"alpha": 1.0}),
    ("celu_bw", 0.5, {"alpha": 1.0}),
    ("logiteps_bw", 0.5, {"eps": 0.1}),
    ("cosh_bw", 0.5, {}),
    ("sign_bw", 0.5, {}),
    ("log2_bw", 2.0, {}),
]


@pytest.mark.parametrize("op_name,value,kwargs", CASES)
def test_unary_backward_golden_accepts_public_keywords(op_name, value, kwargs):
    grad = torch.tensor([[1.0, 2.0, -1.5], [0.5, -0.25, 3.0]], dtype=torch.float32)
    input_tensor = torch.full((2, 3), float(value), dtype=torch.float32)
    golden = ttnn.get_golden_function(getattr(ttnn, op_name))
    expected = golden(grad, input_tensor, **kwargs)
    result = golden(grad_tensor=grad, input_tensor=input_tensor, **kwargs)
    assert torch.equal(result[0], expected[0])


@pytest.mark.parametrize("op_name", ["clamp_bw", "clip_bw"])
def test_clamp_golden_accepts_public_bounds(op_name):
    grad = torch.tensor([1.0, 2.0, 3.0])
    input_tensor = torch.tensor([-1.0, 0.5, 2.0])
    golden = ttnn.get_golden_function(getattr(ttnn, op_name))
    (result,) = golden(grad_tensor=grad, input_tensor=input_tensor, min=0.0, max=1.0)
    torch.testing.assert_close(result, torch.tensor([0.0, 2.0, 0.0]))
