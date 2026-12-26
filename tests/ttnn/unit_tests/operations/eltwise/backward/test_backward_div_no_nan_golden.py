# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def test_div_no_nan_bw_golden_accepts_scalar_keyword():
    input_tensor = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32, requires_grad=True)
    grad_tensor = torch.tensor([1.0, -1.0, 2.0, 0.5], dtype=torch.float32)
    golden = ttnn.get_golden_function(ttnn.div_no_nan_bw)

    expected = golden(grad_tensor, input_tensor, 2.0)
    actual = golden(grad_tensor, input_tensor, scalar=2.0)

    assert torch.equal(actual[0], expected[0])


def test_div_no_nan_bw_golden_accepts_public_keyword_names():
    input_tensor = torch.tensor([1.0, 2.0, 4.0, 8.0], dtype=torch.float32, requires_grad=True)
    grad_tensor = torch.tensor([1.0, -1.0, 2.0, 0.5], dtype=torch.float32)
    golden = ttnn.get_golden_function(ttnn.div_no_nan_bw)

    expected = golden(grad_tensor, input_tensor, 2.0)
    actual = golden(grad_tensor=grad_tensor, input_tensor=input_tensor, scalar=2.0)

    assert torch.equal(actual[0], expected[0])
