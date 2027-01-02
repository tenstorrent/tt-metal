# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn


@pytest.mark.parametrize(
    "op_name, loss_module",
    [
        ("l1_loss", torch.nn.L1Loss),
        ("mse_loss", torch.nn.MSELoss),
    ],
)
def test_loss_golden_accepts_public_keyword_names(op_name, loss_module):
    golden = ttnn.get_golden_function(getattr(ttnn, op_name))
    input_reference = torch.tensor([1.0, -2.0, 3.5])
    input_prediction = torch.tensor([4.0, 5.0, -2.0])

    output = golden(input_reference=input_reference, input_prediction=input_prediction, reduction="none")

    expected = loss_module(reduction="none")(input_reference, input_prediction)
    assert torch.equal(output, expected)


@pytest.mark.parametrize(
    "op_name, loss_module",
    [
        ("l1_loss", torch.nn.L1Loss),
        ("mse_loss", torch.nn.MSELoss),
    ],
)
def test_loss_golden_positional_control(op_name, loss_module):
    golden = ttnn.get_golden_function(getattr(ttnn, op_name))
    input_reference = torch.tensor([1.0, -2.0, 3.5])
    input_prediction = torch.tensor([4.0, 5.0, -2.0])

    output = golden(input_reference, input_prediction, reduction="none")

    expected = loss_module(reduction="none")(input_reference, input_prediction)
    assert torch.equal(output, expected)
