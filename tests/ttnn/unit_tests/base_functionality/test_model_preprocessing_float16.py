# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn
from ttnn.model_preprocessing import preprocess_model_parameters


class Scale(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.tensor([1.0, -2.0, 0.5, 4.0]))


def test_preprocess_float16_parameters():
    model = Scale().half()

    parameters = preprocess_model_parameters(initialize_model=lambda: model)

    assert parameters.weight.dtype == ttnn.bfloat16
    assert torch.equal(ttnn.to_torch(parameters.weight).float(), model.weight.float())
