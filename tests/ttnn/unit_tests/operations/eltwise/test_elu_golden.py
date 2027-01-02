# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def test_elu_golden_accepts_input_tensor_keyword():
    input_tensor = torch.tensor([-2.0, -1.0, 0.0, 1.0], dtype=torch.float32)
    golden = ttnn.get_golden_function(ttnn.elu)
    output = golden(input_tensor=input_tensor, alpha=0.5)
    assert torch.equal(output, torch.nn.functional.elu(input_tensor, alpha=0.5))


def test_elu_golden_accepts_positional_input_tensor():
    input_tensor = torch.tensor([-2.0, -1.0, 0.0, 1.0], dtype=torch.float32)
    golden = ttnn.get_golden_function(ttnn.elu)
    output = golden(input_tensor, alpha=0.5)
    assert torch.equal(output, torch.nn.functional.elu(input_tensor, alpha=0.5))
