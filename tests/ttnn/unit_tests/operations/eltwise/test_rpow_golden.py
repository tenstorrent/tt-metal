# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def test_rpow_golden_accepts_exponent_keyword():
    input_tensor = torch.tensor([1.0, 2.0, 4.0, 0.5], dtype=torch.float32)
    golden = ttnn.get_golden_function(ttnn.rpow)
    output = golden(input_tensor, exponent=2.0)
    assert torch.equal(output, torch.pow(2.0, input_tensor))


def test_rpow_golden_accepts_exponent_positionally():
    input_tensor = torch.tensor([1.0, 2.0, 4.0, 0.5], dtype=torch.float32)
    golden = ttnn.get_golden_function(ttnn.rpow)
    output = golden(input_tensor, 2.0)
    assert torch.equal(golden(input_tensor, dim=2.0), output)
    assert torch.equal(output, torch.pow(2.0, input_tensor))
