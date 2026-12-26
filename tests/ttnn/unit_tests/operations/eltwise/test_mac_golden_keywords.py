# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def test_mac_golden_positional_control():
    golden = ttnn.get_golden_function(ttnn.mac)
    a = torch.tensor([1.0, -2.0, 3.0])
    b = torch.tensor([4.0, 5.0, -2.0])
    c = torch.tensor([2.0, -1.0, 0.5])

    assert torch.equal(golden(a, b, c), torch.add(torch.mul(a, b), c))


def test_mac_golden_accepts_scalar_overload_keywords():
    golden = ttnn.get_golden_function(ttnn.mac)
    a = torch.tensor([1.0, -2.0, 3.0])
    b = torch.tensor([4.0, 5.0, -2.0])
    c = torch.tensor([2.0, -1.0, 0.5])

    assert torch.equal(golden(input_tensor_a=a, input_tensor_b=b, value=2.0), golden(a, b, 2.0))
    assert torch.equal(golden(input_tensor_a=a, value=2.0, input_tensor_c=c), golden(a, 2.0, c))
    assert torch.equal(golden(input_tensor_a=a, value1=2.0, value2=3.0), golden(a, 2.0, 3.0))
    assert torch.equal(golden(a, 2.0, value2=3.0), golden(a, 2.0, 3.0))
