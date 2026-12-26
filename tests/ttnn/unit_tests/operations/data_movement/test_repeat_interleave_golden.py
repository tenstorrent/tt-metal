# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def test_repeat_interleave_golden_accepts_binding_arguments():
    golden = ttnn.get_golden_function(ttnn.repeat_interleave)
    x = torch.tensor([[1, 2], [3, 4]], dtype=torch.int64)
    expected = torch.tensor([[1, 2], [1, 2], [3, 4], [3, 4]], dtype=torch.int64)

    assert torch.equal(golden(x, 2, 0), expected)
    assert torch.equal(golden(x, repeats=2, dim=0), expected)
    assert torch.equal(golden(input_tensor=x, repeats=2, dim=0), expected)
