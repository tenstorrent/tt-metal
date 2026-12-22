# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch
import ttnn


def test_pad_golden_accepts_output_padded_shape_keyword():
    golden = ttnn.get_golden_function(ttnn.pad)
    x = torch.arange(4, dtype=torch.float32).reshape(2, 2)
    expected = torch.tensor([[9.0, 9.0, 9.0, 9.0], [9.0, 0.0, 1.0, 9.0], [9.0, 2.0, 3.0, 9.0], [9.0, 9.0, 9.0, 9.0]])

    assert torch.equal(golden(x, [(1, 1), (1, 1)], 9.0), expected)
    assert torch.equal(golden(x, output_padded_shape=(4, 4), input_tensor_start=(1, 1), value=9.0), expected)

    args, kwargs = ttnn.pad.preprocess_golden_function_inputs(
        (ttnn.from_torch(x),), {"output_padded_shape": (4, 4), "input_tensor_start": (1, 1), "value": 9.0}
    )
    assert torch.equal(golden(*args, **kwargs), expected)
