# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
import ttnn


@pytest.mark.parametrize(
    "shape, ends, expected",
    [
        ((4, 64), [3, 31], (4, 32)),
        ((32, 64), [4294967295, 63], (0, 64)),
        ((32, 64), [3, 4294967295], (4, 0)),
    ],
)
def test_untilize_with_unpadding_golden_uint32_max_end(shape, ends, expected):
    golden = ttnn.get_golden_function(ttnn.untilize_with_unpadding)
    x = torch.arange(shape[0] * shape[1], dtype=torch.float32).reshape(shape)
    assert list(golden(x, ends).shape) == list(expected)
