# SPDX-FileCopyrightText: Â© 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn


def test_indexed_fill_golden_unsigned_dtypes():
    golden = ttnn.get_golden_function(ttnn.indexed_fill)
    batch_id = torch.tensor([2, 0], dtype=torch.int64)
    for dtype in (torch.uint16, torch.uint32):
        input_a = torch.arange(12, dtype=torch.int64).reshape(3, 1, 2, 2).to(dtype)
        input_b = (torch.arange(8, dtype=torch.int64) + 100).reshape(2, 1, 2, 2).to(dtype)
        output = golden(batch_id, input_a, input_b, dim=0)
        expected = input_a.clone()
        expected[2] = input_b[0]
        expected[0] = input_b[1]
        assert output.dtype == dtype
        assert torch.equal(output, expected)
