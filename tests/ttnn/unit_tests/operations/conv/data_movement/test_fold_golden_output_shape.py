# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn


def test_fold_golden_honours_output_shape():
    torch_input = torch.arange(1 * 3 * 8 * 8, dtype=torch.float32).reshape(1, 3, 8, 8)
    golden_function = ttnn.get_golden_function(ttnn.fold)

    full = golden_function(torch_input, 2, 2, use_transpose_as_fold=True)
    sliced = golden_function(torch_input, 2, 2, use_transpose_as_fold=True, output_shape=(1, 2, 3, 12))

    assert full.shape == (1, 4, 4, 12)
    assert sliced.shape == (1, 2, 3, 12)
    assert torch.equal(sliced, full[:, :2, :3, :])
