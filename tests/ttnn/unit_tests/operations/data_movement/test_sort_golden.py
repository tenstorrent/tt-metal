# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch

import ttnn


def test_sort_golden_scalar():
    value = torch.tensor(3.5)
    golden = ttnn.get_golden_function(ttnn.sort)
    values, indices = golden(value)
    torch.testing.assert_close(values, value)
    torch.testing.assert_close(indices, torch.zeros_like(indices))


def test_sort_golden_scalar_stable():
    value = torch.tensor(-2.0)
    golden = ttnn.get_golden_function(ttnn.sort)
    values, indices = golden(value, stable=True)
    torch.testing.assert_close(values, value)
    torch.testing.assert_close(indices, torch.zeros_like(indices))
