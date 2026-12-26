# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import torch

from tests.sweep_framework.sweep_utils.utils import gen_rand_exclude_range


def test_gen_rand_exclude_range_redraws_excluded_values_independently():
    torch.manual_seed(0)
    low, high = -100.0, 100.0
    lower, upper = -90.0, 90.0

    result = gen_rand_exclude_range((256,), excluderange=(lower, upper), low=low, high=high)

    assert torch.all((result >= low) & (result <= high))
    assert not torch.any((result > lower) & (result < upper))
    assert torch.unique(result).numel() > 100
