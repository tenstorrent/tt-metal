# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import torch

from tests.sweep_framework.sweep_utils.utils import gen_with_zeroes


def test_gen_with_zeroes_probability():
    torch.manual_seed(0)
    all_zero = gen_with_zeroes((4, 8), probabilityzeroes=1.0, low=1, high=2)
    assert torch.all(all_zero == 0)
    no_zero = gen_with_zeroes((4, 8), probabilityzeroes=0.0, low=1, high=2)
    assert torch.all(no_zero != 0)
    half = gen_with_zeroes((1000,), probabilityzeroes=0.5, low=1, high=2)
    assert int((half == 0).sum()) == 500
    nine_tenths = gen_with_zeroes((10,), probabilityzeroes=0.9, low=1, high=2)
    assert int(torch.count_nonzero(nine_tenths)) == 1
