# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

import ttnn


@pytest.mark.parametrize("weight,bias", [(2.0, None), (None, 0.5), (2.0, 0.5)])
def test_rms_norm_golden_rank_0_affine(weight, bias):
    x = torch.tensor(0.001)
    torch_weight = None if weight is None else torch.tensor(weight)
    torch_bias = None if bias is None else torch.tensor(bias)
    golden = ttnn.get_golden_function(ttnn.rms_norm)

    output = golden(x, weight=torch_weight, bias=torch_bias, epsilon=1e-5)

    expected = x.float() * torch.rsqrt(x.float().pow(2) + 1e-5)
    if torch_weight is not None:
        expected = expected * torch_weight
    if torch_bias is not None:
        expected = expected + torch_bias
    torch.testing.assert_close(output, expected, rtol=0, atol=0)
