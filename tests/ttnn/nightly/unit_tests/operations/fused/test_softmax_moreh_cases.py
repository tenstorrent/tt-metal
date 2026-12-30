# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

# moreh_softmax's forward test cases, run on ttnn.softmax, which replaces it.

import pytest
import torch

import ttnn
from tt_py_test_utils_common.utility_functions import comp_allclose_and_pcc

pytestmark = pytest.mark.use_module_device

# (shape, dim): the cases of test_moreh_softmax.py's test_softmax_for_dim_hw, test_softmax_large_algorithm_for_dim_hw,
# test_softmax_not_multiple_of_32_for_dim_hw and test_softmax_for_dim_nc.
MOREH_SOFTMAX_CASES = [
    ([32, 32], 1),
    ([3, 32, 32 * 5], 2),
    ([5, 6, 32, 32], 3),
    ([10, 20, 32 * 3, 32 * 5], 3),
    ([32, 32], 0),
    ([3, 32 * 5, 32], 1),
    ([5, 6, 32, 32], 2),
    ([10, 20, 32 * 3, 32 * 5], 2),
    ([2, 3, 32 * 4, 32 * 5], 3),
    ([2, 3, 32 * 4, 32 * 5], 2),
    ([1, 1, 10, 15], 3),
    ([1, 1, 10, 32 * 2 + 10], 3),
    ([1, 1, 15, 10], 2),
    ([1, 1, 32 * 2 + 10, 32], 2),
    ([1, 15, 32, 32], 1),
    ([1, 15, 32 * 7, 32 * 5], 1),
    ([109, 15, 32, 32], 1),
    ([15, 1, 32, 32], 0),
    ([15, 1, 32 * 7, 32 * 5], 0),
    ([15, 109, 32 * 2, 32 * 2], 0),
]


@pytest.mark.parametrize("shape, dim", MOREH_SOFTMAX_CASES, ids=[f"{s}-dim{d}" for s, d in MOREH_SOFTMAX_CASES])
@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.bfloat8_b], ids=["bfloat16", "bfloat8_b"])
def test_softmax_moreh_cases(shape, dim, dtype, device):
    torch.manual_seed(0)
    # The moreh tests' input: small integers offset by 100, so an unstable exp(x) would overflow.
    torch_input = torch.randint(low=0, high=4, size=shape).to(torch.bfloat16) + 100
    tt_input = ttnn.from_torch(torch_input, dtype=dtype, layout=ttnn.TILE_LAYOUT, device=device)
    # The reference takes the values the input holds, after its rounding to dtype.
    expected = torch.softmax(ttnn.to_torch(tt_input).float(), dim)
    actual = ttnn.to_torch(ttnn.softmax(tt_input, dim)).float()
    # Same tolerances as the moreh test.
    passing, output_pcc = comp_allclose_and_pcc(expected, actual, rtol=0.05, atol=0.05)
    assert passing, output_pcc
