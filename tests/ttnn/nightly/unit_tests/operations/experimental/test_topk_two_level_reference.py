# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""Host-only checks of the exact top-k check (no device)."""

import pytest
import torch

from tests.ttnn.nightly.unit_tests.operations.experimental.topk_two_level_reference import (
    assert_topk_exact,
)


def test_oracle_accepts_ties_neginf_and_short_rows():
    """Any order of tied keys, a sentinel per slot past the keys above -inf, and rows shorter than k."""
    row = torch.tensor([1.0, 3.0, 3.0, float("-inf"), 2.0, 3.0], dtype=torch.bfloat16)
    assert_topk_exact(row, [5, 1, 2, 4, 0, 0xFFFFFFFF], 6, k=6)
    assert_topk_exact(row, [2, 1, 4, 0, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF, 0xFFFFFFFF], 5, k=8)


@pytest.mark.parametrize(
    "indices,message",
    [
        ([5, 1, 4, 2], "values differ"),  # a smaller key in place of a tied top key
        ([5, 1, 1, 4], "duplicate indices"),
        ([5, 1, 2, 6], "outside"),
        ([5, 1, 2, 4, 0, 3], "sentinels"),  # the -inf key where its sentinel belongs
    ],
)
def test_oracle_rejects_a_wrong_answer(expect_error, indices, message):
    row = torch.tensor([1.0, 3.0, 3.0, float("-inf"), 2.0, 3.0], dtype=torch.bfloat16)
    with expect_error(AssertionError, message):
        assert_topk_exact(row, indices, 6, k=len(indices))
