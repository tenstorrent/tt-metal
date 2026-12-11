# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""PCC of a head's output per pyramid level: one PCC over all levels is dominated by P3, which
holds most anchors, and would pass a wrong P6 or P7."""

from tt_py_test_utils_common.utils_for_testing import check_with_pcc


def check_pcc_per_level(torch_output, tt_output, input_shapes, num_anchors, pcc):
    """Splits the [1, anchors, C] head outputs by level (input_shapes, in the heads' level order)
    and returns per level (passed, message)."""
    counts = [height * width * num_anchors for height, width in input_shapes]
    assert (
        sum(counts) == torch_output.shape[1]
    ), f"{sum(counts)} anchors in the levels, {torch_output.shape[1]} in the output"
    return [
        check_with_pcc(expected, actual, pcc=pcc)
        for expected, actual in zip(torch_output.split(counts, dim=1), tt_output.split(counts, dim=1))
    ]
