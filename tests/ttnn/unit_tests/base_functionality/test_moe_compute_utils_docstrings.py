# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

import doctest

from ttnn._experimental import moe_compute_utils


def test_moe_compute_utils_docstring_examples():
    result = doctest.testmod(moe_compute_utils)
    assert result.attempted > 0
    assert result.failed == 0
