# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import pytest

from tests.ttnn.unit_tests.operations.experimental import test_attn_res_block_mix as original
from tests.ttnn.unit_tests.operations.experimental.test_attn_res_block_mix import *  # noqa: F403


# The copy predates the original's row split (#67552), so these rows fail its L1 check.
@pytest.mark.xfail(raises=RuntimeError, reason="attn_res_block_mix copy lacks the row split of #67552")
@pytest.mark.parametrize("planes", [[7, 1], [11, 1]], ids=lambda p: "+".join(map(str, p)))
def test_attn_res_block_mix_long_rows(device, planes):
    original.test_attn_res_block_mix_long_rows(device, planes)
