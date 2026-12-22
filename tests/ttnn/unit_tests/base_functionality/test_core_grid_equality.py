# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

import ttnn


def test_core_grid_compares_by_value():
    assert ttnn.CoreGrid(x=8, y=1) == ttnn.CoreGrid(x=8, y=1)
    assert not ttnn.CoreGrid(x=8, y=1) != ttnn.CoreGrid(x=8, y=1)
    assert ttnn.CoreGrid(x=8, y=1) != ttnn.CoreGrid(x=1, y=8)
    assert ttnn.CoreGrid(x=8, y=1) != None
    assert len({ttnn.CoreGrid(x=8, y=1), ttnn.CoreGrid(x=8, y=1)}) == 1
