# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""compute_kernel_lib::reduce on Quasar with a post-reduce operation on each result tile.

The helper calls the post-reduce operation on every result tile in DEST before it packs it: once per tile-row for
REDUCE_ROW, once per tile-column of each DEST chunk for REDUCE_COL. The operation's SFPU init runs between the reduces
of one call, so every result tile, and not only the first, must match. A unit here has 5 result tiles for REDUCE_ROW
and 6 for REDUCE_COL, which spans two DEST chunks; REDUCE_SCALAR has one and is the control.
"""

import pytest

import ttnn

import tests.ttnn.unit_tests.kernel_lib.reduce.quasar_reduce_lib as lib


@pytest.fixture(autouse=True)
def require_quasar(device):
    if "quasar" not in ttnn.get_arch_name():
        pytest.skip("Quasar only")


@pytest.mark.parametrize("dtype", [ttnn.bfloat16, ttnn.float32], ids=["bf16", "fp32"])
@pytest.mark.parametrize("post", [("mul", 0.5), "recip"], ids=["mul", "recip"])
@pytest.mark.parametrize("policy", ["WaitAndPopPerTile", "BulkWaitBulkPop", "WaitUpfrontNoPop"])
@pytest.mark.parametrize("pool", ["SUM", "MAX"])
@pytest.mark.parametrize("dim", ["REDUCE_ROW", "REDUCE_COL", "REDUCE_SCALAR"])
def test_post_reduce_on_every_result_tile(device, dim, pool, policy, post, dtype):
    case = lib.Reduce(dim=dim, pool=pool, policy=policy, post=post, dtype=dtype, Ht=5, Wt=6, units=2)
    x = lib.leveled_input(case)
    got = lib.run(device, case, x)
    tolerance = dict(rtol=0.03, atol=0.0) if post == "recip" else dict(rtol=0.02, atol=0.5)
    wrong = lib.mismatches(case, got, lib.reference(case, x), **tolerance)
    assert not wrong, f"(unit, result tile) pairs {wrong} of {case.units} x {case.tiles_out} do not match"
