# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
#
# SPDX-License-Identifier: Apache-2.0

"""compute_kernel_lib::reduce on Quasar with several compute threads on STRIDED rings.

The compute kernel (kernels/quasar/compute.cpp) runs on C threads of one cluster. The reader deals the input to them a
unit at a time through a STRIDED ring, so a thread's consecutive tiles are C ring entries apart; each thread reduces
its units and the writer gathers the results in unit order. A unit is Ht x Wt tiles.

The indexed input policies (BulkWaitBulkPop, WaitUpfrontNoPop) address a unit's tiles by their position in the
thread's own batch. The unpacker must step that position by the ring's stride: stepping it by one entry reads the
tiles of the other threads, and every thread then reduces a mix of units. WaitAndPopPerTile always reads position 0
and C = 1 has a stride of one entry: those cells are the controls.

Each unit holds values around its own level (unit u around u + 1), so a sum over another unit's tiles misses its
reference by far more than the tolerance.
"""

import pytest

import ttnn

import tests.ttnn.unit_tests.kernel_lib.reduce.quasar_reduce_lib as lib


@pytest.fixture(autouse=True)
def require_quasar(device):
    if "quasar" not in ttnn.get_arch_name():
        pytest.skip("Quasar only: compute threads on STRIDED rings")


@pytest.mark.parametrize("threads", [4, 1], ids=["C4", "C1"])
@pytest.mark.parametrize("policy", ["BulkWaitBulkPop", "WaitUpfrontNoPop", "WaitAndPopPerTile"])
@pytest.mark.parametrize("dim", ["REDUCE_ROW", "REDUCE_COL", "REDUCE_SCALAR"])
def test_reduce_reads_its_own_tiles(device, dim, policy, threads):
    case = lib.Reduce(dim=dim, policy=policy, threads=threads, Ht=2, Wt=3, units=8)
    x = lib.leveled_input(case)
    got = lib.run(device, case, x)
    wrong = lib.mismatches(case, got, lib.reference(case, x), rtol=0.02, atol=0.5)
    units = sorted({u for u, _ in wrong})
    assert not wrong, f"units {units} (dealt to threads {[u % threads for u in units]}) do not match their sums"
