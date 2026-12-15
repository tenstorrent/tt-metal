# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from helpers.llk_params import (
    PERF_LOOP_FACTOR_QUASAR,
    PERF_RUN_TYPES_QUASAR,
    DestAccumulation,
    L1Accumulation,
)
from helpers.param_config import flat_axes, parametrize, quasar_dest_sync_modes
from quasar.test_pack_l1_acc_quasar import (
    ALL_PACK_L1_ACC_COMBINATIONS,
    INPUT_DIMENSIONS,
    L1_ACC_MODES,
    PACK_L1_ACC_FLAT_NAMES,
)
from quasar.test_pack_l1_acc_quasar import test_pack_l1_acc_quasar as run_pack_l1_acc

# The largest functional shape (96 tiles today), picked by size so the filter keeps matching if
# INPUT_DIMENSIONS changes.
_LARGEST_DIMENSIONS = max(INPUT_DIMENSIONS, key=lambda dims: dims[0] * dims[1])


def perf_input_dimensions(dest_acc, l1_acc):
    """The functional shapes, except the largest one with a 32-bit Dest and L1 accumulation off.

    Its PACK_ISOLATE hung in three of three perf-simulator runs, while its L1_TO_L1 and the other
    isolates pass. The simulator also hung now and then on points this module does not change, so
    it is not settled whether this is a simulator artifact or a real PACK_ISOLATE problem.
    TODO(#69560): restore the point once the hang is explained.

    PERF_RUN_TYPES_QUASAR is one parametrize value (all four run types in one row, so the CSV
    schema stays homogeneous). Dropping the shape therefore also drops its L1_TO_L1,
    UNPACK_ISOLATE and MATH_ISOLATE perf rows, not just PACK_ISOLATE. The functional twin still
    runs the point."""
    if dest_acc == DestAccumulation.Yes and l1_acc == L1Accumulation.No:
        return [dims for dims in INPUT_DIMENSIONS if dims != _LARGEST_DIMENSIONS]
    return INPUT_DIMENSIONS


@pytest.mark.perf
@pytest.mark.quasar
@parametrize(
    **flat_axes(PACK_L1_ACC_FLAT_NAMES, ALL_PACK_L1_ACC_COMBINATIONS),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=True),
    l1_acc=L1_ACC_MODES,
    input_dimensions=perf_input_dimensions,
    run_types=PERF_RUN_TYPES_QUASAR,
    loop_factor=[PERF_LOOP_FACTOR_QUASAR],
    is_perf=[True],
)
def test_perf_pack_l1_acc_quasar(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    l1_acc,
    input_dimensions,
    run_types,
    loop_factor,
    is_perf,
):
    run_pack_l1_acc(
        formats,
        dest_acc,
        dest_sync,
        l1_acc,
        input_dimensions,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )
