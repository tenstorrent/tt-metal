# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import skip_for_wormhole
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation, DestSync, PackerReluType, PackReconfig
from helpers.param_config import generate_perf_input_dimensions, parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_pack import PACK_BLOCK_PERF_SWEEP, PACK_SWEEP
from test_pack import test_pack as run_pack

# Dest-full tall and wide blocks, as in the Quasar pack perf sweep, so both
# architectures time the same input_dimensions.
PERF_PACK_SWEEP = {
    **PACK_SWEEP,
    "input_dimensions": lambda dest_acc, dest_sync: generate_perf_input_dimensions(
        dest_acc, dest_sync
    ),
    "dest_index": [0],
}


@pytest.mark.perf
@parametrize(
    **PERF_PACK_SWEEP,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_pack(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    run_types,
    loop_factor,
    is_perf,
):
    run_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


# Production reconfigures the packer between blocks (data format, relu). The main sweep packs with
# one configuration, so this slice repeats the reconfiguration before every block, on the formats
# and dimensions that keep it representative: one 16-bit and one 32-bit Dest. PackReconfig.No is the
# baseline the other rows are read against. Read the reconfiguration cost from L1_TO_L1: PACK_ISOLATE
# drains the packer at each section release only on Wormhole, while the reconfiguration drains it on both.
@pytest.mark.perf
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    ],
    dest_acc=lambda formats: [
        (
            DestAccumulation.Yes
            if formats.input_format == DataFormat.Float32
            else DestAccumulation.No
        )
    ],
    input_dimensions=[[64, 64]],
    # Zero-relu on every row: the Relu rows time its reconfiguration, and the others share its relu-on baseline.
    relu_type=[PackerReluType.ZeroRelu],
    dest_sync=[DestSync.Half],
    dest_index=[0],
    pack_reconfig=[PackReconfig.No, PackReconfig.DataFormat, PackReconfig.Relu],
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_pack_reconfig(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    pack_reconfig,
    run_types,
    loop_factor,
    is_perf,
):
    run_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        pack_reconfig=pack_reconfig,
    )


@pytest.mark.perf
@skip_for_wormhole
@parametrize(
    **PACK_BLOCK_PERF_SWEEP,
    run_types=[ALL_PERF_RUN_TYPES],
    loop_factor=[32],
    is_perf=[True],
)
def test_perf_pack_block(
    perf_report,
    formats,
    dest_acc,
    input_dimensions,
    relu_type,
    dest_sync,
    dest_index,
    run_types,
    loop_factor,
    is_perf,
):
    run_pack(
        formats,
        dest_acc,
        input_dimensions,
        relu_type,
        dest_sync,
        dest_index,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        pack_block=True,
    )
