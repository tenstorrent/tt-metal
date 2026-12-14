# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar EMA entry as ema_compute.cpp drives it: one chain carried across tiles, output at dst + 1.

Schedules are described in sfpu_ema_quasar_test.cpp. perf_sfpu_ema_quasar.py reuses the runner.
"""

import pytest
import torch
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    TILE_DIM,
    TilizeGolden,
    UntilizeGolden,
    ema_down_columns,
    get_golden_generator,
)
from helpers.llk_params import (
    DataCopyType,
    DestAccumulation,
    DestSync,
    MathOperation,
    PerfRunType,
    Transpose,
    UnpackerEngine,
    format_dict,
)
from helpers.param_config import parametrize
from helpers.perf.core import create_test_or_perf_config
from helpers.sfpu_dispatch_constants import EMA_ALPHA_BITS, EMA_BETA_BITS
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    DATA_COPY_TYPE,
    DEST_SYNC,
    EMA_ALPHA_BETA,
    LOOP_FACTOR,
    MATH_OP,
    MATH_TRANSPOSE_FACES,
    NUM_FACES,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
)
from helpers.tile_constants import MAX_NUM_FACES
from helpers.utils import passed_test, result_tensor

# No Float32: the SrcA datacopy narrows it to TF32 (the unary sweep covers it via unpack-to-Dest).
EMA_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
]


def ema_transpose_modes(dest_sync, dest_acc):
    """transpose_dest interleaves only with one tile per Dest section, and only on a 16-bit Dest
    (a 32-bit one needs unpack-to-Dest)."""
    if dest_sync == DestSync.Half and dest_acc == DestAccumulation.No:
        return [Transpose.No, Transpose.Yes]
    return [Transpose.No]


def ema_num_time_tiles(dest_sync):
    """Full sync holds the whole chain in one section at 2 Dest tiles per time tile."""
    return [1, 2, 4] if dest_sync == DestSync.Full else [2, 4]


# Shared with perf_sfpu_ema_quasar.py so the two sweeps stay aligned.
EMA_SWEEP = dict(
    formats=EMA_FORMATS,
    dest_sync=[DestSync.Full, DestSync.Half],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    math_transpose_faces=ema_transpose_modes,
    num_time_tiles=ema_num_time_tiles,
)


@pytest.mark.quasar
@parametrize(**EMA_SWEEP)
def test_sfpu_ema_quasar(
    formats,
    dest_sync,
    dest_acc,
    math_transpose_faces,
    num_time_tiles,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
):
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    transpose, time_tiles = math_transpose_faces, num_time_tiles
    torch.manual_seed(0)

    input_dimensions = [time_tiles * TILE_DIM, TILE_DIM]
    torch_format = format_dict[formats.input_format]

    src_A = torch.empty(input_dimensions, dtype=torch.float32).uniform_(-4.0, 4.0)
    src_A = src_A.to(torch_format)
    src_B = torch.zeros(time_tiles * TILE_DIM * TILE_DIM, dtype=torch_format)

    ema_input = src_A
    if transpose == Transpose.Yes:
        ema_input = src_A.reshape(time_tiles, TILE_DIM, TILE_DIM).transpose(1, 2)
        ema_input = ema_input.reshape(input_dimensions)
    golden = ema_down_columns(ema_input).to(format_dict[formats.output_format])

    device_src_A = get_golden_generator(TilizeGolden)(
        src_A.flatten(), input_dimensions, formats.input_format
    )

    test_config_kwargs = {
        "test_name": "sources/quasar/sfpu_ema_quasar_test.cpp",
        "formats": formats,
        "templates": [
            MATH_OP(mathop=MathOperation.Ema),
            DATA_COPY_TYPE(DataCopyType.A2D),
            UNPACKER_ENGINE_SEL(UnpackerEngine.UnpA),
            DEST_SYNC(dest_sync),
            MATH_TRANSPOSE_FACES(transpose),
            EMA_ALPHA_BETA(alpha_bits=EMA_ALPHA_BITS, beta_bits=EMA_BETA_BITS),
        ],
        "runtimes": [
            TILE_COUNT(time_tiles),
            NUM_FACES(MAX_NUM_FACES),
            TEST_FACE_DIMS(),
            LOOP_FACTOR(loop_factor),
        ],
        "variant_stimuli": StimuliConfig(
            device_src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=time_tiles,
            tile_count_B=time_tiles,
            tile_count_res=time_tiles,
            num_faces=MAX_NUM_FACES,
        ),
        "unpack_to_dest": False,
        "dest_acc": dest_acc,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result
    res_tensor = result_tensor(res_from_L1, formats.output_format)
    res_tensor = get_golden_generator(UntilizeGolden)(
        res_tensor, formats.output_format, input_dimensions
    )

    assert passed_test(
        golden.flatten(), res_tensor.flatten(), formats.output_format
    ), "Assert against golden failed"
