# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Perf for the Blackhole reshuffle_rows SFPU kernel (the embedding backward scatter-add)."""

import pytest
from conftest import skip_for_wormhole
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation, Transpose
from helpers.param_config import parametrize
from helpers.perf.core import PerfConfig, PerfRunType
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import calculate_tile_and_face_counts
from helpers.test_variant_parameters import (
    LOOP_FACTOR,
    NUM_FACES,
    RESHUFFLE_PATTERN,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
)

pytestmark = [skip_for_wormhole]


@pytest.mark.perf
@parametrize(
    pattern=[0, 1, 2],  # 32 live rows, 32 reversed, 16 live rows
    loop_factor=[16],
    input_dimensions=[[128, 64]],  # tile_cnt: 8
)
def test_perf_sfpu_reshuffle_rows(perf_report, pattern, loop_factor, input_dimensions):
    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
    tile_count, _, faces_to_generate = calculate_tile_and_face_counts(
        input_dimensions, input_dimensions, face_r_dim=16, num_faces=4
    )

    configuration = PerfConfig(
        "sources/sfpu_reshuffle_rows_perf.cpp",
        formats,
        run_types=[PerfRunType.L1_TO_L1, PerfRunType.MATH_ISOLATE],
        templates=[RESHUFFLE_PATTERN(pattern)],
        runtimes=[
            TILE_COUNT(tile_count),
            LOOP_FACTOR(loop_factor),
            NUM_FACES(num_faces=faces_to_generate),
            UNPACK_TRANS_FACES(Transpose.No),
            UNPACK_TRANS_WITHIN_FACE(Transpose.No),
        ],
        variant_stimuli=StimuliConfig(
            None,
            formats.input_format,
            None,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_count,
            tile_count_B=tile_count,
            tile_count_res=tile_count,
        ),
        unpack_to_dest=False,
        dest_acc=DestAccumulation.No,
        compile_time_formats=True,
    )

    configuration.run(perf_report)
