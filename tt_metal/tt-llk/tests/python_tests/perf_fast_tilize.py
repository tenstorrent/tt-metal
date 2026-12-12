# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
from conftest import skip_for_blackhole
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import DestAccumulation
from helpers.param_config import parametrize
from helpers.perf.core import ALL_PERF_RUN_TYPES, PerfConfig
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    LOOP_FACTOR,
    NUM_FACES,
    REINIT_PER_ROW,
    TILE_COUNT,
    generate_input_dim,
)
from test_fast_tilize import FAST_TILIZE_REINIT_PER_ROW_SWEEP, PERF_DIMENSIONS


@skip_for_blackhole
@pytest.mark.perf
@parametrize(
    input_format=[DataFormat.Float32, DataFormat.Float16_b],
    output_format=[DataFormat.Float32, DataFormat.Float16_b, DataFormat.Bfp8_b],
    dest_acc=[DestAccumulation.Yes, DestAccumulation.No],
    input_dimensions=PERF_DIMENSIONS,
    loop_factor=[1024],
)
def test_fast_tilize_perf(
    perf_report,
    input_format,
    output_format,
    dest_acc,
    input_dimensions,
    loop_factor,
):
    _run_fast_tilize_perf(
        perf_report,
        InputOutputFormat(input_format, output_format),
        dest_acc,
        input_dimensions,
        loop_factor,
    )


# Production pool2d / modulated_deform_conv2d cycle: init -> one tile row -> uninit.
@skip_for_blackhole
@pytest.mark.perf
@parametrize(**FAST_TILIZE_REINIT_PER_ROW_SWEEP, loop_factor=[1024])
def test_fast_tilize_reinit_per_row_perf(
    perf_report, formats, dest_acc, dimensions, loop_factor
):
    _run_fast_tilize_perf(
        perf_report,
        formats,
        dest_acc,
        dimensions,
        loop_factor,
        reinit_per_row=True,
    )


def _run_fast_tilize_perf(
    perf_report,
    formats,
    dest_acc,
    dimensions,
    loop_factor,
    reinit_per_row=False,
):
    rt_dim, ct_dim = dimensions
    tile_count = rt_dim * ct_dim
    input_dimensions = (rt_dim * 32, ct_dim * 32)

    configuration = PerfConfig(
        "sources/fast_tilize_test.cpp",
        formats,
        run_types=ALL_PERF_RUN_TYPES,
        templates=[REINIT_PER_ROW(reinit_per_row)],
        runtimes=[
            generate_input_dim(input_dimensions, input_dimensions),
            TILE_COUNT(tile_count),
            LOOP_FACTOR(loop_factor),
            NUM_FACES(4),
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
        dest_acc=dest_acc,
        compile_time_formats=True,
    )

    configuration.run(perf_report, run_count=2)
