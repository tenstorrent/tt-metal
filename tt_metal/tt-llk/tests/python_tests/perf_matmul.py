# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from typing import Callable, List, Union

import pytest
from helpers.format_config import DataFormat, FormatConfig, is_dest_acc_needed
from helpers.golden_generators import TILE_DIM
from helpers.llk_params import (
    ALL_MATH_FIDELITIES,
    DestAccumulation,
    DestSync,
    Transpose,
)
from helpers.matmul_sweep import dest_corner_mn, generate_tile_dims, matmul_fits_l1
from helpers.param_config import (
    flat_axes,
    input_output_formats,
    max_dest_tiles,
    parametrize,
)
from helpers.perf.blaze import compile_only
from helpers.perf.core import ALL_PERF_RUN_TYPES, PerfConfig
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_INDEX,
    DEST_SYNC,
    IN_TILE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATMUL_ROW_MOP,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PARTIAL_FACE,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
)

# Long K only: perf_math_matmul times kt 1 and 4 through the same kernel. kt=32 is
# perf-only, and only the shapes whose matrices fit in L1 are swept.
KT_DIMS = [32]
DEST_SYNC_MODES = [DestSync.Half, DestSync.Full]


def generate_dest_corner_combinations(max_tiles: int, kt_dims=KT_DIMS) -> List[tuple]:
    return [
        (
            [mt_dim * TILE_DIM, kt_dim * TILE_DIM],
            [kt_dim * TILE_DIM, nt_dim * TILE_DIM],
        )
        for mt_dim, nt_dim in dest_corner_mn(max_tiles)
        for kt_dim in kt_dims
    ]


def matmul_combos(
    formats: List[FormatConfig],
    dest_acc: Union[
        List[DestAccumulation], Callable[[FormatConfig], List[DestAccumulation]]
    ],
):
    def _acc_modes(fmt: FormatConfig) -> List[DestAccumulation]:
        return dest_acc(fmt) if callable(dest_acc) else dest_acc

    def _max_tiles(fmt: FormatConfig, acc: DestAccumulation, sync: DestSync) -> int:
        return max_dest_tiles(
            is_dest_acc_needed(fmt) or acc == DestAccumulation.Yes, sync
        )

    unique_max_tiles = set(
        _max_tiles(fmt, acc, sync)
        for fmt in formats
        for acc in _acc_modes(fmt)
        for sync in DEST_SYNC_MODES
    )
    dimensions = {
        max_tiles: generate_dest_corner_combinations(max_tiles, kt_dims=KT_DIMS)
        for max_tiles in unique_max_tiles
    }

    return [
        (
            format,
            accumulation,
            dest_sync,
            matrix_b[1] // TILE_DIM,
            matrix_a[0] // TILE_DIM,
            matrix_a[1] // TILE_DIM,
        )
        for format in formats
        for accumulation in _acc_modes(format)
        for dest_sync in DEST_SYNC_MODES
        for matrix_a, matrix_b in dimensions[
            _max_tiles(format, accumulation, dest_sync)
        ]
        if matmul_fits_l1(
            format,
            matrix_a[0] // TILE_DIM,
            matrix_b[1] // TILE_DIM,
            matrix_a[1] // TILE_DIM,
        )
    ]


MATMUL_AXIS_NAMES = ("formats", "dest_acc", "dest_sync", "ct_dim", "rt_dim", "kt_dim")


@pytest.mark.perf
@parametrize(
    **flat_axes(
        MATMUL_AXIS_NAMES,
        matmul_combos(
            formats=input_output_formats(
                [
                    DataFormat.Float16_b,
                    DataFormat.Float32,
                    DataFormat.Bfp8_b,
                ]
            ),
            dest_acc=lambda formats: (
                [DestAccumulation.Yes]
                if is_dest_acc_needed(formats)
                else [DestAccumulation.No, DestAccumulation.Yes]
            ),
        ),
    ),
    math_fidelity=ALL_MATH_FIDELITIES,
)
def test_perf_matmul(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    ct_dim,
    rt_dim,
    kt_dim,
    math_fidelity,
):
    matmul_dims = generate_tile_dims(
        (
            [rt_dim * TILE_DIM, kt_dim * TILE_DIM],
            [kt_dim * TILE_DIM, ct_dim * TILE_DIM],
        )
    )
    # matmul_test.cpp also reads the dest index, block, tile-shape and partial-face params; the report has no
    # columns for them, so they stay compile-only. Parameters with one value per variant are templates.
    configuration = PerfConfig(
        "sources/matmul_test.cpp",
        formats,
        run_types=ALL_PERF_RUN_TYPES,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(dest_sync),
            THROTTLE_LEVEL(),
            compile_only(MATMUL_ROW_MOP()),
            LOOP_FACTOR(64),
            UNPACK_TRANS_FACES(Transpose.No),
            NUM_FACES(),
            compile_only(DEST_INDEX()),
            compile_only(PARTIAL_FACE()),
            compile_only(IN_TILE_DIMS()),
            compile_only(NUM_BLOCKS()),
        ],
        runtimes=[
            TILE_COUNT(matmul_dims.rt_dim * matmul_dims.ct_dim * matmul_dims.kt_dim),
            compile_only(UNPACK_TRANS_WITHIN_FACE(Transpose.No)),
            compile_only(NUM_TILES_IN_BLOCK(matmul_dims.rt_dim * matmul_dims.ct_dim)),
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
        ],
        variant_stimuli=StimuliConfig(
            None,
            formats.input_format,
            None,
            formats.input_format,
            formats.output_format,
            tile_count_A=matmul_dims.tile_cnt_in0,
            tile_count_B=matmul_dims.tile_cnt_in1,
            tile_count_res=matmul_dims.output_tile_cnt,
        ),
        dest_acc=dest_acc,
    )

    configuration.run(perf_report)
