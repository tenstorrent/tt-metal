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
)
from helpers.matmul_sweep import (
    dest_corner_mn,
    unpack_matmul_fits_perf_ring,
)
from helpers.param_config import (
    flat_axes,
    input_output_formats,
    max_dest_tiles,
    parametrize,
)
from helpers.perf.core import ALL_PERF_RUN_TYPES
from test_matmul import _run_matmul_test

# Long K only. kt 1 and 4 at these dest corners are measured by perf_math_matmul
# (same unpack/math/pack LLK sequence), so they are not repeated here.
# kt=32 is perf-only on purpose: functional test_matmul stops at kt=4, and the
# perf kernel reads and writes the PERF_ADDRESS ring so long K fits in L1.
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
        if unpack_matmul_fits_perf_ring(mt_dim, nt_dim, kt_dim)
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
    _run_matmul_test(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        dest_sync,
        is_perf=True,
        perf_report=perf_report,
        run_types=ALL_PERF_RUN_TYPES,
        loop_factor=64,
    )
