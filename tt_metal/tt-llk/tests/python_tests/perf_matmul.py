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
from helpers.matmul_prod_census import (
    is_production_key,
    perf_gate_applies,
    perf_gate_selection,
)
from helpers.matmul_sweep import (
    PERF_RING_TILES,
    dest_corner_mn,
    generate_tile_dims,
    unpack_matmul_fits_perf_ring,
)
from helpers.param_config import (
    flat_axes,
    input_output_formats,
    max_dest_tiles,
    parametrize,
)
from helpers.perf.core import ALL_PERF_RUN_TYPES, PerfConfig
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_FIDELITY,
    NUM_FACES,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
)

# Cold start, functional-max inner dim, and reuse/bandwidth.
KT_DIMS = [1, 4, 32]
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


def matmul_block_combos(formats, dest_acc):
    """matmul_combos as (formats, dest_acc, dest_sync, (in0 dims, in1 dims)), the shape the Blackhole block sweeps name their ids by."""
    return [
        (
            fmt,
            acc,
            sync,
            (
                [rt_dim * TILE_DIM, kt_dim * TILE_DIM],
                [kt_dim * TILE_DIM, ct_dim * TILE_DIM],
            ),
        )
        for fmt, acc, sync, ct_dim, rt_dim, kt_dim in matmul_combos(formats, dest_acc)
    ]


PERF_MATMUL_COMBOS = matmul_combos(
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
)


def _gate_key(p):
    (formats, dest_acc, dest_sync, ct_dim, rt_dim, kt_dim), fid = p
    return is_production_key(
        fid,
        dest_sync == DestSync.Half,
        dest_acc == DestAccumulation.Yes,
        formats.input_format,
        formats.input_format,
        formats.output_format,
        rt_dim,
        ct_dim,
        kt_dim,
    )


def _gate_family(p):
    (formats, dest_acc, dest_sync, *_dims), fid = p
    return (fid, dest_sync, dest_acc, formats.input_format, formats.output_format)


_PERF_GATE = perf_gate_selection(
    [(c, f) for c in PERF_MATMUL_COMBOS for f in ALL_MATH_FIDELITIES],
    _gate_key,
    _gate_family,
    lambda p: (repr(p[0]), p[1]),
)


def perf_gate_keep(params) -> bool:
    """The perf CI runner's ids on Blackhole (helpers/matmul_prod_census.py)."""
    combo = tuple(params[axis] for axis in MATMUL_AXIS_NAMES)
    return (
        not perf_gate_applies() or (repr(combo), params["math_fidelity"]) in _PERF_GATE
    )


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
    # Calculate all matmul dimensions using helper function
    dims = generate_tile_dims(
        (
            [rt_dim * TILE_DIM, kt_dim * TILE_DIM],
            [kt_dim * TILE_DIM, ct_dim * TILE_DIM],
        )
    )

    variant_tile_count = dims.rt_dim * dims.ct_dim * dims.kt_dim
    # PERF_ADDRESS rings are PERF_RING_TILES (tests/helpers/include/perf.h).
    # Cap L1 stimuli so K=32 dest-fill Float32 does not overflow Tensix L1.
    # Unpack MOP occupancy is filtered in generate_dest_corner_combinations.
    stimuli_tiles = min(variant_tile_count, PERF_RING_TILES)

    configuration = PerfConfig(
        "sources/matmul_test.cpp",
        formats,
        run_types=ALL_PERF_RUN_TYPES,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(dest_sync),
            THROTTLE_LEVEL(),
        ],
        runtimes=[
            UNPACK_TRANS_FACES(Transpose.No),
            NUM_FACES(),
            LOOP_FACTOR(64),
            TILE_COUNT(variant_tile_count),
            CRK_TILE_DIMM(dims.ct_dim, dims.rt_dim, dims.kt_dim),
        ],
        variant_stimuli=StimuliConfig(
            None,
            formats.input_format,
            None,
            formats.input_format,
            formats.output_format,
            tile_count_A=stimuli_tiles,
            tile_count_B=stimuli_tiles,
            tile_count_res=min(dims.rt_dim * dims.ct_dim, PERF_RING_TILES),
        ),
        dest_acc=dest_acc,
    )

    configuration.run(perf_report)
