# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from itertools import chain
from typing import Callable, List, Union

import pytest
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.format_config import DataFormat, FormatConfig, is_dest_acc_needed
from helpers.golden_generators import TILE_DIM
from helpers.llk_params import (
    ALL_MATH_FIDELITIES,
    DEST_ACC_MODES,
    DestAccumulation,
    DestSync,
    StochasticRounding,
    Transpose,
)
from helpers.matmul_sweep import (
    DEST_RT_CT_BLOCKS,
    MATMUL_CONFIG_AXES,
    MATMUL_FLOAT16_FORMATS,
    MATMUL_MIXED_B_FIDELITIES,
    MATMUL_MIXED_B_FORMATS,
    MatmulConfig,
    dest_corner_mn,
    generate_face_layout_config_sweep,
    generate_tile_dims,
    matmul_config_columns,
    matmul_config_from_axes,
    matmul_fits_l1,
    matmul_tile_count,
    mid_fill_rt_ct_pairs,
    skip_matmul_combination,
    sweep_tiny_tiles_matmul,
)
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
    MATMUL_IN0_OWN_SLOT,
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

# Long K only: test_perf_math_matmul times kt 1 and 4 through the same kernel. kt=32 is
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


def _perf_matmul_dest_acc_modes(formats):
    if is_dest_acc_needed(formats):
        return [DestAccumulation.Yes]
    return [DestAccumulation.No, DestAccumulation.Yes]


# The Float16 and mixed-B (block-float in1) slices are the ones test_matmul sweeps, the
# mixed-B slice at its fidelities only.
PERF_MATMUL_PARAMS = [
    (*combination, math_fidelity)
    for formats, fidelities in (
        (
            input_output_formats(
                [DataFormat.Float16_b, DataFormat.Float32, DataFormat.Bfp8_b]
            ),
            ALL_MATH_FIDELITIES,
        ),
        (MATMUL_FLOAT16_FORMATS, ALL_MATH_FIDELITIES),
        (MATMUL_MIXED_B_FORMATS, MATMUL_MIXED_B_FIDELITIES),
    )
    for combination in matmul_combos(formats, _perf_matmul_dest_acc_modes)
    for math_fidelity in fidelities
]


@pytest.mark.perf
@parametrize(**flat_axes((*MATMUL_AXIS_NAMES, "math_fidelity"), PERF_MATMUL_PARAMS))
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
    # Parameters with one value per variant are templates.
    configuration = PerfConfig(
        "sources/matmul_test.cpp",
        formats,
        run_types=ALL_PERF_RUN_TYPES,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(dest_sync),
            THROTTLE_LEVEL(),
            MATMUL_ROW_MOP(),
            # formats.input_A / input_B already name the slot case, so no report column.
            compile_only(
                MATMUL_IN0_OWN_SLOT(formats.input_format != formats.input_format_B)
            ),
            LOOP_FACTOR(64),
            UNPACK_TRANS_FACES(Transpose.No),
            NUM_FACES(),
            DEST_INDEX(),
            PARTIAL_FACE(),
            IN_TILE_DIMS(),
            NUM_BLOCKS(),
        ],
        runtimes=[
            TILE_COUNT(
                matmul_tile_count(
                    matmul_dims.rt_dim, matmul_dims.ct_dim, matmul_dims.kt_dim
                )
            ),
            UNPACK_TRANS_WITHIN_FACE(Transpose.No),
            NUM_TILES_IN_BLOCK(matmul_dims.rt_dim * matmul_dims.ct_dim),
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
        ],
        variant_stimuli=StimuliConfig(
            None,
            formats.input_format,
            None,
            formats.input_format_B,
            formats.output_format,
            tile_count_A=matmul_dims.tile_cnt_in0,
            tile_count_B=matmul_dims.tile_cnt_in1,
            tile_count_res=matmul_dims.output_tile_cnt,
        ),
        dest_acc=dest_acc,
    )

    configuration.run(perf_report)


# ---------------------------------------------------------------------------
# test_perf_math_matmul: kt 1 and 4 over dest-fill grids, throttle, tiny tiles, dest
# section hand-off and the Blackhole row MOP.
# ---------------------------------------------------------------------------

MATH_MATMUL_FORMATS = input_output_formats(
    [
        DataFormat.Bfp8_b,
        DataFormat.Float16_b,
        DataFormat.Float32,
    ]
)
# matmul_test.cpp never configures stochastic rounding, so perf holds it at No and does
# not sweep it.
STOCHASTIC_ROUNDING_MODES = [StochasticRounding.No]
PERF_MATMUL_CONFIG_AXES = tuple(
    axis for axis in MATMUL_CONFIG_AXES if axis != "stochastic_rnd"
)

# Dest-fill RT x CT from dest capacity, dest occupancy blocks, and half-dest
# mid-fill when they fit. KT 1 and 4 (long-K lives on perf_matmul).
PERF_KT_DIMS = (1, 4)
THROTTLE_LEVELS = (0, 5)
DEST_HANDOFF_NUM_BLOCKS = 4


def _dest_fill_rt_ct_pairs(max_tiles):
    """Power-of-two dest-fill (rt, ct) pairs, dest occupancy blocks, and mid-fill when they fit dest."""
    pairs = []
    rt_dim = 1
    while rt_dim <= max_tiles:
        if max_tiles % rt_dim == 0:
            pairs.append((rt_dim, max_tiles // rt_dim))
        rt_dim *= 2
    pairs.extend((rt, ct) for rt, ct in DEST_RT_CT_BLOCKS if rt * ct <= max_tiles)
    pairs.extend(mid_fill_rt_ct_pairs(max_tiles))
    return list(dict.fromkeys(pairs))


def _fits_tiny_perf_tile_shape(cfg) -> bool:
    rt_dim = cfg.tile_dimensions.rt_dim
    ct_dim = cfg.tile_dimensions.ct_dim
    kt_dim = cfg.tile_dimensions.kt_dim
    max_tiles = max_dest_tiles(cfg.dest_acc, cfg.dest_sync)
    half = max_tiles // 2
    return (
        cfg.dst_index == 0
        and rt_dim == 1
        and kt_dim == 1
        and ct_dim in (1, half, max_tiles)
    )


def generate_perf_matmul_combinations(formats_list=MATH_MATMUL_FORMATS):
    """Regular matmul: dest-filling RT x CT grids, dest occupancy blocks, and mid-fill when they fit dest, with KT in {1, 4}."""
    combinations = []
    bfloat16_formats = {DataFormat.Float16_b, DataFormat.Float32}

    for fmt in formats_list:
        is_fpu_bfloat16 = (
            fmt.input_format in bfloat16_formats
            and fmt.output_format in bfloat16_formats
        )
        for dest_acc in DEST_ACC_MODES:
            if is_dest_acc_needed(fmt) and dest_acc == DestAccumulation.No:
                continue
            # Don't add invalid variants. If these variants are added LLK_ASSERTs are hit in math_matmul and unpack_matmul tests.
            # In test_config.py, when compiling the test itself, dest_acc is changed to DestAccumulation.Yes, which causes the assert to be hit.
            # Furthermore, this combo is not valid because Float16_b has 8-bit exponent and Float16 has 5-bit exponent which, when doing calculations with these formats it needs to be expanded to Float32, which requires dest_acc to be true
            if (
                dest_acc == DestAccumulation.No
                and fmt.input_format == DataFormat.Float16_b
                and fmt.output_format == DataFormat.Float16
            ):
                continue

            for dest_sync in DEST_SYNC_MODES:
                max_tiles = max_dest_tiles(dest_acc, dest_sync)
                for stochastic_mode in STOCHASTIC_ROUNDING_MODES:
                    for rt_dim, ct_dim in _dest_fill_rt_ct_pairs(max_tiles):
                        for kt_dim in PERF_KT_DIMS:
                            if skip_matmul_combination(
                                stochastic_mode,
                                dest_acc,
                                is_fpu_bfloat16,
                                kt_dim,
                            ):
                                continue
                            tile_dims = generate_tile_dims(
                                (
                                    [rt_dim * TILE_DIM, kt_dim * TILE_DIM],
                                    [kt_dim * TILE_DIM, ct_dim * TILE_DIM],
                                )
                            )
                            for face_layout_config in generate_face_layout_config_sweep(
                                math_matmul=True
                            ):
                                combinations.append(
                                    MatmulConfig(
                                        tile_dimensions=tile_dims,
                                        face_layout_config=face_layout_config,
                                        formats=fmt,
                                        stochastic_rnd=stochastic_mode,
                                        dst_index=0,
                                        dest_sync=dest_sync,
                                        dest_acc=dest_acc,
                                    )
                                )
    return combinations


MATH_MATMUL_COMBINATIONS = generate_perf_matmul_combinations()

# The Float16 slice of test_math_matmul: per-tile grid, dest_sync=Half.
FLOAT16_MATH_MATMUL_COMBINATIONS = [
    cfg
    for cfg in generate_perf_matmul_combinations(MATMUL_FLOAT16_FORMATS)
    if cfg.dest_sync == DestSync.Half
]

TINY_TILES_MATMUL_COMBINATIONS = [
    cfg
    for cfg in sweep_tiny_tiles_matmul(
        MATH_MATMUL_FORMATS,
        DEST_ACC_MODES,
        STOCHASTIC_ROUNDING_MODES,
        DEST_SYNC_MODES,
        math_matmul=True,
    )
    if _fits_tiny_perf_tile_shape(cfg)
]


def _perf_config_columns(config):
    """The ``PERF_MATMUL_CONFIG_AXES`` values of ``config``."""
    return tuple(
        column
        for axis, column in zip(MATMUL_CONFIG_AXES, matmul_config_columns(config))
        if axis in PERF_MATMUL_CONFIG_AXES
    )


def _rows(fidelities, configs, throttle, num_blocks, row_mop):
    """(math_fidelity, *PERF_MATMUL_CONFIG_AXES, throttle, num_blocks, row_mop) rows."""
    return (
        (fidelity, *_perf_config_columns(config), throttle, num_blocks, row_mop)
        for config in configs
        for fidelity in fidelities
    )


ALL_TEST_PARAMS = list(
    chain(
        chain.from_iterable(
            _rows(ALL_MATH_FIDELITIES, MATH_MATMUL_COMBINATIONS, throttle, 1, False)
            for throttle in THROTTLE_LEVELS
        ),
        _rows(ALL_MATH_FIDELITIES, FLOAT16_MATH_MATMUL_COMBINATIONS, 0, 1, False),
        _rows(ALL_MATH_FIDELITIES, TINY_TILES_MATMUL_COMBINATIONS, 0, 1, False),
        _rows(
            ALL_MATH_FIDELITIES,
            [c for c in MATH_MATMUL_COMBINATIONS if c.tile_dimensions.kt_dim == 1],
            0,
            DEST_HANDOFF_NUM_BLOCKS,
            False,
        ),
        # Blackhole row MOP at throttle 0: A/B against the first slice's throttle-0 per-tile rows.
        _rows(ALL_MATH_FIDELITIES, MATH_MATMUL_COMBINATIONS, 0, 1, True),
    )
)


@pytest.mark.perf
@parametrize(
    **flat_axes(
        (
            "math_fidelity",
            *PERF_MATMUL_CONFIG_AXES,
            "throttle",
            "num_blocks",
            "row_mop",
        ),
        ALL_TEST_PARAMS,
    )
)
def test_perf_math_matmul(
    math_fidelity,
    formats,
    dest_acc,
    dest_sync,
    dst_index,
    input_tile_dimensions,
    ct_dim,
    rt_dim,
    kt_dim,
    unpack_transpose_faces,
    throttle,
    num_blocks,
    row_mop,
    perf_report,
):
    """
    Performance test for matmul operations.

    Regular matmul uses dest-filling RT x CT grids sized to dest capacity, dest
    occupancy blocks (1×N through dest Half, 2×N, 4×1 / 4×2), and half-dest
    mid-fill (2×2, 1×(cap/2), (cap/2)×1) when they fit, with KT in {1, 4} and
    throttle 0 or 5. A Float16 slice runs the grid at throttle 0 and dest
    sync Half. Tiny tiles cover ct=1, cap/2, and dest-fill ct. A
    dest-handoff slice repeats dest_index=0 grids (NUM_BLOCKS=4, KT=1,
    throttle=0).
    """
    if row_mop and get_chip_architecture() == ChipArchitecture.WORMHOLE:
        pytest.skip("The row MOP is Blackhole only")
    matmul_config = matmul_config_from_axes(
        formats,
        dest_acc,
        dest_sync,
        StochasticRounding.No,
        dst_index,
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        unpack_transpose_faces,
    )
    in0_dimensions = matmul_config.tile_dimensions.in0_dimensions
    in1_dimensions = matmul_config.tile_dimensions.in1_dimensions
    transpose = matmul_config.face_layout_config.unpack_transpose_faces
    num_faces_in0 = matmul_config.face_layout_config.num_faces_in0
    num_faces_in1 = matmul_config.face_layout_config.num_faces_in1
    num_faces = matmul_config.face_layout_config.num_faces

    if is_dest_acc_needed(formats) and matmul_config.dest_acc == DestAccumulation.No:
        pytest.skip("Dest accumulation must be enabled for this format")

    configuration = PerfConfig(
        "sources/matmul_test.cpp",
        formats,
        run_types=ALL_PERF_RUN_TYPES,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(matmul_config.dest_sync),
            THROTTLE_LEVEL(throttle),
            MATMUL_ROW_MOP(row_mop),
            compile_only(MATMUL_IN0_OWN_SLOT()),  # in0 and in1 share one format
            # 128 is 8× faster than the original 1024 and within 0.2% of its
            # TILE_LOOP mean/median/max on a WH card (counters off).  Every
            # variant still exceeds MOP_LOOP_MAX (127) so the mop_loops()
            # factoring path remains exercised.
            LOOP_FACTOR(128),
            DEST_INDEX(matmul_config.dst_index),
            UNPACK_TRANS_FACES(transpose),
            NUM_BLOCKS(num_blocks),
            NUM_FACES(
                num_faces, num_faces_in0, num_faces_in1
            ),  # In0 -> Input A, In1 -> Input B
            PARTIAL_FACE(  # In0 -> Input A, In1 -> Input B
                partial_a=matmul_config.face_layout_config.partial_face_in0,
                partial_face_pack=matmul_config.face_layout_config.partial_face_pack,
                partial_b=matmul_config.face_layout_config.partial_face_in1,
                partial_face_math=matmul_config.face_layout_config.partial_face_math,
            ),
            IN_TILE_DIMS(
                matmul_config.tile_dimensions.in0_tile_r_dim,
                matmul_config.tile_dimensions.in0_tile_c_dim,
                matmul_config.tile_dimensions.in1_tile_r_dim,
                matmul_config.tile_dimensions.in1_tile_c_dim,
            ),
        ],
        runtimes=[
            UNPACK_TRANS_WITHIN_FACE(transpose),
            TILE_COUNT(
                matmul_tile_count(
                    matmul_config.tile_dimensions.rt_dim,
                    matmul_config.tile_dimensions.ct_dim,
                    matmul_config.tile_dimensions.kt_dim,
                    num_blocks,
                )
            ),
            NUM_TILES_IN_BLOCK(
                matmul_config.tile_dimensions.rt_dim
                * matmul_config.tile_dimensions.ct_dim
            ),
            CRK_TILE_DIMM(
                matmul_config.tile_dimensions.ct_dim,
                matmul_config.tile_dimensions.rt_dim,
                matmul_config.tile_dimensions.kt_dim,
            ),
        ],
        variant_stimuli=StimuliConfig(
            None,
            formats.input_format,
            None,
            formats.input_format,
            formats.output_format,
            tile_count_A=matmul_config.tile_dimensions.tile_cnt_in0,
            tile_count_B=matmul_config.tile_dimensions.tile_cnt_in1,
            tile_count_res=matmul_config.tile_dimensions.output_tile_cnt * num_blocks,
        ),
        dest_acc=matmul_config.dest_acc,
    )

    configuration.run(perf_report)
