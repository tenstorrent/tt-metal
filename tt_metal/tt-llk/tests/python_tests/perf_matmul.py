# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from itertools import chain
from typing import Callable, List, Union

import pytest
from conftest import blackhole_only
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
from helpers.matmul_prod_census import (
    is_production_key,
    perf_gate_applies,
    perf_gate_selection,
)
from helpers.matmul_sweep import (
    DEST_RT_CT_BLOCKS,
    MATMUL_CONFIG_AXES,
    MatmulConfig,
    dest_corner_mn,
    generate_face_layout_config_sweep,
    generate_tile_dims,
    matmul_config_columns,
    matmul_config_from_axes,
    matmul_fits_l1,
    matmul_pack_form,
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
from helpers.perf.core import ALL_PERF_RUN_TYPES, PerfConfig
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_INDEX,
    DEST_SYNC,
    IN_TILE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATMUL_FORM_KEYS,
    MATMUL_IN1_ALT,
    MATMUL_K_LOOP,
    MATMUL_MAIN_ROW_MOP,
    MATMUL_MATH_HARNESS,
    MATMUL_ONE_STALL_END,
    MATMUL_PACK_BLOCK,
    MATMUL_PHASE_ELIDE,
    MATMUL_REUSE_DIR,
    MATMUL_ROW_END_FOLD,
    MATMUL_ROW_MOP,
    MATMUL_STREAM_NARROW,
    MATMUL_STREAM_Z,
    MATMUL_UNPACK_TTSYNC,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PARTIAL_FACE,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
    matmul_two_row_off,
)

# Long K: test_perf_math_matmul times kt 1 and 4 (and 2 on Blackhole) through the same kernel. kt=32 is
# perf-only, and only the shapes whose matrices fit in L1 are swept. kt 2 joins the Blackhole sweeps
# only (the production census keys it); the Wormhole ids stay those of kt 32 alone.
KT_DIMS = [2, 32] if perf_gate_applies() else [32]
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


# The block sweeps keep the K values and shapes of the sweep they were written against (K 1, 2, 4 and 32, every dest corner shape): main's perf_matmul now
# times K 1 and 4 in perf_math_matmul and drops the shapes that do not fit L1, so the block sweeps do not take their combinations from matmul_combos.
# A shape that does not fit L1 keeps its id and skips at run time (matmul_fits_l1).
SWEEP_KT_DIMS = [1, 2, 4, 32]


def matmul_block_combos(formats, dest_acc):
    """(formats, dest_acc, dest_sync, (in0 dims, in1 dims)), the shape the Blackhole block sweeps name their ids by."""

    def acc_modes(fmt):
        return dest_acc(fmt) if callable(dest_acc) else dest_acc

    def max_tiles(fmt, acc, sync):
        return max_dest_tiles(
            is_dest_acc_needed(fmt) or acc == DestAccumulation.Yes, sync
        )

    corners = {}
    out = []
    for fmt in formats:
        for acc in acc_modes(fmt):
            for sync in DEST_SYNC_MODES:
                tiles = max_tiles(fmt, acc, sync)
                if tiles not in corners:
                    corners[tiles] = generate_dest_corner_combinations(
                        tiles, kt_dims=SWEEP_KT_DIMS
                    )
                out += [(fmt, acc, sync, (a, b)) for a, b in corners[tiles]]
    return out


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
    # one input format per variant: in0 and in1 are the same format, so the census keys with different operand formats (helpers/matmul_prod_census.py) never match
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


def _matmul_gate_keep(params) -> bool:
    combo = tuple(params[axis] for axis in MATMUL_AXIS_NAMES)
    return (repr(combo), params["math_fidelity"]) in _PERF_GATE


@pytest.mark.perf
@parametrize(
    **flat_axes(MATMUL_AXIS_NAMES, PERF_MATMUL_COMBOS),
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
    _perf_matmul(
        perf_report,
        formats,
        dest_acc,
        dest_sync,
        ct_dim,
        rt_dim,
        kt_dim,
        math_fidelity,
    )


# The half sync section end the matmul_block kernels take (one stall for the post and the DEST half flip), which test_perf_matmul's
# two stall end does not time: the same half sync ids with that end.
@pytest.mark.perf
@blackhole_only
@parametrize(
    **flat_axes(
        MATMUL_AXIS_NAMES,
        [c for c in PERF_MATMUL_COMBOS if c[2] == DestSync.Half],
    ),
    math_fidelity=ALL_MATH_FIDELITIES,
)
def test_perf_matmul_one_stall_end(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    ct_dim,
    rt_dim,
    kt_dim,
    math_fidelity,
):
    _perf_matmul(
        perf_report,
        formats,
        dest_acc,
        dest_sync,
        ct_dim,
        rt_dim,
        kt_dim,
        math_fidelity,
        one_stall_end=True,
    )


def _perf_matmul(
    perf_report,
    formats,
    dest_acc,
    dest_sync,
    ct_dim,
    rt_dim,
    kt_dim,
    math_fidelity,
    one_stall_end=False,
):
    matmul_dims = generate_tile_dims(
        (
            [rt_dim * TILE_DIM, kt_dim * TILE_DIM],
            [kt_dim * TILE_DIM, ct_dim * TILE_DIM],
        )
    )

    two_row_off = matmul_two_row_off(
        formats,
        dest_sync,
        matmul_dims.kt_dim,
        k_loop=MATMUL_K_LOOP.for_block(
            formats,
            dest_acc,
            math_fidelity,
            matmul_dims.ct_dim,
            matmul_dims.rt_dim,
            matmul_dims.kt_dim,
        ),
    )

    # Parameters with one value per variant are templates.
    configuration = PerfConfig(
        "sources/matmul_test.cpp",
        formats,
        run_types=ALL_PERF_RUN_TYPES,
        templates=[
            MATH_FIDELITY(math_fidelity),
            *MATMUL_PHASE_ELIDE.for_block(formats, math_fidelity, dest_acc, 0),
            DEST_SYNC(dest_sync),
            THROTTLE_LEVEL(),
            *([MATMUL_ONE_STALL_END()] if one_stall_end else []),
            *MATMUL_STREAM_NARROW.for_block(
                formats,
                dest_acc,
                dest_sync,
                matmul_dims.ct_dim,
                matmul_dims.rt_dim,
                math_fidelity=math_fidelity,
            ),
            *MATMUL_REUSE_DIR.for_block(
                formats,
                math_fidelity,
                matmul_dims.ct_dim,
                matmul_dims.rt_dim,
                dest_sync,
                two_row_off,
            ),
            *MATMUL_STREAM_Z.for_block(
                formats,
                dest_acc,
                dest_sync,
                matmul_dims.ct_dim,
                matmul_dims.rt_dim,
                math_fidelity=math_fidelity,
                kt_dim=matmul_dims.kt_dim,
                two_row_off=two_row_off,
            ),
            *MATMUL_UNPACK_TTSYNC.for_block(
                formats,
                dest_acc,
                math_fidelity,
                matmul_dims.ct_dim,
                matmul_dims.rt_dim,
                matmul_dims.kt_dim,
                dest_sync,
                two_row_off,
            ),
            *MATMUL_K_LOOP.for_block(
                formats,
                dest_acc,
                math_fidelity,
                matmul_dims.ct_dim,
                matmul_dims.rt_dim,
                matmul_dims.kt_dim,
            ),
            *MATMUL_ROW_END_FOLD.for_block(matmul_dims.ct_dim, matmul_dims.rt_dim),
            *MATMUL_ROW_MOP.for_block(
                formats,
                dest_acc,
                math_fidelity,
                dest_sync,
                matmul_dims.ct_dim,
                matmul_dims.rt_dim,
                matmul_dims.kt_dim,
                two_row_off=two_row_off,
            ),
            *MATMUL_FORM_KEYS.for_block(
                formats,
                matmul_dims.kt_dim,
                matmul_dims.ct_dim,
                matmul_dims.rt_dim,
                math_fidelity=math_fidelity,
                dest_sync=dest_sync,
                dest_acc=dest_acc,
                unfuse_one_tile=True,
                two_row_off=two_row_off,
            ),
            MATMUL_PACK_BLOCK(
                matmul_pack_form(
                    formats,
                    dest_sync,
                    math_fidelity,
                    matmul_dims.rt_dim,
                    matmul_dims.ct_dim,
                    matmul_dims.kt_dim,
                )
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
            formats.input_format,
            formats.output_format,
            tile_count_A=matmul_dims.tile_cnt_in0,
            tile_count_B=matmul_dims.tile_cnt_in1,
            tile_count_res=matmul_dims.output_tile_cnt,
        ),
        dest_acc=dest_acc,
        uses_pack_api_shim=True,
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
# mid-fill when they fit. KT 1 and 4, plus 2 on Blackhole (long-K lives on test_perf_matmul).
PERF_KT_DIMS = (1, 2, 4) if perf_gate_applies() else (1, 4)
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


def generate_perf_matmul_combinations():
    """Regular matmul: dest-filling RT x CT grids, dest occupancy blocks, and mid-fill when they fit dest, with KT in {1, 4} (and 2 on Blackhole)."""
    combinations = []
    bfloat16_formats = {DataFormat.Float16_b, DataFormat.Float32}

    for fmt in MATH_MATMUL_FORMATS:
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


PERF_MATH_MATMUL_AXES = (
    "math_fidelity",
    *PERF_MATMUL_CONFIG_AXES,
    "throttle",
    "num_blocks",
    "row_mop",
)


def _math_gate_key(row):
    # one input format per variant: in0 and in1 are the same format, so the census keys with different operand formats (helpers/matmul_prod_census.py) never match;
    # only blocks with a full 32 row in0 tile are matched, the tiny-in0 production blocks are covered by the one id kept per family
    (in0_tile_r_dim, _), _ = row["input_tile_dimensions"]
    return in0_tile_r_dim == TILE_DIM and is_production_key(
        row["math_fidelity"],
        row["dest_sync"] == DestSync.Half,
        row["dest_acc"] == DestAccumulation.Yes,
        row["formats"].input_format,
        row["formats"].input_format,
        row["formats"].output_format,
        row["rt_dim"],
        row["ct_dim"],
        row["kt_dim"],
    )


def _math_gate_family(row):
    return (
        row["math_fidelity"],
        row["dest_sync"],
        row["dest_acc"],
        row["formats"].input_format,
        row["formats"].output_format,
        row["input_tile_dimensions"],
    )


def _math_gate_ident(row):
    return repr(tuple(row[axis] for axis in PERF_MATH_MATMUL_AXES))


_MATH_PERF_GATE = perf_gate_selection(
    (dict(zip(PERF_MATH_MATMUL_AXES, p)) for p in ALL_TEST_PARAMS),
    _math_gate_key,
    _math_gate_family,
    _math_gate_ident,
)


def perf_gate_keep(params) -> bool:
    """The perf CI runner's ids on Blackhole (helpers/matmul_prod_census.py); the module's two perf tests are told apart by the throttle axis."""
    if not perf_gate_applies():
        return True
    if "throttle" in params:
        return _math_gate_ident(params) in _MATH_PERF_GATE
    return _matmul_gate_keep(params)


@pytest.mark.perf
@parametrize(**flat_axes(PERF_MATH_MATMUL_AXES, ALL_TEST_PARAMS))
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
    mid-fill (2×2, 1×(cap/2), (cap/2)×1) when they fit, with KT in {1, 4} (and 2 on
    Blackhole) and throttle 0 or 5. Tiny tiles cover ct=1, cap/2, and dest-fill ct. A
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
    run_perf_math_matmul(
        math_fidelity, matmul_config, throttle, num_blocks, row_mop, perf_report
    )


def run_perf_math_matmul(
    math_fidelity, matmul_config, throttle, num_blocks, row_mop, perf_report
):
    formats = matmul_config.formats
    in0_dimensions = matmul_config.tile_dimensions.in0_dimensions
    in1_dimensions = matmul_config.tile_dimensions.in1_dimensions
    transpose = matmul_config.face_layout_config.unpack_transpose_faces
    num_faces_in0 = matmul_config.face_layout_config.num_faces_in0
    num_faces_in1 = matmul_config.face_layout_config.num_faces_in1
    num_faces = matmul_config.face_layout_config.num_faces

    if is_dest_acc_needed(formats) and matmul_config.dest_acc == DestAccumulation.No:
        pytest.skip("Dest accumulation must be enabled for this format")

    k_loop = MATMUL_K_LOOP.for_block(
        formats,
        matmul_config.dest_acc,
        math_fidelity,
        matmul_config.tile_dimensions.ct_dim,
        matmul_config.tile_dimensions.rt_dim,
        matmul_config.tile_dimensions.kt_dim,
        matmul_config.tile_dimensions.in0_tile_r_dim,
        matmul_config.tile_dimensions.in0_tile_c_dim,
        matmul_config.tile_dimensions.in1_tile_r_dim,
        matmul_config.tile_dimensions.in1_tile_c_dim,
        dest_sync=matmul_config.dest_sync,
        throttle=throttle,
    )
    two_row_off = matmul_two_row_off(
        formats,
        matmul_config.dest_sync,
        matmul_config.tile_dimensions.kt_dim,
        throttle,
        (
            matmul_config.tile_dimensions.in0_tile_r_dim,
            matmul_config.tile_dimensions.in0_tile_c_dim,
            matmul_config.tile_dimensions.in1_tile_r_dim,
            matmul_config.tile_dimensions.in1_tile_c_dim,
        ),
        k_loop,
    )

    configuration = PerfConfig(
        "sources/matmul_test.cpp",
        formats,
        run_types=ALL_PERF_RUN_TYPES,
        templates=[
            MATH_FIDELITY(math_fidelity),
            # the main row MOP slice runs main's unpack and math, which read none of the stream, phase, fold and row form knobs below (the unpack,
            # math and pack ELFs of a row MOP cell are identical with and without each of them); REUSE_DIR is skipped the same way
            *(
                []
                if row_mop
                else MATMUL_PHASE_ELIDE.for_block(
                    formats,
                    math_fidelity,
                    matmul_config.dest_acc,
                    throttle,
                    matmul_config.face_layout_config.unpack_transpose_faces,
                    MATMUL_PHASE_ELIDE.keeps_requested(
                        matmul_config.tile_dimensions,
                        matmul_config.dest_sync,
                        math_fidelity,
                    ),
                )
            ),
            DEST_SYNC(matmul_config.dest_sync),
            THROTTLE_LEVEL(throttle),
            *(
                []
                if row_mop
                else MATMUL_STREAM_NARROW.for_block(
                    formats,
                    matmul_config.dest_acc,
                    matmul_config.dest_sync,
                    matmul_config.tile_dimensions.ct_dim,
                    matmul_config.tile_dimensions.rt_dim,
                    matmul_config.tile_dimensions.in0_tile_r_dim,
                    math_fidelity=math_fidelity,
                )
            ),
            # under the main row MOP slice the unpack and math run main's code, which takes no reuse direction
            *(
                []
                if row_mop
                else MATMUL_REUSE_DIR.for_block(
                    formats,
                    math_fidelity,
                    matmul_config.tile_dimensions.ct_dim,
                    matmul_config.tile_dimensions.rt_dim,
                    matmul_config.dest_sync,
                    two_row_off,
                )
            ),
            *(
                []
                if row_mop
                else MATMUL_STREAM_Z.for_block(
                    formats,
                    matmul_config.dest_acc,
                    matmul_config.dest_sync,
                    matmul_config.tile_dimensions.ct_dim,
                    matmul_config.tile_dimensions.rt_dim,
                    matmul_config.tile_dimensions.in0_tile_r_dim,
                    math_fidelity=math_fidelity,
                    in1_faces=num_faces_in1,
                    in1_partial=matmul_config.face_layout_config.partial_face_in1,
                    kt_dim=matmul_config.tile_dimensions.kt_dim,
                    throttle=throttle,
                    two_row_off=two_row_off,
                )
            ),
            *k_loop,
            *(
                []
                if row_mop
                else MATMUL_ROW_END_FOLD.for_block(
                    matmul_config.tile_dimensions.ct_dim,
                    matmul_config.tile_dimensions.rt_dim,
                )
            ),
            *(
                []
                if row_mop
                else MATMUL_ROW_MOP.for_block(
                    formats,
                    matmul_config.dest_acc,
                    math_fidelity,
                    matmul_config.dest_sync,
                    matmul_config.tile_dimensions.ct_dim,
                    matmul_config.tile_dimensions.rt_dim,
                    matmul_config.tile_dimensions.kt_dim,
                    num_blocks,
                    two_row_off=two_row_off,
                )
            ),
            *MATMUL_FORM_KEYS.for_block(
                formats,
                matmul_config.tile_dimensions.kt_dim,
                matmul_config.tile_dimensions.ct_dim,
                matmul_config.tile_dimensions.rt_dim,
                math_fidelity=math_fidelity,
                dest_sync=matmul_config.dest_sync,
                in0_r_dim=matmul_config.tile_dimensions.in0_tile_r_dim,
                unfuse_cells=True,
                dest_acc=matmul_config.dest_acc,
                throttle=throttle,
                sections=num_blocks,
                two_row_off=two_row_off,
            ),
            *(
                []
                if row_mop
                else MATMUL_IN1_ALT.for_tiles(
                    formats,
                    matmul_config.dest_acc,
                    math_fidelity,
                    matmul_config.tile_dimensions.in0_tile_r_dim,
                    matmul_config.tile_dimensions.in0_tile_c_dim,
                    matmul_config.tile_dimensions.in1_tile_r_dim,
                    matmul_config.tile_dimensions.in1_tile_c_dim,
                )
            ),
            MATMUL_PACK_BLOCK(
                matmul_pack_form(
                    formats,
                    matmul_config.dest_sync,
                    math_fidelity,
                    matmul_config.tile_dimensions.rt_dim,
                    matmul_config.tile_dimensions.ct_dim,
                    matmul_config.tile_dimensions.kt_dim,
                    matmul_config.tile_dimensions.in0_tile_r_dim,
                    matmul_config.tile_dimensions.in1_tile_c_dim,
                    throttle,
                    dense_pages=True,
                )
            ),
            MATMUL_MAIN_ROW_MOP(row_mop),
            MATMUL_MATH_HARNESS(),
            *MATMUL_IN1_ALT.for_tiles(
                formats,
                matmul_config.dest_acc,
                math_fidelity,
                matmul_config.tile_dimensions.in0_tile_r_dim,
                matmul_config.tile_dimensions.in0_tile_c_dim,
                matmul_config.tile_dimensions.in1_tile_r_dim,
                matmul_config.tile_dimensions.in1_tile_c_dim,
            ),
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
        uses_pack_api_shim=True,
    )

    configuration.run(perf_report)
