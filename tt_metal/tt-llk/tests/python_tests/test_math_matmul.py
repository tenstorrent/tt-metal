# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from itertools import chain, product

import pytest
import torch
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    FACE_DIM,
    TILE_DIM,
    MatmulGolden,
    TransposeGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    ALL_MATH_FIDELITIES,
    DEST_ACC_MODES,
    DestAccumulation,
    DestSync,
    MathFidelity,
    PerfRunType,
    StochasticRounding,
    Transpose,
    format_dict,
)
from helpers.logger import logger
from helpers.matmul_sweep import (
    MATMUL_CONFIG_AXES,
    MATMUL_TILE_SHAPE_PAIRS,
    MATMUL_TINY_IN0_PAIRS,
    ODD_REUSE_KT_DIMS,
    ODD_REUSE_RT_CT,
    MatmulConfig,
    generate_face_layout_config_sweep,
    generate_tile_dims,
    matmul_config_columns,
    matmul_config_from_axes,
    matmul_pack_form,
    sweep_matmul,
    sweep_matmul_tile_shape_pairs,
    sweep_tiny_tiles_matmul,
)
from helpers.param_config import (
    DEST_SYNC_TILE_LIMITS,
    flat_axes,
    input_output_formats,
    parametrize,
)
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import convert_to_l1_view, generate_face_matmul_data
from helpers.test_config import TestConfig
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
    MATMUL_PACK_BLOCK,
    MATMUL_PHASE_ELIDE,
    MATMUL_REUSE_DIR,
    MATMUL_ROW_END_FOLD,
    MATMUL_STREAM_NARROW,
    MATMUL_STREAM_Z,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    PARTIAL_FACE,
    PERF_RUN_TYPE,
    STOCHASTIC_ROUNDING,
    THROTTLE_LEVEL,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
    UNPACK_TRANS_WITHIN_FACE,
    matmul_keyed_cell,
    matmul_main_form,
    matmul_two_row_off,
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test

MATMUL_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float32,
    ]
)
DEST_SYNC_MODES = [DestSync.Half, DestSync.Full]
# Every id is main's; the block keys of the Blackhole forms make one ELF per keyed build (28398 against main's 112), so one keyed
# build in this many keeps them and the other ids run main's form (helpers/test_variant_parameters.py matmul_keyed_cell).
MATH_MATMUL_KEYED_STRIDE = 128
STOCHASTIC_ROUNDING_MODES = [StochasticRounding.No]
MATMUL_COMBINATIONS = sweep_matmul(
    MATMUL_FORMATS,
    DEST_ACC_MODES,
    STOCHASTIC_ROUNDING_MODES,
    DEST_SYNC_MODES,
    math_matmul=True,
)
TINY_TILES_MATMUL_COMBINATIONS = sweep_tiny_tiles_matmul(
    MATMUL_FORMATS,
    DEST_ACC_MODES,
    STOCHASTIC_ROUNDING_MODES,
    DEST_SYNC_MODES,
    math_matmul=True,
)

# Explicit in0 x in1 tile-shape pairs on top of the tiny-tile sweep (see MATMUL_TILE_SHAPE_PAIRS),
# and tiny in0 with more than one K tile.
TINY_TILES_MATMUL_COMBINATIONS += sweep_matmul_tile_shape_pairs(
    MATMUL_FORMATS, DEST_ACC_MODES, MATMUL_TILE_SHAPE_PAIRS
) + sweep_matmul_tile_shape_pairs(
    MATMUL_FORMATS, DEST_ACC_MODES, MATMUL_TINY_IN0_PAIRS, kt_dims=(2,)
)


def representative_tiny_tile_combinations():
    """One tiny-tile config per distinct set of inputs the throttle dispatch can see.

    _llk_math_matmul_init_ picks between the throttled and the unthrottled MOP on tile geometry
    alone, and on the fallback it issues the same matmul_configure_mop call the level-0 branch
    issues, then takes the same execute path. Every rt_dim/ct_dim shape is therefore already
    covered by the throttle-0 sweep below; repeating all of them at a throttled level only
    re-tests the same dispatch decision. Keep one config per (geometry, formats, dest mode).
    """
    representatives = {}
    for config in TINY_TILES_MATMUL_COMBINATIONS:
        tile_dims = config.tile_dimensions
        dispatch_key = (
            tile_dims.in0_tile_r_dim,
            tile_dims.in0_tile_c_dim,
            tile_dims.in1_tile_r_dim,
            tile_dims.in1_tile_c_dim,
            config.formats.input_format,
            config.formats.output_format,
            config.dest_acc,
            config.dest_sync,
        )
        representatives.setdefault(dispatch_key, config)
    return list(representatives.values())


TINY_TILES_THROTTLE_COMBINATIONS = representative_tiny_tile_combinations()

# Tiny tiles take the unthrottled MOP fallback at both levels below, so neither runs a throttled
# MOP on them; TINY_TILE_HIGH_THROTTLE runs throttled only in the full-tile odd-reuse cases.
# Throttle level standing in for 1-3.
TINY_TILE_LOW_THROTTLE = 1
# Throttle level standing in for 4-5. MM_THROTTLE_MAX in tt_metal/hw/inc/api/compute/matmul.h is 5.
TINY_TILE_HIGH_THROTTLE = 5


def tiny_tile_high_throttle_params():
    """Tiny tiles at throttle 4 and 5 with high fidelity: init falls back to the unthrottled MOP,
    and the execute path must then not drive the fidelity phases itself."""
    by_in0_r_dim = {}
    for config in TINY_TILES_MATMUL_COMBINATIONS:
        if (
            config.formats.input_format == DataFormat.Float16_b
            and config.formats.output_format == DataFormat.Float16_b
            and config.dest_acc == DestAccumulation.No
            and config.dest_sync == DestSync.Half
        ):
            by_in0_r_dim.setdefault(config.tile_dimensions.in0_tile_r_dim, []).append(
                config
            )
    params = []
    for in0_r_dim, configs in sorted(by_in0_r_dim.items()):
        configs.sort(key=lambda c: c.tile_dimensions.ct_dim)
        for config in (configs[0], configs[-1]):
            for fidelity, throttle in product(
                (MathFidelity.HiFi2, MathFidelity.HiFi4), (4, 5)
            ):
                params.append(
                    pytest.param(
                        fidelity,
                        config,
                        throttle,
                        id=f"tiny-r{in0_r_dim}-ct{config.tile_dimensions.ct_dim}-{fidelity.name}-throttle{throttle}",
                    )
                )
    return params


# One run per tile (LoFi and HiFi4 at throttle 0) and one run per fidelity phase (HiFi4 at 5).
ODD_REUSE_FIDELITY_THROTTLE = (
    (MathFidelity.LoFi, 0),
    (MathFidelity.HiFi4, 0),
    (MathFidelity.HiFi4, TINY_TILE_HIGH_THROTTLE),
)


def odd_reuse_matmul_configs():
    fmt = next(
        f
        for f in MATMUL_FORMATS
        if f.input_format == DataFormat.Float16_b
        and f.output_format == DataFormat.Float16_b
    )
    face_layout = generate_face_layout_config_sweep(math_matmul=True)[0]
    return [
        MatmulConfig(
            tile_dimensions=generate_tile_dims(
                (
                    [rt_dim * TILE_DIM, kt_dim * TILE_DIM],
                    [kt_dim * TILE_DIM, ct_dim * TILE_DIM],
                )
            ),
            face_layout_config=face_layout,
            formats=fmt,
            stochastic_rnd=StochasticRounding.No,
            dst_index=0,
            dest_sync=DestSync.Full,
            dest_acc=DestAccumulation.No,
        )
        for rt_dim, ct_dim in ODD_REUSE_RT_CT
        for kt_dim in ODD_REUSE_KT_DIMS
    ]


def _rows(fidelity_throttles, configs, row_mop=False):
    """(math_fidelity, *MATMUL_CONFIG_AXES, throttle, row_mop) rows, one per config and (fidelity, throttle)."""
    return (
        (fidelity, *matmul_config_columns(config), throttle, row_mop)
        for config in configs
        for fidelity, throttle in fidelity_throttles
    )


def _all_fidelities(throttles):
    return [(f, t) for f in ALL_MATH_FIDELITIES for t in throttles]


ALL_TEST_PARAMS = list(
    chain(
        # Regular matmul with all throttle levels
        _rows(_all_fidelities([1, 2, 3, 4, 5]), MATMUL_COMBINATIONS),
        # Tiny tiles at throttle 0: the full sweep, unchanged.
        _rows(_all_fidelities([0]), TINY_TILES_MATMUL_COMBINATIONS),
        # Tiny tiles at a throttled level <= 3: the fallback to the unthrottled MOP is taken
        # at every fidelity.
        _rows(
            _all_fidelities([TINY_TILE_LOW_THROTTLE]), TINY_TILES_THROTTLE_COMBINATIONS
        ),
        # Tiny tiles above level 3 at LoFi; high fidelity is covered by
        # test_math_matmul_tiny_tile_high_throttle.
        _rows(
            [(MathFidelity.LoFi, TINY_TILE_HIGH_THROTTLE)],
            TINY_TILES_THROTTLE_COMBINATIONS,
        ),
        # Odd t_dim on the full-dest blocks the sweep cannot reach.
        _rows(ODD_REUSE_FIDELITY_THROTTLE, odd_reuse_matmul_configs()),
        # Blackhole row MOP at throttle 0 over the full sweep, bit-exact vs the per-tile MOP.
        _rows(_all_fidelities([0]), MATMUL_COMBINATIONS, row_mop=True),
    )
)


@pytest.mark.nightly
@parametrize(
    **flat_axes(
        ("math_fidelity", *MATMUL_CONFIG_AXES, "throttle", "row_mop"),
        ALL_TEST_PARAMS,
    )
)
def test_math_matmul(
    math_fidelity,
    formats,
    dest_acc,
    dest_sync,
    stochastic_rnd,
    dst_index,
    input_tile_dimensions,
    ct_dim,
    rt_dim,
    kt_dim,
    unpack_transpose_faces,
    throttle,
    row_mop,
):
    if row_mop and get_chip_architecture() == ChipArchitecture.WORMHOLE:
        pytest.skip("The row MOP is Blackhole only")
    matmul_config = matmul_config_from_axes(
        formats,
        dest_acc,
        dest_sync,
        stochastic_rnd,
        dst_index,
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        unpack_transpose_faces,
    )
    run_math_matmul(math_fidelity, matmul_config, throttle, row_mop)


@pytest.mark.parametrize(
    "math_fidelity,matmul_config,throttle", tiny_tile_high_throttle_params()
)
def test_math_matmul_tiny_tile_high_throttle(
    math_fidelity,
    matmul_config,
    throttle,
):
    run_math_matmul(math_fidelity, matmul_config, throttle, False)


# Tiny in0 blocks with rt_dim > ct_dim on the default row form with the row end fold (F192): matmul_configure_mop_rows_tiny must end a reuse_b row on a MVMUL that
# frees the held source when row_end_fold is set; without it the call hangs. Same smoke/nightly marker as the neighbouring tiny cells.
TINY_ROWS_COMBINATIONS = sweep_matmul_tile_shape_pairs(
    MATMUL_FORMATS,
    DEST_ACC_MODES,
    MATMUL_TINY_IN0_PAIRS,
    ct_dims=(1,),
    kt_dims=(1,),
    rt_dims=(2,),
)


@pytest.mark.nightly
@parametrize(
    **flat_axes(
        ("math_fidelity", *MATMUL_CONFIG_AXES),
        [
            (fidelity, *matmul_config_columns(config))
            for config in TINY_ROWS_COMBINATIONS
            for fidelity in ALL_MATH_FIDELITIES
        ],
    )
)
def test_math_matmul_tiny_rows(
    math_fidelity,
    formats,
    dest_acc,
    dest_sync,
    stochastic_rnd,
    dst_index,
    input_tile_dimensions,
    ct_dim,
    rt_dim,
    kt_dim,
    unpack_transpose_faces,
):
    if get_chip_architecture() == ChipArchitecture.WORMHOLE:
        pytest.skip("The row form is Blackhole only")
    matmul_config = matmul_config_from_axes(
        formats,
        dest_acc,
        dest_sync,
        stochastic_rnd,
        dst_index,
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        unpack_transpose_faces,
    )
    run_math_matmul(math_fidelity, matmul_config, 0, False, tiny_rows=True)


def run_math_matmul(
    math_fidelity,
    matmul_config,
    throttle,
    row_mop,
    tiny_rows=False,
):
    formats = matmul_config.formats
    in0_dimensions = matmul_config.tile_dimensions.in0_dimensions
    in1_dimensions = matmul_config.tile_dimensions.in1_dimensions
    in0_tile_r_dim = matmul_config.tile_dimensions.in0_tile_r_dim
    in0_tile_c_dim = matmul_config.tile_dimensions.in0_tile_c_dim
    in1_tile_r_dim = matmul_config.tile_dimensions.in1_tile_r_dim
    in1_tile_c_dim = matmul_config.tile_dimensions.in1_tile_c_dim
    transpose = matmul_config.face_layout_config.unpack_transpose_faces
    tile_cnt_in1 = matmul_config.tile_dimensions.tile_cnt_in1
    num_faces_in0 = matmul_config.face_layout_config.num_faces_in0
    num_faces_in1 = matmul_config.face_layout_config.num_faces_in1
    num_faces = matmul_config.face_layout_config.num_faces

    torch_format = format_dict[formats.output_format]

    in0 = generate_face_matmul_data(
        num_faces=num_faces_in0,
        stimuli_format=formats.input_format,
        input_dimensions=in0_dimensions,  # This will generate the right number of tiles
        wide_tile=in0_tile_c_dim > FACE_DIM,
        face_r_dim=(
            matmul_config.tile_dimensions.in0_tile_r_dim
            if matmul_config.tile_dimensions.in0_tile_r_dim < 16
            else FACE_DIM
        ),
    )

    in1 = generate_face_matmul_data(
        num_faces=num_faces_in1,
        stimuli_format=formats.input_format,
        input_dimensions=in1_dimensions,  # This will generate the right number of tiles
        wide_tile=in1_tile_c_dim > FACE_DIM,
    )

    in1_golden = in1
    if transpose == Transpose.Yes:
        t_matrix = get_golden_generator(TransposeGolden)

        in1_golden = t_matrix.transpose_faces_multi_tile(
            in1,
            formats.input_format,
            num_tiles=tile_cnt_in1,
            tilize=True,
            input_dimensions=in1_dimensions,
        )
        in1_golden = t_matrix.transpose_within_faces_multi_tile(
            in1_golden,
            formats.input_format,
            num_tiles=tile_cnt_in1,
            untilize=True,
            input_dimensions=in1_dimensions,
        )

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        in0,
        in1_golden,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=in0_dimensions,
        input_B_dimensions=in1_dimensions,
        tilize=True,  # Golden cannot model FPU strided for tilized data computation, so we tilize output after computation
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
    )

    tilized_in0 = tilize_block(
        in0, dimensions=in0_dimensions, stimuli_format=formats.input_format
    )
    tilized_in1 = tilize_block(
        in1, dimensions=in1_dimensions, stimuli_format=formats.input_format
    )
    tilized_in0_l1_view = convert_to_l1_view(
        tilized_in0, in0_dimensions, tile_dimensions=[in0_tile_r_dim, in0_tile_c_dim]
    )
    tilized_in1_l1_view = convert_to_l1_view(
        tilized_in1, in1_dimensions, tile_dimensions=[in1_tile_r_dim, in1_tile_c_dim]
    )

    # Matmul sweep shapes deliberately fit one destination section. Repeat the
    # complete matmul block four times so the same test also validates section
    # hand-off without changing the operation's RT/CT/KT contract.
    #
    # SyncFull + 16-bit dest (dest_acc=No) holds 16 tiles. Pack CLR_ALL after a
    # tiny-tile section whose dest window straddles the half-sync boundary
    # leaves packer dest addressing stuck at that tile on the next section
    # (1x32 through 16x32). Skip the 4-block handoff for those windows;
    # restore num_blocks=4 after #53500. Windows that stay in one half,
    # SyncHalf, dest_acc=Yes, and full 32x32 tiles still cover the handoff.
    num_tiles_in_block = matmul_config.tile_dimensions.tile_cnt
    dst_index = matmul_config.dst_index
    half_dest_tiles = DEST_SYNC_TILE_LIMITS[DestSync.Half]
    dest_straddles_half = (
        matmul_config.dest_sync == DestSync.Full
        and matmul_config.dest_acc == DestAccumulation.No
        and matmul_config.tile_dimensions.in0_tile_r_dim < TILE_DIM
        and dst_index < half_dest_tiles < dst_index + num_tiles_in_block
    )
    if dest_straddles_half:
        logger.warning(
            "Skipping 4-block dest section handoff for tiny-tile matmul "
            "(dst_index={}, num_tiles_in_block={}); restore num_blocks=4 after #53500",
            dst_index,
            num_tiles_in_block,
        )
    num_blocks = 1 if dest_straddles_half else 4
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

    def make_config(mop_per_row):
        templates = [
            STOCHASTIC_ROUNDING(matmul_config.stochastic_rnd),
            MATH_FIDELITY(math_fidelity),
            *MATMUL_PHASE_ELIDE.for_block(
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
            ),
            THROTTLE_LEVEL(throttle),
            DEST_SYNC(matmul_config.dest_sync),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
            *MATMUL_STREAM_NARROW.for_block(
                formats,
                matmul_config.dest_acc,
                matmul_config.dest_sync,
                matmul_config.tile_dimensions.ct_dim,
                matmul_config.tile_dimensions.rt_dim,
                matmul_config.tile_dimensions.in0_tile_r_dim,
                math_fidelity=math_fidelity,
            ),
            *MATMUL_REUSE_DIR.for_block(
                formats,
                math_fidelity,
                matmul_config.tile_dimensions.ct_dim,
                matmul_config.tile_dimensions.rt_dim,
                matmul_config.dest_sync,
                two_row_off,
            ),
            *MATMUL_STREAM_Z.for_block(
                formats,
                matmul_config.dest_acc,
                matmul_config.dest_sync,
                matmul_config.tile_dimensions.ct_dim,
                matmul_config.tile_dimensions.rt_dim,
                matmul_config.tile_dimensions.in0_tile_r_dim,
                math_fidelity=math_fidelity,
                in1_faces=matmul_config.face_layout_config.num_faces_in1,
                in1_partial=matmul_config.face_layout_config.partial_face_in1,
                kt_dim=matmul_config.tile_dimensions.kt_dim,
                throttle=throttle,
                two_row_off=two_row_off,
            ),
            *k_loop,
            *MATMUL_ROW_END_FOLD.for_block(
                matmul_config.tile_dimensions.ct_dim,
                matmul_config.tile_dimensions.rt_dim,
            ),
            *MATMUL_FORM_KEYS.for_block(
                formats,
                matmul_config.tile_dimensions.kt_dim,
                matmul_config.tile_dimensions.ct_dim,
                matmul_config.tile_dimensions.rt_dim,
                math_fidelity=math_fidelity,
                dest_sync=matmul_config.dest_sync,
                dest_acc=matmul_config.dest_acc,
                two_row_off=two_row_off,
            ),
            *MATMUL_IN1_ALT.for_tiles(
                formats,
                matmul_config.dest_acc,
                math_fidelity,
                matmul_config.tile_dimensions.in0_tile_r_dim,
                matmul_config.tile_dimensions.in0_tile_c_dim,
                matmul_config.tile_dimensions.in1_tile_r_dim,
                matmul_config.tile_dimensions.in1_tile_c_dim,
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
                )
            ),
            MATMUL_MAIN_ROW_MOP(mop_per_row),
        ]
        # main's form has main's unpack mask of 8 tiles: a row of more tiles (full sync, ct_dim 9 to 12) keeps its block keys
        if max(
            matmul_config.tile_dimensions.ct_dim, matmul_config.tile_dimensions.rt_dim
        ) <= 8 and not matmul_keyed_cell(
            formats, matmul_config.dest_acc, templates, MATH_MATMUL_KEYED_STRIDE
        ):
            templates = matmul_main_form(templates)
        return TestConfig(
            "sources/math_matmul_test.cpp",
            formats,
            templates=templates,
            runtimes=[
                TILE_COUNT(matmul_config.tile_dimensions.tile_cnt),
                NUM_BLOCKS(num_blocks),
                LOOP_FACTOR(1),
                NUM_TILES_IN_BLOCK(num_tiles_in_block),
                NUM_FACES(num_faces, num_faces_in0, num_faces_in1),
                UNPACK_TRANS_FACES(transpose),
                UNPACK_TRANS_WITHIN_FACE(transpose),
                PARTIAL_FACE(
                    partial_a=matmul_config.face_layout_config.partial_face_in0,
                    partial_face_pack=matmul_config.face_layout_config.partial_face_pack,
                    partial_b=matmul_config.face_layout_config.partial_face_in1,
                    partial_face_math=matmul_config.face_layout_config.partial_face_math,
                ),
                CRK_TILE_DIMM(
                    matmul_config.tile_dimensions.ct_dim,
                    matmul_config.tile_dimensions.rt_dim,
                    matmul_config.tile_dimensions.kt_dim,
                ),
                IN_TILE_DIMS(
                    matmul_config.tile_dimensions.in0_tile_r_dim,
                    matmul_config.tile_dimensions.in0_tile_c_dim,
                    matmul_config.tile_dimensions.in1_tile_r_dim,
                    matmul_config.tile_dimensions.in1_tile_c_dim,
                ),
                DEST_INDEX(dst_index),
            ],
            variant_stimuli=StimuliConfig(
                tilized_in0_l1_view.flatten(),
                formats.input_format,
                tilized_in1_l1_view.flatten(),
                formats.input_format,
                formats.output_format,
                tile_count_A=matmul_config.tile_dimensions.tile_cnt_in0,
                tile_count_B=matmul_config.tile_dimensions.tile_cnt_in1,
                tile_count_res=matmul_config.tile_dimensions.tile_cnt * num_blocks,
            ),
            dest_acc=matmul_config.dest_acc,
        )

    configuration = make_config(row_mop)
    if row_mop:
        # The row MOP must match the per-tile MOP bit for bit; the golden tolerance alone would
        # pass a result missing fidelity phases. Build both first: compile-producer skips at run().
        per_tile = make_config(False)
        configuration.prepare()
        per_tile.prepare()
    res_from_L1 = configuration.run().result

    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)
    if row_mop:
        per_tile_tensor = torch.tensor(per_tile.run().result, dtype=torch_format)
        bits = torch.int32 if torch_format == torch.float32 else torch.int16
        n_diff = int((res_tensor.view(bits) != per_tile_tensor.view(bits)).sum())
        assert (
            n_diff == 0
        ), f"Row MOP differs from the per-tile MOP in {n_diff} elements"

    # Convert golden tensor to L1 memory view for comparison
    golden_tensor = convert_to_l1_view(
        golden_tensor,
        (in0_dimensions[0], in1_dimensions[1]),
        tile_dimensions=[in0_tile_r_dim, in1_tile_c_dim],
    )
    golden_tensor = golden_tensor.repeat(num_blocks)

    assert len(res_from_L1) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"

    if num_faces < 4:
        num_elements_per_tile = in0_tile_r_dim * in1_tile_c_dim
        tile_cnt = matmul_config.tile_dimensions.output_tile_cnt * num_blocks

        # Compare each tile separately
        TILE_R_DIM, TILE_C_DIM = 32, 32
        for i in range(tile_cnt):
            start = i * (TILE_R_DIM * TILE_C_DIM)
            assert passed_test(
                golden_tensor[
                    start : start + num_elements_per_tile
                ],  # Only compare active faces in this tile
                res_tensor[
                    start : start + num_elements_per_tile
                ],  # Only compare active faces in this tile
                formats.output_format,
            ), f"Assert on tile {i}/{tile_cnt} against golden failed"
    else:
        assert passed_test(
            golden_tensor, res_tensor, formats.output_format
        ), "Assert against golden failed"
