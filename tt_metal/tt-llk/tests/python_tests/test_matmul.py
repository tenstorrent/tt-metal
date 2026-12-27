# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from itertools import chain, product
from typing import List

import pytest
import torch
from conftest import blackhole_only
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.device import BootMode
from helpers.format_config import DataFormat, FormatConfig, is_dest_acc_needed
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
    generate_matmul_dimension_combinations,
    generate_tile_dims,
    matmul_config_columns,
    matmul_config_from_axes,
    matmul_fits_l1,
    matmul_tile_count,
    sweep_matmul,
    sweep_matmul_tile_shape_pairs,
    sweep_tiny_tiles_matmul,
)
from helpers.param_config import (
    DEST_SYNC_TILE_LIMITS,
    flat_axes,
    input_output_formats,
    max_dest_tiles,
    parametrize,
)
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (
    StimuliSpec,
    convert_to_l1_view,
    generate_face_matmul_data,
    generate_stimuli,
)
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_INDEX,
    DEST_SYNC,
    IN_TILE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATMUL_KERNEL_BROADCAST,
    MATMUL_ROW_MOP,
    MATMUL_UNPACK_RECONFIG,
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
)
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test


def generate_format_aware_matmul_combinations(
    formats_list: List[FormatConfig],
    dest_acc_modes: List[DestAccumulation],
):
    """
    Generate matmul dimension combinations for multiple tiles.

    Rules:
    1. Format outliers (Float16_b->Float16, Bfp8_b->Float16) MUST use dest_acc=Yes
    2. Running matmul tests on DestSync.Half, max tile count is 8
    3. When dest_acc=Yes: max 4 tiles (32-bit dest register)
    4. When dest_acc=No: max 8 tiles (16-bit dest register)

    Returns: List of (formats, dest_acc, ct_dim, rt_dim, kt_dim) tuples
    """
    combinations = []

    for fmt in formats_list:
        for dest_acc in dest_acc_modes:
            max_tiles = max_dest_tiles(
                dest_acc == DestAccumulation.Yes or is_dest_acc_needed(fmt)
            )
            dimensions_list = generate_matmul_dimension_combinations(max_tiles)
            combinations.extend(
                [
                    (
                        fmt,
                        dest_acc,
                        input_B_dims[1] // TILE_DIM,
                        input_A_dims[0] // TILE_DIM,
                        input_A_dims[1] // TILE_DIM,
                    )
                    for input_A_dims, input_B_dims in dimensions_list
                ]
            )

    return combinations


# Generate format-aware combinations
MATMUL_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Float32, DataFormat.Bfp8_b]
)

ALL_MATMUL_COMBINATIONS = generate_format_aware_matmul_combinations(
    MATMUL_FORMATS, DEST_ACC_MODES
)


MATMUL_AXIS_NAMES = ("formats", "dest_acc", "ct_dim", "rt_dim", "kt_dim")


@parametrize(
    math_fidelity=ALL_MATH_FIDELITIES,
    **flat_axes(MATMUL_AXIS_NAMES, ALL_MATMUL_COMBINATIONS),
)
# Note: this test is used to test boot modes, that is why it has them piped as default arguments to the test itself
def test_matmul(
    math_fidelity,
    formats,
    dest_acc,
    ct_dim,
    rt_dim,
    kt_dim,
    boot_mode=BootMode.DEFAULT,
):
    torch_format = format_dict[formats.output_format]

    # A, B and the result are addressed through their real L1 buffers
    if not matmul_fits_l1(formats, rt_dim, ct_dim, kt_dim):
        pytest.skip(f"matmul {rt_dim}x{ct_dim}x{kt_dim} does not fit in L1")

    input_A_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    input_B_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]

    sfpu_false_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=sfpu_false_spec,
        spec_B=sfpu_false_spec,
    )

    # Calculate all matmul dimensions using helper function
    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        src_A,
        src_B,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        # Golden cannot model FPU strided for tilized data computation, so we tilize output after computation
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
    )

    if formats.input_format != DataFormat.Bfp8_b:
        tilized_A = tilize_block(
            src_A, dimensions=input_A_dimensions, stimuli_format=formats.input_format
        )
        tilized_B = tilize_block(
            src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format
        )
    else:
        # BFP8 format requires special handling for tilization
        tilized_A = src_A
        tilized_B = src_B

    # Parameters with one value per variant are templates.
    configuration = TestConfig(
        "sources/matmul_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(DestSync.Half),
            THROTTLE_LEVEL(),
            MATMUL_ROW_MOP(),
            LOOP_FACTOR(1),
            UNPACK_TRANS_FACES(Transpose.No),
            NUM_FACES(),
            DEST_INDEX(),
            PARTIAL_FACE(),
            IN_TILE_DIMS(),
            NUM_BLOCKS(),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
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
            tilized_A.flatten(),
            formats.input_format,
            tilized_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=matmul_dims.output_tile_cnt,
        ),
        dest_acc=dest_acc,
        boot_mode=boot_mode,
    )

    res_from_L1 = configuration.run().result

    assert len(res_from_L1) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"

    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"


# ---------------------------------------------------------------------------
# test_math_matmul: dest index, tiny tiles, partial faces, throttle, blocks and the
# Blackhole row MOP.
# ---------------------------------------------------------------------------

MATH_MATMUL_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float32,
    ]
)
DEST_SYNC_MODES = [DestSync.Half, DestSync.Full]
STOCHASTIC_ROUNDING_MODES = [StochasticRounding.No]
MATH_MATMUL_COMBINATIONS = sweep_matmul(
    MATH_MATMUL_FORMATS,
    DEST_ACC_MODES,
    STOCHASTIC_ROUNDING_MODES,
    DEST_SYNC_MODES,
    math_matmul=True,
)
TINY_TILES_MATMUL_COMBINATIONS = sweep_tiny_tiles_matmul(
    MATH_MATMUL_FORMATS,
    DEST_ACC_MODES,
    STOCHASTIC_ROUNDING_MODES,
    DEST_SYNC_MODES,
    math_matmul=True,
)

# Explicit in0 x in1 tile-shape pairs on top of the tiny-tile sweep (see MATMUL_TILE_SHAPE_PAIRS),
# and tiny in0 with more than one K tile.
TINY_TILES_MATMUL_COMBINATIONS += sweep_matmul_tile_shape_pairs(
    MATH_MATMUL_FORMATS, DEST_ACC_MODES, MATMUL_TILE_SHAPE_PAIRS
) + sweep_matmul_tile_shape_pairs(
    MATH_MATMUL_FORMATS, DEST_ACC_MODES, MATMUL_TINY_IN0_PAIRS, kt_dims=(2,)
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


# One run per tile (LoFi, HiFi2, and HiFi4 at throttle 0) and one run per fidelity phase (HiFi4 at 5).
ODD_REUSE_FIDELITY_THROTTLE = (
    (MathFidelity.LoFi, 0),
    (MathFidelity.HiFi2, 0),
    (MathFidelity.HiFi4, 0),
    (MathFidelity.HiFi4, TINY_TILE_HIGH_THROTTLE),
)


def odd_reuse_matmul_configs():
    fmt = next(
        f
        for f in MATH_MATMUL_FORMATS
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
        _rows(_all_fidelities([1, 2, 3, 4, 5]), MATH_MATMUL_COMBINATIONS),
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
        _rows(_all_fidelities([0]), MATH_MATMUL_COMBINATIONS, row_mop=True),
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


def run_math_matmul(
    math_fidelity,
    matmul_config,
    throttle,
    row_mop,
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
    num_tiles_in_block = matmul_config.tile_dimensions.output_tile_cnt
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

    def make_config(mop_per_row):
        return TestConfig(
            "sources/matmul_test.cpp",
            formats,
            templates=[
                STOCHASTIC_ROUNDING(matmul_config.stochastic_rnd),
                MATH_FIDELITY(math_fidelity),
                THROTTLE_LEVEL(throttle),
                MATMUL_ROW_MOP(mop_per_row),
                DEST_SYNC(matmul_config.dest_sync),
                PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
                LOOP_FACTOR(1),
                NUM_BLOCKS(num_blocks),
                NUM_FACES(num_faces, num_faces_in0, num_faces_in1),
                UNPACK_TRANS_FACES(transpose),
                PARTIAL_FACE(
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
                DEST_INDEX(dst_index),
            ],
            runtimes=[
                TILE_COUNT(
                    matmul_tile_count(
                        matmul_config.tile_dimensions.rt_dim,
                        matmul_config.tile_dimensions.ct_dim,
                        matmul_config.tile_dimensions.kt_dim,
                        num_blocks,
                    )
                ),
                NUM_TILES_IN_BLOCK(num_tiles_in_block),
                UNPACK_TRANS_WITHIN_FACE(transpose),
                CRK_TILE_DIMM(
                    matmul_config.tile_dimensions.ct_dim,
                    matmul_config.tile_dimensions.rt_dim,
                    matmul_config.tile_dimensions.kt_dim,
                ),
            ],
            variant_stimuli=StimuliConfig(
                tilized_in0_l1_view.flatten(),
                formats.input_format,
                tilized_in1_l1_view.flatten(),
                formats.input_format,
                formats.output_format,
                tile_count_A=matmul_config.tile_dimensions.tile_cnt_in0,
                tile_count_B=matmul_config.tile_dimensions.tile_cnt_in1,
                tile_count_res=matmul_config.tile_dimensions.output_tile_cnt
                * num_blocks,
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


# ---------------------------------------------------------------------------
# Blackhole unpack CFGSHIFTMASK / kernel-broadcast targeted functional tests.
# ---------------------------------------------------------------------------

SYNCFULL_BFP8_NON_REUSE_A_FORMATS = [
    f
    for f in input_output_formats([DataFormat.Bfp8_b, DataFormat.Float16_b])
    if f.input_format == DataFormat.Bfp8_b
]


@blackhole_only
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    formats=SYNCFULL_BFP8_NON_REUSE_A_FORMATS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    dims=[(1, 4, 3), (2, 3, 2)],
)
def test_matmul_syncfull_bfp8_non_reuse_a(math_fidelity, formats, dest_acc, dims):
    """SyncFull Bfp8_b with rt_dim > ct_dim (!reuse_a) and kt_dim >= 2.

    Exercises the !reuse_a CFGSHIFTMASK path that steps SrcB by KT_DIM * TILE_SIZE_B.
    """
    ct_dim, rt_dim, kt_dim = dims
    torch_format = format_dict[formats.output_format]
    input_A_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    input_B_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]

    spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=spec,
        spec_B=spec,
    )
    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        src_A,
        src_B,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
    )

    configuration = TestConfig(
        "sources/matmul_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(DestSync.Full),
            THROTTLE_LEVEL(),
            MATMUL_ROW_MOP(),
            LOOP_FACTOR(1),
            UNPACK_TRANS_FACES(Transpose.No),
            NUM_FACES(),
            DEST_INDEX(),
            PARTIAL_FACE(),
            IN_TILE_DIMS(),
            NUM_BLOCKS(),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
        ],
        runtimes=[
            TILE_COUNT(matmul_tile_count(rt_dim, ct_dim, kt_dim)),
            UNPACK_TRANS_WITHIN_FACE(Transpose.No),
            NUM_TILES_IN_BLOCK(rt_dim * ct_dim),
            CRK_TILE_DIMM(ct_dim, rt_dim, kt_dim),
        ],
        variant_stimuli=StimuliConfig(
            src_A.flatten(),
            formats.input_format,
            src_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=matmul_dims.output_tile_cnt,
        ),
        dest_acc=dest_acc,
    )

    res_from_L1 = configuration.run().result
    assert len(res_from_L1) == len(golden_tensor)
    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)
    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "SyncFull Bfp8_b !reuse_a matmul mismatch against golden"


@blackhole_only
@parametrize(
    formats=[
        input_output_formats([DataFormat.Bfp8_b])[0],
        input_output_formats([DataFormat.Float16_b])[0],
    ],
    dims=[(16, 1, 2), (1, 16, 2)],
)
def test_matmul_syncfull_wide_ctx1(formats, dims):
    """SyncFull with >8 streamed tiles (ct=16 or rt=16) and kt_dim=2 exercises context-1 mask bits 8..15 (0xffff)."""
    ct_dim, rt_dim, kt_dim = dims
    torch_format = format_dict[formats.output_format]
    input_A_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    input_B_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]

    spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=spec,
        spec_B=spec,
    )
    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        src_A,
        src_B,
        formats.output_format,
        MathFidelity.LoFi,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
    )

    if formats.input_format != DataFormat.Bfp8_b:
        tilized_A = tilize_block(
            src_A, dimensions=input_A_dimensions, stimuli_format=formats.input_format
        )
        tilized_B = tilize_block(
            src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format
        )
    else:
        tilized_A = src_A
        tilized_B = src_B

    configuration = TestConfig(
        "sources/matmul_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(MathFidelity.LoFi),
            DEST_SYNC(DestSync.Full),
            THROTTLE_LEVEL(),
            MATMUL_ROW_MOP(),
            LOOP_FACTOR(1),
            UNPACK_TRANS_FACES(Transpose.No),
            NUM_FACES(),
            DEST_INDEX(),
            PARTIAL_FACE(),
            IN_TILE_DIMS(),
            NUM_BLOCKS(),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
        ],
        runtimes=[
            TILE_COUNT(matmul_tile_count(rt_dim, ct_dim, kt_dim)),
            UNPACK_TRANS_WITHIN_FACE(Transpose.No),
            NUM_TILES_IN_BLOCK(rt_dim * ct_dim),
            CRK_TILE_DIMM(ct_dim, rt_dim, kt_dim),
        ],
        variant_stimuli=StimuliConfig(
            tilized_A.flatten(),
            formats.input_format,
            tilized_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=matmul_dims.output_tile_cnt,
        ),
        dest_acc=DestAccumulation.No,
    )

    res_from_L1 = configuration.run().result
    assert len(res_from_L1) == len(golden_tensor)
    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)
    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "SyncFull wide (>8 streamed tiles) context-1 matmul mismatch against golden"


KERNEL_BROADCAST_CASES = [
    # (kb_a, kb_b, ct_dim, rt_dim, kt_dim, in0_tile, in1_tile)
    # reuse_a (ct >= rt), broadcast in1: full 32x32 (replay len 2) and partial in1 16x32 (replay len 8)
    pytest.param(0, 1, 3, 2, 2, (32, 32), (32, 32), id="kb_b1-reuse_a-full"),
    pytest.param(0, 1, 3, 2, 2, (32, 16), (16, 32), id="kb_b1-reuse_a-partial"),
    # !reuse_a (rt > ct), broadcast in0: full 32x32 (replay len 2) and partial in0 16x32 (replay len 8)
    pytest.param(1, 0, 2, 3, 2, (32, 32), (32, 32), id="kb_a1-non_reuse_a-full"),
    pytest.param(1, 0, 2, 3, 2, (16, 32), (32, 32), id="kb_a1-non_reuse_a-partial"),
]


@blackhole_only
@pytest.mark.parametrize(
    "kb_a,kb_b,ct_dim,rt_dim,kt_dim,in0_tile,in1_tile", KERNEL_BROADCAST_CASES
)
@pytest.mark.parametrize("dest_sync", [DestSync.Half, DestSync.Full])
def test_matmul_unpack_kernel_broadcast(
    kb_a, kb_b, ct_dim, rt_dim, kt_dim, in0_tile, in1_tile, dest_sync
):
    """Exercise kernel_broadcast_<a,b>=1 shortened replay buffers across full/partial faces and both contexts."""
    formats = input_output_formats([DataFormat.Float16_b])[0]
    in0_tile_r_dim, in0_tile_c_dim = in0_tile
    in1_tile_r_dim, in1_tile_c_dim = in1_tile
    num_faces_in0 = (in0_tile_r_dim // FACE_DIM) * (in0_tile_c_dim // FACE_DIM)
    num_faces_in1 = (in1_tile_r_dim // FACE_DIM) * (in1_tile_c_dim // FACE_DIM)
    num_faces = (in0_tile_r_dim // FACE_DIM) * (in1_tile_c_dim // FACE_DIM)
    partial_face_in0 = in0_tile_r_dim < TILE_DIM
    partial_face_in1 = in1_tile_r_dim < TILE_DIM
    partial_face_pack = in0_tile_r_dim < TILE_DIM

    in0_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    in1_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]

    in0 = generate_face_matmul_data(
        num_faces=num_faces_in0,
        stimuli_format=formats.input_format,
        input_dimensions=in0_dimensions,
        wide_tile=in0_tile_c_dim > FACE_DIM,
    )
    in1 = generate_face_matmul_data(
        num_faces=num_faces_in1,
        stimuli_format=formats.input_format,
        input_dimensions=in1_dimensions,
        wide_tile=in1_tile_c_dim > FACE_DIM,
    )

    # Golden uses tile [0, 0] broadcast across every tile slot of the broadcast operand,
    # while the L1 buffer keeps distinct random decoy tiles in slots >= 1 to catch any stray address bump.
    in0_golden = in0[:TILE_DIM, :TILE_DIM].repeat(rt_dim, kt_dim) if kb_a == 1 else in0
    in1_golden = in1[:TILE_DIM, :TILE_DIM].repeat(kt_dim, ct_dim) if kb_b == 1 else in1

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        in0_golden,
        in1_golden,
        formats.output_format,
        MathFidelity.LoFi,
        input_A_dimensions=in0_dimensions,
        input_B_dimensions=in1_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
    )

    tilized_in0_l1_view = convert_to_l1_view(
        tilize_block(
            in0, dimensions=in0_dimensions, stimuli_format=formats.input_format
        ),
        in0_dimensions,
        tile_dimensions=[in0_tile_r_dim, in0_tile_c_dim],
    )
    tilized_in1_l1_view = convert_to_l1_view(
        tilize_block(
            in1, dimensions=in1_dimensions, stimuli_format=formats.input_format
        ),
        in1_dimensions,
        tile_dimensions=[in1_tile_r_dim, in1_tile_c_dim],
    )

    configuration = TestConfig(
        "sources/matmul_unpack_cfgshiftmask_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(MathFidelity.LoFi),
            DEST_SYNC(dest_sync),
            MATMUL_KERNEL_BROADCAST(kb_a, kb_b),
            MATMUL_UNPACK_RECONFIG(),
            NUM_FACES(num_faces, num_faces_in0, num_faces_in1),
            PARTIAL_FACE(
                partial_a=partial_face_in0,
                partial_face_pack=partial_face_pack,
                partial_b=partial_face_in1,
                partial_face_math=partial_face_in0,
            ),
            IN_TILE_DIMS(
                in0_tile_r_dim, in0_tile_c_dim, in1_tile_r_dim, in1_tile_c_dim
            ),
        ],
        runtimes=[
            TILE_COUNT(matmul_tile_count(rt_dim, ct_dim, kt_dim)),
            NUM_TILES_IN_BLOCK(rt_dim * ct_dim),
            CRK_TILE_DIMM(ct_dim, rt_dim, kt_dim),
        ],
        variant_stimuli=StimuliConfig(
            tilized_in0_l1_view.flatten(),
            formats.input_format,
            tilized_in1_l1_view.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=rt_dim * kt_dim,
            tile_count_B=kt_dim * ct_dim,
            tile_count_res=rt_dim * ct_dim,
        ),
        dest_acc=DestAccumulation.No,
    )

    res_from_L1 = configuration.run().result
    torch_format = format_dict[formats.output_format]
    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)
    golden_tensor = convert_to_l1_view(
        golden_tensor,
        (in0_dimensions[0], in1_dimensions[1]),
        tile_dimensions=[in0_tile_r_dim, in1_tile_c_dim],
    )
    assert len(res_from_L1) == len(golden_tensor)

    if num_faces < 4:
        num_elements_per_tile = in0_tile_r_dim * in1_tile_c_dim
        tile_cnt = rt_dim * ct_dim
        for i in range(tile_cnt):
            start = i * (TILE_DIM * TILE_DIM)
            assert passed_test(
                golden_tensor[start : start + num_elements_per_tile],
                res_tensor[start : start + num_elements_per_tile],
                formats.output_format,
            ), f"Kernel broadcast matmul mismatch on tile {i}/{tile_cnt}"
    else:
        assert passed_test(
            golden_tensor, res_tensor, formats.output_format
        ), "Kernel broadcast matmul mismatch against golden"


UNPACK_RECONFIG_CASES = [
    # (init_fmt, init_tile_size, run_fmt, dest_acc)
    pytest.param(
        DataFormat.Bfp8_b,
        68,
        DataFormat.Float16_b,
        DestAccumulation.No,
        id="bfp8_to_fp16b",
    ),
    pytest.param(
        DataFormat.Float16_b,
        128,
        DataFormat.Bfp8_b,
        DestAccumulation.No,
        id="fp16b_to_bfp8",
    ),
    pytest.param(
        DataFormat.Bfp8_b,
        68,
        DataFormat.Float32,
        DestAccumulation.Yes,
        id="bfp8_to_fp32",
    ),
]


@blackhole_only
@pytest.mark.parametrize(
    "init_fmt,init_tile_size,run_fmt,dest_acc", UNPACK_RECONFIG_CASES
)
@pytest.mark.parametrize(
    "dims",
    [
        pytest.param((4, 1, 2), id="reuse_a-4x1x2"),
        pytest.param((1, 4, 2), id="non_reuse_a-1x4x2"),
    ],
)
@pytest.mark.parametrize("dest_sync", [DestSync.Half, DestSync.Full])
def test_matmul_unpack_reconfig_after_init(
    init_fmt, init_tile_size, run_fmt, dest_acc, dims, dest_sync
):
    """Regression test for reconfig_data_format between _llk_unpack_AB_matmul_init_ and _llk_unpack_AB_matmul_.

    Matches SDPA matmul_blocks: init runs while the prior op's narrow format (e.g. Bfp8_b) is in
    THCON_SEC0/1_REG0 so CFGSHIFTMASK is selected, then reconfig_data_format switches to the actual
    format (updating TILE_SIZE_A/B). Scratch::val must reflect the post-reconfig stride at execute time.
    """
    ct_dim, rt_dim, kt_dim = dims
    formats = input_output_formats([run_fmt])[0]
    torch_format = format_dict[formats.output_format]
    input_A_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    input_B_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]

    spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=spec,
        spec_B=spec,
    )

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        src_A,
        src_B,
        formats.output_format,
        MathFidelity.LoFi,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
    )

    if formats.input_format != DataFormat.Bfp8_b:
        tilized_A = tilize_block(
            src_A, dimensions=input_A_dimensions, stimuli_format=formats.input_format
        )
        tilized_B = tilize_block(
            src_B, dimensions=input_B_dimensions, stimuli_format=formats.input_format
        )
    else:
        tilized_A = src_A
        tilized_B = src_B

    configuration = TestConfig(
        "sources/matmul_unpack_cfgshiftmask_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(MathFidelity.LoFi),
            DEST_SYNC(dest_sync),
            MATMUL_KERNEL_BROADCAST(0, 0),
            MATMUL_UNPACK_RECONFIG(
                reconfig_after_init=True,
                init_format=init_fmt,
                init_tile_size=init_tile_size,
            ),
            NUM_FACES(),
            PARTIAL_FACE(),
            IN_TILE_DIMS(),
        ],
        runtimes=[
            TILE_COUNT(matmul_tile_count(rt_dim, ct_dim, kt_dim)),
            NUM_TILES_IN_BLOCK(rt_dim * ct_dim),
            CRK_TILE_DIMM(ct_dim, rt_dim, kt_dim),
        ],
        variant_stimuli=StimuliConfig(
            tilized_A.flatten(),
            formats.input_format,
            tilized_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=rt_dim * ct_dim,
        ),
        dest_acc=dest_acc,
    )

    res_from_L1 = configuration.run().result
    assert len(res_from_L1) == len(golden_tensor)
    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)
    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Post-init reconfig_data_format matmul mismatch against golden"


MATH_ZMASK32_CASES = [
    # (dest_sync, ct_dim, rt_dim, kt_dim)
    pytest.param(DestSync.Full, 4, 4, 2, id="full-4x4"),
    pytest.param(DestSync.Full, 8, 2, 2, id="full-8x2"),
    pytest.param(DestSync.Full, 2, 8, 2, id="full-2x8"),
    pytest.param(DestSync.Full, 5, 3, 2, id="full-5x3"),
    pytest.param(DestSync.Full, 16, 1, 2, id="full-16x1"),
    pytest.param(DestSync.Full, 1, 16, 2, id="full-1x16"),
    pytest.param(DestSync.Half, 2, 1, 2, id="half-2x1"),
    pytest.param(DestSync.Half, 1, 2, 2, id="half-1x2"),
    pytest.param(DestSync.Half, 2, 2, 2, id="half-2x2"),
    pytest.param(DestSync.Half, 1, 8, 2, id="half-1x8"),
    pytest.param(DestSync.Half, 2, 4, 2, id="half-2x4"),
]


@blackhole_only
@pytest.mark.parametrize("math_fidelity", ALL_MATH_FIDELITIES)
@pytest.mark.parametrize("dest_sync,ct_dim,rt_dim,kt_dim", MATH_ZMASK32_CASES)
def test_matmul_math_zmask32_blocks(math_fidelity, dest_sync, ct_dim, rt_dim, kt_dim):
    """Verify 32-bit preset MOP_CFG zmask paths across all math fidelities.

    Covers:
    - LoFi/HiFi2 single-MOP blocks with count in [17..32] (4x4, 8x2, 5x3)
    - HiFi3 (10 tiles/call) and HiFi4 (8 tiles/call) 32-bit phase-mask chunking (8x2, 2x8, 16x1, 1x16)
    - SyncHalf !reuse_a linear-dest blocks unlocked by rut_dim >= 3 (1x8, 2x4)
    """
    formats = input_output_formats([DataFormat.Bfp8_b])[0]
    torch_format = format_dict[formats.output_format]
    input_A_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    input_B_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]

    spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=spec,
        spec_B=spec,
    )
    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        src_A,
        src_B,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
    )

    configuration = TestConfig(
        "sources/matmul_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(dest_sync),
            THROTTLE_LEVEL(),
            MATMUL_ROW_MOP(),
            LOOP_FACTOR(1),
            UNPACK_TRANS_FACES(Transpose.No),
            NUM_FACES(),
            DEST_INDEX(),
            PARTIAL_FACE(),
            IN_TILE_DIMS(),
            NUM_BLOCKS(),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
        ],
        runtimes=[
            TILE_COUNT(matmul_tile_count(rt_dim, ct_dim, kt_dim)),
            UNPACK_TRANS_WITHIN_FACE(Transpose.No),
            NUM_TILES_IN_BLOCK(rt_dim * ct_dim),
            CRK_TILE_DIMM(ct_dim, rt_dim, kt_dim),
        ],
        variant_stimuli=StimuliConfig(
            src_A.flatten(),
            formats.input_format,
            src_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=matmul_dims.output_tile_cnt,
        ),
        dest_acc=DestAccumulation.No,
    )

    res_from_L1 = configuration.run().result
    assert len(res_from_L1) == len(golden_tensor)
    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)
    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "32-bit zmask matmul mismatch against golden"
