# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

from itertools import chain, product
from typing import List

import pytest
import torch
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.device import BootMode
from helpers.format_config import DataFormat, FormatConfig, is_dest_acc_needed
from helpers.golden_generators import (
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
    ODD_REUSE_KT_DIMS,
    ODD_REUSE_RT_CT,
    PERF_RING_TILES,
    MatmulConfig,
    generate_face_layout_config_sweep,
    generate_matmul_dimension_combinations,
    generate_tile_dims,
    matmul_config_columns,
    matmul_config_from_axes,
    sweep_matmul,
    sweep_tiny_tiles_matmul,
)
from helpers.param_config import (
    DEST_SYNC_TILE_LIMITS,
    flat_axes,
    input_output_formats,
    max_dest_tiles,
    parametrize,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (
    StimuliSpec,
    convert_to_l1_view,
    generate_face_matmul_data,
    generate_stimuli,
)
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
from helpers.tilize_untilize import tilize_block
from helpers.utils import passed_test


def matmul_test_config_kwargs(
    matmul_config: MatmulConfig,
    math_fidelity,
    variant_stimuli,
    *,
    throttle=0,
    row_mop=False,
    num_blocks=1,
    loop_factor=1,
):
    """``create_test_or_perf_config`` kwargs for sources/matmul_test.cpp, shared by every
    functional and perf matmul test on Wormhole and Blackhole."""
    tile_dims = matmul_config.tile_dimensions
    face_layout = matmul_config.face_layout_config
    transpose = face_layout.unpack_transpose_faces
    return {
        "test_name": "sources/matmul_test.cpp",
        "formats": matmul_config.formats,
        "templates": [
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(matmul_config.dest_sync),
            THROTTLE_LEVEL(throttle),
            MATMUL_ROW_MOP(row_mop),
        ],
        "runtimes": [
            DEST_INDEX(matmul_config.dst_index),
            UNPACK_TRANS_FACES(transpose),
            UNPACK_TRANS_WITHIN_FACE(transpose),
            # In0 -> Input A, In1 -> Input B
            NUM_FACES(
                face_layout.num_faces,
                face_layout.num_faces_in0,
                face_layout.num_faces_in1,
            ),
            PARTIAL_FACE(
                partial_a=face_layout.partial_face_in0,
                partial_face_pack=face_layout.partial_face_pack,
                partial_b=face_layout.partial_face_in1,
                partial_face_math=face_layout.partial_face_math,
            ),
            IN_TILE_DIMS(
                tile_dims.in0_tile_r_dim,
                tile_dims.in0_tile_c_dim,
                tile_dims.in1_tile_r_dim,
                tile_dims.in1_tile_c_dim,
            ),
            LOOP_FACTOR(loop_factor),
            TILE_COUNT(
                tile_dims.rt_dim * tile_dims.ct_dim * tile_dims.kt_dim * num_blocks
            ),
            NUM_BLOCKS(num_blocks),
            NUM_TILES_IN_BLOCK(tile_dims.rt_dim * tile_dims.ct_dim),
            CRK_TILE_DIMM(tile_dims.ct_dim, tile_dims.rt_dim, tile_dims.kt_dim),
        ],
        "variant_stimuli": variant_stimuli,
        "dest_acc": matmul_config.dest_acc,
    }


def run_matmul_perf(
    perf_report,
    math_fidelity,
    matmul_config: MatmulConfig,
    *,
    run_types,
    loop_factor,
    throttle=0,
    row_mop=False,
    num_blocks=1,
):
    """Time matmul_test.cpp. ``LOOP_FACTOR > 1`` puts the kernel on the PERF_ADDRESS ring,
    so stimuli stop at PERF_RING_TILES."""
    if loop_factor <= 1:
        raise ValueError("matmul perf needs LOOP_FACTOR > 1 to run on the perf ring")
    tile_dims = matmul_config.tile_dimensions
    formats = matmul_config.formats
    stimuli = StimuliConfig(
        None,
        formats.input_format,
        None,
        formats.input_format,
        formats.output_format,
        tile_count_A=min(tile_dims.tile_cnt_in0, PERF_RING_TILES),
        tile_count_B=min(tile_dims.tile_cnt_in1, PERF_RING_TILES),
        tile_count_res=min(tile_dims.output_tile_cnt * num_blocks, PERF_RING_TILES),
    )
    configuration = create_test_or_perf_config(
        is_perf=True,
        run_types=run_types,
        test_config_kwargs=matmul_test_config_kwargs(
            matmul_config,
            math_fidelity,
            stimuli,
            throttle=throttle,
            row_mop=row_mop,
            num_blocks=num_blocks,
            loop_factor=loop_factor,
        ),
    )
    configuration.run(perf_report)


def full_tile_matmul_config(
    formats, dest_acc, ct_dim, rt_dim, kt_dim, dest_sync=DestSync.Half
) -> MatmulConfig:
    """A 32x32-tile MatmulConfig at dest index 0 with no transpose."""
    return matmul_config_from_axes(
        formats,
        dest_acc,
        dest_sync,
        StochasticRounding.No,
        0,
        ((TILE_DIM, TILE_DIM), (TILE_DIM, TILE_DIM)),
        ct_dim,
        rt_dim,
        kt_dim,
        Transpose.No,
    )


# ---------------------------------------------------------------------------
# test_matmul: PR smoke sweep over dest-filling shapes, also driven by
# test_boot_modes and test_hang_recovery.
# ---------------------------------------------------------------------------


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
    _run_matmul_test(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        boot_mode=boot_mode,
    )


def _run_matmul_test(
    math_fidelity,
    formats,
    dest_acc,
    ct_dim,
    rt_dim,
    kt_dim,
    dest_sync=DestSync.Half,
    *,
    boot_mode=BootMode.DEFAULT,
):
    input_A_dimensions = [rt_dim * TILE_DIM, kt_dim * TILE_DIM]
    input_B_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]
    matmul_config = full_tile_matmul_config(
        formats, dest_acc, ct_dim, rt_dim, kt_dim, dest_sync
    )

    torch_format = format_dict[formats.output_format]

    sfpu_false_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=sfpu_false_spec,
        spec_B=sfpu_false_spec,
    )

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

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=[PerfRunType.L1_TO_L1],
        test_config_kwargs=matmul_test_config_kwargs(
            matmul_config,
            math_fidelity,
            StimuliConfig(
                tilized_A.flatten(),
                formats.input_format,
                tilized_B.flatten(),
                formats.input_format,
                formats.output_format,
                tile_count_A=tile_cnt_A,
                tile_count_B=tile_cnt_B,
                tile_count_res=matmul_config.tile_dimensions.output_tile_cnt,
            ),
        ),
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
# test_math_matmul: nightly sweep over throttle levels, tiny tiles, dest index,
# transpose, dest section hand-off, and the Blackhole row MOP.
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


MATH_MATMUL_TEST_PARAMS = list(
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
        MATH_MATMUL_TEST_PARAMS,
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
        is_matrix_A=True,  # matrix A (In0/SrcB) uses f0,f1 for 2-face mode
        face_r_dim=(
            matmul_config.tile_dimensions.in0_tile_r_dim
            if matmul_config.tile_dimensions.in0_tile_r_dim < 16
            else 16
        ),
    )

    in1 = generate_face_matmul_data(
        num_faces=num_faces_in1,
        stimuli_format=formats.input_format,
        input_dimensions=in1_dimensions,  # This will generate the right number of tiles
        is_matrix_A=False,  # matrix B (In1/SrcA) uses f0,f2 for 2-face mode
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

    def make_config(mop_per_row):
        return create_test_or_perf_config(
            is_perf=False,
            run_types=[PerfRunType.L1_TO_L1],
            test_config_kwargs=matmul_test_config_kwargs(
                matmul_config,
                math_fidelity,
                StimuliConfig(
                    tilized_in0_l1_view.flatten(),
                    formats.input_format,
                    tilized_in1_l1_view.flatten(),
                    formats.input_format,
                    formats.output_format,
                    tile_count_A=matmul_config.tile_dimensions.tile_cnt_in0,
                    tile_count_B=matmul_config.tile_dimensions.tile_cnt_in1,
                    tile_count_res=matmul_config.tile_dimensions.tile_cnt * num_blocks,
                ),
                throttle=throttle,
                row_mop=mop_per_row,
                num_blocks=num_blocks,
            ),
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
