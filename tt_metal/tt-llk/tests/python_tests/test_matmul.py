# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import os
from itertools import chain, product
from typing import List

import pytest
import torch
from conftest import blackhole_only, skip_for_wormhole
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.device import BootMode
from helpers.format_config import DataFormat, FormatConfig, is_dest_acc_needed
from helpers.golden_generators import (
    FACE_DIM,
    TILE_DIM,
    MatmulGolden,
    TransposeGolden,
    get_golden_generator,
    quantize_input_to_unpack_format,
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
from helpers.matmul_prod_keys import matmul_default_form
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
    matmul_pack_form,
    matmul_tile_count,
    sweep_matmul,
    sweep_matmul_tile_shape_pairs,
    sweep_tiny_tiles_matmul,
)
from helpers.param_config import (
    DEST_SYNC_TILE_LIMITS,
    build_param_id,
    flat_axes,
    input_output_formats,
    max_dest_tiles,
    parametrize,
    parametrize_smoke,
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
    MATMUL_DYN_SECTIONS,
    MATMUL_END_FOLD,
    MATMUL_FORM_KEYS,
    MATMUL_FUNC_BLOCKS,
    MATMUL_IN1_ALT,
    MATMUL_K_LOOP,
    MATMUL_LLK_ROW,
    MATMUL_MAIN_ROW_MOP,
    MATMUL_MATH_HARNESS,
    MATMUL_ONE_TILE_CALLS,
    MATMUL_PACK_BLOCK,
    MATMUL_PHASE_ELIDE,
    MATMUL_REUSE_DIR,
    MATMUL_ROW_END_FOLD,
    MATMUL_ROW_MOP,
    MATMUL_STREAM_NARROW,
    MATMUL_STREAM_Z,
    MATMUL_TINY_ROWS,
    MATMUL_UNPACK_TTSYNC,
    MATMUL_UNPACK_TTSYNC_EXCL,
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
from helpers.tilize_untilize import tilize_block, untilize_block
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

# Blackhole builds one ELF per block shape (its compile-time block keys), where the run-time dims of main shared one per
# format: 1 in 16 combinations run on the block keys, one per format, accumulate mode and fidelity in smoke and the rest of
# them nightly; the others run nightly on main's form, which shares one ELF per format as main did. Smoke also runs the first
# combination of every output pack form (per tile, block run, closed block) that the tables select for a format, accumulate
# mode and fidelity, and the first combination of every pair of a math form letter the tables select ('.', 'h' tile MOP, 'r', 'R' row MOP)
# and an output pack form, on the block keys. Every id keeps main's name.
MATMUL_SMOKE_STRIDE = 16


def _matmul_math_form(formats, dest_acc, math_fidelity, ct_dim, rt_dim, kt_dim) -> str:
    """The math form letter of the block's production keys: '.' main's tile MOP, 'h' hoisted unpack and tile MOP, 'r' and 'R' the row MOP (per row and hoisted unpack)."""
    two_row_off = matmul_two_row_off(
        formats,
        DestSync.Half,
        kt_dim,
        k_loop=MATMUL_K_LOOP.for_block(
            formats, dest_acc, math_fidelity, ct_dim, rt_dim, kt_dim
        ),
    )
    keys = MATMUL_FORM_KEYS.for_block(
        formats,
        kt_dim,
        ct_dim,
        rt_dim,
        math_fidelity=math_fidelity,
        dest_sync=DestSync.Half,
        dest_acc=dest_acc,
        unfuse_one_tile=True,
        two_row_off=two_row_off,
    )
    if not keys:
        return "."
    key = keys[0]
    return key.force_form or matmul_default_form(
        math_fidelity,
        False,
        dest_acc == DestAccumulation.Yes or is_dest_acc_needed(formats),
        key.kt_per_section,
        key.output_format,
    )


class _MainFormKt(int):
    """kt_dim of a nightly test_matmul id: the block runs main's form (see matmul_main_form)."""


class _CtFormatsKt(int):
    """kt_dim of a smoke id built with compile-time formats, so its pack reaches llk_pack_block's constant count."""


def _matmul_params():
    names = ("math_fidelity", *MATMUL_AXIS_NAMES)
    blackhole = get_chip_architecture() == ChipArchitecture.BLACKHOLE
    params = []
    smoke_cells = set()
    form_cells = set()
    shape_cells = set()
    ct_pack_forms = set()  # the pack forms that already have their _CtFormatsKt id
    for offset, math_fidelity in enumerate(ALL_MATH_FIDELITIES):
        for i, combination in enumerate(ALL_MATMUL_COMBINATIONS):
            values = (math_fidelity, *combination)
            param_id = build_param_id(names, values)
            cell = (math_fidelity, str(combination[0]), combination[1])
            if not blackhole:
                params.append(pytest.param(*values, id=param_id))
                continue
            on_stride = (i + offset) % MATMUL_SMOKE_STRIDE == 0
            # the first combination of each pack form of the cell runs in smoke on the block keys, so every form the tables select is built once
            form_cell = cell + (
                matmul_pack_form(
                    combination[0],
                    DestSync.Half,
                    math_fidelity,
                    combination[3],
                    combination[2],
                    combination[4],
                ),
            )
            # the first combination of each math form letter with each pack form runs in smoke, so row MOP and tile MOP are each built with every pack form
            shape = (
                _matmul_math_form(
                    combination[0],
                    combination[1],
                    math_fidelity,
                    combination[2],
                    combination[3],
                    combination[4],
                ),
                form_cell[-1],
            )
            new_form = form_cell not in form_cells or shape not in shape_cells
            form_cells.add(form_cell)
            shape_cells.add(shape)
            if on_stride or new_form:
                smoke = (on_stride and cell not in smoke_cells) or new_form
                if on_stride:
                    smoke_cells.add(cell)
                if smoke and form_cell[-1] not in ct_pack_forms:
                    ct_pack_forms.add(form_cell[-1])
                    values = (*values[:-1], _CtFormatsKt(values[-1]))
                params.append(
                    pytest.param(
                        *values,
                        id=param_id,
                        marks=() if smoke else pytest.mark.nightly,
                    )
                )
            else:
                params.append(
                    pytest.param(
                        *values[:-1],
                        _MainFormKt(values[-1]),
                        id=param_id,
                        marks=pytest.mark.nightly,
                    )
                )
    return params


@pytest.mark.parametrize(
    "math_fidelity,formats,dest_acc,ct_dim,rt_dim,kt_dim", _matmul_params()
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
    row_mop=False,
    transpose=False,
    unpack_ttsync=False,
    dest_sync=DestSync.Half,
    unpack_ttsync_excl=False,
    source="sources/matmul_test.cpp",
    llk_row=False,
    end_fold=False,
    one_tile_calls=False,
    blocks=1,
    reuse_dir=0,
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

    # with transpose the unpacker transposes every in1 tile (faces and within faces); the golden multiplies by that
    golden_B = src_B
    if transpose:
        k_dim, n_dim = input_B_dimensions
        golden_B = (
            src_B.reshape(k_dim // 32, 32, n_dim // 32, 32)
            .permute(0, 3, 2, 1)
            .reshape(-1)
        )

    generate_golden = get_golden_generator(MatmulGolden)
    golden_tensor = generate_golden(
        src_A,
        golden_B,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=input_A_dimensions,
        input_B_dimensions=input_B_dimensions,
        # Golden cannot model FPU strided for tilized data computation, so we tilize output after computation
        tilize=True,
        input_A_format=formats.input_format,
        input_B_format=formats.input_format,
    )

    if not formats.input_format.is_block_float():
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

    # the two-row scheme runs on the plain block of matmul_test.cpp only
    two_row_off = (
        row_mop
        or unpack_ttsync
        or transpose
        or source != "sources/matmul_test.cpp"
        or matmul_two_row_off(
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
    )
    templates = [
        MATH_FIDELITY(math_fidelity),
        *MATMUL_PHASE_ELIDE.for_block(formats, math_fidelity, dest_acc, 0),
        PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
        DEST_SYNC(dest_sync),
        THROTTLE_LEVEL(),
        *([MATMUL_ROW_MOP()] if row_mop else []),
        *([MATMUL_LLK_ROW()] if llk_row else []),
        *([MATMUL_END_FOLD()] if end_fold else []),
        *([MATMUL_ONE_TILE_CALLS()] if one_tile_calls else []),
        *([MATMUL_FUNC_BLOCKS()] if blocks > 1 else []),
        *([MATMUL_UNPACK_TTSYNC()] if unpack_ttsync else []),
        *([MATMUL_UNPACK_TTSYNC_EXCL()] if unpack_ttsync_excl else []),
        *(
            []
            if unpack_ttsync
            else MATMUL_UNPACK_TTSYNC.for_block(
                formats,
                dest_acc,
                math_fidelity,
                matmul_dims.ct_dim,
                matmul_dims.rt_dim,
                matmul_dims.kt_dim,
                dest_sync,
                two_row_off,
            )
        ),
        *MATMUL_STREAM_NARROW.for_block(
            formats,
            dest_acc,
            dest_sync,
            matmul_dims.ct_dim,
            matmul_dims.rt_dim,
            math_fidelity=math_fidelity,
        ),
        *(
            [MATMUL_REUSE_DIR(reuse_dir)]
            if reuse_dir
            else MATMUL_REUSE_DIR.for_block(
                formats,
                math_fidelity,
                matmul_dims.ct_dim,
                matmul_dims.rt_dim,
                dest_sync,
                two_row_off,
            )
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
        *MATMUL_K_LOOP.for_block(
            formats,
            dest_acc,
            math_fidelity,
            matmul_dims.ct_dim,
            matmul_dims.rt_dim,
            matmul_dims.kt_dim,
        ),
        *MATMUL_ROW_END_FOLD.for_block(matmul_dims.ct_dim, matmul_dims.rt_dim),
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
        LOOP_FACTOR(blocks),
        UNPACK_TRANS_FACES(Transpose.Yes if transpose else Transpose.No),
        NUM_FACES(),
        DEST_INDEX(),
        PARTIAL_FACE(),
        IN_TILE_DIMS(),
        NUM_BLOCKS(),
    ]
    # the nightly ids of test_matmul run main's form, unless LLK_SWEEP_ALL=1 asks for every keyed build
    if isinstance(kt_dim, _MainFormKt) and os.environ.get("LLK_SWEEP_ALL") != "1":
        templates = matmul_main_form(templates)
    # Parameters with one value per variant are templates.
    configuration = TestConfig(
        source,
        formats,
        templates=templates,
        runtimes=[
            TILE_COUNT(
                matmul_tile_count(
                    matmul_dims.rt_dim, matmul_dims.ct_dim, matmul_dims.kt_dim, blocks
                )
            ),
            UNPACK_TRANS_WITHIN_FACE(Transpose.Yes if transpose else Transpose.No),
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
            tile_count_res=matmul_dims.output_tile_cnt * blocks,
        ),
        dest_acc=dest_acc,
        boot_mode=boot_mode,
        uses_pack_api_shim=True,
        # compile time formats, so the pack shim reaches llk_pack_block: test_matmul_blocks and the _CtFormatsKt smoke ids
        compile_time_formats=blocks > 1 or isinstance(kt_dim, _CtFormatsKt),
    )

    res_from_L1 = configuration.run().result

    if blocks > 1:
        golden_tensor = torch.cat([golden_tensor] * blocks)

    assert len(res_from_L1) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"

    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"


# The math thread's row MOP (one MOP per reuse row, Blackhole only) on every block shape, fidelity and DEST mode.
ROW_MOP_COMBINATIONS = generate_format_aware_matmul_combinations(
    input_output_formats(
        [DataFormat.Float16_b, DataFormat.Float32, DataFormat.Bfp8_b], same=True
    ),
    DEST_ACC_MODES,
)


@skip_for_wormhole
@pytest.mark.nightly
@pytest.mark.llk_sweep
@parametrize(
    math_fidelity=[
        MathFidelity.LoFi,
        MathFidelity.HiFi2,
        MathFidelity.HiFi3,
        MathFidelity.HiFi4,
    ],
    **flat_axes(MATMUL_AXIS_NAMES, ROW_MOP_COMBINATIONS),
)
def test_matmul_row_mop(math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim):
    test_matmul(math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim, row_mop=True)


# The unpack's row base addresses through GPRs and WRCFG under Auto TTSync (Blackhole only) on every block shape; full
# sync also runs it with the 8-bit stream.
@skip_for_wormhole
@pytest.mark.nightly
@pytest.mark.llk_sweep
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    **flat_axes(MATMUL_AXIS_NAMES, ROW_MOP_COMBINATIONS),
    dest_sync=[DestSync.Half, DestSync.Full],
)
def test_matmul_unpack_ttsync(
    math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim, dest_sync
):
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        unpack_ttsync=True,
        dest_sync=dest_sync,
    )


@skip_for_wormhole
@pytest.mark.nightly
@pytest.mark.llk_sweep
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    **flat_axes(MATMUL_AXIS_NAMES, ROW_MOP_COMBINATIONS),
    dest_sync=[DestSync.Half, DestSync.Full],
)
def test_matmul_unpack_ttsync_excl(
    math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim, dest_sync
):
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        unpack_ttsync=True,
        dest_sync=dest_sync,
        unpack_ttsync_excl=True,
    )


# in1 transposed tile by tile (SDPA's Q K^T), with the per-tile MOP and with the row MOP.
TRANSPOSE_DIMS_16 = [
    ([32, 32], [32, 32]),  # 1x1, k 1
    ([32, 64], [64, 256]),  # 1x8, k 2
    ([64, 128], [128, 128]),  # 2x4, k 4
    ([256, 64], [64, 32]),  # 8x1, k 2 (in0 streamed)
    ([64, 32], [32, 64]),  # 2x2, k 1
]
TRANSPOSE_DIMS_32 = [
    ([32, 32], [32, 32]),
    ([32, 64], [64, 128]),  # 1x4, k 2
    ([64, 128], [128, 64]),  # 2x2, k 4
    ([128, 64], [64, 32]),  # 4x1, k 2
]
TRANSPOSE_COMBINATIONS = [
    (fmt, acc, dims_B[1] // TILE_DIM, dims_A[0] // TILE_DIM, dims_A[1] // TILE_DIM)
    for fmt in input_output_formats(
        [DataFormat.Float16_b, DataFormat.Float32], same=True
    )
    for acc in DEST_ACC_MODES
    if not (fmt.input_format == DataFormat.Float32 and acc == DestAccumulation.No)
    for dims_A, dims_B in (
        TRANSPOSE_DIMS_32 if acc == DestAccumulation.Yes else TRANSPOSE_DIMS_16
    )
]


@skip_for_wormhole
@pytest.mark.nightly
@pytest.mark.llk_sweep
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2, MathFidelity.HiFi4],
    **flat_axes(MATMUL_AXIS_NAMES, TRANSPOSE_COMBINATIONS),
    row_mop=[False, True],
)
def test_matmul_transpose(
    math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim, row_mop
):
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        row_mop=row_mop,
        transpose=True,
    )


# Full-sync DEST blocks with rows of more than 8 streamed tiles, run in both config contexts (kt_dim 2): the unpack
# MOP's zmask must cover the whole row.
FULL_SYNC_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Bfp8_b], same=True
)
FULL_SYNC_BLOCKS = [
    ((rt * 32, kt * 32), (kt * 32, ct * 32))
    for rt, ct, kt in [(1, 16, 2), (16, 1, 2), (2, 8, 2), (8, 2, 2), (4, 4, 2)]
]


# A 32-bit DEST holds 8 tiles at full sync: the rows stop at 8 tiles and the context 1 zmask is the 8-tile one (0xff), which the compute
# API's get_dest_max_tiles gives these blocks.
FULL_SYNC_FP32_BLOCKS = [
    ((rt * 32, kt * 32), (kt * 32, ct * 32))
    for rt, ct, kt in [(1, 8, 2), (8, 1, 2), (2, 4, 2), (4, 2, 2)]
]


# Wormhole's unpack AB matmul MOP zmask covers 8 tiles in config context 1, short of the 16-tile rows here.
# Smoke pairs LoFi with Float16_b and HiFi2 with Bfp8_b on every block, the nightly runs the rest.
@skip_for_wormhole
@parametrize_smoke(
    lambda math_fidelity, formats, dims: (math_fidelity == MathFidelity.LoFi)
    == (formats == FULL_SYNC_FORMATS[0]),
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    formats=FULL_SYNC_FORMATS,
    dims=FULL_SYNC_BLOCKS,
)
def test_matmul_full_sync(math_fidelity, formats, dims):
    _run_matmul_full_sync(math_fidelity, formats, dims, DestAccumulation.No)


@skip_for_wormhole
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    formats=FULL_SYNC_FORMATS,
    dims=FULL_SYNC_FP32_BLOCKS,
)
def test_matmul_full_sync_fp32_dest(math_fidelity, formats, dims):
    _run_matmul_full_sync(math_fidelity, formats, dims, DestAccumulation.Yes)


def _run_matmul_full_sync(math_fidelity, formats, dims, dest_acc):
    torch_format = format_dict[formats.output_format]
    input_A_dimensions = list(dims[0])
    input_B_dimensions = list(dims[1])

    sfpu_false_spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_B_dimensions,
        spec_A=sfpu_false_spec,
        spec_B=sfpu_false_spec,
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

    k_loop = MATMUL_K_LOOP.for_block(
        formats,
        dest_acc,
        math_fidelity,
        matmul_dims.ct_dim,
        matmul_dims.rt_dim,
        matmul_dims.kt_dim,
    )
    two_row_off = matmul_two_row_off(
        formats, DestSync.Full, matmul_dims.kt_dim, k_loop=k_loop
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

    # The kernel also reads the dest index, block, tile-shape and partial-face params; the perf report has no
    # columns for them, so they stay compile-only. Parameters with one value per variant are templates.
    configuration = TestConfig(
        "sources/matmul_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            DEST_SYNC(DestSync.Full),
            THROTTLE_LEVEL(),
            *MATMUL_STREAM_NARROW.for_block(
                formats,
                dest_acc,
                DestSync.Full,
                matmul_dims.ct_dim,
                matmul_dims.rt_dim,
                math_fidelity=math_fidelity,
            ),
            *k_loop,
            *MATMUL_ROW_END_FOLD.for_block(matmul_dims.ct_dim, matmul_dims.rt_dim),
            *MATMUL_ROW_MOP.for_block(
                formats,
                dest_acc,
                math_fidelity,
                DestSync.Full,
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
                dest_sync=DestSync.Full,
                dest_acc=dest_acc,
                two_row_off=two_row_off,
            ),
            MATMUL_PACK_BLOCK(
                matmul_pack_form(
                    formats,
                    DestSync.Full,
                    math_fidelity,
                    matmul_dims.rt_dim,
                    matmul_dims.ct_dim,
                    matmul_dims.kt_dim,
                )
            ),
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
        uses_pack_api_shim=True,
    )

    res_from_L1 = configuration.run().result

    assert len(res_from_L1) == len(
        golden_tensor
    ), "Result tensor and golden tensor are not of the same length"

    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)

    assert passed_test(
        golden_tensor, res_tensor, formats.output_format
    ), "Assert against golden failed"


# The 8-bit stream (Blackhole, full sync with a 16-bit DEST) on every block shape.
STREAM_NARROW_COMBINATIONS = generate_format_aware_matmul_combinations(
    [
        fmt
        for fmt in MATMUL_FORMATS
        if fmt.input_format == DataFormat.Bfp8_b and not is_dest_acc_needed(fmt)
    ],
    [DestAccumulation.No],
)


@skip_for_wormhole
@pytest.mark.nightly
@pytest.mark.llk_sweep
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    **flat_axes(MATMUL_AXIS_NAMES, STREAM_NARROW_COMBINATIONS),
)
def test_matmul_stream_narrow(math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim):
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        dest_sync=DestSync.Full,
    )


# The sweeps above are llk_sweep tests, left out of a default run. A small unmarked subset of each runs there: the 2 x 2 block of two K tiles
# (the transposed sweep's 2 x 2 and 4 x 2 blocks of four) without DEST accumulate, the nightly runs the whole sweeps.
def _smoke_blocks(combinations, blocks=((2, 2, 2),)):
    return [c for c in combinations if c[2:] in blocks and c[1] == DestAccumulation.No]


SMOKE_ROW_MOP_COMBINATIONS = _smoke_blocks(ROW_MOP_COMBINATIONS)
SMOKE_TRANSPOSE_COMBINATIONS = _smoke_blocks(
    TRANSPOSE_COMBINATIONS, blocks=((2, 2, 4), (4, 2, 4))
)
SMOKE_STREAM_NARROW_COMBINATIONS = _smoke_blocks(STREAM_NARROW_COMBINATIONS)


@skip_for_wormhole
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    **flat_axes(MATMUL_AXIS_NAMES, SMOKE_ROW_MOP_COMBINATIONS),
)
def test_matmul_row_mop_smoke(math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim):
    test_matmul(math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim, row_mop=True)


@skip_for_wormhole
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    **flat_axes(MATMUL_AXIS_NAMES, SMOKE_ROW_MOP_COMBINATIONS),
    dest_sync=[DestSync.Half, DestSync.Full],
)
def test_matmul_unpack_ttsync_smoke(
    math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim, dest_sync
):
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        unpack_ttsync=True,
        dest_sync=dest_sync,
    )


@skip_for_wormhole
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    **flat_axes(MATMUL_AXIS_NAMES, SMOKE_ROW_MOP_COMBINATIONS),
    dest_sync=[DestSync.Half, DestSync.Full],
)
def test_matmul_unpack_ttsync_excl_smoke(
    math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim, dest_sync
):
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        unpack_ttsync=True,
        dest_sync=dest_sync,
        unpack_ttsync_excl=True,
    )


@skip_for_wormhole
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi4],
    **flat_axes(MATMUL_AXIS_NAMES, SMOKE_TRANSPOSE_COMBINATIONS),
    row_mop=[False, True],
)
def test_matmul_transpose_smoke(
    math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim, row_mop
):
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        row_mop=row_mop,
        transpose=True,
    )


@skip_for_wormhole
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    **flat_axes(MATMUL_AXIS_NAMES, SMOKE_STREAM_NARROW_COMBINATIONS),
)
def test_matmul_stream_narrow_smoke(
    math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim
):
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        dest_sync=DestSync.Full,
    )


# The matmul unpack with its row base addresses written through the GPRs and WRCFG under Auto TTSync (auto_ttsync 1 of matmul_test.cpp, which
# enables Auto TTSync before the kernel and restores it after, as the TRISC wrapper does), over the sweep of test_matmul against the golden.
@pytest.mark.nightly
@blackhole_only
@parametrize(
    math_fidelity=ALL_MATH_FIDELITIES,
    **flat_axes(MATMUL_AXIS_NAMES, ALL_MATMUL_COMBINATIONS),
)
def test_matmul_unpack_ttsync_all_combinations(
    math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim
):
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        unpack_ttsync=True,
    )


# The direct UNPACR of a 1x1 block (one_tile_calls of _llk_unpack_AB_matmul_, matmul_test.cpp): the 1x1 cells of the test_matmul sweep, over K, against the
# golden. The next test crosses it with the ttsync unpack.
@pytest.mark.nightly
@blackhole_only
@parametrize(
    math_fidelity=ALL_MATH_FIDELITIES,
    **flat_axes(
        MATMUL_AXIS_NAMES,
        [c for c in ALL_MATMUL_COMBINATIONS if c[2] == 1 and c[3] == 1],
    ),
)
def test_matmul_one_tile_calls(
    math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim
):
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        one_tile_calls=True,
    )


# The same 1x1 cells with the ttsync unpack (auto_ttsync 1 on the init and the call): the direct UNPACR of a one-tile row follows the row's base
# address write through the GPRs and WRCFG, so a stale base would show against the golden.
@pytest.mark.nightly
@blackhole_only
@parametrize(
    math_fidelity=ALL_MATH_FIDELITIES,
    **flat_axes(
        MATMUL_AXIS_NAMES,
        [c for c in ALL_MATMUL_COMBINATIONS if c[2] == 1 and c[3] == 1],
    ),
)
def test_matmul_one_tile_calls_ttsync(
    math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim
):
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        unpack_ttsync=True,
        one_tile_calls=True,
    )


# A dynamic throttle change between k steps (matmul_dyn_switch_test.cpp: even steps run the form of the init, odd ones the
# throttled tile MOP), re-initialised by the full init, against the golden, on the tile and
# the row form, at both DEST syncs.
DYN_SWITCH_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Bfp8_b], same=True
)
DYN_SWITCH_BLOCKS = [
    ((rt * 32, kt * 32), (kt * 32, ct * 32))
    for rt, ct, kt in [(1, 1, 5), (2, 2, 4), (1, 4, 3), (4, 1, 3), (2, 4, 4), (1, 8, 3)]
]


DYN_SWITCH_SMOKE_BLOCKS = [DYN_SWITCH_BLOCKS[1], DYN_SWITCH_BLOCKS[5]]


# Smoke pairs LoFi with Float16_b and HiFi2 with Bfp8_b and each block with both syncs and both forms, the nightly runs the rest.
def _dyn_switch_smoke(math_fidelity, formats, dims, dest_sync, row_mop):
    return (math_fidelity == MathFidelity.LoFi) == (
        formats == DYN_SWITCH_FORMATS[0]
    ) and DYN_SWITCH_SMOKE_BLOCKS.index(dims) == (
        (dest_sync == DestSync.Full) != row_mop
    )


@blackhole_only
@parametrize_smoke(
    _dyn_switch_smoke,
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    formats=DYN_SWITCH_FORMATS,
    dims=DYN_SWITCH_SMOKE_BLOCKS,
    dest_sync=[DestSync.Half, DestSync.Full],
    row_mop=[False, True],
)
def test_matmul_dyn_switch(math_fidelity, formats, dims, dest_sync, row_mop):
    _dyn_switch(math_fidelity, formats, dims, dest_sync, row_mop)


@pytest.mark.nightly
@blackhole_only
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    formats=DYN_SWITCH_FORMATS,
    dims=[d for d in DYN_SWITCH_BLOCKS if d not in DYN_SWITCH_SMOKE_BLOCKS],
    dest_sync=[DestSync.Half, DestSync.Full],
    row_mop=[False, True],
)
def test_matmul_dyn_switch_rest(math_fidelity, formats, dims, dest_sync, row_mop):
    _dyn_switch(math_fidelity, formats, dims, dest_sync, row_mop)


# Nightly: the cells the sweep above leaves out. HiFi4 (the fidelity state of ADDR_MOD_5) on the smoke blocks, the fp32 DEST (the half sync
# tiny-16-rows rule, which only blocks of up to 4 tiles fit at half sync) on two blocks, and the LLK row form (the rows MOP matmul_block runs
# for longer LoFi blocks) as a third form besides the tile and the row MOP.
@pytest.mark.nightly
@blackhole_only
@parametrize(
    math_fidelity=[MathFidelity.HiFi4],
    formats=DYN_SWITCH_FORMATS,
    dims=DYN_SWITCH_SMOKE_BLOCKS,
    dest_sync=[DestSync.Half, DestSync.Full],
    row_mop=[False, True],
)
def test_matmul_dyn_switch_hifi4(math_fidelity, formats, dims, dest_sync, row_mop):
    _dyn_switch(math_fidelity, formats, dims, dest_sync, row_mop)


@pytest.mark.nightly
@blackhole_only
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    formats=DYN_SWITCH_FORMATS,
    dims=[DYN_SWITCH_BLOCKS[1], DYN_SWITCH_BLOCKS[2]],
    dest_sync=[DestSync.Half, DestSync.Full],
    row_mop=[False, True],
)
def test_matmul_dyn_switch_fp32_dest(math_fidelity, formats, dims, dest_sync, row_mop):
    _dyn_switch(
        math_fidelity,
        formats,
        dims,
        dest_sync,
        row_mop,
        dest_acc=DestAccumulation.Yes,
    )


@pytest.mark.nightly
@blackhole_only
@parametrize(
    math_fidelity=[MathFidelity.LoFi],
    formats=DYN_SWITCH_FORMATS,
    dims=DYN_SWITCH_BLOCKS,
    dest_sync=[DestSync.Half, DestSync.Full],
)
def test_matmul_dyn_switch_llk_row(math_fidelity, formats, dims, dest_sync):
    _dyn_switch(math_fidelity, formats, dims, dest_sync, False, llk_row=True)


# Nightly: the tile MOP end fold (end_fold of the init: the last MVMUL of every tile runs through ADDR_MOD_3), at the high fidelities it applies to,
# full sync. MATMUL_ROW_END_FOLD above is the row form's fold, a different one.
@pytest.mark.nightly
@blackhole_only
@parametrize(
    math_fidelity=[MathFidelity.HiFi2, MathFidelity.HiFi4],
    formats=DYN_SWITCH_FORMATS,
    dims=DYN_SWITCH_BLOCKS,
    row_mop=[False, True],
)
def test_matmul_dyn_switch_end_fold(math_fidelity, formats, dims, row_mop):
    _dyn_switch(
        math_fidelity,
        formats,
        dims,
        DestSync.Full,
        row_mop,
        end_fold=True,
    )


# The end fold at half sync, where the metal init passes it for the half_end_fold cells (the row MOP has no end fold).
@pytest.mark.nightly
@blackhole_only
@parametrize(
    math_fidelity=[MathFidelity.HiFi2, MathFidelity.HiFi3, MathFidelity.HiFi4],
    formats=DYN_SWITCH_FORMATS,
    dims=DYN_SWITCH_BLOCKS,
)
def test_matmul_dyn_switch_end_fold_half_sync(math_fidelity, formats, dims):
    _dyn_switch(
        math_fidelity,
        formats,
        dims,
        DestSync.Half,
        False,
        end_fold=True,
    )


# The end fold with a forced reuse direction: 1 clears SrcA on the tile's last MVMUL, 2 clears SrcB, on a wide and on a tall block. Float16_b: the
# clear is the math thread's, whatever the operand format.
@pytest.mark.nightly
@blackhole_only
@parametrize(
    math_fidelity=[MathFidelity.HiFi2, MathFidelity.HiFi4],
    formats=DYN_SWITCH_FORMATS[:1],
    dims=[DYN_SWITCH_BLOCKS[1], DYN_SWITCH_BLOCKS[2], DYN_SWITCH_BLOCKS[3]],
    dest_sync=[DestSync.Half, DestSync.Full],
    reuse_dir=[1, 2],
)
def test_matmul_dyn_switch_end_fold_reuse_dir(
    math_fidelity, formats, dims, dest_sync, reuse_dir
):
    _dyn_switch(
        math_fidelity,
        formats,
        dims,
        dest_sync,
        False,
        end_fold=True,
        reuse_dir=reuse_dir,
    )


def _dyn_switch(
    math_fidelity,
    formats,
    dims,
    dest_sync,
    row_mop,
    dest_acc=DestAccumulation.No,
    llk_row=False,
    end_fold=False,
    reuse_dir=0,
):
    rt_dim, kt_dim = (d // TILE_DIM for d in dims[0])
    ct_dim = dims[1][1] // TILE_DIM
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        row_mop=row_mop,
        dest_sync=dest_sync,
        source="sources/matmul_dyn_switch_test.cpp",
        llk_row=llk_row,
        end_fold=end_fold,
        reuse_dir=reuse_dir,
    )


# Three consecutive half sync DEST sections of the dynamic switch source on the real buffers, each section's result tiles against the golden: the DEST base
# hand-off of the single stall section end with a 16 bit and a 32 bit DEST (test_matmul fixes the 16 bit DEST and one section; the source derives
# next_op_sets_base from the DEST width). Every block fits the four tiles of a half sync 32 bit DEST.
DYN_SECTIONS = 3
DYN_SECTIONS_BLOCKS = DYN_SWITCH_BLOCKS[:4]


# Smoke pairs LoFi with Float16_b and HiFi2 with Bfp8_b on the dynamic switch, a block for each DEST width, both forms, the nightly runs the rest.
def _dyn_sections_smoke(math_fidelity, formats, dest_acc, dims, row_mop):
    return (math_fidelity == MathFidelity.LoFi) == (
        formats == DYN_SWITCH_FORMATS[0]
    ) and DYN_SECTIONS_BLOCKS.index(dims) == 2 * (dest_acc == DestAccumulation.Yes)


@blackhole_only
@parametrize_smoke(
    _dyn_sections_smoke,
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2],
    formats=DYN_SWITCH_FORMATS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    dims=DYN_SECTIONS_BLOCKS,
    row_mop=[False, True],
)
def test_matmul_dyn_switch_sections(math_fidelity, formats, dest_acc, dims, row_mop):
    rt_dim, kt_dim = (d // TILE_DIM for d in dims[0])
    ct_dim = dims[1][1] // TILE_DIM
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
    matmul_dims = generate_tile_dims((input_A_dimensions, input_B_dimensions))
    golden_tensor = get_golden_generator(MatmulGolden)(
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
        "sources/matmul_dyn_switch_test.cpp",
        formats,
        templates=[
            MATH_FIDELITY(math_fidelity),
            *MATMUL_PHASE_ELIDE.for_block(formats, math_fidelity, dest_acc, 0),
            PERF_RUN_TYPE(PerfRunType.L1_TO_L1),
            DEST_SYNC(DestSync.Half),
            THROTTLE_LEVEL(),
            MATMUL_DYN_SECTIONS(),
            *([MATMUL_ROW_MOP()] if row_mop else []),
            LOOP_FACTOR(DYN_SECTIONS),
        ],
        runtimes=[
            NUM_FACES(),
            TILE_COUNT(matmul_dims.output_tile_cnt),
            CRK_TILE_DIMM(matmul_dims.ct_dim, matmul_dims.rt_dim, matmul_dims.kt_dim),
            UNPACK_TRANS_FACES(Transpose.No),
        ],
        variant_stimuli=StimuliConfig(
            tilized_A.flatten(),
            formats.input_format,
            tilized_B.flatten(),
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=matmul_dims.output_tile_cnt * DYN_SECTIONS,
        ),
        dest_acc=dest_acc,
    )
    res_from_L1 = configuration.run().result

    section_len = len(golden_tensor)
    assert (
        len(res_from_L1) == DYN_SECTIONS * section_len
    ), "Result tensor and golden tensors are not of the same length"
    res_tensor = torch.tensor(res_from_L1, dtype=format_dict[formats.output_format])
    for section in range(DYN_SECTIONS):
        assert passed_test(
            golden_tensor,
            res_tensor[section * section_len : (section + 1) * section_len],
            formats.output_format,
        ), f"Section {section} differs from the golden"


# Three output blocks of the same matmul on the real buffers, each packed to the next result tiles, on every config whose pack form is a block form: the
# second and the third block take the W base programming and the W advance of llk_pack_block, which one pass never reaches.
@pytest.mark.nightly
@pytest.mark.llk_sweep
@skip_for_wormhole
@parametrize(
    math_fidelity=[MathFidelity.LoFi, MathFidelity.HiFi2, MathFidelity.HiFi4],
    **flat_axes(MATMUL_AXIS_NAMES, ALL_MATMUL_COMBINATIONS),
    dest_sync=[DestSync.Half, DestSync.Full],
)
def test_matmul_blocks(
    math_fidelity, formats, dest_acc, ct_dim, rt_dim, kt_dim, dest_sync
):
    if matmul_pack_form(formats, dest_sync, math_fidelity, rt_dim, ct_dim, kt_dim) == 0:
        pytest.skip("per-tile pack")
    test_matmul(
        math_fidelity,
        formats,
        dest_acc,
        ct_dim,
        rt_dim,
        kt_dim,
        dest_sync=dest_sync,
        blocks=3,
    )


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
# Every id is main's; the block keys of the Blackhole forms make one ELF per keyed build (28398 against main's 112), so one keyed
# build in this many keeps them and the other ids run main's form (helpers/test_variant_parameters.py matmul_keyed_cell).
MATH_MATMUL_KEYED_STRIDE = 128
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


# Tiny in0 blocks with rt_dim > ct_dim on the default row form with the row end fold: matmul_configure_mop_rows_tiny must end a reuse_b row on a MVMUL that
# frees the held source when row_end_fold is set; without it the call hangs. The full 32x32 pair runs the same blocks on matmul_configure_mop_rows.
# Same smoke/nightly marker as the neighbouring tiny cells.
TINY_ROWS_COMBINATIONS = sweep_matmul_tile_shape_pairs(
    MATMUL_FORMATS,
    DEST_ACC_MODES,
    MATMUL_TINY_IN0_PAIRS + [((32, 32), (32, 32))],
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


# in1 32x16 tiles with the DEST row groups alternating (in1_order 1) forced on every fidelity and DEST width, LoFi with a 32-bit DEST included, where the
# front end keeps the default order but a caller may pass 1. The in0 32x32 pair runs the default row form (matmul_tiny_rows_supported).
IN1_ALT_FORCED_COMBINATIONS = sweep_matmul_tile_shape_pairs(
    MATMUL_FORMATS,
    DEST_ACC_MODES,
    [((32, 32), (32, 16))],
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
            for config in IN1_ALT_FORCED_COMBINATIONS
            for fidelity in ALL_MATH_FIDELITIES
        ],
    )
)
def test_math_matmul_in1_alt_forced(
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
    if get_chip_architecture() != ChipArchitecture.BLACKHOLE:
        pytest.skip("The in1 row group alternation is Blackhole only")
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
    run_math_matmul(
        math_fidelity, matmul_config, 0, False, tiny_rows=True, in1_alt_forced=True
    )


# The tile MOP end fold on non-full tiles: one in0 x in1 tile pair per replay buffer length of matmul_configure_mop (4, 8 and 16 MVMULs,
# partial faces included), on a wide block (SrcA cleared by the fold) and a tall one (SrcB cleared), two K steps, at both DEST syncs.
END_FOLD_TILE_PAIRS = [
    ((32, 32), (32, 32)),  # 16
    ((32, 32), (32, 16)),  # 8
    ((16, 32), (32, 32)),  # 8
    ((32, 16), (16, 32)),  # 8
    ((16, 16), (16, 32)),  # 8
    ((16, 32), (32, 16)),  # 4
    ((8, 32), (32, 32)),  # 4, partial faces
    ((8, 32), (32, 16)),  # 4, partial faces
]
END_FOLD_COMBINATIONS = [
    config
    for dest_sync in DEST_SYNC_MODES
    for ct_dim, rt_dim in ((2, 1), (1, 2))
    for config in sweep_matmul_tile_shape_pairs(
        input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
        DEST_ACC_MODES,
        END_FOLD_TILE_PAIRS,
        ct_dims=(ct_dim,),
        kt_dims=(2,),
        dest_sync=dest_sync,
        rt_dims=(rt_dim,),
    )
]


@pytest.mark.nightly
@blackhole_only
@parametrize(
    **flat_axes(
        ("math_fidelity", *MATMUL_CONFIG_AXES),
        [
            (fidelity, *matmul_config_columns(config))
            for config in END_FOLD_COMBINATIONS
            for fidelity in (MathFidelity.HiFi2, MathFidelity.HiFi3, MathFidelity.HiFi4)
        ],
    )
)
def test_math_matmul_end_fold(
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
    run_math_matmul(math_fidelity, matmul_config, 0, False, end_fold=True)


def run_math_matmul(
    math_fidelity,
    matmul_config,
    throttle,
    row_mop,
    tiny_rows=False,
    in1_alt_forced=False,
    end_fold=False,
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

    # A block float stimulus is stored in blocks of 16 datums of one face row, so the golden operands are what the unpacker returns: the tilized
    # stimulus quantized in the layout the packer blocks it in, laid back out row-major, before the transpose (as test_unpack_matmul does)
    golden_input_format = formats.input_format
    in0_golden = in0
    in1_golden = in1
    if formats.input_format.is_block_float():

        def unpacked(operand, dimensions):
            tilized = tilize_block(
                operand, dimensions=dimensions, stimuli_format=formats.input_format
            )
            return untilize_block(
                quantize_input_to_unpack_format(
                    tilized.flatten(), formats.input_format
                ),
                stimuli_format=formats.input_format,
                dimensions=dimensions,
            ).flatten()

        in0_golden = unpacked(in0, in0_dimensions)
        in1_golden = unpacked(in1, in1_dimensions)
        # the values are quantized already: the golden must not quantize them a second time
        golden_input_format = DataFormat.Float16_b

    if transpose == Transpose.Yes:
        t_matrix = get_golden_generator(TransposeGolden)

        in1_golden = t_matrix.transpose_faces_multi_tile(
            in1_golden,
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
        in0_golden,
        in1_golden,
        formats.output_format,
        math_fidelity,
        input_A_dimensions=in0_dimensions,
        input_B_dimensions=in1_dimensions,
        tilize=True,  # Golden cannot model FPU strided for tilized data computation, so we tilize output after computation
        input_A_format=golden_input_format,
        input_B_format=golden_input_format,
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

    # A block float tile keeps 16 exponent bytes ahead of its mantissas, whatever its face count: the tiles of a partial operand are packed and
    # read back by their own face count and face rows. The other formats lay a tile out the same way at any geometry and keep the full tile default.
    tile_geometry = {}
    if formats.input_format.is_block_float() or formats.output_format.is_block_float():
        tile_geometry = dict(
            num_faces_A=num_faces_in0,
            face_r_dim_A=min(in0_tile_r_dim, FACE_DIM),
            num_faces_B=num_faces_in1,
            face_r_dim_B=min(in1_tile_r_dim, FACE_DIM),
            num_faces_res=num_faces,
            face_r_dim_res=min(in0_tile_r_dim, FACE_DIM),
        )
    partial_face_pack = matmul_config.face_layout_config.partial_face_pack
    if formats.output_format.is_block_float():
        # the packer sizes a block float tile's exponent section as one 16 byte group when the faces are partial: a face of fewer than 16 rows only
        partial_face_pack = min(in0_tile_r_dim, FACE_DIM) < FACE_DIM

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

    def make_config(mop_per_row, tiny=False):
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
                # the in1 tile the kernel is built for: a 32x16 tile has two faces, while the stimuli layout keeps four
                in1_faces=(1 if in1_tile_r_dim <= FACE_DIM else 2)
                * (1 if in1_tile_c_dim <= FACE_DIM else 2),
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
                force=in1_alt_forced,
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
            *([MATMUL_END_FOLD()] if end_fold else []),
            MATMUL_MATH_HARNESS(),
            *(
                [
                    MATMUL_TINY_ROWS(
                        matmul_config.tile_dimensions.ct_dim,
                        matmul_config.tile_dimensions.rt_dim,
                    )
                ]
                if tiny
                else []
            ),
            LOOP_FACTOR(1),
            NUM_BLOCKS(num_blocks),
            NUM_FACES(num_faces, num_faces_in0, num_faces_in1),
            UNPACK_TRANS_FACES(transpose),
            PARTIAL_FACE(
                partial_a=matmul_config.face_layout_config.partial_face_in0,
                partial_face_pack=partial_face_pack,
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
        ]
        # main's form has main's unpack mask of 8 tiles: a row of more tiles (full sync, ct_dim 9 to 12) keeps its block keys
        if tiny_rows and not tiny:
            # the reference of the tiny rows is the per-tile MOP: main's form runs it, whatever the forms table says, in the cell's in1 order
            templates = matmul_main_form(templates) + [
                t for t in templates if isinstance(t, MATMUL_IN1_ALT)
            ]
        elif (
            not end_fold
            and not tiny  # main's form drops MATMUL_TINY_ROWS
            and not in1_alt_forced  # main's form drops MATMUL_IN1_ALT
            and max(
                matmul_config.tile_dimensions.ct_dim,
                matmul_config.tile_dimensions.rt_dim,
            )
            <= 8
            and not matmul_keyed_cell(
                formats, matmul_config.dest_acc, templates, MATH_MATMUL_KEYED_STRIDE
            )
        ):
            templates = matmul_main_form(templates)
        return TestConfig(
            "sources/matmul_test.cpp",
            formats,
            templates=templates,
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
                **tile_geometry,
            ),
            dest_acc=matmul_config.dest_acc,
            uses_pack_api_shim=True,
        )

    configuration = make_config(row_mop, tiny_rows)
    if row_mop or tiny_rows:
        # The row MOP and the tiny rows must match the per-tile MOP bit for bit; the golden tolerance alone would
        # pass a result missing fidelity phases. Build both first: compile-producer skips at run().
        per_tile = make_config(False)
        configuration.prepare()
        per_tile.prepare()
    res_from_L1 = configuration.run().result

    res_tensor = torch.tensor(res_from_L1, dtype=torch_format)
    if row_mop or tiny_rows:
        per_tile_tensor = torch.tensor(per_tile.run().result, dtype=torch_format)
        bits = torch.int32 if torch_format == torch.float32 else torch.int16
        n_diff = int((res_tensor.view(bits) != per_tile_tensor.view(bits)).sum())
        assert (
            n_diff == 0
        ), f"Row MOP differs from the per-tile MOP in {n_diff} elements"

    if tile_geometry:
        # the result comes back as num_faces * face_rows * 16 datums per tile: put each tile back in a full tile slot
        res_elements_per_tile = num_faces * tile_geometry["face_r_dim_res"] * FACE_DIM
        res_tensor = torch.nn.functional.pad(
            res_tensor.view(-1, res_elements_per_tile),
            (0, FACE_DIM * FACE_DIM * 4 - res_elements_per_tile),
        ).flatten()

    # Convert golden tensor to L1 memory view for comparison
    golden_tensor = convert_to_l1_view(
        golden_tensor,
        (in0_dimensions[0], in1_dimensions[1]),
        tile_dimensions=[in0_tile_r_dim, in1_tile_c_dim],
    )
    golden_tensor = golden_tensor.repeat(num_blocks)

    assert len(res_tensor) == len(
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
