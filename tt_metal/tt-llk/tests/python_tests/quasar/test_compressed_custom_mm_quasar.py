# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar test for the compressed_custom_mm LLK.

Exercises _llk_unpack_compressed_custom_mm_ / _llk_math_compressed_custom_mm_, the Quasar version of
the Blackhole compressed_custom_mm (test_matmul_custom_compressed.py): in0 [rt_dim, kt_dim] tiles of
[M, 32] with M in {1, 2, 4, 8, 16, 32}, times in1 [kt_dim * 32, ct_dim * 32], where every in1 tile
has its own MX format and all-zero tiles are not stored.

As in the Blackhole test, all three inputs are written to L1 already packed, and the golden
multiplies in1 after MX quantization, so the quantization error does not count against the result.

One call of the op has to fit one Dest section. An output that does not fit runs as blocks of one
section each: the test source calls the op once per block and hands the section to the packer after
every block. The widest shape of the sweep takes three sections, so in SyncHalf mode the op also
runs in the second Dest bank and in the first one again. All tests run on a 16-bit and on a 32-bit
Dest, each in both Dest sync modes. Where kt_dim is even, every test but the DeepSeek in0 block test
also splits the K tiles over two execute calls of the op, see CALL_MODES: the result is that of one
call.

The first two tests have one tile-row of in0 tiles of up to 8 rows. The in0 block tests add
[16, 32] and [32, 32] in0 tiles and in0 of more than one tile-row, where the op passes over the
weight tiles once per tile-row.
"""

import pytest
import torch
from helpers.compressed_mx_utils import (
    MIN_FACE_DEST_ROWS,
    ZERO_TILE,
    assign_random,
    assign_uniform,
    assign_with_zero_rows,
    columns_per_block,
    in0_from_buffer,
    output_tile_dest_rows,
    pack_compressed_in1,
)
from helpers.compressed_utils import DEEPSEEK_T420, FMT_CODE, generate_exact_assignment
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import TILE_DIM, MatmulGolden, get_golden_generator
from helpers.llk_params import (
    DestAccumulation,
    MathFidelity,
    PerfRunType,
    format_dict,
    format_tile_sizes,
)
from helpers.matmul_sweep import matmul_tile_count
from helpers.param_config import (
    max_dest_tiles,
    parametrize,
    quasar_dest_sync_modes,
    runtime,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.target_config import TestTargetConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    IN_FACE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    NUM_EXECUTE_CALLS,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    START_L1_TILE_IDX_0,
    TILE_COUNT,
)
from helpers.tile_constants import MAX_FACE_R_DIM, calculate_tile_size_bytes
from helpers.tile_shape import construct_tile_shape
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import matmul_acc_atol, passed_test
from test_matmul_custom_compressed import DEEPSEEK_SHAPES

# in0 and the output are Float16_b. The format of an in1 tile comes from the metadata; the in1 buffer
# descriptor is programmed with MxInt8. Every weight format unpacks to Float16_b.
FORMATS = InputOutputFormat(
    DataFormat.Float16_b, DataFormat.Float16_b, input_format_B=DataFormat.MxInt8
)
# The only fidelity Quasar runs on Float16_b sources, see get_valid_math_fidelities.
FIDELITY = MathFidelity.LoFi

# How the weight tiles get their formats: one format for all of them, a random mix with zero tiles,
# a mix where every odd k-row has zero tiles only, and zero tiles only. With zero tiles only nothing
# is stored: the weight stream is empty and the op pushes no ARG FIFO entry.
WEIGHT_ASSIGNMENTS = {
    "mxint8": lambda kt, ct: assign_uniform(kt, ct, DataFormat.MxInt8),
    "mxint4": lambda kt, ct: assign_uniform(kt, ct, DataFormat.MxInt4),
    "mxint2": lambda kt, ct: assign_uniform(kt, ct, DataFormat.MxInt2),
    "mixed": assign_random,
    "zero_rows": assign_with_zero_rows,
    "all_zero": lambda kt, ct: assign_uniform(kt, ct, ZERO_TILE),
}

# Both Dest widths and both Dest sync modes. The op itself knows neither: the products are accumulated
# at the width the math and the pack thread configure, and the two set how many output tiles a Dest
# section holds, half as many on a 32-bit Dest and twice as many in SyncFull mode.
DEST_ACC_MODES = [DestAccumulation.No, DestAccumulation.Yes]
DEST_SYNC_MODES = quasar_dest_sync_modes()
# The Dest rows of the 32x32 tile that max_dest_tiles counts in.
FULL_TILE_DEST_ROWS = output_tile_dest_rows(TILE_DIM)
# The rows of a [16, 32] in0 tile, the tallest tile of two faces.
HALF_TILE_ROWS = MAX_FACE_R_DIM
# The tallest in0 tile with the smallest output tile there is in Dest: a face of it takes
# MIN_FACE_DEST_ROWS rows there, and so does the face of a shorter tile.
SHORT_IN0_TILE_ROWS = MIN_FACE_DEST_ROWS

# The Dest sections of the widest output of the sweep. In SyncHalf mode three is the smallest count
# that comes back to the bank it started in.
DEST_SECTIONS_OF_WIDE_OUTPUT = 3
# The tile-rows of the in0 block shapes whose columns are counted from what fits the Dest section
# under that many tile-rows.
TWO_TILE_ROWS = 2


def max_output_tiles(dest_acc, dest_sync, in0_tile_rows):
    """Output tiles that fit the Dest section. An output tile has the rows of an in0 tile.

    Up to [8, 32] that is 32 tiles in SyncHalf mode on a 16-bit Dest and 16 on a 32-bit one, and
    twice that in SyncFull mode. A [16, 32] tile takes the Dest rows of two of them and a [32, 32]
    tile those of four.
    """
    section_dest_rows = max_dest_tiles(dest_acc, dest_sync) * FULL_TILE_DEST_ROWS
    return section_dest_rows // output_tile_dest_rows(in0_tile_rows)


def sweep_shapes(dest_acc, dest_sync):
    """The (ct_dim, kt_dim, M) of the sweep for one Dest width and sync mode.

    A single tile, the widest output that fits the Dest section with 8 and with 1 in0 rows, two
    small grids for M = 4 and M = 2, the first of them with odd sizes, and an output of three Dest
    sections, which in SyncHalf mode walks the Dest banks 0, 1, 0.
    """
    widest = max_output_tiles(dest_acc, dest_sync, SHORT_IN0_TILE_ROWS)
    return [
        (1, 1, 1),
        (widest, 2, 8),
        (widest, 8, 1),
        (5, 3, 4),
        (2, 4, 2),
        (DEST_SECTIONS_OF_WIDE_OUTPUT * widest, 2, 4),
    ]


def in0_block_shapes(dest_acc, dest_sync):
    """The (ct_dim, rt_dim, kt_dim, M) of the in0 block sweep for one Dest width and sync mode.

    [32, 32] in0 tiles: a single tile, one tile-row with the widest output that fits the Dest
    section, as many tile-rows as fit it with one output tile each, two tile-rows that fill it, two
    tile-rows with an output of three Dest sections, and two tile-rows of one and a half times the
    columns that fit the section. Every block has the same number of columns, so those run as
    blocks of fewer columns than fit: six columns as two blocks of three where four fit.
    [16, 32] tiles: one tile-row that fills the section, two tile-rows with odd
    sizes, and two tile-rows with an output of three Dest sections, where the packer skips the
    columns of the other blocks counted in the faces of a two-face output tile. Then tiles of 8
    rows and of 1 row in more than one tile-row. The last shape passes over 18 weight tiles per
    tile-row, two groups of the unpack loop and two tiles more.
    """
    full_tiles = max_output_tiles(dest_acc, dest_sync, TILE_DIM)
    half_tiles = max_output_tiles(dest_acc, dest_sync, HALF_TILE_ROWS)
    # The columns that fit the section under TWO_TILE_ROWS tile-rows, and for the [32, 32] tiles
    # half as many again, which is not a whole number of sections.
    full_columns = full_tiles // TWO_TILE_ROWS
    half_columns = half_tiles // TWO_TILE_ROWS
    uneven_columns = full_columns + full_columns // 2
    return [
        (1, 1, 1, TILE_DIM),
        (full_tiles, 1, 2, TILE_DIM),
        (1, full_tiles, 1, TILE_DIM),
        (full_columns, TWO_TILE_ROWS, 4, TILE_DIM),
        (DEST_SECTIONS_OF_WIDE_OUTPUT * full_columns, TWO_TILE_ROWS, 2, TILE_DIM),
        (uneven_columns, TWO_TILE_ROWS, 2, TILE_DIM),
        (half_tiles, 1, 2, HALF_TILE_ROWS),
        (3, 2, 3, HALF_TILE_ROWS),
        (DEST_SECTIONS_OF_WIDE_OUTPUT * half_columns, TWO_TILE_ROWS, 2, HALF_TILE_ROWS),
        (3, 4, 2, SHORT_IN0_TILE_ROWS),
        (2, 3, 9, 1),
    ]


# How the K tiles of a Dest section of output are split over back to back execute calls of the op,
# which all accumulate into the same output tiles:
#   one_call          all K tiles in one call
#   two_calls         two calls, and one init and one uninit for the whole variant
#   two_calls_reinit  two calls with an init and an uninit each, so a call starts right after the
#                     uninit of the one before
# With two calls the test source also holds the math thread of a functional run back in front of each
# of them. The unpack thread then runs ahead of math: it fills the ARG FIFO where a call has enough
# tiles, and it reaches the end of a call while math is still behind. A perf run has no such wait.
CALL_MODES = {
    "one_call": dict(num_calls=1),
    "two_calls": dict(num_calls=2),
    "two_calls_reinit": dict(num_calls=2, init_per_call=True),
}


def call_modes(kt_dim):
    """The CALL_MODES that give every call the same share of kt_dim K tiles."""
    return [
        name for name, mode in CALL_MODES.items() if kt_dim % mode["num_calls"] == 0
    ]


# Where in0 starts in its L1 buffer, in tiles, for the shapes above. The kernel takes that index as an
# argument, and the DeepSeek tests cover index 0.
IN0_START_TILE = 3

# The weight mixes of the in0 block sweep. The formats of the weight tiles go through the same unpack
# path whatever in0 is, so the sweep has the two mixes with zero tiles and not every format on its own.
IN0_BLOCK_WEIGHT_ASSIGNMENTS = ["mixed", "zero_rows"]


def in0_block_weight_assignments(ct_rt_kt_rows):
    """The IN0_BLOCK_WEIGHT_ASSIGNMENTS of one in0 block shape.

    With one K tile the grid of weight tiles has one row, so zero_rows zeroes none and is the mixed
    mix again. It is left out there.
    """
    _, _, kt_dim, _ = ct_rt_kt_rows
    return [
        name
        for name in IN0_BLOCK_WEIGHT_ASSIGNMENTS
        if kt_dim > 1 or name != "zero_rows"
    ]


# The tile-rows of [32, 32] in0 tiles that the DeepSeek weight grids are run under.
DEEPSEEK_IN0_BLOCK_RT_DIMS = [1, 2]

# The DeepSeek test runs DEEPSEEK_SHAPES (M, K, N in datums) and the DEEPSEEK_T420 weight mix of the
# Blackhole test_matmul_custom_compressed_deepseek, each BFP format mapped to the MX format of the same
# width. The face test uses the shapes, the map and the stimuli too.
BFP_CODE_TO_MX = {
    FMT_CODE["bfp8"]: DataFormat.MxInt8,
    FMT_CODE["bfp4"]: DataFormat.MxInt4,
    FMT_CODE["bfp2"]: DataFormat.MxInt2,
    FMT_CODE["bfp0"]: ZERO_TILE,
}
# The weight grids of DEEPSEEK_SHAPES, (K, N) in datums, for the test that runs them under in0 tiles of
# its own.
DEEPSEEK_WEIGHT_GRIDS = [(K, N) for _, K, N in DEEPSEEK_SHAPES]
# Zero-mean inputs: with [0, 1] every output of a long K lands near K / 4 and PCC says little.
DEEPSEEK_STIMULI_SPEC = StimuliSpec.uniform(low=-1.0, high=1.0)

# The packed inputs are written to L1 as they are. StimuliConfig only reserves their space, counted in
# Float16_b tiles of the output shape (M * 32 datums).
_RESERVATION_FORMAT = DataFormat.Float16_b

# Quasar ttsim does not model the unpacker ARG FIFO. It stops at the config write that turns the FIFO
# on, which is the first thing the unpack init does, so the op cannot run there.
# The skip goes when a ttsim release models the ARG FIFO: the tests then run there as they are. No
# ttsim issue asks for that yet, so the reason carries the ttsim message and no issue number.
TTSIM_SKIP_REASON = (
    "Quasar ttsim does not implement the unpacker ARG FIFO "
    "(UnsupportedFunctionality: tensix_cfg_wr32: THCON_UNPACKER0_REG0_ENABLE_ARG_FIFO)."
)


def _reserved_tiles(num_bytes, tile_dimensions):
    """Tiles of _RESERVATION_FORMAT that hold num_bytes of packed data, at least one."""
    tile_size = calculate_tile_size_bytes(
        _RESERVATION_FORMAT, tile_dimensions, format_tile_sizes
    )
    return max(1, -(-num_bytes // tile_size))


def run_compressed_custom_mm(
    ct_dim,
    kt_dim,
    in0_tile_rows,
    assignment,
    dest_acc,
    dest_sync,
    spec=StimuliSpec.uniform(low=0.0, high=1.0),
    in0_start_tile=0,
    num_calls=1,
    init_per_call=False,
    rt_dim=1,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
    loop_factor=1,
    kernel_templates=(),
    pack_in1=pack_compressed_in1,
    requires_vector_ext=False,
    ttsim_skip_reason=TTSIM_SKIP_REASON,
):
    """Run one variant: check it against the golden, or measure it when is_perf is set.

    in0 is rt_dim tile-rows of kt_dim tiles of [in0_tile_rows, 32].

    The first four keyword-only arguments are the perf controls a perf test of the op passes. The
    test source implements the L1_TO_L1 run type only, see there.

    The other keyword-only arguments select the kernel. Their defaults are the tile version of this
    module; test_face_compressed_custom_mm_quasar.py passes the template parameter, the in1
    packing, the build option and the ttsim skip reason of the face version.
    """
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]

    if TestTargetConfig().runs_on_ttsim():
        pytest.skip(ttsim_skip_reason)

    # The test source runs an output that does not fit one Dest section as blocks of one section.
    ct_dim_per_block = columns_per_block(
        ct_dim, rt_dim, max_output_tiles(dest_acc, dest_sync, in0_tile_rows)
    )
    assert kt_dim % num_calls == 0, "Every call takes the same share of the K tiles"

    torch_format = format_dict[FORMATS.output_format]

    in0_dimensions = [rt_dim * in0_tile_rows, kt_dim * TILE_DIM]
    in1_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]
    out_dimensions = [rt_dim * in0_tile_rows, ct_dim * TILE_DIM]
    # An in0 tile and an output tile are [M, 32], a weight tile is [32, 32].
    tile_dimensions = [in0_tile_rows, TILE_DIM]
    in0_tile_shape = construct_tile_shape(tile_dimensions)
    in1_tile_shape = construct_tile_shape([TILE_DIM, TILE_DIM])

    # The in0 buffer is generated as one row of tiles, in the order the tiles have in L1: the tile-rows
    # of in0 one after another, behind in0_start_tile tiles that are not part of in0. Those hold other
    # values, so a kernel that does not start at the index it is given fails the check.
    in0_buffer_tiles = in0_start_tile + rt_dim * kt_dim
    in0_buffer_dimensions = [in0_tile_rows, in0_buffer_tiles * TILE_DIM]

    src_A, _, src_B, _ = generate_stimuli(
        stimuli_format_A=FORMATS.input_format,
        input_dimensions_A=in0_buffer_dimensions,
        stimuli_format_B=FORMATS.input_format,  # Float16_b here, packed to MX below
        input_dimensions_B=in1_dimensions,
        spec_A=spec,
        spec_B=spec,
    )
    in0_buffer = src_A.reshape(in0_buffer_dimensions).to(torch_format)
    in0 = in0_from_buffer(in0_buffer, in0_start_tile, rt_dim)
    in1 = src_B.reshape(in1_dimensions).to(torch_format)

    in1_stream, metadata, in1_dequant = pack_in1(
        in1, kt_dim, ct_dim, assignment, ct_dim_per_block
    )

    # An in0 tile in L1 is its faces one after another: two M x 16 faces up to [16, 32], the layout
    # the Blackhole custom_mm tests use, and the four 16 x 16 faces of a [32, 32] tile.
    in0_tiles = tilize_block(
        in0_buffer,
        in0_buffer_dimensions,
        FORMATS.input_format,
        tile_dimensions=tile_dimensions,
    )
    in0_l1 = bytes(StimuliConfig.get_packer(FORMATS.input_format)(in0_tiles.flatten()))

    test_config_kwargs = dict(
        test_name="sources/quasar/compressed_custom_mm_quasar_test.cpp",
        formats=FORMATS,
        templates=[
            LOOP_FACTOR(loop_factor),
            MATH_FIDELITY(FIDELITY),
            DEST_SYNC(dest_sync),
        ]
        + list(kernel_templates),
        runtimes=[
            CRK_TILE_DIMM(c_dimm=ct_dim, r_dimm=rt_dim, k_dimm=kt_dim),
            # One multiply-accumulate per weight tile and tile-row of in0: a perf run divides the
            # cycles of its tile loop by this count.
            TILE_COUNT(
                tile_cnt=matmul_tile_count(rt_dim=rt_dim, ct_dim=ct_dim, kt_dim=kt_dim)
            ),
            START_L1_TILE_IDX_0(start_l1_tile_idx_0=in0_start_tile),
            NUM_EXECUTE_CALLS(num_execute_calls=num_calls, init_per_call=init_per_call),
            IN_FACE_DIMS(
                in0_face_r_dim=in0_tile_shape.face_r_dim,
                in0_face_c_dim=in0_tile_shape.face_c_dim,
                in1_face_r_dim=in1_tile_shape.face_r_dim,
                in1_face_c_dim=in1_tile_shape.face_c_dim,
            ),
            NUM_FACES_R_DIM(
                num_faces_r_dim_A=in0_tile_shape.num_faces_r_dim,
                num_faces_r_dim_B=in1_tile_shape.num_faces_r_dim,
            ),
            NUM_FACES_C_DIM(
                num_faces_c_dim_A=in0_tile_shape.num_faces_c_dim,
                num_faces_c_dim_B=in1_tile_shape.num_faces_c_dim,
            ),
        ],
        variant_stimuli=StimuliConfig(
            buffer_A=in0_l1,
            stimuli_A_format=FORMATS.input_format,
            tile_count_A=in0_buffer_tiles,
            # An empty stream has nothing to write, and the op reads nothing from its reserved tile.
            buffer_B=in1_stream or None,
            stimuli_B_format=_RESERVATION_FORMAT,
            tile_count_B=_reserved_tiles(len(in1_stream), tile_dimensions),
            buffer_C=metadata,
            stimuli_C_format=_RESERVATION_FORMAT,
            tile_count_C=_reserved_tiles(len(metadata), tile_dimensions),
            stimuli_res_format=FORMATS.output_format,
            tile_count_res=rt_dim * ct_dim,
            num_faces=in0_tile_shape.total_num_faces(),
            face_r_dim=in0_tile_shape.face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        unpack_to_dest=False,
        dest_acc=dest_acc,
        requires_vector_ext=requires_vector_ext,
    )
    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    # The golden and the check are for a functional run only.
    golden_tensor = get_golden_generator(MatmulGolden)(
        in0,
        in1_dequant,
        FORMATS.output_format,
        FIDELITY,
        input_A_dimensions=in0_dimensions,
        input_B_dimensions=in1_dimensions,
        tilize=False,
        input_A_format=FORMATS.input_format,
        # in1_dequant holds what the MX tiles unpack to.
        input_B_format=FORMATS.input_format,
        # On a 16-bit Dest the golden rounds the sum to Float16_b once per K tile.
        dest_acc=dest_acc,
    ).reshape(out_dimensions)

    # The output tiles are in L1 in row-major order, each as its faces one after another.
    res_from_L1 = configuration.run().result
    res_tensor = untilize_block(
        torch.tensor(res_from_L1, dtype=torch_format),
        FORMATS.output_format,
        dimensions=out_dimensions,
        tile_dimensions=tile_dimensions,
    )

    assert (
        res_tensor.numel() == golden_tensor.numel()
    ), "Result tensor and golden tensor are not of the same length"

    # A 16-bit Dest is rounded after every MVMUL, and an output takes two of them per K tile, one for
    # each K face of the in0 tile. The golden rounds once per K tile, so the two drift apart as kt_dim
    # grows. Measured on the emulator with MxInt8 weights, zero-mean inputs and 1024 outputs: the
    # largest |result - golden| is 0.125 at kt_dim 8 and 1.0 at kt_dim 56, for a mean |golden| of 4.4
    # and 11.2, and 2 and 47 outputs are outside the tolerance of the output format. The K-scaled
    # atol is 0.18 and 3.13 there. So it stays on a 16-bit Dest: without it the DeepSeek shapes 28x1
    # and 56x1 fail, with 1 and 4 of their 32 outputs outside. A golden that rounds after every K
    # face gives the device result of all four DeepSeek shapes bit for bit.
    # A 32-bit Dest keeps the sum wide and is held to the tolerance of the output format.
    custom_atol = (
        matmul_acc_atol(golden_tensor, kt_dim)
        if dest_acc == DestAccumulation.No
        else None
    )
    assert passed_test(
        golden_tensor.flatten(),
        res_tensor.flatten(),
        FORMATS.output_format,
        custom_atol=custom_atol,
    ), "Assert against golden failed"


# The sweeps of the tests. They are at module level so that a perf module can build its own from
# them, with the axes it does not measure narrowed in a copy, as perf_sfpu_ema_quasar.py narrows
# dest_sync to the SyncHalf of perf runs. The Dest width and the Dest sync mode are build parameters,
# so a test has one build per pair of them. Every other axis only changes what is written to L1 and
# the runtime parameters.
COMPRESSED_CUSTOM_MM_SWEEP = dict(
    dest_acc=DEST_ACC_MODES,
    dest_sync=DEST_SYNC_MODES,
    weight_assignment=runtime(list(WEIGHT_ASSIGNMENTS)),
    ct_kt_rows=runtime(sweep_shapes),
    calls=runtime(lambda ct_kt_rows: call_modes(ct_kt_rows[1])),
)
COMPRESSED_CUSTOM_MM_DEEPSEEK_SWEEP = dict(
    dest_acc=DEST_ACC_MODES,
    dest_sync=DEST_SYNC_MODES,
    shape=runtime(DEEPSEEK_SHAPES),
    calls=runtime(lambda shape: call_modes(shape[1] // TILE_DIM)),
)
COMPRESSED_CUSTOM_MM_IN0_BLOCK_SWEEP = dict(
    dest_acc=DEST_ACC_MODES,
    dest_sync=DEST_SYNC_MODES,
    ct_rt_kt_rows=runtime(in0_block_shapes),
    weight_assignment=runtime(in0_block_weight_assignments),
    calls=runtime(lambda ct_rt_kt_rows: call_modes(ct_rt_kt_rows[2])),
)
COMPRESSED_CUSTOM_MM_DEEPSEEK_IN0_BLOCK_SWEEP = dict(
    dest_acc=DEST_ACC_MODES,
    dest_sync=DEST_SYNC_MODES,
    weight_grid=runtime(DEEPSEEK_WEIGHT_GRIDS),
    rt_dim=runtime(DEEPSEEK_IN0_BLOCK_RT_DIMS),
)


@pytest.mark.quasar
@parametrize(**COMPRESSED_CUSTOM_MM_SWEEP)
def test_compressed_custom_mm_quasar(
    dest_acc, dest_sync, weight_assignment, ct_kt_rows, calls
):
    ct_dim, kt_dim, in0_tile_rows = ct_kt_rows
    assignment = WEIGHT_ASSIGNMENTS[weight_assignment](kt_dim, ct_dim)
    run_compressed_custom_mm(
        ct_dim,
        kt_dim,
        in0_tile_rows,
        assignment,
        dest_acc,
        dest_sync,
        in0_start_tile=IN0_START_TILE,
        **CALL_MODES[calls],
    )


@pytest.mark.quasar
@parametrize(**COMPRESSED_CUSTOM_MM_DEEPSEEK_SWEEP)
def test_compressed_custom_mm_quasar_deepseek(dest_acc, dest_sync, shape, calls):
    M, K, N = shape
    codes = generate_exact_assignment(K, N, DEEPSEEK_T420)
    run_compressed_custom_mm(
        N // TILE_DIM,
        K // TILE_DIM,
        M,
        [BFP_CODE_TO_MX[code] for code in codes],
        dest_acc,
        dest_sync,
        spec=DEEPSEEK_STIMULI_SPEC,
        **CALL_MODES[calls],
    )


@pytest.mark.quasar
@parametrize(**COMPRESSED_CUSTOM_MM_IN0_BLOCK_SWEEP)
def test_compressed_custom_mm_quasar_in0_block(
    dest_acc, dest_sync, ct_rt_kt_rows, weight_assignment, calls
):
    ct_dim, rt_dim, kt_dim, in0_tile_rows = ct_rt_kt_rows
    assignment = WEIGHT_ASSIGNMENTS[weight_assignment](kt_dim, ct_dim)
    run_compressed_custom_mm(
        ct_dim,
        kt_dim,
        in0_tile_rows,
        assignment,
        dest_acc,
        dest_sync,
        in0_start_tile=IN0_START_TILE,
        rt_dim=rt_dim,
        **CALL_MODES[calls],
    )


# The weight grids and the weight mix of the DeepSeek test under [32, 32] in0 tiles, in one and in two
# tile-rows, each as one execute call. The 8x7 grid has seven columns, so where its output does not
# fit one Dest section it runs as seven blocks of one column.
@pytest.mark.quasar
@parametrize(**COMPRESSED_CUSTOM_MM_DEEPSEEK_IN0_BLOCK_SWEEP)
def test_compressed_custom_mm_quasar_deepseek_in0_block(
    dest_acc, dest_sync, weight_grid, rt_dim
):
    K, N = weight_grid
    in0_tile_rows = TILE_DIM
    codes = generate_exact_assignment(K, N, DEEPSEEK_T420)
    run_compressed_custom_mm(
        N // TILE_DIM,
        K // TILE_DIM,
        in0_tile_rows,
        [BFP_CODE_TO_MX[code] for code in codes],
        dest_acc,
        dest_sync,
        spec=DEEPSEEK_STIMULI_SPEC,
        rt_dim=rt_dim,
    )
