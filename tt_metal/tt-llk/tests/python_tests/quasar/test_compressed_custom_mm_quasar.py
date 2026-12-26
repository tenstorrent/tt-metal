# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

"""Quasar test for the compressed_custom_mm LLK.

Exercises _llk_unpack_compressed_custom_mm_ / _llk_math_compressed_custom_mm_, the Quasar version of
the Blackhole compressed_custom_mm (test_matmul_custom_compressed.py): in0 [M, kt_dim * 32] with
M in {1, 2, 4, 8}, times in1 [kt_dim * 32, ct_dim * 32], where every in1 tile has its own MX format
and all-zero tiles are not stored.

As in the Blackhole test, all three inputs are written to L1 already packed, and the golden
multiplies in1 after MX quantization, so the quantization error does not count against the result.

The output of the op has to fit one Dest section, so no shape here switches Dest banks.
"""

import pytest
import torch
from helpers.compressed_mx_utils import (
    ZERO_TILE,
    assign_random,
    assign_uniform,
    assign_with_zero_rows,
    pack_compressed_in1,
)
from helpers.compressed_utils import DEEPSEEK_T420, FMT_CODE, generate_exact_assignment
from helpers.custom_mm_utils import dense_result_rowmajor, pack_in0_faces
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import TILE_DIM, MatmulGolden, get_golden_generator
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    format_dict,
    format_tile_sizes,
)
from helpers.param_config import parametrize, runtime
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.target_config import TestTargetConfig
from helpers.test_config import TestConfig
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    IN_FACE_DIMS,
    MATH_FIDELITY,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    TILE_COUNT,
)
from helpers.tile_constants import calculate_tile_size_bytes
from helpers.tile_shape import construct_tile_shape
from helpers.utils import matmul_acc_atol, passed_test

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

# (ct_dim, kt_dim, M): a single tile, the widest output that fits the Dest section with 8 and with 1
# in0 rows, and two small grids for M = 4 and M = 2, the first of them with odd sizes.
CT_KT_ROWS = [
    (1, 1, 1),
    (32, 2, 8),
    (32, 8, 1),
    (5, 3, 4),
    (2, 4, 2),
]
# Where in0 starts in its L1 buffer, in tiles, for the shapes above. The kernel takes that index as an
# argument, and the DeepSeek test covers index 0.
IN0_START_TILE = 3

# The shapes (M, K, N in datums) and the DEEPSEEK_T420 weight mix of the Blackhole
# test_matmul_custom_compressed_deepseek, each BFP format mapped to the MX format of the same width.
# The face test uses the shapes, the map and the stimuli too.
DEEPSEEK_SHAPES = [
    (1, 256, 64),  #  8x2
    (1, 896, 32),  # 28x1
    (1, 256, 224),  #  8x7
    (1, 1792, 32),  # 56x1
]
BFP_CODE_TO_MX = {
    FMT_CODE["bfp8"]: DataFormat.MxInt8,
    FMT_CODE["bfp4"]: DataFormat.MxInt4,
    FMT_CODE["bfp2"]: DataFormat.MxInt2,
    FMT_CODE["bfp0"]: ZERO_TILE,
}
# Zero-mean inputs: with [0, 1] every output of a long K lands near K / 4 and PCC says little.
DEEPSEEK_STIMULI_SPEC = StimuliSpec.uniform(low=-1.0, high=1.0)

# The packed inputs are written to L1 as they are. StimuliConfig only reserves their space, counted in
# Float16_b tiles of the output shape (2 * M * 16 datums).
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
    in0_rows,
    assignment,
    spec=StimuliSpec.uniform(low=0.0, high=1.0),
    in0_start_tile=0,
    *,
    kernel_templates=(),
    pack_in1=pack_compressed_in1,
    requires_vector_ext=False,
    ttsim_skip_reason=TTSIM_SKIP_REASON,
):
    """Run one variant and check it against the golden.

    The keyword arguments select the kernel. Their defaults are the tile version of this module;
    test_face_compressed_custom_mm_quasar.py passes the template parameter, the in1 packing, the
    build option and the ttsim skip reason of the face version.
    """
    if TestTargetConfig().runs_on_ttsim():
        pytest.skip(ttsim_skip_reason)

    torch_format = format_dict[FORMATS.output_format]

    in0_dimensions = [in0_rows, kt_dim * TILE_DIM]
    in1_dimensions = [kt_dim * TILE_DIM, ct_dim * TILE_DIM]
    # An in0 tile and an output tile are [M, 32], a weight tile is [32, 32].
    tile_dimensions = [in0_rows, TILE_DIM]
    in0_tile_shape = construct_tile_shape(tile_dimensions)
    in1_tile_shape = construct_tile_shape([TILE_DIM, TILE_DIM])

    # The in0 buffer has in0_start_tile tiles in front of in0. They hold other values, so a kernel
    # that does not start at the index it is given fails the check.
    in0_buffer_tiles = in0_start_tile + kt_dim
    in0_buffer_dimensions = [in0_rows, in0_buffer_tiles * TILE_DIM]

    src_A, _, src_B, _ = generate_stimuli(
        stimuli_format_A=FORMATS.input_format,
        input_dimensions_A=in0_buffer_dimensions,
        stimuli_format_B=FORMATS.input_format,  # Float16_b here, packed to MX below
        input_dimensions_B=in1_dimensions,
        spec_A=spec,
        spec_B=spec,
    )
    in0_buffer = src_A.reshape(in0_buffer_dimensions).to(torch_format)
    in0 = in0_buffer[:, in0_start_tile * TILE_DIM :]
    in1 = src_B.reshape(in1_dimensions).to(torch_format)

    in1_stream, metadata, in1_dequant = pack_in1(in1, kt_dim, ct_dim, assignment)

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
    ).reshape(in0_rows, ct_dim * TILE_DIM)

    # An in0 tile in L1 is two M x 16 faces, the layout the Blackhole custom_mm tests use.
    in0_faces = pack_in0_faces(in0_buffer, in0_buffer_tiles, FORMATS.input_format)

    configuration = TestConfig(
        "sources/quasar/compressed_custom_mm_quasar_test.cpp",
        FORMATS,
        templates=[
            MATH_FIDELITY(FIDELITY),
            DEST_SYNC(DestSync.Half),
            *kernel_templates,
        ],
        runtimes=[
            CRK_TILE_DIMM(c_dimm=ct_dim, r_dimm=1, k_dimm=kt_dim),
            # The tiles of the in0 buffer: in0 is the last kt_dim of them.
            TILE_COUNT(tile_cnt=in0_buffer_tiles),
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
            buffer_A=in0_faces,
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
            tile_count_res=ct_dim,
            num_faces=in0_tile_shape.total_num_faces(),
            face_r_dim=in0_tile_shape.face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        unpack_to_dest=False,
        dest_acc=DestAccumulation.No,
        requires_vector_ext=requires_vector_ext,
    )

    res_from_L1 = configuration.run().result
    res_tensor = dense_result_rowmajor(
        torch.tensor(res_from_L1, dtype=torch_format), ct_dim, in0_rows
    )

    assert (
        res_tensor.numel() == golden_tensor.numel()
    ), "Result tensor and golden tensor are not of the same length"

    assert passed_test(
        golden_tensor.flatten(),
        res_tensor.flatten(),
        FORMATS.output_format,
        custom_atol=matmul_acc_atol(golden_tensor, kt_dim),
    ), "Assert against golden failed"


# Every axis only changes what is written to L1 and the runtime parameters, so all variants of a test
# share one build.
@pytest.mark.quasar
@parametrize(
    weight_assignment=runtime(list(WEIGHT_ASSIGNMENTS)),
    ct_kt_rows=runtime(CT_KT_ROWS),
)
def test_compressed_custom_mm_quasar(weight_assignment, ct_kt_rows):
    ct_dim, kt_dim, in0_rows = ct_kt_rows
    assignment = WEIGHT_ASSIGNMENTS[weight_assignment](kt_dim, ct_dim)
    run_compressed_custom_mm(
        ct_dim, kt_dim, in0_rows, assignment, in0_start_tile=IN0_START_TILE
    )


@pytest.mark.quasar
@parametrize(shape=runtime(DEEPSEEK_SHAPES))
def test_compressed_custom_mm_quasar_deepseek(shape):
    # parametrize passes the value of a single axis wrapped in a 1-tuple.
    ((M, K, N),) = shape
    codes = generate_exact_assignment(K, N, DEEPSEEK_T420)
    run_compressed_custom_mm(
        N // TILE_DIM,
        K // TILE_DIM,
        M,
        [BFP_CODE_TO_MX[code] for code in codes],
        spec=DEEPSEEK_STIMULI_SPEC,
    )
