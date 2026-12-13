# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from dataclasses import dataclass

import torch
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.data_format_inference import unpacks_to_dest
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    BroadcastGolden,
    get_golden_generator,
    quantize_input_to_unpack_format,
    truncate_to_tf32,
)
from helpers.llk_params import (
    BlocksCalculationAlgorithm,
    BroadcastType,
    DestAccumulation,
    DestSync,
    PerfRunType,
    format_dict,
)
from helpers.param_config import (
    generate_perf_input_dimensions,
    get_num_blocks_and_num_tiles_in_block,
    input_output_formats,
    parametrize,
    select_perf_tile_sizes,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli, signed_cancelling_operands
from helpers.test_variant_parameters import (
    ACC_TO_DEST,
    BROADCAST_TYPE,
    DEST_SYNC,
    LOOP_FACTOR,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    SEED_BROADCAST_TYPE,
    TEST_FACE_DIMS,
    TILE_COUNT,
    TemplateParameter,
    generate_input_dim,
)
from helpers.tile_constants import get_tile_params
from helpers.tile_shape import construct_tile_shape
from helpers.utils import passed_test, result_tensor

supported_formats = [
    DataFormat.Int32,
    DataFormat.UInt32,
    DataFormat.UInt16,
    DataFormat.Float32,
    DataFormat.Float16_b,
    DataFormat.Bfp8_b,
]

# Eight 32-bit tiles fill DEST under DestSync.Full, so the multi-tile axis reaches DEST tiles 4-7.
NUM_TILES_32BIT_FULL_DEST = 8

# Sweep tile dimensions from tiny ([1,32]..[16,32]) through full ([32,32]).
# Tiny tiles have fewer faces (num_faces=2) and variable face_r_dim;
# full 32x32 tiles have 4 faces with face_r_dim=16.
# BroadcastType.None_ is a datacopy (unpack A -> DEST -> pack to L1).
# 32x32 tiles also run NUM_TILES_32BIT_FULL_DEST tiles stacked along rows so math writes DEST tile slots past 0;
# for 32-bit / dest-accumulation variants under DestSync.Half it also spans two blocks, using both DEST halves.
FULL_TILE_DIMENSIONS = [32, 32]
BCAST_TILE_DIMENSIONS = [
    [1, 32],
    [2, 32],
    [4, 32],
    [8, 32],
    [16, 32],
    FULL_TILE_DIMENSIONS,
]
BCAST_PERF_TILE_DIMENSIONS = [
    list(tile_dimensions)
    for tile_dimensions in select_perf_tile_sizes(BCAST_TILE_DIMENSIONS)
]
BCAST_FORMATS = input_output_formats(supported_formats, same=True)
BCAST_TYPES = [
    BroadcastType.None_,
    BroadcastType.Column,
    BroadcastType.Row,
    BroadcastType.Scalar,
]
BCAST_DEST_SYNC = DestSync.Half


@dataclass
class EXACT_COL_BCAST(TemplateParameter):
    """COL broadcast moves with MOVB2D, keeping -0.0 and NaN, instead of ELWADD with zero."""

    exact_col_bcast: bool = False

    def convert_to_cpp(self) -> str:
        return f"constexpr bool EXACT_COL_BCAST = {str(self.exact_col_bcast).lower()};"


@dataclass
class REINIT_PER_TILE(TemplateParameter):
    """Re-run the unpack and math broadcast inits before every tile, as production does when it
    interleaves a broadcast with other ops. The math side pays the zero-flag write that the
    interleaved op's reset forces in production; the caller sets one tile per Dest section.
    """

    reinit_per_tile: bool = False

    def convert_to_cpp(self) -> str:
        return f"constexpr bool REINIT_PER_TILE = {str(self.reinit_per_tile).lower()};"


def get_valid_dest_acc_bcast(formats):
    """32-bit formats require dest accumulation."""
    if formats.input_format.is_32_bit():
        return [DestAccumulation.Yes]
    return [DestAccumulation.Yes, DestAccumulation.No]


def _bfp8_b_tile_filter(formats, tile_dimensions):
    """Bfp8_b requires a minimum of 16 exponents per face (tile height >= 16)."""
    if formats.input_format == DataFormat.Bfp8_b:
        return [dims for dims in tile_dimensions if dims[0] >= 16]
    return tile_dimensions


def get_valid_tile_dimensions_bcast(formats):
    return _bfp8_b_tile_filter(formats, BCAST_TILE_DIMENSIONS)


def get_valid_perf_tile_dimensions_bcast(formats):
    return _bfp8_b_tile_filter(formats, BCAST_PERF_TILE_DIMENSIONS)


def _is_wh_row_dest_acc(dest_acc, broadcast_type):
    """WH plain (MOVB2D) row broadcast with dest accumulation is a known issue:
    https://github.com/tenstorrent/tt-llk/issues/1680
    """
    return (
        get_chip_architecture() == ChipArchitecture.WORMHOLE
        and broadcast_type == BroadcastType.Row
        and dest_acc == DestAccumulation.Yes
    )


def get_valid_broadcast_types(formats, dest_acc, tile_dimensions):
    broadcast_types = []
    for broadcast_type in BCAST_TYPES:
        # Data copy mechanism for SFPU (expects in low-bits) and Packer (expects in high-bits) conflict
        if (
            broadcast_type == BroadcastType.None_
            and dest_acc == DestAccumulation.Yes
            and formats.input_format == DataFormat.UInt16
        ):
            continue
        # TODO(#47328): Column broadcast for tiny tiles needs kernel support
        if (
            broadcast_type == BroadcastType.Column
            and tile_dimensions != FULL_TILE_DIMENSIONS
        ):
            continue
        if _is_wh_row_dest_acc(dest_acc, broadcast_type) and formats.input_format in (
            DataFormat.Float16_b,
            DataFormat.Bfp8_b,
        ):
            continue
        broadcast_types.append(broadcast_type)
    return broadcast_types


def get_valid_exact_col_bcast(formats, dest_acc, broadcast_type):
    """The exact COL broadcast applies to a 16-bit float Dst."""
    if (
        broadcast_type == BroadcastType.Column
        and dest_acc == DestAccumulation.No
        and formats.input_format == DataFormat.Float16_b
    ):
        return [False, True]
    return [False]


def get_valid_unpack_to_dest_bcast(formats, dest_acc, broadcast_type):
    """32-bit inputs at dest_acc=Yes unpack straight to Dest. A Float32 broadcast can also take
    the SrcB route, as Tf32 into 19-bit SrcB, then B2D into the 32-bit Dest. Int32 and UInt32
    cannot pass through SrcB, the NONE datacopy keeps its SrcA route, and the WH row route is
    the MOVB2D known issue in _is_wh_row_dest_acc."""
    default = unpacks_to_dest(formats.input_format, dest_acc)
    if (
        default
        and formats.input_format == DataFormat.Float32
        and broadcast_type != BroadcastType.None_
        and not _is_wh_row_dest_acc(dest_acc, broadcast_type)
    ):
        return [True, False]
    return [default]


# Production re-inits the broadcast per tile for full tiles of these formats (binary_ng row and column broadcast).
BCAST_REINIT_FORMATS = (DataFormat.Float16_b, DataFormat.Bfp8_b, DataFormat.Float32)


def _is_wh_unpack_to_dest_row_scalar(broadcast_type, unpack_to_dest):
    """WH unpack_to_dest_tile_done sets the UNP_A X end back to a full face after every tile, while
    the Row and Scalar init sets one row, so only a re-init keeps the one-row unpack. The per-tile
    re-init pair would then measure the re-init minus the saved unpack work."""
    return (
        get_chip_architecture() == ChipArchitecture.WORMHOLE
        and unpack_to_dest
        and broadcast_type in (BroadcastType.Row, BroadcastType.Scalar)
    )


def get_valid_reinit_per_tile_bcast(
    formats, tile_dimensions, broadcast_type, unpack_to_dest
):
    """Per-tile re-init of the 32x32 broadcasts production interleaves with other ops."""
    if (
        tile_dimensions == FULL_TILE_DIMENSIONS
        and formats.input_format in BCAST_REINIT_FORMATS
        and broadcast_type != BroadcastType.None_
        and not _is_wh_unpack_to_dest_row_scalar(broadcast_type, unpack_to_dest)
    ):
        return [False, True]
    return [False]


def get_valid_one_tile_per_section_bcast(
    formats,
    tile_dimensions,
    broadcast_type,
    input_dimensions,
    unpack_to_dest,
    reinit_per_tile,
):
    """The re-init runs one tile per Dest section, as the per-tile production loop acquires and
    commits. Its multi-tile no-reinit twin also runs at that section size, so their difference is
    the init cost alone."""
    if reinit_per_tile:
        return [True]
    if True in get_valid_reinit_per_tile_bcast(
        formats, tile_dimensions, broadcast_type, unpack_to_dest
    ) and list(input_dimensions) != list(tile_dimensions):
        return [False, True]
    return [False]


def _inject_nan_and_negative_zero_into_column(
    src, tile_cnt, num_faces_r_dim, num_faces_c_dim, face_r_dim
):
    """Put NaN and -0.0 into rows of the column a COL broadcast reads (column 0 of each left face)."""
    elements_per_tile = num_faces_r_dim * num_faces_c_dim * face_r_dim * 16
    tiles = src[: tile_cnt * elements_per_tile].view(
        tile_cnt, num_faces_r_dim, num_faces_c_dim, face_r_dim, 16
    )
    tiles[:, :, 0, 0::4, 0] = float("nan")
    tiles[:, :, 0, 1::4, 0] = -0.0


def _bf16_pack_rounding(tensor):
    """The bf16 pack's rounding conversion: NaN becomes infinity of the same sign, -0.0 becomes +0.0."""
    signed_inf = torch.where(torch.signbit(tensor), -torch.inf, torch.inf).to(
        tensor.dtype
    )
    return torch.where(torch.isnan(tensor), signed_inf, tensor + 0.0)


def get_perf_input_dimensions_bcast(dest_acc, tile_dimensions):
    """The tall dest-full matrix; the wide one runs identical linear work."""
    if tile_dimensions not in BCAST_PERF_TILE_DIMENSIONS:
        return []
    return generate_perf_input_dimensions(
        dest_acc, BCAST_DEST_SYNC, construct_tile_shape(tuple(tile_dimensions))
    )[:1]


def get_input_dimensions_bcast(dest_acc, tile_dimensions):
    """A single tile, plus every perf geometry, so the shared kernel is
    golden-checked at the shapes perf_bcast.py benchmarks."""
    input_dimensions = [list(tile_dimensions)] + get_perf_input_dimensions_bcast(
        dest_acc, tile_dimensions
    )
    multi_tile_dimensions = [
        tile_dimensions[0] * NUM_TILES_32BIT_FULL_DEST,
        tile_dimensions[1],
    ]
    if tile_dimensions == [32, 32] and multi_tile_dimensions not in input_dimensions:
        input_dimensions.append(multi_tile_dimensions)
    return input_dimensions


def _run_unpack_bcast_test(
    formats,
    dest_acc,
    tile_dimensions,
    broadcast_type,
    input_dimensions,
    *,
    is_perf: bool = False,
    perf_report=None,
    run_types=None,
    loop_factor: int = 1,
    dest_sync=BCAST_DEST_SYNC,
    acc_to_dest=None,
    seed_broadcast_type=None,
    exact_col_bcast: bool = False,
    unpack_to_dest=None,
    reinit_per_tile: bool = False,
    one_tile_per_section: bool = False,
):
    """Unary broadcast of A, or with acc_to_dest set, a plain seed_broadcast_type pass of A followed by an
    acc_to_dest broadcast_type pass of B (sources/unpack_A_bcast_acc_to_dest_test.cpp).
    """
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    if run_types is None:
        run_types = [PerfRunType.L1_TO_L1]
    if unpack_to_dest is None:
        unpack_to_dest = unpacks_to_dest(formats.input_format, dest_acc)

    # --- Tile geometry ---------------------------------------------------
    # get_tile_params returns (face_r_dim, num_faces_r_dim, num_faces_c_dim).
    # For tiny tiles (e.g. [4,32]): face_r_dim=4, num_faces=2.
    # For full tiles ([32,32]):     face_r_dim=16, num_faces=4.
    face_r_dim, num_faces_r_dim, num_faces_c_dim = get_tile_params(tile_dimensions)
    num_faces = num_faces_r_dim * num_faces_c_dim

    # --- Stimuli generation ----------------------------------------------
    # generate_stimuli(..., tile_dimensions=...) produces dense data for any tile size.
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        tile_dimensions=tile_dimensions,
    )
    if acc_to_dest is not None:
        src_A, src_B = signed_cancelling_operands(src_A, src_B)
    if exact_col_bcast:
        _inject_nan_and_negative_zero_into_column(
            src_A, tile_cnt_A, num_faces_r_dim, num_faces_c_dim, face_r_dim
        )

    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        dest_sync,
        dest_acc,
        formats,
        input_dimensions,
        tile_dimensions,
        BlocksCalculationAlgorithm.Standard,
    )
    if one_tile_per_section:
        num_blocks, num_tiles_in_block = tile_cnt_A, 1

    # --- Kernel configuration --------------------------------------------
    templates = [
        BROADCAST_TYPE(broadcast_type),
        DEST_SYNC(dest_sync),
        EXACT_COL_BCAST(exact_col_bcast),
    ] + ([REINIT_PER_TILE(reinit_per_tile)] if acc_to_dest is None else [])
    if acc_to_dest is not None:
        templates += [
            ACC_TO_DEST(acc_to_dest),
            SEED_BROADCAST_TYPE(seed_broadcast_type),
        ]
    test_config_kwargs = {
        "test_name": (
            "sources/unpack_A_bcast_test.cpp"
            if acc_to_dest is None
            else "sources/unpack_A_bcast_acc_to_dest_test.cpp"
        ),
        "formats": formats,
        "templates": templates,
        "runtimes": [
            NUM_FACES(num_faces, num_faces, num_faces),
            NUM_FACES_R_DIM(num_faces_r_dim, num_faces_r_dim),
            NUM_FACES_C_DIM(num_faces_c_dim, num_faces_c_dim),
            TILE_COUNT(tile_cnt_A),
            TEST_FACE_DIMS(face_r_dim=face_r_dim),
            NUM_TILES_IN_BLOCK(num_tiles_in_block),
            NUM_BLOCKS(num_blocks),
            LOOP_FACTOR(loop_factor),
            generate_input_dim(
                input_dimensions,
                input_dimensions,
                tile_dimensions=tile_dimensions,
            ),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A,
            tile_count_B=tile_cnt_B,
            tile_count_res=tile_cnt_A,
            num_faces=num_faces,
            face_r_dim=face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": unpack_to_dest,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    # --- Golden model ----------------------------------------------------
    # Broadcast types use BroadcastGolden which handles all face geometries.
    # Datacopy (None_) golden is the input as unpacked from L1, cast to the output format.
    generate_broadcast_golden = get_golden_generator(BroadcastGolden)

    def broadcast_golden(bcast_type, src):
        return generate_broadcast_golden(
            bcast_type,
            src,
            formats.output_format,
            num_faces=num_faces,
            tile_cnt=tile_cnt_A,
            face_r_dim=face_r_dim,
        )

    if formats.input_format == DataFormat.Float32 and not unpack_to_dest:
        src_A = truncate_to_tf32(src_A)

    if acc_to_dest is not None:
        golden_tensor = broadcast_golden(broadcast_type, src_B)
        if acc_to_dest:
            golden_tensor = (
                broadcast_golden(seed_broadcast_type, src_A).float()
                + golden_tensor.float()
            ).to(format_dict[formats.output_format])
    elif broadcast_type != BroadcastType.None_:
        golden_tensor = broadcast_golden(broadcast_type, src_A)
    else:
        golden_tensor = quantize_input_to_unpack_format(src_A, formats.input_format).to(
            format_dict[formats.output_format]
        )

    res_from_L1 = configuration.run().result

    # --- Assertions ------------------------------------------------------
    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    if exact_col_bcast:
        # Dst holds the NaN and -0.0 that MOVB2D keeps, but the bf16 pack rounds them before L1.
        golden_bits = _bf16_pack_rounding(golden_tensor).view(torch.int16)
        assert torch.equal(
            golden_bits, res_tensor.view(torch.int16)
        ), "Exact COL broadcast differs in bits"
        return

    # acc_to_dest: a Float16_b sum rounds once (1 step); Bfp8_b stimuli sit on a 1/16 grid where every
    # sum is exact, and a non-accumulating broadcast copies exactly.
    max_ulp = None
    if acc_to_dest is not None:
        max_ulp = (
            1 if acc_to_dest and formats.input_format == DataFormat.Float16_b else 0
        )
    tile_shape = construct_tile_shape(tile_dimensions)
    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        tile_shape=tile_shape,
        max_ulp=max_ulp,
    )

    # Datacopy/bcast should be bit-exact for float formats (no compute loss); an accumulated sum rounds.
    if not acc_to_dest and formats.input_format in (
        DataFormat.Float32,
        DataFormat.Float16_b,
    ):
        assert torch.equal(
            golden_tensor, res_tensor
        ), "Datacopy/bcast should be exact for float formats"


@parametrize(
    formats=BCAST_FORMATS,
    dest_acc=get_valid_dest_acc_bcast,
    tile_dimensions=get_valid_tile_dimensions_bcast,
    broadcast_type=get_valid_broadcast_types,
    input_dimensions=get_input_dimensions_bcast,
    exact_col_bcast=get_valid_exact_col_bcast,
    unpack_to_dest=get_valid_unpack_to_dest_bcast,
    reinit_per_tile=get_valid_reinit_per_tile_bcast,
    one_tile_per_section=get_valid_one_tile_per_section_bcast,
)
def test_unpack_bcast(
    formats,
    dest_acc,
    tile_dimensions,
    broadcast_type,
    input_dimensions,
    exact_col_bcast,
    unpack_to_dest,
    reinit_per_tile,
    one_tile_per_section,
):
    _run_unpack_bcast_test(
        formats,
        dest_acc,
        tile_dimensions,
        broadcast_type,
        input_dimensions,
        exact_col_bcast=exact_col_bcast,
        unpack_to_dest=unpack_to_dest,
        reinit_per_tile=reinit_per_tile,
        one_tile_per_section=one_tile_per_section,
    )


# DestSync.Full puts all eight 32-bit unpack-to-dest tiles in one block, so math reaches DEST tiles 4-7.
@parametrize(
    formats=input_output_formats(
        [DataFormat.Int32, DataFormat.UInt32, DataFormat.Float32], same=True
    ),
    broadcast_type=BCAST_TYPES,
)
def test_unpack_bcast_dest_sync_full(formats, broadcast_type):
    _run_unpack_bcast_test(
        formats,
        DestAccumulation.Yes,
        [32, 32],
        broadcast_type,
        [32 * NUM_TILES_32BIT_FULL_DEST, 32],
        dest_sync=DestSync.Full,
    )


# acc_to_dest broadcasts through ELWADD with dest accumulation, which needs 16-bit float inputs:
# 32-bit inputs unpack straight to Dest and UInt16 broadcasts through MOVB2D, neither of which accumulates.
BCAST_ACC_FORMATS = input_output_formats(
    [DataFormat.Float16_b, DataFormat.Bfp8_b], same=True
)
BCAST_ACC_INPUT_DIMENSIONS = [128, 64]
BCAST_ACC_TYPES = [BroadcastType.Column, BroadcastType.Row, BroadcastType.Scalar]


def get_valid_acc_tile_dimensions(formats, broadcast_type):
    # TODO(#47328): Column broadcast for tiny tiles needs kernel support
    if broadcast_type == BroadcastType.Column:
        return [FULL_TILE_DIMENSIONS]
    return get_valid_tile_dimensions_bcast(formats)


def get_seed_broadcast_type(dest_acc, broadcast_type, tile_dimensions):
    """The WH row case seeds with a column (32x32) or scalar broadcast, keeping the plain row broadcast out."""
    if not _is_wh_row_dest_acc(dest_acc, broadcast_type):
        return broadcast_type
    if tile_dimensions == FULL_TILE_DIMENSIONS:
        return BroadcastType.Column
    return BroadcastType.Scalar


def get_valid_acc_to_dest(dest_acc, broadcast_type):
    # No acc_to_dest=False control here: it ends with the plain row broadcast excluded in get_valid_broadcast_types.
    if _is_wh_row_dest_acc(dest_acc, broadcast_type):
        return [True]
    return [False, True]


@parametrize(
    formats=BCAST_ACC_FORMATS,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    broadcast_type=BCAST_ACC_TYPES,
    tile_dimensions=get_valid_acc_tile_dimensions,
    acc_to_dest=get_valid_acc_to_dest,
)
def test_unpack_bcast_acc_to_dest(
    formats,
    dest_acc,
    broadcast_type,
    tile_dimensions,
    acc_to_dest,
):
    """Seed Dest with a plain broadcast of A, then broadcast B with acc_to_dest.

    Accumulating gives seed_bcast(A) + bcast(B); acc_to_dest=False is the matched overwrite control, bcast(B).
    Both operands carry signed and exactly cancelling lanes.
    """
    _run_unpack_bcast_test(
        formats,
        dest_acc,
        tile_dimensions,
        broadcast_type,
        BCAST_ACC_INPUT_DIMENSIONS,
        acc_to_dest=acc_to_dest,
        seed_broadcast_type=get_seed_broadcast_type(
            dest_acc, broadcast_type, tile_dimensions
        ),
    )
