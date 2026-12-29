# SPDX-FileCopyrightText: © 2025 Tenstorrent Inc.
# SPDX-License-Identifier: Apache-2.0


from collections import namedtuple

import pytest
import torch
from helpers.chip_architecture import (
    ChipArchitecture,
    get_chip_architecture,
    is_4row_arch,
)
from helpers.constraints import get_valid_math_fidelities
from helpers.data_format_inference import data_formats
from helpers.device import BootMode
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    MatmulLayout,
    MatmulSpec,
    get_golden,
)
from helpers.golden_generators import (
    TILE_DIM,
    MatmulGolden,
    TransposeGolden,
    get_golden_generator,
    quantize_mx_tensor_chunked,
)
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    PerfRunType,
    Transpose,
    format_dict,
    format_tile_sizes,
)
from helpers.matmul_sweep import (
    dest_corner_mn,
    matmul_fits_l1,
    matmul_tile_count,
    sweep_tiny_tiles_matmul,
)
from helpers.param_config import (
    DEST_DEPTH_BLOCK_COUNTS,
    flat_axes,
    input_output_formats,
    max_dest_tiles,
    parametrize,
    quasar_bfp8_analog,
    quasar_dest_sync_modes,
    quasar_mx_smoke,
    runtime,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import StimuliSpec, generate_stimuli
from helpers.test_config import (
    should_compute_direct_golden,
    skip_if_direct_golden_unsupported,
)
from helpers.test_variant_parameters import (
    CRK_TILE_DIMM,
    DEST_SYNC,
    ENABLE_2X_FORMAT,
    ENABLE_DIRECT_INDEXING,
    IN_FACE_DIMS,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATMUL_TILE_MODE,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    QUASAR_VARIANT,
    TILE_COUNT,
    UNPACK_TRANS_FACES,
)
from helpers.tile_constants import calculate_tile_size_bytes
from helpers.tile_shape import TileShape, construct_tile_shape
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import passed_test, result_tensor

kt_dims = [
    1,
    2,
    4,
]
PERF_KT_DIMS = [1, 4]


class IndependentMatmulStimuliConfig(StimuliConfig):
    """Dense L1 layout with independent A, B, and result tile shapes."""

    def __init__(
        self, *args, input_A_tile_dimensions, input_B_tile_dimensions, **kwargs
    ):
        self.input_A_tile_dimensions = input_A_tile_dimensions
        self.input_B_tile_dimensions = input_B_tile_dimensions
        super().__init__(*args, **kwargs)

    def _calculate_tile_sizes(self):
        super()._calculate_tile_sizes()
        self.tile_size_A_bytes = calculate_tile_size_bytes(
            self.stimuli_A_format,
            self.input_A_tile_dimensions,
            format_tile_sizes,
            use_srcs=self._operand_use_srcs("A"),
        )
        self.tile_size_B_bytes = calculate_tile_size_bytes(
            self.stimuli_B_format,
            self.input_B_tile_dimensions,
            format_tile_sizes,
            use_srcs=self._operand_use_srcs("B"),
        )
        self.buf_b_addr = self.buf_a_addr + self.tile_size_A_bytes * self.tile_count_A
        self.buf_res_addr = self.buf_b_addr + self.tile_size_B_bytes * self.tile_count_B

    def _write_dense_tile_dimensions(self, location="0,0"):
        for (
            operand,
            buffer,
            tile_count,
            data_format,
            address,
            tile_size,
            tile_dimensions,
        ) in (
            (
                "A",
                self.buffer_A,
                self.tile_count_A,
                self.stimuli_A_format,
                self.buf_a_addr,
                self.tile_size_A_bytes,
                self.input_A_tile_dimensions,
            ),
            (
                "B",
                self.buffer_B,
                self.tile_count_B,
                self.stimuli_B_format,
                self.buf_b_addr,
                self.tile_size_B_bytes,
                self.input_B_tile_dimensions,
            ),
        ):
            tile_shape = construct_tile_shape(tile_dimensions)
            StimuliConfig.write_matrix_w_tile_dimensions(
                buffer,
                tile_count,
                StimuliConfig.get_packer(data_format),
                address,
                tile_size,
                tile_shape.total_num_faces(),
                tile_shape.face_r_dim,
                tile_dimensions,
                location,
                use_srcs=self._operand_use_srcs(operand),
                twos_complement=self.twos_complement,
            )


def matmul_stimuli_spec(data_format):
    # Integer stimuli are clamped to the format's range, so Int4 gets -7..7.
    if data_format.is_integer():
        return StimuliSpec.uniform(low=-127.0, high=127.0)
    return StimuliSpec.uniform(low=0.0, high=1.0)


def matmul_dest_acc_modes(formats):
    return (
        [DestAccumulation.Yes]
        if formats.input_format == DataFormat.Int8
        else [DestAccumulation.Yes, DestAccumulation.No]
    )


def matmul_rt_dims(dest_acc, dest_sync):
    return list(range(1, max_dest_tiles(dest_acc, dest_sync) + 1))


def matmul_ct_dims(dest_acc, dest_sync, rt_dim):
    return list(range(1, max_dest_tiles(dest_acc, dest_sync) // rt_dim + 1))


def matmul_exact_fill_rt_dims(dest_acc, dest_sync):
    max_tiles = max_dest_tiles(dest_acc, dest_sync)
    return [rt_dim for rt_dim in range(1, max_tiles + 1) if max_tiles % rt_dim == 0]


def matmul_exact_fill_ct_dims(dest_acc, dest_sync, rt_dim):
    return [max_dest_tiles(dest_acc, dest_sync) // rt_dim]


def matmul_perf_rt_dims(dest_acc, dest_sync):
    # Dest-full tall (max_tiles, 1) and wide (1, max_tiles) cover both the ct>=rt
    # and the ct<rt MOP addr_mod branches.
    return [1, max_dest_tiles(dest_acc, dest_sync)]


def matmul_register_format_hints(formats):
    # MxFp4_2x is Quasar only. Quasar Architecture derivations don't support it.
    if formats.input_format != DataFormat.MxFp4 or _ARCH != ChipArchitecture.QUASAR:
        return [None]
    # One hint per exponent family. infer_downstream_unpack_out maps 2x_A to
    # Float16 and 2x_B to Float16_b; the crossed output is a pack conversion
    # owned by test_pack_quasar.
    if formats.output_format == DataFormat.Float16:
        return [DataFormat.MxFp4_2x_A]
    if formats.output_format == DataFormat.Float16_b:
        return [DataFormat.MxFp4_2x_B]
    return [DataFormat.MxFp4_2x_A, DataFormat.MxFp4_2x_B]


def matmul_enable_direct_indexing(register_format_hint):
    return [False] if register_format_hint is None else [True, False]


def matmul_transpose_modes(math_fidelity, register_format_hint):
    # 2x-formats do not work with transpose
    if register_format_hint is not None:
        return [Transpose.No]
    # The transpose feature is actually independent of fidelity
    # This is just so that the number of cases doesn't explode
    if math_fidelity != MathFidelity.LoFi:
        return [Transpose.No]

    return [Transpose.No, Transpose.Yes]


def transpose_matmul_b_golden(src_B, input_format_B, tile_cnt_B, input_B_dimensions):
    """Golden B operand for UNPACK_TRANS_FACES: faces and the elements within each face transposed."""
    t_matrix = get_golden_generator(TransposeGolden)
    src_B = t_matrix.transpose_faces_multi_tile(
        src_B,
        input_format_B,
        num_tiles=tile_cnt_B,
        tilize=True,
        input_dimensions=input_B_dimensions,
    )
    return t_matrix.transpose_within_faces_multi_tile(
        src_B,
        input_format_B,
        num_tiles=tile_cnt_B,
        untilize=True,
        input_dimensions=input_B_dimensions,
    )


def matmul_tiny_transpose_modes(
    input_tile_dimensions, math_fidelity, register_format_hint
):
    _, input_B_tile_dimensions = input_tile_dimensions

    # Transpose only works with full-tiles
    if input_B_tile_dimensions != (TILE_DIM, TILE_DIM):
        return [Transpose.No]

    # 2x-formats do not work with transpose
    if register_format_hint is not None:
        return [Transpose.No]

    # The transpose feature is actually independent of fidelity
    # This is just so that the number of cases doesn't explode
    if math_fidelity != MathFidelity.LoFi:
        return [Transpose.No]

    return [Transpose.No, Transpose.Yes]


# MxFp4 is an input-only (L1) format here. Each row is one exponent family:
# matmul_register_format_hints pairs Float16 with MxFp4_2x_A and Float16_b with
# MxFp4_2x_B, so the output matches the math format the hint selects.
MATMUL_2X_FORMATS = [
    InputOutputFormat(DataFormat.MxFp4, DataFormat.Float16),
    InputOutputFormat(DataFormat.MxFp4, DataFormat.Float16_b),
]

MATMUL_FORMAT = (
    input_output_formats(
        [
            DataFormat.Float16,
            DataFormat.Float16_b,
        ],
    )
    + [InputOutputFormat(DataFormat.Int8, DataFormat.Int32)]
    + ([] if is_4row_arch() else MATMUL_2X_FORMATS)
    + quasar_mx_smoke(DataFormat.MxInt8, DataFormat.Float16_b)
    + quasar_bfp8_analog()
)

FULL_MATMUL_SHAPES = [((TILE_DIM, TILE_DIM), (TILE_DIM, TILE_DIM))]


def heavyweight_golden_applies(
    *,
    formats,
    transpose,
    input_A_tile_dimensions,
    input_B_tile_dimensions,
):
    """Full 32x32 tiles, no transpose, no MX or 2x formats, A and B formats equal.

    Only the single-tile case was checked against hardware, by hand.
    """
    return (
        transpose == Transpose.No
        and formats.input_format == formats.input_format_B
        and not formats.input_format.is_mx_format()
        and not formats.output_format.is_mx_format()
        and formats.register_format_hint is None
        and tuple(input_A_tile_dimensions) == (TILE_DIM, TILE_DIM)
        and tuple(input_B_tile_dimensions) == (TILE_DIM, TILE_DIM)
    )


def matmul_golden_tile_layout(
    golden_tensor, golden_dimensions, output_tile_dimensions, golden_format
):
    """Lay a logical matmul golden out in the order the packer writes output tiles."""
    if output_tile_dimensions[0] < 16 and output_tile_dimensions[1] == 16:
        # A single sub-16-row face per tile: tiles are stored row-major, one after another.
        tile_rows, tile_cols = output_tile_dimensions
        return (
            golden_tensor.reshape(
                golden_dimensions[0] // tile_rows,
                tile_rows,
                golden_dimensions[1] // tile_cols,
                tile_cols,
            )
            .permute(0, 2, 1, 3)
            .flatten()
            .to(format_dict[golden_format])
        )
    return tilize_block(
        golden_tensor,
        dimensions=golden_dimensions,
        stimuli_format=golden_format,
        tile_dimensions=output_tile_dimensions,
    ).flatten()


def matmul_tile_shapes(input_A_tile_dimensions, input_B_tile_dimensions):
    """Operand tile shapes and the output tile shape: A's rows by B's columns."""
    input_A_shape = construct_tile_shape(input_A_tile_dimensions)
    input_B_shape = construct_tile_shape(input_B_tile_dimensions)
    output_shape = TileShape(
        face_r_dim=input_A_shape.face_r_dim,
        face_c_dim=input_B_shape.face_c_dim,
        num_faces_r_dim=input_A_shape.num_faces_r_dim,
        num_faces_c_dim=input_B_shape.num_faces_c_dim,
    )
    return input_A_shape, input_B_shape, output_shape


TINY_MATMUL_SHAPE_CASES = [((16, 16), (16, 16)), ((32, 16), (16, 32))] + [
    ((height, 32), (32, width))
    for height in (1, 2, 4, 8, 16, 32)
    for width in (16, 32)
    if (height, width) != (32, 32)
]
NON_MX_MATMUL_FORMATS = [
    formats
    for formats in MATMUL_FORMAT
    if not formats.input_format.is_mx_format()
    and not formats.output_format.is_mx_format()
]

# Matmul pairs with a 32-bit side: Float32 operands (read as Tf32 into a 32-bit Dest, or as
# Float16_b), and Float16_b operands accumulated into a Float32 output.
FLOAT32_MATMUL_FORMATS = [
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
]


_ARCH = get_chip_architecture()


MATMUL_CASE_AXES = (
    "input_tile_dimensions",
    "formats",
    "math_fidelity",
    "dest_sync",
    "dest_acc",
    "rt_dim",
    "ct_dim",
    "kt_dim",
    "register_format_hint",
    "enable_direct_indexing",
    "unpack_transpose_faces",
)


def _portable_matmul_formats():
    return [
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    ]


def _perf_matmul_dest_acc_modes(formats):
    if formats.output_format.is_32_bit():
        return [DestAccumulation.Yes]
    return [DestAccumulation.Yes, DestAccumulation.No]


def _perf_matmul_dest_sync_modes(formats):
    if formats.input_format.is_mx_format() or formats.output_format.is_mx_format():
        return [DestSync.Half]
    return [DestSync.Half, DestSync.Full]


def _dest_fill_rt_ct_pairs(max_tiles):
    pairs = []
    rt_dim = 1
    while rt_dim <= max_tiles:
        if max_tiles % rt_dim == 0:
            pairs.append((rt_dim, max_tiles // rt_dim))
        rt_dim *= 2
    # Keep these in sync with the portable portion of BH test_perf_math_matmul.
    pairs.extend(
        pair
        for pair in (
            (1, 1),
            (1, 2),
            (1, 3),
            (1, 4),
            (1, 5),
            (1, 6),
            (1, 7),
            (1, 8),
            (2, 1),
            (2, 2),
            (2, 3),
            (2, 4),
            (4, 1),
            (4, 2),
        )
        if pair[0] * pair[1] <= max_tiles
    )
    half = max_tiles // 2
    pairs.extend(((2, 2), (1, half), (half, 1)))
    return list(dict.fromkeys(pair for pair in pairs if pair[0] * pair[1] <= max_tiles))


MatmulCase = namedtuple("MatmulCase", MATMUL_CASE_AXES)


def plain(value):
    """The value behind a runtime() marker."""
    return value.value if type(value).__name__ == "_RuntimeMarker" else value


def _case(
    input_tile_dimensions,
    formats,
    math_fidelity,
    dest_sync,
    dest_acc,
    rt_dim,
    ct_dim,
    kt_dim,
    register_format_hint=None,
    enable_direct_indexing=False,
    unpack_transpose_faces=Transpose.No,
):
    return MatmulCase(
        runtime(input_tile_dimensions),
        formats,
        math_fidelity,
        dest_sync,
        dest_acc,
        runtime(rt_dim),
        runtime(ct_dim),
        runtime(kt_dim),
        register_format_hint,
        enable_direct_indexing,
        unpack_transpose_faces,
    )


def _dedupe_cases(cases):
    unique = {}
    for case in cases:
        unique.setdefault(tuple(repr(plain(value)) for value in case), case)
    return list(unique.values())


def perf_dest_sync_twins(cases):
    """Perf rows: every SyncHalf case, and a SyncFull case only when the same case also runs at SyncHalf.

    With both modes timed on one shape, a Full row differs from its Half twin only in the one-section
    handshake (math waits for pack's whole-Dest clear) instead of two sections that overlap. Shapes
    that need a Full section (ct or rt * ct over one Half section) stay functional-only.
    """

    def key(case):
        return tuple(
            repr(plain(value))
            for field, value in zip(case._fields, case)
            if field != "dest_sync"
        )

    half = {key(case) for case in cases if case.dest_sync == DestSync.Half}
    return [
        case for case in cases if case.dest_sync == DestSync.Half or key(case) in half
    ]


def quasar_perf_long_matmul_cases():
    """The existing non-MX K=32 perf rows, with every row owned by a functional golden."""
    formats_list = MATMUL_FORMAT + FLOAT32_MATMUL_FORMATS
    cases = []
    for formats in formats_list:
        if formats.input_format.is_mx_format() or formats.output_format.is_mx_format():
            continue
        for math_fidelity in get_valid_math_fidelities(formats):
            for dest_sync in _perf_matmul_dest_sync_modes(formats):
                for dest_acc in _perf_matmul_dest_acc_modes(formats):
                    max_tiles = max_dest_tiles(dest_acc, dest_sync)
                    for rt_dim, ct_dim in dest_corner_mn(max_tiles):
                        if not matmul_fits_l1(formats, rt_dim, ct_dim, 32):
                            continue
                        for register_format_hint in matmul_register_format_hints(
                            formats
                        ):
                            for enable_direct_indexing in matmul_enable_direct_indexing(
                                register_format_hint
                            ):
                                cases.append(
                                    _case(
                                        FULL_MATMUL_SHAPES[0],
                                        formats,
                                        math_fidelity,
                                        dest_sync,
                                        dest_acc,
                                        rt_dim,
                                        ct_dim,
                                        32,
                                        register_format_hint,
                                        enable_direct_indexing,
                                    )
                                )
    return _dedupe_cases(cases)


def _existing_perf_short_matmul_cases():
    """All pre-parity QSR K={1,4} perf configurations."""
    cases = []
    for formats in MATMUL_FORMAT + FLOAT32_MATMUL_FORMATS:
        for math_fidelity in get_valid_math_fidelities(formats):
            for dest_sync in _perf_matmul_dest_sync_modes(formats):
                for dest_acc in _perf_matmul_dest_acc_modes(formats):
                    max_tiles = max_dest_tiles(dest_acc, dest_sync)
                    pairs = (
                        [(1, max_tiles), (max_tiles, 1)]
                        if formats.input_format.is_mx_format()
                        or formats.output_format.is_mx_format()
                        else dest_corner_mn(max_tiles)
                    )
                    for rt_dim, ct_dim in pairs:
                        for kt_dim in PERF_KT_DIMS:
                            for register_format_hint in matmul_register_format_hints(
                                formats
                            ):
                                for (
                                    enable_direct_indexing
                                ) in matmul_enable_direct_indexing(
                                    register_format_hint
                                ):
                                    cases.append(
                                        _case(
                                            FULL_MATMUL_SHAPES[0],
                                            formats,
                                            math_fidelity,
                                            dest_sync,
                                            dest_acc,
                                            rt_dim,
                                            ct_dim,
                                            kt_dim,
                                            register_format_hint,
                                            enable_direct_indexing,
                                        )
                                    )
    # Preserve the old QSR tiny perf sweep as part of the newly named math family.
    for input_tile_dimensions in TINY_MATMUL_SHAPE_CASES:
        for formats in NON_MX_MATMUL_FORMATS:
            for math_fidelity in get_valid_math_fidelities(formats):
                for dest_acc in matmul_dest_acc_modes(formats):
                    max_tiles = max_dest_tiles(dest_acc, DestSync.Half)
                    for rt_dim, ct_dim in ((1, max_tiles), (max_tiles, 1)):
                        for kt_dim in PERF_KT_DIMS:
                            cases.append(
                                _case(
                                    input_tile_dimensions,
                                    formats,
                                    math_fidelity,
                                    DestSync.Half,
                                    dest_acc,
                                    rt_dim,
                                    ct_dim,
                                    kt_dim,
                                )
                            )
    return _dedupe_cases(cases)


def _general_matmul_cases():
    """The original QSR functional matrix, retained under the paired matmul name."""
    cases = []
    for formats in MATMUL_FORMAT:
        for math_fidelity in get_valid_math_fidelities(formats):
            for dest_sync in quasar_dest_sync_modes():
                for dest_acc in matmul_dest_acc_modes(formats):
                    max_tiles = max_dest_tiles(dest_acc, dest_sync)
                    for rt_dim in range(1, max_tiles + 1):
                        for ct_dim in range(1, max_tiles // rt_dim + 1):
                            for kt_dim in kt_dims:
                                for (
                                    register_format_hint
                                ) in matmul_register_format_hints(formats):
                                    for (
                                        enable_direct_indexing
                                    ) in matmul_enable_direct_indexing(
                                        register_format_hint
                                    ):
                                        for transpose in matmul_transpose_modes(
                                            math_fidelity, register_format_hint
                                        ):
                                            cases.append(
                                                _case(
                                                    FULL_MATMUL_SHAPES[0],
                                                    formats,
                                                    math_fidelity,
                                                    dest_sync,
                                                    dest_acc,
                                                    rt_dim,
                                                    ct_dim,
                                                    kt_dim,
                                                    register_format_hint,
                                                    enable_direct_indexing,
                                                    transpose,
                                                )
                                            )
    return _dedupe_cases(cases)


def _bh_parity_short_matmul_cases():
    """Portable one-block BH short-K configurations, including legal transpose and tiny tiles."""
    cases = []
    formats_list = _portable_matmul_formats()
    for formats in formats_list:
        for math_fidelity in get_valid_math_fidelities(formats):
            for dest_sync in (DestSync.Half, DestSync.Full):
                for dest_acc in _perf_matmul_dest_acc_modes(formats):
                    for rt_dim, ct_dim in _dest_fill_rt_ct_pairs(
                        max_dest_tiles(dest_acc, dest_sync)
                    ):
                        for kt_dim in PERF_KT_DIMS:
                            for transpose in (Transpose.No, Transpose.Yes):
                                cases.append(
                                    _case(
                                        FULL_MATMUL_SHAPES[0],
                                        formats,
                                        math_fidelity,
                                        dest_sync,
                                        dest_acc,
                                        rt_dim,
                                        ct_dim,
                                        kt_dim,
                                        unpack_transpose_faces=transpose,
                                    )
                                )

    tiny_configs = sweep_tiny_tiles_matmul(
        formats_list,
        [DestAccumulation.No, DestAccumulation.Yes],
        dest_sync_modes=[DestSync.Half, DestSync.Full],
        math_matmul=True,
    )
    for config in tiny_configs:
        tile = config.tile_dimensions
        max_tiles = max_dest_tiles(config.dest_acc, config.dest_sync)
        if (
            (
                config.formats.output_format.is_32_bit()
                and config.dest_acc == DestAccumulation.No
            )
            or config.dst_index != 0
            or tile.rt_dim != 1
            or tile.kt_dim != 1
            or tile.ct_dim not in (1, max_tiles // 2, max_tiles)
        ):
            continue
        for math_fidelity in get_valid_math_fidelities(config.formats):
            cases.append(
                _case(
                    (
                        (tile.in0_tile_r_dim, tile.in0_tile_c_dim),
                        (tile.in1_tile_r_dim, tile.in1_tile_c_dim),
                    ),
                    config.formats,
                    math_fidelity,
                    config.dest_sync,
                    config.dest_acc,
                    tile.rt_dim,
                    tile.ct_dim,
                    tile.kt_dim,
                )
            )
    return _dedupe_cases(cases)


QUASAR_PERF_LONG_MATMUL_CASES = quasar_perf_long_matmul_cases()
QUASAR_GENERAL_MATMUL_CASES = _general_matmul_cases()
QUASAR_PAIRED_MATMUL_CASES = _dedupe_cases(
    QUASAR_GENERAL_MATMUL_CASES + QUASAR_PERF_LONG_MATMUL_CASES
)
_BH_PARITY_SHORT_MATMUL_CASES = _bh_parity_short_matmul_cases()
QUASAR_PERF_MATH_MATMUL_CASES = _dedupe_cases(
    _existing_perf_short_matmul_cases() + _BH_PARITY_SHORT_MATMUL_CASES
)
QUASAR_BH_K3_MATMUL_CASES = _dedupe_cases(
    [
        case._replace(kt_dim=runtime(3))
        for case in _BH_PARITY_SHORT_MATMUL_CASES
        if case.input_tile_dimensions.value == FULL_MATMUL_SHAPES[0]
        and case.kt_dim.value == 1
        and case.unpack_transpose_faces == Transpose.No
    ]
)
_FP16B = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
_FP16B_TO_FP32 = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32)
QUASAR_DEST_HANDOFF_CASES = [
    case
    for case in QUASAR_PERF_MATH_MATMUL_CASES
    if case.input_tile_dimensions.value == FULL_MATMUL_SHAPES[0]
    and case.formats == InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
    and case.math_fidelity == MathFidelity.LoFi
    and (case.rt_dim.value, case.ct_dim.value, case.kt_dim.value) == (1, 1, 1)
    and case.register_format_hint is None
    and case.enable_direct_indexing is False
    and case.unpack_transpose_faces == Transpose.No
]

# Tile mode (one _llk_math_matmul_tile_ per output tile, the per-tile matmul_tiles path): wide,
# tall, two-section, 32-bit Dest and one tiny-tile output. Standard MOP only. The SyncFull 8x2 case
# fills the whole 16-tile Dest, so Dest indices 8..15 (rows 512 and up) take the per-tile path too.
QUASAR_TILE_MODE_MATMUL_CASES = [
    _case(shape, formats, MathFidelity.LoFi, dest_sync, dest_acc, rt, ct, kt)
    for shape, formats, dest_sync, dest_acc, (rt, ct, kt) in (
        (FULL_MATMUL_SHAPES[0], _FP16B, DestSync.Half, DestAccumulation.No, (1, 1, 1)),
        (FULL_MATMUL_SHAPES[0], _FP16B, DestSync.Half, DestAccumulation.No, (2, 4, 2)),
        (FULL_MATMUL_SHAPES[0], _FP16B, DestSync.Full, DestAccumulation.No, (8, 2, 2)),
        (FULL_MATMUL_SHAPES[0], _FP16B, DestSync.Half, DestAccumulation.No, (8, 2, 1)),
        (
            FULL_MATMUL_SHAPES[0],
            _FP16B_TO_FP32,
            DestSync.Half,
            DestAccumulation.Yes,
            (2, 2, 4),
        ),
        (((16, 32), (32, 32)), _FP16B, DestSync.Half, DestAccumulation.No, (2, 2, 2)),
    )
]


# Note: this test is used to test boot modes, that is why it has them piped as default arguments to the test itself
def _run_matmul_test(
    input_tile_dimensions,
    ct_dim,
    rt_dim,
    kt_dim,
    math_fidelity,
    dest_sync,
    dest_acc,
    formats,
    register_format_hint,
    enable_direct_indexing,
    unpack_transpose_faces,
    run_types,
    loop_factor,
    boot_mode=BootMode.TRISC,
    *,
    is_perf=False,
    perf_report=None,
    repeat_blocks=1,
    matmul_tile_mode=False,
):

    # Reassign formats with register_format_hint so that test config generation and stimulus generation are aware of the register formats hint.
    formats = InputOutputFormat(
        formats.input_format,
        formats.output_format,
        input_format_B=formats.input_format_B,
        register_format_hint=register_format_hint,
    )

    input_A_tile_dimensions, input_B_tile_dimensions = input_tile_dimensions
    input_A_dimensions = [
        rt_dim * input_A_tile_dimensions[0],
        kt_dim * input_A_tile_dimensions[1],
    ]
    input_B_dimensions = [
        kt_dim * input_B_tile_dimensions[0],
        ct_dim * input_B_tile_dimensions[1],
    ]
    output_tile_dimensions = (
        input_A_tile_dimensions[0],
        input_B_tile_dimensions[1],
    )
    output_tile_cnt = rt_dim * ct_dim

    stimuli_spec_A = matmul_stimuli_spec(formats.input_format)
    stimuli_spec_B = matmul_stimuli_spec(formats.input_format_B)
    src_A, tile_cnt_A, src_B, tile_cnt_B = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_A_dimensions,
        stimuli_format_B=formats.input_format_B,
        input_dimensions_B=input_B_dimensions,
        spec_A=stimuli_spec_A,
        spec_B=stimuli_spec_B,
        tile_dimensions=input_A_tile_dimensions,
        tile_dimensions_B=input_B_tile_dimensions,
        output_format=formats.output_format,
    )
    tilized_A = tilize_block(
        src_A,
        dimensions=input_A_dimensions,
        stimuli_format=formats.input_format,
        tile_dimensions=input_A_tile_dimensions,
    )
    tilized_B = tilize_block(
        src_B,
        dimensions=input_B_dimensions,
        stimuli_format=formats.input_format_B,
        tile_dimensions=input_B_tile_dimensions,
    )

    # What the StimuliConfig below writes to L1: the tensors, unless the golden
    # has already packed them. Bound out here because a perf run skips the
    # golden entirely and still has to write its stimuli.
    stimuli_A, stimuli_B = tilized_A.flatten(), tilized_B.flatten()

    if not is_perf:
        torch_format = format_dict[formats.output_format]
        src_A_golden = src_A
        src_B_golden = src_B
        if formats.input_format.is_mx_format():
            tilized_A_golden = quantize_mx_tensor_chunked(
                tilized_A.flatten().to(torch.bfloat16), formats.input_format
            ).reshape(tilized_A.shape)
            tilized_B_golden = quantize_mx_tensor_chunked(
                tilized_B.flatten().to(torch.bfloat16), formats.input_format_B
            ).reshape(tilized_B.shape)
            src_A_golden = untilize_block(
                tilized_A_golden,
                stimuli_format=formats.input_format,
                dimensions=input_A_dimensions,
            )
            src_B_golden = untilize_block(
                tilized_B_golden,
                stimuli_format=formats.input_format_B,
                dimensions=input_B_dimensions,
            )

        if unpack_transpose_faces == Transpose.Yes:
            src_B_golden = transpose_matmul_b_golden(
                src_B_golden, formats.input_format_B, tile_cnt_B, input_B_dimensions
            )

        formats_config = data_formats(
            input_format=formats.input_format,
            input_format_B=formats.input_format_B,
            output_format=formats.output_format,
            is_fp32_dest_acc_en=dest_acc,
            num_iterations=1,
            unpacking_to_dest=False,
            register_format_hint=formats.register_format_hint,
        )[0]
        pack_src_format = formats_config.pack_src

        use_heavyweight = heavyweight_golden_applies(
            formats=formats,
            transpose=unpack_transpose_faces,
            input_A_tile_dimensions=input_A_tile_dimensions,
            input_B_tile_dimensions=input_B_tile_dimensions,
        )
        golden_dimensions = (input_A_dimensions[0], input_B_dimensions[1])
        golden_format = (
            pack_src_format
            if formats.output_format.is_mx_format()
            else formats.output_format
        )

        # Bound either way, so a run mode that reaches the comparison without a
        # golden fails on the assert instead of a NameError.
        golden_tensor = None
        if use_heavyweight:
            # L1-layout in and out, so no tilize afterwards.
            skip_if_direct_golden_unsupported("the heavyweight matmul golden")
            if should_compute_direct_golden():
                generate_golden = get_golden(MatmulSpec(math_fidelity), QUASAR)
                # Packed once and shared, so the StimuliConfig writes the same
                # bytes the golden read. One format list for both calls, so the
                # pack and the decode cannot disagree about an operand.
                operand_formats = [formats.input_format, formats.input_format_B]
                stimuli_A, stimuli_B = generate_golden.pack_stimuli(
                    [stimuli_A, stimuli_B], operand_formats
                )
                golden_tensor = generate_golden.run(
                    [stimuli_A, stimuli_B],
                    operand_formats,
                    formats.output_format,
                    layout=MatmulLayout(rt_dim=rt_dim, ct_dim=ct_dim, kt_dim=kt_dim),
                    dest_acc=dest_acc == DestAccumulation.Yes,
                    # A Float32 input does not name its own register family, so
                    # a 16-bit Dest needs the format the harness configured.
                    dest_format=(
                        None
                        if dest_acc == DestAccumulation.Yes
                        else formats_config.unpack_A_dst
                    ),
                )
        else:
            generate_golden = get_golden_generator(MatmulGolden)
            golden_tensor = generate_golden(
                src_A_golden,
                src_B_golden,
                formats.output_format,
                math_fidelity,
                input_A_dimensions=input_A_dimensions,
                input_B_dimensions=input_B_dimensions,
                tilize=False,
                input_A_format=formats.input_format,
                input_B_format=formats.input_format_B,
                math_format=pack_src_format,  # For accumulation of results in matmul we require to calculate in pack_src_format.
                dest_acc=dest_acc,
            )

        # The existing golden returns a logical matrix, so lay it out in tile order.
        if not use_heavyweight:
            golden_tensor = matmul_golden_tile_layout(
                golden_tensor, golden_dimensions, output_tile_dimensions, golden_format
            )

    input_A_shape, input_B_shape, output_shape = matmul_tile_shapes(
        input_A_tile_dimensions, input_B_tile_dimensions
    )
    enable_2x_format = formats.register_format_hint is not None

    templates = [
        LOOP_FACTOR(loop_factor),
        MATH_FIDELITY(math_fidelity),
        ENABLE_2X_FORMAT(enable_2x_format),
        ENABLE_DIRECT_INDEXING(enable_direct_indexing),
        MATMUL_TILE_MODE(matmul_tile_mode),
        DEST_SYNC(dest_sync),
        UNPACK_TRANS_FACES(unpack_transpose_faces),
        QUASAR_VARIANT(),
    ]
    runtimes = [
        CRK_TILE_DIMM(ct_dim, rt_dim, kt_dim),
        TILE_COUNT(matmul_tile_count(rt_dim, ct_dim, kt_dim, repeat_blocks)),
        NUM_BLOCKS(repeat_blocks),
        NUM_FACES(
            output_shape.total_num_faces(),
            input_A_shape.total_num_faces(),
            input_B_shape.total_num_faces(),
        ),
        IN_FACE_DIMS(
            input_A_shape.face_r_dim,
            input_A_shape.face_c_dim,
            input_B_shape.face_r_dim,
            input_B_shape.face_c_dim,
        ),
        NUM_FACES_R_DIM(
            input_A_shape.num_faces_r_dim,
            input_B_shape.num_faces_r_dim,
        ),
        NUM_FACES_C_DIM(
            input_A_shape.num_faces_c_dim,
            input_B_shape.num_faces_c_dim,
        ),
    ]
    variant_stimuli = IndependentMatmulStimuliConfig(
        stimuli_A,
        formats.input_format,
        stimuli_B,
        formats.input_format_B,
        formats.output_format,
        input_A_tile_dimensions=input_A_shape.tile_dims,
        input_B_tile_dimensions=input_B_shape.tile_dims,
        tile_count_A=tile_cnt_A,
        tile_count_B=tile_cnt_B,
        tile_count_res=output_tile_cnt * repeat_blocks,
        num_faces=output_shape.total_num_faces(),
        face_r_dim=output_shape.face_r_dim,
        tile_dimensions=output_tile_dimensions,
        use_dense_tile_dimensions=True,
    )
    if is_perf:
        if perf_report is None:
            raise ValueError("perf_report must be provided when is_perf=True")
    elif (
        repeat_blocks > 1 and golden_tensor is not None
    ):  # None under --compile-producer
        golden_tensor = golden_tensor.repeat(repeat_blocks)

    test_config_kwargs = {
        "test_name": "sources/quasar/matmul_quasar_test.cpp",
        "formats": formats,
        "templates": templates,
        "runtimes": runtimes,
        "variant_stimuli": variant_stimuli,
        "unpack_to_dest": False,
        "dest_acc": dest_acc,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
        boot_mode=boot_mode,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    # For MX outputs, model the packer: quantize the golden onto the MX lattice (from the
    # math/pack_src format the result was produced in) so the comparison validates the
    # device's MX output quantization, not just matmul-math-to-MX-precision. The lattice-
    # aware compare in passed_test then supplies the small HW-vs-reference rounding slack.
    if formats.output_format.is_mx_format():
        golden_tensor = quantize_mx_tensor_chunked(
            golden_tensor.to(format_dict[pack_src_format]), formats.output_format
        ).to(torch_format)

    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
    ), "Assert against golden failed"


def _run_matmul_case(
    input_tile_dimensions,
    formats,
    math_fidelity,
    dest_sync,
    dest_acc,
    rt_dim,
    ct_dim,
    kt_dim,
    *hint_direct_transpose,
    **run,
):
    """_run_matmul_test with the arguments in MATMUL_CASE_AXES order."""
    _run_matmul_test(
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        math_fidelity,
        dest_sync,
        dest_acc,
        formats,
        *hint_direct_transpose,
        **run,
    )


@pytest.mark.nightly
@pytest.mark.quasar
@parametrize(
    **flat_axes(MATMUL_CASE_AXES, QUASAR_PAIRED_MATMUL_CASES),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_matmul(
    input_tile_dimensions,
    formats,
    math_fidelity,
    dest_sync,
    dest_acc,
    rt_dim,
    ct_dim,
    kt_dim,
    register_format_hint,
    enable_direct_indexing,
    unpack_transpose_faces,
    run_types,
    loop_factor,
):
    """QSR main matrix plus every long-K configuration published by perf matmul."""
    _run_matmul_case(
        input_tile_dimensions,
        formats,
        math_fidelity,
        dest_sync,
        dest_acc,
        rt_dim,
        ct_dim,
        kt_dim,
        register_format_hint,
        enable_direct_indexing,
        unpack_transpose_faces,
        run_types=run_types,
        loop_factor=loop_factor,
    )


@pytest.mark.nightly
@pytest.mark.quasar
@parametrize(
    **flat_axes(MATMUL_CASE_AXES, QUASAR_PERF_MATH_MATMUL_CASES),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_math_matmul(
    input_tile_dimensions,
    formats,
    math_fidelity,
    dest_sync,
    dest_acc,
    rt_dim,
    ct_dim,
    kt_dim,
    register_format_hint,
    enable_direct_indexing,
    unpack_transpose_faces,
    run_types,
    loop_factor,
):
    """Golden-backed owner of QSR short-K and portable BH math-matmul rows."""
    _run_matmul_case(
        input_tile_dimensions,
        formats,
        math_fidelity,
        dest_sync,
        dest_acc,
        rt_dim,
        ct_dim,
        kt_dim,
        register_format_hint,
        enable_direct_indexing,
        unpack_transpose_faces,
        run_types=run_types,
        loop_factor=loop_factor,
    )


@pytest.mark.nightly
@pytest.mark.quasar
@parametrize(
    **flat_axes(MATMUL_CASE_AXES, QUASAR_TILE_MODE_MATMUL_CASES),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
    matmul_tile_mode=[True],
)
def test_matmul_tile_mode(
    input_tile_dimensions,
    formats,
    math_fidelity,
    dest_sync,
    dest_acc,
    rt_dim,
    ct_dim,
    kt_dim,
    register_format_hint,
    enable_direct_indexing,
    unpack_transpose_faces,
    run_types,
    loop_factor,
    matmul_tile_mode,
):
    """Each output tile by its own _llk_math_matmul_tile_ call at its own Dest index."""
    _run_matmul_case(
        input_tile_dimensions,
        formats,
        math_fidelity,
        dest_sync,
        dest_acc,
        rt_dim,
        ct_dim,
        kt_dim,
        register_format_hint,
        enable_direct_indexing,
        unpack_transpose_faces,
        run_types=run_types,
        loop_factor=loop_factor,
        matmul_tile_mode=matmul_tile_mode,
    )


@pytest.mark.nightly
@pytest.mark.quasar
@parametrize(
    **flat_axes(MATMUL_CASE_AXES, QUASAR_BH_K3_MATMUL_CASES),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_math_matmul_k3(
    input_tile_dimensions,
    formats,
    math_fidelity,
    dest_sync,
    dest_acc,
    rt_dim,
    ct_dim,
    kt_dim,
    register_format_hint,
    enable_direct_indexing,
    unpack_transpose_faces,
    run_types,
    loop_factor,
):
    """Functional-only odd-K coverage at the portable BH geometries."""
    _run_matmul_case(
        input_tile_dimensions,
        formats,
        math_fidelity,
        dest_sync,
        dest_acc,
        rt_dim,
        ct_dim,
        kt_dim,
        register_format_hint,
        enable_direct_indexing,
        unpack_transpose_faces,
        run_types=run_types,
        loop_factor=loop_factor,
    )


@pytest.mark.quasar
@parametrize(
    **flat_axes(MATMUL_CASE_AXES, QUASAR_DEST_HANDOFF_CASES),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
    repeat_blocks=[4],
)
def test_math_matmul_dest_handoff(
    input_tile_dimensions,
    formats,
    math_fidelity,
    dest_sync,
    dest_acc,
    rt_dim,
    ct_dim,
    kt_dim,
    register_format_hint,
    enable_direct_indexing,
    unpack_transpose_faces,
    run_types,
    loop_factor,
    repeat_blocks,
):
    """Four independent outputs exercise repeated Dest section handoff."""
    _run_matmul_case(
        input_tile_dimensions,
        formats,
        math_fidelity,
        dest_sync,
        dest_acc,
        rt_dim,
        ct_dim,
        kt_dim,
        register_format_hint,
        enable_direct_indexing,
        unpack_transpose_faces,
        run_types=run_types,
        loop_factor=loop_factor,
        repeat_blocks=repeat_blocks,
    )


@pytest.mark.nightly
@pytest.mark.quasar
@parametrize(
    input_tile_dimensions=runtime(TINY_MATMUL_SHAPE_CASES),
    formats=NON_MX_MATMUL_FORMATS,
    math_fidelity=[MathFidelity.LoFi],
    dest_sync=[DestSync.Half],
    dest_acc=matmul_dest_acc_modes,
    rt_dim=runtime(matmul_rt_dims),
    ct_dim=runtime(matmul_ct_dims),
    kt_dim=runtime(kt_dims),
    register_format_hint=matmul_register_format_hints,
    enable_direct_indexing=matmul_enable_direct_indexing,
    unpack_transpose_faces=matmul_tiny_transpose_modes,
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_matmul_tiny(
    input_tile_dimensions,
    ct_dim,
    rt_dim,
    kt_dim,
    math_fidelity,
    dest_sync,
    dest_acc,
    formats,
    register_format_hint,
    enable_direct_indexing,
    unpack_transpose_faces,
    run_types,
    loop_factor,
):
    _run_matmul_test(
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        math_fidelity,
        dest_sync,
        dest_acc,
        formats,
        register_format_hint,
        enable_direct_indexing,
        unpack_transpose_faces,
        run_types,
        loop_factor,
    )


# PR-gate slice of test_matmul_tiny (nightly): the 1-row face, a narrow in1, and the single-face pair.
TINY_MATMUL_GATE_SHAPE_CASES = [
    ((1, 32), (32, 32)),
    ((8, 32), (32, 16)),
    ((16, 16), (16, 16)),
]


@pytest.mark.quasar
@parametrize(
    input_tile_dimensions=runtime(TINY_MATMUL_GATE_SHAPE_CASES),
    formats=[InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)],
    dest_acc=[DestAccumulation.No],
    ct_dim=runtime([2]),
    rt_dim=runtime([2]),
    kt_dim=runtime([2]),
)
def test_matmul_tiny_gate(
    input_tile_dimensions, formats, dest_acc, ct_dim, rt_dim, kt_dim
):
    _run_matmul_test(
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        MathFidelity.LoFi,
        DestSync.Half,
        dest_acc,
        formats,
        register_format_hint=None,
        enable_direct_indexing=False,
        unpack_transpose_faces=Transpose.No,
        run_types=[PerfRunType.L1_TO_L1],
        loop_factor=1,
    )


DIRECT_INDEXING_KT_DIMS = [1, 2]


def matmul_direct_indexing_ct_dims(dest_acc, dest_sync, rt_dim):
    """The exact Dest fill, plus a single tile when rt is 1."""
    ct_dims = {matmul_exact_fill_ct_dims(dest_acc, dest_sync, rt_dim)[0]}
    if rt_dim == 1:
        ct_dims.add(1)
    return sorted(ct_dims)


@pytest.mark.nightly
@pytest.mark.quasar
@parametrize(
    input_tile_dimensions=runtime(FULL_MATMUL_SHAPES),
    formats=NON_MX_MATMUL_FORMATS,
    math_fidelity=lambda formats: get_valid_math_fidelities(formats),
    dest_sync=lambda: quasar_dest_sync_modes(),
    dest_acc=matmul_dest_acc_modes,
    rt_dim=runtime(matmul_exact_fill_rt_dims),
    ct_dim=runtime(matmul_direct_indexing_ct_dims),
    kt_dim=runtime(DIRECT_INDEXING_KT_DIMS),
    register_format_hint=[None],
    unpack_transpose_faces=matmul_transpose_modes,
)
def test_matmul_direct_indexing(
    input_tile_dimensions,
    ct_dim,
    rt_dim,
    kt_dim,
    math_fidelity,
    dest_sync,
    dest_acc,
    formats,
    register_format_hint,
    unpack_transpose_faces,
):
    _run_matmul_test(
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        math_fidelity,
        dest_sync,
        dest_acc,
        formats,
        register_format_hint,
        enable_direct_indexing=True,
        unpack_transpose_faces=unpack_transpose_faces,
        run_types=[PerfRunType.L1_TO_L1],
        loop_factor=2,
    )


@pytest.mark.quasar
@pytest.mark.skipif(
    not is_4row_arch(),
    reason="Int8_2x register format exists only on the 4-row Quasar variant",
)
@parametrize(
    input_tile_dimensions=runtime(FULL_MATMUL_SHAPES),
    formats=[InputOutputFormat(DataFormat.Int8, DataFormat.Int32)],
    math_fidelity=[MathFidelity.LoFi],
    dest_sync=lambda: quasar_dest_sync_modes(),
    dest_acc=[DestAccumulation.Yes],
    rt_dim=runtime(matmul_rt_dims),
    ct_dim=runtime(matmul_ct_dims),
    kt_dim=runtime(kt_dims),
    register_format_hint=[DataFormat.Int8_2x],
    enable_direct_indexing=[True, False],
    unpack_transpose_faces=[Transpose.No],
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_matmul_int8_2x(
    input_tile_dimensions,
    ct_dim,
    rt_dim,
    kt_dim,
    math_fidelity,
    dest_sync,
    dest_acc,
    formats,
    register_format_hint,
    enable_direct_indexing,
    unpack_transpose_faces,
    run_types,
    loop_factor,
):
    _run_matmul_test(
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        math_fidelity,
        dest_sync,
        dest_acc,
        formats,
        register_format_hint,
        enable_direct_indexing,
        unpack_transpose_faces,
        run_types,
        loop_factor,
    )


def _non_reuse_ct_dim(max_tiles):
    # The non-reuse branch needs rt_block > ct; a 4-tile section only fits that at ct=1.
    return 2 if max_tiles > 4 else 1


def matmul_dest_depth_ct_dims(dest_acc, dest_sync):
    """ct of the two MOP reuse branches: a full-width section row and the non-reuse split."""
    max_tiles = max_dest_tiles(dest_acc, dest_sync)
    return [max_tiles, _non_reuse_ct_dim(max_tiles)]


def matmul_dest_depth_rt_dims(dest_acc, dest_sync, ct_dim):
    """rt spanning 4 and 8 full Dest sections.

    The kernel splits rt into blocks that each fill one section (matmul_rows_per_dest_section).
    """
    max_tiles = max_dest_tiles(dest_acc, dest_sync)
    rows = 1 if ct_dim == max_tiles else max_tiles // _non_reuse_ct_dim(max_tiles)
    return [blocks * rows for blocks in DEST_DEPTH_BLOCK_COUNTS]


def matmul_dest_depth_kt_dims(dest_acc, dest_sync, ct_dim):
    return [2] if ct_dim == max_dest_tiles(dest_acc, dest_sync) else [1]


@pytest.mark.quasar
@parametrize(
    input_tile_dimensions=runtime(FULL_MATMUL_SHAPES),
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Int8, DataFormat.Int32),
    ],
    dest_sync=lambda: quasar_dest_sync_modes(),
    dest_acc=matmul_dest_acc_modes,
    ct_dim=runtime(matmul_dest_depth_ct_dims),
    rt_dim=runtime(matmul_dest_depth_rt_dims),
    kt_dim=runtime(matmul_dest_depth_kt_dims),
)
def test_matmul_dest_depth(
    input_tile_dimensions,
    formats,
    dest_sync,
    dest_acc,
    ct_dim,
    rt_dim,
    kt_dim,
):
    """Output larger than Dest: full Dest sections stacked along M."""
    _run_matmul_test(
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        MathFidelity.LoFi,
        dest_sync,
        dest_acc,
        formats,
        None,
        False,
        Transpose.No,
        [PerfRunType.L1_TO_L1],
        1,
    )


# kt beyond the main sweep's {1, 2, 4}: an odd depth and two long accumulations.
DEEP_KT_DIMS = [3, 8, 16]
MATMUL_LOFI_HIFI4 = [MathFidelity.LoFi, MathFidelity.HiFi4]


def matmul_deep_k_kt_dims(formats, dest_acc):
    """A 16-bit Dest rounds every K-tile, so kt=16 Float16_b fails the 0.99 PCC gate."""
    if formats.input_format == DataFormat.Float16_b and dest_acc == DestAccumulation.No:
        return [kt for kt in DEEP_KT_DIMS if kt <= 8]
    return DEEP_KT_DIMS


@pytest.mark.quasar
@parametrize(
    input_tile_dimensions=runtime(FULL_MATMUL_SHAPES),
    formats=[
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
        InputOutputFormat(DataFormat.Float16, DataFormat.Float16),
        InputOutputFormat(DataFormat.Int8, DataFormat.Int32),
    ],
    math_fidelity=lambda formats: [
        fidelity
        for fidelity in get_valid_math_fidelities(formats)
        if fidelity in MATMUL_LOFI_HIFI4
    ],
    dest_acc=matmul_dest_acc_modes,
    ct_dim=runtime([2, 1]),
    rt_dim=runtime([2]),
    kt_dim=runtime(matmul_deep_k_kt_dims),
)
def test_matmul_deep_k(
    input_tile_dimensions,
    formats,
    math_fidelity,
    dest_acc,
    ct_dim,
    rt_dim,
    kt_dim,
):
    _run_matmul_test(
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        math_fidelity,
        DestSync.Half,
        dest_acc,
        formats,
        None,
        False,
        Transpose.No,
        [PerfRunType.L1_TO_L1],
        1,
    )


def float32_matmul_dest_acc_modes(formats):
    """A Float32 output needs a 32-bit Dest; the packer cannot upcast."""
    if formats.output_format.is_32_bit():
        return [DestAccumulation.Yes]
    return [DestAccumulation.Yes, DestAccumulation.No]


@pytest.mark.quasar
@parametrize(
    input_tile_dimensions=runtime(FULL_MATMUL_SHAPES),
    formats=FLOAT32_MATMUL_FORMATS,
    math_fidelity=lambda formats: get_valid_math_fidelities(formats),
    dest_acc=float32_matmul_dest_acc_modes,
    ct_dim=runtime([1, 2, 4]),
    rt_dim=runtime(lambda ct_dim: [2] if ct_dim == 2 else [1]),
    kt_dim=runtime(lambda ct_dim: [1] if ct_dim == 1 else [2]),
)
def test_matmul_float32(
    input_tile_dimensions,
    formats,
    math_fidelity,
    dest_acc,
    ct_dim,
    rt_dim,
    kt_dim,
):
    """Matmul with a 32-bit operand or output; Float32 operands read as Tf32 or Float16_b."""
    _run_matmul_test(
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        math_fidelity,
        DestSync.Half,
        dest_acc,
        formats,
        None,
        False,
        Transpose.No,
        [PerfRunType.L1_TO_L1],
        1,
    )


def matmul_int4_register_format_hints():
    # Int4 weights can unpack straight into 2x-packed Int8 SrcA storage on the 4-row variant.
    return [None, DataFormat.Int8_2x] if is_4row_arch() else [None]


# Int8 activations (A) x Int4 weights (B): the integer core of a wint4_aint8 linear. The
# unpacker widens the sign-magnitude Int4 weights to Int8, so the FPU runs a plain int8 matmul.
MATMUL_INT4_FORMAT = InputOutputFormat(
    DataFormat.Int8, DataFormat.Int32, input_format_B=DataFormat.Int4
)


@pytest.mark.quasar
@parametrize(
    input_tile_dimensions=runtime(FULL_MATMUL_SHAPES),
    dest_sync=lambda: quasar_dest_sync_modes(),
    dest_acc=[DestAccumulation.Yes],
    rt_dim=runtime(matmul_rt_dims),
    ct_dim=runtime(matmul_ct_dims),
    kt_dim=runtime(kt_dims),
    register_format_hint=matmul_int4_register_format_hints(),
    enable_direct_indexing=matmul_enable_direct_indexing,
)
def test_matmul_int4(
    input_tile_dimensions,
    ct_dim,
    rt_dim,
    kt_dim,
    dest_sync,
    dest_acc,
    register_format_hint,
    enable_direct_indexing,
):
    _run_matmul_test(
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        MathFidelity.LoFi,
        dest_sync,
        dest_acc,
        MATMUL_INT4_FORMAT,
        register_format_hint,
        enable_direct_indexing,
        Transpose.No,
        [PerfRunType.L1_TO_L1],
        1,
    )


@pytest.mark.quasar
@parametrize(
    input_tile_dimensions=runtime(
        [
            ((16, 16), (16, 16)),
            ((8, 32), (32, 16)),
            ((16, 32), (32, 16)),
        ]
    ),
    formats=[InputOutputFormat(DataFormat.Float16, DataFormat.Float16)],
    dest_acc=[DestAccumulation.No],
    ct_dim=runtime([4]),
    rt_dim=runtime([2]),
    kt_dim=runtime([2]),
)
def test_matmul_grouped_hifi_gate(
    input_tile_dimensions, formats, dest_acc, ct_dim, rt_dim, kt_dim
):
    _run_matmul_test(
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        MathFidelity.HiFi2,
        DestSync.Half,
        dest_acc,
        formats,
        register_format_hint=None,
        enable_direct_indexing=False,
        unpack_transpose_faces=Transpose.No,
        run_types=[PerfRunType.L1_TO_L1],
        loop_factor=1,
    )


@pytest.mark.quasar
@parametrize(
    input_tile_dimensions=runtime([((16, 16), (16, 16))]),
    formats=[InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)],
    dest_acc=[DestAccumulation.No],
    dims=runtime([(4, 1, 2), (1, 4, 2)]),
)
def test_matmul_one_face_grouped_lofi_gate(
    input_tile_dimensions, formats, dest_acc, dims
):
    ct_dim, rt_dim, kt_dim = dims
    _run_matmul_test(
        input_tile_dimensions,
        ct_dim,
        rt_dim,
        kt_dim,
        MathFidelity.LoFi,
        DestSync.Half,
        dest_acc,
        formats,
        register_format_hint=None,
        enable_direct_indexing=False,
        unpack_transpose_faces=Transpose.No,
        run_types=[PerfRunType.L1_TO_L1],
        loop_factor=1,
    )
