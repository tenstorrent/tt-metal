# SPDX-FileCopyrightText: © 2025 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import copy
import math
from dataclasses import dataclass

import pytest
import torch
from helpers.chip_architecture import (
    ChipArchitecture,
    get_chip_architecture,
    is_4row_arch,
)
from helpers.constraints import (
    get_valid_dest_accumulation_modes,
    get_valid_math_fidelities,
)
from helpers.data_format_inference import data_formats
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    ReduceGapoolGolden,
    ReduceGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    DestAccumulation,
    DestSync,
    MathFidelity,
    MathOperation,
    PerfRunType,
    ReduceDimension,
    ReducePool,
    format_dict,
)
from helpers.param_config import (
    DEST_DEPTH_BLOCK_COUNTS,
    input_output_formats,
    max_dest_tiles,
    parametrize,
    quasar_dest_sync_modes,
    quasar_mx_smoke,
    runtime,
    select_perf_tile_sizes,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.reduce_perf_matrix import reduce_to_one_modes
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import generate_stimuli
from helpers.test_variant_parameters import (
    DENSE_TILES,
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_FIDELITY,
    MATH_OP,
    NUM_FACES,
    NUM_FACES_C_DIM,
    NUM_FACES_R_DIM,
    NUM_TILES_IN_BLOCK,
    REDUCE_TO_ONE,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
    TemplateParameter,
    generate_input_dim,
)
from helpers.tile_constants import SUPPORTED_TILE_SIZES, is_mx_unsupported_tile_dims
from helpers.tile_shape import construct_tile_shape, reduce_dense_output_tile_dims
from helpers.utils import passed_test, result_tensor

# Helper dictionary to map reduce dimensions to math operations
mathop_mapping = {
    ReduceDimension.Row: MathOperation.ReduceRow,
    ReduceDimension.Column: MathOperation.ReduceColumn,
    ReduceDimension.Scalar: MathOperation.ReduceScalar,
}

POOL_TYPES = [ReducePool.Max, ReducePool.Sum, ReducePool.Average]


@dataclass
class REDUCE_TILE_BANK_ON(TemplateParameter):
    """Compile-time opt-in to the LLK's tile-bank Row and Column SUM/AVG path (32-bit Dest, HiFi3/HiFi4), as the llk_api inits take it,
    and to the isolate stand-in of the Row Max one-bank path. Fieldless, so it adds no perf CSV column.
    """

    def convert_to_cpp(self) -> str:
        return "constexpr bool REDUCE_TILE_BANK = true;"


@dataclass
class REDUCE_TILE_BANK_OFF(TemplateParameter):
    """A build without the opt-in instantiates no tile-bank code, so its kernels are the per-face kernels."""

    def convert_to_cpp(self) -> str:
        return "constexpr bool REDUCE_TILE_BANK = false;"


@dataclass
class REDUCE_OPERAND_FORMATS_ON(TemplateParameter):
    """The math thread programs SrcA and SrcB from the two operands' own register formats, as llk_math_reduce_init does. Fieldless."""

    def convert_to_cpp(self) -> str:
        return "constexpr bool REDUCE_OPERAND_FORMATS = true;"


@dataclass
class REDUCE_OPERAND_FORMATS_OFF(TemplateParameter):
    """The math thread programs SrcA and SrcB from the one math format, which every id with equal operand formats uses."""

    def convert_to_cpp(self) -> str:
        return "constexpr bool REDUCE_OPERAND_FORMATS = false;"


LOW_MANTISSA_FORMATS = (DataFormat.Float16, DataFormat.Tf32, DataFormat.Float32)


def kernel_table_has_low_mantissa(formats, dest_acc):
    """The Column gate of the llk_api inits (kernel_table_has_low_mantissa in llk_operands.h): a low-mantissa format anywhere in the
    kernel's descriptor table (data, scaler and output buffer), here the formats the harness infers for the data, scaler and output.
    """
    config = data_formats(
        input_format=formats.input_format,
        input_format_B=formats.input_format_B,
        output_format=formats.output_format,
        is_fp32_dest_acc_en=dest_acc,
        num_iterations=1,
        unpacking_to_dest=False,
        register_format_hint=getattr(formats, "register_format_hint", None),
    )[0]
    return any(
        fmt in LOW_MANTISSA_FORMATS
        for fmt in (config.unpack_A_dst, config.unpack_B_dst, config.pack_dst)
    )


def reduce_tile_bank(
    dest_acc,
    reduce_dim,
    pool_type,
    math_fidelity,
    tile_shape,
    formats,
    *,
    full_tile_only,
):
    """The opt-in of one build, the compile-time tile_bank of the llk_api inits (the harness kernels read their formats at run time, so
    the Column table gate is decided here). With the tile dimensions a compile axis (perf ids) only a full 32x32 tile takes it, so a
    partial-tile build is the per-face build; with the tile dimensions a runtime axis (functional ids) the build serves every tile shape
    and the LLK falls back to one bank per face at run time. Column SUM/AVG also needs a low-mantissa format in the table, as the llk_api
    does (the kernel then decides the one-phase fallback at run time). Row Max takes its one-bank path for every format and Dest mode, so
    it follows the tile shape only."""
    eligible = (
        dest_acc == DestAccumulation.Yes
        and reduce_dim in (ReduceDimension.Row, ReduceDimension.Column)
        and pool_type in (ReducePool.Sum, ReducePool.Average)
        and math_fidelity in (MathFidelity.HiFi3, MathFidelity.HiFi4)
    )
    if (
        eligible
        and reduce_dim == ReduceDimension.Column
        and not kernel_table_has_low_mantissa(formats, dest_acc)
    ):
        return REDUCE_TILE_BANK_OFF()
    full_tile = tile_shape.total_num_faces() == 4 and tile_shape.face_r_dim == 16
    row_max = reduce_dim == ReduceDimension.Row and pool_type == ReducePool.Max
    if (eligible or row_max) and (full_tile or not full_tile_only):
        return REDUCE_TILE_BANK_ON()
    return REDUCE_TILE_BANK_OFF()


def reduce_row_phase_products(
    src_a, src_b, input_format, math_fidelity, tile_idx, tile_shape
):
    """Per fidelity phase and face, the 16x16 products one tile of a Row SUM/AVG adds into Dest (shape [phases][4 faces][256]).

    Same operands, transposes and phase masks as ReduceGapoolGolden; the products are exact for the sparse stimuli this is used with.
    """
    golden = ReduceGapoolGolden()
    dim = tile_shape.face_c_dim
    face_size = dim * dim
    tile_size = tile_shape.total_tile_size()
    a = src_a[tile_idx * tile_size : (tile_idx + 1) * tile_size].to(torch.float32)
    a = a.view(4, dim, dim).transpose(1, 2).contiguous().flatten()
    b = src_b[:face_size].to(torch.float32)
    phases = ReduceGapoolGolden.MATH_FIDELITY_TO_ITER_COUNT[math_fidelity] + 1
    products = []
    for phase in range(phases):
        # The scaler is SrcA and the data SrcB, as in ReduceGapoolGolden._compute_gapool
        scaler_masked, data_masked = golden._apply_fidelity_masking(
            input_format, b, a, phase
        )
        products.append(
            torch.matmul(
                scaler_masked.view(1, dim, dim).float(),
                data_masked.view(4, dim, dim).float(),
            ).view(4, -1)
        )
    return products


def reduce_row_exact_order(
    src_a,
    src_b,
    input_format,
    math_fidelity,
    tile_cnt,
    tile_shape,
    *,
    phase_major=False,
):
    """Dest value of every lane of a Row SUM to-one reduce when each MVMUL rounds into Dest (fp32 per write).

    Output faces 0 and 2 hold the f0+f1 and f2+f3 sums. The one-bank-per-face walk and the tile-bank walk accumulate all phases of
    a lane's first face and then all phases of its second (phase_major=False). phase_major=True is the order that interleaves the
    two faces phase by phase, kept only to prove a stimulus tells the two orders apart.
    """
    dim = tile_shape.face_c_dim
    golden = ReduceGapoolGolden()
    acc = torch.zeros(2, dim * dim, dtype=torch.float32)
    for tile in range(tile_cnt):
        products = reduce_row_phase_products(
            src_a, src_b, input_format, math_fidelity, tile, tile_shape
        )
        for pair in range(2):
            first, second = 2 * pair, 2 * pair + 1
            order = (
                [(f, p) for p in range(len(products)) for f in (first, second)]
                if phase_major
                else [(f, p) for f in (first, second) for p in range(len(products))]
            )
            for face, phase in order:
                acc[pair] = acc[pair] + products[phase][face]
    face_results = torch.zeros(4, dim * dim, dtype=torch.float32)
    face_results[0], face_results[2] = acc[0], acc[1]
    return golden._accumulate_gapool_results(
        face_results,
        src_b,
        DataFormat.Float32,
        ReduceDimension.Row,
        ReduceGapoolGolden.MATH_FIDELITY_TO_ITER_COUNT[math_fidelity],
        tile_shape,
        fp32_acc=True,
    )


def reduce_row_order_stimulus(tile_cnt):
    """Float32 tiles whose Row SUM to-one result depends on the order of the Dest accumulation.

    Every face row holds one non-zero element, so each MVMUL product is exact. In each lane the first face of a pair holds 1 + 2^-10
    (its 2^-10 comes with a later fidelity phase than the 1), the second face 2^24, and the second tile -2^24 in the first face (any further tile is zero). Adding
    all phases of the first face before the second gives 2^24 + 2 - 2^24 = 2; interleaving them phase by phase loses the 2^-10 against
    2^24 and gives 0.
    """
    dim = 16
    tiles = torch.zeros(tile_cnt, 4, dim, dim, dtype=torch.float32)
    for row in range(dim):
        for pair in range(2):
            first, second = 2 * pair, 2 * pair + 1
            tiles[0, first, row, row] = 1 + 2**-10
            tiles[0, second, row, (row + 3) % dim] = 2.0**24
            tiles[1, first, row, (row + 5) % dim] = -(2.0**24)
    return tiles.flatten()


# Per-tile SrcA scales: distinct magnitudes make a re-read SrcA tile miss the golden
DISTINCT_TILE_SCALES = torch.tensor([1.0, 1.25, 1.5, 1.75])

# Int8 data accumulates in an Int32 Dest. An Int8 output only holds a max without overflow.
INT_REDUCE_FORMATS = [
    InputOutputFormat(DataFormat.Int8, DataFormat.Int32),
    InputOutputFormat(DataFormat.Int8, DataFormat.Int8),
]

# Float32 joins only through the two pairs the shared perf matrix uses.
REDUCE_FORMATS = (
    input_output_formats([DataFormat.Float16_b])
    + [
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float32, DataFormat.Float16_b),
    ]
    + quasar_mx_smoke(DataFormat.MxFp4, DataFormat.Float16_b)
    + INT_REDUCE_FORMATS
)


def reduce_dest_acc_modes(formats):
    if formats.input_format.is_integer():
        return [DestAccumulation.Yes]
    return get_valid_dest_accumulation_modes(formats)


def reduce_pool_types(formats, reduce_dim):
    if not formats.input_format.is_integer():
        return POOL_TYPES
    # The integer scaler is 1, so there is no AVG. The scalar SUM partials do not fit back into SrcA.
    if (
        formats.output_format != DataFormat.Int32
        or reduce_dim == ReduceDimension.Scalar
    ):
        return [ReducePool.Max]
    return [ReducePool.Max, ReducePool.Sum]


def reduce_tile_dimensions(formats, *, is_perf=False):
    functional_tile_sizes = [
        td
        for td in SUPPORTED_TILE_SIZES
        if not is_mx_unsupported_tile_dims(
            formats.input_format, formats.output_format, td
        )
    ]
    return (
        select_perf_tile_sizes(functional_tile_sizes)
        if is_perf
        else functional_tile_sizes
    )


def reduce_is_reduce_to_one_modes(formats, reduce_dim, pool_type):
    if formats.input_format.is_mx_format():
        return [False]
    return reduce_to_one_modes(reduce_dim, pool_type)


class DenseReduceStimuliConfig(StimuliConfig):
    def __init__(self, *args, res_tile_dimensions, **kwargs):
        super().__init__(*args, **kwargs)
        self.res_tile_dimensions = res_tile_dimensions

    def _res_config(self):
        res_shape = construct_tile_shape(self.res_tile_dimensions)
        res_config = copy.copy(self)
        res_config.tile_dimensions = self.res_tile_dimensions
        res_config.num_faces = res_shape.total_num_faces()
        res_config.face_r_dim = res_shape.face_r_dim
        return res_config

    def collect_results(self, location="0,0"):
        return StimuliConfig.collect_results(self._res_config(), location)

    @property
    def result_buffer_num_bytes(self):
        return StimuliConfig.result_buffer_num_bytes.fget(self._res_config())

    def collect_raw_result_bytes(self, location="0,0"):
        return StimuliConfig.collect_raw_result_bytes(self._res_config(), location)

    def clear_result_buffer(self, location="0,0", fill_byte=0xA5):
        StimuliConfig.clear_result_buffer(self._res_config(), location, fill_byte)


def reduce_input_dimensions():
    return [64, 64]


def reduce_math_fidelities(formats, pool_type):
    # GMPOOL (Max) ignores fidelity, so only LoFi is meaningful.
    if pool_type == ReducePool.Max:
        return [MathFidelity.LoFi]
    # MX inputs decode to Float16_b in the src registers, so LoFi is already full
    # precision for them; get_valid_math_fidelities applies that cap.
    return get_valid_math_fidelities(formats)


@pytest.mark.quasar
@parametrize(
    formats=REDUCE_FORMATS,
    tile_dimensions=runtime(
        lambda formats: reduce_tile_dimensions(formats, is_perf=False)
    ),
    dest_acc=reduce_dest_acc_modes,
    reduce_dim=[ReduceDimension.Row, ReduceDimension.Column, ReduceDimension.Scalar],
    pool_type=reduce_pool_types,
    math_fidelity=reduce_math_fidelities,
    is_reduce_to_one=reduce_is_reduce_to_one_modes,
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
    dense_tiles=[False, True],
)
def test_reduce_quasar(
    formats,
    tile_dimensions,
    dest_acc,
    reduce_dim,
    pool_type,
    math_fidelity,
    is_reduce_to_one,
    dest_sync,
    run_types,
    loop_factor,
    *,
    dense_tiles,
    is_perf=False,
    perf_report=None,
    unpack_num_tiles=1,
    distinct_tile_magnitudes=False,
    input_dimensions=None,
    operand_formats=False,
    order_sensitive=False,
    per_face_path=False,
):
    tile_shape = construct_tile_shape(tile_dimensions)
    out_tile_dimensions = (
        reduce_dense_output_tile_dims(tile_dimensions, reduce_dim)
        if dense_tiles
        else tile_dimensions
    )
    out_tile_shape = construct_tile_shape(out_tile_dimensions)

    if input_dimensions is None:
        input_dimensions = [tile_dimensions[0] * 2, tile_dimensions[1] * 2]

    src_A, tile_cnt, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=tile_dimensions,
        tile_dimensions=tile_dimensions,
    )
    assert (
        tile_cnt % unpack_num_tiles == 0
    ), f"tile_cnt {tile_cnt} must be a multiple of unpack_num_tiles {unpack_num_tiles}"

    if distinct_tile_magnitudes:
        tile_scales = DISTINCT_TILE_SCALES[
            torch.arange(tile_cnt) % len(DISTINCT_TILE_SCALES)
        ]
        src_A = (
            src_A * tile_scales.repeat_interleave(tile_shape.total_tile_size())
        ).to(src_A.dtype)

    if pool_type in [
        ReducePool.Max,
        ReducePool.Sum,
    ]:
        src_B = torch.full((tile_shape.total_tile_size(),), 1)
    else:
        # reduce average divides by length of elements in array we reduce
        if reduce_dim == ReduceDimension.Row:
            src_B = torch.full((tile_shape.total_tile_size(),), 1 / tile_dimensions[1])
        elif reduce_dim == ReduceDimension.Column:
            src_B = torch.full((tile_shape.total_tile_size(),), 1 / tile_dimensions[0])
        else:  # Scalar
            src_B = torch.full(
                (tile_shape.total_tile_size(),),
                1 / math.sqrt(tile_dimensions[0] * tile_dimensions[1]),
            )

    if order_sensitive:
        # Dest accumulation order: sparse stimulus, golden that rounds into Dest per MVMUL, bit-exact compare
        src_A = reduce_row_order_stimulus(tile_cnt)

    output_tile_cnt = 1 if is_reduce_to_one else tile_cnt

    if not is_perf and order_sensitive:
        golden_tensor = reduce_row_exact_order(
            src_A,
            src_B,
            formats.input_format,
            math_fidelity,
            tile_cnt,
            tile_shape,
        )
        phase_major_tensor = reduce_row_exact_order(
            src_A,
            src_B,
            formats.input_format,
            math_fidelity,
            tile_cnt,
            tile_shape,
            phase_major=True,
        )
        assert not torch.equal(
            golden_tensor, phase_major_tensor
        ), "the stimulus does not tell the two accumulation orders apart"
    elif not is_perf:
        if pool_type == ReducePool.Max:
            generate_golden = get_golden_generator(ReduceGolden)
            golden_tensor = generate_golden(
                src_A,
                reduce_dim,
                pool_type,
                formats.output_format,
                tile_cnt,
                reduce_to_one=is_reduce_to_one,
                tile_shape=tile_shape,
                input_format=formats.input_format,
            )
        else:
            generate_golden = get_golden_generator(ReduceGapoolGolden)
            golden_tensor = generate_golden(
                src_A,
                src_B,
                formats.output_format,
                reduce_dim,
                math_fidelity,
                tile_cnt,
                tile_shape=tile_shape,
                input_format=formats.input_format,
                dest_acc=dest_acc,
            )
            if is_reduce_to_one:
                # Sum the fidelity-masked per-tile results so the golden still tracks fidelity.
                golden_tensor = (
                    golden_tensor.to(torch.float32)
                    .view(tile_cnt, -1)
                    .sum(dim=0)
                    .to(format_dict[formats.output_format])
                )

        if dense_tiles:
            tiles = golden_tensor.view(
                -1,
                tile_shape.total_num_faces(),
                tile_shape.face_r_dim,
                tile_shape.face_c_dim,
            )
            dense = torch.zeros(
                tiles.shape[0],
                out_tile_shape.total_num_faces(),
                out_tile_shape.face_r_dim,
                tile_shape.face_c_dim,
                dtype=tiles.dtype,
            )
            if reduce_dim == ReduceDimension.Column:
                dense[:, :, 0, :] = tiles[:, : tile_shape.num_faces_c_dim, 0, :]
            elif reduce_dim == ReduceDimension.Row:
                dense[:, :, : tile_shape.face_r_dim, 0] = tiles[
                    :, :: tile_shape.num_faces_c_dim, :, 0
                ]
            else:
                dense[:, 0, 0, 0] = tiles[:, 0, 0, 0]
            golden_tensor = dense.flatten()

    mathop = mathop_mapping[reduce_dim]

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    tile_bank_template = (
        REDUCE_TILE_BANK_OFF()
        if per_face_path
        else reduce_tile_bank(
            dest_acc,
            reduce_dim,
            pool_type,
            math_fidelity,
            tile_shape,
            formats,
            full_tile_only=is_perf,
        )
    )
    # A full tile in a SUM/AVG tile-bank build takes the tile-bank path (the other tile shapes fall back to one bank per face)
    on_tile_bank_path = (
        isinstance(tile_bank_template, REDUCE_TILE_BANK_ON)
        and pool_type != ReducePool.Max
        and tile_shape.total_num_faces() == 4
        and tile_shape.face_r_dim == 16
    )

    test_config_kwargs = {
        "test_name": "sources/quasar/reduce_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_FIDELITY(math_fidelity),
            MATH_OP(mathop=mathop, pool_type=pool_type),
            UNPACKER_ENGINE_SEL(),
            DEST_SYNC(dest_sync),
            tile_bank_template,
            (
                REDUCE_OPERAND_FORMATS_ON()
                if operand_formats
                else REDUCE_OPERAND_FORMATS_OFF()
            ),
            DENSE_TILES(dense_tiles),
        ],
        "runtimes": [
            generate_input_dim(
                input_dimensions,
                input_dimensions,
                tile_dimensions=tile_dimensions,
            ),
            TILE_COUNT(tile_cnt),
            NUM_TILES_IN_BLOCK(input_num_tiles_in_block=unpack_num_tiles),
            REDUCE_TO_ONE(is_reduce_to_one),
            TEST_FACE_DIMS(tile_shape.face_r_dim, tile_shape.face_c_dim),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
            NUM_FACES(tile_shape.total_num_faces()),
        ],
        "variant_stimuli": DenseReduceStimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format_B,
            formats.output_format,
            res_tile_dimensions=out_tile_dimensions,
            tile_count_A=tile_cnt,
            tile_count_B=1,
            tile_count_res=output_tile_cnt,
            num_faces=tile_shape.total_num_faces(),
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=tile_dimensions,
            use_dense_tile_dimensions=True,
        ),
        # Reduce needs its operands in SrcA/SrcB; it never unpacks to Dest.
        "unpack_to_dest": False,
        "dest_acc": dest_acc,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)
    if (
        dense_tiles
        and reduce_dim == ReduceDimension.Row
        and pool_type == ReducePool.Max
        and tile_shape.face_r_dim < 8
    ):
        # Max on tiles under 8 rows leaves -inf in column 0 of the rows past face_r_dim (see reduce.h).
        # Every other datum, including columns 1 to 15, is still compared against the zero golden.
        res_tensor = res_tensor.clone().view(
            -1,
            out_tile_shape.total_num_faces(),
            out_tile_shape.face_r_dim,
            out_tile_shape.face_c_dim,
        )
        res_tensor[:, :, tile_shape.face_r_dim :, 0] = 0
        res_tensor = res_tensor.flatten()

    if order_sensitive:
        assert torch.equal(
            res_tensor.to(torch.float32), golden_tensor.to(torch.float32)
        ), "Dest accumulation order differs from the one-bank-per-face walk"
        return

    if on_tile_bank_path:
        # The tile-bank path adds the same products into Dest in the same order as the one-bank-per-face walk, so the result is the
        # golden bit for bit: a dropped fidelity phase moves a Float32 result by thousands of steps and fails here, where the default
        # tolerance (about 3e-3 relative) lets a HiFi2 sum pass against a HiFi3 golden. The one exception is a Float16_b result of a
        # wider input: the packer rounds Dest to bfloat16 and the golden rounds the other way in a few lanes, one step apart.
        narrowed = (
            formats.output_format == DataFormat.Float16_b
            and formats.input_format != DataFormat.Float16_b
            and not formats.input_format.is_mx_format()
        )
        assert passed_test(
            golden_tensor,
            res_tensor,
            formats.output_format,
            tile_shape=out_tile_shape,
            print_errors=True,
            max_ulp=1 if narrowed else 0,
        ), "Assert against golden failed"
        return

    assert passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        tile_shape=out_tile_shape,
        print_errors=True,
        # 16-bit Dest accumulates tile by tile in bf16, the golden sums in float32
        max_ulp=2 if dest_acc == DestAccumulation.No and is_reduce_to_one else None,
    ), "Assert against golden failed"


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    tile_dimensions=[(32, 32), (16, 32)],
    reduce_dim=[ReduceDimension.Row, ReduceDimension.Column, ReduceDimension.Scalar],
    pool_type=POOL_TYPES,
    unpack_num_tiles=[1, 2, 4],
    dense_tiles=[False, True],
)
def test_reduce_quasar_multi_tile_unpack(
    formats, tile_dimensions, reduce_dim, pool_type, unpack_num_tiles, dense_tiles
):
    test_reduce_quasar(
        formats,
        tile_dimensions,
        DestAccumulation.No,
        reduce_dim,
        pool_type,
        MathFidelity.LoFi,
        is_reduce_to_one=False,
        dest_sync=DEST_SYNC().dest_sync,  # DestSync.Half
        run_types=[PerfRunType.L1_TO_L1],
        loop_factor=1,
        unpack_num_tiles=unpack_num_tiles,
        distinct_tile_magnitudes=True,
        dense_tiles=dense_tiles,
    )


# Tiles folded into the single output tile: N >= 8.
REDUCE_TO_ONE_TILE_COUNTS = [8, 16]


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    reduce_dim=[ReduceDimension.Row, ReduceDimension.Column, ReduceDimension.Scalar],
    pool_type=POOL_TYPES,
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    tile_cnt=runtime(REDUCE_TO_ONE_TILE_COUNTS),
    dense_tiles=[False, True],
)
def test_reduce_quasar_multi_tile_to_one(
    formats,
    dest_acc,
    reduce_dim,
    pool_type,
    dest_sync,
    tile_cnt,
    dense_tiles,
):
    """Reduce N > 1 tiles into one DEST tile for every pool type and reduce dimension."""
    test_reduce_quasar(
        formats,
        (32, 32),
        dest_acc,
        reduce_dim,
        pool_type,
        MathFidelity.LoFi,
        True,
        dest_sync,
        [PerfRunType.L1_TO_L1],
        1,
        input_dimensions=[32 * tile_cnt, 32],
        dense_tiles=dense_tiles,
    )


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Float16_b]),
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    reduce_dim=[ReduceDimension.Row, ReduceDimension.Column],
    pool_type=[ReducePool.Max, ReducePool.Sum],
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    blocks=runtime(list(DEST_DEPTH_BLOCK_COUNTS)),
    dense_tiles=[False, True],
)
def test_reduce_quasar_dest_depth(
    formats,
    dest_acc,
    reduce_dim,
    pool_type,
    dest_sync,
    blocks,
    dense_tiles,
):
    """Per-tile reduce over 4 and 8 Dest sections of SyncHalf size.

    reduce_quasar_test.cpp sizes sections at the SyncHalf capacity in both sync modes, so the
    DestSync.Full variants repeat the Full dvalid/section-done handshake at Half depth.
    """
    test_reduce_quasar(
        formats,
        (32, 32),
        dest_acc,
        reduce_dim,
        pool_type,
        MathFidelity.LoFi,
        False,
        dest_sync,
        [PerfRunType.L1_TO_L1],
        1,
        input_dimensions=[32 * blocks * max_dest_tiles(dest_acc, DestSync.Half), 32],
        dense_tiles=dense_tiles,
    )


# Row SUM/AVG with HiFi3/HiFi4 and a 32-bit Dest takes one SrcB bank per tile (the tile-bank path). The scaler is in SrcA and the
# data in SrcB; with a 32-bit Dest Float16_b stays Float16_b in the source registers and Float32 becomes Tf32, and only
# Float16/Tf32 carry the low mantissa bits the HiFi phases use. So the formats of the two operands fix the phase schedule
# (phase count, counter step): equal-format ids of test_reduce_quasar reach 3 (HiFi3) and 4 (HiFi4) phases with step 1, and
# these (data, scaler) pairs reach the others (a data format in the list below that is not named takes the schedule of its register format):
#   Float16_b data, Float16_b scaler: 1 phase (SrcA and SrcB narrow), the single replay branch
#   Float16_b data, Float32 scaler:   2 phases, step 1 (SrcA wide, SrcB narrow)
#   Float32 data,   Float16_b scaler: 2 phases, step 2 (SrcA narrow, SrcB wide)
# Float32 data with a Float32 scaler is the equal-format Float32 id of test_reduce_quasar, so it is not repeated here. MxFp4 data
# (the one MX pair every other test keeps) unpacks to Float16_b registers, so it takes the one-phase schedule of the Float16_b data.
TILE_BANK_DATA_FORMATS = [DataFormat.Float16_b, DataFormat.Float32, DataFormat.MxFp4]


def tile_bank_scaler_formats(data_format):
    return [DataFormat.Float16_b] + (
        [DataFormat.Float32] if data_format == DataFormat.Float16_b else []
    )


def tile_bank_operand_formats(data_format, scaler_format):
    outputs = (
        [DataFormat.Float16_b]
        if data_format.is_mx_format()
        else [DataFormat.Float16_b, DataFormat.Float32]
    )
    return [
        InputOutputFormat(data_format, output, input_format_B=scaler_format)
        for output in outputs
    ]


@pytest.mark.quasar
@parametrize(
    data_format=TILE_BANK_DATA_FORMATS,
    scaler_format=tile_bank_scaler_formats,
    formats=tile_bank_operand_formats,
    pool_type=[ReducePool.Sum, ReducePool.Average],
    # Float16_b is exact at LoFi, which is why get_valid_math_fidelities stops there; this test exercises the phase
    # schedule that HiFi3/HiFi4 resolve to for these operand formats, so it names the fidelities itself.
    math_fidelity=[MathFidelity.HiFi3, MathFidelity.HiFi4],
    is_reduce_to_one=lambda formats, pool_type: reduce_is_reduce_to_one_modes(
        formats, ReduceDimension.Row, pool_type
    ),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
)
def test_reduce_quasar_tile_bank_operand_formats(
    data_format,
    scaler_format,
    formats,
    pool_type,
    math_fidelity,
    is_reduce_to_one,
    dest_sync,
):
    """Row SUM/AVG tile-bank path with the data and the scaler in different formats, one id per phase schedule."""
    test_reduce_quasar(
        formats,
        (32, 32),
        DestAccumulation.Yes,
        ReduceDimension.Row,
        pool_type,
        math_fidelity,
        is_reduce_to_one,
        dest_sync,
        [PerfRunType.L1_TO_L1],
        1,
        operand_formats=True,
        dense_tiles=False,
    )


# Narrow data with a wide scaler (Float16_b data, Float32 scaler), the pair metal takes when a kernel scales Float16_b data by a Float32
# buffer: the scaler adds the second fidelity phase at HiFi3 and HiFi4 and steps the fidelity counter by 2. Unpack and math decide the
# Column tile bank from the SrcA and SrcB formats separately, so these ids run that decision for a pair where one operand is narrow.
NARROW_DATA_WIDE_SCALER_FORMATS = [
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float32, DataFormat.Float32),
]


@pytest.mark.quasar
@parametrize(
    formats=NARROW_DATA_WIDE_SCALER_FORMATS,
    tile_dimensions=[(32, 32), (16, 32), (32, 16)],
    pool_type=[ReducePool.Sum, ReducePool.Average],
    math_fidelity=[MathFidelity.HiFi2, MathFidelity.HiFi3, MathFidelity.HiFi4],
    is_reduce_to_one=[False, True],
)
def test_reduce_quasar_narrow_data_wide_scaler(
    formats, tile_dimensions, pool_type, math_fidelity, is_reduce_to_one
):
    """Column SUM/AVG of Float16_b data with a Float32 scaler in a 32-bit Dest, full and partial tiles, at HiFi2 (one phase),
    HiFi3 and HiFi4 (two phases)."""
    test_reduce_quasar(
        formats,
        tile_dimensions,
        DestAccumulation.Yes,
        ReduceDimension.Column,
        pool_type,
        math_fidelity,
        is_reduce_to_one,
        DEST_SYNC().dest_sync,  # DestSync.Half
        [PerfRunType.L1_TO_L1],
        1,
        operand_formats=True,
        dense_tiles=False,
    )


@pytest.mark.quasar
@parametrize(
    formats=[InputOutputFormat(DataFormat.Float32, DataFormat.Float32)],
    math_fidelity=[MathFidelity.HiFi3, MathFidelity.HiFi4],
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    tile_cnt=runtime([2, 8]),
    per_face_path=[False, True],
)
def test_reduce_quasar_tile_bank_dest_order(
    formats, math_fidelity, dest_sync, tile_cnt, per_face_path
):
    """Row SUM to-one with 32-bit Dest: every lane accumulates its faces and fidelity phases in the order of the one-bank-per-face
    walk, bit for bit (a cancellation stimulus that an interleaving of the two faces of a lane fails, see reduce_row_order_stimulus).
    per_face_path=True builds the same ids without the tile-bank path: the control that the model follows the one-bank-per-face kernels.
    """
    test_reduce_quasar(
        formats,
        (32, 32),
        DestAccumulation.Yes,
        ReduceDimension.Row,
        ReducePool.Sum,
        math_fidelity,
        True,
        dest_sync,
        [PerfRunType.L1_TO_L1],
        1,
        input_dimensions=[32 * tile_cnt, 32],
        order_sensitive=True,
        dense_tiles=False,
        per_face_path=per_face_path,
    )


from helpers.chip_architecture import ChipArchitecture, get_chip_architecture

_ARCH = get_chip_architecture()


# 2x-packed FP4 register-format variants for the reduce-GAPOOL pipeline. L1 stays MxFp4;
# the unpacker produces MxFp4_2x_A/B in src registers. GAPOOL is one of the op_mmul-gated
# instructions (alongside MVMUL/MVMULDI per tt_instruction_issue.sv).
# Sub-datum expansion in the SrcA format-mux fires correctly for Sum/Average pool types.
# Max pool uses GMPOOL which is NOT in the op_mmul list and is therefore excluded.
#
# Only Column and Row are tested here because scalar reduce reads its partial results back
# from Dest, which does not work with MXFP4_2x.
@pytest.mark.quasar
@pytest.mark.skipif(
    _ARCH != ChipArchitecture.QUASAR or is_4row_arch(),
    reason="MxFp4_2x register formats do not exist on the 4-row Quasar variant (no FP4 packing in its source registers)",
)
@parametrize(
    register_format_hint=[DataFormat.MxFp4_2x_A, DataFormat.MxFp4_2x_B],
    formats=lambda register_format_hint: [
        InputOutputFormat(
            DataFormat.MxFp4,
            DataFormat.Float16,
            register_format_hint=register_format_hint,
        ),
        InputOutputFormat(
            DataFormat.MxFp4,
            DataFormat.Float16_b,
            register_format_hint=register_format_hint,
        ),
    ],
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    reduce_dim=[ReduceDimension.Column, ReduceDimension.Row],
    pool_type=[ReducePool.Sum, ReducePool.Average],
    math_fidelity=lambda formats: get_valid_math_fidelities(formats),
    dest_sync=lambda: quasar_dest_sync_modes(is_perf=False),
    run_types=[[PerfRunType.L1_TO_L1]],
    loop_factor=[1],
)
def test_reduce_mxfp4_2x_gapool_quasar(
    register_format_hint,
    formats,
    dest_acc,
    reduce_dim,
    pool_type,
    math_fidelity,
    dest_sync,
    run_types,
    loop_factor,
    *,
    is_perf=False,
    perf_report=None,
):
    input_dimensions = reduce_input_dimensions()
    tile_shape = construct_tile_shape((32, 32))

    src_A, tile_cnt, _, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
    )

    # SrcB scale: Sum uses 1.0 per element; Average uses 1/32 so the row/col reduce gives
    # the mean across the 32-element pool dimension.
    if pool_type == ReducePool.Sum:
        src_B = torch.full((tile_shape.total_tile_size(),), 1)
    else:  # Average
        src_B = torch.full((tile_shape.total_tile_size(),), 1 / 32)

    if not is_perf:
        generate_golden = get_golden_generator(ReduceGapoolGolden)
        golden_tensor = generate_golden(
            src_A,
            src_B,
            formats.output_format,
            reduce_dim,
            math_fidelity,
            tile_cnt,
            input_format=formats.input_format,
        )

    mathop = mathop_mapping[reduce_dim]

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": "sources/quasar/reduce_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_FIDELITY(math_fidelity),
            MATH_OP(mathop=mathop, pool_type=pool_type),
            UNPACKER_ENGINE_SEL(),
            DEST_SYNC(dest_sync),
            reduce_tile_bank(
                dest_acc,
                reduce_dim,
                pool_type,
                math_fidelity,
                tile_shape,
                formats,
                full_tile_only=is_perf,
            ),
            REDUCE_OPERAND_FORMATS_OFF(),
            DENSE_TILES(False),
        ],
        "runtimes": [
            generate_input_dim(input_dimensions, input_dimensions),
            TILE_COUNT(tile_cnt),
            NUM_TILES_IN_BLOCK(),
            REDUCE_TO_ONE(False),
            TEST_FACE_DIMS(tile_shape.face_r_dim, tile_shape.face_c_dim),
            NUM_FACES_R_DIM(tile_shape.num_faces_r_dim),
            NUM_FACES_C_DIM(tile_shape.num_faces_c_dim),
            NUM_FACES(tile_shape.total_num_faces()),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt,
            tile_count_B=1,
            tile_count_res=tile_cnt,
            num_faces=tile_shape.total_num_faces(),
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=(32, 32),
            use_dense_tile_dimensions=True,
        ),
        "unpack_to_dest": False,
        "dest_acc": dest_acc,
    }

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format, golden_tensor)

    test_passed = passed_test(
        golden_tensor,
        res_tensor,
        formats.output_format,
        print_errors=False,
    )

    assert test_passed, "Assert against golden failed"
