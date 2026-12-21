# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import math
from dataclasses import dataclass
from enum import Enum

import pytest
import torch
from helpers.chip_architecture import ChipArchitecture, get_chip_architecture
from helpers.constraints import skip_if_32bit_input_without_dest_acc
from helpers.data_format_inference import dest_acc_for
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generators import (
    ELEMENTS_PER_TILE,
    TILE_DIM,
    TILE_DIMENSIONS,
    UnarySFPUGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    BlocksCalculationAlgorithm,
    DestAccumulation,
    DestSync,
    MathOperation,
    PerfRunType,
    ReducePool,
    format_dict,
)
from helpers.logger import logger
from helpers.param_config import (
    get_num_blocks_and_num_tiles_in_block,
    parametrize,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.reduce_prod import (
    PROD_DIMENSIONS,
    PROD_SPECIAL_CLASSES,
    PROD_STIMULI,
    check_prod_result,
    generate_prod_special_tile,
    generate_prod_stimuli,
    prod_tile_results,
)
from helpers.sfpu_domains import (
    generated_nan_sign_is_asserted,
    nan_survives_to_l1,
    specials_safe,
)
from helpers.stimuli_config import StimuliConfig
from helpers.test_variant_parameters import (
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_OP,
    NUM_BLOCKS,
    NUM_FACES,
    NUM_TILES_IN_BLOCK,
    TILE_COUNT,
    TemplateParameter,
    generate_input_dim,
)
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import passed_test, result_tensor

max_tiles = 4

# Integer reduction-identity sentinels used to pad sub-tile column reduces
# (see get_reduce_pad_value). Sourced from torch.iinfo so the limits are named
# rather than hard-coded hex/decimal literals.
INT32_MAX = torch.iinfo(torch.int32).max  # 0x7FFFFFFF
INT32_MIN = torch.iinfo(torch.int32).min  # 0x80000000
# MAX-reduce identity for two's-complement Int32: INT32_MIN would also work as the
# additive-order minimum, but ttnn's get_pad_value uses INT32_MIN + 1, so we match it.
INT32_PAD_MIN = INT32_MIN + 1  # -0x7FFFFFFF
UINT16_MAX = torch.iinfo(torch.uint16).max  # 0xFFFF
UINT32_MAX = torch.iinfo(torch.uint32).max  # 0xFFFFFFFF
UINT32_BIT31 = 2**31  # 0x80000000

MAX_MIN_POOLS = [ReducePool.Min, ReducePool.Max]

INPUT_DIMENSIONS = [
    [m, n]
    for m in range(TILE_DIM, max_tiles * TILE_DIM + 1, TILE_DIM)
    for n in range(TILE_DIM, max_tiles * TILE_DIM + 1, TILE_DIM)
    if m * n <= max_tiles * TILE_DIM * TILE_DIM
]


def get_format_input_bounds(formats: InputOutputFormat) -> list[tuple[int, int]]:
    """Get valid stimuli bounds based on data format.
    - range needs to be cut off at 1000 for Sum reduction kernels with UInt16 input format to avoid overflow.
    """
    if formats.input_format in [DataFormat.UInt32, DataFormat.UInt16]:
        return [(0, 1000)]
    return [(-1000, 1000), (0, 1000), (-1000, 0)]


def get_supported_reduce_axioms(
    pool_type: ReducePool, formats: InputOutputFormat
) -> list[MathOperation]:
    # UInt16 MAX/MIN is column-only. Wormhole rejects a row reduce outright, at the REDUCE_COL
    # static_assert in calculate_reduce_max_min_uint16. Blackhole compiles it but is no better off:
    # without a 32-bit dest the UINT16 load trips the row MAX/MIN static_assert, and with one it
    # routes through the INT32 sign-magnitude row path, which never masks UInt16's high bits.
    if (
        pool_type in (ReducePool.Max, ReducePool.Min)
        and formats.input_format == DataFormat.UInt16
    ):
        return [MathOperation.ReduceColumn]
    # Row reduce (REDUCE_ROW) supports SUM/MAX/MIN for every format and AVG for float formats only
    # (the row AVG divisor is the runtime column count, which only the float reciprocal-multiply
    # divides exactly; integer AVG stays column-only). See ckernel_sfpu_reduce.h::calculate_reduce.
    if pool_type in (ReducePool.Sum, ReducePool.Max, ReducePool.Min):
        return [MathOperation.ReduceRow, MathOperation.ReduceColumn]
    # Only Float32/Float16_b: the kernel's `is_float_format` AVG row gate treats just these two as
    # float, so a Float16 row AVG would hit the calculate_reduce static_assert at compile time.
    if pool_type == ReducePool.Average and formats.input_format in (
        DataFormat.Float32,
        DataFormat.Float16_b,
    ):
        return [MathOperation.ReduceRow, MathOperation.ReduceColumn]
    return [MathOperation.ReduceColumn]


# Base data formats exercised by the reduce suite.
REDUCE_BASE_FORMATS = [
    DataFormat.Float32,
    DataFormat.Int32,
    DataFormat.UInt32,
    DataFormat.UInt16,
    DataFormat.Float16_b,
]

# Float32, Int32 and Float16_b are the formats ttnn routes to the SFPU reduce: a Float16_b MIN always
# takes it on Wormhole and Blackhole. Float16_b shares the Float32 fold, but with a 16-bit Dest it
# loads and stores at a different width; the Quasar perf_sfpu_reduce times it too. UInt16 and
# UInt32 take separate kernel paths (the unsigned MAX/MIN order maps, and the UInt16 column kernel),
# so they are timed too rather than assumed to track their signed twins.
REDUCE_PERF_FORMATS = [
    DataFormat.Float32,
    DataFormat.Int32,
    DataFormat.UInt32,
    DataFormat.UInt16,
    DataFormat.Float16_b,
]


def reduce_format_pairs(
    pool_type: ReducePool, base_formats: list[DataFormat]
) -> list[InputOutputFormat]:
    """Input/output format pairs for the reduce suite.

    A UInt16 Sum/Average reduction can exceed the UInt16 range: a single 32-wide tile row/column
    sums up to 32 values, and a multi-tile row reduction sums even more (e.g. 128 columns of up to
    1000 reaches ~128000 >> 65535). To avoid output overflow we widen the OUTPUT to UInt32 for those
    cases; the SFPU already accumulates in 32-bit and stores the full word into a 32-bit (fp32) dest.
    Every other case keeps input == output.
    """
    widening = pool_type in (ReducePool.Sum, ReducePool.Average)
    return [
        (
            InputOutputFormat(fmt, DataFormat.UInt32)
            if (widening and fmt == DataFormat.UInt16)
            else InputOutputFormat(fmt, fmt)
        )
        for fmt in base_formats
    ]


def get_reduce_formats(pool_type: ReducePool) -> list[InputOutputFormat]:
    return reduce_format_pairs(pool_type, REDUCE_BASE_FORMATS)


def get_reduce_perf_formats(pool_type: ReducePool) -> list[InputOutputFormat]:
    """Perf sweep pairs. Same widening as the functional suite, so every timed case is one that
    test_sfpu_reduce validates: a UInt16 Sum timed as UInt16->UInt16 would use a store mode
    (pack_low16) that nothing checks for correctness."""
    return reduce_format_pairs(pool_type, REDUCE_PERF_FORMATS)


class SfpuReduceDispatch(Enum):
    """How the math thread calls the reduce.

    Direct starts the SFPU at each call's Dest index and calls calculate_reduce, leaving the section
    open for the block loop to close once per Dest block. Api calls it through SFPU_UNARY_CALL, as the
    compute API's sfpu_reduce does, which also closes the section after every call. ApiReinit also runs
    sfpu_reduce_init before every call, as a kernel that interleaves the reduce with another SFPU op
    must. test_sfpu_reduce runs Direct; test_sfpu_reduce_dispatch checks Api and ApiReinit.
    """

    Direct = "Direct"
    Api = "Api"
    ApiReinit = "ApiReinit"


@dataclass
class SFPU_REDUCE_DISPATCH(TemplateParameter):
    sfpu_reduce_dispatch: SfpuReduceDispatch = SfpuReduceDispatch.Direct

    def convert_to_cpp(self) -> str:
        api = self.sfpu_reduce_dispatch != SfpuReduceDispatch.Direct
        reinit = self.sfpu_reduce_dispatch == SfpuReduceDispatch.ApiReinit
        return (
            f"constexpr bool SFPU_REDUCE_API_DISPATCH = {str(api).lower()};\n"
            f"constexpr bool SFPU_REDUCE_REINIT_PER_CALL = {str(reinit).lower()};"
        )


# The single tile and the 4-tile tall, wide and square blocks that the perf sweep times, where the functional
# validity check accepts them. The tall and wide blocks fill a 32-bit Dest half; with a 16-bit Dest (Float16_b at
# dest_acc No) they fill only half of it, while Quasar sizes those rows to 8 tiles, so at 16-bit only [32, 32]
# and [64, 64] line up with Quasar.
SFPU_REDUCE_PERF_DIMENSIONS = [[32, 32], [128, 32], [32, 128], [64, 64]]

# Every stage is timed, so one loop factor: 50, the value the multi-tile shapes already published.
SFPU_REDUCE_PERF_LOOP_FACTOR = 50


def sfpu_reduce_perf_dest_acc(formats: InputOutputFormat) -> list[DestAccumulation]:
    """The Dest widths the perf sweep times per format. Float16_b gets both: ttnn's reduce defaults
    to a 32-bit Dest, a caller's compute config can turn it off, and the Quasar perf sweep times the
    16-bit one. Every other format keeps a 32-bit Dest: the 32-bit formats need it, and the UInt16
    Sum/Average widen the output to UInt32, which only a 32-bit Dest can hold."""
    if formats.input_format == DataFormat.Float16_b:
        return [dest_acc_for(formats.input_format), DestAccumulation.Yes]
    return [DestAccumulation.Yes]


SFPU_REDUCE_PERF_SWEEP = dict(
    formats=get_reduce_perf_formats,
    dest_acc=sfpu_reduce_perf_dest_acc,
    pool_type=[ReducePool.Max, ReducePool.Sum, ReducePool.Average],
    mathop=get_supported_reduce_axioms,
)

# The pools the perf modules time.
SFPU_REDUCE_PERF_POOLS = [
    ReducePool.Max,
    ReducePool.Sum,
    ReducePool.Average,
    ReducePool.Min,
]


def use_int32_twos_complement(
    formats: InputOutputFormat, pool_type: ReducePool, mathop: MathOperation
) -> bool:
    """Whether Int32 stimuli/results use two's-complement (not sign-magnitude) L1 encoding.

    This matches how ttnn feeds the device: Int32 reduce operands sit in DEST as two's-complement.

    Both the column and the row MAX/MIN paths expect two's-complement operands. On both arches they
    load with plain ``INT32`` (bits preserved) and map each operand into the order of the
    sign-magnitude ``SFPSWAP(VEC_MIN_MAX)`` comparator (``int32_to_swap_order``), so INT32_MIN is
    handled over the full range (see ckernel_sfpu_reduce.h and tt-isa ``SFPSWAP.md``). Row MAX must
    agree with the column path because a multi-axis reduce chains column-then-row over the same DEST
    (the column path leaves two's-complement there), so the row path consumes and produces
    two's-complement just like the column path.

    SUM loads with plain ``INT32`` so the word reaches ``SFPIADD`` (a two's-complement adder)
    unchanged. Sign-magnitude stimuli would hide the SUM bug where ``INT32_2S_COMP`` corrupts
    negatives, so SUM operands are two's-complement too (for both row and column SUM).

    AVG loads with plain ``INT32`` too, and its divide-by-32 works on the two's-complement sum, so it is
    two's-complement on both arches.
    """
    if formats.input_format != DataFormat.Int32:
        return False
    if pool_type in (ReducePool.Sum, ReducePool.Average):
        return True
    if pool_type in (ReducePool.Max, ReducePool.Min):
        # Both column and row MAX/MIN take two's-complement (row MAX now matches the column path so
        # the chained multi-axis reduce is consistent).
        return True
    return False


def _sfpu_reduce_config_kwargs(
    formats,
    dest_acc,
    mathop,
    pool_type,
    input_dimensions,
    tile_cnt,
    *,
    src_A,
    src_B,
    is_perf,
    loop_factor,
    twos_complement=False,
    num_blocks=None,
    num_tiles_in_block=None,
    sfpu_reduce_dispatch=SfpuReduceDispatch.Direct,
):
    if num_blocks is None or num_tiles_in_block is None:
        num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
            DestSync.Half,
            dest_acc,
            formats,
            input_dimensions,
            TILE_DIMENSIONS,
            BlocksCalculationAlgorithm.Standard,
        )
    runtimes = [
        NUM_BLOCKS(num_blocks),
        NUM_TILES_IN_BLOCK(num_tiles_in_block),
        TILE_COUNT(tile_cnt),
        # The kernel is written for full 32x32 tiles (four faces).
        NUM_FACES(4),
    ]

    return {
        "test_name": "sources/sfpu_reduce_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            generate_input_dim(input_dimensions, input_dimensions),
            # The kernel only syncs Dest in halves.
            DEST_SYNC(DestSync.Half),
            MATH_OP(mathop=mathop, pool_type=pool_type),
            SFPU_REDUCE_DISPATCH(sfpu_reduce_dispatch),
        ],
        "runtimes": runtimes,
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt,
            tile_count_B=tile_cnt if is_perf else 1,
            tile_count_res=tile_cnt,
            twos_complement=twos_complement,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": True,
        "disable_format_inference": True,
        "compile_time_formats": True,
    }


def _run_sfpu_reduce(
    test_config_kwargs,
    *,
    is_perf=False,
    perf_report=None,
    run_types=None,
):
    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")
    if run_types is None:
        if is_perf:
            raise ValueError("run_types must be provided when is_perf=True")
        run_types = [PerfRunType.L1_TO_L1]

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if is_perf:
        configuration.run(perf_report)
        return None
    return configuration.run().result


def _run_functional_sfpu_reduce(
    formats,
    dest_acc,
    mathop,
    pool_type,
    input_dimensions,
    tile_cnt,
    src_A,
    src_B,
    *,
    num_blocks,
    num_tiles_in_block,
    twos_complement=False,
    sfpu_reduce_dispatch=SfpuReduceDispatch.Direct,
):
    test_config_kwargs = _sfpu_reduce_config_kwargs(
        formats,
        dest_acc,
        mathop,
        pool_type,
        input_dimensions,
        tile_cnt,
        src_A=src_A,
        src_B=src_B,
        is_perf=False,
        loop_factor=1,
        twos_complement=twos_complement,
        num_blocks=num_blocks,
        num_tiles_in_block=num_tiles_in_block,
        sfpu_reduce_dispatch=sfpu_reduce_dispatch,
    )
    return _run_sfpu_reduce(test_config_kwargs)


def get_reduce_pad_value(pool_type: ReducePool, input_format: DataFormat):
    """Identity fill for the padded (non-data) rows of a sub-tile column reduce.

    Mirrors ttnn's ``get_pad_value``: the pad must never win the reduction, so the device result
    over the full 32-row tile equals the golden over just the real rows. For Int32 MAX/MIN the
    operands are two's-complement (see ``use_int32_twos_complement``), so the sentinels are the
    ordinary two's-complement reduction identities.
    """
    if pool_type == ReducePool.Max:
        if input_format == DataFormat.Int32:
            # INT32_MIN + 1 (matches ttnn get_pad_value; avoids INT32_MIN).
            return INT32_PAD_MIN
        if input_format.is_integer():
            return 0  # unsigned formats: 0 is the smallest representable value
        return -3.0e30  # float "-inf"-ish, finite so PCC stays well-defined
    if pool_type == ReducePool.Min:
        if input_format == DataFormat.Int32:
            return INT32_MAX
        if input_format == DataFormat.UInt32:
            return UINT32_MAX  # UInt32 MAX/MIN orders the full unsigned range
        if input_format == DataFormat.UInt16:
            # 0xFFFF fits in the 31-bit sign-magnitude positive range the comparator orders.
            return UINT16_MAX
        if input_format.is_integer():
            return INT32_MAX
        return 3.0e30  # float "+inf"-ish
    # Sum (Average is excluded from the sub-tile sweep): additive identity.
    return 0


def get_reduce_extents(
    mathop: MathOperation,
    pool_type: ReducePool,
    formats: InputOutputFormat,
    input_dimensions: list[int],
) -> list[int]:
    """Number of real (unpadded) rows on the column-reduce axis.

    ``TILE_DIM`` (32) is the full-tile case. Smaller values keep only the first N rows as real data
    and pad the rest with the reduction identity, exercising the padded column-reduce path ttnn
    takes for ``dim=0``/``dim=1``. The sub-tile sweep is restricted to:
      * ``ReduceColumn`` (only the column reduce has a paddable 32-row axis),
      * a single tile column ``[32, 32]`` (padding is independent of the column-tile count, so
        sweeping every dimension combo only adds redundant cases), and
      * Max/Min/Sum (identity padding is exact; Average's divisor would not match a golden reduced
        over only the real rows).
    Int32 sweeps the small extents; other formats get a thin slice to keep the padding path guarded.
    """
    full = [TILE_DIM]
    if (
        mathop != MathOperation.ReduceColumn
        or input_dimensions != [TILE_DIM, TILE_DIM]
        or pool_type == ReducePool.Average
    ):
        return full
    if formats.input_format == DataFormat.Int32:
        return [1, 13, 15, 16, 17, 30, 31, TILE_DIM]
    return [15, TILE_DIM]  # thin sanity slice for non-Int32 formats


# Relative precision (unit roundoff) of the floating-point dest/output formats.
# bf16 has 7 explicit mantissa bits, fp16 has 10, fp32 has 23.
_FLOAT_FORMAT_EPS = {
    DataFormat.Float16_b: 2.0**-8,
    DataFormat.Float16: 2.0**-11,
    DataFormat.Float32: 2.0**-24,
}


def get_reduce_sum_atol(
    output_format, pool_type, mathop, input_dimensions, input_bounds
):
    """Absolute tolerance for accumulating float reductions (Sum/Average).

    Summing N values of magnitude up to M in a low-precision float format accumulates
    rounding error that scales like sqrt(N) * M * eps (the partial sums grow ~sqrt(N)*M
    and each store rounds by ~eps). On rows whose terms nearly cancel, this absolute
    error dwarfs the tiny true result, so a fixed atol/rtol spuriously fails even though
    the hardware reduction is correct (PCC stays ~0.99999). We size atol to that bound
    (with a 2x safety margin) so cancellation rows pass while genuine errors still fail.

    Returns None for non-accumulating ops (Max/Min) and integer formats, leaving the
    default exact/loose tolerances in place.
    """
    if pool_type not in (ReducePool.Sum, ReducePool.Average):
        return None

    eps = _FLOAT_FORMAT_EPS.get(output_format)
    if eps is None:  # integer formats reduce exactly; keep exact comparison
        return None

    max_term = max(abs(input_bounds[0]), abs(input_bounds[1]))
    # Number of terms accumulated per output element.
    num_terms = input_dimensions[1] if mathop == MathOperation.ReduceRow else TILE_DIM

    safety_factor = 2.0
    atol = safety_factor * max_term * eps * (num_terms**0.5)

    # Average divides the accumulated sum by the reduced extent, shrinking the error too.
    if pool_type == ReducePool.Average:
        atol /= num_terms

    # Keep at least the baseline absolute tolerance used elsewhere.
    return max(0.05, atol)


def is_valid_reduce_dimension(mathop, dest_acc, formats, dim):
    """Check if a dimension is valid for the given reduce operation."""

    try:
        num_blocks, _ = get_num_blocks_and_num_tiles_in_block(
            DestSync.Half,
            dest_acc,
            formats,
            dim,
            TILE_DIMENSIONS,
            BlocksCalculationAlgorithm.Standard,
        )
        if mathop == MathOperation.ReduceColumn:
            return True
        else:
            return num_blocks == 1  # ReduceRow needs full matrix in one block in dest
    except ValueError:
        return False


def sfpu_reduce_perf_input_dimensions(mathop, dest_acc, formats):
    """The single tile plus the multi-tile perf blocks the reduce accepts with this dest_acc (Dest-full only
    with a 32-bit Dest)."""
    single_tile, *multi_tile = SFPU_REDUCE_PERF_DIMENSIONS
    return [single_tile] + [
        dim
        for dim in multi_tile
        if is_valid_reduce_dimension(mathop, dest_acc, formats, dim)
    ]


@parametrize(
    formats=get_reduce_formats,
    mathop=get_supported_reduce_axioms,
    dest_acc=[DestAccumulation.No, DestAccumulation.Yes],
    input_bounds=get_format_input_bounds,
    pool_type=[ReducePool.Min, ReducePool.Max, ReducePool.Sum, ReducePool.Average],
    input_dimensions=lambda mathop, dest_acc, formats: [
        dim
        for dim in INPUT_DIMENSIONS
        if is_valid_reduce_dimension(mathop, dest_acc, formats, dim)
    ],
    reduced_extent=get_reduce_extents,
)
def test_sfpu_reduce(
    formats,
    dest_acc,
    mathop,
    pool_type,
    input_bounds,
    input_dimensions,
    reduced_extent,
):
    check_sfpu_reduce(
        formats,
        dest_acc,
        mathop,
        pool_type,
        input_bounds,
        input_dimensions,
        reduced_extent,
        SfpuReduceDispatch.Direct,
    )


def check_sfpu_reduce(
    formats,
    dest_acc,
    mathop,
    pool_type,
    input_bounds,
    input_dimensions,
    reduced_extent,
    sfpu_reduce_dispatch,
):
    """Run one functional reduce with the given dispatch and check it against the golden."""
    skip_if_32bit_input_without_dest_acc(formats, dest_acc)

    if (
        formats.input_format == DataFormat.UInt16
        and formats.output_format.is_32_bit()
        and dest_acc == DestAccumulation.No
    ):
        pytest.skip(
            reason="UInt16 Sum/Average widens the output to UInt32, which needs a 32-bit (fp32) dest; "
            "DestAccumulation.No has no room to store/pack the widened result"
        )

    min_value, max_value = input_bounds
    torch_format = format_dict[formats.input_format]

    # STIMULI GENERATION
    tile_cnt = input_dimensions[0] * input_dimensions[1] // ELEMENTS_PER_TILE

    # Calculate blocking parameters
    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half,
        dest_acc,
        formats,
        input_dimensions,
        TILE_DIMENSIONS,
        BlocksCalculationAlgorithm.Standard,
    )

    # STIMULI GENERATION
    stimuli_size = (tile_cnt * ELEMENTS_PER_TILE,)
    if formats.input_format.is_integer():
        src_A = torch.randint(
            low=min_value,
            high=max_value,
            size=stimuli_size,
            dtype=torch_format,
        )
    else:
        # Float formats need real fractional values, not integer-valued floats, so the
        # float accumulation/rounding paths are actually exercised (randint would only
        # ever produce whole numbers like 42.0).
        src_A = torch.empty(stimuli_size, dtype=torch_format).uniform_(
            min_value, max_value
        )
    src_B = torch.zeros_like(src_A)

    # Sub-tile column reduce: keep only the first `reduced_extent` rows of the 32-row reduce axis as
    # real data and fill the rest with the reduction identity (mirrors the padding ttnn injects when
    # folding dim=0/dim=1 onto H). The real data must win so the result matches a golden reduced over
    # only the real rows.
    if mathop == MathOperation.ReduceColumn and reduced_extent < TILE_DIM:
        pad_value = get_reduce_pad_value(pool_type, formats.input_format)
        src_A = src_A.view(TILE_DIM, tile_cnt * TILE_DIM)
        src_A[reduced_extent:, :] = pad_value
        src_A = src_A.flatten()

    # Max Reduction can do block and single tile reduction whereas Sum/Avg only do single tile reduction, convert Sum/Avg golden to do block reduction by retilizing input to src_A
    # Dimensions for Max reduction work column wise, for Sum/Avg processing tiles independently is same as column reduction on dst block dimension [32, num_tiles * 32] where num rows is 32 i.e RT_DIM=1 (same as a single tile)
    dst_dim = (
        [32, tile_cnt * 32]
        if mathop == MathOperation.ReduceColumn
        else input_dimensions
    )

    src_A = tilize_block(
        src_A, dst_dim, stimuli_format=formats.input_format
    ).flatten()  # Input tensor is tilized in dst register
    src_A_untilized = untilize_block(
        src_A, formats.input_format, dst_dim
    )  # Passed into golden since PyTorch library has no concept of tilization

    # Reduce only over the real rows; the padded rows must not contribute to the golden.
    golden_input = src_A_untilized
    if mathop == MathOperation.ReduceColumn and reduced_extent < TILE_DIM:
        golden_input = src_A_untilized[:reduced_extent]

    golden_tensor = get_golden_generator(UnarySFPUGolden)(
        mathop,
        golden_input,
        formats.output_format,
        dest_acc,
        formats.input_format,
        dst_dim,
        reduce_pool=pool_type,
    )

    res_from_L1 = _run_functional_sfpu_reduce(
        formats,
        dest_acc,
        mathop,
        pool_type,
        input_dimensions,
        tile_cnt,
        src_A,
        src_B,
        num_blocks=num_blocks,
        num_tiles_in_block=num_tiles_in_block,
        twos_complement=use_int32_twos_complement(formats, pool_type, mathop),
        sfpu_reduce_dispatch=sfpu_reduce_dispatch,
    )

    res_tensor = result_tensor(res_from_L1, formats.output_format)
    res_tensor = untilize_block(res_tensor, formats.output_format, dst_dim)

    if mathop == MathOperation.ReduceColumn:
        golden_slice = golden_tensor[0]
        res_slice = res_tensor[0]
    elif mathop == MathOperation.ReduceRow:
        golden_slice = golden_tensor[:, 0]
        res_slice = res_tensor[:, 0]
    else:
        raise ValueError(f"Unsupported math operation: {mathop}")

    # Accumulating float reductions lose precision proportional to the number of summed
    # terms; size the absolute tolerance accordingly (PCC still guards correctness).
    reduce_atol = get_reduce_sum_atol(
        formats.output_format, pool_type, mathop, input_dimensions, input_bounds
    )

    assert passed_test(
        golden_slice, res_slice, formats.output_format, custom_atol=reduce_atol
    )


# Scalar PROD (REDUCE_SCALAR) multiplies each tile's 1024 values onto its element [0][0].
PROD_FORMATS = [
    InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
    InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
]


def _run_scalar_prod(formats, dest_acc, src_A, input_dimensions):
    """Run the scalar PROD reduce over src_A and return the raw L1 result."""
    tile_cnt = input_dimensions[0] * input_dimensions[1] // ELEMENTS_PER_TILE

    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half,
        dest_acc,
        formats,
        input_dimensions,
        TILE_DIMENSIONS,
        BlocksCalculationAlgorithm.Standard,
    )

    src_B = torch.zeros_like(src_A)

    return _run_functional_sfpu_reduce(
        formats,
        dest_acc,
        MathOperation.ReduceScalar,
        ReducePool.Prod,
        input_dimensions,
        tile_cnt,
        src_A,
        src_B,
        num_blocks=num_blocks,
        num_tiles_in_block=num_tiles_in_block,
    )


@parametrize(
    formats=PROD_FORMATS,
    dest_acc=lambda formats: (
        [DestAccumulation.Yes]
        if formats.input_format.is_32_bit()
        else [DestAccumulation.No, DestAccumulation.Yes]
    ),
    stimulus=PROD_STIMULI,
    dimension_combinations=PROD_DIMENSIONS,
)
def test_sfpu_reduce_prod(formats, dest_acc, stimulus, dimension_combinations):
    input_dimensions = dimension_combinations
    tile_cnt = input_dimensions[0] * input_dimensions[1] // ELEMENTS_PER_TILE

    src_A = generate_prod_stimuli(stimulus, tile_cnt).to(
        format_dict[formats.input_format]
    )
    res_from_L1 = _run_scalar_prod(formats, dest_acc, src_A, input_dimensions)
    check_prod_result(res_from_L1, src_A, tile_cnt, stimulus, formats, dest_acc)


@parametrize(formats=PROD_FORMATS, special=PROD_SPECIAL_CLASSES)
def test_sfpu_reduce_prod_specials(formats, special):
    """IEEE specials through the scalar PROD multiply chain, in the two cells specials_safe() accepts."""
    dest_acc = (
        DestAccumulation.Yes
        if formats.input_format.is_32_bit()
        else DestAccumulation.No
    )
    assert specials_safe(formats.input_format, formats.output_format, dest_acc)

    tile, expected = generate_prod_special_tile(special)
    src_A = tile.to(format_dict[formats.input_format])
    res_from_L1 = _run_scalar_prod(formats, dest_acc, src_A, [TILE_DIM, TILE_DIM])
    result = prod_tile_results(res_from_L1, 1, formats.output_format)[0].item()

    if not math.isnan(expected):
        # == also accepts -0.0 for a zero product: SFPMAD's zero sign differs per arch.
        assert (
            result == expected
        ), f"PROD '{special}': device={result}, expected={expected}"
    elif nan_survives_to_l1(formats.input_format, formats.output_format, dest_acc):
        assert math.isnan(result), f"PROD '{special}': device={result}, expected NaN"
    else:
        assert math.isnan(result) or math.isinf(
            result
        ), f"PROD '{special}': device={result}, expected NaN or an infinity"


def _run_integer_reduce(
    mathop,
    pool_type,
    injected_value=None,
    base_range=(-1000, 1000),
    input_format=DataFormat.Int32,
    tile=None,
):
    """Reduce integer data on device and return (golden_slice, device_slice).

    By default the data is one random Int32 tile in ``base_range`` with ``injected_value`` at a few
    scattered positions, checked against the golden model. With ``tile`` (a [rows, cols] tensor of whole
    tiles) that block is reduced as given in ``input_format`` and the golden slice is None.
    """
    formats = InputOutputFormat(input_format, input_format)
    dest_acc = DestAccumulation.Yes  # 32-bit formats require dest accumulation
    input_dimensions = [TILE_DIM, TILE_DIM] if tile is None else list(tile.shape)
    torch_format = format_dict[formats.input_format]

    tile_cnt = input_dimensions[0] * input_dimensions[1] // ELEMENTS_PER_TILE

    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half,
        dest_acc,
        formats,
        input_dimensions,
        TILE_DIMENSIONS,
        BlocksCalculationAlgorithm.Standard,
    )

    stimuli_size = (tile_cnt * ELEMENTS_PER_TILE,)
    torch.manual_seed(0)
    src_A = torch.randint(
        low=base_range[0], high=base_range[1], size=stimuli_size, dtype=torch_format
    )

    # Inject the extreme value at a handful of scattered positions (6 of the 32x32 grid). These land
    # in 6 distinct columns and 6 distinct rows, so 6 of the 32 reduced columns (for column reduce) /
    # rows (for row reduce) actually see the extreme value; the remaining lanes just reduce the random
    # data. Positions taken on the 32x32 grid.
    if tile is None:
        grid = src_A.view(TILE_DIM, TILE_DIM)
        inject_positions = [(0, 0), (5, 7), (13, 3), (20, 20), (31, 31), (7, 15)]
        for r, c in inject_positions:
            grid[r, c] = injected_value
        src_A = grid.flatten()
    else:
        src_A = tile.flatten().to(torch_format)

    dst_dim = (
        [32, tile_cnt * 32]
        if mathop == MathOperation.ReduceColumn
        else input_dimensions
    )

    src_A = tilize_block(src_A, dst_dim, stimuli_format=formats.input_format).flatten()
    src_A_untilized = untilize_block(src_A, formats.input_format, dst_dim)

    golden_tensor = (
        get_golden_generator(UnarySFPUGolden)(
            mathop,
            src_A_untilized,
            formats.output_format,
            dest_acc,
            formats.input_format,
            dst_dim,
            reduce_pool=pool_type,
        )
        if tile is None
        else None
    )

    src_B = torch.zeros_like(src_A)

    res_from_L1 = _run_functional_sfpu_reduce(
        formats,
        dest_acc,
        mathop,
        pool_type,
        input_dimensions,
        tile_cnt,
        src_A,
        src_B,
        num_blocks=num_blocks,
        num_tiles_in_block=num_tiles_in_block,
        # Int32 MAX/MIN operands sit in DEST as two's-complement.
        twos_complement=use_int32_twos_complement(formats, pool_type, mathop),
    )

    res_tensor = result_tensor(res_from_L1, formats.output_format)
    res_tensor = untilize_block(res_tensor, formats.output_format, dst_dim)

    if tile is not None:
        return None, (
            res_tensor[0] if mathop == MathOperation.ReduceColumn else res_tensor[:, 0]
        )
    if mathop == MathOperation.ReduceColumn:
        return golden_tensor[0], res_tensor[0]
    return golden_tensor[:, 0], res_tensor[:, 0]


# Int32 MAX/MIN maps operands through the swap-order map (int32_to_swap_order) before a plain SFPSWAP,
# so the full Int32 range orders correctly, including INT32_MIN.
#
@pytest.mark.parametrize(
    "mathop", [MathOperation.ReduceColumn, MathOperation.ReduceRow]
)
@pytest.mark.parametrize("pool_type", MAX_MIN_POOLS)
@pytest.mark.parametrize(
    "injected_value", [INT32_MIN, INT32_MAX], ids=["INT32_MIN", "INT32_MAX"]
)
@pytest.mark.parametrize(
    "base_range",
    [(-1000, 1000), (-1000, -1), (1, 1000)],
    ids=["mixed", "all_negative", "all_positive"],
)
def test_int32_reduce_extreme(mathop, pool_type, injected_value, base_range):
    """Repro/guard for tenstorrent/tt-metal#44750: INT32 SFPU reduce (min/max) must stay correct when
    the input contains INT32_MIN or INT32_MAX.

    The sign-magnitude SFPSWAP comparator cannot represent INT32_MIN (0x80000000 loads as sign-magnitude
    "negative zero", ranked as 0), so the earlier INT32_2S_COMP path dropped it. This injects the extreme
    values into an otherwise moderate Int32 tile and checks the device reduction against a torch golden.
    """

    golden_slice, res_slice = _run_integer_reduce(
        mathop, pool_type, injected_value, base_range=base_range
    )

    golden = golden_slice.to(torch.int64)
    res = res_slice.to(torch.int64)

    mismatch = golden != res
    num_mismatch = int(mismatch.sum().item())

    if num_mismatch:
        idxs = torch.nonzero(mismatch).flatten().tolist()
        lines = [
            f"  idx={i}: golden={int(golden[i])} device={int(res[i])}"
            for i in idxs[:12]
        ]
        detail = "\n".join(lines)
        logger.info(
            "\n{} {} injected={}: {} mismatched lanes\n{}",
            pool_type,
            mathop,
            int(injected_value),
            num_mismatch,
            detail,
        )

    assert num_mismatch == 0, (
        f"{num_mismatch} mismatched reduction lanes for {pool_type} {mathop} "
        f"injected={int(injected_value)} (see stdout)"
    )


@dataclass(frozen=True)
class IntegerReduceBlock:
    """Input block of the Int32 / UInt32 MAX/MIN tests, sized in tiles."""

    mathop: MathOperation
    tile_rows: int
    tile_cols: int

    @property
    def shape(self) -> tuple[int, int]:
        return (self.tile_rows * TILE_DIM, self.tile_cols * TILE_DIM)

    @property
    def reduced_dim(self) -> int:
        return 0 if self.mathop == MathOperation.ReduceColumn else 1

    def __str__(self) -> str:
        direction = "col" if self.mathop == MathOperation.ReduceColumn else "row"
        return f"{direction}-{self.tile_rows}x{self.tile_cols}"


# The multi-tile row blocks also check that partial results are combined across tiles.
INTEGER_MAX_MIN_BLOCKS = [
    IntegerReduceBlock(MathOperation.ReduceColumn, tile_rows=1, tile_cols=1),
    IntegerReduceBlock(MathOperation.ReduceRow, tile_rows=1, tile_cols=1),
    IntegerReduceBlock(MathOperation.ReduceRow, tile_rows=1, tile_cols=2),
    IntegerReduceBlock(MathOperation.ReduceRow, tile_rows=2, tile_cols=2),
]


def _check_max_min(
    block: IntegerReduceBlock,
    pool_type: ReducePool,
    values: torch.Tensor,
    input_format: DataFormat,
):
    """Reduce ``values`` on device and compare every result with torch's max / min."""

    if pool_type == ReducePool.Max:
        expected = values.amax(dim=block.reduced_dim)
    else:
        expected = values.amin(dim=block.reduced_dim)

    _, result = _run_integer_reduce(
        block.mathop, pool_type, input_format=input_format, tile=values
    )
    result = result.to(torch.int64)
    if input_format == DataFormat.UInt32:
        result &= UINT32_MAX

    wrong = (result != expected).nonzero().flatten().tolist()
    assert not wrong, (
        f"{len(wrong)} wrong results, first at index {wrong[0]}: "
        f"expected {int(expected[wrong[0]])}, got {int(result[wrong[0]])}"
    )


@dataclass(frozen=True)
class SignBoundaryRow:
    """A row filled with ``fill``, except for one copy of each of ``others``."""

    fill: int
    others: tuple[int, ...]


# Rows whose MAX and MIN are decided by -1 vs 0, -2 vs -1 or INT32_MIN. Every Int32 MAX/MIN reduce, rows and
# columns on both arches, remaps negative values so that SFPSWAP orders them correctly (see
# int32_to_swap_order); that turns -1 into -0, which only works if -0 is ranked just below 0. Random data
# almost never tests it.
SIGN_BOUNDARY_ROWS = [
    SignBoundaryRow(fill=-1, others=(0,)),  # max 0, min -1
    SignBoundaryRow(fill=0, others=(-1,)),  # max 0, min -1
    SignBoundaryRow(fill=-1, others=(0, 1)),  # max 1, min -1
    SignBoundaryRow(fill=-2, others=(-1,)),  # max -1, min -2
    SignBoundaryRow(fill=-1, others=(-2,)),  # max -1, min -2
    SignBoundaryRow(fill=0, others=(-1, INT32_MIN)),  # max 0, min INT32_MIN
]


def _sign_boundary_block(block: IntegerReduceBlock) -> torch.Tensor:
    # A column reduce gets the same lines running down its columns, so every column is decided the same way.
    if block.mathop == MathOperation.ReduceColumn:
        return _sign_boundary_block(
            IntegerReduceBlock(
                MathOperation.ReduceRow, block.tile_cols, block.tile_rows
            )
        ).T.contiguous()

    rows, cols = block.shape
    values = torch.empty(rows, cols, dtype=torch.int64)
    for row in range(rows):
        # The row reduce works on each 16-row half of a tile as four groups of 4 rows. Skipping one
        # extra pattern every 4 rows gives the four groups different results, so a result written
        # to another group's rows makes the test fail.
        pattern = SIGN_BOUNDARY_ROWS[(row + row // 4) % len(SIGN_BOUNDARY_ROWS)]
        values[row, :] = pattern.fill
        for i, value in enumerate(pattern.others):
            # Put the odd values in a different column on every row.
            values[row, (7 * row + 3 + 11 * i) % cols] = value
    return values


@pytest.mark.parametrize("block", INTEGER_MAX_MIN_BLOCKS, ids=str)
@pytest.mark.parametrize("pool_type", MAX_MIN_POOLS)
def test_int32_reduce_max_min_sign_boundary(block, pool_type):
    _check_max_min(block, pool_type, _sign_boundary_block(block), DataFormat.Int32)


@pytest.mark.parametrize("block", INTEGER_MAX_MIN_BLOCKS, ids=str)
@pytest.mark.parametrize("pool_type", MAX_MIN_POOLS)
def test_uint32_reduce_max_min_bit31(block, pool_type):
    """UInt32 MAX/MIN must rank values with bit 31 set above all others, although SFPSWAP
    compares them as negative numbers."""
    torch.manual_seed(0)
    rows, cols = block.shape
    # Values just below and just above 2^31, with every third row small instead.
    values = torch.randint(
        UINT32_BIT31 - 16, UINT32_BIT31 + 16, (rows, cols), dtype=torch.int64
    )
    values[::3] = torch.randint(0, 1000, values[::3].shape, dtype=torch.int64)
    values[0, 1] = 3
    values[5, 8] = INT32_MAX
    values[10, 15] = UINT32_BIT31 + 5
    values[3, 5] = UINT32_MAX

    # Lines where only 0 vs 2^31 decides the result. Row and column 25 are all 2^31 except one 0,
    # which MIN must find; row and column 26 are all 0 except one 2^31, which MAX must find.
    values[25, :] = UINT32_BIT31
    values[25, 10] = 0
    values[26, :] = 0
    values[26, 12] = UINT32_BIT31
    values[:, 25] = UINT32_BIT31
    values[7, 25] = 0
    values[:, 26] = 0
    values[9, 26] = UINT32_BIT31

    # Rows where 2^31 - 1 vs 2^31, the closest pair on either side of bit 31, decides the result.
    values[27, :] = INT32_MAX
    values[27, 14] = UINT32_BIT31
    values[28, :] = UINT32_BIT31
    values[28, 16] = INT32_MAX

    _check_max_min(block, pool_type, values, DataFormat.UInt32)


# =============================================================================
# Cat B — IEEE specials in a reduction
#
# ReduceColumn and ReduceRow each carry a plain uniform(-1, 1) domain with no singularity and no
# knee, so edge_spec() returns None and no edge sweep can reach them. What they have instead is
# cat B, and it behaves unlike cat B anywhere else here: a reduction *propagates* its special to
# the single output element, so one poisoned lane is the whole answer rather than one probe among
# 4096.
#
# ReduceScalar is not part of this specials sweep: the scalar path is PROD-only, and
# test_sfpu_reduce_prod_specials covers its specials through the same source.
#
# The classes below are therefore about the interaction between a special and the fold, which no
# element-wise sweep can express:
#
#   pos_inf / neg_inf     one absorbing element against 31 finite lanes. Absorbs for Max/Sum,
#                         and is *transparent* for Min -- the asymmetry is the point.
#   both_inf              +inf and -inf in the same column. Sum must be NaN (inf + -inf); Max and
#                         Min must still answer finitely-derived +inf / -inf.
#   nan                   the total-order case. Under SFPSWAP's order a +NaN is the maximum, so
#                         Min over a column containing one must return the *finite* minimum --
#                         where torch.min propagates the NaN. This is the class that caught the
#                         golden modelling IEEE instead of the kernel. On Quasar the NaN is the
#                         fold's first operand, so Min returns it there.
#   nan_not_first         the same +NaN at reduced position 5 instead of 0. On Wormhole and
#                         Blackhole the order makes the position irrelevant; on Quasar the NaN
#                         is dropped once it is not the fold's first operand (see
#                         UnarySFPUGolden._quasar_reduce_extremum), which position 0 cannot show.
#                         With a uniform 1.0 fill, dropping the NaN and skipping it give the same
#                         answer, so the two classes below are the ones that pin the fold order.
#   nan_subtree           NaN at position 5 and 2.0 at position 9. On Quasar, the column fold
#                         folds row 9 into row 5 while the NaN is DST, so the 2.0 is lost with it
#                         and column Max is 1.0. The row fold meets the NaN first as SRC (column
#                         4 . column 5) and drops it, so row Max is 2.0. A golden that only skips
#                         NaN gives 2.0 for both.
#   nan_shadows_max       [1, 1, NaN, 2]: the case measured on ZeBu, where Max is 1.0 for both
#                         column and row on Quasar. The 2.0 is folded into the NaN and lost.
#   all_inf               every lane +inf: the degenerate fold, where the pool identity is the
#                         only other operand involved.
#   signed_zero           every lane -0.0. Read this one narrowly: it asserts that the fold
#                         returns *a* zero -- ruling out a NaN, an infinity or a nonzero -- and
#                         nothing about which zero. passed_test() judges by torch.isclose plus
#                         PCC, under which -0.0 == +0.0, so the sign cannot make this variant
#                         fail.
#
#                         The sign is the interesting part and is deliberately NOT asserted yet.
#                         Doing so needs a bitwise check plus a per-pool, per-arch expectation
#                         that has not been measured: Sum and Average build their result through
#                         SFPMAD, which flushes a negative-zero result to +0 on Wormhole and is
#                         documented to preserve it on Blackhole, while Max and Min *select* an
#                         operand through SFPSWAP and so would not flush at all. That is 2 arches
#                         x 2 pool behaviours, and asserting it from the SFPMAD note alone would
#                         record a guess about six of the eight cells.
#
# Cat C is already covered for this family by test_int32_reduce_extreme above and is deliberately
# not repeated here.
# =============================================================================

_INF = float("inf")
_NAN = float("nan")

# The pools whose NaN is emitted by SFPMAD rather than selected from a lane. Read from the golden
# so the test and the model cannot disagree about which those are.
_SFPMAD_REDUCE_POOLS = UnarySFPUGolden._SFPMAD_REDUCE_POOLS

# (class name, per-column injection) -- each entry fills column/row 0..k of an otherwise-1.0 tile.
_REDUCE_SPECIAL_CLASSES = {
    "pos_inf": [_INF],
    "neg_inf": [-_INF],
    "both_inf": [_INF, -_INF],
    "nan": [_NAN],
    "nan_not_first": [1.0] * 5 + [_NAN],  # positions 0-4 keep the 1.0 fill
    "nan_subtree": [1.0] * 5 + [_NAN] + [1.0] * 3 + [2.0],
    "nan_shadows_max": [1.0, 1.0, _NAN, 2.0],
    "all_inf": None,  # whole tile, handled below
    "signed_zero": None,  # whole tile, handled below
}


def _build_reduce_specials_tile(edge_class, torch_format, mathop):
    """A 32x32 tile carrying *edge_class*'s specials, with the rest held at 1.0.

    Every special goes into reduced lane 0 and no other lane, so a failure names the class it was
    filed under. A scattered injection would poison every lane and the variant could then only
    report "something in this tensor diverges".

    Which cells that is depends on the direction, hence *mathop*. ReduceColumn folds down each
    column, so lane 0 is column 0 and a multi-value class stacks down it; ReduceRow folds across
    each row, so lane 0 is row 0 and the same class lays out along it. Writing both -- `tile[0, i]`
    and `tile[i, 0]` -- is what put a lone -inf in lane 1 for `both_inf`, duplicating the `neg_inf`
    stimulus inside it under either direction.
    """
    tile = torch.full((TILE_DIM, TILE_DIM), 1.0, dtype=torch_format)
    if edge_class == "all_inf":
        tile.fill_(_INF)
        return tile
    if edge_class == "signed_zero":
        tile.fill_(-0.0)
        return tile
    for index, value in enumerate(_REDUCE_SPECIAL_CLASSES[edge_class]):
        if mathop == MathOperation.ReduceColumn:
            tile[index, 0] = value
        else:
            tile[0, index] = value
    return tile


def _run_float_reduce_specials(mathop, pool_type, edge_class, formats, dest_acc):
    """Drive one specials class through the float reduce and return (golden, device) slices.

    A near-copy of _run_integer_reduce's body rather than a shared helper: that one assumes an integer format,
    the two's-complement pack path and an integer stimulus, and threading a format axis plus a
    float builder through it would need a flag per difference. If a third caller appears, factor.
    """
    input_dimensions = [TILE_DIM, TILE_DIM]
    torch_format = format_dict[formats.input_format]
    tile_cnt = input_dimensions[0] * input_dimensions[1] // ELEMENTS_PER_TILE

    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half,
        dest_acc,
        formats,
        input_dimensions,
        TILE_DIMENSIONS,
        BlocksCalculationAlgorithm.Standard,
    )

    src_A = _build_reduce_specials_tile(edge_class, torch_format, mathop).flatten()

    dst_dim = (
        [32, tile_cnt * 32]
        if mathop == MathOperation.ReduceColumn
        else input_dimensions
    )

    src_A = tilize_block(src_A, dst_dim, stimuli_format=formats.input_format).flatten()
    src_A_untilized = untilize_block(src_A, formats.input_format, dst_dim)

    golden_tensor = get_golden_generator(UnarySFPUGolden)(
        mathop,
        src_A_untilized,
        formats.output_format,
        dest_acc,
        formats.input_format,
        dst_dim,
        reduce_pool=pool_type,
    )

    src_B = torch.zeros_like(src_A)

    res_from_L1 = _run_functional_sfpu_reduce(
        formats,
        dest_acc,
        mathop,
        pool_type,
        input_dimensions,
        tile_cnt,
        src_A,
        src_B,
        num_blocks=num_blocks,
        num_tiles_in_block=num_tiles_in_block,
    )

    res_tensor = result_tensor(res_from_L1, formats.output_format)
    res_tensor = untilize_block(res_tensor, formats.output_format, dst_dim)

    # Does the fold itself produce a NaN, before the pack path substitutes an infinity for it?
    # Asked of the golden on a pipeline that preserves one (Float32 into a 32-bit Dest) rather
    # than restating the pool's semantics here.
    nan_probe = get_golden_generator(UnarySFPUGolden)(
        mathop,
        src_A_untilized.to(torch.float32),
        DataFormat.Float32,
        DestAccumulation.Yes,
        DataFormat.Float32,
        dst_dim,
        reduce_pool=pool_type,
    )
    nan_probe = torch.as_tensor(nan_probe)

    if mathop == MathOperation.ReduceColumn:
        return golden_tensor[0], res_tensor[0], nan_probe[0]
    return golden_tensor[:, 0], res_tensor[:, 0], nan_probe[:, 0]


@pytest.mark.nightly
@pytest.mark.parametrize(
    "mathop", [MathOperation.ReduceColumn, MathOperation.ReduceRow]
)
@pytest.mark.parametrize(
    "pool_type",
    [ReducePool.Max, ReducePool.Min, ReducePool.Sum, ReducePool.Average],
)
@pytest.mark.parametrize("edge_class", sorted(_REDUCE_SPECIAL_CLASSES))
@pytest.mark.parametrize(
    "formats",
    [
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    ],
    ids=["Float32->Float32", "Float16_b->Float16_b"],
)
def test_float_reduce_specials(mathop, pool_type, edge_class, formats):
    """Cat B for the reduce family: a special reaches the output through the fold.

    dest_acc follows the format rather than being a separate axis: a 32-bit input requires a
    32-bit Dest (the suite skips the other combination everywhere), and Float16_b at dest_acc=Yes
    is one of the two cells specials_safe() rejects -- a 16-bit input into an fp32 Dest loses -inf
    and NaN on the way in, so the probe would never arrive. That leaves exactly one dest_acc per
    format, and both are cells the measured matrix accepts.
    """

    dest_acc = dest_acc_for(formats.input_format)

    # The pipeline gate, same as every other cat-B consumer in this repo. Asserted rather than
    # assumed: if the measured matrix ever stops accepting one of these two cells, this test must
    # stop driving it rather than silently probe a pipeline that flattens the datum.
    assert specials_safe(formats.input_format, formats.output_format, dest_acc), (
        f"{formats.input_format.name}->{formats.output_format.name} at dest_acc={dest_acc} no "
        "longer carries specials; re-pick this test's format axis from specials_safe()"
    )

    golden_slice, res_slice, fold_is_nan = _run_float_reduce_specials(
        mathop, pool_type, edge_class, formats, dest_acc
    )

    # Where the fold produces a NaN and this pipeline cannot carry one to L1, the packer
    # substitutes an infinity whose sign is the NaN's -- and on Wormhole `SFPMAD.md` leaves the sign
    # of a NaN it emits unspecified ("might or might not be set"), so neither +inf nor -inf is *the*
    # answer. Assert the magnitude on those lanes and keep the full assertion on Blackhole, which
    # specifies the canonical 0x7fc00000.
    #
    # Scoped per lane by `fold_is_nan`, not per variant: the `both_inf` class has one NaN lane and
    # 31 lanes whose +/-inf sign is perfectly well specified, and excusing the sign across the whole
    # slice would stop checking those. `golden_slice` itself cannot be used for this -- by the time
    # it is returned the substitution has already happened and there is no NaN left to see.
    #
    # Sum and Average only. They accumulate, so a NaN they produce comes out of SFPMAD and its sign
    # is the ISA's to choose. Max and Min are a bare SFPSWAP(VEC_MIN_MAX) that *selects* a lane, so
    # a NaN they return is the datum they picked -- Max over the `nan` class returns the input
    # +NaN, whose sign is real -- and relaxing it here would accept a -inf and hide a broken
    # selection or a broken order. UnarySFPUGolden._SFPMAD_REDUCE_POOLS is the same split on the
    # golden side. Measured: 4 of 96 variants, Average over both_inf and over nan, on Float16_b.
    if pool_type in _SFPMAD_REDUCE_POOLS and generated_nan_sign_is_asserted(
        formats.input_format,
        formats.output_format,
        dest_acc,
        on_wormhole=get_chip_architecture() == ChipArchitecture.WORMHOLE,
    ):
        unspecified = (
            torch.isnan(fold_is_nan.to(torch.float32))
            & ~torch.isfinite(golden_slice)
            & ~torch.isfinite(res_slice)
        )
        golden_slice = torch.where(unspecified, golden_slice.abs(), golden_slice)
        res_slice = torch.where(unspecified, res_slice.abs(), res_slice)

    assert passed_test(
        golden_slice, res_slice, formats.output_format
    ), f"{pool_type} {mathop} on the '{edge_class}' class disagreed with the golden"


# =============================================================================
# Cat C -- unsigned column average across bit 31
#
# Repro/guard for tenstorrent/tt-metal#57509 items 2 (Blackhole) and 4 (Wormhole B0). The column
# AVG divisor is a fixed 32 and the kernel implements it as a right shift, so the only thing that
# separates a correct unsigned average from a signed one is which shift sequence runs. The sweep
# above cannot see the difference: get_format_input_bounds() caps unsigned stimuli at 1000, so a
# column sums to at most 32 * 1000 == 32000, far below bit 31.
#
# UInt32 maps to InstrModLoadStore::INT32 (llk_defs.h GetSfpLoadStoreInstrMod), the same mode as
# signed Int32. perform_int_average() used to dispatch on that mode and sent UInt32 down a signed
# path: SFPABS (a two's-complement magnitude in integer mode), a logical shift, and a negate when
# bit 31 was set. Every column sum >= 2^31 therefore came back negated, identically on both
# arches: 0x80000000 -> 0xFC000000 instead of 0x04000000, and 0xBEBC2000 -> 0xFDF5E100
# (4260749568) instead of 100000000.
#
# UInt16 is not driven here on purpose. With a 32-bit Dest it reaches the same branch, but its
# 32-element column sum tops out at 32 * 65535 == 2097120, so no UInt16 stimulus can set bit 31.
# =============================================================================

# Per-column average at which the 32-element column sum first sets bit 31.
BIT31_COLUMN_AVERAGE = 2**31 // TILE_DIM  # 67108864
# Largest per-column average whose 32-element column sum still fits in 32 bits.
UINT32_MAX_COLUMN_AVERAGE = (2**32 - 1) // TILE_DIM  # 134217727


def _seeded_column_averages(low: int, high: int) -> list[int]:
    """32 per-column averages drawn from [low, high) with a fixed, arch-independent seed."""
    generator = torch.Generator().manual_seed(57509)
    return torch.randint(low, high, (TILE_DIM,), generator=generator).tolist()


# Each band is a list of 32 per-column averages, one per reduced lane. The tile is built so that
# column c sums to exactly ``32 * v[c] + c``: the quotient is v[c] and the remainder c is what the
# truncating divide-by-32 must drop.
_UINT32_AVERAGE_BANDS = {
    # Every column sum stays below 2^31, the half of the range that already worked. Guards against
    # a fix that trades one half of the range for the other.
    "below_bit31": [BIT31_COLUMN_AVERAGE - TILE_DIM + c for c in range(TILE_DIM)],
    # Every column sum is in [2^31, 2^31 + 31]; lane 0 sums to exactly 0x80000000.
    "at_bit31": [BIT31_COLUMN_AVERAGE] * TILE_DIM,
    # Lanes 0-15 sum below 2^31 and lanes 16-31 at or above it, in the same tile, so the boundary
    # itself is asserted: a shift that reads bit 31 as a sign diverges on exactly the upper half.
    "straddle_bit31": [BIT31_COLUMN_AVERAGE - 16 + c for c in range(TILE_DIM)],
    # The value named in the issue: 32 * 100000000 == 3200000000 == 0xBEBC2000.
    "issue_value": [100_000_000] * TILE_DIM,
    # Column sums just under 2^32, the top of the representable range (lane 0 is 0xFFFFFFE0).
    "near_uint32_max": [UINT32_MAX_COLUMN_AVERAGE - c for c in range(TILE_DIM)],
    # Arbitrary bit patterns with every column sum in [2^31, 2^32).
    "random_above_bit31": _seeded_column_averages(
        BIT31_COLUMN_AVERAGE, UINT32_MAX_COLUMN_AVERAGE
    ),
    # Arbitrary bit patterns on both sides of 2^31.
    "random_full_range": _seeded_column_averages(0, UINT32_MAX_COLUMN_AVERAGE),
}


def _run_integer_column_average(grid: torch.Tensor, data_format: DataFormat):
    """Single-tile integer column AVG on device; returns row 0 of the result (the averages) as int64.

    The Int32 stimulus encoding follows use_int32_twos_complement; the unsigned formats have no sign
    encoding to pick.
    """
    formats = InputOutputFormat(data_format, data_format)
    dest_acc = DestAccumulation.Yes  # 32-bit formats require dest accumulation
    mathop = MathOperation.ReduceColumn
    pool_type = ReducePool.Average
    input_dimensions = [TILE_DIM, TILE_DIM]
    tile_cnt = input_dimensions[0] * input_dimensions[1] // ELEMENTS_PER_TILE

    num_blocks, num_tiles_in_block = get_num_blocks_and_num_tiles_in_block(
        DestSync.Half,
        dest_acc,
        formats,
        input_dimensions,
        TILE_DIMENSIONS,
        BlocksCalculationAlgorithm.Standard,
    )

    src_A = tilize_block(
        grid.flatten(), input_dimensions, stimuli_format=formats.input_format
    ).flatten()
    src_B = torch.zeros_like(src_A)

    res_from_L1 = _run_functional_sfpu_reduce(
        formats,
        dest_acc,
        mathop,
        pool_type,
        input_dimensions,
        tile_cnt,
        src_A,
        src_B,
        num_blocks=num_blocks,
        num_tiles_in_block=num_tiles_in_block,
        twos_complement=use_int32_twos_complement(formats, pool_type, mathop),
    )

    res_tensor = result_tensor(res_from_L1, formats.output_format)
    res_tensor = untilize_block(res_tensor, formats.output_format, input_dimensions)
    return res_tensor[0].to(torch.int64)


def _run_uint32_column_average(column_averages: list[int]):
    """Single-tile UInt32 column AVG on device; returns (column_sums, golden, device) as int64.

    Builds a 32x32 tile whose column c holds ``column_averages[c]`` in every row, then adds c to
    row 0 so the column sums to ``32 * column_averages[c] + c``. The kernel divides by 32 with a
    logical right shift, so the exact expected result is ``column_averages[c]`` for every lane and
    the comparison can be exact, with no tolerance to hide a wrong high bit behind.
    """
    averages = torch.tensor(column_averages, dtype=torch.int64)
    grid = averages.repeat(TILE_DIM, 1).clone()
    grid[0, :] += torch.arange(TILE_DIM, dtype=torch.int64)

    column_sums = grid.sum(dim=0)
    assert int(column_sums.max()) <= 0xFFFFFFFF, (
        f"stimuli overflow a UInt32 column sum (max {int(column_sums.max())}); "
        "the device would wrap and the golden would not"
    )
    # Unsigned divide-by-32 of the exact column sum, i.e. a logical right shift by 5.
    golden = column_sums >> 5
    assert torch.equal(golden, averages), "band construction lost the intended quotient"

    return column_sums, golden, _run_integer_column_average(grid, DataFormat.UInt32)


@pytest.mark.parametrize(
    "band", list(_UINT32_AVERAGE_BANDS), ids=list(_UINT32_AVERAGE_BANDS)
)
def test_uint32_reduce_column_average_bit31(band):
    """UInt32 column AVG must stay an unsigned divide once the column sum reaches bit 31.

    See the block comment above for the mechanism. Compared exactly: every lane's expected
    average is an integer the shift produces without rounding.
    """

    column_sums, golden, res = _run_uint32_column_average(_UINT32_AVERAGE_BANDS[band])

    mismatch = golden != res
    num_mismatch = int(mismatch.sum().item())

    if num_mismatch:
        idxs = torch.nonzero(mismatch).flatten().tolist()
        detail = "\n".join(
            f"  col={i}: sum=0x{int(column_sums[i]):08X} "
            f"golden=0x{int(golden[i]):08X} device=0x{int(res[i]):08X}"
            for i in idxs[:12]
        )
        logger.info(
            "\nUInt32 column Average band '{}': {} mismatched lanes\n{}",
            band,
            num_mismatch,
            detail,
        )

    assert num_mismatch == 0, (
        f"{num_mismatch}/{TILE_DIM} mismatched UInt32 column-average lanes for band "
        f"'{band}' (see stdout)"
    )


# =============================================================================
# Signed Int32 column AVG, compared exactly. The divide-by-32 rounds toward zero: the magnitude is
# shifted and the sign restored. The sweep above keeps every column sum within +-32000, so it never
# reaches the ends of the range or pins the rounding direction on every remainder; these bands do.
# Sums are two's-complement in DEST, so a column can sum to exactly INT32_MIN.
# =============================================================================

_INT32_COLUMN_SUM_BANDS = {
    # -1 .. -32: every remainder of a small negative sum; only -32 has a non-zero quotient.
    "small_negative": [-(c + 1) for c in range(TILE_DIM)],
    # -16 .. 15: both signs and zero in one tile.
    "zero_crossing": [c - TILE_DIM // 2 for c in range(TILE_DIM)],
    # Exact negative multiples of 32, then the same with the largest remainder.
    "negative_multiples": [-TILE_DIM * (c + 1) - (c % 2) * 31 for c in range(TILE_DIM)],
    # Lane 0 sums to exactly INT32_MIN, whose two's-complement magnitude is itself.
    "int32_min": [INT32_MIN + c for c in range(TILE_DIM)],
    "int32_max": [INT32_MAX - c for c in range(TILE_DIM)],
    "random_full_range": torch.randint(
        INT32_MIN,
        INT32_MAX + 1,
        (TILE_DIM,),
        generator=torch.Generator().manual_seed(57660),
        dtype=torch.int64,
    ).tolist(),
}


@pytest.mark.parametrize(
    "band", list(_INT32_COLUMN_SUM_BANDS), ids=list(_INT32_COLUMN_SUM_BANDS)
)
def test_int32_reduce_column_average_exact(band):
    """Int32 column AVG must equal the column sum divided by 32, rounded toward zero, on every lane."""

    column_sums = torch.tensor(_INT32_COLUMN_SUM_BANDS[band], dtype=torch.int64)
    # Every row holds floor(sum / 32) and row 0 also carries the remainder in [0, 31], so the column
    # sums to exactly the target and every element fits in Int32 in either encoding.
    base = torch.div(column_sums, TILE_DIM, rounding_mode="floor")
    grid = base.repeat(TILE_DIM, 1).clone()
    grid[0, :] += column_sums - TILE_DIM * base
    assert torch.equal(
        grid.sum(dim=0), column_sums
    ), "band construction lost the column sum"
    assert (
        int(grid.abs().max()) <= INT32_MAX
    ), "an element is not representable in Int32"
    golden = torch.div(column_sums, TILE_DIM, rounding_mode="trunc")

    res = _run_integer_column_average(grid, DataFormat.Int32)

    mismatch = golden != res
    num_mismatch = int(mismatch.sum().item())

    if num_mismatch:
        idxs = torch.nonzero(mismatch).flatten().tolist()
        detail = "\n".join(
            f"  col={i}: sum={int(column_sums[i])} golden={int(golden[i])} device={int(res[i])}"
            for i in idxs[:12]
        )
        logger.info(
            "\nInt32 column Average band '{}': {} mismatched lanes\n{}",
            band,
            num_mismatch,
            detail,
        )

    assert num_mismatch == 0, (
        f"{num_mismatch}/{TILE_DIM} mismatched Int32 column-average lanes for band "
        f"'{band}' (see stdout)"
    )
