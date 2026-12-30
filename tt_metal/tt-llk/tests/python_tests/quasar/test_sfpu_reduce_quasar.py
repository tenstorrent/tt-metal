# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch
from helpers.data_format_inference import dest_acc_for
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.golden_generator.heavyweight.data_transfer_blocks import Geometry
from helpers.golden_generator.heavyweight.data_transfer_blocks.data_transfer_blocks import (
    QuasarDataTransferBlocks,
)
from helpers.golden_generator.heavyweight.operations import (
    QUASAR,
    SfpuReduce,
    SfpuSpec,
    get_golden,
)
from helpers.golden_generators import ELEMENTS_PER_TILE, TILE_DIM
from helpers.llk_params import (
    DestAccumulation,
    MathOperation,
    PerfRunType,
    ReduceDimension,
    ReducePool,
    UnpackerEngine,
    format_dict,
)
from helpers.logger import logger
from helpers.param_config import (
    DEST_DEPTH_BLOCK_COUNTS,
    QuasarSfpuVariant,
    _resolve_quasar_direct_sfpu_variant,
    _resolve_quasar_fpu_sfpu_variant,
    parametrize,
    runtime,
)
from helpers.perf.core import create_test_or_perf_config
from helpers.reduce_prod import (
    PROD_DIMENSIONS,
    PROD_STIMULI,
    check_prod_result,
    generate_prod_stimuli,
)
from helpers.sfpu_domains import specials_safe
from helpers.stimuli_config import StimuliConfig
from helpers.test_config import skip_if_direct_golden_unsupported
from helpers.test_variant_parameters import (
    DEST_INDEX,
    DEST_SYNC,
    LOOP_FACTOR,
    MATH_OP,
    NUM_FACES,
    TEST_FACE_DIMS,
    TILE_COUNT,
    UNPACKER_ENGINE_SEL,
    generate_input_dim,
)
from helpers.tilize_untilize import tilize_block, untilize_block
from helpers.utils import passed_test, result_tensor

# Stimuli for the edge guards at the end of this file, shared with the WH/BH twins so both arches
# probe the same values.
from test_sfpu_reduce import (
    _INT32_COLUMN_SUM_BANDS,
    _REDUCE_SPECIAL_CLASSES,
    INTEGER_MAX_MIN_BLOCKS,
    MAX_MIN_POOLS,
    _build_reduce_specials_tile,
    _sign_boundary_block,
)

MAX_TILES_16_BIT = 8
MAX_TILES_32_BIT = 4

REDUCE_POOLS = [ReducePool.Sum, ReducePool.Average, ReducePool.Max, ReducePool.Min]

# Formats the kernel implements. Floats load with sfpmem::DEFAULT (Dest word format resolved at
# runtime); Int32 names sfpmem::INT32 outright.
#
# Input and output always match: the reduce accumulates in the SFPU's fp32 lanes and stores back
# through the same Dest word, so there is no widening step to model. WH/BH widen UInt16 to UInt32
# for Sum/Average, which is why their version of this axis depends on the pool; this one does not.
REDUCE_FORMATS = [
    InputOutputFormat(fmt, fmt)
    for fmt in (
        DataFormat.Float32,
        DataFormat.Float16_b,
        DataFormat.Int32,
    )
]

INT32_FORMATS = InputOutputFormat(DataFormat.Int32, DataFormat.Int32)

# Relative precision per float format: bf16 has 7 explicit mantissa bits, fp16 10, fp32 23.
_FLOAT_FORMAT_EPS = {
    DataFormat.Float16_b: 2.0**-8,
    DataFormat.Float16: 2.0**-11,
    DataFormat.Float32: 2.0**-24,
}

# The heavyweight golden's data-transfer blocks for Quasar: they model what each unpack does to a datum.
_QUASAR_BLOCKS = QuasarDataTransferBlocks()


_REDUCE_DIMENSIONS = {
    MathOperation.ReduceColumn: ReduceDimension.Column,
    MathOperation.ReduceRow: ReduceDimension.Row,
}


def _reduce_golden(mathop, pool_type, src_A, variant, input_dimensions, dst_dim):
    """The reduce of the tilized `src_A` as the heavyweight golden models the kernel, untilized
    to `dst_dim`. `variant` picks the route into Dest and its format."""
    formats = variant.formats
    block_ct_dim = (
        input_dimensions[1] // TILE_DIM if mathop == MathOperation.ReduceRow else 1
    )
    golden = get_golden(
        SfpuSpec(
            SfpuReduce(_REDUCE_DIMENSIONS[mathop], pool_type, block_ct_dim),
            unpack_to_dest=variant.unpack_to_dest,
        ),
        QUASAR,
    ).run(
        src_A,
        formats.input_format,
        formats.output_format,
        dest_acc=variant.dest_acc == DestAccumulation.Yes,
        dest_format=variant.sfpu_src,
        twos_complement=formats.input_format == DataFormat.Int32,
    )
    return untilize_block(golden, formats.output_format, dst_dim)


def get_max_tiles(formats: InputOutputFormat) -> int:
    """Tiles a half-sync Dest holds at this format's width - the row reduce's block ceiling."""
    return MAX_TILES_32_BIT if formats.input_format.is_32_bit() else MAX_TILES_16_BIT


def get_input_dimensions(formats: InputOutputFormat) -> list[list[int]]:
    """Every tile grid that fits Dest at this format's width, in elements."""
    max_tiles = get_max_tiles(formats)
    return [
        [m, n]
        for m in range(TILE_DIM, max_tiles * TILE_DIM + 1, TILE_DIM)
        for n in range(TILE_DIM, max_tiles * TILE_DIM + 1, TILE_DIM)
        if (m // TILE_DIM) * (n // TILE_DIM) <= max_tiles
    ]


# Pad sentinels for the sub-tile column reduce, and the extremes the Int32 guard injects. From
# torch.iinfo so the limits are named rather than hex literals.
INT32_MAX = torch.iinfo(torch.int32).max  # 0x7FFFFFFF
INT32_MIN = torch.iinfo(torch.int32).min  # -0x80000000
# MAX pad for Int32. INT32_MIN would work just as well: the Quasar comparator ranks it as the
# minimum, which test_int32_reduce_extreme measures. This value only tracks ttnn's get_pad_value.
INT32_PAD_MIN = INT32_MIN + 1  # -0x7FFFFFFF
# Float pads: finite, so PCC stays defined, and beyond every stimulus. 3e30 needs an 8-bit
# exponent, which fp16 does not have, so Float16 gets its own pair inside its 65504 ceiling.
FLOAT_PAD_MIN = -3.0e30
FLOAT_PAD_MAX = 3.0e30
FLOAT16_PAD_MIN = -6.0e4
FLOAT16_PAD_MAX = 6.0e4


def get_supported_reduce_axes(
    pool_type: ReducePool, formats: InputOutputFormat
) -> list[MathOperation]:
    """Reduce axes the kernel supports for this pool/format pair.

    Integer AVG is column-only. A column always divides by 32, so the kernel does it with a shift
    (truncating toward zero, matching Blackhole and the golden). A row divides by the runtime
    column count, which only the float reciprocal-multiply divides exactly.
    """
    if pool_type == ReducePool.Average and formats.input_format.is_integer():
        return [MathOperation.ReduceColumn]
    return [MathOperation.ReduceColumn, MathOperation.ReduceRow]


def get_format_input_bounds(formats: InputOutputFormat) -> list[tuple[int, int]]:
    """Stimuli ranges per format.

    The all-negative range is what matters for MAX/MIN. Floats are compared as fp32 (SFPSWAP
    imm12 bit 0), and both-negative pairs are the case where getting that wrong shows up, so this
    range is what confirms the hardware ordering.

    Float16 gets a tighter magnitude: the widest block folds 256 terms into one element, which at
    +/-1000 would overflow its 65504 ceiling. The other formats have headroom; Int32 SUM wraps
    modulo 2^32 on device, and 256 terms of +/-1000 stay far inside that.
    """
    limit = 100 if formats.input_format == DataFormat.Float16 else 1000
    return [(-limit, limit), (0, limit), (-limit, 0)]


def get_reduce_pad_value(pool_type: ReducePool, input_format: DataFormat):
    """Fill value for the padded rows of a sub-tile column reduce, mirroring ttnn's get_pad_value.

    The pad must never win, so that reducing the full 32 rows on device matches a reduce over only
    the real ones. A wrong value shows up as padding leaking into the answer, which the sweep
    checks against the real rows, as the golden reduces the pad too.

    Average is excluded from the sub-tile sweep, so only Max, Min and Sum need one.
    """
    if pool_type == ReducePool.Max:
        if input_format == DataFormat.Int32:
            return INT32_PAD_MIN
        if input_format == DataFormat.Float16:
            return FLOAT16_PAD_MIN
        return FLOAT_PAD_MIN
    if pool_type == ReducePool.Min:
        if input_format == DataFormat.Int32:
            return INT32_MAX
        if input_format == DataFormat.Float16:
            return FLOAT16_PAD_MAX
        return FLOAT_PAD_MAX
    return 0  # Sum: additive identity


def get_reduce_extents(
    mathop: MathOperation,
    pool_type: ReducePool,
    formats: InputOutputFormat,
    input_dimensions: list[int],
) -> list[int]:
    """How many rows of the column-reduce axis hold real data.

    32 is the full tile, which every variant runs. Anything less keeps only the first N rows and
    pads the rest with the reduction identity - the path ttnn takes for ``dim=0``/``dim=1``.

    Only swept where it means something:
      * ``ReduceColumn`` - only the column axis has a paddable 32-row extent.
      * a single tile ``[32, 32]`` - padding does not depend on the tile count, so other
        dimensions would only add redundant cases.
      * Sum/Max/Min - padding is exact for those. Average always divides by 32 (the kernel uses
        a hard-coded 1/32), which would not match a golden averaged over only the real rows.

    Int32 sweeps the small extents since its sentinel is the interesting one; the floats get a
    thin slice just to keep the path guarded.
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
    return [15, TILE_DIM]  # thin sanity slice for the float formats


def get_reduce_tolerance(
    output_format, pool_type, mathop, input_dimensions, input_bounds, reduced_extent
):
    """(atol, rtol) for the assert; None keeps the harness default for that bound.

    Max, Min and the integer formats pick an input value and store it unchanged, so they must
    match bit-exactly: both bounds are zero.

    Sum and Average accumulate rounding error like sqrt(N) * M * eps for N terms of magnitude M,
    so atol is sized to that bound with a 2x margin.
    """
    if pool_type not in (ReducePool.Sum, ReducePool.Average):
        return 0, 0

    eps = _FLOAT_FORMAT_EPS.get(output_format)
    if eps is None:  # integer formats reduce exactly
        return 0, 0

    max_term = max(abs(input_bounds[0]), abs(input_bounds[1]))
    # Terms folded per output element. A row spans the block's full width; a column spans only its
    # real rows, since padded ones add nothing and so round nothing either.
    num_terms = (
        input_dimensions[1] if mathop == MathOperation.ReduceRow else reduced_extent
    )

    atol = 2.0 * max_term * eps * (num_terms**0.5)
    if pool_type == ReducePool.Average:
        atol /= num_terms

    return max(0.05, atol), None


def get_reduce_variant(
    formats: InputOutputFormat, dest_acc: DestAccumulation
) -> QuasarSfpuVariant:
    """The route into Dest, picked as the host test (test_sfpu_reduce.cpp) picks it.

    The host sets UnpackToDestEn for Int32 only. Floats go through SrcA and the FPU datacopy, which
    narrows Float32 to Tf32 on the way; Int32 unpacks straight to Dest.
    """
    if formats.input_format.is_integer():
        variant = _resolve_quasar_direct_sfpu_variant(
            formats, dest_acc, DataFormat.Int32
        )
    else:
        dest_format = (
            DataFormat.Float32
            if dest_acc == DestAccumulation.Yes
            else formats.input_format
        )
        variant = _resolve_quasar_fpu_sfpu_variant(formats, dest_acc, dest_format)
    assert (
        variant is not None
    ), f"{formats.input_format.name} at dest_acc={dest_acc.name} has no legal route into Dest"
    return variant


def srca_operand(src: torch.Tensor, variant: QuasarSfpuVariant) -> torch.Tensor:
    """What the SFPU sees: a Float32 operand keeps 10 mantissa bits in a Src register (Tf32).

    The narrowing is the heavyweight golden's L1 -> SrcA transfer. The other operands pass through:
    Float16_b has fewer mantissa bits than a Src register, so nothing to narrow, and the golden
    returns it as float32: casting its +NaN (0x7FC0) back to bfloat16 gives 0xFFFF. Int32 unpacks
    to Dest, never into a Src register, and the golden's packer clips INT32_MIN (pack_int32).
    """
    if variant.unpack_to_dest or variant.formats.input_format != DataFormat.Float32:
        return src
    l1_image = _QUASAR_BLOCKS.pack_to_l1(src.flatten(), DataFormat.Float32)
    return _QUASAR_BLOCKS.l1_to_srcA(
        l1_image,
        DataFormat.Float32,
        geometry=Geometry(dest_acc=variant.dest_acc == DestAccumulation.Yes),
    ).reshape(src.shape)


def _reduce_test_config_kwargs(
    formats,
    mathop,
    pool_type,
    input_dimensions,
    tile_cnt,
    src_A,
    src_B,
    dest_acc,
    loop_factor=1,
):
    """Kernel configuration shared by the sweep, the scalar PROD test and, through _run_reduce_block, every
    edge guard.

    The caller applies get_reduce_variant(...).apply_formats to the configuration it builds.
    """
    unpack_to_dest = get_reduce_variant(formats, dest_acc).unpack_to_dest
    return {
        "test_name": "sources/quasar/sfpu_reduce_quasar_test.cpp",
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_OP(mathop=mathop, pool_type=pool_type),
            generate_input_dim(input_dimensions, input_dimensions),
            UNPACKER_ENGINE_SEL(
                UnpackerEngine.UnpDest if unpack_to_dest else UnpackerEngine.UnpA
            ),
            DEST_SYNC(),
        ],
        "runtimes": [
            TILE_COUNT(tile_cnt),
            NUM_FACES(4),
            TEST_FACE_DIMS(),
            DEST_INDEX(0),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt,
            tile_count_B=tile_cnt,
            tile_count_res=tile_cnt,
            # Int32 reaches Dest as two's-complement - what SFPIADD adds in and what
            # SFPSWAP's compare orders.
            twos_complement=formats.input_format == DataFormat.Int32,
        ),
        "dest_acc": dest_acc,
        "unpack_to_dest": unpack_to_dest,
        "compile_time_formats": True,
    }


@pytest.mark.quasar
@parametrize(
    pool_type=REDUCE_POOLS,
    formats=REDUCE_FORMATS,
    mathop=get_supported_reduce_axes,
    input_bounds=runtime(get_format_input_bounds),
    input_dimensions=get_input_dimensions,
    reduced_extent=runtime(get_reduce_extents),
)
def test_sfpu_reduce_quasar(
    formats,
    mathop,
    pool_type,
    input_bounds,
    input_dimensions,
    reduced_extent,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """SFPU reduce on Quasar: collapse a Dest block along one axis with SUM, AVG or MAX.

    ReduceColumn folds each tile's 32 rows onto its row 0, so tiles reduce independently.
    ReduceRow folds a tile row's columns onto column 0, which spans every tile in that row, so the
    whole block has to be in Dest at once.

    The kernel writes only the axis it collapses and leaves the rest of the tile holding leftovers,
    so the assert compares just that axis - which is what a reduce's consumers read.
    """
    # Not an axis: one Dest width per format, as the host test's defaults. Int32 must unpack to Dest,
    # so its width is forced; floats go through SrcA and the datacopy, so theirs is a choice.
    dest_acc = dest_acc_for(formats.input_format)
    variant = get_reduce_variant(formats, dest_acc)

    min_value, max_value = input_bounds
    torch_format = format_dict[formats.input_format]

    tile_cnt = input_dimensions[0] * input_dimensions[1] // ELEMENTS_PER_TILE

    torch.manual_seed(0)
    stimuli_size = (tile_cnt * ELEMENTS_PER_TILE,)
    if formats.input_format.is_integer():
        src_A = torch.randint(
            low=min_value, high=max_value, size=stimuli_size, dtype=torch_format
        )
    else:
        # Fractional, not whole-numbered floats, so the accumulate/round path is really exercised.
        src_A = torch.empty(stimuli_size, dtype=torch_format).uniform_(
            min_value, max_value
        )
    src_B = torch.zeros_like(src_A)

    # Sub-tile column reduce: keep the first `reduced_extent` rows as real data and pad the rest
    # with the reduction identity, the way ttnn does for dim=0/dim=1. The real data has to win, so
    # that reducing all 32 rows on device matches a reduce over only the real ones.
    padded = mathop == MathOperation.ReduceColumn and reduced_extent < TILE_DIM
    real_rows = None
    if padded:
        # As the SFPU sees them, through SrcA for Float32.
        real_rows = srca_operand(
            src_A.view(TILE_DIM, tile_cnt * TILE_DIM).clone(), variant
        )[:reduced_extent]
        pad_value = get_reduce_pad_value(pool_type, formats.input_format)
        src_A = src_A.view(TILE_DIM, tile_cnt * TILE_DIM)
        src_A[reduced_extent:, :] = pad_value
        src_A = src_A.flatten()

    # Column reduces treat tiles independently, so lay the golden out as one 32-row strip of
    # tile_cnt tiles. A row reduce needs the real 2-D block.
    dst_dim = (
        [TILE_DIM, tile_cnt * TILE_DIM]
        if mathop == MathOperation.ReduceColumn
        else input_dimensions
    )

    src_A = tilize_block(src_A, dst_dim, stimuli_format=formats.input_format).flatten()

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=_reduce_test_config_kwargs(
            formats,
            mathop,
            pool_type,
            input_dimensions,
            tile_cnt,
            src_A,
            src_B,
            dest_acc,
            loop_factor,
        ),
    )
    variant.apply_formats(configuration.formats_config)

    if is_perf:
        configuration.run(perf_report)
        return

    skip_if_direct_golden_unsupported("the heavyweight SFPU golden")
    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format)
    res_tensor = untilize_block(res_tensor, formats.output_format, dst_dim)
    # The golden reduces the padded rows too, as the kernel does.
    golden_tensor = _reduce_golden(
        mathop, pool_type, src_A, variant, input_dimensions, dst_dim
    )

    if mathop == MathOperation.ReduceColumn:
        golden_slice, res_slice = golden_tensor[0], res_tensor[0]
    else:
        golden_slice, res_slice = golden_tensor[:, 0], res_tensor[:, 0]

    # So a pad that wins would pass against it. A Sum pad of 0 adds nothing, and a Max or Min pad
    # has to leave the extremum of the real rows.
    if padded and pool_type in (ReducePool.Max, ReducePool.Min):
        extremum = (
            real_rows.amax(dim=0)
            if pool_type == ReducePool.Max
            else real_rows.amin(dim=0)
        )
        assert torch.equal(
            golden_slice, extremum.to(golden_slice.dtype)
        ), f"the {pool_type} pad won over the real rows"

    atol, rtol = get_reduce_tolerance(
        formats.output_format,
        pool_type,
        mathop,
        input_dimensions,
        input_bounds,
        reduced_extent,
    )
    assert passed_test(
        golden_slice,
        res_slice,
        formats.output_format,
        custom_atol=atol,
        custom_rtol=rtol,
    ), "Assert against golden failed"


def _run_reduce_block(mathop, pool_type, values, formats):
    """Reduce a hand-built block of whole tiles on device; returns (golden_slice, device_slice).

    ``values`` is the untilized [rows, cols] block. Shares the kernel configuration with the sweep;
    only the stimulus is hand-built by the callers. A column reduce lays its tiles out as one 32-row
    strip, so it takes a single tile row.
    """
    input_dimensions = list(values.shape)
    if mathop == MathOperation.ReduceColumn:
        assert input_dimensions[0] == TILE_DIM, "a column block is a single tile row"
    dest_acc = dest_acc_for(formats.input_format)
    tile_cnt = input_dimensions[0] * input_dimensions[1] // ELEMENTS_PER_TILE

    src_A = values.to(format_dict[formats.input_format]).flatten()

    dst_dim = (
        [TILE_DIM, tile_cnt * TILE_DIM]
        if mathop == MathOperation.ReduceColumn
        else input_dimensions
    )

    src_A = tilize_block(src_A, dst_dim, stimuli_format=formats.input_format).flatten()
    variant = get_reduce_variant(formats, dest_acc)
    src_B = torch.zeros_like(src_A)

    skip_if_direct_golden_unsupported("the heavyweight SFPU golden")
    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs=_reduce_test_config_kwargs(
            formats,
            mathop,
            pool_type,
            input_dimensions,
            tile_cnt,
            src_A,
            src_B,
            dest_acc,
        ),
    )
    variant.apply_formats(configuration.formats_config)
    res_from_L1 = configuration.run().result

    res_tensor = result_tensor(res_from_L1, formats.output_format)
    res_tensor = untilize_block(res_tensor, formats.output_format, dst_dim)
    golden_tensor = _reduce_golden(
        mathop, pool_type, src_A, variant, input_dimensions, dst_dim
    )

    if mathop == MathOperation.ReduceColumn:
        return golden_tensor[0], res_tensor[0]
    return golden_tensor[:, 0], res_tensor[:, 0]


def _run_int32_reduce(mathop, pool_type, injected_value, base_range):
    """MAX/MIN-reduce one 32x32 Int32 tile with `injected_value` scattered through it.

    Returns (golden_slice, device_slice).
    """
    torch.manual_seed(0)
    grid = torch.randint(
        low=base_range[0],
        high=base_range[1],
        size=(TILE_DIM, TILE_DIM),
        dtype=format_dict[DataFormat.Int32],
    )

    # Six positions in six distinct rows and six distinct columns, so six of the 32 reduced lanes
    # see the extreme value under either axis and the rest reduce ordinary data. One injection
    # could pass on a kernel that drops the lane entirely.
    for r, c in [(0, 0), (5, 7), (13, 3), (20, 20), (31, 31), (7, 15)]:
        grid[r, c] = injected_value

    return _run_reduce_block(mathop, pool_type, grid, INT32_FORMATS)


@pytest.mark.quasar
@parametrize(
    pool_type=[ReducePool.Sum, ReducePool.Max],
    formats=REDUCE_FORMATS,
    # Not runtime: the block shape is a compile-time template parameter here.
    blocks=list(DEST_DEPTH_BLOCK_COUNTS),
)
def test_sfpu_reduce_dest_depth_quasar(formats, pool_type, blocks):
    """Column reduce over 4 and 8 full Dest sections (DEST_SYNC() is SyncHalf)."""
    test_sfpu_reduce_quasar(
        formats,
        MathOperation.ReduceColumn,
        pool_type,
        (0, 1000),
        [TILE_DIM, blocks * get_max_tiles(formats) * TILE_DIM],
        TILE_DIM,
    )


def _assert_int32_lanes_equal(expected, result, label):
    """Exact per-lane Int32 comparison, logging the first mismatches."""
    expected = expected.to(torch.int64)
    result = result.to(torch.int64)
    wrong = (expected != result).nonzero().flatten().tolist()
    if wrong:
        detail = "\n".join(
            f"  idx={i}: expected={int(expected[i])} device={int(result[i])}"
            for i in wrong[:12]
        )
        logger.info("\n{}: {} mismatched lanes\n{}", label, len(wrong), detail)
    assert not wrong, f"{len(wrong)} mismatched lanes for {label} (see log)"


@pytest.mark.quasar
@pytest.mark.parametrize(
    "mathop", [MathOperation.ReduceColumn, MathOperation.ReduceRow]
)
@pytest.mark.parametrize("pool_type", [ReducePool.Max, ReducePool.Min])
@parametrize(
    injected_value=runtime([INT32_MIN, INT32_MAX]),
    base_range=runtime([(-1000, 1000), (-1000, -1), (1, 1000)]),
)
def test_int32_reduce_extreme(mathop, pool_type, injected_value, base_range):
    """Guard for the Int32 range ends of a MAX/MIN reduce, pinning the comparator's domain.

    INT32_MIN (0x80000000) is the one pattern where the two readings of an Int32 word disagree. Read
    as two's complement it is the minimum and loses to everything; read as sign-magnitude it is
    negative zero, ranks as 0, and beats every negative operand instead.

    That matters here because Quasar's Int32 load mode, ``sfpmem::INT32``, aliases the
    sign-magnitude ``SMAG32``, while the kernel assumes two's complement - and no variant in the
    sweep above contains the pattern that would tell the two apart. Measured green, so the load
    preserves the word rather than converting it. Blackhole shipped the other behaviour
    (tenstorrent/tt-metal#44750) until it grew a dedicated compare-and-swap path; this keeps
    Quasar from regressing into it.

    ``all_negative`` with INT32_MIN injected is the decisive case: every real operand is negative,
    so a sign-magnitude comparator would hand MAX the injected value instead of the largest genuine
    one. MIN is swept alongside because it is the same SFPSWAP with its operands reversed, so it
    reads the same domain.
    """
    golden_slice, res_slice = _run_int32_reduce(
        mathop, pool_type, injected_value, base_range
    )

    _assert_int32_lanes_equal(
        golden_slice,
        res_slice,
        f"{pool_type} {mathop} injected={int(injected_value)} over base_range={base_range}",
    )


@pytest.mark.quasar
@pytest.mark.parametrize("block", INTEGER_MAX_MIN_BLOCKS, ids=str)
@pytest.mark.parametrize("pool_type", MAX_MIN_POOLS)
def test_int32_reduce_max_min_sign_boundary(block, pool_type):
    """Int32 MAX/MIN where -1 vs 0, -2 vs -1 or INT32_MIN decides every lane.

    Random data almost never puts the answer on the sign boundary. The SFPSWAP compare reads the
    Dest words as two's complement, so this pins that 0 outranks -1 and INT32_MIN is the minimum.
    The multi-tile row blocks also check that per-tile partial results are combined, and the
    stimulus varies its pattern every 4 rows so a result written to another row group fails.
    """
    values = _sign_boundary_block(block)
    if pool_type == ReducePool.Max:
        expected = values.amax(dim=block.reduced_dim)
    else:
        expected = values.amin(dim=block.reduced_dim)

    _, result = _run_reduce_block(block.mathop, pool_type, values, INT32_FORMATS)

    _assert_int32_lanes_equal(expected, result, f"{pool_type} {block}")


@pytest.mark.quasar
@pytest.mark.parametrize(
    "band", list(_INT32_COLUMN_SUM_BANDS), ids=list(_INT32_COLUMN_SUM_BANDS)
)
def test_int32_reduce_column_average_exact(band):
    """Int32 column AVG must equal the column sum divided by 32, rounded toward zero, on every lane.

    The sweep keeps every column sum within +-32000, so it never reaches the range ends or pins the
    rounding direction for every remainder. The kernel shifts the magnitude and restores the sign;
    the int32_min band sums lane 0 to exactly INT32_MIN, whose magnitude is itself.
    """
    column_sums = torch.tensor(_INT32_COLUMN_SUM_BANDS[band], dtype=torch.int64)
    # Every row holds floor(sum / 32) and row 0 also carries the remainder in [0, 31], so the column
    # sums to exactly the target and every element fits in Int32.
    base = torch.div(column_sums, TILE_DIM, rounding_mode="floor")
    grid = base.repeat(TILE_DIM, 1).clone()
    grid[0, :] += column_sums - TILE_DIM * base
    assert torch.equal(
        grid.sum(dim=0), column_sums
    ), "band construction lost the column sum"
    assert (
        int(grid.abs().max()) <= INT32_MAX
    ), "an element is not representable in Int32"
    expected = torch.div(column_sums, TILE_DIM, rounding_mode="trunc")

    _, result = _run_reduce_block(
        MathOperation.ReduceColumn, ReducePool.Average, grid, INT32_FORMATS
    )

    _assert_int32_lanes_equal(expected, result, f"Int32 column Average band '{band}'")


@pytest.mark.quasar
@pytest.mark.nightly
@parametrize(
    formats=[
        InputOutputFormat(DataFormat.Float32, DataFormat.Float32),
        InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b),
    ],
    pool_type=REDUCE_POOLS,
    # Only the stimulus depends on the class; every class builds one 32x32 tile on the same kernel.
    edge_class=runtime(sorted(_REDUCE_SPECIAL_CLASSES)),
    mathop=[MathOperation.ReduceColumn, MathOperation.ReduceRow],
)
def test_float_reduce_specials(mathop, pool_type, edge_class, formats):
    """IEEE specials through the fold: a reduce propagates one poisoned lane to its whole output.

    +inf absorbs for Max, -inf for Min, either for Sum/Average; both_inf must still answer +inf /
    -inf for Max / Min. Those classes put their specials in reduced lane 0 only; all_inf and
    signed_zero fill the tile (see _build_reduce_specials_tile). signed_zero asserts only that the
    fold returns a zero. Every lane is compared exactly, so a wrong finite lane fails too.

    The golden models the two places Quasar departs from Wormhole/Blackhole (#69552): a Float16_b
    NaN packs as a NaN rather than an infinity, and the fp32 SFPSWAP never swaps on a NaN, so only
    a NaN in the fold's first position reaches the output. nan_not_first is the class that tells
    the second apart from the total order.

    dest_acc follows the format (a 32-bit Dest for Float32, a 16-bit Dest for Float16_b); both formats
    reach Dest through SrcA (see get_reduce_variant), and both cells carry specials.
    """
    dest_acc = dest_acc_for(formats.input_format)
    assert specials_safe(formats.input_format, formats.output_format, dest_acc), (
        f"{formats.input_format.name}->{formats.output_format.name} at dest_acc={dest_acc} no "
        "longer carries specials; re-pick this test's format axis from specials_safe()"
    )

    tile = _build_reduce_specials_tile(
        edge_class, format_dict[formats.input_format], mathop
    )
    golden_slice, res_slice = _run_reduce_block(mathop, pool_type, tile, formats)

    assert passed_test(
        golden_slice, res_slice, formats.output_format, custom_atol=0, custom_rtol=0
    ), f"{pool_type} {mathop} on the '{edge_class}' class disagreed with the golden"


# Scalar PROD (REDUCE_SCALAR) multiplies each tile's 1024 values onto its element [0][0]. Floats only.
PROD_FORMATS = [
    InputOutputFormat(fmt, fmt)
    for fmt in (DataFormat.Float32, DataFormat.Float16_b, DataFormat.Float16)
]


@pytest.mark.quasar
@parametrize(
    formats=PROD_FORMATS,
    stimulus=runtime(PROD_STIMULI),
    dimension_combinations=PROD_DIMENSIONS,
)
def test_sfpu_reduce_prod_quasar(formats, stimulus, dimension_combinations):
    """Scalar PROD on Quasar: each tile's product lands in its element [0][0] (see prod_result_bounds)."""
    dest_acc = dest_acc_for(formats.input_format)
    variant = get_reduce_variant(formats, dest_acc)
    input_dimensions = dimension_combinations
    tile_cnt = input_dimensions[0] * input_dimensions[1] // ELEMENTS_PER_TILE

    src_A = generate_prod_stimuli(stimulus, tile_cnt).to(
        format_dict[formats.input_format]
    )
    src_B = torch.zeros_like(src_A)

    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs=_reduce_test_config_kwargs(
            formats,
            MathOperation.ReduceScalar,
            ReducePool.Prod,
            input_dimensions,
            tile_cnt,
            src_A,
            src_B,
            dest_acc,
        ),
    )
    variant.apply_formats(configuration.formats_config)
    res_from_L1 = configuration.run().result
    check_prod_result(
        res_from_L1, srca_operand(src_A, variant), tile_cnt, stimulus, formats, dest_acc
    )
