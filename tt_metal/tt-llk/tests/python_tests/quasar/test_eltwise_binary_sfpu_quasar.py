# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0

import itertools
import math
import struct
from fractions import Fraction
from typing import List, NamedTuple

import numpy as np
import pytest
import torch
from helpers.format_config import DataFormat
from helpers.golden_generators import (
    BinarySFPUGolden,
    BroadcastGolden,
    get_golden_generator,
)
from helpers.llk_params import (
    SFPU_BINARY_OPERATIONS,
    ApproximationMode,
    BroadcastType,
    DataCopyType,
    DestAccumulation,
    DstRoundingMode,
    MathOperation,
    PerfRunType,
    UnpackerEngine,
    VectorMode,
    format_dict,
)
from helpers.param_config import (
    DEST_DEPTH_BLOCK_COUNTS,
    InputOutputFormat,
    flat_axes,
    generate_quasar_sfpu_format_variants,
    input_output_formats,
    parametrize,
    quasar_sfpu_dest_acc_modes,
    quasar_sfpu_fpu_route_variants,
    resolve_quasar_sfpu_variant,
    runtime,
    unique_quasar_sfpu_formats,
)
from helpers.perf.blaze import compile_only
from helpers.perf.core import create_test_or_perf_config
from helpers.sfpu_op_types import op_types, op_types_templates, op_types_twin
from helpers.stimuli_config import StimuliConfig
from helpers.stimuli_generator import (
    StimuliSpec,
    apply_log_uniform_magnitudes,
    compute_safe_input_magnitude_range,
    format_elem_max,
    generate_stimuli,
)
from helpers.test_variant_parameters import (
    APPROX_MODE,
    DATA_COPY_TYPE,
    DEST_INDEX,
    DEST_SYNC,
    ELTWISE_BCAST_HIFI_INIT,
    LOOP_FACTOR,
    MATH_OP,
    NUM_FACES,
    SFPU_BCAST_DIM,
    SFPU_COMPUTE_API_KERNELS,
    SFPU_DST_ROUNDING_MODE,
    SFPU_DST_TILE_SHAPE,
    SFPU_TILE_INDICES,
    SIGN_MAGNITUDE_FORMAT,
    TEST_FACE_DIMS,
    TILE_COUNT,
    TYPECAST_FORMATS,
    UNPACKER_ENGINE_SEL,
    VECTOR_MODE,
    ZERO_POINT,
)
from helpers.tile_constants import MAX_NUM_FACES, MAX_TILE_ELEMENTS
from helpers.tile_shape import construct_tile_shape
from helpers.utils import fp32_bits_as_int32, int32_to_smag32, passed_test


@pytest.fixture(autouse=True)
def _seed_rng():
    """Seed the RNG once per test so stimuli are deterministic across runs."""
    torch.manual_seed(42)


_CPP_SOURCE = "sources/quasar/eltwise_binary_sfpu_quasar_test.cpp"

# Shared (src0_idx, src1_idx, dst_idx) tile-index variants exercised by every
# binary SFPU family
_TILE_INDEX_VARIANTS = [(0, 1, 0), (2, 3, 0)]
DEFAULT_SFPU_BINARY_TILE_INDICES = _TILE_INDEX_VARIANTS[0]


def _stage_binary_operands(op0_flat, op1_flat, tile_indices, dtype):
    """Lay two binary operands into a TILE_CNT-tile buffer_A so buffer_A[i] maps
    to Dest[i]: op0 at tile src0_idx, op1 at tile src1_idx, gaps zero-filled.
    The kernel writes the result to Dest[dst_idx], which may alias an operand
    tile (e.g. (0, 1, 0)) or be disjoint (e.g. (2, 3, 0)). Shared by the max/min
    (float/int) and quant (raw-int32) families."""
    src0_idx, src1_idx, dst_idx = tile_indices
    tile_cnt = max(src0_idx, src1_idx, dst_idx) + 1

    def _pad_to_tile(flat):
        if len(flat) < MAX_TILE_ELEMENTS:
            return torch.cat(
                [flat, torch.zeros(MAX_TILE_ELEMENTS - len(flat), dtype=dtype)]
            )
        return flat

    tiles = [torch.zeros(MAX_TILE_ELEMENTS, dtype=dtype) for _ in range(tile_cnt)]
    tiles[src0_idx] = _pad_to_tile(op0_flat.flatten())
    tiles[src1_idx] = _pad_to_tile(op1_flat.flatten())
    return torch.cat(tiles), tile_cnt


def _vector_mode_for_tile(tile_dimensions):
    """The SFPU faces a tile fills in Dest: a tile of up to 256 datums (16x16 and the n x 32 tiny
    tiles, whose two faces Dest holds within 16 rows) is one SFPU face, 32x32 is all four.
    """
    tile_elements = tile_dimensions[0] * tile_dimensions[1]
    if tile_elements == MAX_TILE_ELEMENTS:
        return VectorMode.RC
    assert tile_elements <= MAX_TILE_ELEMENTS // MAX_NUM_FACES, (
        f"{tile_dimensions} tiles are not swept: a narrow tile must fit one SFPU face under "
        f"VectorMode.None_ (at most {MAX_TILE_ELEMENTS // MAX_NUM_FACES} datums)"
    )
    return VectorMode.None_


def _sfpu_binary_block_golden(
    formats,
    dest_acc,
    input_dimensions,
    tile_indices,
    mathop,
    prepare_stimuli,
    torch_format_out,
    sign_magnitude,
    sfpu_bcast_dim,
    tile_dimensions=(32, 32),
):
    """One operand set's stimuli and its result-tile golden: (src_A, tile_cnt_A, src_B, golden)."""
    tile_elements = tile_dimensions[0] * tile_dimensions[1]
    src0_idx, src1_idx, dst_idx = tile_indices
    src_A, tile_cnt_A, src_B = prepare_stimuli(
        formats, input_dimensions, src0_idx, src1_idx, mathop
    )

    golden_input = src_A
    if sfpu_bcast_dim != BroadcastType.None_:
        golden_input = src_A.flatten().clone()
        src1_start = src1_idx * MAX_TILE_ELEMENTS
        src1_tile = golden_input[src1_start : src1_start + MAX_TILE_ELEMENTS]
        generate_broadcast = get_golden_generator(BroadcastGolden)
        golden_input[src1_start : src1_start + MAX_TILE_ELEMENTS] = generate_broadcast(
            sfpu_bcast_dim, src1_tile, formats.input_format
        ).to(golden_input.dtype)

    # A Float32 output keeps the fp32 quotient the SFPU leaves in a 32-bit Dest, so the golden
    # models the Dest; without it a 16-bit input rounds the result to BF16 first. The other
    # outputs keep the input-format golden (their 0/0 lane would change).
    dest_model = {}
    if formats.output_format == DataFormat.Float32:
        dest_model = dict(dest_acc=dest_acc, output_format=formats.output_format)

    generate_golden = get_golden_generator(BinarySFPUGolden)
    golden_full = generate_golden(
        mathop,
        golden_input,
        src0_idx,
        src1_idx,
        dst_idx,
        tile_elements // 32,
        input_dimensions,
        formats.input_format,
        tile_dimensions=tile_dimensions,
        **dest_model,
    ).flatten()
    dst_start = dst_idx * tile_elements
    golden_tensor = golden_full[dst_start : dst_start + tile_elements].to(
        torch_format_out
    )
    if sign_magnitude:
        # SIGN_MAGNITUDE_FORMAT reads and writes Dest as SMAG32.
        src_A = int32_to_smag32(src_A)
        golden_tensor = int32_to_smag32(golden_tensor)
    return src_A, tile_cnt_A, src_B, golden_tensor


def _datacopy_adds_zero(format_variant, dest_acc):
    """The FPU route with a 32-bit Dest copies SrcA into Dest as ELWADD with a zeroed SrcB, so
    -0.0 becomes +0.0 (-0 + +0) before the SFPU sees it."""
    return (
        format_variant is not None
        and format_variant.uses_fpu
        and dest_acc == DestAccumulation.Yes
    )


def _run_sfpu_binary_llk_golden(
    formats,
    dest_acc,
    tile_indices,
    mathop,
    prepare_stimuli,
    post_check=None,
    *,
    approx_mode=ApproximationMode.No,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
    dst_rounding_mode=DstRoundingMode.Default,
    format_variant=None,
    max_ulp=None,
    sign_magnitude=False,
    sfpu_bcast_dim=BroadcastType.None_,
    num_blocks=1,
    compute_api_kernels=False,
    tile_dimensions=(32, 32),
):
    """Shared driver for the LLK-golden binary SFPU ops.

    ``prepare_stimuli(formats, input_dimensions, src0_idx, src1_idx, mathop)``
    returns ``(src_A, tile_cnt_A, src_B)``; both operands live in ``src_A`` at
    tiles ``src0_idx`` / ``src1_idx``. ``post_check(res_tensor)`` is an optional
    extra assertion (e.g. div's NaN, ±inf, +0 and x/±x special-case lanes). ``sfpu_bcast_dim``
    broadcasts the ``src1_idx`` tile in the golden. ``num_blocks`` runs that many independent
    operand sets, each in its own Dest section with its own result tile. ``compute_api_kernels``
    runs float ADD through ``calculate_sfpu_binary`` instead of the op type. ``tile_dimensions``
    other than 32x32 needs a ``prepare_stimuli`` that lays the operands out in that tile.
    """
    src0_idx, src1_idx, dst_idx = tile_indices
    tile_shape = construct_tile_shape(tile_dimensions)
    full_tile = tuple(tile_dimensions) == (32, 32)
    input_dimensions = [
        (max(src0_idx, src1_idx, dst_idx) + 1) * tile_dimensions[0],
        tile_dimensions[1],
    ]
    num_faces = tile_shape.total_num_faces()
    torch_format_out = format_dict[formats.output_format]

    block_src_A, block_src_B, block_golden = [], [], []
    for _ in range(num_blocks):
        src_A, tile_cnt_A, src_B, golden_tensor = _sfpu_binary_block_golden(
            formats,
            dest_acc,
            input_dimensions,
            tile_indices,
            mathop,
            prepare_stimuli,
            torch_format_out,
            sign_magnitude,
            sfpu_bcast_dim,
            tile_dimensions,
        )
        block_src_A.append(torch.as_tensor(src_A).flatten())
        block_src_B.append(torch.as_tensor(src_B).flatten())
        block_golden.append(golden_tensor)
    if num_blocks > 1:
        src_A = torch.cat(block_src_A)
        src_B = torch.cat(block_src_B)
        golden_tensor = torch.cat(block_golden)

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    unpack_to_dest = (
        format_variant.unpack_to_dest if format_variant is not None else True
    )
    assert full_tile or not (
        unpack_to_dest or num_blocks > 1 or sfpu_bcast_dim != BroadcastType.None_
    ), "tiles narrower than 32x32 run one block on the datacopy path, without broadcast"
    test_config_kwargs = {
        "test_name": _CPP_SOURCE,
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_OP(mathop=mathop),
            APPROX_MODE(approx_mode),
            DATA_COPY_TYPE(DataCopyType.A2D),
            UNPACKER_ENGINE_SEL(
                UnpackerEngine.UnpDest if unpack_to_dest else UnpackerEngine.UnpA
            ),
            DEST_SYNC(),
            SIGN_MAGNITUDE_FORMAT(sign_magnitude),
            SFPU_DST_ROUNDING_MODE(dst_rounding_mode),
            # The shared unary-SFPU dispatch in sfpu_operations_quasar.h has a typecast
            # branch that references the non-dependent globals TYPECAST_IN_FORMAT /
            # TYPECAST_OUT_FORMAT, so every build that includes it must define them.
            TYPECAST_FORMATS(),
            SFPU_BCAST_DIM(sfpu_bcast_dim),
            VECTOR_MODE(_vector_mode_for_tile(tile_dimensions)),
            # tile_dimensions shows in the perf report as face_r_dim and num_faces.
            compile_only(SFPU_DST_TILE_SHAPE(tuple(tile_dimensions))),
        ],
        "runtimes": [
            TILE_COUNT(tile_cnt_A * num_blocks),
            NUM_FACES(num_faces, num_faces, num_faces),
            TEST_FACE_DIMS(tile_shape.face_r_dim),
            DEST_INDEX(0),
            SFPU_TILE_INDICES(src0_idx, src1_idx, dst_idx),
            ZERO_POINT(0),
        ],
        "variant_stimuli": StimuliConfig(
            src_A,
            formats.input_format,
            src_B,
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt_A * num_blocks,
            tile_count_B=tile_cnt_A * num_blocks,
            tile_count_res=num_blocks,
            num_faces=num_faces,
            face_r_dim=tile_shape.face_r_dim,
            tile_dimensions=list(tile_dimensions),
            use_dense_tile_dimensions=not full_tile,
            twos_complement=formats.input_format.is_integer(),
        ),
        "unpack_to_dest": unpack_to_dest,
        "dest_acc": dest_acc,
    }
    test_config_kwargs["templates"] += op_types_templates()
    if compute_api_kernels or is_perf:
        # Appended, not listed above: compile-only, so it adds no perf column, and the perf column gate
        # (test_perf_header_gate.py) cannot read a conditional entry in that list. Perf ids time the
        # kernels the compute API calls.
        test_config_kwargs["templates"].append(
            compile_only(SFPU_COMPUTE_API_KERNELS(True))
        )

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    if format_variant is not None:
        format_variant.apply_formats(configuration.formats_config)
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result
    assert len(res_from_L1) == len(golden_tensor)
    res_tensor = torch.tensor(res_from_L1, dtype=torch_format_out)
    assert passed_test(
        golden_tensor, res_tensor, formats.output_format, max_ulp=max_ulp
    )

    datacopy_adds_zero = _datacopy_adds_zero(format_variant, dest_acc)
    if (
        sfpu_bcast_dim != BroadcastType.None_
        and mathop != MathOperation.SfpuElwmul
        and not datacopy_adds_zero
    ):
        # isclose ignores the sign of zero. MUL is skipped: SFPMUL adds +0.0, so
        # x * -0.0 is +0.0 on hardware (as for the plain binary MUL).
        zero = golden_tensor == 0
        assert torch.equal(
            torch.signbit(res_tensor[zero]), torch.signbit(golden_tensor[zero])
        ), "binary_bcast lost the sign of a zero result"

    if post_check is not None:
        post_check(res_tensor)


# ===========================================================================
# Family 1 — integer ops (add, mul, comparisons, copy_dest, gcd, lcm, shifts, bitwise,
# div / remainder / fmod, rsub), Int32 only.
# Ported from test_sfpu_binary_quasar.py.
# ===========================================================================
# lcm contract: |a|, |b| <= 2^15 - 1.
_LCM_MAX_OPERAND = 32767


def _prepare_lcm_stimuli(input_dimensions):
    """Uniform in-contract lcm operands; sfpu_int32_lcm_pairs_*.yaml cover the edge pairs."""
    spec = StimuliSpec.uniform(
        low=float(-_LCM_MAX_OPERAND), high=float(_LCM_MAX_OPERAND)
    )
    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=DataFormat.Int32,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=DataFormat.Int32,
        input_dimensions_B=input_dimensions,
        spec_A=spec,
        spec_B=spec,
    )
    return src_A, tile_cnt_A, src_B


class _SignedNonzero(NamedTuple):
    """A magnitude drawn from [1, high] with a random sign: a nonzero divisor of either sign."""

    high: int


def _draw_int_operand(spec):
    shape = (MAX_TILE_ELEMENTS,)
    if isinstance(spec, _SignedNonzero):
        magnitude = torch.randint(1, spec.high + 1, shape, dtype=torch.int64)
        sign = torch.randint(0, 2, shape, dtype=torch.int64) * 2 - 1
        return (sign * magnitude).to(torch.int32)
    low, high = spec
    return torch.randint(low, high + 1, shape, dtype=torch.int64).to(torch.int32)


def _prepare_int_operand_range_stimuli(src0_idx, src1_idx, ranges):
    """Operand 0 and operand 1 drawn uniformly from their own inclusive (low, high) range
    or _SignedNonzero spec."""
    op0, op1 = (_draw_int_operand(spec) for spec in ranges)
    src_A, tile_cnt = _stage_binary_operands(
        op0, op1, (src0_idx, src1_idx, 0), torch.int32
    )
    return src_A, tile_cnt, torch.zeros_like(src_A)


def _prepare_int_stimuli(
    formats, input_dimensions, src0_idx, src1_idx, mathop, clamp_inputs
):
    """Integer stimuli: uniform over the dtype range, optionally clamped (int MUL
    clamps to keep the product representable), or per-operand ranges from
    _INT_OPERAND_RANGES. Both operands live in src_A."""
    if mathop == MathOperation.SfpuLcm:
        return _prepare_lcm_stimuli(input_dimensions)
    if mathop in _INT_OPERAND_RANGES:
        return _prepare_int_operand_range_stimuli(
            src0_idx, src1_idx, _INT_OPERAND_RANGES[mathop]
        )
    data_format = formats.input_format
    iinfo = torch.iinfo(format_dict[data_format])
    spec = StimuliSpec.uniform(low=float(iinfo.min), high=float(iinfo.max - 1))
    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=data_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=data_format,
        input_dimensions_B=input_dimensions,
        spec_A=spec,
        spec_B=spec,
    )
    if clamp_inputs is not None:
        src_A = torch.clamp(src_A, -clamp_inputs, clamp_inputs)
        src_B = torch.clamp(src_B, -clamp_inputs, clamp_inputs)
    return src_A, tile_cnt_A, src_B


_INT31_MAX = 2**31 - 1

_INT_CLAMP = {
    MathOperation.SfpuMulInt32: 1000,
    MathOperation.SfpuGcd: _INT31_MAX,
}

_INT32_MIN, _INT32_MAX = -(2**31), 2**31 - 1
# (operand 0, operand 1) inclusive ranges, or _SignedNonzero, for the ops whose operands need
# their own domain.
# A full-range two's-complement value and an in-range shift amount.
_SHIFT_OPERANDS = ((_INT32_MIN, _INT32_MAX), (0, 31))
# Both operands of either sign below 2**24 in magnitude, the divisor nonzero: the quotient goes
# through an exact int -> fp32 reciprocal. Mixed-sign non-multiples are where trunc and floor
# division, and remainder and fmod, differ. Int32 is staged in two's complement here, so the
# non-negative limit of the Blackhole ranges (sign-magnitude pack) does not apply.
_DIV_OPERANDS = ((-8_000_000, 8_000_000), _SignedNonzero(8_000_000))
_REMAINDER_OPERANDS = ((-10_000, 10_000), _SignedNonzero(10_000))
_INT_OPERAND_RANGES = {
    MathOperation.SfpuElwRightShift: _SHIFT_OPERANDS,
    MathOperation.SfpuElwLeftShift: _SHIFT_OPERANDS,
    MathOperation.SfpuElwLogicalRightShift: _SHIFT_OPERANDS,
    MathOperation.SfpuDivInt32: _DIV_OPERANDS,
    MathOperation.SfpuDivInt32Floor: _DIV_OPERANDS,
    MathOperation.SfpuRemainderInt32: _REMAINDER_OPERANDS,
    MathOperation.SfpuFmodInt32: _REMAINDER_OPERANDS,
    # Both signs, small enough that in1 - in0 cannot overflow.
    MathOperation.SfpuRsubInt32: ((-(2**29), 2**29), (-(2**29), 2**29)),
}

# Shared with perf_eltwise_binary_sfpu_quasar.py. tile_indices stays functional-only.
INT_SWEEP = dict(
    formats=input_output_formats([DataFormat.Int32], same=True),
    dest_acc=[DestAccumulation.Yes],
    mathop=[
        MathOperation.SfpuElwadd,
        MathOperation.SfpuMulInt32,
        MathOperation.SfpuElwGt,
        MathOperation.SfpuElwLt,
        MathOperation.SfpuElwLe,
        MathOperation.SfpuElwGe,
        MathOperation.SfpuCopyDest,
        MathOperation.SfpuGcd,
        MathOperation.SfpuLcm,
        MathOperation.SfpuElwRightShift,
        MathOperation.SfpuElwLeftShift,
        MathOperation.SfpuElwLogicalRightShift,
        MathOperation.SfpuBitwiseAnd,
        MathOperation.SfpuBitwiseOr,
        MathOperation.SfpuBitwiseXor,
        MathOperation.SfpuDivInt32,
        MathOperation.SfpuDivInt32Floor,
        MathOperation.SfpuRemainderInt32,
        MathOperation.SfpuFmodInt32,
        MathOperation.SfpuRsubInt32,
    ],
    # SMAG staging is validated for ADD and MUL, the two the compute API runs in SMAG.
    sign_magnitude=lambda mathop: (
        [False, True]
        if mathop in (MathOperation.SfpuElwadd, MathOperation.SfpuMulInt32)
        else [False]
    ),
)


@pytest.mark.quasar
@parametrize(
    **INT_SWEEP,
    tile_indices=runtime(_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_int_quasar(
    formats,
    dest_acc,
    mathop,
    tile_indices,
    sign_magnitude,
    *,
    approx_mode=ApproximationMode.No,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Binary SFPU integer ops (INT_SWEEP mathop), Int32."""
    # GCD excludes INT_MIN: SFPABS saturates it.
    clamp_inputs = _INT_CLAMP.get(mathop)
    _run_sfpu_binary_llk_golden(
        formats,
        dest_acc,
        tile_indices,
        mathop,
        prepare_stimuli=lambda f, dims, s0, s1, op: _prepare_int_stimuli(
            f, dims, s0, s1, op, clamp_inputs
        ),
        approx_mode=approx_mode,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        sign_magnitude=sign_magnitude,
    )


# ===========================================================================
# Family 2 — float ops (add, sub, rsub, mul, div, atan2, copy_dest, pow, logaddexp(2), remainder,
# isclose). Ported from test_sfpu_binary_float_quasar.py.
# add/sub route the SFPU calculate_sfpu_binary ADD/SUB path (tenstorrent/tt-metal#49883).
# Operand/result tile-index variants exercise result-over-operand aliasing.
# ===========================================================================
# Crafted lanes in face 0 exercising the div special-case branches.
_INF = float("inf")
_NAN = float("nan")
# Past the 2**126 where the reciprocal flushes to zero; clamped to the Float16 maximum.
_HUGE = 2.0**127
_DIV_SPECIAL_CASE_LANES = [
    (0, 0.0, 0.0, "nan"),
    (1, 1.5, 0.0, "pos_inf"),
    (2, -1.5, 0.0, "neg_inf"),
    (3, 2.7, 2.7, "one"),
    (4, -3.3, -3.3, "one"),
    (5, 0.0, -0.0, "nan"),
    (6, -0.0, 0.0, "nan"),
    (7, -0.0, -0.0, "nan"),
    (8, _INF, _INF, "nan"),
    (9, -_INF, -_INF, "nan"),
    (10, _NAN, 0.0, "nan"),
    (11, _INF, -_INF, "nan"),
    (12, 1.5, _NAN, "nan"),
    (13, _NAN, 1.5, "nan"),
    (14, 1.5, -0.0, "neg_inf"),
    (15, -1.5, -0.0, "pos_inf"),
    (16, 1.5, _INF, "zero"),
    (17, -1.5, -_INF, "zero"),
    # An inf dividend with a finite or zero divisor must still give ±inf.
    (18, _INF, 1.5, "pos_inf"),
    (19, _INF, 0.0, "pos_inf"),
    # A sign-set or bit-identical NaN must still end up NaN after the shortcuts.
    (20, math.copysign(_NAN, -1.0), 0.0, "nan"),
    (21, _NAN, _NAN, "nan"),
    # An inf dividend over a divisor whose reciprocal flushes to zero must not become inf * 0.
    (22, _INF, _HUGE, "pos_inf"),
    (23, -_INF, _HUGE, "neg_inf"),
    # Opposite-sign zero quotients, where IEEE gives -0.
    (24, -1.5, _INF, "zero"),
    (25, 1.5, -_INF, "zero"),
    (26, 0.0, -1.5, "zero"),
    (27, -0.0, 1.5, "zero"),
    # x / -x takes the exact-quotient shortcut too; only the sign differs from x / x.
    (28, 2.7, -2.7, "neg_one"),
    # An inf dividend over a NaN divisor must stay NaN, not take the ±inf of lanes 18-19.
    (29, _INF, _NAN, "nan"),
]


def _get_valid_float_formats_dest_acc():
    """Resolve all executable float binary format and path variants."""
    formats = input_output_formats([DataFormat.Float16_b, DataFormat.Float32])
    return generate_quasar_sfpu_format_variants(MathOperation.SfpuElwadd, formats)


def _map_operand_tiles(src_A, src0_idx, src1_idx, map0, map1):
    """Apply map0 / map1 (fp32 -> fp32) to the src0 / src1 tiles of the [0,1) stimuli."""
    flat = src_A.to(torch.float32).flatten().clone()
    for idx, fn in ((src0_idx, map0), (src1_idx, map1)):
        tile = slice(idx * MAX_TILE_ELEMENTS, (idx + 1) * MAX_TILE_ELEMENTS)
        flat[tile] = fn(flat[tile])
    return flat


def _signed_magnitude_floor(u, scale, floor):
    """Map [0,1) to +-[floor, scale / 2): away from zero, both signs."""
    scaled = (u - 0.5) * scale
    sign = torch.where(scaled >= 0, 1.0, -1.0)
    return sign * torch.maximum(scaled.abs(), torch.tensor(floor))


# isclose lanes (lane % 4): 0 and 3 equal operands, 1 a 2**-5 step apart (not close in any
# format), 2 a 2**-20 step apart (close in fp32 under rtol 1e-5, equal once rounded to bf16).
_ISCLOSE_FAR_STEP = 2.0**-5
_ISCLOSE_NEAR_STEP = 2.0**-20


def _prepare_float_inputs(src_A, data_format, src0_idx, src1_idx, mathop):
    """Map [0,1) uniform stimuli into op-appropriate ranges (div: ±[0.25,4] + special
    lanes; atan2: ±5; pow: base [0.5,2], exponent ±3; logaddexp(2): ±20; remainder:
    ±10 over ±[0.25,2.5]; isclose: paired equal / near / far operands; add/sub/mul: ±250).
    """
    torch_format = format_dict[data_format]
    if mathop == MathOperation.SfpuElwpow:
        # A positive base keeps every exponent real; results stay within [1/8, 8].
        flat = _map_operand_tiles(
            src_A, src0_idx, src1_idx, lambda u: 0.5 + 1.5 * u, lambda u: (u - 0.5) * 6
        )
        return flat.to(torch_format).reshape(src_A.shape)
    if mathop in (MathOperation.SfpuLogaddexp, MathOperation.SfpuLogaddexp2):
        # Gaps from 0 to 40, the band where the log1p correction matters.
        return ((src_A.to(torch.float32) - 0.5) * 40.0).to(torch_format)
    if mathop == MathOperation.SfpuBinaryRemainder:
        # The divisor stays away from zero, as for div.
        flat = _map_operand_tiles(
            src_A,
            src0_idx,
            src1_idx,
            lambda u: (u - 0.5) * 20.0,
            lambda u: _signed_magnitude_floor(u, 5.0, 0.25),
        )
        return flat.to(torch_format).reshape(src_A.shape)
    if mathop == MathOperation.SfpuIsclose:
        # Independent draws are never close, so operand 1 is operand 0 with crafted steps.
        flat = ((src_A.to(torch.float32) - 0.5) * 500.0).flatten()
        src0 = flat[src0_idx * MAX_TILE_ELEMENTS : (src0_idx + 1) * MAX_TILE_ELEMENTS]
        src0 = src0.to(torch_format).to(torch.float32)
        lane = torch.arange(MAX_TILE_ELEMENTS) % 4
        step = torch.where(
            lane == 1,
            _ISCLOSE_FAR_STEP,
            torch.where(lane == 2, _ISCLOSE_NEAR_STEP, 0.0),
        )
        flat[src0_idx * MAX_TILE_ELEMENTS : (src0_idx + 1) * MAX_TILE_ELEMENTS] = src0
        flat[src1_idx * MAX_TILE_ELEMENTS : (src1_idx + 1) * MAX_TILE_ELEMENTS] = (
            src0 * (1.0 + step)
        )
        return flat.to(torch_format).reshape(src_A.shape)
    if mathop == MathOperation.SfpuAtan2:
        # atan2(y, x): y = tile src0_idx, x = tile src1_idx. Signed ±5 gives mixed
        # signs on both operands, so all four quadrants and the |y| >= |x| / x < 0
        # branches are exercised; the minimax approximation is matched under PCC.
        scaled = ((src_A.to(torch.float32) - 0.5) * 10.0).to(torch_format)
        return scaled.flatten().reshape(scaled.shape)
    if mathop == MathOperation.SfpuElwdiv:
        scaled = (src_A.to(torch.float32) - 0.5) * 8.0
        sign = torch.where(scaled >= 0, torch.tensor(1.0), torch.tensor(-1.0))
        abs_scaled = torch.maximum(scaled.abs(), torch.tensor(0.25))
        scaled = (sign * abs_scaled).to(torch_format)
        flat = scaled.flatten()
        for lane, dividend, divisor, _ in _DIV_SPECIAL_CASE_LANES:
            if divisor == _HUGE:
                divisor = min(divisor, torch.finfo(torch_format).max)
            flat[src0_idx * MAX_TILE_ELEMENTS + lane] = dividend
            flat[src1_idx * MAX_TILE_ELEMENTS + lane] = divisor
        return flat.reshape(scaled.shape)
    # SfpuElwadd / SfpuElwsub / SfpuElwrsub / SfpuElwmul / SfpuCopyDest — symmetric ±250 range.
    scaled = ((src_A.to(torch.float32) - 0.5) * 500.0).to(torch_format)
    return scaled.flatten().reshape(scaled.shape)


def _prepare_float_stimuli(
    formats, input_dimensions, src0_idx, src1_idx, mathop, tile_dimensions=None
):
    """Float stimuli: uniform [0,1) mapped to op-appropriate ranges by
    _prepare_float_inputs (div: ±[0.25,4] + special lanes; atan2: ±5;
    add/sub/mul: ±250). *tile_dimensions* lays them out in tiles other than 32x32,
    which only the whole-tensor ranges (add/sub/mul) support."""
    spec = StimuliSpec.uniform(low=0.0, high=1.0)
    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=spec,
        spec_B=spec,
        tile_dimensions=tile_dimensions,
    )
    src_A = _prepare_float_inputs(
        src_A, formats.input_format, src0_idx, src1_idx, mathop
    )
    return src_A, tile_cnt_A, src_B


_DIV_SPECIAL_CASE_CHECKS = {
    "nan": lambda v: v != v,
    "pos_inf": lambda v: v == _INF,
    "neg_inf": lambda v: v == -_INF,
    # Every zero quotient is +0, IEEE's -0 for opposite signs included: SFPMUL adds +0.0.
    "zero": lambda v: v == 0.0 and math.copysign(1.0, v) > 0,
    # The x/±x branch forces an exact ±1.0 regardless of reciprocal rounding.
    "one": lambda v: v == 1.0,
    "neg_one": lambda v: v == -1.0,
}


def _with_zero_sign_dropped(prepare_stimuli):
    """Stimuli as the SFPU sees them after a datacopy that adds +0.0 (see _datacopy_adds_zero)."""

    def prepare(formats, input_dimensions, src0_idx, src1_idx, mathop):
        src_A, tile_cnt_A, src_B = prepare_stimuli(
            formats, input_dimensions, src0_idx, src1_idx, mathop
        )
        return src_A + 0.0, tile_cnt_A, src_B

    return prepare


_INF_SIGN_FLIP = {"pos_inf": "neg_inf", "neg_inf": "pos_inf"}


def _check_div_special_cases(res_tensor, zero_sign_dropped=False):
    """Check each special-case lane exactly, including the sign of a zero."""
    for lane, dividend, divisor, kind in _DIV_SPECIAL_CASE_LANES:
        if zero_sign_dropped and divisor == 0 and math.copysign(1.0, divisor) < 0:
            # x / -0.0 arrives as x / +0.0.
            kind = _INF_SIGN_FLIP.get(kind, kind)
        actual = res_tensor[lane].item()
        assert _DIV_SPECIAL_CASE_CHECKS[kind](
            actual
        ), f"{dividend} / {divisor} at lane {lane}: expected {kind}, got {actual}"


_DIV_FP32_MAX_ULP = 4

_FLOAT_VARIANTS = _get_valid_float_formats_dest_acc()
_FLOAT_MATHOPS = [
    MathOperation.SfpuElwadd,
    MathOperation.SfpuElwsub,
    MathOperation.SfpuElwrsub,
    MathOperation.SfpuElwmul,
    MathOperation.SfpuElwdiv,
    MathOperation.SfpuAtan2,
    MathOperation.SfpuCopyDest,
    MathOperation.SfpuElwpow,
    MathOperation.SfpuLogaddexp,
    MathOperation.SfpuLogaddexp2,
    MathOperation.SfpuBinaryRemainder,
    MathOperation.SfpuIsclose,
]


def _dest_acc_for_float_formats(formats):
    dest_accs = []
    seen = set()
    for variant in _FLOAT_VARIANTS:
        same_io = (
            variant.formats.input_format == formats.input_format
            and variant.formats.output_format == formats.output_format
        )
        if same_io and variant.dest_acc not in seen:
            seen.add(variant.dest_acc)
            dest_accs.append(variant.dest_acc)
    return dest_accs


# Every _FLOAT_VARIANTS route; shared with perf_eltwise_binary_sfpu_quasar.py by the logsigmoid,
# fmod and mask families.
FLOAT_VARIANT_SWEEP = dict(
    formats=[variant.formats for variant in _FLOAT_VARIANTS],
    dest_acc=_dest_acc_for_float_formats,
)


def _approx_modes_for_mathop(mathop):
    if mathop in (MathOperation.SfpuAtan2, MathOperation.SfpuElwdiv):
        return [ApproximationMode.No, ApproximationMode.Yes]
    return [ApproximationMode.No]


def _quasar_sfpu_unpack_to_dest_modes(variants, formats, dest_acc):
    """The routes (unpack_to_dest values) *variants* keep for one format pair and Dest mode."""
    return [
        variant.unpack_to_dest
        for variant in variants
        if variant.formats == formats and variant.dest_acc == dest_acc
    ]


# Float16_b also runs the FPU datacopy route where Unpack-to-Dest is valid: a real kernel
# stages a bf16 operand through SrcA whenever an FPU op feeds the SFPU.
_FPU_ROUTE_INPUT_FORMATS = (DataFormat.Float16_b,)

# One route per format pair and Dest mode, plus the Float16_b FPU route above: Float16_b with
# a 32-bit Dest and the Float16_b/Float32 mixes are not folded into the Float32 rows, because
# WH/BH time them and perf reuses these sweeps. fp32 unpacked into a 16-bit Dest is not in the
# sweep (ttsim does not implement it).
_FLOAT_ROUTE_VARIANTS = [
    variant
    for variant in generate_quasar_sfpu_format_variants(
        MathOperation.SfpuElwadd,
        input_output_formats([DataFormat.Float16_b, DataFormat.Float32]),
        full_format_route_sweep=True,
        fpu_route_input_formats=_FPU_ROUTE_INPUT_FORMATS,
    )
    if not variant.unpacks_fp32_into_16bit_dest
]
_BCAST_ROUTE_VARIANTS = [
    variant
    for variant in _FLOAT_ROUTE_VARIANTS
    if variant.formats.input_format == variant.formats.output_format
]


FLOAT_SWEEP = dict(
    formats=unique_quasar_sfpu_formats(_FLOAT_ROUTE_VARIANTS),
    dest_acc=lambda formats: quasar_sfpu_dest_acc_modes(_FLOAT_ROUTE_VARIANTS, formats),
    unpack_to_dest=lambda formats, dest_acc: _quasar_sfpu_unpack_to_dest_modes(
        _FLOAT_ROUTE_VARIANTS, formats, dest_acc
    ),
    mathop=_FLOAT_MATHOPS,
    approx_mode=_approx_modes_for_mathop,
)


@pytest.mark.quasar
@parametrize(
    **FLOAT_SWEEP,
    tile_indices=runtime(_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_float_quasar(
    formats,
    dest_acc,
    unpack_to_dest,
    mathop,
    approx_mode,
    tile_indices,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Binary SFPU float ops (FLOAT_SWEEP mathop)."""
    format_variant = resolve_quasar_sfpu_variant(
        MathOperation.SfpuElwadd, formats, dest_acc, unpack_to_dest=unpack_to_dest
    )
    assert (
        format_variant is not None
    ), f"no Quasar SFPU route for {formats} dest_acc={dest_acc}"
    prepare_stimuli = _prepare_float_stimuli
    post_check = None
    if mathop == MathOperation.SfpuElwdiv:
        zero_sign_dropped = _datacopy_adds_zero(format_variant, dest_acc)
        if zero_sign_dropped:
            prepare_stimuli = _with_zero_sign_dropped(prepare_stimuli)
        post_check = lambda res: _check_div_special_cases(res, zero_sign_dropped)
    # A 32-bit Dest DIV runs two Newton-Raphson steps in every approximation mode; the
    # default 5% tolerance would also pass the bare LUT seed, so gate it by ULP instead.
    max_ulp = (
        _DIV_FP32_MAX_ULP
        if mathop == MathOperation.SfpuElwdiv
        and formats.output_format == DataFormat.Float32
        else None
    )
    _run_sfpu_binary_llk_golden(
        formats,
        dest_acc,
        tile_indices,
        mathop,
        prepare_stimuli=prepare_stimuli,
        post_check=post_check,
        approx_mode=approx_mode,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        format_variant=format_variant,
        max_ulp=max_ulp,
    )


# NEXTAFTER on the operands the fuser stimuli cannot reach (they are finite intervals): every ordered pair of
# the bit patterns below — both zeros, both smallest denormals, the smallest normals, a few ordinary values,
# +-FLT_MAX, both infinities, quiet and signalling NaNs of both signs — checked bitwise against numpy. The
# result path reads a denormal back as a zero of its sign, so a denormal expected result becomes that zero.
_NEXTAFTER_SPECIAL_BITS = (
    0x00000000, 0x80000000, 0x00000001, 0x80000001, 0x00800000, 0x80800000,
    0x3F800000, 0xBF800000, 0x3FC00000, 0xC0400000, 0x40A00000, 0x7F7FFFFF,
    0xFF7FFFFF, 0x7F800000, 0xFF800000, 0x7FC00000, 0xFFC00000, 0x7F800001,
    0xFF800001, 0x40000000, 0xC0000000, 0x3F000000, 0x0DA24260, 0x8DA24260,
)  # fmt: skip
_NEXTAFTER_SPECIAL_PAIRS = len(_NEXTAFTER_SPECIAL_BITS) ** 2


def _nextafter_special_operands():
    """Operand bit patterns for every ordered pair, padded to a tile with nextafter(1, 2)."""
    op0 = [x for x in _NEXTAFTER_SPECIAL_BITS for _ in _NEXTAFTER_SPECIAL_BITS]
    op1 = [y for _ in _NEXTAFTER_SPECIAL_BITS for y in _NEXTAFTER_SPECIAL_BITS]
    pad = MAX_TILE_ELEMENTS - len(op0)
    op0 += [0x3F800000] * pad
    op1 += [0x40000000] * pad
    return np.array(op0, dtype=np.uint32), np.array(op1, dtype=np.uint32)


def _prepare_nextafter_special_stimuli(
    formats, input_dimensions, src0_idx, src1_idx, mathop
):
    op0, op1 = (
        torch.from_numpy(bits.view(np.float32).copy())
        for bits in _nextafter_special_operands()
    )
    src_A, tile_cnt = _stage_binary_operands(
        op0, op1, (src0_idx, src1_idx, 0), torch.float32
    )
    return src_A, tile_cnt, torch.zeros_like(src_A)


def _check_nextafter_special_lanes(res_tensor):
    op0, op1 = _nextafter_special_operands()
    n = _NEXTAFTER_SPECIAL_PAIRS
    with np.errstate(invalid="ignore"):
        want = np.nextafter(op0[:n].view(np.float32), op1[:n].view(np.float32))
    want = want.view(np.uint32).copy()
    denormal = ((want & 0x7F800000) == 0) & ((want & 0x007FFFFF) != 0)
    want[denormal] &= 0x80000000
    have = res_tensor[:n].numpy().astype(np.float32).view(np.uint32)
    want_nan = np.isnan(want.view(np.float32))
    have_nan = np.isnan(have.view(np.float32))
    wrong = (want_nan != have_nan) | (~want_nan & (want != have))
    for i in np.flatnonzero(wrong)[:8]:
        print(
            f"nextafter({op0[i]:#010x}, {op1[i]:#010x}): want {want[i]:#010x}, got {have[i]:#010x}"
        )
    assert not wrong.any(), f"{int(wrong.sum())} of {n} special NEXTAFTER lanes differ"


@pytest.mark.quasar
@parametrize(
    mathop=[MathOperation.SfpuNextafter],
    tile_indices=runtime(_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_nextafter_specials_quasar(mathop, tile_indices):
    """NEXTAFTER on zeros, denormals, infinities and NaNs (fp32, 32-bit Dest), bitwise."""
    formats = InputOutputFormat(DataFormat.Float32, DataFormat.Float32)
    _run_sfpu_binary_llk_golden(
        formats,
        DestAccumulation.Yes,
        tile_indices,
        mathop,
        prepare_stimuli=_prepare_nextafter_special_stimuli,
        post_check=_check_nextafter_special_lanes,
        format_variant=resolve_quasar_sfpu_variant(
            MathOperation.SfpuElwadd,
            formats,
            DestAccumulation.Yes,
            unpack_to_dest=True,
        ),
    )


# The fused BF16 backward kernels on the operands the fuser stimuli cannot reach (finite intervals only):
# every pair of x in {+-0, +-inf, NaN, 0.5} and grad in {+-0, +-1, +-inf, NaN}, tiled over the operand.
# The golden is torch autograd in float64 (_bw_golden). A lane passes when the result has the golden's
# class (NaN, infinity, zero or finite), an infinity also its sign; the finite lanes then meet the bf16
# tolerance in passed_test. The sign of a zero is not compared (the golden's flush drops it).
_BW_SPECIAL_X = (0.0, -0.0, math.inf, -math.inf, math.nan, 0.5)
_BW_SPECIAL_GRAD = (0.0, -0.0, 1.0, -1.0, math.inf, -math.inf, math.nan)
_BW_MATHOPS = [
    op for op in MathOperation if op.name.startswith("Sfpu") and op.name.endswith("Bw")
]
# torch's CPU kernels for these give a NaN x different results on their scalar and vectorized paths
# (hardshrink_backward: grad on one, 0 on the other), so their x leaves NaN out.
_BW_NAN_X_UNDEFINED = {
    MathOperation.SfpuHardshrinkBw,
    MathOperation.SfpuHardswishBw,
    MathOperation.SfpuHardtanhBw,
    MathOperation.SfpuSoftshrinkBw,
}


def _bw_special_operands(mathop):
    xs = [
        x
        for x in _BW_SPECIAL_X
        if not (mathop in _BW_NAN_X_UNDEFINED and math.isnan(x))
    ]
    pairs = [(x, g) for x in xs for g in _BW_SPECIAL_GRAD]
    reps = -(-MAX_TILE_ELEMENTS // len(pairs))
    pairs = (pairs * reps)[:MAX_TILE_ELEMENTS]
    x = torch.tensor([p[0] for p in pairs], dtype=torch.bfloat16)
    grad = torch.tensor([p[1] for p in pairs], dtype=torch.bfloat16)
    return x, grad


def _prepare_bw_special_stimuli(formats, input_dimensions, src0_idx, src1_idx, mathop):
    x, grad = _bw_special_operands(mathop)
    src_A, tile_cnt = _stage_binary_operands(
        x, grad, (src0_idx, src1_idx, 0), torch.bfloat16
    )
    return src_A, tile_cnt, torch.zeros_like(src_A)


def _value_class(t):
    """0 NaN, 1 infinity, 2 zero, 3 finite non-zero; and the sign of an infinity."""
    t = t.to(torch.float32)
    cls = torch.full(t.shape, 3, dtype=torch.int8)
    cls[t == 0] = 2
    cls[torch.isinf(t)] = 1
    cls[torch.isnan(t)] = 0
    return cls, torch.isinf(t) & torch.signbit(t)


def _check_bw_special_lanes(mathop, res_tensor):
    x, grad = _bw_special_operands(mathop)
    staged, _ = _stage_binary_operands(x, grad, (0, 1, 0), torch.bfloat16)
    golden = (
        get_golden_generator(BinarySFPUGolden)(
            mathop, staged, 0, 1, 0, 32, [64, 32], DataFormat.Float16_b
        )
        .flatten()[:MAX_TILE_ELEMENTS]
        .to(torch.bfloat16)
    )
    want_cls, want_neg_inf = _value_class(golden)
    have_cls, have_neg_inf = _value_class(res_tensor)
    wrong = (want_cls != have_cls) | (want_neg_inf != have_neg_inf)
    for i in torch.nonzero(wrong).flatten().tolist()[:8]:
        print(
            f"{mathop.name}(x={x[i].item()}, grad={grad[i].item()}): "
            f"want {golden[i].item()}, got {res_tensor[i].item()}"
        )
    assert not wrong.any(), f"{int(wrong.sum())} special {mathop.name} lanes differ"


@pytest.mark.quasar
@parametrize(
    mathop=_BW_MATHOPS,
    # The kernels hard-code x in Dest tile 0, grad in tile 1 and the result over x.
    tile_indices=runtime([(0, 1, 0)]),
)
def test_eltwise_binary_sfpu_bw_specials_quasar(mathop, tile_indices):
    """The fused BF16 backward kernels on +-0, +-inf and NaN operands (bf16, 16-bit Dest)."""
    formats = InputOutputFormat(DataFormat.Float16_b, DataFormat.Float16_b)
    _run_sfpu_binary_llk_golden(
        formats,
        DestAccumulation.No,
        tile_indices,
        mathop,
        prepare_stimuli=_prepare_bw_special_stimuli,
        post_check=lambda res: _check_bw_special_lanes(mathop, res),
        format_variant=resolve_quasar_sfpu_variant(
            MathOperation.SfpuElwadd,
            formats,
            DestAccumulation.No,
            unpack_to_dest=False,
        ),
    )


# Tiles narrower than 32x32: 2x32, the tile production Quasar models run, 1x32 (one-row faces) and the
# one-face 16x16. ADD and MUL on the Float16_b FPU datacopy route; Quasar unpack-to-dest stages 32x32 tiles
# only. 32x16 is not swept: the kernel's TensorShape maps two faces to 16x32.
TILE_SIZE_SWEEP = dict(
    formats=input_output_formats([DataFormat.Float16_b], same=True),
    dest_acc=[DestAccumulation.No],
    mathop=[MathOperation.SfpuElwadd, MathOperation.SfpuElwmul],
    tile_dimensions=[(16, 16), (1, 32), (2, 32)],
)


@pytest.mark.quasar
@parametrize(
    **TILE_SIZE_SWEEP,
    tile_indices=runtime(_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_tile_sizes_quasar(
    formats,
    dest_acc,
    mathop,
    tile_dimensions,
    tile_indices,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Binary SFPU ADD and MUL on tiles narrower than 32x32 (TILE_SIZE_SWEEP)."""
    format_variant = resolve_quasar_sfpu_variant(
        MathOperation.SfpuElwadd, formats, dest_acc, unpack_to_dest=False
    )
    assert (
        format_variant is not None
    ), f"no Quasar SFPU datacopy route for {formats} dest_acc={dest_acc}"
    _run_sfpu_binary_llk_golden(
        formats,
        dest_acc,
        tile_indices,
        mathop,
        prepare_stimuli=lambda f, dims, s0, s1, op: _prepare_float_stimuli(
            f, dims, s0, s1, op, tile_dimensions=tile_dimensions
        ),
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        format_variant=format_variant,
        tile_dimensions=tile_dimensions,
    )


# add_binary_tile reaches the kernel through calculate_sfpu_binary (HW-implied Dest format). The float sweep
# above runs ADD through the Dest op type with an explicit layout, so this keeps that entry covered.
# Perf ids time this kernel, so the axes are FLOAT_SWEEP's, which the perf float ids use: every (format, Dest mode)
# a perf id times has a golden-checked run here.
@pytest.mark.quasar
@parametrize(
    mathop=[MathOperation.SfpuElwadd],
    formats=FLOAT_SWEEP["formats"],
    dest_acc=FLOAT_SWEEP["dest_acc"],
)
def test_add_compute_api_kernel_quasar(mathop, formats, dest_acc):
    """Float ADD through calculate_sfpu_binary, the kernel add_binary_tile calls, on every format and Dest mode the perf ids time."""
    format_variant = resolve_quasar_sfpu_variant(mathop, formats, dest_acc)
    assert (
        format_variant is not None
    ), f"no Quasar SFPU route for {formats} dest_acc={dest_acc}"
    _run_sfpu_binary_llk_golden(
        formats,
        dest_acc,
        DEFAULT_SFPU_BINARY_TILE_INDICES,
        mathop,
        prepare_stimuli=_prepare_float_stimuli,
        format_variant=format_variant,
        compute_api_kernels=True,
    )


# The tile-size perf ids time ADD through calculate_sfpu_binary as well, so it gets a golden check on those tiles.
@pytest.mark.quasar
@parametrize(
    formats=TILE_SIZE_SWEEP["formats"],
    dest_acc=TILE_SIZE_SWEEP["dest_acc"],
    tile_dimensions=TILE_SIZE_SWEEP["tile_dimensions"],
)
def test_add_compute_api_kernel_tile_sizes_quasar(formats, dest_acc, tile_dimensions):
    """Float ADD through calculate_sfpu_binary on the tiles narrower than 32x32 the tile-size perf ids time."""
    format_variant = resolve_quasar_sfpu_variant(
        MathOperation.SfpuElwadd, formats, dest_acc, unpack_to_dest=False
    )
    assert (
        format_variant is not None
    ), f"no Quasar SFPU datacopy route for {formats} dest_acc={dest_acc}"
    _run_sfpu_binary_llk_golden(
        formats,
        dest_acc,
        DEFAULT_SFPU_BINARY_TILE_INDICES,
        MathOperation.SfpuElwadd,
        prepare_stimuli=lambda f, dims, s0, s1, op: _prepare_float_stimuli(
            f, dims, s0, s1, op, tile_dimensions=tile_dimensions
        ),
        format_variant=format_variant,
        compute_api_kernels=True,
        tile_dimensions=tile_dimensions,
    )


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Int32], same=True),
    dest_acc=[DestAccumulation.Yes],
    sign_magnitude=[False, True],
)
def test_add_int_compute_api_kernel_quasar(formats, dest_acc, sign_magnitude):
    """Int32 ADD through calculate_add_int, the kernel add_int_tile calls."""
    _run_sfpu_binary_llk_golden(
        formats,
        dest_acc,
        DEFAULT_SFPU_BINARY_TILE_INDICES,
        MathOperation.SfpuElwadd,
        prepare_stimuli=lambda f, dims, s0, s1, op: _prepare_int_stimuli(
            f, dims, s0, s1, op, None
        ),
        sign_magnitude=sign_magnitude,
        compute_api_kernels=True,
    )


@pytest.mark.quasar
def test_add_compute_api_kernel_bf16_rne_quasar():
    """Float ADD through calculate_sfpu_binary with NearestEven rounding on bfloat16 inputs, as the bf16_rne perf id times it."""
    formats = InputOutputFormat(
        input_format=DataFormat.Float16_b, output_format=DataFormat.Float16_b
    )
    _run_sfpu_binary_llk_golden(
        formats,
        DestAccumulation.No,
        DEFAULT_SFPU_BINARY_TILE_INDICES,
        MathOperation.SfpuElwadd,
        prepare_stimuli=_prepare_float_stimuli,
        dst_rounding_mode=DstRoundingMode.NearestEven,
        # Bit-exact, as in test_eltwise_binary_sfpu_bf16_rne_quasar.
        max_ulp=0,
        compute_api_kernels=True,
    )


# ===========================================================================
# logsigmoid(x), x in tile src0 and exp(-x) in tile src1.
# ===========================================================================
# The kernel has three regions: x <= -4 passes x through, -4 < x <= 4 evaluates a polynomial
# whose top coefficients logsigmoid_init programs, x > 4 returns -exp(-x) from the second operand.
_LOGSIGMOID_KNEE = 4.0
_LOGSIGMOID_RANGE = 8.0
# Absolute bounds, about twice the kernel's own error. Up to the upper knee that is the passthrough
# (logsigmoid(-4) is -4.018, returned as -4) and the polynomial fit, both near 0.02; past it the
# result is -exp(-x), within 2e-4 of the reference.
_LOGSIGMOID_ATOL = 0.04
_LOGSIGMOID_TAIL_ATOL = 0.0005


def _logsigmoid_knee_points(data_format):
    """+-4 and the representable values either side of each, in *data_format*."""
    torch_format = format_dict[data_format]
    knee = torch.tensor([_LOGSIGMOID_KNEE], dtype=torch.float32)
    if data_format == DataFormat.Float32:
        below = torch.nextafter(knee, torch.tensor([0.0]))
        above = torch.nextafter(knee, torch.tensor([_LOGSIGMOID_RANGE]))
    else:
        # bfloat16 keeps 7 mantissa bits: one step is 2**-6 in [2, 4) and 2**-5 in [4, 8).
        below, above = knee - 2.0**-6, knee + 2.0**-5
    points = torch.cat([below, knee, above])
    return torch.cat([points, -points]).to(torch_format)


def _prepare_logsigmoid_stimuli(formats, input_dimensions, src0_idx, src1_idx, mathop):
    """x sweeps [-8, 8] with the knee points planted in every face; the second operand is exp(-x)."""
    torch_format = format_dict[formats.input_format]
    x = torch.linspace(-_LOGSIGMOID_RANGE, _LOGSIGMOID_RANGE, MAX_TILE_ELEMENTS)
    # The tile is laid out face by face, so striding by a prime spreads each region over all faces.
    x = x[(torch.arange(MAX_TILE_ELEMENTS) * 389) % MAX_TILE_ELEMENTS].to(torch_format)
    knees = _logsigmoid_knee_points(formats.input_format)
    face_elems = MAX_TILE_ELEMENTS // MAX_NUM_FACES
    for face in range(MAX_NUM_FACES):
        start = face * face_elems + 5 * face
        x[start : start + len(knees)] = knees
    exp_neg_x = torch.exp(-x.to(torch.float32)).to(torch_format)
    src_A, tile_cnt = _stage_binary_operands(
        x, exp_neg_x, (src0_idx, src1_idx, 0), torch_format
    )
    return src_A, tile_cnt, torch.zeros_like(src_A)


@pytest.mark.quasar
@parametrize(
    **FLOAT_VARIANT_SWEEP,
    tile_indices=runtime(_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_logsigmoid_quasar(
    formats,
    dest_acc,
    tile_indices,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Binary SFPU logsigmoid across its three regions and both knees."""
    mathop = MathOperation.SfpuLogsigmoid
    format_variant = resolve_quasar_sfpu_variant(
        MathOperation.SfpuElwadd, formats, dest_acc
    )
    assert (
        format_variant is not None
    ), f"no Quasar SFPU route for {formats} dest_acc={dest_acc}"
    src0_idx, src1_idx, _ = tile_indices
    x = _prepare_logsigmoid_stimuli(formats, None, src0_idx, src1_idx, mathop)[0][
        src0_idx * MAX_TILE_ELEMENTS : (src0_idx + 1) * MAX_TILE_ELEMENTS
    ].to(torch.float64)
    for region in (
        x <= -_LOGSIGMOID_KNEE,
        (x > -_LOGSIGMOID_KNEE) & (x <= _LOGSIGMOID_KNEE),
        x > _LOGSIGMOID_KNEE,
    ):
        assert bool(region.any()), "logsigmoid stimulus misses a kernel region"

    def _check_every_region(res_tensor):
        # The suite tolerance is 5% of the result plus 0.05, wider than the polynomial tail
        # logsigmoid_init programs (0.2 at the knees); hold every lane to the kernel's own error.
        error = (res_tensor.to(torch.float64) - torch.nn.functional.logsigmoid(x)).abs()
        bound = torch.where(
            x > _LOGSIGMOID_KNEE, _LOGSIGMOID_TAIL_ATOL, _LOGSIGMOID_ATOL
        )
        worst = int((error - bound).argmax())
        assert error[worst] <= bound[worst], (
            f"logsigmoid({x[worst].item()}) = {res_tensor[worst].item()}, "
            f"{error[worst].item():.3e} from the reference"
        )

    _run_sfpu_binary_llk_golden(
        formats,
        dest_acc,
        tile_indices,
        mathop,
        prepare_stimuli=_prepare_logsigmoid_stimuli,
        post_check=_check_every_region,
        format_variant=format_variant,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


# The float routes above plus the FPU datacopy routes their dedup drops for Unpack-to-Dest.
_DEST_DEPTH_FLOAT_VARIANTS = _FLOAT_VARIANTS + quasar_sfpu_fpu_route_variants(
    input_output_formats([DataFormat.Float16_b, DataFormat.Float32], same=True),
)


@pytest.mark.quasar
@parametrize(
    format_variant=_DEST_DEPTH_FLOAT_VARIANTS,
    mathop=[MathOperation.SfpuElwadd, MathOperation.SfpuElwmul],
    num_blocks=runtime(list(DEST_DEPTH_BLOCK_COUNTS)),
)
def test_eltwise_binary_sfpu_dest_depth_quasar(format_variant, mathop, num_blocks):
    """4 and 8 operand sets, each staged, combined and packed in its own Dest section."""
    _run_sfpu_binary_llk_golden(
        format_variant.formats,
        format_variant.dest_acc,
        DEFAULT_SFPU_BINARY_TILE_INDICES,
        mathop,
        prepare_stimuli=_prepare_float_stimuli,
        format_variant=format_variant,
        num_blocks=num_blocks,
    )


# ===========================================================================
# Broadcast float ops (add, sub, mul) with src1 col 0 (COL) or row 0 (ROW).
# ===========================================================================
BCAST_SWEEP = dict(
    formats=unique_quasar_sfpu_formats(_BCAST_ROUTE_VARIANTS),
    dest_acc=lambda formats: quasar_sfpu_dest_acc_modes(_BCAST_ROUTE_VARIANTS, formats),
    unpack_to_dest=lambda formats, dest_acc: _quasar_sfpu_unpack_to_dest_modes(
        _BCAST_ROUTE_VARIANTS, formats, dest_acc
    ),
    mathop=[
        MathOperation.SfpuElwadd,
        MathOperation.SfpuElwsub,
        MathOperation.SfpuElwmul,
    ],
    sfpu_bcast_dim=[BroadcastType.Column, BroadcastType.Row],
)
# (0, 1, 1): the result overwrites the bcast tile, so bcast loads must precede the
# band's store. Two layouts keep the matrix under 100 cases.
_BCAST_TILE_INDEX_VARIANTS = [(2, 3, 0), (0, 1, 1)]
_BCAST_SPECIALS = [float("inf"), float("-inf"), float("nan")]
_BCAST_NEG_ZERO_STRIDE = 4


def _inject_bcast_specials(src_A, src0_idx, src1_idx, sfpu_bcast_dim):
    """Fill the cells the broadcast ignores with Inf/NaN (must not leak) and put
    -0.0 at bcast x data crossings, where ADD must return -0.0."""
    flat = src_A.flatten().clone()
    base = src1_idx * MAX_TILE_ELEMENTS
    data_base = src0_idx * MAX_TILE_ELEMENTS
    face_elems = 16 * 16
    for face in range(MAX_NUM_FACES):
        for r in range(16):
            for c in range(16):
                tile_r = (face // 2) * 16 + r
                tile_c = (face % 2) * 16 + c
                is_col = sfpu_bcast_dim == BroadcastType.Column
                ignored = tile_c != 0 if is_col else tile_r != 0
                offset = face * face_elems + r * 16 + c
                if (tile_c if is_col else tile_r) % _BCAST_NEG_ZERO_STRIDE == 1:
                    flat[data_base + offset] = -0.0
                idx = base + offset
                if ignored:
                    flat[idx] = _BCAST_SPECIALS[
                        (tile_r + tile_c) % len(_BCAST_SPECIALS)
                    ]
                elif (tile_r + tile_c) % _BCAST_NEG_ZERO_STRIDE == 1:
                    flat[idx] = -0.0
    return flat.reshape(src_A.shape)


@pytest.mark.quasar
@parametrize(
    **BCAST_SWEEP,
    tile_indices=runtime(_BCAST_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_bcast_quasar(
    formats,
    dest_acc,
    unpack_to_dest,
    mathop,
    sfpu_bcast_dim,
    tile_indices,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Binary SFPU float ADD / SUB / MUL with src1 column or row broadcast."""
    format_variant = resolve_quasar_sfpu_variant(
        MathOperation.SfpuElwadd, formats, dest_acc, unpack_to_dest=unpack_to_dest
    )
    assert (
        format_variant is not None
    ), f"no Quasar SFPU route for {formats} dest_acc={dest_acc}"

    def prepare_stimuli(formats, input_dimensions, src0_idx, src1_idx, mathop):
        src_A, tile_cnt_A, src_B = _prepare_float_stimuli(
            formats, input_dimensions, src0_idx, src1_idx, mathop
        )
        src_A = _inject_bcast_specials(src_A, src0_idx, src1_idx, sfpu_bcast_dim)
        return src_A, tile_cnt_A, src_B

    _run_sfpu_binary_llk_golden(
        format_variant.formats,
        format_variant.dest_acc,
        tile_indices,
        mathop,
        prepare_stimuli=prepare_stimuli,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
        format_variant=format_variant,
        sfpu_bcast_dim=sfpu_bcast_dim,
    )


BF16_RNE_SWEEP = dict(
    mathop=[
        MathOperation.SfpuElwadd,
        MathOperation.SfpuElwsub,
        MathOperation.SfpuElwrsub,
    ],
    # Unpack-to-Dest, and the FPU datacopy route a kernel with an FPU op before the SFPU takes.
    unpack_to_dest=[True, False],
)


@pytest.mark.quasar
@parametrize(
    **BF16_RNE_SWEEP,
    tile_indices=runtime(_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_bf16_rne_quasar(
    mathop,
    unpack_to_dest,
    tile_indices,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Binary SFPU ADD/SUB/RSUB with NearestEven rounding on bfloat16 inputs.

    RNE narrowing only applies when DEST holds bf16 (fp32 dest accumulation
    disabled), so this test is scoped to Float16_b with DestAccumulation.No.
    """
    formats = InputOutputFormat(
        input_format=DataFormat.Float16_b, output_format=DataFormat.Float16_b
    )
    # Unpack-to-Dest keeps the harness's default format inference.
    format_variant = None
    if not unpack_to_dest:
        format_variant = resolve_quasar_sfpu_variant(
            mathop, formats, DestAccumulation.No, unpack_to_dest=False
        )
        assert format_variant is not None, f"no Quasar FPU route for {formats}"
    _run_sfpu_binary_llk_golden(
        formats,
        DestAccumulation.No,
        tile_indices,
        mathop,
        prepare_stimuli=_prepare_float_stimuli,
        format_variant=format_variant,
        dst_rounding_mode=DstRoundingMode.NearestEven,
        # Bit-exact: the golden rounds to nearest-even, and a tolerance would also pass truncation.
        max_ulp=0,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


# ===========================================================================
# add_top_row — adds the top four rows of faces 0 and 1 (the tile's top four rows) of two
# tiles; the rest of the result tile keeps what Dest held. Float32 and Int32, both with a
# 32-bit Dest. The golden models the same Dest rows as on Blackhole.
# ===========================================================================
# Shared with perf_eltwise_binary_sfpu_quasar.py.
ADD_TOP_ROW_FORMATS = [DataFormat.Float32, DataFormat.Int32]


@pytest.mark.quasar
@parametrize(
    data_format=ADD_TOP_ROW_FORMATS,
    tile_indices=runtime(_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_add_top_row_quasar(
    data_format,
    tile_indices,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Binary SFPU add_top_row, Float32 and Int32."""
    formats = InputOutputFormat(input_format=data_format, output_format=data_format)
    if data_format == DataFormat.Int32:
        prepare_stimuli = lambda f, dims, s0, s1, op: _prepare_int_stimuli(
            f, dims, s0, s1, op, None
        )
    else:
        prepare_stimuli = _prepare_float_stimuli
    _run_sfpu_binary_llk_golden(
        formats,
        DestAccumulation.Yes,
        tile_indices,
        MathOperation.SfpuAddTopRow,
        prepare_stimuli=prepare_stimuli,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


# ===========================================================================
# Float fmod(a, b): a - trunc(a / b) * b on the magnitudes, the sign of a applied once.
# ===========================================================================
# The kernel estimates trunc(a / b) through a reciprocal and then corrects a remainder that
# landed outside [0, |b|): one step down, up to two steps up. Every stimulus below is exact in
# fp32 and in bfloat16, so the reference is the exact fmod and the bound is one output step.
_FMOD_LANES_PER_CASE = MAX_TILE_ELEMENTS // 8
# Divisors of the large-quotient lanes: not powers of two, so their reciprocal is inexact.
_FMOD_LARGE_QUOTIENT_DIVISORS = (3.0, 1.5)
# Relative to |a|, on the general lanes only.
_FMOD_GENERAL_RTOL = 2.0**-22


def _fmod_operands(data_format):
    """(a, b) for one tile: eight equal cases, every sign pairing in each."""
    torch_format = format_dict[data_format]
    gen = torch.Generator().manual_seed(65383)
    n = _FMOD_LANES_PER_CASE
    lane = torch.arange(n)
    sign_a = torch.where(lane % 2 == 0, 1.0, -1.0)
    sign_b = torch.where((lane // 2) % 2 == 0, 1.0, -1.0)

    def cast(values):
        return values.to(torch.float32).to(torch_format).to(torch.float32)

    # Divisors with a short mantissa, so k * b below is exact in either format.
    divisor = torch.tensor([0.5, 0.75, 1.5, 2.0, 3.0, 5.0, 6.0, 7.0])[lane % 8]
    multiple = (lane % 13 + 1).to(torch.float32)

    # 1. General: |a| in [0.1, 100], |b| in [0.5, 8].
    a1 = cast(torch.rand(n, generator=gen) * 99.9 + 0.1)
    b1 = cast(torch.rand(n, generator=gen) * 7.5 + 0.5)
    # 2. Exact multiples: the remainder is zero.
    a2, b2 = multiple * divisor, divisor
    # 3 / 4. One representable step below / above an exact multiple.
    below = torch.nextafter(cast(multiple * divisor), torch.tensor(0.0))
    above = torch.nextafter(cast(multiple * divisor), torch.tensor(float("inf")))
    if data_format != DataFormat.Float32:
        # bfloat16 keeps 8 significant bits: step by one unit of the 8th.
        exact = cast(multiple * divisor)
        step = 2.0 ** (torch.floor(torch.log2(exact)) - 7)
        below, above = exact - step / 2, exact + step
        below = torch.where(cast(below) == exact, exact - step, below)
    a3, b3 = cast(below), divisor
    a4, b4 = cast(above), divisor
    # 5. Quotients above 2**22, where the estimate of trunc(a / b) is one too high, and above
    # 2**24, where it is two too high and the second step up is what lands the remainder.
    b5 = torch.tensor(_FMOD_LARGE_QUOTIENT_DIVISORS)[lane % 2]
    band = torch.where((lane // 4) % 2 == 0, 22.0, 24.0)
    low = b5 * 2.0**band * 1.01
    high = b5 * 2.0 ** (band + 1) * 0.99
    a5 = cast(torch.floor(low + torch.rand(n, generator=gen) * (high - low)))
    # 6. Zero dividends, +0 and -0 (sign_a carries the sign).
    a6, b6 = torch.zeros(n), divisor
    # 7. a == b up to sign.
    a7 = cast(torch.rand(n, generator=gen) * 20 + 0.5)
    b7 = a7.clone()
    # 8. |a| < |b|: the result is a.
    b8 = cast(torch.rand(n, generator=gen) * 7.5 + 0.5)
    a8 = cast(b8 * (torch.rand(n, generator=gen) * 0.9 + 0.05))

    a = torch.cat([sign_a * v for v in (a1, a2, a3, a4, a5, a6, a7, a8)])
    b = torch.cat([sign_b * v for v in (b1, b2, b3, b4, b5, b6, b7, b8)])
    return a.to(torch_format), b.to(torch_format)


def _prepare_fmod_stimuli(formats, input_dimensions, src0_idx, src1_idx, mathop):
    a, b = _fmod_operands(formats.input_format)
    src_A, tile_cnt = _stage_binary_operands(
        a, b, (src0_idx, src1_idx, 0), format_dict[formats.input_format]
    )
    return src_A, tile_cnt, torch.zeros_like(src_A)


@pytest.mark.quasar
@parametrize(
    **FLOAT_VARIANT_SWEEP,
    tile_indices=runtime(_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_fmod_quasar(
    formats,
    dest_acc,
    tile_indices,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Binary SFPU float fmod: both operand signs, exact and near multiples, quotients above 2**22."""
    mathop = MathOperation.SfpuBinaryFmod
    format_variant = resolve_quasar_sfpu_variant(
        MathOperation.SfpuElwadd, formats, dest_acc
    )
    assert (
        format_variant is not None
    ), f"no Quasar SFPU route for {formats} dest_acc={dest_acc}"
    a, b = (v.to(torch.float64) for v in _fmod_operands(formats.input_format))
    reference = torch.fmod(a, b)

    def _check_fmod(res_tensor):
        result = res_tensor.to(torch.float64)
        # The remainder is below |b| and carries the sign of a, a zero remainder included.
        assert bool((result.abs() < b.abs()).all()), "fmod result is not below |b|"
        assert bool(
            (torch.signbit(result) == torch.signbit(a)).all()
        ), "fmod result does not carry the sign of a"
        # General lanes: the product trunc(a / b) * b rounds, so allow that in steps of a.
        general = slice(0, _FMOD_LANES_PER_CASE)
        error = (result - reference).abs()
        assert bool(
            (error[general] <= _FMOD_GENERAL_RTOL * a[general].abs()).all()
        ), f"fmod general lanes off by up to {error[general].max().item():.3e}"
        # Every other case is exact in both formats, large quotients included.
        crafted = slice(_FMOD_LANES_PER_CASE, None)
        worst = int(error[crafted].argmax()) + _FMOD_LANES_PER_CASE
        assert error[worst] == 0, (
            f"fmod({a[worst].item()}, {b[worst].item()}) = {result[worst].item()}, "
            f"expected {reference[worst].item()}"
        )

    _run_sfpu_binary_llk_golden(
        formats,
        dest_acc,
        tile_indices,
        mathop,
        prepare_stimuli=_prepare_fmod_stimuli,
        post_check=_check_fmod,
        format_variant=format_variant,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


# ===========================================================================
# mask / mask_posinf: data (tile src0) is zeroed / set to +inf wherever the mask (the next
# tile) is zero, in place. The kernels hard-code that layout, so it is the only one swept.
# ===========================================================================
MASK_SWEEP = dict(
    **FLOAT_VARIANT_SWEEP,
    mathop=[MathOperation.SfpuMask, MathOperation.SfpuMaskPosinf],
)
_MASK_TILE_INDICES = (0, 1, 0)
# Every fourth mask lane is zero; the rest are +-[0.5, 2], both signs.
_MASK_ZERO_STRIDE = 4


def _prepare_mask_stimuli(formats, input_dimensions, src0_idx, src1_idx, mathop):
    torch_format = format_dict[formats.input_format]
    data = ((torch.rand(MAX_TILE_ELEMENTS) - 0.5) * 500.0).to(torch_format)
    mask = _signed_magnitude_floor(torch.rand(MAX_TILE_ELEMENTS), 4.0, 0.5)
    mask[torch.arange(MAX_TILE_ELEMENTS) % _MASK_ZERO_STRIDE == 0] = 0.0
    src_A, tile_cnt = _stage_binary_operands(
        data, mask.to(torch_format), (src0_idx, src1_idx, 0), torch_format
    )
    return src_A, tile_cnt, torch.zeros_like(src_A)


@pytest.mark.quasar
@parametrize(**MASK_SWEEP)
def test_eltwise_binary_sfpu_mask_quasar(
    formats,
    dest_acc,
    mathop,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Binary SFPU mask and mask_posinf, in place over tile 0 with the mask in tile 1."""
    format_variant = resolve_quasar_sfpu_variant(
        MathOperation.SfpuElwadd, formats, dest_acc
    )
    assert (
        format_variant is not None
    ), f"no Quasar SFPU route for {formats} dest_acc={dest_acc}"
    _run_sfpu_binary_llk_golden(
        formats,
        dest_acc,
        _MASK_TILE_INDICES,
        mathop,
        prepare_stimuli=_prepare_mask_stimuli,
        format_variant=format_variant,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


# ===========================================================================
# Family 3 — max / min (float + Int32). Ported from test_binary_max_min_quasar.py.
# Layout in0=Dest[0], in1=Dest[1], out=Dest[2]; dual unpack path; torch golden.
# ===========================================================================
SFPU_BINARY_MAX_MIN_FLOAT_FORMATS = input_output_formats(
    [
        DataFormat.Float16_b,
        DataFormat.Float32,
    ],
)
SFPU_BINARY_MAX_MIN_INT32_FORMATS = input_output_formats([DataFormat.Int32], same=True)


def prepare_binary_max_min_inputs(src_A, src_B, input_format, output_format):
    """Two safe-range inputs for max/min (result == one operand verbatim)."""
    torch_fmt = format_dict[input_format]

    if not torch_fmt.is_floating_point:
        iinfo = torch.iinfo(torch_fmt)
        in0 = torch.clamp(src_A, iinfo.min, iinfo.max).to(torch_fmt).to(torch.float32)
        in1 = torch.clamp(src_B, iinfo.min, iinfo.max).to(torch_fmt).to(torch.float32)
        return in0, in1

    cap = min(format_elem_max(input_format), format_elem_max(output_format))
    min_mag, max_mag = compute_safe_input_magnitude_range(
        input_format, output_format, input_magnitude_cap=cap, output_magnitude_cap=cap
    )
    in0 = apply_log_uniform_magnitudes(
        src_A,
        min_magnitude=min_mag,
        max_magnitude=max_mag,
        cast_to_format=input_format,
        sign_source=src_A,
    )
    in1 = apply_log_uniform_magnitudes(
        src_B,
        min_magnitude=min_mag,
        max_magnitude=max_mag,
        cast_to_format=input_format,
        sign_source=src_B,
    )
    return in0, in1


MAX_MIN_FLAT_NAMES = ("formats", "dest_acc", "mathop", "input_dimensions")
MAX_MIN_FLOAT_FLAT_NAMES = MAX_MIN_FLAT_NAMES + ("unpack_to_dest", "vector_mode")
_MAX_MIN_INPUT_DIMENSIONS = [[32, 32]]
# The whole tile, and the left face column (faces 0 and 2) the Quasar SDPA running max takes.
_MAX_MIN_VECTOR_MODES = [VectorMode.RC, VectorMode.C]
# Faces each vector mode covers; the others keep what the output Dest tile held.
_VECTOR_MODE_FACES = {
    VectorMode.RC: (0, 1, 2, 3),
    VectorMode.C: (0, 2),
}


def _generate_max_min_combinations(
    formats_list: List[InputOutputFormat],
    mathops,
    *,
    fpu_route_input_formats=(),
    vector_modes=None,
):
    """Generate (formats, dest_acc, mathop, input_dimensions) for each resolved max/min route,
    extended with (unpack_to_dest, vector_mode) when *vector_modes* is given.

    Every route, as in the float sweep: Float32 -> Float16_b with a 32-bit Dest is not folded
    into Float32 -> Float32, because WH/BH time it. fp32 unpacked into a 16-bit Dest is left out
    (ttsim does not implement it).
    """
    return [
        (variant.formats, variant.dest_acc, mathop, input_dimensions)
        + (() if vector_modes is None else (variant.unpack_to_dest, vector_mode))
        for variant in generate_quasar_sfpu_format_variants(
            MathOperation.SfpuBinaryMax,
            formats_list,
            full_format_route_sweep=True,
            fpu_route_input_formats=fpu_route_input_formats,
        )
        if not variant.unpacks_fp32_into_16bit_dest
        for mathop in mathops
        for input_dimensions in _MAX_MIN_INPUT_DIMENSIONS
        for vector_mode in (vector_modes or [None])
    ]


MAX_MIN_FLOAT_SWEEP = flat_axes(
    MAX_MIN_FLOAT_FLAT_NAMES,
    _generate_max_min_combinations(
        SFPU_BINARY_MAX_MIN_FLOAT_FORMATS,
        [MathOperation.SfpuBinaryMax, MathOperation.SfpuBinaryMin],
        fpu_route_input_formats=_FPU_ROUTE_INPUT_FORMATS,
        vector_modes=_MAX_MIN_VECTOR_MODES,
    ),
)
MAX_MIN_INT32_SWEEP = flat_axes(
    MAX_MIN_FLAT_NAMES,
    _generate_max_min_combinations(
        SFPU_BINARY_MAX_MIN_INT32_FORMATS,
        [MathOperation.SfpuMaxInt32, MathOperation.SfpuMinInt32],
    ),
)


def _run_max_min(
    formats,
    dest_acc,
    mathop,
    input_dimensions,
    spec,
    tile_indices,
    is_int,
    *,
    unpack_to_dest=None,
    vector_mode=VectorMode.RC,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    format_variant = resolve_quasar_sfpu_variant(
        MathOperation.SfpuBinaryMax, formats, dest_acc, unpack_to_dest=unpack_to_dest
    )
    assert (
        format_variant is not None
    ), f"no Quasar SFPU route for {formats} dest_acc={dest_acc}"
    is_max_op = mathop in (MathOperation.SfpuBinaryMax, MathOperation.SfpuMaxInt32)
    src0_idx, src1_idx, dst_idx = tile_indices
    num_faces = MAX_NUM_FACES

    src_A, tile_cnt_A, src_B, _ = generate_stimuli(
        stimuli_format_A=formats.input_format,
        input_dimensions_A=input_dimensions,
        stimuli_format_B=formats.input_format,
        input_dimensions_B=input_dimensions,
        spec_A=spec,
        spec_B=spec,
    )

    in0, in1 = prepare_binary_max_min_inputs(
        src_A, src_B, formats.input_format, formats.output_format
    )
    output_torch_fmt = format_dict[formats.output_format]

    if is_int:
        in0_int = in0.to(torch.int32)
        in1_int = in1.to(torch.int32)
        golden_int = (
            torch.maximum(in0_int, in1_int)
            if is_max_op
            else torch.minimum(in0_int, in1_int)
        )
        golden_tensor = golden_int.to(torch.float32)
        buffer_A_combined, tile_cnt = _stage_binary_operands(
            in0_int, in1_int, tile_indices, torch.int32
        )
        buffer_B_dummy = in1_int
    else:
        torch_fmt = format_dict[formats.input_format]
        in0 = in0.to(torch_fmt)
        in1 = in1.to(torch_fmt)
        in0_f32 = in0.to(torch.float32)
        in1_f32 = in1.to(torch.float32)
        golden_f32 = (
            torch.maximum(in0_f32, in1_f32)
            if is_max_op
            else torch.minimum(in0_f32, in1_f32)
        )
        golden_tensor = golden_f32.to(output_torch_fmt)
        buffer_A_combined, tile_cnt = _stage_binary_operands(
            in0, in1, tile_indices, in0.dtype
        )
        buffer_B_dummy = in1

    # Faces the vector mode skips keep the staged output tile (an operand when it aliases one).
    face_elems = MAX_TILE_ELEMENTS // MAX_NUM_FACES
    staged_dst = buffer_A_combined[
        dst_idx * MAX_TILE_ELEMENTS : (dst_idx + 1) * MAX_TILE_ELEMENTS
    ].to(golden_tensor.dtype)
    golden_tensor = golden_tensor.clone()
    for face in range(MAX_NUM_FACES):
        if face not in _VECTOR_MODE_FACES[vector_mode]:
            face_slice = slice(face * face_elems, (face + 1) * face_elems)
            golden_tensor[face_slice] = staged_dst[face_slice]

    unpack_to_dest = format_variant.unpack_to_dest

    if is_perf and perf_report is None:
        raise ValueError("perf_report must be provided when is_perf=True")

    test_config_kwargs = {
        "test_name": _CPP_SOURCE,
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_OP(mathop=mathop),
            APPROX_MODE(),
            DATA_COPY_TYPE(DataCopyType.A2D),
            UNPACKER_ENGINE_SEL(
                UnpackerEngine.UnpDest if unpack_to_dest else UnpackerEngine.UnpA
            ),
            DEST_SYNC(),
            # 2's-complement datapath (default); only the quant family reads this.
            SIGN_MAGNITUDE_FORMAT(False),
            SFPU_DST_ROUNDING_MODE(),
            # The shared unary-SFPU dispatch in sfpu_operations_quasar.h has a typecast
            # branch that references the non-dependent globals TYPECAST_IN_FORMAT /
            # TYPECAST_OUT_FORMAT, so every build that includes it must define them.
            TYPECAST_FORMATS(),
            SFPU_BCAST_DIM(BroadcastType.None_),
            VECTOR_MODE(vector_mode),
            compile_only(SFPU_DST_TILE_SHAPE()),
        ],
        "runtimes": [
            TILE_COUNT(tile_cnt),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(),
            DEST_INDEX(0),
            SFPU_TILE_INDICES(src0_idx, src1_idx, dst_idx),
            ZERO_POINT(0),
        ],
        "variant_stimuli": StimuliConfig(
            buffer_A_combined,
            formats.input_format,
            buffer_B_dummy,  # dummy buffer_B (unused by kernel)
            formats.input_format,
            formats.output_format,
            tile_count_A=tile_cnt,
            tile_count_B=1,
            tile_count_res=1,
            num_faces=num_faces,
            sfpu=True,
        ),
        "unpack_to_dest": unpack_to_dest,
        "dest_acc": dest_acc,
    }
    test_config_kwargs["templates"] += op_types_templates()

    if is_perf:
        # Compile-only. Max/min call the same SFPU kernel with or without it; it is set only so every perf
        # build has the same define set, not to change the kernel.
        test_config_kwargs["templates"].append(
            compile_only(SFPU_COMPUTE_API_KERNELS(True))
        )

    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )
    format_variant.apply_formats(configuration.formats_config)
    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result
    assert len(res_from_L1) == len(golden_tensor)
    res_tensor = torch.tensor(res_from_L1, dtype=output_torch_fmt)
    assert passed_test(golden_tensor, res_tensor, formats.output_format), (
        f"max/min failed for {mathop.name}, "
        f"format={formats.input_format}->{formats.output_format}, dest_acc={dest_acc}, "
        f"vector_mode={vector_mode.name}"
    )


@pytest.mark.quasar
@parametrize(
    **MAX_MIN_FLOAT_SWEEP,
    tile_indices=runtime(_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_max_min_float_quasar(
    formats,
    dest_acc,
    mathop,
    input_dimensions,
    unpack_to_dest,
    vector_mode,
    tile_indices,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Binary SFPU max/min on every Quasar float route except fp32 unpacked into a 16-bit Dest,
    over the whole tile (RC) and the left face column (C)."""
    spec = StimuliSpec.uniform(low=-0.9, high=1.1)
    _run_max_min(
        formats,
        dest_acc,
        mathop,
        input_dimensions,
        spec,
        tile_indices,
        is_int=False,
        unpack_to_dest=unpack_to_dest,
        vector_mode=vector_mode,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


@pytest.mark.quasar
@parametrize(
    **MAX_MIN_INT32_SWEEP,
    tile_indices=runtime(_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_max_min_int32_quasar(
    formats,
    dest_acc,
    mathop,
    input_dimensions,
    tile_indices,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Binary SFPU max/min (Int32)."""
    iinfo = torch.iinfo(format_dict[formats.input_format])
    spec = StimuliSpec.uniform(low=float(iinfo.min), high=float(iinfo.max - 1))
    _run_max_min(
        formats,
        dest_acc,
        mathop,
        input_dimensions,
        spec,
        tile_indices,
        is_int=True,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


# ===========================================================================
# Family 4 — quant / requant / dequant. Mixed int/float operands with a runtime
# fp32 zero-point. Ported from Blackhole ckernel_sfpu_quant.h.
#
#   quant:   out_int32 = clamp(round(A_fp32 * scale_fp32) + zp, -128, 127)
#   requant: out_int32 = clamp(round(int32_to_fp32(A) * scale_fp32 + zp), -128, 127)
#   dequant: out_fp32  = (int32_to_fp32(A) - zp) * scale_fp32
#
# Operand A and the fp32 scale B are both staged into buffer_A as raw 32-bit words
# (Int32 tag, twos_complement=True => identity bit copy). The unpack-to-dest path
# moves the raw 32 bits into Dest unchanged; the kernel re-interprets each operand
# via its explicit per-operand SFPLOAD sfpmem mode (FP32 vs INT32). The packer
# format is set per op (Int32 for quant/requant, Float32 for dequant) by patching
# the inferred FormatConfig, since input and output formats differ.
# ===========================================================================
# The binary SFPU params wrapper calls the kernel once per face (4 faces); each
# call runs ITERATIONS=8 unrolled rows, covering the whole 1024-element dst tile.
_PROCESSED_ELEMS = MAX_TILE_ELEMENTS

# The round and the SFPSWAP clamp both run in two's complement, so the full int8 range is
# representable; SIGN_MAGNITUDE_FORMAT only picks how the result is stored in Dest.
_QUANT_INT8_MIN = -128
_QUANT_INT8_MAX = 127

# Pinned lanes per tile (two per face) that discriminate the SFPCAST SM<->2's-comp mod1 values.
_QUANT_PINNED_LANES = 8
# Rounder input on the pinned lanes: a negative whose magnitude rounds to zero, so the round has to
# give +0 and not sign-magnitude -0 (0x80000000). Quant adds its zero point after, landing on 3.
_QUANT_NEG_ZERO_PROD = -0.25


_QUANT_OPS = [
    MathOperation.SfpuQuant,
    MathOperation.SfpuRequant,
    MathOperation.SfpuDequant,
]

QUANT_SWEEP = dict(
    mathop=_QUANT_OPS,
    sign_magnitude=[False, True],
)


def _run_quant(
    mathop,
    tile_indices,
    sign_magnitude=False,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
    bcast_hifi_init=None,
):
    src0_idx, src1_idx, dst_idx = tile_indices
    dest_acc = DestAccumulation.Yes  # all quant endpoints are 32-bit
    num_faces = MAX_NUM_FACES

    is_dequant = mathop == MathOperation.SfpuDequant
    a_is_int = mathop in (MathOperation.SfpuRequant, MathOperation.SfpuDequant)
    output_format = DataFormat.Float32 if is_dequant else DataFormat.Int32

    # ---- stimuli (one tile's worth of active datums) ----
    n = MAX_TILE_ELEMENTS

    # Scale: small positive fp32 so the quantized magnitudes stay inside [-128,127].
    scale = torch.rand(n, dtype=torch.float32) * 0.04 + 0.01  # [0.01, 0.05)
    # Zero-point: a small fp32 offset.
    zero_point = 3.0

    # Pinned lanes: SFPCAST Mod1 2 and Mod1 3 differ only at 0x80000000. Even entries of `pinned`
    # put _QUANT_NEG_ZERO_PROD on the rounder input; odd entries hold INT32_MIN (2's-comp only).
    pinned = torch.arange(0, n, n // _QUANT_PINNED_LANES)
    neg_zero_lanes, int32_min_lanes = pinned[0::2], pinned[1::2]
    rounder_bias = 0.0 if mathop == MathOperation.SfpuQuant else zero_point
    neg_zero_a = (_QUANT_NEG_ZERO_PROD - rounder_bias) / scale[neg_zero_lanes]

    if a_is_int:
        # int32 operand A in a modest range so int*scale stays well within int8.
        a_vals = torch.randint(-2000, 2000, (n,), dtype=torch.int32)
        a_vals[neg_zero_lanes] = torch.round(neg_zero_a).to(torch.int32)
        if not sign_magnitude:
            a_vals[int32_min_lanes] = torch.iinfo(torch.int32).min
        a_float = a_vals.to(torch.float32)
        # The SIGN_MAGNITUDE_FORMAT path skips the 2's-comp->SM input cast, so operand
        # A must already be SMAG32; the default path expects raw 2's-complement.
        a_staged = int32_to_smag32(a_vals) if sign_magnitude else a_vals
    else:
        # fp32 operand A.
        a_float = (torch.rand(n, dtype=torch.float32) - 0.5) * 4000.0  # +/-2000
        a_float[neg_zero_lanes] = neg_zero_a
        a_vals = a_float
        a_staged = fp32_bits_as_int32(a_float)

    b_staged = fp32_bits_as_int32(scale)

    buffer_A, tile_cnt = _stage_binary_operands(
        a_staged, b_staged, tile_indices, torch.int32
    )

    # ---- golden ----
    if is_dequant:
        golden_active = (a_float - zero_point) * scale  # fp32
        golden_active = golden_active.to(torch.float32)
        out_dtype = torch.float32
    else:
        # Matching Blackhole: quant rounds the bare product and adds the zero point afterwards,
        # requant rounds the product plus the zero point. The two differ at exact halves.
        exact = a_float.double() * scale.double()
        if mathop == MathOperation.SfpuQuant:
            rounded = torch.round(exact) + zero_point
        else:
            rounded = torch.round((exact + zero_point).float().double())
        clamped = torch.clamp(rounded, _QUANT_INT8_MIN, _QUANT_INT8_MAX).to(torch.int32)
        if sign_magnitude:
            # The kernel rounds in two's complement, then casts the result back to sign-magnitude,
            # so a negative value rounding to zero gives +0 rather than sign-magnitude -0.
            golden_active = int32_to_smag32(clamped)
        else:
            golden_active = clamped
        out_dtype = torch.int32

    golden_tensor = torch.zeros(MAX_TILE_ELEMENTS, dtype=out_dtype)
    golden_tensor[:_PROCESSED_ELEMS] = golden_active[:_PROCESSED_ELEMS]

    # zero_point bits passed to the kernel init (DEQUANT negates the contract).
    zp_for_kernel = -zero_point if is_dequant else zero_point
    zp_bits = struct.unpack("<I", struct.pack("<f", zp_for_kernel))[0]

    # buffer_A is raw int32; operand B's fp32 bits ride along as int32 words.
    formats = InputOutputFormat(
        input_format=DataFormat.Int32, output_format=output_format
    )

    test_config_kwargs = {
        "test_name": _CPP_SOURCE,
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_OP(mathop=mathop),
            APPROX_MODE(),
            DATA_COPY_TYPE(DataCopyType.A2D),
            UNPACKER_ENGINE_SEL(UnpackerEngine.UnpDest),
            DEST_SYNC(),
            SIGN_MAGNITUDE_FORMAT(sign_magnitude),
            SFPU_DST_ROUNDING_MODE(),
            TYPECAST_FORMATS(),
            SFPU_BCAST_DIM(BroadcastType.None_),
            VECTOR_MODE(),
            compile_only(SFPU_DST_TILE_SHAPE()),
        ]
        + (
            [compile_only(ELTWISE_BCAST_HIFI_INIT(bcast_hifi_init))]
            if bcast_hifi_init
            else []
        ),
        "runtimes": [
            TILE_COUNT(tile_cnt),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(),
            DEST_INDEX(0),
            SFPU_TILE_INDICES(src0_idx, src1_idx, dst_idx),
            ZERO_POINT(zp_bits),
        ],
        "variant_stimuli": StimuliConfig(
            buffer_A,
            DataFormat.Int32,
            buffer_A[:MAX_TILE_ELEMENTS],  # dummy buffer_B (unused by kernel)
            DataFormat.Int32,
            output_format,
            tile_count_A=tile_cnt,
            tile_count_B=1,
            tile_count_res=1,
            num_faces=num_faces,
            twos_complement=True,  # raw 32-bit identity staging
        ),
        "unpack_to_dest": True,
        "dest_acc": dest_acc,
    }
    test_config_kwargs["templates"] += op_types_templates()
    if is_perf:
        # Compile-only. Quant calls the same SFPU kernel with or without it; it is set only so every perf
        # build has the same define set, not to change the kernel.
        test_config_kwargs["templates"].append(
            compile_only(SFPU_COMPUTE_API_KERNELS(True))
        )
    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )

    # Packer reads the SFPU result tile from Dest. For dequant the result is fp32;
    # for quant/requant it is int32. Format inference ties pack_src to the
    # (Int32) input format, so override it to match the actual output datum width.
    fc = configuration.formats_config[0]
    fc.pack_src = output_format
    fc.pack_dst = output_format
    fc.pack_S_src = output_format
    fc.pack_S_dst = output_format

    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result
    assert len(res_from_L1) == len(golden_tensor)
    res_tensor = torch.tensor(res_from_L1, dtype=out_dtype)
    # Compare only the rows the kernel processes (8 iterations * faces).
    assert passed_test(
        golden_tensor[:_PROCESSED_ELEMS],
        res_tensor[:_PROCESSED_ELEMS],
        output_format,
    ), f"{mathop.name} (sign_magnitude={sign_magnitude}) mismatch (tile_indices={tile_indices})"


@pytest.mark.quasar
@parametrize(
    **QUANT_SWEEP,
    tile_indices=runtime(_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_quant_quasar(
    mathop,
    sign_magnitude,
    tile_indices,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Binary SFPU quant family (quant / requant / dequant), Int32-staged operands
    with a runtime fp32 zero-point; output Int32 (quant/requant) or Float32
    (dequant). Exercised on both the 2's-complement and SIGN_MAGNITUDE_FORMAT
    (SMAG32) datapaths."""
    _run_quant(
        mathop,
        tile_indices,
        sign_magnitude,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


# A HiFi3 Float32 Elwmul broadcast init after the SFPU init, before the SFPU calculate. The broadcast schedule records
# its replay body at the top of bank 0 so that the quant body recorded from slot 0 upwards survives it: scalar (15 slots,
# 16 to 30) with requant (6 to 14), row (two slots, 29 and 30) with quant (0 to 5). Dequant (15 to 18) overlaps the scalar schedule.
@pytest.mark.quasar
@parametrize(
    mathop=[MathOperation.SfpuRequant, MathOperation.SfpuQuant],
    bcast_hifi_init=lambda mathop: [
        (
            BroadcastType.Scalar
            if mathop == MathOperation.SfpuRequant
            else BroadcastType.Row
        )
    ],
    tile_indices=runtime([DEFAULT_SFPU_BINARY_TILE_INDICES]),
)
def test_eltwise_binary_sfpu_quant_after_bcast_hifi_init_quasar(
    mathop,
    bcast_hifi_init,
    tile_indices,
):
    """Quant or requant as the Compute API runs it, with a HiFi3 Elwmul broadcast init between the SFPU init and its calculate."""
    _run_quant(mathop, tile_indices, False, bcast_hifi_init=bcast_hifi_init)


# ===========================================================================
# Family 4b — the 8-bit quantization.h entry points (UInt8 / Int8 output, int8 input), staged like
# family 4. Stimuli and goldens follow Blackhole's test_eltwise_binary_sfpu_quant_byte / _special.
# ===========================================================================
_QAPI_INT8_MIN = -128
_QAPI_INT8_MAX = 127
_QAPI_UINT8_MAX = 255
_QAPI_INT8_BIAS = 0x80  # the int8 output's offset-128 bias; also the int8 byte of -128

# The quant_tile / requant_tile / dequant_tile entry points (Int32 container output), family 4's ids.
_QAPI_INT32_OPS = ["QUANT", "REQUANT", "DEQUANT"]
# The 8-bit entry points, each named after its quantization.h *_tile_init wrapper.
_QAPI_BYTE_OPS = [
    "QUANT_UINT8",
    "QUANT_INT8",
    "REQUANT_UINT8",
    "REQUANT_INT8",
    "REQUANT_INT8_IN",
    "REQUANT_INT8_IN_UINT8_OUT",
    "REQUANT_INT8_IN_INT8_OUT",
    "DEQUANT_INT8",
]
_QAPI_ALL_OPS = _QAPI_INT32_OPS + _QAPI_BYTE_OPS

# Operand-0 width and result width of each entry point.
_QAPI_FP32_IN = frozenset({"QUANT", "QUANT_UINT8", "QUANT_INT8"})
_QAPI_INT8_IN = frozenset(
    {
        "REQUANT_INT8_IN",
        "REQUANT_INT8_IN_UINT8_OUT",
        "REQUANT_INT8_IN_INT8_OUT",
        "DEQUANT_INT8",
    }
)
_QAPI_INT8_OUT = frozenset({"QUANT_INT8", "REQUANT_INT8", "REQUANT_INT8_IN_INT8_OUT"})
_QAPI_UINT8_OUT = frozenset(
    {"QUANT_UINT8", "REQUANT_UINT8", "REQUANT_INT8_IN_UINT8_OUT"}
)
_QAPI_FP32_OUT = frozenset({"DEQUANT", "DEQUANT_INT8"})


def _qapi_mathop(binary_op) -> MathOperation:
    """The SFPU binary MathOperation whose BinaryOp enumerator is *binary_op*."""
    (mathop,) = [m for m in SFPU_BINARY_OPERATIONS if m.cpp_enum_value == binary_op]
    return mathop


_QAPI_F32_MAX = Fraction(float(np.finfo(np.float32).max))


def _qapi_f32_bits(values) -> np.ndarray:
    return np.asarray(values, dtype=np.float32).view(np.int32)


def _qapi_bits_f32(words) -> np.ndarray:
    """fp32 values from 32-bit patterns given as int32 or as unsigned Python ints."""
    return (
        (np.asarray(words, dtype=np.int64) & 0xFFFFFFFF)
        .astype(np.uint32)
        .view(np.float32)
    )


def _run_quant_api_words(
    binary_op,
    in0_words,
    in1_words,
    zero_point_bits,
    output_format,
    *,
    tile_indices=DEFAULT_SFPU_BINARY_TILE_INDICES,
    sign_magnitude=False,
    pack_format=None,
):
    """Run *binary_op* on (in0, in1) tile pairs of raw 32-bit words; return the result words.

    Each pair is one Dest block laid out by *tile_indices*; the result tile of every block is
    packed as *pack_format* (default: *output_format*, the Dest result encoding). An int8-input
    op gets operand A as real UInt8 bytes (the low byte of each word) in buffer_A and the fp32
    scales in buffer_B, each unpacked to Dest in its own format.
    """
    pack_format = output_format if pack_format is None else pack_format
    pairs = in0_words.size // MAX_TILE_ELEMENTS
    assert pairs * MAX_TILE_ELEMENTS == in0_words.size == in1_words.size
    int8_in = binary_op in _QAPI_INT8_IN
    if int8_in:
        tiles_per_block = max(tile_indices) + 1
        buffer_A = torch.from_numpy((np.asarray(in0_words) & 0xFF).astype(np.uint8))
        buffer_B = torch.from_numpy(_qapi_bits_f32(in1_words))
        stimuli_formats = (DataFormat.UInt8, DataFormat.Float32)
        tile_count_A = tile_count_B = pairs
    else:
        blocks = []
        for p in range(pairs):
            sl = slice(p * MAX_TILE_ELEMENTS, (p + 1) * MAX_TILE_ELEMENTS)
            block, tiles_per_block = _stage_binary_operands(
                torch.from_numpy(in0_words[sl].astype(np.int32)),
                torch.from_numpy(in1_words[sl].astype(np.int32)),
                tile_indices,
                torch.int32,
            )
            blocks.append(block)
        buffer_A = torch.cat(blocks)
        buffer_B = buffer_A[:MAX_TILE_ELEMENTS]  # dummy (unused by kernel)
        stimuli_formats = (DataFormat.Int32, DataFormat.Int32)
        tile_count_A, tile_count_B = pairs * tiles_per_block, 1
    tile_cnt = pairs * tiles_per_block
    src0_idx, src1_idx, dst_idx = tile_indices
    num_faces = MAX_NUM_FACES

    test_config_kwargs = {
        "test_name": _CPP_SOURCE,
        "formats": InputOutputFormat(
            input_format=DataFormat.Int32, output_format=pack_format
        ),
        "templates": [
            LOOP_FACTOR(1),
            MATH_OP(mathop=_qapi_mathop(binary_op)),
            APPROX_MODE(),
            DATA_COPY_TYPE(DataCopyType.A2D),
            UNPACKER_ENGINE_SEL(UnpackerEngine.UnpDest),
            DEST_SYNC(),
            SIGN_MAGNITUDE_FORMAT(sign_magnitude),
            SFPU_DST_ROUNDING_MODE(),
            TYPECAST_FORMATS(),
            SFPU_BCAST_DIM(BroadcastType.None_),
            VECTOR_MODE(),
            compile_only(SFPU_DST_TILE_SHAPE()),
        ],
        "runtimes": [
            TILE_COUNT(tile_cnt),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(),
            DEST_INDEX(0),
            SFPU_TILE_INDICES(src0_idx, src1_idx, dst_idx),
            ZERO_POINT(zero_point_bits),
        ],
        "variant_stimuli": StimuliConfig(
            buffer_A,
            stimuli_formats[0],
            buffer_B,
            stimuli_formats[1],
            pack_format,
            tile_count_A=tile_count_A,
            tile_count_B=tile_count_B,
            tile_count_res=pairs,
            num_faces=num_faces,
            twos_complement=True,  # raw 32-bit identity staging
        ),
        "unpack_to_dest": True,
        "dest_acc": DestAccumulation.Yes,  # all quant endpoints are 32-bit
    }
    test_config_kwargs["templates"] += op_types_templates()
    configuration = create_test_or_perf_config(
        is_perf=False,
        run_types=(PerfRunType.L1_TO_L1,),
        test_config_kwargs=test_config_kwargs,
    )
    # Dest holds the output_format result; the packer converts it to pack_format.
    fc = configuration.formats_config[0]
    fc.pack_src = output_format
    fc.pack_dst = pack_format
    fc.pack_S_src = output_format
    fc.pack_S_dst = pack_format
    if int8_in:
        fc.unpack_A_src = fc.unpack_A_dst = DataFormat.UInt8
        fc.unpack_B_src = fc.unpack_B_dst = DataFormat.Float32

    res = configuration.run().result
    if pack_format == DataFormat.Float32:
        words = fp32_bits_as_int32(torch.tensor(res, dtype=torch.float32).flatten())
    else:
        words = torch.tensor(res, dtype=torch.int64).flatten().to(torch.int32)
    words = words.numpy()
    assert words.size == pairs * MAX_TILE_ELEMENTS
    return words.copy()


# ---------------------------------------------------------------------------
# The quantization.h entry points on exact stimuli against a bit-exact emulation.
# ---------------------------------------------------------------------------
def _qapi_exact_f32(fr: Fraction):
    """The fp32 equal to *fr*; +-inf past FLT_MAX; None when finite but not representable."""
    if abs(fr) > _QAPI_F32_MAX:
        return np.float32(np.inf) if fr > 0 else np.float32(-np.inf)
    f = np.float32(float(fr))
    return f if Fraction(float(f)) == fr else None


def _qapi_golden(binary_op, in0_words, scale_words, zero_point_bits):
    """Bit-exact emulation of one quantization.h entry point on raw Int32 words.

    Returns (expected words, defined mask, tie mask). A lane is undefined when the result needs
    an unspecified hardware choice: a NaN operand, inf * 0 or an inexact fp32 multiply-add.
    Port of the Blackhole _quant_byte_golden, extended to the Int32-output entry points.
    The requant output zero point is 0 (the harness passes none).
    """
    in0_words = np.asarray(in0_words, dtype=np.int32)
    scales = _qapi_bits_f32(scale_words)
    n = in0_words.size
    expected = np.zeros(n, dtype=np.int32)
    defined = np.ones(n, dtype=bool)
    tie = np.zeros(n, dtype=bool)
    zp = float(_qapi_bits_f32([zero_point_bits])[0])
    # Quant adds its zero point after rounding. The kernel adds it exactly only when it is an integer.
    if not math.isfinite(zp) or (binary_op in _QAPI_FP32_IN and not zp.is_integer()):
        defined[:] = False
        return expected, defined, tie
    zp_fr = Fraction(zp)
    in0_f32 = _qapi_bits_f32(in0_words) if binary_op in _QAPI_FP32_IN else None
    if binary_op in _QAPI_UINT8_OUT:
        lo, hi = 0, _QAPI_UINT8_MAX
    else:
        lo, hi = _QAPI_INT8_MIN, _QAPI_INT8_MAX

    def store(i, q):
        """Saturate q to the output range. Int8 output keeps the 2's complement byte."""
        q = min(max(q, lo), hi)
        expected[i] = q & 0xFF if binary_op in _QAPI_INT8_OUT else q

    def saturate(i, v_inf):
        """An infinite value saturates each int path by its sign; the fp32 path keeps it."""
        if binary_op in _QAPI_FP32_OUT:
            expected[i] = _qapi_f32_bits([v_inf])[0]
        else:
            store(i, hi if v_inf > 0 else lo)

    for i in range(n):
        s = float(scales[i])
        if not math.isfinite(s):
            defined[i] = False
            continue
        s_fr = Fraction(s)
        if binary_op in _QAPI_FP32_IN:
            a = float(in0_f32[i])
            if not math.isfinite(a):
                if math.isnan(a) or s == 0.0:
                    defined[i] = False  # NaN in, or inf * 0
                else:
                    saturate(i, a * s)
                continue
            # One SFPMAD rounds the exact A * B to nearest even. The zero point is added after.
            prod = Fraction(a) * s_fr
            tie[i] = prod.denominator == 2
            store(i, round(prod) + int(zp))
            continue
        elif binary_op in _QAPI_INT8_IN:
            # The byte as the UInt8 unpacker delivers it, after the kernel's `^ 0x80` unbias.
            a_fr = Fraction((int(in0_words[i]) & 0xFF) ^ _QAPI_INT8_BIAS)
        else:
            a_fr = Fraction(int(in0_words[i]))
            if a_fr == -(2**31):
                # No sign-magnitude encoding: the input cast has to pick some neighbour.
                defined[i] = False
                continue

        if binary_op in _QAPI_FP32_OUT:
            # dequant: (A + LREG2) * B, LREG2 holding the bits the caller passed.
            summ = _qapi_exact_f32(a_fr + zp_fr)
            if summ is None or (np.isinf(summ) and s == 0.0):
                defined[i] = False
                continue
            if np.isinf(summ):
                saturate(i, float(summ) * (1.0 if s > 0 else -1.0))
                continue
            prod = _qapi_exact_f32(Fraction(float(summ)) * s_fr)
            if prod is None:
                defined[i] = False
                continue
            expected[i] = _qapi_f32_bits([prod])[0]
            continue

        # Requant: SFPMAD gives v = A * B + zp in fp32, and v is rounded to nearest even.
        # The output zero point is 0 here.
        v = _qapi_exact_f32(a_fr * s_fr + zp_fr)
        if v is None:
            defined[i] = False
            continue
        if np.isinf(v):
            saturate(i, float(v))
            continue
        v_fr = Fraction(float(v))
        tie[i] = v_fr.denominator == 2
        store(i, round(v_fr))
    return expected, defined, tie


# Power-of-two scales and odd-sixteenth (fp32) or 1/16-offset zero-point (integer) operands keep
# every multiply-add exact in fp32 and never land on a .5 tie.
_QAPI_SWEEP_SCALES = np.array([0.125, 0.25, 0.5, 1.0, 2.0, 4.0], dtype=np.float32)
_QAPI_SWEEP_PAIRS = 8  # sweep size, in (in0, scale) tile pairs


def _qapi_sweep_stimuli(binary_op, n, generator):
    """(in0 words, scale words, zero-point bits) reaching the saturation sides."""
    scales = generator.choice(_QAPI_SWEEP_SCALES, size=n).astype(np.float32)
    if binary_op in _QAPI_FP32_IN:
        # Odd sixteenths in [-512, 512): every output saturates on both sides.
        k = generator.integers(-4096, 4096, size=n)
        in0_words = _qapi_f32_bits(((2 * k + 1) / 16.0).astype(np.float32))
        zp = 5.0
    elif binary_op in _QAPI_INT8_IN:
        # Every byte value; the unbiased byte is in [0, 255], so a negative zero-point reaches the low side.
        in0_words = generator.integers(0, 256, size=n).astype(np.int32)
        zp = -128.0625 if binary_op in _QAPI_FP32_OUT else -300.0625
    else:
        # Int32 two's complement in [-2048, 2048): exact in fp32, saturates for scale >= 1/8.
        in0_words = generator.integers(-2048, 2048, size=n).astype(np.int32)
        zp = 5.0625
    return in0_words, _qapi_f32_bits(scales), int(np.uint32(_qapi_f32_bits([zp])[0]))


def _qapi_saturation_ends(binary_op):
    if binary_op in _QAPI_INT8_OUT:
        return {_QAPI_INT8_BIAS, _QAPI_INT8_MAX}
    if binary_op in _QAPI_UINT8_OUT:
        return {0, _QAPI_UINT8_MAX}
    if binary_op in _QAPI_FP32_OUT:
        return set()
    return {_QAPI_INT8_MIN, _QAPI_INT8_MAX}


def _qapi_output_format(binary_op):
    return DataFormat.Float32 if binary_op in _QAPI_FP32_OUT else DataFormat.Int32


def _qapi_hex(words) -> str:
    return ", ".join(f"0x{int(np.uint32(np.int32(w))):08x}" for w in words)


def _qapi_assert_lanes(
    binary_op,
    in0_words,
    scale_words,
    result,
    expected,
    defined,
    tie,
    label,
    n_real=None,
):
    """Assert the defined lanes, assert ties round to even, log the undefined lanes."""
    n_real = result.size if n_real is None else n_real
    live = np.zeros(result.size, dtype=bool)
    live[:n_real] = True

    def lanes(mask, limit=16):
        idx = np.flatnonzero(mask)[:limit]
        return "\n".join(
            f"  lane {i}: in0={_qapi_hex([in0_words[i]])} "
            f"scale={float(_qapi_bits_f32([scale_words[i]])[0]):g} "
            f"got={_qapi_hex([result[i]])} expected={_qapi_hex([expected[i]])}"
            for i in idx
        )

    ties = tie & live
    if ties.any():
        assert np.array_equal(
            result[ties], expected[ties]
        ), f"{binary_op} {label}: ties do not round to even\n" + lanes(
            ties & (result != expected)
        )
    undefined = ~defined & live
    if undefined.any():
        print(
            f"{binary_op} {label}: implementation-defined lanes ->\n"
            + lanes(undefined, limit=64)
        )
    check = defined & ~tie & live
    mismatch = check & (result != expected)
    assert not mismatch.any(), (
        f"{binary_op} {label}: {int(mismatch.sum())} of {int(check.sum())} defined lanes "
        "differ\n" + lanes(mismatch)
    )


# A lone axis goes through plain pytest.mark.parametrize: the harness @parametrize hands it over
# as a 1-tuple.
@pytest.mark.quasar
@pytest.mark.parametrize("binary_op", _QAPI_BYTE_OPS)
def test_eltwise_binary_sfpu_quant_api_sweep_quasar(binary_op):
    """Sweep: eight pairs of exact, tie-free stimuli that reach the saturation sides."""
    generator = np.random.default_rng(0)
    in0, sc, zp = _qapi_sweep_stimuli(
        binary_op, _QAPI_SWEEP_PAIRS * MAX_TILE_ELEMENTS, generator
    )
    expected, defined, tie = _qapi_golden(binary_op, in0, sc, zp)
    assert defined.all() and not tie.any(), "sweep stimuli must be exact and tie-free"
    assert _qapi_saturation_ends(binary_op) <= set(
        expected.tolist()
    ), f"{binary_op} stimuli never saturate"
    result = _run_quant_api_words(
        binary_op, in0, sc, zp, _qapi_output_format(binary_op)
    )
    _qapi_assert_lanes(binary_op, in0, sc, result, expected, defined, tie, "sweep")


# Special lanes, against zero-point 0: the edges each kernel's clamp / saturation /
# conversion path is built around.
_QAPI_F32_SPECIALS = [
    0.0, -0.0, float("inf"), float("-inf"),
    1.0e-45, -1.0e-45,  # smallest denormal
    1.17549435e-38, -1.17549435e-38,  # FLT_MIN
    3.4028235e38, -3.4028235e38,  # FLT_MAX
    1.0e6, -1.0e6, 300.0, -300.0, 256.0, 255.5, 255.0, 254.5,
    129.0, 128.5, 128.0, 127.5, 127.25, 127.0, 126.75, 126.5,
    -126.5, -126.75, -127.0, -127.25, -127.5, -127.75,
    -128.0, -128.25, -128.5, -128.75, -129.0, -200.0, 200.0,
    0.25, -0.25, 0.5, -0.5, 0.75, -0.75, 1.5, -1.5, 2.5, -2.5, 3.5, -3.5, 1.0, -1.0,
]  # fmt: skip
_QAPI_F32_SPECIAL_WORDS = [
    0x7FC00000, 0xFFC00000,  # canonical quiet NaN, both signs
    0x7F800001, 0xFF800001,  # signalling NaN payloads, both signs
    0x7FFFFFFF, 0xFFFFFFFF,  # all-ones payload NaN, both signs
]  # fmt: skip
_QAPI_INT32_SPECIALS = [
    0, 1, -1, 127, 128, -127, -128, -129, 255, 256, -255, -256, 1000, -1000,
    2**23, -(2**23), 2**24, -(2**24), 2**31 - 1, -(2**31), -(2**31) + 1,
]  # fmt: skip
_QAPI_INT8_SPECIALS = [0x00, 0x01, 0x7F, 0x80, 0x81, 0xFF, 0xFE, 0x40, 0xC0]


def _qapi_special_stimuli(binary_op):
    """(in0 words, scale words, number of real lanes); the rest of the tile is padding."""
    if binary_op in _QAPI_FP32_IN:
        words = list(_qapi_f32_bits(_QAPI_F32_SPECIALS)) + [
            int(np.int32(np.uint32(w))) for w in _QAPI_F32_SPECIAL_WORDS
        ]
        scales = [1.0, 0.5, 2.0]
    elif binary_op in _QAPI_INT8_IN:
        words, scales = _QAPI_INT8_SPECIALS, [1.0]
    else:
        words, scales = _QAPI_INT32_SPECIALS, [1.0]
    words = np.array(words, dtype=np.int32)
    in0 = np.concatenate([words for _ in scales])
    sc = np.concatenate([np.full(words.size, s, dtype=np.float32) for s in scales])
    pad = (-in0.size) % MAX_TILE_ELEMENTS
    in0 = np.concatenate([in0, np.zeros(pad, dtype=np.int32)])
    sc = np.concatenate([sc, np.ones(pad, dtype=np.float32)])
    return in0, _qapi_f32_bits(sc), in0.size - pad


@pytest.mark.quasar
@pytest.mark.parametrize("binary_op", _QAPI_ALL_OPS)
def test_eltwise_binary_sfpu_quant_api_special_quasar(binary_op):
    """Special lanes against zero-point 0: +-0, +-inf, NaN payloads, denormals, FLT_MIN/MAX,
    the -128 / 127 / 255 edges and exact .5 ties."""
    in0, sc, n_real = _qapi_special_stimuli(binary_op)
    expected, defined, tie = _qapi_golden(binary_op, in0, sc, zero_point_bits=0)
    result = _run_quant_api_words(binary_op, in0, sc, 0, _qapi_output_format(binary_op))
    _qapi_assert_lanes(
        binary_op, in0, sc, result, expected, defined, tie, "special lanes", n_real
    )


# The 8-bit outputs end to end: the Int32 Dest word packed by the Int32 -> UInt8 packer. Int8
# output takes this path too (the two's complement byte rides in [0, 255]), as on Blackhole.
_QAPI_BYTE_OUT_OPS = sorted(_QAPI_UINT8_OUT | _QAPI_INT8_OUT, key=_QAPI_BYTE_OPS.index)


@pytest.mark.quasar
@pytest.mark.parametrize("binary_op", _QAPI_BYTE_OUT_OPS)
def test_eltwise_binary_sfpu_quant_api_pack_uint8_quasar(binary_op):
    """One sweep pair packed to UInt8 L1: the byte the packer writes equals the Dest word."""
    generator = np.random.default_rng(1)
    in0, sc, zp = _qapi_sweep_stimuli(binary_op, MAX_TILE_ELEMENTS, generator)
    expected, defined, tie = _qapi_golden(binary_op, in0, sc, zp)
    assert defined.all() and not tie.any(), "sweep stimuli must be exact and tie-free"
    assert ((expected >= 0) & (expected <= _QAPI_UINT8_MAX)).all()
    result = _run_quant_api_words(
        binary_op, in0, sc, zp, DataFormat.Int32, pack_format=DataFormat.UInt8
    )
    _qapi_assert_lanes(binary_op, in0, sc, result, expected, defined, tie, "UInt8 pack")


# ===========================================================================
# Family 5 — mul_int32_sm_shift23: out = sign * ((|a| * |b|) >> 23), the requant
# rescale with b a Q0.23 scale. Exact whenever |out| < 2^23. Each random regime
# stays inside that and reaches one more partial product:
#   "narrow": |a|, |b| < 2^23          high23(a_lo * b_lo) only
#   "wide_a": |a| < 2^31, |b| < 2^15   adds low23(a_hi * b_lo)
#   "wide_b": |a| < 2^15, |b| < 2^31   adds low23(a_lo * b_hi)
# ===========================================================================
_SM_SHIFT23_REGIMES = {
    "narrow": (0, 2**23, 0, 2**23),
    "wide_a": (2**23, 2**31, 0, 2**15),
    "wide_b": (0, 2**15, 2**23, 2**31),
}

# Planted in the first lanes of every regime: zero results with mixed signs must be
# +0, then the edges of the contract.
_SM_SHIFT23_EDGES = [
    (0, -5),
    (-5, 0),
    (-1, 1),
    (-(2**12), 2**10),
    (2**23 - 1, -(2**23 - 1)),
    (-(2**31 - 1), 2**15 - 1),
    (2**15 - 1, -(2**31 - 1)),
]
_SMAG32_NEGATIVE_ZERO = -(2**31)  # bit pattern 0x80000000

SM_SHIFT23_SWEEP = dict(
    regime=list(_SM_SHIFT23_REGIMES),
    sign_magnitude=[False, True],
)


def _sm_shift23_operands(regime, n, sign_magnitude):
    """Signed operands for one regime and the exact golden, staged in the Dest encoding."""
    a_min, a_max, b_min, b_max = _SM_SHIFT23_REGIMES[regime]
    sgn_a = torch.randint(0, 2, (n,), dtype=torch.int64) * 2 - 1
    sgn_b = torch.randint(0, 2, (n,), dtype=torch.int64) * 2 - 1
    a = sgn_a * torch.randint(a_min, a_max, (n,), dtype=torch.int64)
    b = sgn_b * torch.randint(b_min, b_max, (n,), dtype=torch.int64)
    edges = torch.tensor(_SM_SHIFT23_EDGES, dtype=torch.int64)
    a[: len(edges)] = edges[:, 0]
    b[: len(edges)] = edges[:, 1]

    magnitude = (a.abs() * b.abs()) >> 23
    golden = torch.where((a < 0) != (b < 0), -magnitude, magnitude).to(torch.int32)
    a, b = a.to(torch.int32), b.to(torch.int32)
    if not sign_magnitude:
        return a, b, golden

    a, b, golden = int32_to_smag32(a), int32_to_smag32(b), int32_to_smag32(golden)
    # -0 only exists in sign-magnitude; times anything it is +0.
    a[len(edges)] = _SMAG32_NEGATIVE_ZERO
    golden[len(edges)] = 0
    return a, b, golden


def _run_mul_int_sm_shift23(
    regime,
    tile_indices,
    sign_magnitude=False,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    src0_idx, src1_idx, dst_idx = tile_indices
    dest_acc = DestAccumulation.Yes  # Int32 operands and result are 32-bit
    num_faces = MAX_NUM_FACES

    a_staged, b_staged, golden_active = _sm_shift23_operands(
        regime, MAX_TILE_ELEMENTS, sign_magnitude
    )

    buffer_A, tile_cnt = _stage_binary_operands(
        a_staged, b_staged, tile_indices, torch.int32
    )

    golden_tensor = torch.zeros(MAX_TILE_ELEMENTS, dtype=torch.int32)
    golden_tensor[:_PROCESSED_ELEMS] = golden_active[:_PROCESSED_ELEMS]

    formats = InputOutputFormat(
        input_format=DataFormat.Int32, output_format=DataFormat.Int32
    )

    test_config_kwargs = {
        "test_name": _CPP_SOURCE,
        "formats": formats,
        "templates": [
            LOOP_FACTOR(loop_factor),
            MATH_OP(mathop=MathOperation.SfpuMulSmShift23),
            APPROX_MODE(),
            DATA_COPY_TYPE(DataCopyType.A2D),
            UNPACKER_ENGINE_SEL(UnpackerEngine.UnpDest),
            DEST_SYNC(),
            SIGN_MAGNITUDE_FORMAT(sign_magnitude),
            SFPU_DST_ROUNDING_MODE(),
            TYPECAST_FORMATS(),
            SFPU_BCAST_DIM(BroadcastType.None_),
            VECTOR_MODE(),
            compile_only(SFPU_DST_TILE_SHAPE()),
        ],
        "runtimes": [
            TILE_COUNT(tile_cnt),
            NUM_FACES(num_faces),
            TEST_FACE_DIMS(),
            DEST_INDEX(0),
            SFPU_TILE_INDICES(src0_idx, src1_idx, dst_idx),
            ZERO_POINT(0),
        ],
        "variant_stimuli": StimuliConfig(
            buffer_A,
            DataFormat.Int32,
            buffer_A[:MAX_TILE_ELEMENTS],  # dummy buffer_B (unused by kernel)
            DataFormat.Int32,
            DataFormat.Int32,
            tile_count_A=tile_cnt,
            tile_count_B=1,
            tile_count_res=1,
            num_faces=num_faces,
            twos_complement=True,  # raw 32-bit identity staging
        ),
        "unpack_to_dest": True,
        "dest_acc": dest_acc,
    }
    test_config_kwargs["templates"] += op_types_templates()
    configuration = create_test_or_perf_config(
        is_perf=is_perf,
        run_types=run_types,
        test_config_kwargs=test_config_kwargs,
    )

    if is_perf:
        configuration.run(perf_report)
        return

    res_from_L1 = configuration.run().result
    assert len(res_from_L1) == len(golden_tensor)
    res_tensor = torch.tensor(res_from_L1, dtype=torch.int32)
    assert passed_test(
        golden_tensor[:_PROCESSED_ELEMS],
        res_tensor[:_PROCESSED_ELEMS],
        DataFormat.Int32,
    ), (
        f"{MathOperation.SfpuMulSmShift23.cpp_enum_value} regime={regime} (sign_magnitude={sign_magnitude}) mismatch "
        f"(tile_indices={tile_indices})"
    )


@pytest.mark.quasar
@parametrize(
    **SM_SHIFT23_SWEEP,
    tile_indices=runtime(_TILE_INDEX_VARIANTS),
)
def test_eltwise_binary_sfpu_mul_int_sm_shift23_quasar(
    regime,
    sign_magnitude,
    tile_indices,
    *,
    run_types=(PerfRunType.L1_TO_L1,),
    loop_factor=1,
    is_perf=False,
    perf_report=None,
):
    """Fixed-point multiply sign * ((|a| * |b|) >> 23), Int32, in both Dest encodings.
    Each regime reaches one more partial product; zero results must come back +0."""
    _run_mul_int_sm_shift23(
        regime,
        tile_indices,
        sign_magnitude,
        run_types=run_types,
        loop_factor=loop_factor,
        is_perf=is_perf,
        perf_report=perf_report,
    )


# The tests above run the named kernels (calculate_*), float ADD excepted. These are the same tests built with
# SFPU_OP_TYPES, which runs every op through its op type and never through a named kernel: a case whose op has no
# op type does not build, so a twin leaves such cases out (keep=). The tests with no twin run ops or routes that
# have no op type (a broadcast, Int32 MAX / MIN, SUB / RSUB with NearestEven, ADD_TOP_ROW, the 8-bit quant ops), or
# are SFPU_COMPUTE_API_KERNELS tests.
# COPY_DEST has no op type.
test_eltwise_binary_sfpu_int_op_types_quasar = op_types_twin(
    test_eltwise_binary_sfpu_int_quasar,
    keep=lambda mathop, **_: mathop != MathOperation.SfpuCopyDest,
)
test_eltwise_binary_sfpu_float_op_types_quasar = op_types_twin(
    test_eltwise_binary_sfpu_float_quasar,
    keep=lambda mathop, **_: mathop != MathOperation.SfpuCopyDest,
)
test_eltwise_binary_sfpu_logsigmoid_op_types_quasar = op_types_twin(
    test_eltwise_binary_sfpu_logsigmoid_quasar
)
test_eltwise_binary_sfpu_dest_depth_op_types_quasar = op_types_twin(
    test_eltwise_binary_sfpu_dest_depth_quasar
)
test_eltwise_binary_sfpu_fmod_op_types_quasar = op_types_twin(
    test_eltwise_binary_sfpu_fmod_quasar
)
test_eltwise_binary_sfpu_mask_op_types_quasar = op_types_twin(
    test_eltwise_binary_sfpu_mask_quasar
)
test_eltwise_binary_sfpu_max_min_float_op_types_quasar = op_types_twin(
    test_eltwise_binary_sfpu_max_min_float_quasar
)
test_eltwise_binary_sfpu_quant_op_types_quasar = op_types_twin(
    test_eltwise_binary_sfpu_quant_quasar
)
test_eltwise_binary_sfpu_mul_int_sm_shift23_op_types_quasar = op_types_twin(
    test_eltwise_binary_sfpu_mul_int_sm_shift23_quasar
)


# QUANT / REQUANT / DEQUANT through their op types, on the quant API stimuli. The 8-bit ops have no op type.
@pytest.mark.quasar
@pytest.mark.parametrize("binary_op", _QAPI_INT32_OPS)
def test_eltwise_binary_sfpu_quant_api_sweep_op_types_quasar(binary_op):
    """The sweep of test_eltwise_binary_sfpu_quant_api_sweep_quasar."""
    with op_types():
        test_eltwise_binary_sfpu_quant_api_sweep_quasar(binary_op)


@pytest.mark.quasar
@pytest.mark.parametrize("binary_op", _QAPI_INT32_OPS)
def test_eltwise_binary_sfpu_quant_api_special_op_types_quasar(binary_op):
    """The special lanes of test_eltwise_binary_sfpu_quant_api_special_quasar."""
    with op_types():
        test_eltwise_binary_sfpu_quant_api_special_quasar(binary_op)


@pytest.mark.quasar
@pytest.mark.parametrize("binary_op", ["REQUANT", "DEQUANT"])
def test_eltwise_binary_sfpu_quant_api_half_scale_op_types_quasar(binary_op):
    """The Int32 special lanes at scale 0.5, against zero-point 0: requant's small odd inputs are on exact .5
    ties, -255 on the -127.5 tie at the lower bound."""
    words = np.array(_QAPI_INT32_SPECIALS, dtype=np.int32)
    pad = (-words.size) % MAX_TILE_ELEMENTS
    in0 = np.concatenate([words, np.zeros(pad, dtype=np.int32)])
    sc = _qapi_f32_bits(
        np.concatenate(
            [np.full(words.size, 0.5, dtype=np.float32), np.ones(pad, dtype=np.float32)]
        )
    )
    expected, defined, tie = _qapi_golden(binary_op, in0, sc, zero_point_bits=0)
    if binary_op == "REQUANT":
        assert tie[: words.size].any(), "the scale 0.5 lanes must hold exact .5 ties"
    with op_types():
        result = _run_quant_api_words(
            binary_op, in0, sc, 0, _qapi_output_format(binary_op)
        )
    _qapi_assert_lanes(
        binary_op,
        in0,
        sc,
        result,
        expected,
        defined,
        tie,
        "half-scale lanes",
        words.size,
    )


# Int32 op types on a sign-magnitude Dest (SM32), for the ops INT_SWEEP runs in two's complement only. Op types
# only: of the named kernels of these ops, only the comparisons take a sign-magnitude Dest. Functional only,
# with no perf pair.
_SM32_BITWISE_OPS = {
    MathOperation.SfpuBitwiseAnd: torch.bitwise_and,
    MathOperation.SfpuBitwiseOr: torch.bitwise_or,
    MathOperation.SfpuBitwiseXor: torch.bitwise_xor,
}
_SM32_COMPARE_OPS = [
    MathOperation.SfpuElwGt,
    MathOperation.SfpuElwLt,
    MathOperation.SfpuElwLe,
    MathOperation.SfpuElwGe,
]
_SM32_DIVISION_OPS = [
    MathOperation.SfpuDivInt32,
    MathOperation.SfpuDivInt32Floor,
    MathOperation.SfpuFmodInt32,
    MathOperation.SfpuRemainderInt32,
]
# INT32_MIN is left out: sign-magnitude cannot encode it.
_SM32_WHOLE_RANGE = ((-_INT32_MAX, _INT32_MAX), (-_INT32_MAX, _INT32_MAX))
# (in0, in1) lanes ahead of the random ones: zero, +-1 and both ends of the range in every sign combination,
# with equal operands and neighbours.
_SM32_WHOLE_RANGE_PAIRS = tuple(
    itertools.product(
        (0, 1, -1, _INT32_MAX - 1, _INT32_MAX, 1 - _INT32_MAX, -_INT32_MAX), repeat=2
    )
)


def _sm32_division_pairs(limit):
    """(dividend, divisor) lanes ahead of the random ones, up to *limit* in magnitude: a zero dividend, exact
    multiples, and non-multiples of every sign combination, where trunc and floor rounding differ.
    """
    return tuple(
        itertools.product(
            (0, 1, -1, 6, -6, 7, -7, limit, -limit),
            (1, -1, 2, -2, 3, -3, limit, -limit),
        )
    )


def _prepare_int_sign_magnitude_stimuli(
    formats, input_dimensions, src0_idx, src1_idx, mathop
):
    """Two's-complement operands of both signs that sign-magnitude can encode, with a result it can encode;
    _sfpu_binary_block_golden converts the operands and the golden to SMAG32.
    """
    if mathop in _SM32_DIVISION_OPS:
        ranges = _INT_OPERAND_RANGES[mathop]
        pairs = _sm32_division_pairs(ranges[1].high)
    else:
        ranges = _SM32_WHOLE_RANGE
        pairs = _SM32_WHOLE_RANGE_PAIRS
    op0, op1 = (_draw_int_operand(spec) for spec in ranges)
    pairs = torch.tensor(pairs, dtype=torch.int32)
    op0[: len(pairs)] = pairs[:, 0]
    op1[: len(pairs)] = pairs[:, 1]
    if mathop in _SM32_BITWISE_OPS:
        # A result of INT32_MIN has no sign-magnitude encoding; x OP 0 is 0 or x.
        op1[_SM32_BITWISE_OPS[mathop](op0, op1) == _INT32_MIN] = 0
    src_A, tile_cnt = _stage_binary_operands(
        op0, op1, (src0_idx, src1_idx, 0), torch.int32
    )
    return src_A, tile_cnt, torch.zeros_like(src_A)


@pytest.mark.quasar
@parametrize(
    formats=input_output_formats([DataFormat.Int32], same=True),
    dest_acc=[DestAccumulation.Yes],
    mathop=[*_SM32_BITWISE_OPS, *_SM32_COMPARE_OPS, *_SM32_DIVISION_OPS],
)
def test_eltwise_binary_sfpu_int_sign_magnitude_op_types_quasar(
    formats, dest_acc, mathop
):
    """Bitwise, ordering compare, division, fmod and remainder op types on a sign-magnitude Int32 Dest."""
    with op_types():
        _run_sfpu_binary_llk_golden(
            formats,
            dest_acc,
            DEFAULT_SFPU_BINARY_TILE_INDICES,
            mathop,
            prepare_stimuli=_prepare_int_sign_magnitude_stimuli,
            sign_magnitude=True,
        )
