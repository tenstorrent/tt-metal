# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Quasar fuser config parser.

Supports: eltwise binary (Elwadd/Elwmul/Elwsub), datacopy, matmul, reduce,
unary SFPU, binary SFPU, eltwise broadcast (COL/ROW/SCALAR),
unary broadcast (COL/ROW/SCALAR), and experimental MatmulNoMop,
ReduceBlockMaxRuntime, SubBcastColCustom.
"""

from typing import Annotated, ClassVar, List, Union

from fuser.validator import (
    BINARY_SFPU_CHECKS,
    ELTWISE_DIMS,
    IN0_REQUIRED,
    IN1_REQUIRED,
    L1_ACC_FORMAT_SUPPORTED,
    LOFI_ONLY,
    MATMUL_DIMS,
    MATMUL_INNER_TILE_DIMS,
    MATMUL_OPERAND_DIMS,
    NO_BROADCAST,
    NO_BROADCAST_ACC_TO_DEST,
    NO_BROADCAST_REUSE_DEST,
    NO_REUSE_DEST,
    NO_TRANSPOSE,
    NO_TRANSPOSE_UNPACK_TO_DEST,
    NO_UNPACK_TO_DEST,
    PACK_NO_L1_ACC,
    REDUCE_PARAMS_REQUIRED,
    SRC_A_DIMS,
    SUB_BCAST_COL_REQUIRED,
    TRANSPOSE_NEEDS_FULL_TILE,
    TRANSPOSE_WITHIN_FACE_REQUIRED,
    UNARY_SFPU_CHECKS,
    BinarySfpuMathSchema,
    FpuMathSchemaBase,
    OperationSchemaBase,
    PackSchema,
    TernarySfpuMathSchema,
    TopKSfpuMathSchema,
    UnarySfpuMathSchema,
    eltwise_unpacker_rules,
    forced_unpackers,
    reject,
    require_dest_tiles,
    require_src_a_tiles,
)
from helpers.constraints import is_valid_quasar_fpu_path
from helpers.format_config import DataFormat
from helpers.llk_params import (
    BroadcastType,
    MathFidelity,
    MathOperation,
    ReduceDimension,
    ReducePool,
)
from helpers.tile_shape import reduce_dense_output_tile_dims
from pydantic import Field

from .fpu.datacopy import DatacopyFpu
from .fpu.eltwise import EltwiseFpu
from .fpu.matmul import MatmulFpu
from .fpu.matmul_no_mop import MatmulNoMopFpu
from .fpu.reduce import ReduceFpu
from .fpu.reduce_block_max_runtime import ReduceBlockMaxRuntimeFpu
from .fpu.sub_bcast_col_custom import SubBcastColCustomFpu
from .fpu.transpose_dest import TransposeDestFpu
from .fpu.unary_broadcast import UnaryBroadcastFpu
from .packer.matmul import MatmulPacker
from .packer.packer import Packer
from .packer.untilize import PackUntilize
from .sfpu.binary import BinarySfpu
from .sfpu.ternary import TernarySfpu
from .sfpu.topk import TopKSfpu
from .sfpu.unary import UnarySfpu
from .unpacker.matmul import MatmulUnpacker
from .unpacker.reduce import ReduceUnpacker
from .unpacker.reduce_block_max_runtime import ReduceBlockMaxRuntimeUnpacker
from .unpacker.reduce_tilize_a import UnpackReduceTilize
from .unpacker.sub_bcast_col_custom import SubBcastColCustomUnpacker
from .unpacker.tilize_a import UnpackerTilizeA
from .unpacker.transpose_dest import TransposeDestUnpacker
from .unpacker.unary_broadcast import UnaryBroadcastUnpacker
from .unpacker.unpack_a import UnpackerA
from .unpacker.unpack_ab import UnpackerAB

_broadcast_required = reject(
    lambda s, a, b: s.broadcast_type == BroadcastType.None_,
    "UnaryBroadcast requires a broadcast_type",
)

_no_transpose_mismatch = reject(
    lambda s, a, b: s.transpose_faces != s.transpose_within_face,
    "requires both transpose_faces and transpose_within_face to have the same value",
)

_block_divides_width = reject(
    lambda s, a, b: a.dimensions[1] % s.block_size[1] != 0,
    "operand width must be a multiple of the block width",
)

_reduce_col_only = reject(
    lambda s, a, b: s.operation != "Reduce" or s.reduce_dim != ReduceDimension.Column,
    "unpacker can only be paired with a column reduce (operation: Reduce, reduce_dim: REDUCE_COL)",
)

_eltwise_checks = [
    NO_UNPACK_TO_DEST,
    _no_transpose_mismatch,
    *eltwise_unpacker_rules,
    NO_BROADCAST_REUSE_DEST,
]

_eltwise_lofi_checks = [*_eltwise_checks, LOFI_ONLY]

_matmul_checks = [
    NO_UNPACK_TO_DEST,
    NO_REUSE_DEST,
    NO_BROADCAST,
    MATMUL_OPERAND_DIMS,
    forced_unpackers("MatmulUnpacker"),
    MATMUL_INNER_TILE_DIMS,
    reject(
        lambda s, a, b: a is not None
        and a.tile_shape.total_col_dim() == 16
        and a.tile_shape.total_row_dim() < 16,
        "Quasar matmul in0 tiles shorter than 16 rows must be 32 wide",
    ),
]

_experimental_unpacker_checks = [
    IN0_REQUIRED,
    IN1_REQUIRED,
    NO_TRANSPOSE,
    NO_UNPACK_TO_DEST,
    reject(
        lambda s, a, b: a.data_format.is_integer() or b.data_format.is_integer(),
        "experimental kernels require floating-point operands",
    ),
]

UNPACKER_MAP = {
    "UnpackerA": (
        lambda s: UnpackerA(reuse_dest=s.reuse_dest),
        [
            IN0_REQUIRED,
            NO_TRANSPOSE_UNPACK_TO_DEST,
            _no_transpose_mismatch,
            TRANSPOSE_NEEDS_FULL_TILE,
            reject(
                lambda s, a, b: s.unpack_to_dest.value
                and a.tile_shape.tile_dims != (32, 32),
                "Quasar unpack_to_dest requires 32x32 tiles",
            ),
        ],
    ),
    "UnpackerTilizeA": (
        lambda s: UnpackerTilizeA(),
        [
            IN0_REQUIRED,
            NO_BROADCAST,
            NO_TRANSPOSE,
            _block_divides_width,
            NO_UNPACK_TO_DEST,
            reject(
                lambda s, a, b: a.tile_shape.total_num_faces() == 1
                and a.tile_shape.face_r_dim < 16,
                "Quasar unpack tilize of one-face tiles needs 16-row faces",
            ),
        ],
    ),
    "UnpackerAB": (
        lambda s: UnpackerAB(),
        [
            IN0_REQUIRED,
            IN1_REQUIRED,
            NO_TRANSPOSE,
            require_src_a_tiles((32, 32), (16, 16), (32, 16), (16, 32), (1, 32)),
            reject(
                lambda s, a, b: a.tile_shape.tile_dims not in ((32, 32), (16, 16))
                and s.broadcast_type != BroadcastType.None_,
                "Quasar binary broadcast requires 32x32 or 16x16 tiles",
            ),
            reject(
                lambda s, a, b: a.tile_shape.tile_dims != (32, 32)
                and s.broadcast_type in (BroadcastType.Row, BroadcastType.Column),
                "Quasar binary ROW/COL broadcast requires 32x32 tiles",
            ),
        ],
    ),
    "MatmulUnpacker": (
        lambda s: MatmulUnpacker(),
        [IN0_REQUIRED, IN1_REQUIRED, NO_TRANSPOSE],
    ),
    "ReduceUnpacker": (
        lambda s: ReduceUnpacker(s.reduce_dim, s.reduce_pool),
        [IN0_REQUIRED, IN1_REQUIRED, NO_TRANSPOSE],
    ),
    "ReduceBlockMaxRuntimeUnpacker": (
        lambda s: ReduceBlockMaxRuntimeUnpacker(),
        _experimental_unpacker_checks,
    ),
    "SubBcastColCustomUnpacker": (
        lambda s: SubBcastColCustomUnpacker(),
        _experimental_unpacker_checks,
    ),
    "TransposeDestUnpacker": (
        lambda s: TransposeDestUnpacker(),
        [],
    ),
    "UnaryBroadcastUnpacker": (
        lambda s: UnaryBroadcastUnpacker(),
        [IN0_REQUIRED, _broadcast_required, NO_TRANSPOSE, NO_UNPACK_TO_DEST],
    ),
    "UnpackReduceTilize": (
        lambda s: UnpackReduceTilize(s.reduce_pool),
        [
            IN0_REQUIRED,
            IN1_REQUIRED,
            NO_TRANSPOSE,
            NO_UNPACK_TO_DEST,
            _reduce_col_only,
        ],
    ),
}

FPU_MAP = {
    "Elwadd": (
        lambda s: EltwiseFpu(MathOperation.Elwadd),
        _eltwise_lofi_checks,
    ),
    "Elwmul": (
        lambda s: EltwiseFpu(MathOperation.Elwmul),
        _eltwise_checks,
    ),
    "Elwsub": (
        lambda s: EltwiseFpu(MathOperation.Elwsub),
        _eltwise_lofi_checks,
    ),
    "Datacopy": (
        lambda s: DatacopyFpu(),
        [
            NO_REUSE_DEST,
            forced_unpackers("UnpackerA", "UnpackerTilizeA"),
            NO_BROADCAST,
            NO_TRANSPOSE_UNPACK_TO_DEST,
            _no_transpose_mismatch,
            TRANSPOSE_NEEDS_FULL_TILE,
        ],
    ),
    "Matmul": (
        lambda s: MatmulFpu(),
        _matmul_checks,
    ),
    "MatmulNoMop": (
        lambda s: MatmulNoMopFpu(),
        _matmul_checks,
    ),
    "ReduceBlockMaxRuntime": (
        lambda s: ReduceBlockMaxRuntimeFpu(),
        [
            NO_REUSE_DEST,
            NO_BROADCAST,
            forced_unpackers("ReduceBlockMaxRuntimeUnpacker"),
            reject(
                lambda s, a, b: s._dest_acc,
                "Quasar ReduceBlockMaxRuntime requires dest_acc: false",
            ),
            require_src_a_tiles((32, 32), (16, 32), (8, 32), (4, 32), (2, 32), (1, 32)),
        ],
    ),
    "SubBcastColCustom": (
        lambda s: SubBcastColCustomFpu(),
        [
            NO_REUSE_DEST,
            NO_BROADCAST_ACC_TO_DEST,
            LOFI_ONLY,
            SUB_BCAST_COL_REQUIRED,
            forced_unpackers("SubBcastColCustomUnpacker"),
            require_src_a_tiles((32, 32), (16, 32)),
        ],
    ),
    "Reduce": (
        lambda s: ReduceFpu(s.reduce_dim, s.reduce_pool),
        [
            NO_UNPACK_TO_DEST,
            IN0_REQUIRED,
            IN1_REQUIRED,
            NO_REUSE_DEST,
            NO_BROADCAST,
            REDUCE_PARAMS_REQUIRED,
            forced_unpackers("ReduceUnpacker", "UnpackReduceTilize"),
            reject(
                lambda s, a, b: s.reduce_pool == ReducePool.Max
                and s.math_fidelity != MathFidelity.LoFi,
                "Quasar MAX Reduce requires LoFi fidelity",
            ),
            reject(
                lambda s, a, b: a.data_format.is_integer()
                and s.math_fidelity != MathFidelity.LoFi,
                "Quasar integer Reduce requires LoFi fidelity",
            ),
            reject(
                lambda s, a, b: a.data_format.is_integer()
                and s.reduce_dim == ReduceDimension.Scalar
                and s.reduce_pool != ReducePool.Max,
                "Quasar integer scalar SUM/AVG is unsupported on the FPU",
            ),
        ],
    ),
    "TransposeDest": (
        lambda s: TransposeDestFpu(),
        [
            NO_REUSE_DEST,
            NO_BROADCAST,
            TRANSPOSE_WITHIN_FACE_REQUIRED,
            forced_unpackers("TransposeDestUnpacker"),
            require_dest_tiles((32, 32)),
        ],
    ),
    "UnaryBroadcast": (
        lambda s: UnaryBroadcastFpu(),
        [
            _broadcast_required,
            NO_REUSE_DEST,
            NO_BROADCAST_ACC_TO_DEST,
            NO_UNPACK_TO_DEST,
            require_src_a_tiles(
                (32, 32),
                (16, 16),
                (32, 16),
                (16, 32),
                (8, 32),
                (4, 32),
                (2, 32),
                (1, 32),
            ),
            reject(
                lambda s, a, b: a.tile_shape.tile_dims != (32, 32)
                and s.broadcast_type == BroadcastType.Column,
                "Quasar unary COL broadcast requires 32x32 tiles",
            ),
            forced_unpackers("UnaryBroadcastUnpacker"),
        ],
    ),
}

PACKER_MAP = {
    "Packer": (Packer, [L1_ACC_FORMAT_SUPPORTED]),
    "MatmulPacker": (MatmulPacker, [L1_ACC_FORMAT_SUPPORTED]),
    "PackUntilize": (PackUntilize, [PACK_NO_L1_ACC]),
}


def DENSE_REDUCE_DIMS(src_a, tile_dims, reduce_dim):
    tile_r, tile_c = tile_dims
    out_r, out_c = reduce_dense_output_tile_dims(tile_dims, reduce_dim)
    return src_a[0] // tile_r * out_r, src_a[1] // tile_c * out_c


OUTPUT_DIMS = {
    "Elwadd": ELTWISE_DIMS,
    "Elwmul": ELTWISE_DIMS,
    "Elwsub": ELTWISE_DIMS,
    "Datacopy": SRC_A_DIMS,
    "Matmul": MATMUL_DIMS,
    "MatmulNoMop": MATMUL_DIMS,
    "Reduce": SRC_A_DIMS,
    "ReduceBlockMaxRuntime": SRC_A_DIMS,
    "SubBcastColCustom": SRC_A_DIMS,
    "TransposeDest": SRC_A_DIMS,
    "UnaryBroadcast": SRC_A_DIMS,
}


UNARY_SFPU_OPS = {
    MathOperation.Abs,
    MathOperation.AbsInt32,
    MathOperation.Fill,
    MathOperation.Rand,
    MathOperation.Exp,
    MathOperation.Gelu,
    MathOperation.Reciprocal,
    MathOperation.Relu,
    MathOperation.Rsqrt,
    MathOperation.Sigmoid,
    MathOperation.Silu,
    MathOperation.Sqrt,
    MathOperation.Square,
    MathOperation.Tanh,
    MathOperation.EqualZero,
    MathOperation.NotEqualZero,
    MathOperation.LessThanZero,
    MathOperation.GreaterThanZero,
    MathOperation.LessThanEqualZero,
    MathOperation.GreaterThanEqualZero,
    MathOperation.Signbit,
    MathOperation.Hardsigmoid,
    MathOperation.Celu,
    MathOperation.Elu,
    MathOperation.Hardmish,
    MathOperation.Mish,
    MathOperation.Hardshrink,
    MathOperation.Hardtanh,
    MathOperation.Heaviside,
    MathOperation.Prelu,
    MathOperation.Selu,
    MathOperation.Softshrink,
    MathOperation.Softsign,
    MathOperation.Threshold,
    MathOperation.SigmoidAppx,
    MathOperation.Tanhshrink,
    MathOperation.Xielu,
    MathOperation.Neg,
    MathOperation.Dropout,
    MathOperation.Add1,
    MathOperation.Cbrt,
    MathOperation.Exp2,
    MathOperation.Expm1,
    MathOperation.Rpow,
    MathOperation.Sign,
    MathOperation.UnaryPower,
    MathOperation.UnaryPowerIterative,
    MathOperation.Log,
    MathOperation.Digamma,
    MathOperation.Erf,
    MathOperation.Erfc,
    MathOperation.Erfinv,
    MathOperation.I0,
    MathOperation.I1,
    MathOperation.Lgamma,
    MathOperation.Polygamma,
    MathOperation.Isinf,
    MathOperation.Isposinf,
    MathOperation.Isneginf,
    MathOperation.Isnan,
    MathOperation.Isfinite,
    MathOperation.LogicalNotUnary,
    MathOperation.UnaryGt,
    MathOperation.UnaryLt,
    MathOperation.UnaryGe,
    MathOperation.UnaryLe,
    MathOperation.UnaryEq,
    MathOperation.UnaryNe,
    MathOperation.UnaryMax,
    MathOperation.UnaryMin,
    MathOperation.UnaryMaxInt32,
    MathOperation.UnaryMinInt32,
    MathOperation.BitwiseNot,
    MathOperation.LeftShift,
    MathOperation.RightShift,
    MathOperation.UnaryBitwiseAnd,
    MathOperation.UnaryBitwiseOr,
    MathOperation.UnaryBitwiseXor,
    MathOperation.RsubScalarInt32,
    MathOperation.SumIntCol,
    MathOperation.SumIntRow,
    MathOperation.Fmod,
    MathOperation.Remainder,
    MathOperation.RemainderUint32,
    MathOperation.Rdiv,
    MathOperation.TiledProd,
    MathOperation.Ema,
    MathOperation.Cumprod,
    MathOperation.FillRows,
    MathOperation.FillRowsCt,
    MathOperation.AddRsqrt,
    MathOperation.AddRsqrtScaled,
    MathOperation.CsaIndexRemap,
    MathOperation.CsaIndexRemapOffset,
    MathOperation.Identity,
    MathOperation.CastFp32ToFp16a,
    MathOperation.AltComplexRotate90,
    MathOperation.Softcap,
    MathOperation.TanhDerivative,
    MathOperation.Sin,
    MathOperation.Cos,
    MathOperation.Tan,
    MathOperation.Atan,
    MathOperation.Asin,
    MathOperation.Acos,
    MathOperation.Sinh,
    MathOperation.Cosh,
    MathOperation.Asinh,
    MathOperation.Acosh,
    MathOperation.Atanh,
    MathOperation.Log1p,
    MathOperation.Lrelu,
    MathOperation.QuickGelu,
    MathOperation.GeluTanh,
    MathOperation.GeluDerivative,
}

BINARY_SFPU_OPS = {
    MathOperation.SfpuElwadd,
    MathOperation.SfpuElwmul,
    MathOperation.SfpuElwdiv,
    MathOperation.SfpuElwGt,
    MathOperation.SfpuElwLt,
    MathOperation.SfpuElwLe,
    MathOperation.SfpuElwGe,
    MathOperation.SfpuLogsigmoid,
    MathOperation.SfpuIsclose,
    MathOperation.SfpuMask,
    MathOperation.SfpuMaskPosinf,
    MathOperation.SfpuIntMask,
    MathOperation.SfpuBinaryFmod,
    MathOperation.SfpuBinaryRemainder,
    MathOperation.SfpuElwpow,
    MathOperation.SfpuXlogy,
    MathOperation.SfpuNextafter,
    MathOperation.SfpuNextafterBf16,
    MathOperation.SfpuBitwiseAnd,
    MathOperation.SfpuBitwiseOr,
    MathOperation.SfpuBitwiseXor,
    MathOperation.SfpuFmodInt32,
    MathOperation.SfpuRemainderInt32,
    MathOperation.SfpuRemainderUint32,
    MathOperation.SfpuLgammaStirlingFp32,
    MathOperation.SfpuRsubInt32,
    MathOperation.SfpuDivInt32,
    MathOperation.SfpuGegluTanh,
    MathOperation.SfpuMoeGateSqrtSoftplusAddBias,
    MathOperation.SfpuDivInt32Floor,
    MathOperation.SfpuIntSumAdd,
    MathOperation.SfpuClampedSiluGlu,
    MathOperation.SfpuSituGlu,
    MathOperation.SfpuLogaddexp,
    MathOperation.SfpuLogaddexp2,
    MathOperation.SfpuGcd,
    MathOperation.SfpuLcm,
    MathOperation.SfpuElwRightShift,
    MathOperation.SfpuElwLeftShift,
    MathOperation.SfpuElwLogicalRightShift,
    MathOperation.SfpuReshuffleRows,
    MathOperation.SfpuAbsBw,
    MathOperation.SfpuAcosBw,
    MathOperation.SfpuAsinBw,
    MathOperation.SfpuAsinhBw,
    MathOperation.SfpuAtanhBw,
    MathOperation.SfpuCoshBw,
    MathOperation.SfpuEluBw,
    MathOperation.SfpuErfBw,
    MathOperation.SfpuErfinvBw,
    MathOperation.SfpuExp2Bw,
    MathOperation.SfpuExpm1Bw,
    MathOperation.SfpuHardshrinkBw,
    MathOperation.SfpuHardsigmoidBw,
    MathOperation.SfpuHardswishBw,
    MathOperation.SfpuHardtanhBw,
    MathOperation.SfpuLeakyReluBw,
    MathOperation.SfpuLogBw,
    MathOperation.SfpuLog10Bw,
    MathOperation.SfpuLog1pBw,
    MathOperation.SfpuLog2Bw,
    MathOperation.SfpuLogSigmoidBw,
    MathOperation.SfpuLogitBw,
    MathOperation.SfpuMultigammalnBw,
    MathOperation.SfpuReciprocalBw,
    MathOperation.SfpuReluBw,
    MathOperation.SfpuRelu6Bw,
    MathOperation.SfpuRsqrtBw,
    MathOperation.SfpuSeluBw,
    MathOperation.SfpuSigmoidBw,
    MathOperation.SfpuSiluBw,
    MathOperation.SfpuSinhBw,
    MathOperation.SfpuSoftplusBw,
    MathOperation.SfpuSoftshrinkBw,
    MathOperation.SfpuSqrtBw,
    MathOperation.SfpuSquareBw,
    MathOperation.SfpuTanhBw,
    MathOperation.SfpuCopyDestRows,
    MathOperation.SfpuCopyDestRow,
}


TERNARY_SFPU_OPS = {
    MathOperation.SfpuWhere,
}


_sfpu_tile_checks = [
    reject(
        lambda s, tile, acc: tile.face_r_dim != 16, "Quasar SFPU requires 16-row faces"
    ),
]


class FpuMathSchema(FpuMathSchemaBase):
    _fpu_map: ClassVar = FPU_MAP
    _unpacker_map: ClassVar = UNPACKER_MAP
    _output_dims: ClassVar = OUTPUT_DIMS

    def get_output_dimensions(self, operands):
        if self.operation != "Reduce" or not self.dense_tiles:
            return super().get_output_dimensions(operands)
        src_a = operands.get(self.in0)
        return DENSE_REDUCE_DIMS(
            src_a.dimensions, src_a.tile_shape.tile_dims, self.reduce_dim
        )


class QuasarUnarySfpuMathSchema(UnarySfpuMathSchema):
    _sfpu_cls: ClassVar = UnarySfpu
    _sfpu_ops: ClassVar = UNARY_SFPU_OPS
    _dropout_ops: ClassVar = {"Dropout"}
    _checks: ClassVar = [
        *_sfpu_tile_checks,
        reject(
            lambda s, tile, acc: tile.tile_dims != (32, 32)
            and s.iterations not in ("tile", tile.total_tile_size() // 32),
            "Quasar UnarySfpu on tiny tiles requires whole-tile iterations; use iterations: tile",
        ),
        *UNARY_SFPU_CHECKS,
    ]


class QuasarBinarySfpuMathSchema(BinarySfpuMathSchema):
    _sfpu_cls: ClassVar = BinarySfpu
    _sfpu_ops: ClassVar = BINARY_SFPU_OPS
    _checks: ClassVar = [
        *_sfpu_tile_checks,
        reject(
            lambda s, tile, acc: tile.tile_dims != (32, 32) and s.iterations != 32,
            "Quasar BinarySfpu on tiny tiles requires whole-tile iterations; use iterations: 32",
        ),
        *BINARY_SFPU_CHECKS,
    ]
    _sign_magnitude_ops: ClassVar = {
        "SfpuElwadd",
        "SfpuElwmul",
        "SfpuElwGt",
        "SfpuElwLt",
        "SfpuElwLe",
        "SfpuElwGe",
        "SfpuGcd",
        "SfpuLcm",
    }


class QuasarTernarySfpuMathSchema(TernarySfpuMathSchema):
    _sfpu_cls: ClassVar = TernarySfpu
    _sfpu_ops: ClassVar = TERNARY_SFPU_OPS
    _checks: ClassVar = [*_sfpu_tile_checks, *BINARY_SFPU_CHECKS]


class QuasarTopKSfpuMathSchema(TopKSfpuMathSchema):
    _sfpu_cls: ClassVar = TopKSfpu


MathSchema = Annotated[
    Union[
        FpuMathSchema,
        QuasarUnarySfpuMathSchema,
        QuasarBinarySfpuMathSchema,
        QuasarTernarySfpuMathSchema,
        QuasarTopKSfpuMathSchema,
    ],
    Field(discriminator="type"),
]


class QuasarPackSchema(PackSchema):
    _packer_map: ClassVar = PACKER_MAP


PackEntrySchema = Union[
    QuasarUnarySfpuMathSchema,
    QuasarBinarySfpuMathSchema,
    QuasarTernarySfpuMathSchema,
    QuasarTopKSfpuMathSchema,
    QuasarPackSchema,
]


_WIDE_FORMATS = {DataFormat.Float16, DataFormat.Tf32, DataFormat.Float32}


def _fpu_formats(node):
    if node.src_a is None:
        return {node.dest_format}
    if node.unpack_to_dest.value:
        return set()
    return {o.data_format for o in (node.src_a, node.src_b) if o}


def _allowed_fidelities(node):
    if not isinstance(node.fpu, (EltwiseFpu, MatmulFpu, ReduceFpu)):
        return list(MathFidelity)
    src_a, src_b = node.unpack_A_dst, node.unpack_B_dst
    allowed = [MathFidelity.LoFi]
    if src_a in _WIDE_FORMATS:
        allowed.append(MathFidelity.HiFi2)
    if src_b in _WIDE_FORMATS:
        allowed.append(MathFidelity.HiFi3)
    if src_a in _WIDE_FORMATS and src_b in _WIDE_FORMATS:
        allowed.append(MathFidelity.HiFi4)
    return allowed


QUASAR_FPU_FORMAT_CHECKS = [
    reject(
        lambda node, config: DataFormat.UInt16 in _fpu_formats(node),
        "Quasar FPU can't handle UInt16.",
    ),
    reject(
        lambda node, config: isinstance(node.fpu, DatacopyFpu)
        and not node.unpack_to_dest.value
        and not is_valid_quasar_fpu_path(
            node.unpack_A_src, node.unpack_A_dst, node.dest_format, config.dest_acc
        ),
        lambda node, config: f"Quasar FPU datacopy cannot move "
        f"{node.unpack_A_dst.name} to {node.dest_format.name}",
    ),
    reject(
        lambda node, config: node.math_fidelity not in _allowed_fidelities(node),
        lambda node, config: f"Quasar {node.math_fidelity.name} has redundant "
        f"fidelity phases for SrcA={node.unpack_A_dst.name}, "
        f"SrcB={node.unpack_B_dst.name}; allowed fidelities: "
        f"{', '.join(f.name for f in _allowed_fidelities(node))}",
    ),
]


class OperationSchema(OperationSchemaBase):
    dest_consuming_operations: ClassVar = frozenset({"TransposeDest"})
    _fpu_format_checks: ClassVar = QUASAR_FPU_FORMAT_CHECKS

    math: List[MathSchema] = Field(..., min_length=1)
    pack: List[PackEntrySchema] = Field(..., min_length=1)
