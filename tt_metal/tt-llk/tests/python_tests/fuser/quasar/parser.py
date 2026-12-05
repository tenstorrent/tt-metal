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

from fuser.fpu_node import FpuNode
from fuser.fuser_config import GlobalConfig
from fuser.indexing import InvocationGranularity
from fuser.pack_node import PackNode
from fuser.pipeline_plan import dest_tile_capacity
from fuser.sfpu_node import SfpuNode
from fuser.validator import (
    ELTWISE_DIMS,
    IN0_REQUIRED,
    IN1_REQUIRED,
    INT32_NEEDS_UNPACK_TO_DEST,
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
    require_src_b_tiles,
)
from helpers.chip_architecture import ChipArchitecture
from helpers.format_config import DataFormat, InputOutputFormat
from helpers.llk_params import (
    BroadcastType,
    DestAccumulation,
    EltwiseBinaryReuseDestType,
    MathFidelity,
    MathOperation,
    ReduceDimension,
    ReducePool,
    Transpose,
    UnpackToDest,
)
from helpers.param_config import resolve_quasar_sfpu_variant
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
from .sfpu.binary import _APPROX_MATHOPS as BINARY_APPROX_MATHOPS
from .sfpu.binary import BinarySfpu
from .sfpu.ternary import TernarySfpu
from .sfpu.topk import TopKSfpu
from .sfpu.unary import _APPROX_MATHOPS as UNARY_APPROX_MATHOPS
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


def _validate_math_fidelities(operation, config):
    wide_formats = {DataFormat.Float16, DataFormat.Tf32, DataFormat.Float32}
    config.sentinel.prepare_operation(config, operation)
    output_format = operation._get_pack_nodes()[0].output.data_format
    errors = []
    for index, node in enumerate(operation.math_nodes, start=1):
        if not isinstance(node, FpuNode) or node.math_fidelity == MathFidelity.LoFi:
            continue
        if not isinstance(node.fpu, (EltwiseFpu, MatmulFpu, ReduceFpu)):
            continue
        formats = config.sentinel._infer_node_formats(
            config, node, output_format, operation
        )
        src_a, src_b = formats[1], formats[3]
        if node.unpacker is not None:
            src_a, src_b = node.unpacker.physical_order(src_a, src_b)
        allowed = [MathFidelity.LoFi]
        if src_a in wide_formats:
            allowed.append(MathFidelity.HiFi2)
        if src_b in wide_formats:
            allowed.append(MathFidelity.HiFi3)
        if src_a in wide_formats and src_b in wide_formats:
            allowed.append(MathFidelity.HiFi4)
        if node.math_fidelity not in allowed:
            errors.append(
                f"Math node {index} (Fpu)\n    Quasar "
                f"{node.math_fidelity.name} has redundant fidelity phases for "
                f"SrcA={src_a.name}, SrcB={src_b.name}; "
                f"allowed fidelities: {', '.join(f.name for f in allowed)}"
            )
    if errors:
        raise ValueError("\n".join(errors))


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
            INT32_NEEDS_UNPACK_TO_DEST,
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
        [
            *_matmul_checks,
            require_src_a_tiles((32, 32)),
            require_src_b_tiles((32, 32)),
        ],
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
}


TERNARY_SFPU_OPS = {
    MathOperation.SfpuWhere,
}


def sfpu_reads_approximation_mode(node: dict) -> bool:
    """Whether the kernel of a swept SFPU node reads APPROX, so its approximate variant runs different code."""
    operation = MathOperation[node["operation"]]
    if node["type"] == "UnarySfpu":
        return operation in UNARY_APPROX_MATHOPS
    if node["type"] == "BinarySfpu":
        return operation in BINARY_APPROX_MATHOPS
    return True


def _unpack_to_dest_per_tile(operation) -> None:
    """A datacopy that unpacks to Dest for a unary SFPU op runs one unpack call per tile, as copy_tile does."""
    sfpu_nodes = [
        node
        for node in operation.math_nodes + operation.pack_nodes
        if isinstance(node, SfpuNode)
    ]
    if not sfpu_nodes or not all(isinstance(n.sfpu, UnarySfpu) for n in sfpu_nodes):
        return
    for node in operation.math_nodes:
        if (
            isinstance(node, FpuNode)
            and node.unpack_to_dest.value
            and isinstance(node.fpu, DatacopyFpu)
            and isinstance(node.unpacker, UnpackerA)
        ):
            node.unpacker.granularity = InvocationGranularity.TILE
            node.fpu.granularity = InvocationGranularity.TILE


def _untilize_copy_per_tile(operation) -> None:
    """A datacopy feeding pack_untilize unpacks and copies one tile per call, as pack_untilize_block does."""
    if not operation.pack_nodes or not all(
        isinstance(node, PackNode) and isinstance(node.packer, PackUntilize)
        for node in operation.pack_nodes
    ):
        return
    for node in operation.math_nodes:
        if (
            isinstance(node, FpuNode)
            and not node.unpack_to_dest.value
            and isinstance(node.fpu, DatacopyFpu)
            and isinstance(node.unpacker, UnpackerA)
            and node.unpacker.granularity == InvocationGranularity.ROW
        ):
            for unit in (node.unpacker, node.fpu):
                unit.granularity = InvocationGranularity.TILE
                unit.single_tile_init = True


def _unary_sfpu_block_pack(operation) -> None:
    """A datacopy -> unary SFPU -> pack stage packs each contiguous block in one call, as the unary SFPU kernels do."""
    nodes = operation.math_nodes
    if (
        operation.custom_op
        or len(nodes) != 2
        or not isinstance(nodes[0], FpuNode)
        or not isinstance(nodes[0].fpu, DatacopyFpu)
        or not isinstance(nodes[1], SfpuNode)
        or not isinstance(nodes[1].sfpu, UnarySfpu)
        or nodes[1].sfpu.operation == MathOperation.Ema
        or not operation.pack_nodes
        or not all(
            isinstance(node, PackNode) and type(node.packer) is Packer
            for node in operation.pack_nodes
        )
    ):
        return
    rows, cols = operation.block_tiles_y, operation.block_tiles_x
    if rows * cols == 1:
        return
    for node in operation.pack_nodes:
        if rows > 1 and cols != node.output.tile_count_x:
            return
    for node in operation.pack_nodes:
        node.packer.granularity = InvocationGranularity.BLOCK
        node.packer.block_call = True


def _untilize_one_row_sections(operation) -> None:
    """A pack_untilize stage takes one tile row per Dest section, as pack_untilize_block runs it."""
    if not operation.pack_nodes or not all(
        isinstance(node, PackNode) and isinstance(node.packer, PackUntilize)
        for node in operation.pack_nodes
    ):
        return
    for node in operation.math_nodes + operation.pack_nodes:
        node.block_tiles_y = 1
    operation.block_tiles_y = 1


def _matmul_block_pack(operation, dest_acc: DestAccumulation) -> None:
    """A matmul stage's pack takes a block of full-width tile rows and packs it in one call, as matmul's caller does."""
    if (
        len(operation.math_nodes) != 1
        or not isinstance(operation.math_nodes[0], FpuNode)
        or not isinstance(operation.math_nodes[0].fpu, MatmulFpu)
        or not operation.pack_nodes
        or not all(
            isinstance(node, PackNode) and type(node.packer) is Packer
            for node in operation.pack_nodes
        )
    ):
        return
    width = {node.output.tile_count_x for node in operation.pack_nodes}
    if len(width) != 1:
        return
    width = width.pop()
    capacity = dest_tile_capacity(
        operation.tile_shape, operation.dest_sync, dest_acc == DestAccumulation.Yes
    )
    if width > capacity:
        return
    rows = max(1, min(operation.block_tiles_y, capacity // width))
    for node in operation.math_nodes + operation.pack_nodes:
        node.block_tiles_x = width
        node.block_tiles_y = rows
    operation.block_tiles_x = width
    operation.block_tiles_y = rows
    for node in operation.pack_nodes:
        node.packer.granularity = InvocationGranularity.BLOCK
        node.packer.block_call = True


def apply_production_forms(pipeline, dest_acc: DestAccumulation) -> None:
    """Shape the stages' call patterns as production's callers write them (independent of the case's data route)."""
    for operation in pipeline:
        _untilize_one_row_sections(operation)
        _untilize_copy_per_tile(operation)
        if len(pipeline) == 1:
            _unary_sfpu_block_pack(operation)
        _matmul_block_pack(operation, dest_acc)


class FpuMathSchema(FpuMathSchemaBase):
    _fpu_map: ClassVar = FPU_MAP
    _unpacker_map: ClassVar = UNPACKER_MAP
    _output_dims: ClassVar = OUTPUT_DIMS


class QuasarUnarySfpuMathSchema(UnarySfpuMathSchema):
    _sfpu_cls: ClassVar = UnarySfpu
    _sfpu_ops: ClassVar = UNARY_SFPU_OPS
    _dropout_ops: ClassVar = {"Dropout"}


class QuasarBinarySfpuMathSchema(BinarySfpuMathSchema):
    _sfpu_cls: ClassVar = BinarySfpu
    _sfpu_ops: ClassVar = BINARY_SFPU_OPS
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


def _production_unpack_to_dest(operation, dest_acc: DestAccumulation):
    """The copy node of a datacopy -> one unary SFPU op -> pack stage that production unpacks straight to Dest, else None.

    The SFPU kernels' perf ids take the direct unpack-to-Dest route whenever the conversion is legal
    (resolve_quasar_sfpu_variant), so a copy through SrcA and an A2D datacopy is not what production runs.
    """
    fpu_nodes = [n for n in operation.math_nodes if isinstance(n, FpuNode)]
    sfpu_nodes = [n for n in operation.math_nodes if not isinstance(n, FpuNode)]
    if (
        len(fpu_nodes) != 1
        or len(sfpu_nodes) != 1
        or operation.math_nodes[0] is not fpu_nodes[0]
    ):
        return None
    copy, sfpu = fpu_nodes[0], sfpu_nodes[0].sfpu
    pack_nodes = operation._get_pack_nodes()
    if (
        not isinstance(copy.fpu, DatacopyFpu)
        or not isinstance(copy.unpacker, UnpackerA)
        or not isinstance(sfpu, UnarySfpu)
        or len(pack_nodes) != 1
        or len(operation.pack_nodes) != 1
        or copy.src_a.tile_shape.tile_dims != (32, 32)
        or copy.reuse_dest != EltwiseBinaryReuseDestType.NONE
        or copy.broadcast_type != BroadcastType.None_
        or Transpose.Yes in (copy.transpose_faces, copy.transpose_within_face)
    ):
        return None
    variant = resolve_quasar_sfpu_variant(
        sfpu.operation,
        InputOutputFormat(copy.src_a.data_format, pack_nodes[0].output.data_format),
        dest_acc,
    )
    return copy if variant is not None and variant.unpack_to_dest else None


def route_unpack_to_dest(
    pipeline, dest_acc: DestAccumulation, use_dvalid: bool
) -> bool:
    """Unpack to Dest as production does, in a pipeline whose every unpack can (a to-Dest pipeline has no SrcA/SrcB unpack).

    Returns whether a copy was rerouted.
    """
    if use_dvalid or len({operation.dest_sync for operation in pipeline}) != 1:
        return False
    copies = []
    for operation in pipeline:
        for node in operation.math_nodes:
            if not isinstance(node, FpuNode) or node.unpacker is None:
                continue
            if node.unpack_to_dest.value:
                continue
            if _production_unpack_to_dest(operation, dest_acc) is not node:
                return False
            copies.append((operation, node))
    for operation, copy in copies:
        copy.unpack_to_dest = UnpackToDest.Yes
        _unpack_to_dest_per_tile(operation)
    return bool(copies)


class OperationSchema(OperationSchemaBase):
    dest_consuming_operations: ClassVar = frozenset({"TransposeDest"})

    def _validate_sfpu_tile_shape(self, tile_shape, schemas):
        for schema in schemas:
            if not isinstance(schema, (UnarySfpuMathSchema, BinarySfpuMathSchema)):
                continue
            if tile_shape.face_r_dim != 16:
                raise ValueError("Quasar SFPU requires 16-row faces")
            if tile_shape.tile_dims == (32, 32):
                continue
            if isinstance(schema, UnarySfpuMathSchema):
                allowed_iterations = ("tile", tile_shape.total_tile_size() // 32)
                recommended = "tile"
            elif isinstance(schema, TernarySfpuMathSchema):
                continue  # Ternary iterations are already per face and fixed at eight.
            else:
                # Binary iterations: 32 supplies eight row-pair iterations to each selected face.
                allowed_iterations = (32,)
                recommended = 32
            if schema.iterations not in allowed_iterations:
                raise ValueError(
                    f"Quasar {schema.type} on tiny tiles requires whole-tile iterations; "
                    f"use iterations: {recommended}"
                )

    math: List[MathSchema] = Field(..., min_length=1)
    pack: List[PackEntrySchema] = Field(..., min_length=1)

    def to_l1_operation(self, operands, dest_acc=False):
        operation = super().to_l1_operation(operands, dest_acc)
        config = GlobalConfig(
            architecture=ChipArchitecture.QUASAR,
            dest_acc=DestAccumulation(dest_acc),
        )
        _validate_math_fidelities(operation, config)
        _unpack_to_dest_per_tile(operation)
        return operation
