# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

"""Blackhole fuser config parser.

All the arch-specific configuration lives in plain dicts at the top of the file.
The shared base classes in fuser.validator read these dicts to run validation and
build runtime objects, so this file only needs to define the data and thin subclasses.

To add a new FPU op, add one entry to FPU_MAP with its factory and checks,
and one to OUTPUT_DIMS for output dimension computation.
"""

from typing import Annotated, ClassVar, List, Union

from fuser.fpu_node import FpuNode
from fuser.validator import (
    DATACOPY_TILE_32X32_ONLY,
    DEST_TO_SRCA_NEEDS_ACC,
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
    NO_COL_ROW_BCAST_32X16,
    NO_REUSE_DEST,
    NO_TRANSPOSE,
    NO_TRANSPOSE_FACES,
    NO_TRANSPOSE_UNPACK_TO_DEST,
    NO_UNPACK_TO_DEST,
    PACK_FULL_TILE_ONLY,
    PACK_NO_BLOCK_FLOAT,
    PACK_NO_L1_ACC,
    REDUCE_PARAMS_REQUIRED,
    SCALAR_BCAST_NO_TRANSPOSE_FACES,
    SRC_A_DIMS,
    SUB_BCAST_COL_REQUIRED,
    TRANSPOSE_NEEDS_FULL_TILE,
    TRANSPOSE_WITHIN_FACE_REQUIRED,
    WH_BH_FPU_FORMAT_CHECKS,
    WH_BH_PACK_FORMAT_CHECKS,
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
from helpers.format_config import DataFormat
from helpers.llk_params import (
    AccToDest,
    BroadcastType,
    MathOperation,
    ReduceDimension,
    Tilize,
    Transpose,
    UnpackToDest,
)
from pydantic import Field

from .fpu.datacopy import DatacopyFpu
from .fpu.eltwise import EltwiseFpu
from .fpu.matmul import MatmulFpu
from .fpu.matmul_no_mop import MatmulNoMopFpu
from .fpu.reduce import ReduceFpu
from .fpu.reduce_block_max import ReduceBlockMaxFpu
from .fpu.reduce_block_max_runtime import ReduceBlockMaxRuntimeFpu
from .fpu.sub_bcast_col_custom import SubBcastColCustomFpu
from .fpu.transpose_dest import TransposeDestFpu
from .packer.packer import Packer, self_tilized
from .packer.untilize import PackUntilize
from .sfpu.binary import BinarySfpu
from .sfpu.ternary import TernarySfpu
from .sfpu.topk import TopKSfpu
from .sfpu.unary import UnarySfpu
from .unpacker.matmul import MatmulUnpacker
from .unpacker.reduce import ReduceUnpacker
from .unpacker.reduce_block_max import ReduceBlockMaxUnpacker
from .unpacker.reduce_block_max_runtime import ReduceBlockMaxRuntimeUnpacker
from .unpacker.reduce_tilize_a import UnpackReduceTilize
from .unpacker.sub_bcast_col_custom import SubBcastColCustomUnpacker
from .unpacker.tilize_a import UnpackerTilizeA
from .unpacker.transpose_dest import TransposeDestUnpacker
from .unpacker.unpack_a import UnpackerA
from .unpacker.unpack_ab import UnpackerAB

_reduce_col_only = reject(
    lambda s, a, b: s.operation != "Reduce" or s.reduce_dim != ReduceDimension.Column,
    "unpacker can only be paired with a column reduce (operation: Reduce, reduce_dim: REDUCE_COL)",
)

UNPACKER_MAP = {
    "UnpackerA": (
        lambda s: UnpackerA(),
        [IN0_REQUIRED, NO_TRANSPOSE_UNPACK_TO_DEST],
    ),
    "UnpackerAB": (
        lambda s: UnpackerAB(),
        [IN0_REQUIRED, IN1_REQUIRED, SCALAR_BCAST_NO_TRANSPOSE_FACES],
    ),
    "UnpackerTilizeA": (
        lambda s: UnpackerTilizeA(),
        [
            IN0_REQUIRED,
            NO_BROADCAST,
            NO_TRANSPOSE,
            require_src_a_tiles(
                (1, 32),
                (2, 32),
                (4, 32),
                (8, 32),
                (16, 32),
                (32, 32),
            ),
        ],
    ),
    "MatmulUnpacker": (
        lambda s: MatmulUnpacker(),
        [IN0_REQUIRED, IN1_REQUIRED, NO_TRANSPOSE_FACES],
    ),
    "ReduceUnpacker": (
        lambda s: ReduceUnpacker(s.reduce_dim, s.reduce_pool),
        [IN0_REQUIRED, IN1_REQUIRED],
    ),
    "ReduceBlockMaxUnpacker": (
        lambda s: ReduceBlockMaxUnpacker(),
        [IN0_REQUIRED, IN1_REQUIRED],
    ),
    "ReduceBlockMaxRuntimeUnpacker": (
        lambda s: ReduceBlockMaxRuntimeUnpacker(),
        [IN0_REQUIRED, IN1_REQUIRED],
    ),
    "SubBcastColCustomUnpacker": (
        lambda s: SubBcastColCustomUnpacker(),
        [IN0_REQUIRED, IN1_REQUIRED],
    ),
    "TransposeDestUnpacker": (
        lambda s: TransposeDestUnpacker(),
        [],
    ),
    "UnpackReduceTilize": (
        lambda s: UnpackReduceTilize(s.reduce_pool),
        [
            IN0_REQUIRED,
            IN1_REQUIRED,
            NO_BROADCAST,
            NO_TRANSPOSE,
            NO_UNPACK_TO_DEST,
            _reduce_col_only,
            require_src_a_tiles((32, 32), (16, 32), (8, 32), (4, 32), (2, 32), (1, 32)),
        ],
    ),
}

_eltwise_checks = [
    DEST_TO_SRCA_NEEDS_ACC,
    *eltwise_unpacker_rules,
    TRANSPOSE_NEEDS_FULL_TILE,
    NO_UNPACK_TO_DEST,
    NO_COL_ROW_BCAST_32X16,
    NO_BROADCAST_REUSE_DEST,
    NO_BROADCAST_ACC_TO_DEST,
]
_eltwise_lofi_checks = [*_eltwise_checks, LOFI_ONLY]

# Configs the BH LLK refuses (llk_math_matmul.h and experimental/llk_math_reduce_custom.h
# assert them), documents as unsupported (llk_math_transpose_dest.h) or never accumulates
# (llk_math_eltwise_unary_datacopy.h: B2D broadcasts only)
_matmul_transpose_full_in1 = reject(
    lambda s, a, b: b is not None
    and s.transpose_within_face == Transpose.Yes
    and b.tile_shape.tile_dims in ((32, 16), (16, 32)),
    "Matmul transpose is not supported with 32x16 or 16x32 in1 tiles",
)
_block_max_16x32_no_dest_acc = reject(
    lambda s, a, b: s._dest_acc
    and a is not None
    and a.tile_shape.tile_dims == (16, 32),
    "16x32 reduce_block_max_row is not supported with dest_acc",
)
_datacopy_acc_needs_broadcast = reject(
    lambda s, a, b: s.acc_to_dest == AccToDest.Yes
    and s.broadcast_type == BroadcastType.None_,
    "Datacopy acc_to_dest needs a broadcast: the math datacopy accumulates only for B2D broadcasts",
)
_transpose_dest_16b_needs_faces = reject(
    lambda s, a, b: not s._dest_acc and s.transpose_faces == Transpose.No,
    "TransposeDest of a 16-bit Dst always transposes the faces too: set transpose_faces",
)

_matmul_checks = [
    _matmul_transpose_full_in1,
    NO_REUSE_DEST,
    MATMUL_OPERAND_DIMS,
    forced_unpackers("MatmulUnpacker"),
    MATMUL_INNER_TILE_DIMS,
]

# llk_unpack_A.h static_asserts it ("Not supported configuration when unpacking to dest!")
_datacopy_acc_not_to_dest = reject(
    lambda s, a, b: s.acc_to_dest == AccToDest.Yes
    and s.unpack_to_dest == UnpackToDest.Yes,
    "Datacopy acc_to_dest is not supported with unpack_to_dest",
)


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
            DATACOPY_TILE_32X32_ONLY,
            _datacopy_acc_needs_broadcast,
            _datacopy_acc_not_to_dest,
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
    "Reduce": (
        lambda s: ReduceFpu(s.reduce_dim, s.reduce_pool),
        [
            NO_REUSE_DEST,
            REDUCE_PARAMS_REQUIRED,
            forced_unpackers("ReduceUnpacker", "UnpackReduceTilize"),
        ],
    ),
    "ReduceBlockMax": (
        lambda s: ReduceBlockMaxFpu(),
        [
            NO_REUSE_DEST,
            forced_unpackers("ReduceBlockMaxUnpacker"),
            require_src_a_tiles((32, 32), (16, 32)),
            _block_max_16x32_no_dest_acc,
        ],
    ),
    "ReduceBlockMaxRuntime": (
        lambda s: ReduceBlockMaxRuntimeFpu(),
        [
            NO_REUSE_DEST,
            forced_unpackers("ReduceBlockMaxRuntimeUnpacker"),
            require_src_a_tiles((32, 32), (16, 32)),
            _block_max_16x32_no_dest_acc,
        ],
    ),
    "SubBcastColCustom": (
        lambda s: SubBcastColCustomFpu(),
        [
            NO_REUSE_DEST,
            forced_unpackers("SubBcastColCustomUnpacker"),
            SUB_BCAST_COL_REQUIRED,
            require_src_a_tiles((32, 32)),
        ],
    ),
    "TransposeDest": (
        lambda s: TransposeDestFpu(),
        [
            NO_REUSE_DEST,
            forced_unpackers("TransposeDestUnpacker"),
            TRANSPOSE_WITHIN_FACE_REQUIRED,
            _transpose_dest_16b_needs_faces,
            require_dest_tiles((32, 32)),
        ],
    ),
}

PACKER_MAP = {
    "Packer": (Packer, [L1_ACC_FORMAT_SUPPORTED]),
    "PackUntilize": (
        PackUntilize,
        [PACK_FULL_TILE_ONLY, PACK_NO_BLOCK_FLOAT, PACK_NO_L1_ACC],
    ),
}

OUTPUT_DIMS = {
    "Elwadd": ELTWISE_DIMS,
    "Elwmul": ELTWISE_DIMS,
    "Elwsub": ELTWISE_DIMS,
    "Datacopy": SRC_A_DIMS,
    "Matmul": MATMUL_DIMS,
    "MatmulNoMop": MATMUL_DIMS,
    "Reduce": SRC_A_DIMS,
    "ReduceBlockMax": SRC_A_DIMS,
    "ReduceBlockMaxRuntime": SRC_A_DIMS,
    "SubBcastColCustom": SRC_A_DIMS,
    "TransposeDest": SRC_A_DIMS,
}

UNARY_SFPU_OPS = {
    MathOperation.Abs,
    MathOperation.Acosh,
    MathOperation.Asinh,
    MathOperation.Atanh,
    MathOperation.Celu,
    MathOperation.Cos,
    MathOperation.Elu,
    MathOperation.Exp,
    MathOperation.Exp2,
    MathOperation.Fill,
    MathOperation.Gelu,
    MathOperation.Hardsigmoid,
    MathOperation.Log,
    MathOperation.Log1p,
    MathOperation.Neg,
    MathOperation.Reciprocal,
    MathOperation.ReluMax,
    MathOperation.ReluMin,
    MathOperation.Rsqrt,
    MathOperation.Silu,
    MathOperation.Sin,
    MathOperation.Sqrt,
    MathOperation.Square,
    MathOperation.Tanh,
    MathOperation.Threshold,
}

BINARY_SFPU_OPS = {
    MathOperation.SfpuElwadd,
    MathOperation.SfpuElwmul,
    MathOperation.SfpuElwsub,
    MathOperation.SfpuElwLeftShift,
    MathOperation.SfpuElwRightShift,
    MathOperation.SfpuElwLogicalRightShift,
    MathOperation.SfpuXlogy,
    MathOperation.SfpuNextafter,
    MathOperation.SfpuNextafterBf16,
    MathOperation.SfpuAddTopRow,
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
}


TERNARY_SFPU_OPS = {
    MathOperation.SfpuWhere,
}


class FpuMathSchema(FpuMathSchemaBase):
    _fpu_map: ClassVar = FPU_MAP
    _unpacker_map: ClassVar = UNPACKER_MAP
    _output_dims: ClassVar = OUTPUT_DIMS


class BlackholeUnarySfpuMathSchema(UnarySfpuMathSchema):
    _sfpu_cls: ClassVar = UnarySfpu
    _sfpu_ops: ClassVar = UNARY_SFPU_OPS


class BlackholeBinarySfpuMathSchema(BinarySfpuMathSchema):
    _sfpu_cls: ClassVar = BinarySfpu
    _sfpu_ops: ClassVar = BINARY_SFPU_OPS


class BlackholeTernarySfpuMathSchema(TernarySfpuMathSchema):
    _sfpu_cls: ClassVar = TernarySfpu
    _sfpu_ops: ClassVar = TERNARY_SFPU_OPS


class BlackholeTopKSfpuMathSchema(TopKSfpuMathSchema):
    _sfpu_cls: ClassVar = TopKSfpu


MathSchema = Annotated[
    Union[
        FpuMathSchema,
        BlackholeUnarySfpuMathSchema,
        BlackholeBinarySfpuMathSchema,
        BlackholeTernarySfpuMathSchema,
        BlackholeTopKSfpuMathSchema,
    ],
    Field(discriminator="type"),
]


class BlackholePackSchema(PackSchema):
    _packer_map: ClassVar = PACKER_MAP


PackEntrySchema = Union[
    BlackholeUnarySfpuMathSchema,
    BlackholeBinarySfpuMathSchema,
    BlackholeTernarySfpuMathSchema,
    BlackholeTopKSfpuMathSchema,
    BlackholePackSchema,
]


# test_unpack_tilize.py skips a Bfp8_b input: its shared exponents don't survive a row-major read
_tilize_no_bfp8_input = reject(
    lambda node, config: isinstance(
        node.unpacker, (UnpackerTilizeA, UnpackReduceTilize)
    )
    and node.src_a.data_format == DataFormat.Bfp8_b,
    "tilize unpackers do not support a Bfp8_b input",
)

# The experimental custom ops' own tests run only these in0 formats
# (test_eltwise_bcast_col_custom.py, test_reduce_block_max.py)
_CUSTOM_OP_IN0_FORMATS = {
    SubBcastColCustomUnpacker: (DataFormat.Float16_b, DataFormat.Float32),
    ReduceBlockMaxUnpacker: (DataFormat.Float16_b,),
    ReduceBlockMaxRuntimeUnpacker: (DataFormat.Float16_b,),
}
# llk_math_eltwise_unary_datacopy.h asserts "acc_to_dest broadcast needs a set dst_format other than UInt16"
_datacopy_acc_no_uint16 = reject(
    lambda node, config: isinstance(node.fpu, DatacopyFpu)
    and node.acc_to_dest == AccToDest.Yes
    and node.unpack_A_dst == DataFormat.UInt16,
    "Datacopy acc_to_dest does not support UInt16",
)

_custom_op_tested_formats = reject(
    lambda node, config: any(
        isinstance(node.unpacker, u) and node.src_a.data_format not in f
        for u, f in _CUSTOM_OP_IN0_FORMATS.items()
    ),
    "this experimental op is tested only with other in0 formats",
)


class OperationSchema(OperationSchemaBase):
    dest_consuming_operations: ClassVar = frozenset({"TransposeDest"})
    _fpu_format_checks: ClassVar = [
        *WH_BH_FPU_FORMAT_CHECKS,
        _tilize_no_bfp8_input,
        _custom_op_tested_formats,
        _datacopy_acc_no_uint16,
    ]
    _pack_format_checks: ClassVar = WH_BH_PACK_FORMAT_CHECKS

    math: List[MathSchema] = Field(..., min_length=1)
    pack: List[PackEntrySchema] = Field(..., min_length=1)

    def _unique_unpackers(self) -> set:
        return {
            m.unpacker
            for m in self.math
            if isinstance(m, FpuMathSchema) and m.unpacker is not None
        }

    def _arch_validate(self):
        unique_unpackers = self._unique_unpackers()

        if len(unique_unpackers) > 1 and "UnpackerTilizeA" in unique_unpackers:
            raise ValueError(
                "UnpackerTilizeA cannot be combined with other unpackers on BH"
            )
        # unpack_tilize_pack_untilize.yaml lists wormhole and quasar only
        if "UnpackerTilizeA" in unique_unpackers and any(
            getattr(p, "packer", None) == "PackUntilize" for p in self.pack
        ):
            raise ValueError(
                "UnpackerTilizeA cannot be combined with PackUntilize on BH"
            )
        # The reduce mask doesn't hold under _llk_pack_untilize_, in either PackMode
        if any(getattr(p, "packer", None) == "PackUntilize" for p in self.pack) and any(
            getattr(m, "operation", None) == "Reduce"
            and getattr(m, "reduce_dim", None) != ReduceDimension.Row
            for m in self.math
        ):
            raise ValueError(
                "a column or scalar Reduce cannot be packed with PackUntilize on BH"
            )

    def validate_formats(self, operation, config, blocks):
        super().validate_formats(operation, config, blocks)
        # The packer's tilize workaround is set once per operation, and these inputs need it off
        widths = {
            self_tilized(node)
            for node in operation.math_nodes
            if isinstance(node, FpuNode) and isinstance(node.unpacker, UnpackerTilizeA)
        }
        if len(widths) > 1:
            raise ValueError(
                "UnpackerTilizeA inputs in one operation must all be 8-bit or all wider"
            )

    def _arch_kwargs(self) -> dict:
        tilize = (
            Tilize.Yes if "UnpackerTilizeA" in self._unique_unpackers() else Tilize.No
        )
        return {"bh_tilize": tilize}
