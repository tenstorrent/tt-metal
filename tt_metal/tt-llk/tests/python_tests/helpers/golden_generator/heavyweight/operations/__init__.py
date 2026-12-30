# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Operations, each declaring a chain of data-transfer blocks.

The operations live in :mod:`.pipelines`. Everything here is the machinery
that builds and runs them. Ask the factory for the golden you want::

    get_golden(MatmulSpec(MathFidelity.HiFi4), QUASAR)

The pipeline classes are exported too, for a caller subclassing one or passing
``blocks=`` directly.
"""

from .arch import (
    BLACKHOLE,
    QUASAR,
    WORMHOLE,
    Arch,
    ArchProfile,
    get_golden,
    profile_for,
)
from .chain import (
    Chain,
    Dest,
    In,
    Out,
    Reg,
    Registers,
    Slot,
    SrcS,
    StageRecord,
    Step,
)
from .golden import FoldLayout, Golden, OpConfig, PackEffects, SfpuModel
from .pipelines.datacopy import DataCopyGolden
from .pipelines.eltwise import EltwiseBinaryGolden
from .pipelines.matmul import MatmulGolden, MatmulLayout
from .pipelines.mul_reduce_scalar import MulReduceScalarGolden
from .pipelines.reduce import ReduceGolden
from .pipelines.reuse_dest import EltwiseBinaryReuseDestGolden, ReuseDestLayout
from .pipelines.sfpu import (
    Add,
    Addcdiv,
    Addcmul,
    BinopWithScalar,
    Fill,
    Lerp,
    Mac,
    SfpuGolden,
    SfpuOp,
    SnakeBeta,
    Square,
    Swiglu,
    Typecast,
    Where,
)
from .pipelines.sfpu_binary import BinarySfpu
from .pipelines.sfpu_binary_bcast import SfpuBinaryBcast, SfpuMulBcastScalar
from .pipelines.sfpu_cumsum import Cumsum, Scan
from .pipelines.sfpu_ema import Ema, EmaChain
from .pipelines.sfpu_max_pool import SfpuMaxPoolWithIndices
from .pipelines.sfpu_reduce import SfpuReduce
from .pipelines.sfpu_reshuffle_rows import ReshuffleRows
from .pipelines.sfpu_topk import INDEX_FORMAT as TOPK_INDEX_FORMAT
from .pipelines.sfpu_topk import XL_INDEX_FORMAT as TOPK_XL_INDEX_FORMAT
from .pipelines.sfpu_topk import (
    TopKDest,
    TopKGolden,
    TopKStage,
    TopKXLGolden,
    xl_tiles_per_chunk,
)
from .pipelines.sfpu_unary import (
    Abs,
    Clamp,
    Dropout,
    Exp,
    Extremum,
    Lrelu,
    MathFunction,
    Negative,
    ReluMax,
    ReluMin,
    Rounding,
    RoundingOp,
    Signbit,
    UnaryFunction,
    UnaryMaxMin,
    ZeroComp,
    ZeroCompare,
)
from .pipelines.sfpu_welfords import (
    TwoPassFinalize,
    TwoPassMode,
    Welfords,
    WelfordsLayout,
    WelfordsSlot,
    WelfordsTwoPass,
)
from .specs import (
    OP_SPECS,
    DataCopySpec,
    EltwiseBinaryReuseDestSpec,
    EltwiseBinarySpec,
    MatmulSpec,
    MulReduceScalarSpec,
    Op,
    OpSpec,
    ReduceSpec,
    SfpuSpec,
    TopKSpec,
    TopKXLSpec,
)

__all__ = [
    "BLACKHOLE",
    "QUASAR",
    "WORMHOLE",
    "OP_SPECS",
    "Arch",
    "ArchProfile",
    "DataCopySpec",
    "EltwiseBinaryReuseDestSpec",
    "EltwiseBinarySpec",
    "MatmulSpec",
    "MulReduceScalarSpec",
    "OpSpec",
    "ReduceSpec",
    "SfpuSpec",
    "TopKSpec",
    "TopKXLSpec",
    "profile_for",
    "Add",
    "Addcdiv",
    "Addcmul",
    "BinarySfpu",
    "BinopWithScalar",
    "Chain",
    "DataCopyGolden",
    "Dest",
    "EltwiseBinaryGolden",
    "EltwiseBinaryReuseDestGolden",
    "Fill",
    "Lerp",
    "Mac",
    "SnakeBeta",
    "FoldLayout",
    "Golden",
    "In",
    "ReduceGolden",
    "MatmulGolden",
    "MatmulLayout",
    "MulReduceScalarGolden",
    "OpConfig",
    "Out",
    "PackEffects",
    "Reg",
    "Registers",
    "ReuseDestLayout",
    "SfpuGolden",
    "SfpuModel",
    "SfpuOp",
    "SfpuBinaryBcast",
    "SfpuMulBcastScalar",
    "SfpuMaxPoolWithIndices",
    "SfpuReduce",
    "Square",
    "Swiglu",
    "Cumsum",
    "Scan",
    "Ema",
    "EmaChain",
    "ReshuffleRows",
    "TOPK_INDEX_FORMAT",
    "TOPK_XL_INDEX_FORMAT",
    "TopKGolden",
    "TopKDest",
    "TopKStage",
    "TopKXLGolden",
    "xl_tiles_per_chunk",
    "Abs",
    "Clamp",
    "Dropout",
    "Exp",
    "Extremum",
    "Lrelu",
    "MathFunction",
    "Negative",
    "ReluMax",
    "ReluMin",
    "Rounding",
    "RoundingOp",
    "Signbit",
    "UnaryFunction",
    "UnaryMaxMin",
    "ZeroComp",
    "ZeroCompare",
    "TwoPassFinalize",
    "TwoPassMode",
    "Welfords",
    "WelfordsLayout",
    "WelfordsSlot",
    "WelfordsTwoPass",
    "Slot",
    "SrcS",
    "Op",
    "StageRecord",
    "Step",
    "Typecast",
    "Where",
    "get_golden",
]
