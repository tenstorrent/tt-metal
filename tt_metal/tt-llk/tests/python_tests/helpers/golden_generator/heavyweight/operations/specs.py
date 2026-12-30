# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""What a test can ask :func:`get_golden` for, and with which arguments.

Each operation has a frozen spec naming its arguments with their types, so a
wrong or missing one fails where the spec is written.
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, ClassVar, Optional, Union

from helpers.llk_params import (
    BroadcastType,
    DataCopyType,
    EltwiseBinaryReuseDestType,
    MathFidelity,
    MathOperation,
    ReduceDimension,
    ReducePool,
    TopKSortDirection,
    Transpose,
)

from .pipelines.sfpu import SfpuOp
from .pipelines.sfpu_topk import TopKDest, TopKStage

if TYPE_CHECKING:
    from .arch import ArchProfile
    from .golden import Golden


class Op(Enum):
    """The operations this package models.

    An enum rather than the pipeline classes, so it cannot collide with the
    lightweight golden's ``MatmulGolden`` and friends in a test importing both.
    """

    DataCopy = auto()
    EltwiseBinary = auto()
    Matmul = auto()
    EltwiseBinaryReuseDest = auto()
    Reduce = auto()
    MulReduceScalar = auto()
    Sfpu = auto()
    TopK = auto()
    TopKXL = auto()


@dataclass(frozen=True)
class DataCopySpec:
    """``Op.DataCopy``.

    `data_copy_type` names the src register the copy goes through. None goes
    straight to Dest wherever the harness unpacks to Dest. `tilize_ct_dim`
    says the input holds whole rows of that many tiles, which the unpacker
    tilizes, and `untilize_ct_dim` that the packer writes whole rows.
    `transpose` is the kernel's ``UNPACK_TRANS_FACES`` with
    ``UNPACK_TRANS_WITHIN_FACE``, which transposes every 32x32 tile.
    `transpose_dest_faces` runs the kernel's transpose_dest after the copy:
    None skips it, and otherwise it is ``MATH_TRANSPOSE_FACES``.
    `unpack_to_dest` is the harness's flag, when the test sets it itself.
    `broadcast` is the kernel's ``BROADCAST_TYPE``. `acc_to_dest` copies two
    operands into one Dest, the second overwriting the first or, with True,
    adding onto it. None copies one operand.
    """

    data_copy_type: Optional[DataCopyType] = None
    tilize_ct_dim: Optional[int] = None
    untilize_ct_dim: Optional[int] = None
    transpose: Transpose = Transpose.No
    transpose_dest_faces: Optional[Transpose] = None
    unpack_to_dest: Optional[bool] = None
    broadcast: BroadcastType = BroadcastType.None_
    acc_to_dest: Optional[bool] = None
    OP: ClassVar[Op] = Op.DataCopy

    def build(self, pipeline: type, arch: "ArchProfile") -> "Golden":
        return pipeline(
            self.data_copy_type,
            arch=arch,
            tilize_ct_dim=self.tilize_ct_dim,
            untilize_ct_dim=self.untilize_ct_dim,
            transpose=self.transpose,
            transpose_dest_faces=self.transpose_dest_faces,
            unpack_to_dest=self.unpack_to_dest,
            broadcast=self.broadcast,
            acc_to_dest=self.acc_to_dest,
        )


@dataclass(frozen=True)
class EltwiseBinarySpec:
    """``Op.EltwiseBinary``. `broadcast` is the kernel's ``BROADCAST_TYPE``,
    which the FPU applies to SrcB. `sfpu` is an SFPU op on one Dest tile,
    which runs on each output tile before the pack."""

    operation: MathOperation
    math_fidelity: MathFidelity
    broadcast: BroadcastType = BroadcastType.None_
    sfpu: Optional[SfpuOp] = None
    OP: ClassVar[Op] = Op.EltwiseBinary

    def build(self, pipeline: type, arch: "ArchProfile") -> "Golden":
        return pipeline(
            self.operation,
            self.math_fidelity,
            arch=arch,
            broadcast=self.broadcast,
            sfpu=self.sfpu,
        )


@dataclass(frozen=True)
class MatmulSpec:
    """``Op.Matmul``."""

    math_fidelity: MathFidelity
    OP: ClassVar[Op] = Op.Matmul

    def build(self, pipeline: type, arch: "ArchProfile") -> "Golden":
        return pipeline(self.math_fidelity, arch=arch)


@dataclass(frozen=True)
class EltwiseBinaryReuseDestSpec:
    """``Op.EltwiseBinaryReuseDest``."""

    operation: MathOperation
    math_fidelity: MathFidelity
    reuse_dest_type: EltwiseBinaryReuseDestType
    OP: ClassVar[Op] = Op.EltwiseBinaryReuseDest

    def build(self, pipeline: type, arch: "ArchProfile") -> "Golden":
        return pipeline(
            self.operation, self.math_fidelity, self.reuse_dest_type, arch=arch
        )


@dataclass(frozen=True)
class ReduceSpec:
    """``Op.Reduce``. `math_fidelity` applies to SUM and AVG, since MAX compares.
    `tilize_ct_dim` says the data holds whole rows of that many tiles, which
    the unpacker tilizes."""

    reduce_dim: ReduceDimension
    pool_type: ReducePool
    math_fidelity: MathFidelity = MathFidelity.LoFi
    tilize_ct_dim: Optional[int] = None
    OP: ClassVar[Op] = Op.Reduce

    def build(self, pipeline: type, arch: "ArchProfile") -> "Golden":
        return pipeline(
            self.reduce_dim,
            self.pool_type,
            self.math_fidelity,
            arch=arch,
            tilize_ct_dim=self.tilize_ct_dim,
        )


@dataclass(frozen=True)
class MulReduceScalarSpec:
    """``Op.MulReduceScalar``, the reduce tail of mul_reduce_scalar. `scaler`
    is the float the kernel fills into SrcB row 0, and `math_fidelity` applies
    to both pools."""

    scaler: float = 1.0
    math_fidelity: MathFidelity = MathFidelity.LoFi
    OP: ClassVar[Op] = Op.MulReduceScalar

    def build(self, pipeline: type, arch: "ArchProfile") -> "Golden":
        return pipeline(self.scaler, self.math_fidelity, arch=arch)


@dataclass(frozen=True)
class SfpuSpec:
    """``Op.Sfpu``. `op` runs on each tile in Dest, between the copy into Dest
    and the pack, or with `unpack_to_srcs` in SrcS. `unpack_to_dest` and
    `unpack_to_srcs` are the harness's flags: for Dest, True unpacks straight
    to it, and False goes through SrcA, as the kernel's A2D datacopy does."""

    op: SfpuOp
    unpack_to_dest: bool = True
    unpack_to_srcs: bool = False
    OP: ClassVar[Op] = Op.Sfpu

    def build(self, pipeline: type, arch: "ArchProfile") -> "Golden":
        return pipeline(
            self.op,
            arch=arch,
            unpack_to_dest=self.unpack_to_dest,
            unpack_to_srcs=self.unpack_to_srcs,
        )


@dataclass(frozen=True)
class TopKSpec:
    """``Op.TopK``. `k` and `sort_direction` are the kernel's ``TOPK_K`` and
    ``TOPK_SORT_DIRECTION``. `stage` picks the result tile a run packs, the
    values or their indices, as each packs in its own format. `dest` is how
    the kernel stages the tiles in Dest."""

    k: int
    sort_direction: TopKSortDirection
    stage: TopKStage
    dest: TopKDest = TopKDest.DEST16
    OP: ClassVar[Op] = Op.TopK

    def build(self, pipeline: type, arch: "ArchProfile") -> "Golden":
        return pipeline(
            self.k, self.sort_direction, self.stage, arch=arch, dest=self.dest
        )


@dataclass(frozen=True)
class TopKXLSpec:
    """``Op.TopKXL``. `k` is the kernel's ``TOPK_XL_K``. `stage` picks the
    region a run packs, the values or their positions in the row."""

    k: int
    stage: TopKStage
    OP: ClassVar[Op] = Op.TopKXL

    def build(self, pipeline: type, arch: "ArchProfile") -> "Golden":
        return pipeline(self.k, self.stage, arch=arch)


#: One spec per operation, naming its arguments with their types.
OP_SPECS = (
    DataCopySpec,
    EltwiseBinarySpec,
    MatmulSpec,
    EltwiseBinaryReuseDestSpec,
    ReduceSpec,
    MulReduceScalarSpec,
    SfpuSpec,
    TopKSpec,
    TopKXLSpec,
)

OpSpec = Union[
    DataCopySpec,
    EltwiseBinarySpec,
    MatmulSpec,
    EltwiseBinaryReuseDestSpec,
    ReduceSpec,
    MulReduceScalarSpec,
    SfpuSpec,
    TopKSpec,
    TopKXLSpec,
]


__all__ = [
    "OP_SPECS",
    "DataCopySpec",
    "EltwiseBinaryReuseDestSpec",
    "EltwiseBinarySpec",
    "MatmulSpec",
    "MulReduceScalarSpec",
    "Op",
    "OpSpec",
    "ReduceSpec",
    "SfpuSpec",
    "TopKSpec",
    "TopKXLSpec",
]
