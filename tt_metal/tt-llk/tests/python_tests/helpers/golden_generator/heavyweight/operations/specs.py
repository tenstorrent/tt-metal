# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""What a test can ask :func:`get_golden` for, and with which arguments.

Each operation has a frozen spec naming its arguments with their types, so a
wrong or missing one fails where the spec is written.
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import TYPE_CHECKING, ClassVar, Optional, Union

from helpers.format_config import DataFormat
from helpers.llk_params import (
    EltwiseBinaryReuseDestType,
    MathFidelity,
    MathOperation,
    Transpose,
)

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


@dataclass(frozen=True)
class DataCopySpec:
    """``Op.DataCopy``, which takes no arguments."""

    OP: ClassVar[Op] = Op.DataCopy

    def build(self, pipeline: type, arch: "ArchProfile") -> "Golden":
        return pipeline(arch=arch)


@dataclass(frozen=True)
class EltwiseBinarySpec:
    """``Op.EltwiseBinary``."""

    operation: MathOperation
    math_fidelity: MathFidelity
    OP: ClassVar[Op] = Op.EltwiseBinary

    def build(self, pipeline: type, arch: "ArchProfile") -> "Golden":
        return pipeline(self.operation, self.math_fidelity, arch=arch)


@dataclass(frozen=True)
class MatmulSpec:
    """``Op.Matmul``."""

    math_fidelity: MathFidelity
    #: The kernel's ``UNPACK_TRANS_FACES``: every B tile transposed in SrcA.
    transpose_srcA: Transpose = Transpose.No
    #: ``MxFp4_2x_A`` or ``MxFp4_2x_B``, the harness's ``register_format_hint``.
    register_format_hint: Optional[DataFormat] = None
    OP: ClassVar[Op] = Op.Matmul

    def build(self, pipeline: type, arch: "ArchProfile") -> "Golden":
        return pipeline(
            self.math_fidelity,
            self.transpose_srcA,
            arch=arch,
            register_format_hint=self.register_format_hint,
        )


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


#: One spec per operation, naming its arguments with their types.
OP_SPECS = (DataCopySpec, EltwiseBinarySpec, MatmulSpec, EltwiseBinaryReuseDestSpec)

OpSpec = Union[DataCopySpec, EltwiseBinarySpec, MatmulSpec, EltwiseBinaryReuseDestSpec]


__all__ = [
    "OP_SPECS",
    "DataCopySpec",
    "EltwiseBinaryReuseDestSpec",
    "EltwiseBinarySpec",
    "MatmulSpec",
    "Op",
    "OpSpec",
]
