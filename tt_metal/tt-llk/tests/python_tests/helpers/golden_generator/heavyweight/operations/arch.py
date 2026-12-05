# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The architectures an operation can run on, and the factory that builds one.

Architectures differ by data, not by subclass: each names its blocks here and
every operation takes one as an argument. Anything else about the hardware an
operation asks the blocks for.

``get_golden(Op.Matmul, QUASAR, MathFidelity.HiFi4)`` is the public surface, so
a test never touches the blocks. See `README.md`, "When an architecture differs".
"""

from dataclasses import dataclass
from enum import Enum, auto
from typing import Callable, Mapping, Tuple, Union

from helpers.chip_architecture import ChipArchitecture

from ..data_transfer_blocks import (
    BlackholeDataTransferBlocks,
    DataTransferBlocks,
    QuasarDataTransferBlocks,
    WormholeDataTransferBlocks,
)
from .golden import Golden
from .pipelines.datacopy import DataCopyGolden
from .pipelines.eltwise import EltwiseBinaryGolden
from .pipelines.matmul import MatmulGolden
from .pipelines.reuse_dest import EltwiseBinaryReuseDestGolden


@dataclass(frozen=True)
class ArchProfile:
    """What an operation needs to know about the architecture it runs on."""

    #: The handle the harness hands out, so an architecture read at run time
    #: reaches :func:`get_golden` unchanged.
    arch: ChipArchitecture

    #: The blocks for this architecture, as a callable because they are built
    #: per golden rather than shared.
    blocks: Callable[[], DataTransferBlocks]

    @property
    def name(self) -> str:
        """The name refusals use, spelled as ``L1Support`` spells it."""
        return self.arch.name.capitalize()


#: The profile for each architecture, keyed by the run-time handle.
_PROFILES: Mapping[ChipArchitecture, ArchProfile] = {
    ChipArchitecture.QUASAR: ArchProfile(
        ChipArchitecture.QUASAR, QuasarDataTransferBlocks
    ),
    ChipArchitecture.WORMHOLE: ArchProfile(
        ChipArchitecture.WORMHOLE, WormholeDataTransferBlocks
    ),
    ChipArchitecture.BLACKHOLE: ArchProfile(
        ChipArchitecture.BLACKHOLE, BlackholeDataTransferBlocks
    ),
}

QUASAR = _PROFILES[ChipArchitecture.QUASAR]
WORMHOLE = _PROFILES[ChipArchitecture.WORMHOLE]
BLACKHOLE = _PROFILES[ChipArchitecture.BLACKHOLE]

#: Either handle, wherever this package takes an architecture.
Arch = Union[ChipArchitecture, ArchProfile]


def profile_for(arch: Arch) -> ArchProfile:
    """The profile for `arch`, given either handle."""
    if isinstance(arch, ArchProfile):
        return arch
    profile = _PROFILES.get(arch)
    if profile is None:
        raise ValueError(
            f"{arch!r} is not an architecture this package models. It has "
            f"{', '.join(member.name for member in _PROFILES)}."
        )
    return profile


class Op(Enum):
    """The operations this package models.

    An enum rather than the pipeline classes, so it cannot collide with the
    lightweight golden's ``MatmulGolden`` and friends in a test importing both.
    """

    DataCopy = auto()
    EltwiseBinary = auto()
    Matmul = auto()
    EltwiseBinaryReuseDest = auto()


#: The pipeline each operation runs. Adding an operation is one member above
#: and one row here.
_PIPELINES: Mapping["Op", type] = {
    Op.DataCopy: DataCopyGolden,
    Op.EltwiseBinary: EltwiseBinaryGolden,
    Op.Matmul: MatmulGolden,
    Op.EltwiseBinaryReuseDest: EltwiseBinaryReuseDestGolden,
}

#: Architectures an operation is modelled and checked on. An allowlist, because
#: every pipeline runs anywhere and returns numbers: a new operation starts
#: refused rather than inheriting a claim nobody made.
_VALIDATED_ON: Mapping["Op", Tuple[ChipArchitecture, ...]] = {
    Op.DataCopy: tuple(_PROFILES),
    Op.EltwiseBinary: tuple(_PROFILES),
    Op.Matmul: tuple(_PROFILES),
    Op.EltwiseBinaryReuseDest: (ChipArchitecture.QUASAR,),
}

#: Where an architecture runs a different pipeline for the same operation.
#: Empty today. A diverging chain goes here rather than into a branch inside
#: the operation.
_ARCH_PIPELINES: Mapping[Tuple["Op", ChipArchitecture], type] = {}

#: The arguments each operation takes after `op` and `arch`, in order. Names
#: only, so the defaults stay on the pipeline.
OPERATION_ARGUMENTS: Mapping["Op", Tuple[str, ...]] = {
    Op.DataCopy: (),
    Op.EltwiseBinary: ("operation", "math_fidelity"),
    Op.Matmul: ("math_fidelity",),
    Op.EltwiseBinaryReuseDest: ("operation", "math_fidelity", "reuse_dest_type"),
}


def get_golden(op: "Op", arch: Arch, *args, **kwargs) -> Golden:
    """The golden for `op` on `arch`, with the rest forwarded to the pipeline.

    `arch` is a ``ChipArchitecture`` or one of this module's profiles. Every
    argument after it belongs to the operation:

    ====================== =========================================
    ``Op``                 arguments
    ====================== =========================================
    DataCopy               none
    EltwiseBinary          operation, math_fidelity
    Matmul                 math_fidelity
    EltwiseBinaryReuseDest operation, math_fidelity, reuse_dest_type
    ====================== =========================================

    Forwarded rather than restated, so each pipeline keeps one definition of
    its arguments. The table is :data:`OPERATION_ARGUMENTS`, and a host test
    checks both against the real signatures.
    """
    if op not in _PIPELINES:
        raise ValueError(
            f"{op!r} is not an operation this package models. It has "
            f"{', '.join(member.name for member in _PIPELINES)}."
        )
    profile = profile_for(arch)
    archs = _VALIDATED_ON.get(op, ())
    if profile.arch not in archs:
        checked = ", ".join(_PROFILES[a].name for a in archs) or "nothing yet"
        raise ValueError(
            f"{op.name} is modelled for {checked}, not for {profile.name}. "
            f"A row means the pipeline is modelled for that architecture and "
            f"host tests check it against the documented behaviour. It does "
            f"not claim a comparison against a device. The pipeline would run "
            f"here and hand back numbers nothing checks, so this refuses."
        )
    pipeline = _ARCH_PIPELINES.get((op, profile.arch), _PIPELINES[op])
    return pipeline(*args, arch=profile, **kwargs)


__all__ = [
    "BLACKHOLE",
    "OPERATION_ARGUMENTS",
    "QUASAR",
    "WORMHOLE",
    "Arch",
    "ArchProfile",
    "Op",
    "get_golden",
    "profile_for",
]
