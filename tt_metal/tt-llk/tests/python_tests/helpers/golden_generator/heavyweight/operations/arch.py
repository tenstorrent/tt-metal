# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The architectures an operation can run on, and the per-operation factories.

An operation does not have a subclass per architecture. What differs between
architectures is **data**, namely which blocks to use, so each architecture states
that once here and every operation takes one as an argument. Everything an
operation needs to know about the hardware itself it asks the blocks: the FPU
carries its own multiplier width, the packer its own edge-mask polarity.

The factories at the bottom are the package's public surface, so a test writes
``get_golden(Op.Matmul, QUASAR, MathFidelity.HiFi4)`` and never touches the blocks.
They are named as functions because that is what they are, which leaves the
class-shaped name free for a pipeline class that wants it.

There is one per operation rather than one per operation and architecture pair.
The architecture travels as an argument, and it is the same
:class:`~helpers.chip_architecture.ChipArchitecture` the harness hands out, so
a test that reads its own architecture at run time passes it straight through.
A fourth architecture adds no names here. What an architecture needs that is
specific to it goes in the body of the factory, which is why these are
functions rather than bound partials. See `README.md`, "When an architecture
differs".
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

    #: The same handle the harness hands out and the blocks already carry, not
    #: a third spelling of the name. ``get_chip_architecture()`` returns one of
    #: these, so a run-time architecture reaches :func:`get_golden` unchanged.
    arch: ChipArchitecture

    #: The data-transfer blocks for this architecture. A callable, because the
    #: blocks are constructed per golden rather than shared.
    #:
    #: An operation reaches a unit through the blocks' ``fpu_*`` methods rather
    #: than holding the unit, so the units stay private to that package.
    blocks: Callable[[], DataTransferBlocks]

    @property
    def name(self) -> str:
        """The architecture's name as refusals spell it, the way L1Support does."""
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
    """The profile for `arch`, given either handle.

    A test naming one architecture passes the constant above. A test that reads
    its own architecture passes what ``get_chip_architecture()`` gave it. Both
    arrive here and the rest of the package sees a profile either way.
    """
    if isinstance(arch, ArchProfile):
        return arch
    profile = _PROFILES.get(arch)
    if profile is None:
        raise ValueError(
            f"{arch!r} is not an architecture this package models. It has "
            f"{', '.join(member.name for member in _PROFILES)}."
        )
    return profile


# One factory for every operation: the operation and the architecture are two
# independent lists, so both travel as arguments and a test that resolves either
# at run time passes it straight through. What varies per operation lives in the
# registries below rather than in branches inside ``get_golden``.


class Op(Enum):
    """The operations this package models.

    An enum rather than the pipeline class itself, because a test that
    cross-validates imports both goldens and the lightweight one already
    exports ``MatmulGolden``, ``DataCopyGolden`` and ``EltwiseBinaryGolden``.
    An ``Op`` member cannot collide with those.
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

#: Architectures an operation has been modelled and checked on. An allowlist,
#: not a denylist: an operation missing from this table, or an architecture
#: missing from its row, is refused. Every pipeline will run anywhere and hand
#: back numbers, so the claim has to be made here deliberately rather than
#: inherited by a new operation that nobody has compared against anything.
_VALIDATED_ON: Mapping["Op", Tuple[ChipArchitecture, ...]] = {
    Op.DataCopy: tuple(_PROFILES),
    Op.EltwiseBinary: tuple(_PROFILES),
    Op.Matmul: tuple(_PROFILES),
    Op.EltwiseBinaryReuseDest: (ChipArchitecture.QUASAR,),
}

#: Where an architecture runs a different pipeline for the same operation,
#: keyed by ``(op, arch)``. Empty today. A chain that diverges goes here rather
#: than into a branch inside an operation, so the difference stays visible to
#: anyone reading how goldens are made.
_ARCH_PIPELINES: Mapping[Tuple["Op", ChipArchitecture], type] = {}

#: The arguments each operation takes after `op` and `arch`, in order. Names
#: only: the defaults stay on the pipeline, which is the one place that should
#: define them. ``test_get_golden_documents_every_pipeline_s_arguments`` reads
#: this against the real signatures, so it cannot drift.
OPERATION_ARGUMENTS: Mapping["Op", Tuple[str, ...]] = {
    Op.DataCopy: (),
    Op.EltwiseBinary: ("operation", "math_fidelity"),
    Op.Matmul: ("math_fidelity",),
    Op.EltwiseBinaryReuseDest: ("operation", "math_fidelity", "reuse_dest_type"),
}


def get_golden(op: "Op", arch: Arch, *args, **kwargs) -> Golden:
    """The golden for `op` on `arch`, with the rest forwarded to the pipeline.

    `arch` is a ``ChipArchitecture`` or one of this module's profiles.

    Every argument after it belongs to the operation:

    ====================== =========================================
    ``Op``                 arguments
    ====================== =========================================
    DataCopy               none
    EltwiseBinary          operation, math_fidelity
    Matmul                 math_fidelity
    EltwiseBinaryReuseDest operation, math_fidelity, reuse_dest_type
    ====================== =========================================

    They are forwarded rather than restated, so each pipeline keeps one
    definition of its own arguments and their defaults, and a wrong call is
    reported by that pipeline naming the parameter it wanted. The table above
    is :data:`OPERATION_ARGUMENTS`, which a host test checks against the
    pipelines so it cannot go stale.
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
