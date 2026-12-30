# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""The architectures an operation can run on, and the factory that builds one.

Architectures differ by data, not by subclass: each names its blocks here and
every operation takes one as an argument. Anything else about the hardware an
operation asks the blocks for.

``get_golden(MatmulSpec(MathFidelity.HiFi4), QUASAR)`` is the public surface, so
a test never touches the blocks. See `README.md`, "When an architecture differs".
"""

from dataclasses import dataclass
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
from .pipelines.mul_reduce_scalar import MulReduceScalarGolden
from .pipelines.reduce import ReduceGolden
from .pipelines.reuse_dest import EltwiseBinaryReuseDestGolden
from .pipelines.sfpu import SfpuGolden
from .pipelines.sfpu_topk import TopKGolden, TopKXLGolden
from .specs import OP_SPECS, Op, OpSpec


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


#: The pipeline each operation runs. Adding an operation is a member and a
#: spec in `specs.py`, one row here and one in `_MODELLED_ON`.
_PIPELINES: Mapping["Op", type] = {
    Op.DataCopy: DataCopyGolden,
    Op.EltwiseBinary: EltwiseBinaryGolden,
    Op.Matmul: MatmulGolden,
    Op.EltwiseBinaryReuseDest: EltwiseBinaryReuseDestGolden,
    Op.Reduce: ReduceGolden,
    Op.MulReduceScalar: MulReduceScalarGolden,
    Op.Sfpu: SfpuGolden,
    Op.TopK: TopKGolden,
    Op.TopKXL: TopKXLGolden,
}

#: Architectures an operation is modelled and checked on. An allowlist, because
#: every pipeline runs anywhere and returns numbers: a new operation starts
#: refused rather than inheriting a claim nobody made.
_MODELLED_ON: Mapping["Op", Tuple[ChipArchitecture, ...]] = {
    Op.DataCopy: tuple(_PROFILES),
    Op.EltwiseBinary: tuple(_PROFILES),
    Op.Matmul: tuple(_PROFILES),
    Op.EltwiseBinaryReuseDest: (ChipArchitecture.QUASAR,),
    Op.Reduce: (ChipArchitecture.QUASAR,),
    Op.MulReduceScalar: (ChipArchitecture.QUASAR,),
    Op.Sfpu: (ChipArchitecture.QUASAR,),
    Op.TopK: (ChipArchitecture.QUASAR,),
    Op.TopKXL: (ChipArchitecture.QUASAR,),
}

#: Where an architecture runs a different pipeline for the same operation.
#: Empty today. A diverging chain goes here rather than into a branch inside
#: the operation.
_ARCH_PIPELINES: Mapping[Tuple["Op", ChipArchitecture], type] = {}


def get_golden(spec: OpSpec, arch: Arch) -> Golden:
    """The golden `spec` describes, on `arch`.

    `arch` is a ``ChipArchitecture`` or one of this module's profiles.
    """
    if not isinstance(spec, OP_SPECS):
        raise TypeError(
            f"get_golden takes one of "
            f"{', '.join(s.__name__ for s in OP_SPECS)}, got {type(spec).__name__}"
        )
    op = spec.OP
    profile = profile_for(arch)
    archs = _MODELLED_ON.get(op, ())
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
    return spec.build(pipeline, profile)


__all__ = [
    "BLACKHOLE",
    "QUASAR",
    "WORMHOLE",
    "Arch",
    "ArchProfile",
    "get_golden",
    "profile_for",
]
