# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Which L1 formats an architecture has, and the checks that depend on it.

Every unit needs this and none of them owns it. Its own module so the units
and :mod:`.arch` can both import it without a cycle. An architecture holds
units, so a unit cannot hold the architecture.

It carries which architecture it is, so a refusal can say which device refused.
"""

from dataclasses import dataclass, replace
from typing import FrozenSet, Optional, Sequence, Union

import torch
from helpers.chip_architecture import ChipArchitecture
from helpers.format_config import DataFormat

from .l1_codec import (
    MAX_FACE_R_DIM,
    MAX_NUM_FACES,
    MODELLED_L1_FORMATS,
    _no_codec_message,
    pack_to_l1,
    unpack_from_l1,
)
from .storage import DEST_STORAGE_FORMATS, as_dest_acc


@dataclass(frozen=True)
class Geometry:
    """The tile shape and layout flags one L1 access needs.

    A record rather than ``**kwargs``: a misspelled field is a ``TypeError``
    where it is written, instead of a key nobody reads and a silently wrong
    default. ``tile_stride_bytes`` only means anything on a read.
    """

    num_faces: int = MAX_NUM_FACES
    face_r_dim: int = MAX_FACE_R_DIM
    tile_count: Optional[int] = None
    tile_stride_bytes: Optional[int] = None
    use_srcs: bool = False
    dest_acc: bool = False
    twos_complement: bool = False

    def __post_init__(self) -> None:
        # The codec tests dest_acc with a plain ``if`` and DestAccumulation has
        # no ``__bool__``, so DestAccumulation.No would read as true and select
        # the 32-bit SrcS slice layout: 1280 bytes where 1152 is correct, with
        # nothing downstream noticing. Normalised once, here, rather than at
        # each of the places that used to do it.
        object.__setattr__(self, "dest_acc", as_dest_acc(self.dest_acc))

    def but(self, **changes) -> "Geometry":
        """A copy with `changes` applied. For an override a method owns."""
        return replace(self, **changes)

    def pack_kwargs(self) -> dict:
        """What :func:`.l1_codec.pack_to_l1` takes. It has no tile stride."""
        return {
            "num_faces": self.num_faces,
            "face_r_dim": self.face_r_dim,
            "tile_count": self.tile_count,
            "use_srcs": self.use_srcs,
            "dest_acc": self.dest_acc,
            "twos_complement": self.twos_complement,
        }

    def unpack_kwargs(self) -> dict:
        """What :func:`.l1_codec.unpack_from_l1` takes."""
        return {**self.pack_kwargs(), "tile_stride_bytes": self.tile_stride_bytes}


@dataclass(frozen=True)
class L1Support:
    """An architecture's L1 format set, and the questions asked of it."""

    #: Which device this is. The enum rather than a string, so a typo is an
    #: AttributeError here instead of a refusal naming a device that does not
    #: exist.
    arch: ChipArchitecture

    #: L1 formats this architecture's unpacker can read.
    formats: FrozenSet[DataFormat]

    @property
    def name(self) -> str:
        """The architecture's name as refusals spell it."""
        return self.arch.name.capitalize()

    def __post_init__(self) -> None:
        if not self.formats:
            raise TypeError(
                f"{self.name} declares no L1 formats, so it can read nothing "
                f"from L1."
            )

    def supports(self, l1_format: DataFormat) -> bool:
        """Whether this golden can move `l1_format` through L1 on this arch.

        Two conditions, and not the same question: the architecture has to hold the
        format, *and* this golden has to have a codec for it. :meth:`check` says
        which of the two failed.
        """
        return l1_format in self.formats and l1_format in MODELLED_L1_FORMATS

    def check(self, l1_format: DataFormat) -> None:
        # Two failures, kept apart because they call for opposite responses:
        # a format the hardware cannot hold means the test asks the
        # impossible, and a missing codec means the model has a hole.
        if l1_format not in self.formats:
            raise ValueError(
                f"{self.name} cannot read {l1_format} from L1 on this " f"architecture."
            )
        if l1_format not in MODELLED_L1_FORMATS:
            raise ValueError(_no_codec_message(l1_format))

    @property
    def dest_formats(self) -> FrozenSet[DataFormat]:
        """Dest formats available on this architecture.

        Derived from the L1 set on purpose, which conflates two questions and
        happens to answer both correctly on all three architectures today. The
        first Dest format that is not also an L1 format goes quietly missing
        here rather than raising; give `L1Support` its own Dest set when that
        happens, rather than widening `formats`.
        """
        return DEST_STORAGE_FORMATS & self.formats

    def check_dest_format(self, dest_format: DataFormat) -> None:
        if dest_format not in self.dest_formats:
            raise ValueError(
                f"{dest_format} is not a Dest format on {self.name}. "
                f"Dest can hold {sorted(str(f) for f in self.dest_formats)}."
            )

    # ------------------------------------------------------------------
    # L1 access. Here rather than on a unit because both the unpacker and the
    # packer need it, and both need the same support check first.
    # ------------------------------------------------------------------

    def write(
        self, tensor: torch.Tensor, l1_format: DataFormat, geometry: Geometry
    ) -> bytearray:
        """Lay `tensor` out in L1 as `l1_format`. Where precision is lost."""
        self.check(l1_format)
        return pack_to_l1(tensor, l1_format, **geometry.pack_kwargs())

    def read(
        self, l1_bytes: "L1Buffer", l1_format: DataFormat, geometry: Geometry
    ) -> torch.Tensor:
        """Read `l1_bytes` back as values, before any register conversion."""
        self.check(l1_format)
        if isinstance(l1_bytes, torch.Tensor):
            raise TypeError(
                "L1 holds bytes, not a tensor. Build a buffer with "
                f"pack_to_l1(tensor, {l1_format}) and pass that instead."
            )
        return unpack_from_l1(l1_bytes, l1_format, **geometry.unpack_kwargs())


L1Buffer = Union[Sequence[int], bytes]
