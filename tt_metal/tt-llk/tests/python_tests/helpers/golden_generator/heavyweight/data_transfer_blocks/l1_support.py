# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Which L1 formats an architecture has, and the checks that depend on it.

Every unit needs this but none of them owns it, so it lives in its own module.
An architecture holds its units, so a unit cannot hold the architecture. It
also records which architecture it belongs to, so an error can name the device.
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

    A dataclass instead of ``**kwargs``, so a misspelled field raises a
    ``TypeError`` at the call site instead of silently using a default.
    ``tile_stride_bytes`` is only used on a read.
    """

    num_faces: int = MAX_NUM_FACES
    face_r_dim: int = MAX_FACE_R_DIM
    tile_count: Optional[int] = None
    tile_stride_bytes: Optional[int] = None
    use_srcs: bool = False
    dest_acc: bool = False
    twos_complement: bool = False
    #: Tiles per row when the L1 holds whole rows rather than tiles. The
    #: unpacker reorders the rows into tiles (tilize). None reads tiles as stored.
    tilize_ct_dim: Optional[int] = None

    def __post_init__(self) -> None:
        # The codec tests dest_acc with a plain ``if`` and DestAccumulation has
        # no ``__bool__``, so DestAccumulation.No reads as true and selects the
        # 32-bit SrcS slice layout. That gives 1280 bytes where 1152 is correct,
        # and nothing downstream notices.
        object.__setattr__(self, "dest_acc", as_dest_acc(self.dest_acc))

    def but(self, **changes) -> "Geometry":
        """Return a copy with `changes` applied, for a method that overrides a field."""
        return replace(self, **changes)


@dataclass(frozen=True)
class L1Support:
    """An architecture's L1 format set, and the questions asked of it."""

    #: An enum rather than a string, so a typo raises AttributeError here
    #: instead of producing an error that names a device that does not exist.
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

        Both conditions must hold: the architecture supports the format, *and*
        this golden has a codec for it. :meth:`check` says which one failed.
        """
        return l1_format in self.formats and l1_format in MODELLED_L1_FORMATS

    def check(self, l1_format: DataFormat) -> None:
        # These two failures mean different things. A format the hardware
        # cannot hold means the test asks for something impossible. A missing
        # codec means the model has a gap.
        if l1_format not in self.formats:
            raise ValueError(
                f"{self.name} cannot read {l1_format} from L1 on this " f"architecture."
            )
        if l1_format not in MODELLED_L1_FORMATS:
            raise ValueError(_no_codec_message(l1_format))

    @property
    def dest_formats(self) -> FrozenSet[DataFormat]:
        """Dest formats available on this architecture.

        Derived from the L1 set. That mixes two different questions, but it
        happens to give the right answer on all three architectures today. If a
        Dest format ever appears that is not also an L1 format, it will silently
        go missing instead of raising. When that happens, give `L1Support` its
        own Dest set rather than widening `formats`.
        """
        return DEST_STORAGE_FORMATS & self.formats

    def check_dest_format(self, dest_format: DataFormat) -> None:
        if dest_format not in self.dest_formats:
            raise ValueError(
                f"{dest_format} is not a Dest format on {self.name}. "
                f"Dest can hold {sorted(str(f) for f in self.dest_formats)}."
            )

    # ------------------------------------------------------------------
    # L1 access. Here rather than on a unit because the unpacker and the packer
    # both need it, behind the same support check.
    # ------------------------------------------------------------------

    def write(
        self, tensor: torch.Tensor, l1_format: DataFormat, geometry: Geometry
    ) -> bytearray:
        """Lay `tensor` out in L1 as `l1_format`. This is where precision is lost."""
        self.check(l1_format)
        return pack_to_l1(
            tensor,
            l1_format,
            tile_count=geometry.tile_count,
            num_faces=geometry.num_faces,
            face_r_dim=geometry.face_r_dim,
            use_srcs=geometry.use_srcs,
            dest_acc=geometry.dest_acc,
            twos_complement=geometry.twos_complement,
        )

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
        return unpack_from_l1(
            l1_bytes,
            l1_format,
            tile_count=geometry.tile_count,
            tile_stride_bytes=geometry.tile_stride_bytes,
            num_faces=geometry.num_faces,
            face_r_dim=geometry.face_r_dim,
            use_srcs=geometry.use_srcs,
            dest_acc=geometry.dest_acc,
            twos_complement=geometry.twos_complement,
        )


L1Buffer = Union[Sequence[int], bytes]
