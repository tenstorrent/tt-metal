# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Which L1 formats an architecture has, and the checks that depend on it.

Every unit needs this but none of them owns it, so it lives in its own module.
An architecture holds its units, so a unit cannot hold the architecture. It
also records which architecture it belongs to, so an error can name the device.
"""

from dataclasses import dataclass, replace
from functools import lru_cache
from typing import FrozenSet, Optional, Sequence, Tuple, Union

import torch
from helpers.chip_architecture import ChipArchitecture
from helpers.format_config import DataFormat
from helpers.tile_constants import FACE_C_DIM, MAX_NUM_FACES
from helpers.tilize_untilize import tilize_block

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
    #: unpacker tilizes such an L1 and the packer untilizes into it. None for
    #: tiles as stored.
    row_major_ct_dim: Optional[int] = None
    #: Rows of faces in a tile. None for the usual grid, which is two rows of
    #: four faces and one row otherwise. A 32x16 tile sets 2, since its two
    #: faces sit in one column. Only a broadcast reads the grid.
    num_faces_r_dim: Optional[int] = None

    @property
    def face_grid(self) -> Tuple[int, int]:
        """Faces per tile as (rows, columns)."""
        rows = self.num_faces_r_dim
        if rows is None:
            rows = 2 if self.num_faces == MAX_NUM_FACES else 1
        columns, remainder = divmod(self.num_faces, rows)
        if remainder:
            raise ValueError(f"{self.num_faces} faces do not fill {rows} rows of faces")
        return rows, columns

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

    #: Dest formats beyond the shared storage set. Quasar carries UInt16 here:
    #: it has no UInt16 encoding, so a UInt16 rides the Int16 datapath as raw
    #: bits, and the model holds those bits as a UInt16 Dest.
    extra_dest_formats: FrozenSet[DataFormat] = frozenset()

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
        return (DEST_STORAGE_FORMATS & self.formats) | self.extra_dest_formats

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


@lru_cache(maxsize=None)
def _row_major_index(
    rows: int, cols: int, tile_rows: int, tile_cols: int
) -> torch.Tensor:
    """The row-major index of each datum, in tile order.

    Built from an ``arange``, since the helper casts to its format's dtype.
    """
    return (
        tilize_block(
            torch.arange(rows * cols),
            dimensions=[rows, cols],
            stimuli_format=DataFormat.Int32,
            tile_dimensions=[tile_rows, tile_cols],
        )
        .flatten()
        .long()
    )


def _row_major_order(
    values: torch.Tensor, geometry: Geometry
) -> Tuple[torch.Tensor, torch.Tensor]:
    """`values` flattened, and the row-major index of each datum in tile order."""
    tile_rows = geometry.face_r_dim * (2 if geometry.num_faces == MAX_NUM_FACES else 1)
    tile_cols = FACE_C_DIM * (1 if geometry.num_faces == 1 else 2)
    cols = geometry.row_major_ct_dim * tile_cols
    flat = values.reshape(-1)
    rows, remainder = divmod(flat.numel(), cols)
    if remainder or rows % tile_rows:
        raise ValueError(
            f"{flat.numel()} datums are not whole rows of "
            f"{geometry.row_major_ct_dim} tiles of {tile_rows}x{tile_cols}"
        )
    return flat, _row_major_index(rows, cols, tile_rows, tile_cols)


def rows_to_tiles(values: torch.Tensor, geometry: Geometry) -> torch.Tensor:
    """Whole rows read from L1, in tile order, as a tilizing unpack reads them.

    Unchanged unless `geometry` says the L1 holds rows.
    """
    if geometry.row_major_ct_dim is None:
        return values
    flat, index = _row_major_order(values, geometry)
    return flat[index]


def tiles_to_rows(values: torch.Tensor, geometry: Geometry) -> torch.Tensor:
    """Tiles in row order, as an untilizing pack writes them to L1.

    Unchanged unless `geometry` says the L1 holds rows.
    """
    if geometry.row_major_ct_dim is None:
        return values
    flat, index = _row_major_order(values, geometry)
    rows = torch.empty_like(flat)
    rows[index] = flat
    return rows
