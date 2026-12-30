# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""SFPU top-k: ``sfpu_topk_quasar_test.cpp`` keeping the k largest or
smallest values of every row of a matrix, with the index of each, and
``topk_xl_quasar_test.cpp`` keeping the K largest of a long row for K of 512
to 2048.

The input holds, per row of tiles, `n` value tiles and `n` index tiles. The
unpacker transposes each tile on its way to Dest, so a row of the matrix
becomes a Dest column, and the SFPU's bitonic network sorts the columns.
After its last pass Dest tile 0 holds the k values of each column and the
first index tile their indices, still transposed, and those two tiles are
what the kernel packs. The values pack in the output format and the indices
as raw 16-bit words.

``sfpu_topk_dest32_quasar_test.cpp`` runs the same sort on a 32-bit Dest
(``TopKDest.DEST32``): Float32 values and Int32 indices unpacked straight to
Dest, which cannot transpose, so the host lays the tiles out transposed.

The network is not modelled: the sort runs in torch on Dest, as
``SfpuModel.Simplified`` runs the other SFPU ops. The kernel's passes through
L1 between merges only move values, so they are left out too. Equal values
come out in input order here, where the network may order them otherwise.
"""

from dataclasses import replace
from enum import Enum, auto
from typing import TYPE_CHECKING, List, Optional, Sequence

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import TopKSortDirection, Transpose, format_dict
from helpers.tile_constants import MAX_TILE_ELEMENTS

from ..chain import Chain, Dest, In, Out, Reg, Registers, Step
from ..golden import FoldLayout, Golden, OpConfig, SfpuModel
from .sfpu_ema import _TILE_ROWS, _from_rows, _tile_rows

if TYPE_CHECKING:
    from ..arch import Arch

#: The index tiles' format, in L1 and in Dest. The kernel moves them as Int16
#: words, which Quasar carries for a UInt16 too.
INDEX_FORMAT = DataFormat.UInt16
#: The index tiles' format on a 32-bit Dest.
INDEX_FORMAT_DEST32 = DataFormat.Int32


class TopKDest(Enum):
    """How the kernel stages the tiles in Dest."""

    #: ``sfpu_topk_quasar_test.cpp``: a 16-bit Dest, each tile transposed by
    #: the unpacker into SrcA and moved to Dest, with UInt16 indices.
    DEST16 = auto()
    #: ``sfpu_topk_dest32_quasar_test.cpp``: Float32 values and Int32 indices
    #: unpacked straight to a 32-bit Dest, as the host transposed them. The
    #: network sorts the value words as integer keys that order like their
    #: floats and moves them as they are, so a denormal survives, but the
    #: keys hold -0.0 as +0.0, so a -0.0 ranks with +0.0 and comes out as
    #: +0.0. Both result tiles pack as their 32-bit words, so `out_format`
    #: is Int32 for either stage.
    DEST32 = auto()


class TopKStage(Enum):
    """Which of the result's two tiles a run packs, as the kernel packs each
    in its own format."""

    VALUES = auto()
    INDICES = auto()


class TopKGolden(Golden):
    """Per row of tiles, the k best values of each matrix row and their
    indices, transposed as the kernel leaves them in Dest.

    Operand 0 holds the value tiles and operand 1 the index tiles, each a
    row of tiles after another, and ``FoldLayout(num_tiles_per_output=n)``
    gives the `n` tiles of each kind per row. Output tile `r` is row `r`'s
    result tile of `stage`.
    """

    op_name = "topk"
    LAYOUT = FoldLayout

    def __init__(
        self,
        k: int,
        sort_direction: TopKSortDirection,
        stage: TopKStage,
        arch: Optional["Arch"] = None,
        blocks=None,
        *,
        dest: TopKDest = TopKDest.DEST16,
    ):
        """`k` is the kernel's ``TOPK_K``. A result row fills one tile, so it
        is 32. `dest` is how the kernel stages the tiles in Dest."""
        super().__init__(arch, blocks)
        if k != _TILE_ROWS:
            raise ValueError(
                f"top-k packs one result tile per row of tiles, so k is "
                f"{_TILE_ROWS}, got {k}"
            )
        self.k = k
        self.sort_direction = sort_direction
        self.stage = stage
        self.dest = dest

    def build_chain(self, cfg: OpConfig) -> Chain:
        """Per row of tiles, its value and index tiles unpacked transposed and
        moved into Dest, or unpacked straight to it, the sort, and the pack of
        the `stage` tile."""
        if cfg.sfpu_model != SfpuModel.Simplified:
            raise ValueError(
                "top-k is modelled as SfpuModel.Simplified only, the bitonic "
                "network is not"
            )
        index_format = (
            INDEX_FORMAT_DEST32 if self.dest == TopKDest.DEST32 else INDEX_FORMAT
        )
        if cfg.in_formats[1] != index_format:
            raise ValueError(
                f"the index tiles are {index_format}, got {cfg.in_formats[1]}"
            )
        n = cfg.tiles_per_output
        index_cfg = replace(cfg, dest_format=index_format)
        if self.dest == TopKDest.DEST32:
            if cfg.in_formats[0] != DataFormat.Float32:
                raise ValueError(
                    f"the 32-bit Dest top-k sorts Float32 values, got {cfg.in_formats[0]}"
                )
            if cfg.out_format != INDEX_FORMAT_DEST32:
                raise ValueError(
                    f"the 32-bit Dest top-k packs its words as {INDEX_FORMAT_DEST32}, "
                    f"got {cfg.out_format}"
                )
            # The value tiles' words, which nothing on this path converts.
            words = (INDEX_FORMAT_DEST32, INDEX_FORMAT_DEST32)
            cfg = replace(cfg, in_formats=words, dest_format=INDEX_FORMAT_DEST32)
            index_cfg = cfg
        values = [Dest(t) for t in range(n)]
        indices = [Dest(n + t) for t in range(n)]
        packed, pack_cfg = (
            (values[0], cfg)
            if self.stage == TopKStage.VALUES
            else (indices[0], index_cfg)
        )
        chain = Chain()
        for row in range(cfg.output_tiles):
            for operand, dests, operand_cfg in (
                (0, values, cfg),
                (1, indices, index_cfg),
            ):
                source = [In(operand, row * n + t) for t in range(n)]
                if self.dest == TopKDest.DEST32:
                    chain.then(
                        self.l1_to_dest(
                            operand_cfg, source=source, into=dests, index=operand
                        )
                    )
                    continue
                chain.then(
                    self.l1_to_srcA(
                        operand_cfg,
                        source=source,
                        index=operand,
                        transpose=Transpose.Yes,
                    ),
                    self.src_to_dest(
                        operand_cfg,
                        lambda regs: regs[Reg.SRC_A],
                        into=dests,
                        mov=True,
                        name="datacopy",
                    ),
                )
            chain.then(self._sort(values, indices))
            chain.then(self.dest_to_l1(pack_cfg, into=Out(row), source=packed))
        return chain

    def _sort(self, values: List[Dest], indices: List[Dest]) -> Step:
        """The k best of each Dest column into the first value and index
        tiles, best first."""
        k = self.k
        descending = self.sort_direction == TopKSortDirection.Descending

        def run(regs: Registers) -> None:
            # Dest holds each tile transposed, so a matrix row is a column.
            rows = torch.cat([_tile_rows(regs[d]).T for d in values], dim=1)
            ids = torch.cat([_tile_rows(regs[d]).T for d in indices], dim=1)
            keys = rows
            if self.dest == TopKDest.DEST32:
                words = rows.to(torch.int32)
                keys = words.view(torch.float32)
                # -0.0 == 0.0, so this turns -0.0 into +0.0 and nothing else.
                rows = torch.where(keys == 0, torch.zeros_like(words), words).to(
                    rows.dtype
                )
            order = torch.argsort(keys, dim=1, descending=descending, stable=True)
            order = order[:, :k]
            regs[values[0]] = _from_rows(
                torch.gather(rows, 1, order).T, regs[values[0]].dtype
            )
            regs[indices[0]] = _from_rows(
                torch.gather(ids, 1, order).T, regs[indices[0]].dtype
            )

        return Step(
            "topk",
            run,
            reads=tuple(values) + tuple(indices),
            writes=(values[0], indices[0]),
        )


#: The format topk_xl's indices take in Dest and in L1: row positions reach
#: past 16 bits.
XL_INDEX_FORMAT = DataFormat.Int32


def xl_tiles_per_chunk(k: int) -> int:
    """The flat tiles one chunk of `k` values fills, its last one padded."""
    return -(-k // MAX_TILE_ELEMENTS)


class TopKXLGolden(Golden):
    """Per row, the K largest values and their positions in the row, as
    topk_xl leaves them in its value and index regions.

    A row is a run of chunks of `k` values, each chunk
    :func:`xl_tiles_per_chunk` flat tiles whose lanes past `k` are padding,
    and the rows follow one another. ``FoldLayout(num_tiles_per_output=n)``
    gives the `n` chunks of a row, so a row's ``xl_tiles_per_chunk(k)``
    output tiles are its region of `stage`. Value `o` of chunk `c` sits at
    position ``c * k + o`` of its row.

    The kernel's sorts and merges are not modelled, as for top-k: the K
    largest are found in torch on Dest, best first, and equal values come
    out lowest position first. Its index operations (the coordinate forms,
    the MSB removal, the fused value and index words) are left to the test.
    A region's lanes past K hold -inf and position 0.
    """

    op_name = "topk_xl"
    LAYOUT = FoldLayout

    def __init__(
        self,
        k: int,
        stage: TopKStage,
        arch: Optional["Arch"] = None,
        blocks=None,
    ):
        """`k` is the kernel's ``TOPK_XL_K``."""
        super().__init__(arch, blocks)
        if k <= 0:
            raise ValueError(f"k is a positive count, got {k}")
        self.k = k
        self.stage = stage

    def build_chain(self, cfg: OpConfig) -> Chain:
        """Per row, its chunks unpacked and moved into Dest, the top K, and
        the pack of the `stage` region."""
        if cfg.sfpu_model != SfpuModel.Simplified:
            raise ValueError(
                "topk_xl is modelled as SfpuModel.Simplified only, its sorts "
                "and merges are not"
            )
        per_chunk = xl_tiles_per_chunk(self.k)
        chunks = cfg.tiles_per_output
        if cfg.output_tiles % per_chunk:
            raise ValueError(
                f"a K={self.k} region is {per_chunk} tiles, so the output "
                f"tiles come in {per_chunk}s, got {cfg.output_tiles}"
            )
        per_row = chunks * per_chunk
        inputs = [Dest(t) for t in range(per_row)]
        values = [Dest(per_row + t) for t in range(per_chunk)]
        indices = [Dest(per_row + per_chunk + t) for t in range(per_chunk)]
        index_cfg = replace(cfg, dest_format=XL_INDEX_FORMAT)
        packed, pack_cfg = (
            (values, cfg) if self.stage == TopKStage.VALUES else (indices, index_cfg)
        )
        chain = Chain()
        for row in range(cfg.output_tiles // per_chunk):
            chain.then(
                self.l1_to_srcA(
                    cfg, source=[In(0, row * per_row + t) for t in range(per_row)]
                ),
                self.src_to_dest(
                    cfg,
                    lambda regs: regs[Reg.SRC_A],
                    into=inputs,
                    mov=True,
                    name="datacopy",
                ),
                self._top_k(inputs, values, indices, chunks),
                self.dest_to_l1(
                    pack_cfg,
                    into=[Out(row * per_chunk + t) for t in range(per_chunk)],
                    source=packed,
                ),
            )
        return chain

    def _top_k(
        self,
        inputs: Sequence[Dest],
        values: Sequence[Dest],
        indices: Sequence[Dest],
        chunks: int,
    ) -> Step:
        """The K largest of the row in `inputs` into the `values` and
        `indices` tiles, best first."""
        k = self.k
        index_dtype = format_dict[XL_INDEX_FORMAT]

        def run(regs: Registers) -> None:
            lanes = torch.cat([regs[d] for d in inputs]).reshape(chunks, -1)
            row = lanes[:, :k].flatten()
            order = torch.argsort(row, descending=True, stable=True)[:k]
            region = len(values) * MAX_TILE_ELEMENTS
            best = torch.full((region,), float("-inf"), dtype=row.dtype)
            best[:k] = row[order]
            positions = torch.zeros(region, dtype=index_dtype)
            positions[:k] = order.to(index_dtype)
            for t, (value, index) in enumerate(zip(values, indices)):
                tile = slice(t * MAX_TILE_ELEMENTS, (t + 1) * MAX_TILE_ELEMENTS)
                regs[value] = best[tile]
                regs[index] = positions[tile]

        return Step(
            "topk_xl",
            run,
            reads=tuple(inputs),
            writes=tuple(values) + tuple(indices),
        )


__all__ = [
    "INDEX_FORMAT",
    "XL_INDEX_FORMAT",
    "TopKGolden",
    "TopKStage",
    "TopKXLGolden",
    "xl_tiles_per_chunk",
]
