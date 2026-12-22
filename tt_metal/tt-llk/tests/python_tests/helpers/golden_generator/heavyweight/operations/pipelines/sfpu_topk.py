# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
"""SFPU top-k: ``sfpu_topk_quasar_test.cpp`` keeping the k largest or
smallest values of every row of a matrix, with the index of each.

The input holds, per row of tiles, `n` value tiles and `n` index tiles. The
unpacker transposes each tile on its way to Dest, so a row of the matrix
becomes a Dest column, and the SFPU's bitonic network sorts the columns.
After its last pass Dest tile 0 holds the k values of each column and the
first index tile their indices, still transposed, and those two tiles are
what the kernel packs. The values pack in the output format and the indices
as raw 16-bit words.

The network is not modelled: the sort runs in torch on Dest, as
``SfpuModel.Simplified`` runs the other SFPU ops. The kernel's passes through
L1 between merges only move values, so they are left out too. Equal values
come out in input order here, where the network may order them otherwise.
"""

from dataclasses import replace
from enum import Enum, auto
from typing import TYPE_CHECKING, List, Optional

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import TopKSortDirection, Transpose

from ..chain import Chain, Dest, In, Out, Reg, Registers, Step
from ..golden import FoldLayout, Golden, OpConfig, SfpuModel
from .sfpu_ema import _TILE_ROWS, _from_rows, _tile_rows

if TYPE_CHECKING:
    from ..arch import Arch

#: The index tiles' format, in L1 and in Dest. The kernel moves them as Int16
#: words, which Quasar carries for a UInt16 too.
INDEX_FORMAT = DataFormat.UInt16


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
    ):
        """`k` is the kernel's ``TOPK_K``. A result row fills one tile, so it
        is 32."""
        super().__init__(arch, blocks)
        if k != _TILE_ROWS:
            raise ValueError(
                f"top-k packs one result tile per row of tiles, so k is "
                f"{_TILE_ROWS}, got {k}"
            )
        self.k = k
        self.sort_direction = sort_direction
        self.stage = stage

    def build_chain(self, cfg: OpConfig) -> Chain:
        """Per row of tiles, its value and index tiles unpacked transposed and
        moved into Dest, the sort, and the pack of the `stage` tile."""
        if cfg.sfpu_model != SfpuModel.Simplified:
            raise ValueError(
                "top-k is modelled as SfpuModel.Simplified only, the bitonic "
                "network is not"
            )
        if cfg.in_formats[1] != INDEX_FORMAT:
            raise ValueError(
                f"the index tiles are {INDEX_FORMAT}, got {cfg.in_formats[1]}"
            )
        n = cfg.tiles_per_output
        index_cfg = replace(cfg, dest_format=INDEX_FORMAT)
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
                for t, dest in enumerate(dests):
                    chain.then(
                        self.l1_to_srcA(
                            operand_cfg,
                            source=In(operand, row * n + t),
                            index=operand,
                            transpose=Transpose.Yes,
                        ),
                        self.src_to_dest(
                            operand_cfg,
                            lambda regs: regs[Reg.SRC_A],
                            into=dest,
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
            order = torch.argsort(rows, dim=1, descending=descending, stable=True)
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


__all__ = ["INDEX_FORMAT", "TopKGolden", "TopKStage"]
