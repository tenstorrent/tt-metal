# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""mul_reduce_scalar's reduce tail, which sums every tile in Dest into one datum."""

from dataclasses import replace
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import MathFidelity, ReduceDimension, ReducePool
from helpers.tile_constants import FACE_C_DIM

from ...data_transfer_blocks.data_transfer_blocks import DEST_32_BIT_FORMATS
from ..chain import Chain, Dest, In, Out, Reg, Registers, Step
from ..golden import FoldLayout, OpConfig
from .reduce import ReduceGolden

if TYPE_CHECKING:
    from ..arch import Arch


class MulReduceScalarGolden(ReduceGolden):
    """L1 -> SrcA -> Dest, then every Dest tile pooled into datum 0 of Dest(0).

    The A2D datacopy puts data tile t in Dest(t). MOVD2A brings each tile back
    into SrcA, and GAPOOL adds the column sums of all its faces into row 0 of
    Dest(0), each scaled by the scaler in SrcB row 0. Once tile 0 is in SrcA
    the SFPU fills row 0 of Dest(0) with the scaler, MOVD2B moves that row to
    SrcB, and a second fill zeroes the row for the pools. The final pool is
    the reduce's scalar pass: row 0 moves into SrcA column 0, ZEROACC clears
    the row, and one more pool leaves the scaled sum in datum 0.

    Both fills store a value the Dest format holds exactly, so neither rounds.
    They also write rows below row 0 of face 0, which nothing reads back or
    packs. Every pool sees SrcA and SrcB in :meth:`_pool_format`, which picks
    the fidelity phases.
    """

    op_name = "mul_reduce_scalar"

    def __init__(
        self,
        scaler: float,
        math_fidelity: MathFidelity = MathFidelity.LoFi,
        arch: Optional["Arch"] = None,
        blocks=None,
    ):
        """`scaler` is the float the kernel fills into SrcB row 0."""
        super().__init__(
            ReduceDimension.Scalar, ReducePool.Sum, math_fidelity, arch, blocks
        )
        self.scaler = scaler

    def output_tile_count(
        self, layout: FoldLayout, operand_tiles: Sequence[int]
    ) -> int:
        """One output, which `layout` folds every data tile into. The scaler
        is a value, not an operand."""
        if len(operand_tiles) != 1:
            raise ValueError(
                f"mul_reduce_scalar takes the data alone, got {len(operand_tiles)} "
                f"operands"
            )
        if operand_tiles[0] != layout.tiles_per_output:
            raise ValueError(
                f"mul_reduce_scalar sums every data tile into one output, so "
                f"pass FoldLayout({operand_tiles[0]}), got {layout}"
            )
        return 1

    def build_chain(self, cfg: OpConfig) -> Chain:
        tiles = cfg.tiles_per_output
        data = [Dest(tile) for tile in range(tiles)]
        target = Dest(0)
        pool_format = self._pool_format(cfg)
        chain = Chain()
        chain.then(
            self.l1_to_srcA(cfg, source=[In(self.DATA, tile) for tile in range(tiles)])
        )
        # A MOV, as the plain datacopy writes it.
        chain.then(
            self.src_to_dest(
                cfg, lambda regs: regs[Reg.SRC_A], into=data, mov=True, name="datacopy"
            )
        )
        chain.then(self.dest_to_srcA(cfg, source=target, src_format=pool_format))
        chain.then(self._fill_row_0(cfg, target, self.scaler))
        chain.then(self.dest_to_srcB(cfg, source=target, src_format=pool_format))
        chain.then(self._fill_row_0(cfg, target, 0.0))
        for tile in range(tiles):
            if tile:
                chain.then(
                    self.dest_to_srcA(cfg, source=Dest(tile), src_format=pool_format)
                )
            for face in range(cfg.geometry.num_faces):
                self._pool(
                    chain,
                    cfg,
                    face,
                    0,
                    [target],
                    clear_tile=False,
                    clear_region=False,
                    label=f"t{tile}",
                )
        chain.then(self._move_partials(cfg, [target]))
        chain.then(self._fill_row_0(cfg, target, 0.0, name="zeroacc"))
        self._pool(
            chain,
            cfg,
            0,
            0,
            [target],
            clear_tile=False,
            clear_region=False,
            label="",
            final=True,
        )
        pack_cfg = replace(
            cfg, pack=replace(cfg.pack, edge_mask=self._edge_mask(cfg.geometry))
        )
        chain.then(self.dest_to_l1(pack_cfg, into=Out(0), source=target))
        return chain

    def _fill_row_0(
        self, cfg: OpConfig, slot: Dest, value: float, name: str = "fill"
    ) -> Step:
        """Row 0 of face 0 of `slot` set to `value`, which the Dest format must
        hold exactly."""
        stored = self.blocks.src_to_dest(
            torch.tensor([float(value)]), cfg.dest_format, None, mov=True
        )
        if float(stored[0]) != float(value):
            raise ValueError(
                f"a scaler of {value} is not exact in a {cfg.dest_format} Dest, "
                f"and how the SFPU store rounds it is not modelled"
            )

        def run(regs: Registers) -> None:
            tile = regs[slot].clone()
            tile.view(-1, FACE_C_DIM)[0] = stored[0]
            regs[slot] = tile

        return Step(f"{name}({slot})", run, reads=(slot,), writes=(slot,))

    def _pool_format(self, cfg: OpConfig) -> DataFormat:
        """``mul_reduce_scalar_pool_format_``: Tf32 under a 32-bit Dest, which
        the init programs so the moves keep 10 mantissa bits, and otherwise
        the format the data unpacked into."""
        if cfg.dest_format in DEST_32_BIT_FORMATS:
            return DataFormat.Tf32
        return self._default_src_format(cfg, self.DATA)

    def _src_formats(self, cfg: OpConfig, final: bool) -> Tuple[DataFormat, DataFormat]:
        pool_format = self._pool_format(cfg)
        return pool_format, pool_format

    def _moved_format(self, cfg: OpConfig) -> DataFormat:
        return self._pool_format(cfg)


__all__ = ["MulReduceScalarGolden"]
