# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Datacopy."""

from dataclasses import replace
from typing import TYPE_CHECKING, Optional, Sequence

from helpers.data_format_inference import unpacks_to_dest
from helpers.llk_params import DataCopyType

from ...data_transfer_blocks.data_transfer_blocks import DEST_32_BIT_FORMATS
from ...data_transfer_blocks.l1_codec import datums_per_tile
from ..chain import Chain, Dest, In, Out, Reg
from ..golden import FoldLayout, Golden, OpConfig

if TYPE_CHECKING:
    from ..arch import Arch


class DataCopyGolden(Golden):
    """A copy is the dataflow with nothing in the middle.

    Because dest_to_l1 really packs, a format-converting copy is requantized
    onto the output lattice, unlike a golden that only casts dtypes.
    """

    op_name = "datacopy"

    def __init__(
        self,
        data_copy_type: Optional[DataCopyType] = None,
        arch: Optional["Arch"] = None,
        blocks=None,
        *,
        tilize_ct_dim: Optional[int] = None,
        untilize_ct_dim: Optional[int] = None,
    ):
        """`data_copy_type` names the src register. None goes straight to Dest
        wherever the harness unpacks to Dest, and through SrcA elsewhere.

        `tilize_ct_dim` says the input holds whole rows of that many tiles,
        which the unpacker tilizes. `untilize_ct_dim` says the packer writes
        the output as whole rows of that many tiles.
        """
        super().__init__(arch, blocks)
        self.data_copy_type = data_copy_type
        self.tilize_ct_dim = tilize_ct_dim
        self.untilize_ct_dim = untilize_ct_dim

    def output_tile_count(
        self, layout: FoldLayout, operand_tiles: Sequence[int]
    ) -> int:
        """One output tile per input tile."""
        if layout.num_tiles_per_output != 1:
            raise ValueError(
                f"{type(self).__name__} copies each tile on its own and does "
                f"not fold tiles into one Dest, so num_tiles_per_output must "
                f"be 1, got {layout.num_tiles_per_output}"
            )
        return super().output_tile_count(layout, operand_tiles)

    def build_chain(self, cfg: OpConfig) -> Chain:
        # A 32-bit input at dest_acc=Yes skips SrcA, which would truncate it,
        # unless the kernel names a src register.
        direct = self.data_copy_type is None and unpacks_to_dest(
            cfg.in_formats[0], cfg.dest_format in DEST_32_BIT_FORMATS
        )
        if self.data_copy_type == DataCopyType.B2D:
            register, unpack = Reg.SRC_B, self.l1_to_srcB
        else:
            register, unpack = Reg.SRC_A, self.l1_to_srcA
        tiles = range(cfg.output_tiles)
        tilize = self.tilize_ct_dim is not None
        chain = Chain()
        if tilize:
            # A tilize reads whole rows, which span tiles, so the unpack takes
            # the operand in one step. The src register holding every tile at
            # once is a modelling shortcut, the MOVs still go a tile at a time.
            read = self._rows_of(cfg, self.tilize_ct_dim)
            sources = [In(0, tile) for tile in tiles]
            if direct:
                into = [Dest(tile) for tile in tiles]
                chain.then(self.l1_to_dest(read, source=sources, into=into))
            else:
                chain.then(unpack(read, source=sources, into=register, index=0))
        per_tile = datums_per_tile(cfg.geometry.num_faces, cfg.geometry.face_r_dim)
        for tile in tiles:
            if direct and not tilize:
                chain.then(self.l1_to_dest(cfg, source=In(0, tile), into=Dest(tile)))
            elif not direct:
                if not tilize:
                    # The only operand, so index 0 even for SrcB.
                    chain.then(unpack(cfg, source=In(0, tile), into=register, index=0))
                # A MOV, which on Quasar truncates into a 16-bit Dest. A 32-bit
                # Dest holds every src datum exactly.
                chain.then(
                    self.src_to_dest(
                        cfg,
                        self._src_tile(register, tile * per_tile, per_tile, tilize),
                        reads=(register,),
                        into=Dest(tile),
                        mov=True,
                    )
                )
            if self.untilize_ct_dim is None:
                chain.then(self.dest_to_l1(cfg, into=Out(tile), source=Dest(tile)))
        if self.untilize_ct_dim is not None:
            # An untilize writes whole rows, which span tiles, so the pack
            # takes every tile in one step.
            chain.then(
                self.dest_to_l1(
                    self._rows_of(cfg, self.untilize_ct_dim),
                    into=[Out(tile) for tile in tiles],
                    source=[Dest(tile) for tile in tiles],
                )
            )
        return chain

    @staticmethod
    def _rows_of(cfg: OpConfig, ct_dim: int) -> OpConfig:
        """`cfg` for an L1 that holds whole rows of `ct_dim` tiles."""
        return replace(cfg, geometry=cfg.geometry.but(row_major_ct_dim=ct_dim))

    @staticmethod
    def _src_tile(register: Reg, start: int, size: int, every_tile: bool):
        """What one MOV reads: the register, or one tile of it after a tilize."""
        if every_tile:
            return lambda regs: regs[register][start : start + size]
        return lambda regs: regs[register]
