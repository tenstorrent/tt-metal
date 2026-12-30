# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Datacopy."""

from dataclasses import replace
from typing import TYPE_CHECKING, List, Optional, Sequence

import torch
from helpers.data_format_inference import unpacks_to_dest
from helpers.llk_params import BroadcastType, DataCopyType, Transpose
from helpers.tile_constants import FACE_C_DIM, MAX_FACE_R_DIM, MAX_NUM_FACES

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
        transpose: Transpose = Transpose.No,
        transpose_dest_faces: Optional[Transpose] = None,
        unpack_to_dest: Optional[bool] = None,
        broadcast: BroadcastType = BroadcastType.None_,
        acc_to_dest: Optional[bool] = None,
    ):
        """`data_copy_type` names the src register. None goes straight to Dest
        wherever the harness unpacks to Dest, and through SrcA elsewhere.
        `unpack_to_dest` overrides that choice with the harness's own flag.

        `tilize_ct_dim` says the input holds whole rows of that many tiles,
        which the unpacker tilizes. `untilize_ct_dim` says the packer writes
        the output as whole rows of that many tiles. `transpose` is the
        unpacker's transpose of every 32x32 tile on its way into the src
        register. `transpose_dest_faces` adds the kernel's transpose_dest after
        the copy, which transposes within each face, and with ``Transpose.Yes``
        swaps faces 1 and 2 too. None leaves Dest alone.

        `broadcast` replicates part of each tile as the FPU moves it into
        Dest. `acc_to_dest` takes two operands: the first is copied into Dest,
        and the second then overwrites it, or with True adds onto it. None
        copies one operand.
        """
        super().__init__(arch, blocks)
        self.data_copy_type = data_copy_type
        self.unpack_to_dest = unpack_to_dest
        self.tilize_ct_dim = tilize_ct_dim
        self.untilize_ct_dim = untilize_ct_dim
        self.transpose = transpose
        self.transpose_dest_faces = transpose_dest_faces
        self.broadcast_type = broadcast
        self.acc_to_dest = acc_to_dest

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

    def _unpacks_to_dest(self, cfg: OpConfig) -> bool:
        """Whether the copy skips the src registers."""
        if self.unpack_to_dest is not None:
            return self.unpack_to_dest
        # A 32-bit input at dest_acc=Yes skips SrcA, which would truncate it,
        # unless the kernel names a src register.
        return self.data_copy_type is None and unpacks_to_dest(
            cfg.in_formats[0], cfg.dest_format in DEST_32_BIT_FORMATS
        )

    def build_chain(self, cfg: OpConfig) -> Chain:
        direct = self._unpacks_to_dest(cfg)
        # Compared as the enum, since Transpose.No is truthy.
        if direct and self.transpose == Transpose.Yes:
            raise ValueError(
                "The unpacker transposes only into a src register, so a copy "
                "that unpacks straight to Dest cannot transpose. Name a "
                "data_copy_type."
            )
        if direct and self.acc_to_dest is not None:
            raise ValueError(
                "acc_to_dest adds in the FPU, so a copy that unpacks straight "
                "to Dest cannot take it."
            )
        if self.data_copy_type == DataCopyType.B2D:
            register, unpack = Reg.SRC_B, self.l1_to_srcB
        else:
            register, unpack = Reg.SRC_A, self.l1_to_srcA
        tiles = range(cfg.output_tiles)
        # The operands copied through a src register, none when unpacking to Dest.
        copies = () if direct else range(1 if self.acc_to_dest is None else 2)
        broadcast = self.broadcast_type != BroadcastType.None_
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
                chain.then(
                    unpack(
                        read,
                        source=sources,
                        into=register,
                        index=0,
                        transpose=self.transpose,
                    )
                )
                if broadcast:
                    chain.then(self.broadcast(cfg, register, self.broadcast_type))
        per_tile = datums_per_tile(cfg.geometry.num_faces, cfg.geometry.face_r_dim)
        # A tilize or an untilize moves rows that span tiles, so those run a
        # tile at a time between the whole-operand unpack and pack.
        independent = not tilize and self.untilize_ct_dim is None
        for group in self.tile_groups(cfg, independent):
            dests = [Dest(tile) for tile in group]
            if direct and not tilize:
                chain.then(
                    self.l1_to_dest(
                        cfg, source=[In(0, tile) for tile in group], into=dests
                    )
                )
            if direct and broadcast:
                # MOVD2B then MOVB2D with the broadcast on. A 32-bit datum moves
                # as its two halves, so every width comes back whole.
                chain.then(self.broadcast(cfg, dests, self.broadcast_type))
            for operand in copies:
                accumulate = operand > 0 and bool(self.acc_to_dest)
                if not tilize:
                    chain.then(
                        unpack(
                            cfg,
                            source=[In(operand, tile) for tile in group],
                            into=register,
                            index=operand,
                            transpose=self.transpose,
                        )
                    )
                    if broadcast:
                        chain.then(self.broadcast(cfg, register, self.broadcast_type))
                # A MOV, which on Quasar truncates into a 16-bit Dest. A 32-bit
                # Dest holds every src datum exactly, so the ELWADD of zero the
                # kernel uses there instead writes the same value. Accumulating
                # is an ELWADD onto Dest, which rounds to the Dest format.
                chain.then(
                    self.src_to_dest(
                        cfg,
                        self._src_tile(register, group[0] * per_tile, per_tile, tilize),
                        reads=(register,),
                        into=dests,
                        accumulate=accumulate,
                        mov=not accumulate,
                    )
                )
            if self.transpose_dest_faces is not None:
                self._transpose_dest(chain, cfg, dests)
            if self.untilize_ct_dim is None:
                chain.then(
                    self.dest_to_l1(
                        cfg, into=[Out(tile) for tile in group], source=dests
                    )
                )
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

    def _transpose_dest(self, chain: Chain, cfg: OpConfig, dests: List[Dest]) -> None:
        """The kernel's transpose_dest on each of the tiles `dests`.

        MOVD2B with TRANSPOSE_ON reads each face into SrcB transposed, and
        MOVB2D writes it back, to the opposite face when faces swap. A 32-bit
        datum moves as its high and low halves, so it comes back whole, which
        no single Dest to src conversion models.
        """
        geometry = cfg.geometry
        if (geometry.num_faces, geometry.face_r_dim) != (MAX_NUM_FACES, MAX_FACE_R_DIM):
            raise ValueError(
                f"transpose_dest is modelled for full 32x32 tiles only, got "
                f"num_faces={geometry.num_faces}, face_r_dim={geometry.face_r_dim}"
            )
        swap = self.transpose_dest_faces == Transpose.Yes
        name = "transpose_dest(" + ",".join(str(dest) for dest in dests) + ")"
        if cfg.dest_format in DEST_32_BIT_FORMATS:
            chain.then(
                self.src_to_dest(
                    cfg,
                    lambda regs: _transposed(
                        torch.cat([regs[dest].reshape(-1) for dest in dests]), swap
                    ),
                    reads=tuple(dests),
                    into=dests,
                    name=name,
                )
            )
            return
        chain.then(self.dest_to_srcB(cfg, source=dests))
        chain.then(
            self.src_to_dest(
                cfg,
                lambda regs: _transposed(regs[Reg.SRC_B], swap),
                reads=(Reg.SRC_B,),
                into=dests,
                mov=True,
                name=name,
            )
        )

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


def _transposed(values: torch.Tensor, swap_faces: bool) -> torch.Tensor:
    """Transpose each 16x16 face of every 32x32 tile in `values`, and swap
    faces 1 and 2 when `swap_faces`, which together transpose each tile."""
    faces = values.reshape(-1, MAX_NUM_FACES, MAX_FACE_R_DIM, FACE_C_DIM)
    if swap_faces:
        faces = faces[:, [0, 2, 1, 3]]
    return faces.transpose(-1, -2).reshape(values.shape)
