# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Reduce, the GAPOOL / GMPOOL family."""

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, List, Optional, Sequence, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import MathFidelity, ReduceDimension, ReducePool
from helpers.tile_constants import FACE_C_DIM, MAX_FACE_R_DIM

from ...data_transfer_blocks import Geometry, PackEdgeMask
from ...data_transfer_blocks.data_transfer_blocks import DEST_32_BIT_FORMATS
from ...data_transfer_blocks.l1_codec import datums_per_tile
from ..chain import Chain, Dest, In, Out, Reg, Registers, Step
from ..golden import FoldLayout, Golden, OpConfig

if TYPE_CHECKING:
    from ..arch import Arch

#: The packer's edge-mask words for a reduce, as ``_llk_pack_reduce_mask_config_``
#: programs them. On Quasar a set bit masks the datum.
MASK_ALL = 0xFFFF
MASK_NONE = 0x0000
MASK_ALL_BUT_DATUM_0 = 0xFFFE


class ReduceGolden(Golden):
    """L1 -> src registers -> pooled into Dest -> L1, one tile at a time.

    Operand 0 is the data and operand 1 the scaler tile, of which the kernel
    unpacks only face 0. GAPOOL pools one face to one row,
    ``Dest[0, c] += sum_k scaler[0, k] * data[k, c]``, and GMPOOL takes the
    largest datum of each column instead. A pool reads 16 rows, and the
    unpacker fills the rows a short face lacks with zero, or with -inf before
    a max, so they never contribute.

    Each dimension runs its own kernel path:

    * Column: every face pools into row 0 of its face column.
    * Row SUM and AVG: MVMUL with the data in SrcB, ``Dest = data @ scaler.T``,
      so every column holds the row sums and the pack keeps column 0.
    * Row MAX: the unpacker transposes the data, GMPOOL pools each face of a
      face row into one row, and MOVD2B then ELWADDDI write it down column 0.
    * Scalar: every face pools into a scratch row, MOVD2B transposes that row
      into SrcB and MOVB2A moves it to SrcA, and a final pool of the moved
      column gives one datum.

    Every Dest write rounds, one per face and fidelity phase. The transposes
    only move datums, so the row paths compute on the untransposed data.
    """

    op_name = "reduce"

    #: Data, then the one scaler tile.
    DATA, SCALER = 0, 1

    def __init__(
        self,
        reduce_dim: ReduceDimension,
        pool_type: ReducePool,
        math_fidelity: MathFidelity = MathFidelity.LoFi,
        arch: Optional["Arch"] = None,
        blocks=None,
        *,
        tilize_ct_dim: Optional[int] = None,
    ):
        """`math_fidelity` applies to SUM and AVG. MAX compares, so it has none.

        `tilize_ct_dim` says the data holds whole rows of that many tiles,
        which the unpacker tilizes on its way into the src register.
        """
        super().__init__(arch, blocks)
        if pool_type == ReducePool.Min:
            raise ValueError(
                "the FPU reduce has no MIN: the hardware pools with GMPOOL (max) "
                "and GAPOOL (sum) only. MIN is an SFPU reduce."
            )
        self.reduce_dim = reduce_dim
        self.pool_type = pool_type
        self.math_fidelity = math_fidelity
        self.tilize_ct_dim = tilize_ct_dim

    # ------------------------------------------------------------------
    # The tile grid
    # ------------------------------------------------------------------

    def output_tile_count(
        self, layout: FoldLayout, operand_tiles: Sequence[int]
    ) -> int:
        """One output per `layout.tiles_per_output` data tiles, and one scaler tile."""
        if len(operand_tiles) != 2:
            raise ValueError(
                f"a reduce takes the data and one scaler tile, got "
                f"{len(operand_tiles)} operands"
            )
        data, scaler = operand_tiles
        if scaler != 1:
            raise ValueError(
                f"the scaler operand holds {scaler} tiles, the kernel reads one"
            )
        depth = layout.tiles_per_output
        if depth <= 0 or data % depth:
            raise ValueError(
                f"{data} data tiles do not fold into outputs of {depth} tiles"
            )
        return data // depth

    @property
    def _max(self) -> bool:
        return self.pool_type == ReducePool.Max

    @property
    def _data_in_srcB(self) -> bool:
        """Row SUM and AVG swap the operands, as ``reduce_swaps_operands`` does."""
        return self.reduce_dim == ReduceDimension.Row and not self._max

    def _multiplies_in_phases(self, cfg: OpConfig) -> bool:
        """Whether SUM and AVG pools run as fidelity phases. MAX never does."""
        return not self._max and self.blocks.fpu_models_fidelity(
            cfg.in_formats[self.DATA]
        )

    def warn_unmodelled(self, cfg: OpConfig) -> None:
        """A pool the FPU does not split into phases is computed exactly here."""
        if not self._max and not self._multiplies_in_phases(cfg):
            self.blocks.fpu_warn_split_unmodelled(self.op_name)

    # ------------------------------------------------------------------
    # The chain
    # ------------------------------------------------------------------

    def build_chain(self, cfg: OpConfig) -> Chain:
        """Every data tile of output ``t`` reduces into ``Dest(t)``, which packs masked."""
        data_reg, scaler_reg = (
            (Reg.SRC_B, Reg.SRC_A) if self._data_in_srcB else (Reg.SRC_A, Reg.SRC_B)
        )
        unpack = {Reg.SRC_A: self.l1_to_srcA, Reg.SRC_B: self.l1_to_srcB}
        pack_cfg = replace(
            cfg, pack=replace(cfg.pack, edge_mask=self._edge_mask(cfg.geometry))
        )
        depth = cfg.tiles_per_output
        tilize = self.tilize_ct_dim is not None
        chain = Chain()
        if tilize:
            # A tilize reads whole rows, which span tiles, so the unpack takes
            # the operand in one step and each pool reads its own tile of it.
            rows_cfg = replace(
                cfg, geometry=cfg.geometry.but(row_major_ct_dim=self.tilize_ct_dim)
            )
            chain.then(
                unpack[data_reg](
                    rows_cfg,
                    source=[
                        In(self.DATA, tile) for tile in range(cfg.output_tiles * depth)
                    ],
                    into=data_reg,
                    index=self.DATA,
                )
            )
        for group in self.tile_groups(pack_cfg):
            dests = [Dest(out) for out in group]
            for fold in range(depth):
                tiles = [out * depth + fold for out in group]
                if not tilize:
                    chain.then(
                        unpack[data_reg](
                            cfg,
                            source=[In(self.DATA, tile) for tile in tiles],
                            into=data_reg,
                            index=self.DATA,
                        )
                    )
                chain.then(
                    unpack[scaler_reg](
                        cfg,
                        source=In(self.SCALER),
                        into=scaler_reg,
                        index=self.SCALER,
                    )
                )
                prefix = f"t{fold}" if depth > 1 else ""
                self._reduce_tile(
                    chain,
                    cfg,
                    group,
                    first=fold == 0,
                    prefix=prefix,
                    data_tiles=tiles if tilize else list(range(len(group))),
                )
            chain.then(
                self.dest_to_l1(
                    pack_cfg, into=[Out(out) for out in group], source=dests
                )
            )
        return chain

    def _reduce_tile(
        self,
        chain: Chain,
        cfg: OpConfig,
        outs: Sequence[int],
        *,
        first: bool,
        prefix: str,
        data_tiles: Sequence[int],
    ) -> None:
        """One data tile's pools into ``Dest(out)`` for each of `outs`. `first`
        means Dest is still clear.

        `data_tiles` are the tiles of the data register to pool, one per out,
        which are the register's own unless a tilize put every tile there.
        """
        geometry = cfg.geometry
        _, columns = geometry.face_grid
        dest = [Dest(out) for out in outs]
        if self.reduce_dim == ReduceDimension.Scalar:
            # Their own slots. The kernel clears the scratch row once it has
            # moved it, so no output datum ever sees it.
            scratch = [Dest(cfg.output_tiles + out) for out in outs]
            for face in range(geometry.num_faces):
                self._pool(
                    chain,
                    cfg,
                    face,
                    0,
                    scratch,
                    clear_tile=face == 0,
                    clear_region=face == 0,
                    label=prefix,
                    data_tiles=data_tiles,
                )
            chain.then(self._move_partials(cfg, scratch))
            self._pool(
                chain,
                cfg,
                0,
                0,
                dest,
                clear_tile=first,
                clear_region=first,
                label=prefix,
                final=True,
            )
            return
        for face in range(geometry.num_faces):
            face_row, face_column = divmod(face, columns)
            if self.reduce_dim == ReduceDimension.Column:
                into, first_here = face_column, face_row == 0
            else:
                into, first_here = face_row * columns, face_column == 0
            self._pool(
                chain,
                cfg,
                face,
                into,
                dest,
                clear_tile=first and face == 0,
                clear_region=first and first_here,
                label=prefix,
                data_tiles=data_tiles,
            )

    def _pool(
        self,
        chain: Chain,
        cfg: OpConfig,
        face: int,
        into_face: int,
        dest: Sequence[Dest],
        *,
        clear_tile: bool,
        clear_region: bool,
        label: str,
        final: bool = False,
        data_tiles: Sequence[int] = (0,),
    ) -> None:
        """Pool data face `face` into Dest face `into_face`, one write per phase.

        `clear_tile` is the tile's first write, so Dest is still clear.
        `clear_region` is the first write to `into_face`, so a max takes the
        pool as it is rather than comparing it with that clear Dest. `final` is
        the scalar's second pool, of the partials moved back into SrcA.
        """
        name = self._instruction() + "[" + label + ("final" if final else f"f{face}")
        reads = (Reg.SRC_A, Reg.SRC_B)
        if self._max:
            chain.then(
                self.src_to_dest(
                    cfg,
                    partial(
                        self._max_into,
                        cfg=cfg,
                        face=face,
                        into_face=into_face,
                        dest=dest,
                        clear_tile=clear_tile,
                        clear_region=clear_region,
                        final=final,
                        data_tiles=data_tiles,
                    ),
                    reads=reads if clear_tile else reads + tuple(dest),
                    into=dest,
                    # A max selects a datum rather than computing one, so it
                    # writes Dest as a MOV does.
                    mov=True,
                    name=name + "]",
                )
            )
            return
        phases: Sequence[Optional[int]] = [None]
        if self._multiplies_in_phases(cfg):
            phases = self.blocks.fpu_phases(
                self.math_fidelity, *self._src_formats(cfg, final)
            )
        for index, phase in enumerate(phases):
            chain.then(
                self.src_to_dest(
                    cfg,
                    partial(
                        self._sum_into,
                        cfg=cfg,
                        face=face,
                        into_face=into_face,
                        phase=phase,
                        final=final,
                        data_tiles=data_tiles,
                    ),
                    reads=reads,
                    into=dest,
                    accumulate=not (clear_tile and index == 0),
                    name=name + ("" if phase is None else f"p{phase}") + "]",
                )
            )

    def _instruction(self) -> str:
        if self._max:
            return "gmpool"
        return "mvmul" if self._data_in_srcB else "gapool"

    def _src_formats(self, cfg: OpConfig, final: bool) -> Tuple[DataFormat, DataFormat]:
        """``(srcA, srcB)`` formats, which pick the phases a pool runs."""
        data = self._default_src_format(cfg, self.DATA)
        scaler = self._default_src_format(cfg, self.SCALER)
        if final:
            return self._moved_format(cfg), scaler
        return (scaler, data) if self._data_in_srcB else (data, scaler)

    # ------------------------------------------------------------------
    # The arithmetic
    # ------------------------------------------------------------------

    @staticmethod
    def _faces(values: torch.Tensor, geometry: Geometry) -> torch.Tensor:
        """A register or Dest tile as ``(face, row, column)``."""
        return values.reshape(geometry.num_faces, -1, FACE_C_DIM)

    def _data_face(
        self,
        data: torch.Tensor,
        geometry: Geometry,
        face: int,
        final: bool,
        data_tiles: Sequence[int],
    ) -> torch.Tensor:
        """The face a pool reads, of each of `data_tiles`, as ``(tile, row,
        column)``. The moved partials always fill a whole 16-row face."""
        if final:
            return data.reshape(-1, MAX_FACE_R_DIM, FACE_C_DIM)
        per_tile = datums_per_tile(geometry.num_faces, geometry.face_r_dim)
        tiles = data.reshape(-1, per_tile)[list(data_tiles)]
        faces = tiles.reshape(len(data_tiles), geometry.num_faces, -1, FACE_C_DIM)
        return faces[:, face]

    def _sum_into(
        self,
        regs: Registers,
        *,
        cfg: OpConfig,
        face: int,
        into_face: int,
        phase: Optional[int],
        final: bool,
        data_tiles: Sequence[int],
    ) -> torch.Tensor:
        """One GAPOOL or MVMUL on each tile, as whole Dest tiles that are zero
        elsewhere."""
        geometry = cfg.geometry
        srcA, srcB = regs[Reg.SRC_A], regs[Reg.SRC_B]
        if phase is not None:
            srcA, srcB = self.blocks.fpu_operand_halves(srcA, srcB, phase)
        data, scaler = (srcB, srcA) if self._data_in_srcB else (srcA, srcB)
        data_face = self._data_face(data, geometry, face, final, data_tiles)
        scaler_face = self._faces(scaler, geometry)[0]
        if self._data_in_srcB:
            # SrcA holds the scaler face transposed, so column c of it is row
            # c of the scaler. Only column 0 of the result is packed.
            transposed = torch.zeros(FACE_C_DIM, FACE_C_DIM, dtype=scaler_face.dtype)
            transposed[:, : scaler_face.shape[0]] = scaler_face.T
            pooled = self.blocks.fpu_sum_of_products(data_face, transposed)
        else:
            rows = data_face.shape[-2]
            pooled = self.blocks.fpu_sum_of_products(scaler_face[:1, :rows], data_face)
        if final:
            # Only column 0 of SrcA holds partials, so only it is a result.
            pooled = pooled[..., :1]
        return self._placed(pooled, geometry, into_face)

    @staticmethod
    def _placed(
        pooled: torch.Tensor, geometry: Geometry, into_face: int
    ) -> torch.Tensor:
        """Each tile of `pooled`, ``(tile, row, column)``, at the top left of
        Dest face `into_face`, zero everywhere else."""
        tiles = torch.zeros(
            pooled.shape[0],
            datums_per_tile(geometry.num_faces, geometry.face_r_dim),
            dtype=pooled.dtype,
        )
        faces = tiles.reshape(-1, geometry.num_faces, geometry.face_r_dim, FACE_C_DIM)
        faces[:, into_face, : pooled.shape[1], : pooled.shape[2]] = pooled
        return tiles.reshape(-1)

    def _max_into(
        self,
        regs: Registers,
        *,
        cfg: OpConfig,
        face: int,
        into_face: int,
        dest: Sequence[Dest],
        clear_tile: bool,
        clear_region: bool,
        final: bool,
        data_tiles: Sequence[int],
    ) -> torch.Tensor:
        """One GMPOOL into each Dest tile, keeping the larger of it and what
        Dest holds."""
        geometry = cfg.geometry
        data_face = self._data_face(regs[Reg.SRC_A], geometry, face, final, data_tiles)
        if self.reduce_dim == ReduceDimension.Row:
            # The unpacker transposed the data, so each column pooled is one
            # row of the face.
            data_face = data_face.transpose(-1, -2)
        pooled = self.blocks.fpu_column_max(data_face)[:, 0]
        if final:
            pooled = pooled[:, :1]
        if clear_tile:
            tiles = self._placed(pooled[:, None], geometry, into_face)
        else:
            tiles = torch.cat([regs[slot].reshape(-1) for slot in dest])
            tiles = tiles.to(pooled.dtype).clone()
        faces = tiles.reshape(len(dest), geometry.num_faces, -1, FACE_C_DIM)
        if not clear_tile:
            row = faces[:, into_face, 0, : pooled.shape[1]]
            row.copy_(pooled if clear_region else torch.maximum(row, pooled))
        if self.reduce_dim == ReduceDimension.Row:
            # MOVD2B transposes the pooled row back down column 0. A second,
            # untransposed MOVD2B keeps row 0 as it was, for the next tile.
            region = faces[:, into_face]
            count = pooled.shape[1]
            region[:, :count, 0] = region[:, 0, :count].clone()
        return tiles

    # ------------------------------------------------------------------
    # The scalar's second pass
    # ------------------------------------------------------------------

    def _moved_format(self, cfg: OpConfig) -> DataFormat:
        """SrcA's format once MOVD2B and MOVB2A bring the partials back.

        ``dest_src_format``: a 32-bit Dest under a Float16_b SrcA reads back as
        Tf32, and otherwise SrcA keeps the data's format.
        """
        data_format = self._default_src_format(cfg, self.DATA)
        if (
            cfg.dest_format in DEST_32_BIT_FORMATS
            and data_format == DataFormat.Float16_b
        ):
            return DataFormat.Tf32
        return data_format

    def _move_partials(self, cfg: OpConfig, scratch: Sequence[Dest]) -> Step:
        """MOVD2B each scratch row into SrcB transposed, then MOVB2A to SrcA.

        Row 0 of the scratch becomes column 0 of a 16-row SrcA face. The rest
        of SrcA only feeds result columns the pack discards, so it is zero.
        """
        geometry = cfg.geometry
        moved_format = self._moved_format(cfg)

        def run(regs: Registers) -> None:
            tiles = torch.cat([regs[slot].reshape(-1) for slot in scratch])
            rows = tiles.reshape(len(scratch), geometry.num_faces, -1, FACE_C_DIM)
            converted = self.blocks.dest_to_srcB(
                rows[:, 0, 0], cfg.dest_format, moved_format
            )
            faces = torch.zeros(
                len(scratch), MAX_FACE_R_DIM, FACE_C_DIM, dtype=converted.dtype
            )
            faces[:, :, 0] = converted
            regs[Reg.SRC_A] = faces.reshape(-1)

        names = ",".join(str(slot) for slot in scratch)
        return Step(
            f"movd2b.T({names})+movb2a",
            run,
            reads=tuple(scratch),
            writes=(Reg.SRC_A,),
        )

    # ------------------------------------------------------------------
    # The pack
    # ------------------------------------------------------------------

    def _edge_mask(self, geometry: Geometry) -> PackEdgeMask:
        """The mask ``_llk_pack_reduce_mask_config_`` programs, one selector per row.

        Column keeps row 0 of every face, row keeps column 0 of every row, and
        scalar keeps datum 0 of row 0 of every face.
        """
        if self.reduce_dim == ReduceDimension.Column:
            masks = [MASK_ALL, MASK_NONE]
        else:
            masks = [MASK_ALL, MASK_ALL_BUT_DATUM_0]
        every_row = self.reduce_dim == ReduceDimension.Row
        select: List[int] = [
            1 if every_row or row == 0 else 0
            for _ in range(geometry.num_faces)
            for row in range(geometry.face_r_dim)
        ]
        # The packer applies the same selectors to every tile.
        return PackEdgeMask(masks=masks, select=select, select_period=len(select))
