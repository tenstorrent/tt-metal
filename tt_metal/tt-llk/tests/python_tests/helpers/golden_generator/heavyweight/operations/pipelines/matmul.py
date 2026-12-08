# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Matmul, the MVMUL family."""

from functools import lru_cache, partial
from typing import TYPE_CHECKING, Dict, List, Optional, Sequence, Tuple, Union

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import DestAccumulation, MathFidelity
from helpers.tile_constants import (
    DEFAULT_TILE_C_DIM,
    DEFAULT_TILE_R_DIM,
    MAX_FACE_R_DIM,
    MAX_NUM_FACES,
)
from helpers.tilize_untilize import tilize_block, untilize_block

from ...data_transfer_blocks.l1_codec import datums_per_tile
from ...data_transfer_blocks.storage import flush_output_subnormals
from ..chain import Chain, Reg, Registers, StageRecord
from ..golden import Golden, OpConfig, check_source_layout, is_l1_image

#: Datums along one edge of a tile.
TILE_DIM = DEFAULT_TILE_R_DIM
#: Datums in the one full tile this golden multiplies.
TILE_DATUMS = DEFAULT_TILE_R_DIM * DEFAULT_TILE_C_DIM

#: Datums of the inner dimension one MVMUL consumes. ``D[8,16] += B[8,16] *
#: A[16,16]``, so a 32-wide K takes two passes.
K_FACE_DIM = MAX_FACE_R_DIM
#: K faces in one tile, hence Dest writes per fidelity phase.
K_FACES = DEFAULT_TILE_R_DIM // K_FACE_DIM


@lru_cache(maxsize=None)
def face_order_permutation() -> Tuple[torch.Tensor, torch.Tensor]:
    """``(to_logical, to_face_order)``, each the inverse of the other.

    Built from an ``arange``, not the data. The helpers cast to the
    ``stimuli_format`` dtype, and none is wide enough for an integer matmul's
    accumulator.
    """
    index = torch.arange(TILE_DATUMS)
    to_logical = untilize_block(
        index, stimuli_format=DataFormat.Int32, **tilize_kwargs()
    ).flatten()
    to_face_order = tilize_block(
        index, stimuli_format=DataFormat.Int32, **tilize_kwargs()
    ).flatten()
    return to_logical.long(), to_face_order.long()


@lru_cache(maxsize=None)
def k_face_indices(k_face: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flat indices of the slice each operand contributes to one MVMUL.

    ``(srcB columns, srcA rows)``, read straight from the face-ordered
    register. Slicing per K face touches half the datums that permuting the
    whole tile would.
    """
    to_logical, _ = face_order_permutation()
    rows = to_logical.reshape(TILE_DIM, TILE_DIM)
    lo = k_face * K_FACE_DIM
    hi = lo + K_FACE_DIM
    return rows[:, lo:hi], rows[lo:hi, :]


def tilize_kwargs() -> dict:
    """Shape arguments for the tilize/untilize helpers, for one full tile.

    No geometry argument, since a matmul here is always one 32x32 tile and
    :meth:`MatmulGolden._face_slice` rejects anything else first.
    """
    return dict(
        dimensions=[TILE_DIM, TILE_DIM],
        tile_dimensions=[TILE_DIM, TILE_DIM],
    )


if TYPE_CHECKING:
    # Annotation only, since arch imports this module.
    from ..arch import Arch


class MatmulGolden(Golden):
    """L1 -> SrcA, L1 -> SrcB -> product -> Dest -> L1.

    Decomposes into fidelity phases like an element-wise multiply, except the
    partial product is a matrix product. Accumulation is exact within one
    MVMUL and rounded at every Dest write, and one MVMUL covers only
    ``D[8,16] += B[8,16] * A[16,16]``, so a 32-wide K takes two. Hence one
    ``src_to_dest`` per (phase, K face). See `README.md`, "Accumulation: exact
    within one MVMUL, rounded at every Dest write".
    """

    op_name = "matmul"

    #: Which src register each stimulus lands in, so ``run([arg0, arg1])``
    #: gives ``arg0 @ arg1``. Every architecture puts the first operand in
    #: SrcB. See `README.md`, "Operand order".
    OPERAND_REGISTERS: Tuple[Reg, Reg] = (Reg.SRC_B, Reg.SRC_A)

    def __init__(
        self,
        math_fidelity: MathFidelity = MathFidelity.HiFi4,
        arch: Optional["Arch"] = None,
        blocks=None,
    ):
        super().__init__(arch, blocks)
        self.math_fidelity = math_fidelity

    def src_formats(self, cfg: OpConfig) -> Tuple[DataFormat, DataFormat]:
        """The src format each register holds, as ``(srcA, srcB)``.

        The phase schedule is per register, so :attr:`OPERAND_REGISTERS` has
        to be undone here rather than assumed.
        """
        by_register = {
            register: self._default_src_format(cfg, operand)
            for operand, register in enumerate(self.OPERAND_REGISTERS)
        }
        return by_register[Reg.SRC_A], by_register[Reg.SRC_B]

    def models_fidelity(self, cfg: OpConfig) -> bool:
        """Whether the product runs as accumulated partial products.

        The FPU's call, and it needs the input format: an integer datum has
        no mantissa to slice.
        """
        return self.blocks.fpu_models_fidelity(cfg.in_formats[0])

    def warn_unmodelled(self, cfg: OpConfig) -> None:
        """A product the FPU does not decompose is computed exactly here."""
        if not self.models_fidelity(cfg):
            self.blocks.fpu_warn_split_unmodelled(self.op_name)

    def build_chain(self, cfg: OpConfig) -> Chain:
        """One output tile: ``cfg.tiles_per_output`` K tiles folded into one Dest.

        The kernel calls ``_llk_math_matmul_block_`` once per K tile, and each
        call runs the whole fidelity MOP on every output tile. So K tile is the
        outermost loop and Dest is rounded after every MVMUL, never per K tile.
        """
        unpack = {Reg.SRC_A: self.l1_to_srcA, Reg.SRC_B: self.l1_to_srcB}
        chain = Chain()
        for k_tile in range(cfg.tiles_per_output):
            chain.then(
                *(
                    unpack[register](
                        cfg,
                        source=self.source(operand, k_tile),
                        into=register,
                        index=operand,
                    )
                    for operand, register in enumerate(self.OPERAND_REGISTERS)
                )
            )
            self._k_tile_steps(chain, cfg, k_tile)
        return chain.then(self.dest_to_l1(cfg, into=Reg.OUT))

    def _k_tile_steps(self, chain: Chain, cfg: OpConfig, k_tile: int) -> None:
        """The Dest writes of one K tile: one per (phase, K face).

        Only the first write of the first K tile replaces Dest. Every later one
        accumulates onto a Dest already rounded to its storage format.
        """
        # A single-tile chain keeps its unprefixed step names.
        prefix = f"t{k_tile}" if cfg.tiles_per_output > 1 else ""
        if self.models_fidelity(cfg):
            srcA_format, srcB_format = self.src_formats(cfg)
            phases = self.blocks.fpu_phases(
                self.math_fidelity, srcA_format, srcB_format
            )
            for phase in phases:
                for k_face in range(K_FACES):
                    chain.then(
                        self.src_to_dest(
                            cfg,
                            partial(
                                self.partial_product,
                                phase=phase,
                                k_face=k_face,
                                geometry=cfg.geometry,
                            ),
                            reads=(Reg.SRC_A, Reg.SRC_B),
                            accumulate=(k_tile, phase, k_face) != (0, 0, 0),
                            name=f"{self.op_name}[{prefix}p{phase}k{k_face}]",
                        )
                    )
        else:
            # Still one step per K face. The missing mantissa split is a
            # separate gap from the Dest rounding between faces.
            for k_face in range(K_FACES):
                chain.then(
                    self.src_to_dest(
                        cfg,
                        partial(self.apply, k_face=k_face, geometry=cfg.geometry),
                        reads=(Reg.SRC_A, Reg.SRC_B),
                        accumulate=(k_tile, k_face) != (0, 0),
                        name=f"{self.op_name}[{prefix}k{k_face}]",
                    )
                )

    def run(
        self,
        stimuli: Sequence,
        in_formats: Union[DataFormat, Sequence[DataFormat]],
        out_format: DataFormat,
        *,
        rt_dim: int = 1,
        ct_dim: int = 1,
        kt_dim: int = 1,
        dest_acc: Union[bool, DestAccumulation] = False,
        dest_format: Optional[DataFormat] = None,
        num_faces: int = MAX_NUM_FACES,
        face_r_dim: int = MAX_FACE_R_DIM,
        dense_layout: bool = False,
        trace: Optional[List[StageRecord]] = None,
        **pack_effects,
    ) -> torch.Tensor:
        """``A @ B`` for tile-ordered operands of ``rt_dim x kt_dim`` and
        ``kt_dim x ct_dim`` tiles.

        Each operand's tiles are row-major over the tile grid, as
        ``tilize_block`` lays them out and the kernel indexes them: A's tile
        ``(r, k)`` is ``r * kt_dim + k`` and B's ``(k, c)`` is ``k * ct_dim + c``.
        The result is ``rt_dim * ct_dim`` tiles in the same order.
        """
        if isinstance(stimuli, torch.Tensor) or is_l1_image(stimuli):
            stimuli = [stimuli]
        if len(stimuli) != 2:
            raise ValueError(f"matmul takes two operands, got {len(stimuli)}")
        if min(rt_dim, ct_dim, kt_dim) <= 0:
            raise ValueError(
                f"rt_dim, ct_dim and kt_dim must be positive, got "
                f"{rt_dim}, {ct_dim} and {kt_dim}"
            )
        geometry = dict(num_faces=num_faces, face_r_dim=face_r_dim)
        in_formats, cfg = self._make_config(
            in_formats,
            out_format,
            operands=2,
            geometry=geometry,
            tiles_per_output=kt_dim,
            dest_format=dest_format,
            dest_acc=dest_acc,
            pack_effects=pack_effects,
        )
        tiles = [
            self._operand_tiles(i, values, in_formats[i], geometry)
            for i, values in enumerate(stimuli)
        ]
        expected = [rt_dim * kt_dim, kt_dim * ct_dim]
        if tiles != expected:
            raise ValueError(
                f"operands hold {tiles} tiles, but rt_dim={rt_dim}, "
                f"ct_dim={ct_dim}, kt_dim={kt_dim} needs {expected}"
            )
        # An image states its own layout. Only a tensor leaves it to be inferred.
        dense_layout = dense_layout or all(is_l1_image(v) for v in stimuli)
        for count in tiles:
            check_source_layout(count, geometry, dense_layout)

        chain = self.chain_for(cfg)
        a, b = stimuli
        packed = bytearray()
        for r in range(rt_dim):
            for c in range(ct_dim):
                regs = Registers()
                for k in range(kt_dim):
                    regs[self.source(0, k)] = self._operand_tile(
                        a, r * kt_dim + k, in_formats[0], geometry, tiles[0]
                    )
                    regs[self.source(1, k)] = self._operand_tile(
                        b, k * ct_dim + c, in_formats[1], geometry, tiles[1]
                    )
                packed.extend(
                    chain.run(regs, result=Reg.OUT, trace=trace, block=r * ct_dim + c)
                )
        return flush_output_subnormals(
            self.blocks.unpack_from_l1(packed, out_format, **geometry), out_format
        )

    # ------------------------------------------------------------------

    @staticmethod
    def _face_slice(
        values: torch.Tensor, index: torch.Tensor, geometry: Dict
    ) -> torch.Tensor:
        """One operand's window of a K face, as the logical matrix to multiply.

        A src register holds its tile face-ordered, so ``reshape(32, 32)`` is
        not the logical matrix: row 0 is logical row 0 columns 0-15 then
        logical row 1 columns 0-15. The leading entries line up, which is why
        the wrong answer looks plausible. `index` comes from
        :func:`k_face_indices` and carries both the rearrangement and the
        window, converting nothing, so an integer register stays integer.
        """
        # Against the full tile, not datums_per_tile(**geometry). The product
        # is 32x32 whatever geometry says, so a partial-face tile fails here
        # rather than deeper inside untilize_block.
        if values.numel() != TILE_DATUMS:
            raise ValueError(
                f"matmul handles one {TILE_DIM}x{TILE_DIM} tile at a time; got "
                f"{values.numel()} datums where {TILE_DATUMS} were expected "
                f"(geometry {geometry} gives {datums_per_tile(**geometry)}). "
                f"A partial-face tile is not modelled yet. Multi-tile operands "
                f"go through run(rt_dim=, ct_dim=, kt_dim=)."
            )
        return values[index]

    @staticmethod
    def _from_tile(matrix: torch.Tensor) -> torch.Tensor:
        """The logical result back in face order, which is how Dest holds it.

        Keeps the product's own type. An integer matmul accumulates in int64
        and reaches 2**35, so casting to ``Int32`` here would wrap negative
        before :func:`..storage.to_dest_storage` could saturate it, turning a
        clamp into a sign flip.
        """
        _, to_face_order = face_order_permutation()
        return matrix.reshape(-1)[to_face_order]

    def _product(
        self, srcA: torch.Tensor, srcB: torch.Tensor, geometry: Dict, k_face: int
    ) -> torch.Tensor:
        """The matrix product, in this architecture's operand order.

        ``Dest = SrcB @ SrcA``, which with :attr:`OPERAND_REGISTERS` putting
        the first operand in SrcB gives ``arg0 @ arg1``. Both halves have to
        agree, since either alone transposes the result into something wrong
        everywhere but still plausible.

        The one place operand order lives, so a diverging subclass overrides
        this rather than both the exact and the per-phase paths. `k_face`
        picks the 16-wide slice of the inner dimension: columns of SrcB, rows
        of SrcA.
        """
        b_index, a_index = k_face_indices(k_face)
        product = self.blocks.fpu_sum_of_products(
            self._face_slice(srcB, b_index, geometry),
            self._face_slice(srcA, a_index, geometry),
        )
        return self._from_tile(product)

    def apply(self, regs: Registers, *, geometry: Dict, k_face: int) -> torch.Tensor:
        """One K face's exact product, where the split is not modelled."""
        return self._product(regs[Reg.SRC_A], regs[Reg.SRC_B], geometry, k_face)

    def partial_product(
        self, regs: Registers, *, phase: int, k_face: int, geometry: Dict
    ) -> torch.Tensor:
        """One fidelity phase, the matrix product of the chosen operand halves.

        The FPU picks the windows. It carries non-finite operands on the first
        phase and zeroes them on the rest, so an infinity reaches each output
        position exactly once.
        """
        a, b = self.blocks.fpu_operand_halves(regs[Reg.SRC_A], regs[Reg.SRC_B], phase)
        return self._product(a, b, geometry, k_face)
