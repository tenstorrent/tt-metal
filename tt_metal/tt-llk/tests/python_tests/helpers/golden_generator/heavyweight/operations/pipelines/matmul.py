# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Matmul, the MVMUL family."""

from dataclasses import dataclass
from functools import lru_cache, partial
from typing import TYPE_CHECKING, Optional, Sequence, Tuple, Union

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import MathFidelity, Transpose
from helpers.tile_constants import (
    DEFAULT_TILE_C_DIM,
    DEFAULT_TILE_R_DIM,
    MAX_FACE_R_DIM,
)
from helpers.tilize_untilize import tilize_block, untilize_block

from ...data_transfer_blocks import Geometry
from ...data_transfer_blocks.l1_codec import datums_per_tile
from ..chain import Chain, Dest, Out, Reg, Registers
from ..golden import Golden, OpConfig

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


@dataclass(frozen=True)
class MatmulLayout:
    """A is ``rt_dim x kt_dim`` tiles and B ``kt_dim x ct_dim``, both row-major."""

    rt_dim: int = 1
    ct_dim: int = 1
    kt_dim: int = 1

    @property
    def tiles_per_output(self) -> int:
        """Each output tile sums ``kt_dim`` tile products."""
        return self.kt_dim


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
        transpose_srcA: Union[bool, Transpose] = Transpose.No,
        arch: Optional["Arch"] = None,
        blocks=None,
    ):
        """`transpose_srcA` transposes every tile unpacked into SrcA, so B. A
        bool is taken as the `Transpose` it stands for."""
        super().__init__(arch, blocks)
        self.math_fidelity = math_fidelity
        self.transpose_srcA = Transpose(transpose_srcA)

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

    LAYOUT = MatmulLayout

    def output_tile_count(
        self, layout: MatmulLayout, operand_tiles: Sequence[int]
    ) -> int:
        """``rt_dim * ct_dim``, once A holds ``rt_dim * kt_dim`` tiles and B ``kt_dim * ct_dim``."""
        rt, ct, kt = layout.rt_dim, layout.ct_dim, layout.kt_dim
        if min(rt, ct, kt) <= 0:
            raise ValueError(
                f"rt_dim, ct_dim and kt_dim must be positive, got {rt}, {ct} and {kt}"
            )
        expected = [rt * kt, kt * ct]
        if list(operand_tiles) != expected:
            raise ValueError(
                f"operands hold {list(operand_tiles)} tiles, but rt_dim={rt}, "
                f"ct_dim={ct}, kt_dim={kt} needs {expected}"
            )
        return rt * ct

    def build_chain(self, cfg: OpConfig) -> Chain:
        """Output tile ``(r, c)`` is ``sum_k A(r, k) @ B(k, c)``, folded in Dest.
        With `transpose_srcA` each ``B(k, c)`` is transposed first, in place,
        since SrcA holds B, so the sum is over ``A(r, k) @ B(k, c).T``.

        K tile is the outer loop, as in the kernel, and every Dest write rounds.
        """
        ct, kt = cfg.layout.ct_dim, cfg.layout.kt_dim
        unpack = {Reg.SRC_A: self.l1_to_srcA, Reg.SRC_B: self.l1_to_srcB}
        # The kernel can transpose only SrcA.
        transpose = {Reg.SRC_A: self.transpose_srcA, Reg.SRC_B: Transpose.No}
        chain = Chain()
        for out in range(cfg.output_tiles):
            r, c = divmod(out, ct)
            for k in range(kt):
                tile_of = (r * kt + k, k * ct + c)
                chain.then(
                    *(
                        unpack[register](
                            cfg,
                            source=self.source(operand, tile_of[operand]),
                            into=register,
                            index=operand,
                            transpose=transpose[register],
                        )
                        for operand, register in enumerate(self.OPERAND_REGISTERS)
                    )
                )
                self._k_tile_steps(chain, cfg, k, Dest(out))
            chain.then(self.dest_to_l1(cfg, into=Out(out), source=Dest(out)))
        return chain

    def _k_tile_steps(
        self, chain: Chain, cfg: OpConfig, k_tile: int, dest: Dest
    ) -> None:
        """One Dest write per (phase, K face). Only the very first one replaces Dest."""
        # A single-K-tile chain keeps its unprefixed step names.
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
                            into=dest,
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
                        into=dest,
                        accumulate=(k_tile, k_face) != (0, 0),
                        name=f"{self.op_name}[{prefix}k{k_face}]",
                    )
                )

    # ------------------------------------------------------------------

    @staticmethod
    def _face_slice(
        values: torch.Tensor, index: torch.Tensor, geometry: Geometry
    ) -> torch.Tensor:
        """One operand's window of a K face, as the logical matrix to multiply.

        A src register holds its tile face-ordered, so ``reshape(32, 32)`` is
        not the logical matrix: row 0 is logical row 0 columns 0-15 then
        logical row 1 columns 0-15. The leading entries line up, which is why
        the wrong answer looks plausible. `index` comes from
        :func:`k_face_indices` and carries both the rearrangement and the
        window, converting nothing, so an integer register stays integer.
        """
        # Against the full tile, not the geometry's datum count. The product
        # is 32x32 whatever geometry says, so a partial-face tile fails here
        # rather than deeper inside untilize_block.
        if values.numel() != TILE_DATUMS:
            raise ValueError(
                f"matmul handles one {TILE_DIM}x{TILE_DIM} tile at a time; got "
                f"{values.numel()} datums where {TILE_DATUMS} were expected "
                f"(geometry {geometry} gives "
                f"{datums_per_tile(geometry.num_faces, geometry.face_r_dim)}). "
                f"A partial-face tile is not modelled yet. Multi-tile operands "
                f"go through layout=MatmulLayout(...)."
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
        self, srcA: torch.Tensor, srcB: torch.Tensor, geometry: Geometry, k_face: int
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

    def apply(
        self, regs: Registers, *, geometry: Geometry, k_face: int
    ) -> torch.Tensor:
        """One K face's exact product, where the split is not modelled."""
        return self._product(regs[Reg.SRC_A], regs[Reg.SRC_B], geometry, k_face)

    def partial_product(
        self, regs: Registers, *, phase: int, k_face: int, geometry: Geometry
    ) -> torch.Tensor:
        """One fidelity phase, the matrix product of the chosen operand halves.

        The FPU picks the windows. It carries non-finite operands on the first
        phase and zeroes them on the rest, so an infinity reaches each output
        position exactly once.
        """
        a, b = self.blocks.fpu_operand_halves(regs[Reg.SRC_A], regs[Reg.SRC_B], phase)
        return self._product(a, b, geometry, k_face)
