# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Matmul, the MVMUL family."""

from functools import lru_cache, partial
from typing import TYPE_CHECKING, Dict, Optional, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import MathFidelity
from helpers.tile_constants import (
    DEFAULT_TILE_C_DIM,
    DEFAULT_TILE_R_DIM,
    MAX_FACE_R_DIM,
)
from helpers.tilize_untilize import tilize_block, untilize_block

from ...data_transfer_blocks.l1_codec import datums_per_tile
from ..chain import Chain, Reg, Registers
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
def _face_order_permutation() -> Tuple[torch.Tensor, torch.Tensor]:
    """``(to_logical, to_face_order)``, each the inverse of the other.

    Captured from an ``arange`` rather than the data, because the helpers cast
    to the ``stimuli_format``'s dtype and none is wide enough for an integer
    matmul's accumulator.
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
def _k_face_indices(k_face: int) -> Tuple[torch.Tensor, torch.Tensor]:
    """Flat indices of the slice each operand contributes to one MVMUL.

    ``(srcB columns, srcA rows)``, read straight from the face-ordered
    register. Slicing the permutation per K face touches half the datums that
    permuting the whole tile would, for the same result.
    """
    to_logical, _ = _face_order_permutation()
    rows = to_logical.reshape(TILE_DIM, TILE_DIM)
    lo = k_face * K_FACE_DIM
    hi = lo + K_FACE_DIM
    return rows[:, lo:hi], rows[lo:hi, :]


def tilize_kwargs() -> dict:
    """Shape arguments for the tilize/untilize helpers, for one full tile.

    Takes no geometry: a matmul here is always one 32x32 tile, and
    :meth:`MatmulGolden._face_slice` rejects any other shape first.
    """
    return dict(
        dimensions=[TILE_DIM, TILE_DIM],
        tile_dimensions=[TILE_DIM, TILE_DIM],
    )


if TYPE_CHECKING:
    # Borrowed for the annotation only, since arch imports this module.
    from ..arch import Arch


class MatmulGolden(Golden):
    """L1 -> SrcA, L1 -> SrcB -> product -> Dest -> L1.

    A matmul decomposes into fidelity phases like an element-wise multiply,
    except the partial product is a matrix product. Accumulation is exact
    within one MVMUL and rounded at every Dest write, and one MVMUL covers
    only ``D[8,16] += B[8,16] * A[16,16]``, so a 32-wide inner dimension takes
    two. The chain emits one ``src_to_dest`` per (phase, K face) pair for that
    reason. See `README.md`, "Accumulation: exact within one MVMUL, rounded at
    every Dest write".
    """

    op_name = "matmul"

    #: Which src register each stimulus lands in, in argument order, so that
    #: ``run([arg0, arg1])`` gives ``arg0 @ arg1``. Every architecture routes
    #: the first operand to SrcB and the second to SrcA. See `README.md`,
    #: "Operand order".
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

        The phase schedule is per register, so the operand routing in
        :attr:`OPERAND_REGISTERS` has to be undone here rather than assumed.
        """
        by_register = {
            register: self._default_src_format(cfg, operand)
            for operand, register in enumerate(self.OPERAND_REGISTERS)
        }
        return by_register[Reg.SRC_A], by_register[Reg.SRC_B]

    def models_fidelity(self, cfg: OpConfig) -> bool:
        """Whether this runs the product as accumulated partial products.

        The FPU's answer, which needs the input format, since an integer
        datum has no mantissa to slice.
        """
        return self.blocks.fpu_models_fidelity(cfg.in_formats[0])

    def warn_unmodelled(self, cfg: OpConfig) -> None:
        """A product the FPU does not decompose is computed exactly here."""
        if not self.models_fidelity(cfg):
            self.blocks.fpu_warn_split_unmodelled(self.op_name)

    def build_chain(self, cfg: OpConfig) -> Chain:
        unpack = {Reg.SRC_A: self.l1_to_srcA, Reg.SRC_B: self.l1_to_srcB}
        chain = Chain(
            [
                unpack[register](
                    cfg, source=self.source(operand), into=register, index=operand
                )
                for operand, register in enumerate(self.OPERAND_REGISTERS)
            ]
        )
        if self.models_fidelity(cfg):
            # One Dest write per (phase, K face). See the class docstring.
            srcA_format, srcB_format = self.src_formats(cfg)
            for phase in self.blocks.fpu_phases(
                self.math_fidelity, srcA_format, srcB_format
            ):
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
                            accumulate=(phase, k_face) != (0, 0),
                            name=f"{self.op_name}[p{phase}k{k_face}]",
                        )
                    )
        else:
            # Still one step per K face: the missing mantissa split is a
            # separate gap from the Dest rounding between faces.
            for k_face in range(K_FACES):
                chain.then(
                    self.src_to_dest(
                        cfg,
                        partial(self.apply, k_face=k_face, geometry=cfg.geometry),
                        reads=(Reg.SRC_A, Reg.SRC_B),
                        accumulate=k_face > 0,
                        name=f"{self.op_name}[k{k_face}]",
                    )
                )
        return chain.then(self.dest_to_l1(cfg, into=Reg.OUT))

    # ------------------------------------------------------------------

    @staticmethod
    def _face_slice(
        values: torch.Tensor, index: torch.Tensor, geometry: Dict
    ) -> torch.Tensor:
        """One operand's window of a K face, as the logical matrix to multiply.

        A src register holds its tile face-ordered, so a plain
        ``reshape(32, 32)`` is not the logical matrix: row 0 is logical row 0
        columns 0-15 followed by logical row 1 columns 0-15. The leading
        entries line up, which is why the wrong answer looks plausible.
        `index` carries both the rearrangement and the window.

        Rearranges without converting, so an integer register stays integer.
        """
        # Against the full tile, not datums_per_tile(**geometry): the product
        # is 32x32 whatever geometry says, so a partial-face tile fails here
        # rather than deeper inside untilize_block.
        if values.numel() != TILE_DATUMS:
            raise ValueError(
                f"matmul handles one {TILE_DIM}x{TILE_DIM} tile at a time; got "
                f"{values.numel()} datums where {TILE_DATUMS} were expected "
                f"(geometry {geometry} gives {datums_per_tile(**geometry)}). "
                f"A partial-face or multi-tile matmul is a block matmul over "
                f"the inner dimension, which this golden does not model yet."
            )
        return values[index]

    @staticmethod
    def _from_tile(matrix: torch.Tensor) -> torch.Tensor:
        """The logical result back in face order, which is how Dest holds it.

        Keeps the product's own type. An integer matmul accumulates in int64
        and reaches 2**35, so casting to ``Int32`` here would wrap to a
        negative before :func:`..storage.to_dest_storage` could saturate it,
        turning a clamp into a sign flip.
        """
        _, to_face_order = _face_order_permutation()
        return matrix.reshape(-1)[to_face_order]

    def _product(
        self, srcA: torch.Tensor, srcB: torch.Tensor, geometry: Dict, k_face: int
    ) -> torch.Tensor:
        """The matrix product, in this architecture's operand order.

        ``Dest = SrcB @ SrcA``, which with :attr:`OPERAND_REGISTERS` putting
        the first operand in SrcB gives ``arg0 @ arg1``. Both halves have to
        agree: either one alone transposes the result into something wrong
        everywhere but still plausible.

        The one place operand order lives, so a subclass that diverges does
        not override both the exact and the per-phase paths. `k_face` selects
        the 16-wide slice of the inner dimension: columns of SrcB, rows of
        SrcA.
        """
        b_index, a_index = _k_face_indices(k_face)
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
        """One fidelity phase: the matrix product of the chosen operand halves.

        The FPU picks the windows. It carries non-finite operands on the
        first phase and zeroes them on the rest, so an infinity reaches each
        output position exactly once.
        """
        a, b = self.blocks.fpu_operand_halves(regs[Reg.SRC_A], regs[Reg.SRC_B], phase)
        return self._product(a, b, geometry, k_face)
