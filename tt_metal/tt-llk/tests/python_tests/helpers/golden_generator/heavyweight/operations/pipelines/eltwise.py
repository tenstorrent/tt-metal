# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Element-wise binary operations."""

from functools import partial
from typing import TYPE_CHECKING, Optional, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import MathFidelity, MathOperation

from ..chain import Chain, Reg, Registers
from ..golden import Golden, OpConfig

if TYPE_CHECKING:
    # Borrowed for the annotation only, since arch imports this module.
    from ..arch import Arch


class EltwiseBinaryGolden(Golden):
    """L1 -> SrcA, L1 -> SrcB -> op -> Dest -> L1.

    Add and subtract are exact, since the FPU splits only multiplies into
    fidelity phases. A multiply runs one step per phase, so HiFi4 has four.
    """

    def __init__(
        self,
        operation: MathOperation = MathOperation.Elwadd,
        math_fidelity: MathFidelity = MathFidelity.HiFi4,
        arch: Optional["Arch"] = None,
        blocks=None,
    ):
        super().__init__(arch, blocks)
        self.operation = operation
        self.math_fidelity = math_fidelity
        self.op_name = f"eltwise:{operation.name.lower()}"

    # ------------------------------------------------------------------

    def src_formats(self, cfg: OpConfig) -> Tuple[DataFormat, DataFormat]:
        """The src format each operand lands in, as the chain loads it.

        The phase schedule reads these, so it has to agree with the steps the
        chain actually builds rather than with the L1 formats.
        """
        return self._default_src_format(cfg, 0), self._default_src_format(cfg, 1)

    def models_fidelity(self, cfg: OpConfig) -> bool:
        """Whether this op runs the multiply as accumulated partial products.

        Two questions. Whether the operation is a multiply at all is this
        op's, since add and subtract are exact. Whether a multiply on these
        datums decomposes is the FPU's, which needs the input format because
        an integer datum has no mantissa to slice.
        """
        return (
            self.operation is MathOperation.Elwmul
            and self.blocks.fpu_models_fidelity(cfg.in_formats[0])
        )

    def warn_unmodelled(self, cfg: OpConfig) -> None:
        """A multiply the FPU does not decompose is computed exactly here."""
        if self.operation is MathOperation.Elwmul and not self.models_fidelity(cfg):
            self.blocks.fpu_warn_split_unmodelled(self.op_name)

    def build_chain(self, cfg: OpConfig) -> Chain:
        chain = Chain()
        for tile in range(cfg.tiles_per_output):
            chain.then(
                self.l1_to_srcA(cfg, source=self.source(0, tile)),
                self.l1_to_srcB(cfg, source=self.source(1, tile)),
            )
            self._math_steps(chain, cfg, accumulate=tile > 0)
        return chain.then(self.dest_to_l1(cfg, into=Reg.OUT))

    def _math_steps(self, chain: Chain, cfg: OpConfig, *, accumulate: bool) -> Chain:
        """The maths for one input tile, appended to `chain`.

        Accumulates into Dest when this tile is not the first of its block, or
        when a fidelity phase has already written Dest.
        """
        if self.models_fidelity(cfg):
            srcA_format, srcB_format = self.src_formats(cfg)
            for phase in self.blocks.fpu_phases(
                self.math_fidelity, srcA_format, srcB_format
            ):
                chain.then(
                    self.src_to_dest(
                        cfg,
                        partial(
                            self.partial_product,
                            phase=phase,
                            dest_format=cfg.dest_format,
                        ),
                        reads=(Reg.SRC_A, Reg.SRC_B),
                        accumulate=accumulate or phase > 0,
                    )
                )
        else:
            chain.then(
                self.src_to_dest(
                    cfg,
                    self.apply,
                    reads=(Reg.SRC_A, Reg.SRC_B),
                    accumulate=accumulate,
                )
            )
        return chain

    # ------------------------------------------------------------------

    def partial_product(
        self, regs: Registers, *, phase: int, dest_format: Optional[DataFormat] = None
    ) -> torch.Tensor:
        """One fidelity phase, which the FPU computes whole.

        All this op contributes is `dest_format`: each product here is a lane
        result written to Dest, which is why the pre-carry flush applies. A
        matmul's products never become lane results, so it arranges the halves
        itself rather than calling this.
        """
        return self.blocks.fpu_partial_product(
            regs[Reg.SRC_A], regs[Reg.SRC_B], phase, dest_format
        )

    def apply(self, regs: Registers) -> torch.Tensor:
        """The whole operation in one FPU step, the step that does not split.

        Add and subtract always come here, as does a multiply the FPU does not
        decompose, which today means an integer one.
        """
        return self.blocks.fpu_elementwise(
            self.operation, regs[Reg.SRC_A], regs[Reg.SRC_B]
        )
