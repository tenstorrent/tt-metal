# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Element-wise binary operations."""

from dataclasses import replace
from functools import partial
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import BroadcastType, MathFidelity, MathOperation

from ..chain import Chain, Dest, Out, Reg, Registers
from ..golden import Golden, OpConfig
from .sfpu import TileOp, sfpu_on_dest_step

if TYPE_CHECKING:
    # Annotation only, since arch imports this module.
    from ..arch import Arch


class EltwiseBinaryGolden(Golden):
    """L1 -> SrcA, L1 -> SrcB -> op -> Dest -> L1, with an optional SFPU op
    on each Dest tile before the pack.

    Add and subtract are exact, since the FPU splits only multiplies into
    fidelity phases. A multiply runs one step per phase, so HiFi4 has four.
    """

    def __init__(
        self,
        operation: MathOperation = MathOperation.Elwadd,
        math_fidelity: MathFidelity = MathFidelity.HiFi4,
        arch: Optional["Arch"] = None,
        blocks=None,
        *,
        broadcast: BroadcastType = BroadcastType.None_,
        sfpu: Optional[TileOp] = None,
    ):
        """`broadcast` is the kernel's ``BROADCAST_TYPE``: the FPU reads SrcB
        with part of each tile replicated. `sfpu` runs on each output tile in
        Dest once its FPU op is done, as a kernel that calls an SFPU op on
        the tile before packing it does."""
        super().__init__(arch, blocks)
        if sfpu is not None and not isinstance(sfpu, TileOp):
            raise ValueError(
                f"{type(sfpu).__name__} after an eltwise op is not modelled, "
                f"only an op on one Dest tile at a time"
            )
        self.operation = operation
        self.math_fidelity = math_fidelity
        self.broadcast_type = broadcast
        self.sfpu = sfpu
        self.op_name = f"eltwise:{operation.name.lower()}"

    # ------------------------------------------------------------------

    def src_formats(self, cfg: OpConfig) -> Tuple[DataFormat, DataFormat]:
        """The src format each operand lands in, as the chain loads it.

        The phase schedule reads these, so they have to match the steps the
        chain builds, not the L1 formats.
        """
        return self._default_src_format(cfg, 0), self._default_src_format(cfg, 1)

    def models_fidelity(self, cfg: OpConfig) -> bool:
        """Whether the multiply runs as accumulated partial products.

        Add and subtract are exact, so only a multiply can decompose, and
        whether it does is the FPU's call: an integer datum has no mantissa
        to slice.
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
        """Output tile ``t`` folds input tiles from ``t * depth`` into ``Dest(t)``.

        Output tiles are independent, so each step runs on all of them at
        once: fold step ``k`` unpacks input tile ``t * depth + k`` of every
        output tile ``t`` together.
        """
        depth = cfg.tiles_per_output
        pack_cfg = cfg
        if self.sfpu is not None:
            # The packer reads what the SFPU op leaves in Dest.
            pack_cfg = replace(
                cfg, dest_format=self.sfpu.dest_format_after(cfg.dest_format)
            )
        chain = Chain()
        for group in self.tile_groups(cfg):
            dests = [Dest(out) for out in group]
            for tile in range(depth):
                indices = [out * depth + tile for out in group]
                chain.then(
                    self.l1_to_srcA(
                        cfg, source=[self.source(0, index) for index in indices]
                    ),
                    self.l1_to_srcB(
                        cfg, source=[self.source(1, index) for index in indices]
                    ),
                )
                if self.broadcast_type != BroadcastType.None_:
                    chain.then(self.broadcast(cfg, Reg.SRC_B, self.broadcast_type))
                self._math_steps(chain, cfg, accumulate=tile > 0, dest=dests)
            if self.sfpu is not None and self.sfpu.runs_on_sfpu:
                for dest in dests:
                    chain.then(sfpu_on_dest_step(self.blocks, self.sfpu, cfg, dest))
            chain.then(
                self.dest_to_l1(
                    pack_cfg, into=[Out(out) for out in group], source=dests
                )
            )
        return chain

    def _math_steps(
        self, chain: Chain, cfg: OpConfig, *, accumulate: bool, dest: Sequence[Dest]
    ) -> Chain:
        """Append the maths for one input tile of each output tile into `dest`."""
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
                        into=dest,
                        accumulate=accumulate or phase > 0,
                    )
                )
        else:
            chain.then(
                self.src_to_dest(
                    cfg,
                    self.apply,
                    reads=(Reg.SRC_A, Reg.SRC_B),
                    into=dest,
                    accumulate=accumulate,
                )
            )
        return chain

    # ------------------------------------------------------------------

    def partial_product(
        self, regs: Registers, *, phase: int, dest_format: Optional[DataFormat] = None
    ) -> torch.Tensor:
        """One fidelity phase, computed whole by the FPU.

        This op supplies only `dest_format`. Each product here is a lane
        result written to Dest, so the pre-carry flush applies. A matmul's
        products never become lane results, so it does not call this.
        """
        return self.blocks.fpu_partial_product(
            regs[Reg.SRC_A], regs[Reg.SRC_B], phase, dest_format
        )

    def apply(self, regs: Registers) -> torch.Tensor:
        """The whole operation in one FPU step, with no split.

        Add and subtract always come here, and so does a multiply the FPU does
        not decompose, which today means an integer one.
        """
        return self.blocks.fpu_elementwise(
            self.operation, regs[Reg.SRC_A], regs[Reg.SRC_B]
        )
