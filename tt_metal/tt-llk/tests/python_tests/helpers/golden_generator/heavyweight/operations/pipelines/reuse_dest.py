# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Element-wise binary with Dest fed back in as an operand."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence

from helpers.llk_params import (
    EltwiseBinaryReuseDestType,
    MathFidelity,
    MathOperation,
)

from ..chain import Chain, Dest, Out, Reg
from ..golden import OpConfig
from .eltwise import EltwiseBinaryGolden

if TYPE_CHECKING:
    # Annotation only, since arch imports this module.
    from ..arch import Arch


@dataclass(frozen=True)
class ReuseDestLayout:
    """``inner_dim`` inputs per output tile, strided by ``output_tiles_in_block``."""

    inner_dim: int = 1
    output_tiles_in_block: int = 1

    @property
    def tiles_per_output(self) -> int:
        """Input tiles folded into each output tile."""
        return self.inner_dim


class EltwiseBinaryReuseDestGolden(EltwiseBinaryGolden):
    """Fold several input tiles into one output tile through Dest.

    Nothing sums. Each pass *replaces* Dest with ``srcA op srcB``, and the
    feedback is the operand: one src register is loaded from Dest, not L1.

        l1_to_srcA(seed), datacopy(A2D)             seeds Dest through SrcA
        repeat: dest_to_srcA, l1_to_srcB, math      (or the srcB mirror)
        dest_to_l1

    The round trip is lossy on purpose. Dest is wider than a src register, so
    feeding it back re-quantizes where the hardware does.
    """

    def __init__(
        self,
        operation: MathOperation = MathOperation.Elwadd,
        math_fidelity: MathFidelity = MathFidelity.LoFi,
        reuse_dest_type: EltwiseBinaryReuseDestType = (
            EltwiseBinaryReuseDestType.DEST_TO_SRCA
        ),
        arch: Optional["Arch"] = None,
        blocks=None,
    ):
        super().__init__(operation, math_fidelity, arch, blocks)
        self.reuse_dest_type = reuse_dest_type
        self.op_name = f"reuse_dest:{operation.name.lower()}"

    LAYOUT = ReuseDestLayout

    #: One operand comes from Dest, so most of the other's tiles go unread.
    READS_EVERY_INPUT = False

    def output_tile_count(
        self, layout: ReuseDestLayout, operand_tiles: Sequence[int]
    ) -> int:
        """Output tiles, once the inputs are whole blocks of ``inner_dim`` per output."""
        inner_dim = layout.inner_dim
        output_tiles_in_block = layout.output_tiles_in_block
        # The fold indexes inputs by block, so a short block would skip tiles
        # or read past the end rather than fail.
        if inner_dim <= 0 or output_tiles_in_block <= 0:
            raise ValueError(
                f"inner_dim and output_tiles_in_block must be positive, got "
                f"{inner_dim} and {output_tiles_in_block}"
            )
        # The chain reads one operand's tiles in DEST_TO_SRCB, so it would run
        # on one and drop a third.
        if len(operand_tiles) != 2:
            raise ValueError(f"reuse-dest takes two operands, got {len(operand_tiles)}")
        if len(set(operand_tiles)) > 1:
            raise ValueError(f"operands differ in size: {list(operand_tiles)} tiles")
        tile_count_in = operand_tiles[0]
        input_tiles_in_block = inner_dim * output_tiles_in_block
        if tile_count_in % input_tiles_in_block:
            raise ValueError(
                f"{tile_count_in} input tiles is not a whole number of "
                f"{input_tiles_in_block}-tile blocks (inner_dim={inner_dim} x "
                f"output_tiles_in_block={output_tiles_in_block})"
            )
        return tile_count_in // inner_dim

    def build_chain(self, cfg: OpConfig) -> Chain:
        if self.reuse_dest_type not in (
            EltwiseBinaryReuseDestType.DEST_TO_SRCA,
            EltwiseBinaryReuseDestType.DEST_TO_SRCB,
        ):
            # Explicit, since NONE would otherwise build the SrcB chain.
            raise ValueError(
                f"{self.reuse_dest_type} does not feed Dest back into an "
                f"operand, so there is no reuse-dest chain to build. This "
                f"golden models DEST_TO_SRCA and DEST_TO_SRCB; for NONE use "
                f"the plain element-wise binary golden."
            )
        inner_dim = cfg.tiles_per_output
        output_tiles_in_block = cfg.layout.output_tiles_in_block
        chain = Chain()
        for out in range(cfg.output_tiles):
            dest = Dest(out)
            # The seed is at the output's own index, the stream walks the block.
            block, in_block = divmod(out, output_tiles_in_block)
            # The kernel seeds through SrcA with an A2D datacopy, a MOV like
            # the datacopy op's.
            chain.then(
                self.l1_to_srcA(cfg, source=self.source(0, out)),
                self.src_to_dest(
                    cfg,
                    lambda regs: regs[Reg.SRC_A],
                    reads=(Reg.SRC_A,),
                    into=dest,
                    name="datacopy(A2D)",
                    mov=True,
                ),
            )
            for tile in range(inner_dim):
                index = (
                    block * inner_dim * output_tiles_in_block
                    + tile * output_tiles_in_block
                    + in_block
                )
                if self.reuse_dest_type is EltwiseBinaryReuseDestType.DEST_TO_SRCA:
                    chain.then(
                        self.dest_to_srcA(cfg, source=dest),
                        self.l1_to_srcB(cfg, source=self.source(1, index)),
                    )
                else:
                    chain.then(
                        self.l1_to_srcA(cfg, source=self.source(0, index)),
                        self.dest_to_srcB(cfg, source=dest),
                    )
                # Replaces Dest, since Dest is already an operand.
                self._math_steps(chain, cfg, accumulate=False, dest=dest)
            chain.then(self.dest_to_l1(cfg, into=Out(out), source=dest))
        return chain
