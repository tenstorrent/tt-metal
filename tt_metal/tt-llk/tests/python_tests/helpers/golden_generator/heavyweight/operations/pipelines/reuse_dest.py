# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Element-wise binary with Dest fed back in as an operand."""

from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional, Sequence, Tuple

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
    """``inner_dim`` input tiles fold into each output tile.

    The inputs one output tile consumes are strided by
    ``output_tiles_in_block`` rather than contiguous, because the kernel walks
    a block at a time.
    """

    inner_dim: int = 1
    output_tiles_in_block: int = 1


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

    #: One operand comes from Dest, so the device never unpacks most of the
    #: other operand's tiles, and neither does this.
    READS_EVERY_INPUT = False

    def tile_grid(
        self, layout: ReuseDestLayout, operand_tiles: Sequence[int]
    ) -> Tuple[int, int]:
        """``inner_dim`` input tiles per output tile, walked a block at a time."""
        inner_dim = layout.inner_dim
        output_tiles_in_block = layout.output_tiles_in_block
        # The fold indexes inputs by block, so a short block would skip tiles
        # or read past the end rather than fail.
        if inner_dim <= 0 or output_tiles_in_block <= 0:
            raise ValueError(
                f"inner_dim and output_tiles_in_block must be positive, got "
                f"{inner_dim} and {output_tiles_in_block}"
            )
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
        return inner_dim, tile_count_in // inner_dim

    def build_chain(self, cfg: OpConfig) -> Chain:
        if self.reuse_dest_type not in (
            EltwiseBinaryReuseDestType.DEST_TO_SRCA,
            EltwiseBinaryReuseDestType.DEST_TO_SRCB,
        ):
            # Named rather than left to an else, since the enum also has NONE,
            # which would quietly build the SrcB chain.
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
            # Two index schemes over one operand. The seed sits at the output
            # tile's own position, the streamed tiles walk the block. They
            # diverge only across blocks, which valid_output_dimensions excludes.
            block, in_block = divmod(out, output_tiles_in_block)
            # The seed goes through SrcA, not straight from L1. The kernel
            # unpacks into SrcA and moves it over with an A2D datacopy, so the
            # seed sees src-register storage on the way.
            chain.then(
                self.l1_to_srcA(cfg, source=self.source(0, out)),
                self.src_to_dest(
                    cfg,
                    lambda regs: regs[Reg.SRC_A],
                    reads=(Reg.SRC_A,),
                    into=dest,
                    name="datacopy(A2D)",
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
                # Replaces Dest rather than accumulating, the feedback being
                # the operand.
                self._math_steps(chain, cfg, accumulate=False, dest=dest)
            chain.then(self.dest_to_l1(cfg, into=Out(out), source=dest))
        return chain
