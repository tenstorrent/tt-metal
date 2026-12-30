# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Datacopy."""

from typing import TYPE_CHECKING, Optional, Sequence

from helpers.data_format_inference import unpacks_to_dest
from helpers.llk_params import DataCopyType

from ...data_transfer_blocks.data_transfer_blocks import DEST_32_BIT_FORMATS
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
    ):
        """`data_copy_type` names the src register. None goes straight to Dest
        wherever the harness unpacks to Dest, and through SrcA elsewhere."""
        super().__init__(arch, blocks)
        self.data_copy_type = data_copy_type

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
        chain = Chain()
        for tile in range(cfg.output_tiles):
            if direct:
                chain.then(self.l1_to_dest(cfg, source=In(0, tile), into=Dest(tile)))
            else:
                chain.then(
                    # The only operand, so index 0 even for SrcB.
                    unpack(cfg, source=In(0, tile), into=register, index=0),
                    # A MOV, which on Quasar truncates into a 16-bit Dest. A
                    # 32-bit Dest holds every src datum exactly.
                    self.src_to_dest(
                        cfg,
                        lambda regs: regs[register],
                        reads=(register,),
                        into=Dest(tile),
                        mov=True,
                    ),
                )
            chain.then(self.dest_to_l1(cfg, into=Out(tile), source=Dest(tile)))
        return chain
