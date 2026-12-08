# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Datacopy."""

from typing import Mapping, Sequence, Tuple

from helpers.data_format_inference import unpacks_to_dest

from ...data_transfer_blocks.data_transfer_blocks import DEST_32_BIT_FORMATS
from ..chain import Chain, Dest, In, Out, Reg
from ..golden import Golden, OpConfig


class DataCopyGolden(Golden):
    """A copy is the dataflow with nothing in the middle.

    Because dest_to_l1 really packs, a format-converting copy is requantized
    onto the output lattice, unlike a golden that only casts dtypes.
    """

    op_name = "datacopy"

    def tile_grid(
        self, layout: Mapping[str, int], operand_tiles: Sequence[int]
    ) -> Tuple[int, int]:
        """One output tile per input tile. A copy folds nothing into Dest."""
        if layout["num_tiles_per_output"] != 1:
            raise ValueError(
                f"{type(self).__name__} copies each tile on its own and does "
                f"not fold tiles into one Dest, so num_tiles_per_output must "
                f"be 1, got {layout['num_tiles_per_output']}"
            )
        return super().tile_grid(layout, operand_tiles)

    def build_chain(self, cfg: OpConfig) -> Chain:
        # A 32-bit input at dest_acc=Yes is written straight to Dest and never
        # reaches a src register. Through SrcA a Float32 would be cut to the
        # src family's mantissa and an Int32 refused outright.
        direct = unpacks_to_dest(
            cfg.in_formats[0], cfg.dest_format in DEST_32_BIT_FORMATS
        )
        chain = Chain()
        for tile in range(cfg.output_tiles):
            if direct:
                chain.then(self.l1_to_dest(cfg, source=In(0, tile), into=Dest(tile)))
            else:
                chain.then(
                    self.l1_to_srcA(cfg, source=In(0, tile)),
                    self.src_to_dest(
                        cfg,
                        lambda regs: regs[Reg.SRC_A],
                        reads=(Reg.SRC_A,),
                        into=Dest(tile),
                    ),
                )
            chain.then(self.dest_to_l1(cfg, into=Out(tile), source=Dest(tile)))
        return chain
