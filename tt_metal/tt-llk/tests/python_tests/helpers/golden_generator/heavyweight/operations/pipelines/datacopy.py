# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Datacopy."""

from helpers.data_format_inference import unpacks_to_dest

from ...data_transfer_blocks.data_transfer_blocks import DEST_32_BIT_FORMATS
from ..chain import Chain, In, Reg
from ..golden import Golden, OpConfig


class DataCopyGolden(Golden):
    """A copy is the dataflow with nothing in the middle.

    Because dest_to_l1 really packs, a format-converting copy is requantized
    onto the output lattice, unlike a golden that only casts dtypes.
    """

    op_name = "datacopy"

    def build_chain(self, cfg: OpConfig) -> Chain:
        if unpacks_to_dest(cfg.in_formats[0], cfg.dest_format in DEST_32_BIT_FORMATS):
            # A 32-bit input at dest_acc=Yes is written straight to Dest and
            # never reaches a src register. Through SrcA a Float32 would be cut
            # to the src family's mantissa and an Int32 refused outright.
            return Chain(
                [
                    self.l1_to_dest(cfg, source=In(0)),
                    self.dest_to_l1(cfg, into=Reg.OUT),
                ]
            )
        return Chain(
            [
                self.l1_to_srcA(cfg, source=In(0)),
                self.src_to_dest(cfg, lambda regs: regs[Reg.SRC_A], reads=(Reg.SRC_A,)),
                self.dest_to_l1(cfg, into=Reg.OUT),
            ]
        )
