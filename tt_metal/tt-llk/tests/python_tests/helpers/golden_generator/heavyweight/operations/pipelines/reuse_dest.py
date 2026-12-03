# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC

"""Element-wise binary with Dest fed back in as an operand."""

from typing import TYPE_CHECKING, List, Optional, Sequence, Union

import torch
from helpers.format_config import DataFormat
from helpers.llk_params import (
    DestAccumulation,
    EltwiseBinaryReuseDestType,
    MathFidelity,
    MathOperation,
)
from helpers.tile_constants import MAX_FACE_R_DIM, MAX_NUM_FACES

from ..chain import Chain, Reg, Registers, StageRecord
from ..golden import OpConfig, check_source_layout, is_l1_image
from .eltwise import EltwiseBinaryGolden

if TYPE_CHECKING:
    # arch imports this module to build its table of pipelines, so the name is
    # only borrowed for the annotation and never at run time.
    from ..arch import ArchProfile


class EltwiseBinaryReuseDestGolden(EltwiseBinaryGolden):
    """Fold several input tiles into one output tile through Dest.

    Unlike an accumulating op, nothing sums: each pass *replaces* Dest with
    ``srcA op srcB``, and the feedback happens through the operand. One src
    register is loaded from Dest rather than from L1.

        l1_to_srcA(seed), datacopy(A2D)             seeds Dest through SrcA
        repeat: dest_to_srcA, l1_to_srcB, math      (or the srcB mirror)
        dest_to_l1

    The round trip is lossy on purpose: Dest is wider than a src register, so
    feeding it back re-quantizes, and the chain models that where the hardware
    does it rather than carrying full precision through the loop.
    """

    def __init__(
        self,
        operation: MathOperation = MathOperation.Elwadd,
        math_fidelity: MathFidelity = MathFidelity.LoFi,
        reuse_dest_type: EltwiseBinaryReuseDestType = (
            EltwiseBinaryReuseDestType.DEST_TO_SRCA
        ),
        arch: Optional["ArchProfile"] = None,
        blocks=None,
    ):
        super().__init__(operation, math_fidelity, arch, blocks)
        self.reuse_dest_type = reuse_dest_type
        self.op_name = f"reuse_dest:{operation.name.lower()}"

    #: Register the seed tile is placed in before the chain runs.
    SEED = Reg.SEED

    def build_chain(self, cfg: OpConfig) -> Chain:
        # The seed reaches Dest through SrcA, not straight from L1: the kernel
        # unpacks into SrcA and moves it over with an A2D datacopy, so the seed
        # sees src-register storage on the way. l1_to_dest would model the
        # unpack_to_dest path this test does not configure, which only changes
        # the numbers for an input wider than a src datum.
        chain = Chain(
            [
                self.l1_to_srcA(cfg, source=self.SEED),
                self.src_to_dest(
                    cfg,
                    lambda regs: regs[Reg.SRC_A],
                    reads=(Reg.SRC_A,),
                    name="datacopy(A2D)",
                ),
            ]
        )
        for tile in range(cfg.tiles_per_output):
            if self.reuse_dest_type is EltwiseBinaryReuseDestType.DEST_TO_SRCA:
                chain.then(
                    self.dest_to_srcA(cfg),
                    self.l1_to_srcB(cfg, source=self.source(1, tile)),
                )
            elif self.reuse_dest_type is EltwiseBinaryReuseDestType.DEST_TO_SRCB:
                chain.then(
                    self.l1_to_srcA(cfg, source=self.source(0, tile)),
                    self.dest_to_srcB(cfg),
                )
            else:
                # Named rather than caught by an else: the enum also has NONE,
                # which an else would quietly build as the SrcB chain, a
                # different operation that still returns a plausible tile, with
                # one stimulus never read.
                raise ValueError(
                    f"{self.reuse_dest_type} does not feed Dest back into an "
                    f"operand, so there is no reuse-dest chain to build. This "
                    f"golden models DEST_TO_SRCA and DEST_TO_SRCB; for NONE use "
                    f"the plain element-wise binary golden."
                )
            # Replaces Dest rather than accumulating: the feedback is the
            # operand, not an accumulator.
            self._math_steps(chain, cfg, accumulate=False)
        return chain.then(self.dest_to_l1(cfg, into=Reg.OUT))

    def run(
        self,
        stimuli: Sequence[torch.Tensor],
        in_formats: Union[DataFormat, Sequence[DataFormat]],
        out_format: DataFormat,
        *,
        inner_dim: int = 1,
        output_tiles_in_block: int = 1,
        dest_acc: Union[bool, DestAccumulation] = False,
        dest_format: Optional[DataFormat] = None,
        num_faces: int = MAX_NUM_FACES,
        face_r_dim: int = MAX_FACE_R_DIM,
        dense_layout: bool = False,
        trace: Optional[List[StageRecord]] = None,
        dest_out: Optional[List[torch.Tensor]] = None,
        **pack_effects,
    ) -> torch.Tensor:
        """Run the fold over pre-tilized stimuli, returning one tile per output tile.

        `inner_dim` input tiles collapse into each output tile. The inputs a
        given output tile consumes are strided by `output_tiles_in_block`, not
        contiguous, because the kernel walks a block at a time.

        Pass a list as `dest_out` to also collect each output tile's Dest
        contents as they stood *before* the pack: the intermediate value the
        golden expects, to show beside a packed-output mismatch. It narrows
        whether the math or the packer disagreed, but deciding that needs the
        device's own Dest too, most simply a Float16-output run, where the
        device's packed result is its Dest.
        """
        src_a, src_b = stimuli
        geometry = dict(num_faces=num_faces, face_r_dim=face_r_dim)
        in_formats, cfg = self._make_config(
            in_formats,
            out_format,
            operands=2,
            geometry=geometry,
            tiles_per_output=inner_dim,
            dest_format=dest_format,
            dest_acc=dest_acc,
            pack_effects=pack_effects,
        )
        chain = self.chain_for(cfg)

        # The fold indexes inputs by block, so a short block would skip tiles
        # or read past the end rather than fail.
        if inner_dim <= 0 or output_tiles_in_block <= 0:
            raise ValueError(
                f"inner_dim and output_tiles_in_block must be positive, got "
                f"{inner_dim} and {output_tiles_in_block}"
            )
        tiles = [
            self._operand_tiles(i, values, in_formats[i], geometry)
            for i, values in enumerate((src_a, src_b))
        ]
        if tiles[0] != tiles[1]:
            raise ValueError(f"operands differ in size: {tiles} tiles")
        tile_count_in = tiles[0]
        input_tiles_in_block = inner_dim * output_tiles_in_block
        if tile_count_in % input_tiles_in_block:
            raise ValueError(
                f"{tile_count_in} input tiles is not a whole number of "
                f"{input_tiles_in_block}-tile blocks (inner_dim={inner_dim} x "
                f"output_tiles_in_block={output_tiles_in_block})"
            )
        # An image states its own layout. Only a tensor leaves it to be inferred.
        dense_layout = dense_layout or not [
            v for v in (src_a, src_b) if not is_l1_image(v)
        ]
        check_source_layout(tile_count_in, geometry, dense_layout)
        tile_count_out = tile_count_in // inner_dim

        # Only one operand per tile is streamed: the other register is fed by
        # the Dest feedback, so staging both would pack half the tiles for
        # nothing. Which one it is comes from the chain rather than from the
        # mode, so the two cannot drift apart.
        operands = (src_a, src_b)
        staged = {
            self.source(operand, tile): (operand, tile)
            for tile in range(inner_dim)
            for operand in range(len(operands))
        }
        for slot in chain.unread(list(staged)):
            del staged[slot]
        if len(staged) != inner_dim:
            raise ValueError(
                f"{type(self).__name__}'s chain reads "
                f"{[str(slot) for slot in staged]} out of the "
                f"{len(operands)} operands staged for each of {inner_dim} "
                f"tiles. A reuse-dest chain takes exactly one operand per "
                f"tile, the other side of the multiply being Dest itself."
            )

        # bytearray, not a list: extending a list with one of these buffers
        # would build a Python int per output byte.
        packed = bytearray()
        # Two index schemes over one tensor: the seed sits at the output tile's
        # own position, the streamed operands walk the block. They coincide
        # within a single block and diverge only across blocks, which the
        # device test excludes in valid_output_dimensions because the kernel
        # indexes relative to the block there.
        for out_tile in range(tile_count_out):
            block = out_tile // output_tiles_in_block
            in_block = out_tile % output_tiles_in_block
            regs = Registers(
                {
                    self.SEED: self._operand_tile(
                        src_a, out_tile, in_formats[0], geometry, tile_count_in
                    )
                }
            )
            for slot, (operand, tile) in staged.items():
                index = (
                    block * input_tiles_in_block
                    + tile * output_tiles_in_block
                    + in_block
                )
                regs[slot] = self._operand_tile(
                    operands[operand],
                    index,
                    in_formats[operand],
                    geometry,
                    tile_count_in,
                )
            finished = chain.run(regs, trace=trace, block=out_tile)
            packed.extend(finished[Reg.OUT])
            if dest_out is not None:
                dest_out.append(finished[Reg.DEST].flatten().float())
        return self.blocks.unpack_from_l1(packed, out_format, **geometry)
