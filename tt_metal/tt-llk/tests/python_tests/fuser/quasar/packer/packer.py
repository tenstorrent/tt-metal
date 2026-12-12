# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from typing import List

from fuser.base_packer import Packer as BasePacker
from fuser.block_data import BlockData
from fuser.fuser_config import GlobalConfig
from fuser.golden.pack.common import append_tile
from fuser.indexing import InvocationGranularity
from fuser.l1_operation import L1Operation
from fuser.operand import BfdId
from fuser.pack_node import PackNode


def pack_golden(call, state, pack_node, operation, config):
    # A block call packs block_rows * block_cols consecutive Dest tiles to consecutive L1 tiles.
    tiles = (
        state.dest.block_tiles_x * state.dest.block_tiles_y
        if pack_node.packer.block_call
        else 1
    )
    for tile in range(tiles):
        append_tile(
            call.dest + tile, call.out + tile, state, pack_node, operation, config
        )


class Packer(BasePacker):
    granularity = InvocationGranularity.TILE
    golden_fn = staticmethod(pack_golden)

    # Set where production packs a whole contiguous block in one call.
    block_call = False

    def get_headers(self) -> List[str]:
        return [
            "llk_pack.h",
            "llk_pack_common.h",
        ]

    def init(
        self,
        pack_node: PackNode,
        operation: L1Operation,
        config: GlobalConfig,
        block: BlockData,
    ) -> str:
        tensor_shape = pack_node.output.tile_shape.cpp_value
        return (
            "{\n"
            + pack_node.output.program_bfd(BfdId.PACK0, result_name="bfd_id")
            + f"_llk_pack_init_(bfd_id, {tensor_shape}, 1);\n"
            + "}\n"
        )

    def pack(
        self,
        pack_node: PackNode,
        operation: L1Operation,
        config: GlobalConfig,
        block: BlockData,
    ) -> str:
        tensor_shape = pack_node.output.tile_shape.cpp_value
        if self.block_call:
            tiles = block.block_rows * block.block_cols
            return (
                f"_llk_pack_({block.tile_id_dest}, {block.tile_id_out}, "
                f"{tensor_shape}, {tiles});\n"
            )
        return (
            f"_llk_pack_({block.tile_id_dest}, {block.tile_id_out}, {tensor_shape});\n"
        )
