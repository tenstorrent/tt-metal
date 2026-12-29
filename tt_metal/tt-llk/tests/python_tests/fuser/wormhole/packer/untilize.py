# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from typing import List

from fuser.block_data import BlockData
from fuser.fuser_config import GlobalConfig
from fuser.golden.pack.untilize import untilize_golden
from fuser.indexing import InvocationGranularity
from fuser.l1_operation import L1Operation
from fuser.pack_node import PackNode
from helpers.tile_shape import cpp_tensor_shape

from .common import untilize_l1_address
from .packer import Packer


class PackUntilize(Packer):
    granularity = InvocationGranularity.ROW

    golden_fn = staticmethod(untilize_golden)

    per_block_init = True
    pack_mode = "PackMode::Untilize"

    def get_headers(self) -> List[str]:
        return [
            "llk_pack.h",
            "llk_pack_common.h",
            "llk_pack_untilize.h",
        ]

    def init(
        self,
        pack_node: PackNode,
        operation: L1Operation,
        config: GlobalConfig,
        block: BlockData,
    ) -> str:
        block_ct_dim = block.block_cols
        full_ct_dim = pack_node.output.tile_count_x
        face_r_dim = pack_node.output.tile_shape.face_r_dim
        num_faces = pack_node.output.tile_shape.total_num_faces()
        dest_sync = operation.dest_sync.cpp_enum_value

        # Switch layouts without resetting the current Dest half-bank.
        return (
            f"_llk_init_packer_dest_offset_registers_<{dest_sync}, PackMode::Untilize>({cpp_tensor_shape(pack_node.output.tile_shape)});\n"
            f"_llk_pack_untilize_init_<{block_ct_dim}, {full_ct_dim}>(\n"
            f"    {pack_node.pack_dst_format.cpp_underlying_value}, {face_r_dim}, {num_faces}\n"
            f");\n"
        )

    def pack(
        self,
        pack_node: PackNode,
        operation: L1Operation,
        config: GlobalConfig,
        block: BlockData,
    ) -> str:
        block_ct_dim = block.block_cols
        full_ct_dim = pack_node.output.tile_count_x
        face_r_dim = pack_node.output.tile_shape.face_r_dim

        return (
            f"_llk_pack_untilize_<{block_ct_dim}, {full_ct_dim}>(\n"
            f"    {untilize_l1_address(pack_node.output, block)},\n"
            f"    {pack_node.pack_dst_format.cpp_underlying_value}, {face_r_dim}, {block.tile_id_dest}\n"
            f");\n"
        )

    def uninit(
        self,
        pack_node: PackNode,
        operation: L1Operation,
        config: GlobalConfig,
        block: BlockData,
    ) -> str:
        dest_sync = operation.dest_sync.cpp_enum_value
        return (
            "_llk_pack_untilize_uninit_();\n"
            f"_llk_init_packer_dest_offset_registers_<{dest_sync}, PackMode::Default>();\n"
        )
