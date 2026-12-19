# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from typing import List

from fuser.base_packer import Packer as BasePacker
from fuser.block_data import BlockData
from fuser.fpu_node import FpuNode
from fuser.fuser_config import GlobalConfig
from fuser.golden.pack.pack import pack_golden
from fuser.indexing import InvocationGranularity
from fuser.l1_operation import L1Operation
from fuser.pack_node import PackNode
from helpers.format_config import DataFormat

from ..unpacker.tilize_a import UnpackerTilizeA

# The BH tilize unpacker tilizes these datums itself, so the packer's tilize workaround must not run on them
TILIZE_SELF_FORMATS = (DataFormat.Fp8_e4m3, DataFormat.Int8, DataFormat.UInt8)


def self_tilized(node) -> bool:
    return (
        isinstance(node, FpuNode)
        and isinstance(node.unpacker, UnpackerTilizeA)
        and node.unpack_A_src in TILIZE_SELF_FORMATS
    )


class Packer(BasePacker):
    granularity = InvocationGranularity.TILE
    golden_fn = staticmethod(pack_golden)

    def get_headers(self) -> List[str]:
        return [
            "llk_pack.h",
            "llk_pack_common.h",
            "perf.h",
        ]

    def init(
        self,
        pack_node: PackNode,
        operation: L1Operation,
        config: GlobalConfig,
        block: BlockData,
    ) -> str:
        bh_pack_mode = operation.bh_tilize.pack_mode_value
        face_r_dim = pack_node.output.tile_shape.face_r_dim
        num_faces = pack_node.output.tile_shape.total_num_faces()
        skip_workaround = str(
            any(self_tilized(node) for node in operation.math_nodes)
        ).lower()
        return (
            f"    _llk_pack_init_<{bh_pack_mode}, false /* zero_output */, false /* skip_addrmod_config */>(\n"
            f"        {pack_node.pack_src_format.cpp_underlying_value}, {face_r_dim}, TILE_C_DIM, {num_faces}, 1 /* num_tiles */, {skip_workaround} /* skip_bh_tilize_workaround */\n"
            f"    );\n"
        )

    def pack(
        self,
        pack_node: PackNode,
        operation: L1Operation,
        config: GlobalConfig,
        block: BlockData,
    ) -> str:
        dest_acc = config.dest_acc.cpp_enum_value
        dest_sync = f"DstSync::Sync{operation.dest_sync.name}"
        buffer = pack_node.output.cpp_name
        return f"_llk_pack_<{dest_sync}, {dest_acc}, ckernel::PackMode::Default>({block.tile_id_dest}, L1_ADDRESS({buffer}[{block.tile_id_out}]));\n"
