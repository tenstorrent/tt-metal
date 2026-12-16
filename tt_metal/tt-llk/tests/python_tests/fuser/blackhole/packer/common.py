# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

from fuser.wormhole.packer.common import (  # noqa: F401
    l1_accumulation_config,
    pack_reduce_mask_clear,
    pack_reduce_mask_config,
    packer_dest_section_done,
    packer_sync_with_unpacker,
    packer_wait_for_math,
    untilize_l1_address,
)
from helpers.format_config import DataFormat
from helpers.golden_generators import PackGolden
from helpers.llk_params import DestAccumulation

if TYPE_CHECKING:
    from fuser.fuser_config import GlobalConfig
    from fuser.l1_operation import L1Operation
    from fuser.pack_node import PackNode


def relu_config(
    config: "GlobalConfig", operation: "L1Operation", node: "PackNode"
) -> str:
    # A 32-bit Dst packed as FP16 goes through ReLU before its exponent is narrowed, so the threshold is BF16 bits
    threshold_format = node.pack_src_format
    if (
        config.dest_acc == DestAccumulation.Yes
        and threshold_format == DataFormat.Float16
    ):
        threshold_format = DataFormat.Float16_b
    relu_config_val = PackGolden.generate_relu_config(
        node.pack_relu, node.relu_threshold, threshold_format
    )
    return f"_llk_pack_relu_config_(ReluConfig::from_packed({relu_config_val}));\n"


def pack_dest_init(
    config: "GlobalConfig", operation: "L1Operation", node: "PackNode"
) -> str:
    if operation.stage_id != 1:
        return ""
    dest_sync = operation.dest_sync.cpp_enum_value
    dest_acc = config.dest_acc.cpp_enum_value
    return f"_llk_pack_dest_init_<{dest_sync}, {dest_acc}>();\n"


def hw_configure_pack(
    config: "GlobalConfig", operation: "L1Operation", node: "PackNode"
) -> str:
    output, pack_src, pack_dst = node.output, node.pack_src_format, node.pack_dst_format
    dest_acc = config.dest_acc.cpp_enum_value
    pack_mode = operation.bh_tilize.pack_mode_value
    return (
        f"_llk_pack_hw_configure_<{dest_acc}, {pack_mode}>(\n"
        f"    {pack_src.cpp_underlying_value}, {pack_dst.cpp_underlying_value}, {output.tile_size}, {output.tile_shape.face_r_dim}, {output.tile_shape.total_col_dim()}, {output.tile_shape.total_num_faces()}\n"
        f");\n"
    )


def configure_pack(
    config: "GlobalConfig", node: "PackNode", previous: "PackNode"
) -> str:
    if not node.pack_changed(previous):
        return ""
    output, pack_src, pack_dst = node.output, node.pack_src_format, node.pack_dst_format
    dest_acc = config.dest_acc.cpp_enum_value
    return (
        f"_llk_pack_reconfig_data_format_<{dest_acc}>(\n"
        f"    {pack_src.cpp_underlying_value}, {pack_dst.cpp_underlying_value}, {output.tile_size}, {output.tile_shape.total_col_dim()}, {output.tile_shape.total_num_faces()}\n"
        f");\n"
    )
