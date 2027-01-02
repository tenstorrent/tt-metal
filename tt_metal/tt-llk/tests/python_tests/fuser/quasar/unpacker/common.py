# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

from fuser.fpu_node import FpuNode
from helpers.format_config import DataFormat

if TYPE_CHECKING:
    from fuser.fuser_config import GlobalConfig
    from fuser.l1_operation import L1Operation


def hw_configure_unpack(config: "GlobalConfig", compute_node: FpuNode) -> str:
    unpack_A_dst, unpack_B_dst = compute_node.unpack_A_dst, compute_node.unpack_B_dst
    return (
        f"_llk_unpack_hw_configure_<p_unpacr::UNP_A>(static_cast<DataFormat>({unpack_A_dst.cpp_underlying_value}));\n"
        f"_llk_unpack_hw_configure_<p_unpacr::UNP_B>(static_cast<DataFormat>({unpack_B_dst.cpp_underlying_value}));\n"
    )


# Mirrors is_quasar_unpack_reconfig_pair_supported (cunpack_common.h): the L1 to register format pairs the unpack reconfig
# accepts. Pairs left out keep the full configure, which has no such check.
_NARROW_FLOATS = {
    DataFormat.Float16,
    DataFormat.Float16_b,
    DataFormat.MxFp8R,
    DataFormat.MxFp8P,
    DataFormat.MxInt8,
    DataFormat.MxInt4,
    DataFormat.MxInt2,
}
_HALF_FLOATS = {DataFormat.Float16, DataFormat.Float16_b}


def _reconfig_supported(src: DataFormat, dst: DataFormat, to_dest: bool) -> bool:
    if src == DataFormat.Float32:
        return dst in _HALF_FLOATS | {DataFormat.Tf32} or (
            dst == DataFormat.Float32 and to_dest
        )
    if src == DataFormat.Tf32:
        return dst in _HALF_FLOATS | {DataFormat.Tf32}
    if src in _NARROW_FLOATS:
        return dst in _HALF_FLOATS or (dst == DataFormat.Tf32 and not to_dest)
    if src == DataFormat.MxFp4:
        return dst in _HALF_FLOATS or (
            dst in (DataFormat.Tf32, DataFormat.MxFp4_2x_A, DataFormat.MxFp4_2x_B)
            and not to_dest
        )
    if src == DataFormat.Int32:
        return dst == DataFormat.Int32 and to_dest
    if src in (DataFormat.UInt8, DataFormat.Int16):
        return dst == src
    if src in (DataFormat.Int8, DataFormat.Int4):
        return dst == DataFormat.Int8
    if src == DataFormat.UInt4:
        return dst in (DataFormat.Int8, DataFormat.UInt8)
    return False


def _reconfig_unpack(
    config: "GlobalConfig", unp_sel: str, src: DataFormat, dst: DataFormat, to_dest
) -> str:
    """Op-to-op format change through the reconfig LLK metal uses; the full configure for pairs it rejects."""
    if not _reconfig_supported(src, dst, to_dest):
        return f"_llk_unpack_configure_unary_<p_unpacr::{unp_sel}>(static_cast<DataFormat>({dst.cpp_underlying_value}));\n"
    dest_acc = config.dest_acc.cpp_enum_value
    to_dest_arg = ", true /*unpack_to_dest*/" if to_dest else ""
    return f"_llk_unpack_reconfig_data_format_src_<p_unpacr::{unp_sel}, {dest_acc}>({src.cpp_underlying_value}, {dst.cpp_underlying_value}{to_dest_arg});\n"


def configure_unpack(
    config: "GlobalConfig", compute_node: FpuNode, previous: FpuNode
) -> str:
    srca_changed, srcb_changed, _, _ = compute_node.unpack_changes(previous)
    code = ""
    if srca_changed:
        # Unpack to Dest shares unpacker 0 and its output format with SrcA.
        to_dest = bool(compute_node.unpack_to_dest.value)
        code += _reconfig_unpack(
            config,
            "UNP_A",
            compute_node.unpack_A_src,
            compute_node.unpack_A_dst,
            to_dest,
        )
    if srcb_changed:
        code += _reconfig_unpack(
            config,
            "UNP_B",
            compute_node.unpack_B_src,
            compute_node.unpack_B_dst,
            False,
        )
    return code


def dvalid_init(config: "GlobalConfig" = None, operation: "L1Operation" = None) -> str:
    from helpers.llk_params import PerfRunType

    if config.quasar_use_dvalid:
        if config.perf_run_type in (None, PerfRunType.L1_TO_L1):
            return "set_up_dest_dvalid_per_thread<dest_dvalid_client::UNPACK>({dest_dvalid_client::FPU, dest_dvalid_client::PACK});\n"
        return "set_up_zero_dest_dvalid_handshake_for_unpack();\n"
    return ""


def sync_with_packer(config: "GlobalConfig", operation: "L1Operation") -> str:
    if operation.needs_pack_sync:
        return (
            "_llk_sync_wait_<p_stall::STALL_SYNC, p_stall::STALL_ON_ZERO>(semaphore::PACK_UNPACK_L1);\n"
            "_llk_sync_get_<>(semaphore::PACK_UNPACK_L1);\n"
        )
    return ""


def unpack_to_dest_sync_init(config: "GlobalConfig", operation: "L1Operation") -> str:
    if not config.uses_unpack_to_dest_sync or operation.stage_id != 1:
        return ""
    return (
        "set_up_zero_dest_dvalid_handshake_for_unpack();\n"
        "_llk_unpack_dest_init_();\n"
    )


def unpack_to_dest_wait_for_dest_available(config: "GlobalConfig") -> str:
    if not config.uses_unpack_to_dest_sync:
        return ""
    return "_llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();\n"


def unpack_to_dest_section_done(
    config: "GlobalConfig", operation: "L1Operation"
) -> str:
    if not config.uses_unpack_to_dest_sync:
        return ""
    return "_llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();\n"
