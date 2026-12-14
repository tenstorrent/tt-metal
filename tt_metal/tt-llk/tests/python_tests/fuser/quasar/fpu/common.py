# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

from helpers.llk_params import PerfRunType

if TYPE_CHECKING:
    from fuser.fpu_node import FpuNode
    from fuser.fuser_config import GlobalConfig
    from fuser.l1_operation import L1Operation


def fidelity_source_formats(compute_unit: "FpuNode") -> tuple[str, str]:
    src_a, src_b = compute_unit.unpack_A_dst, compute_unit.unpack_B_dst
    return src_a.cpp_enum_value, src_b.cpp_enum_value


def hw_configure_math(dest_acc: str, alu_formats) -> str:
    src_a, src_b = alu_formats
    return (
        f"_llk_math_srcAB_hw_configure_<{dest_acc}>(\n"
        f"    {src_a.cpp_enum_value}, {src_b.cpp_enum_value}\n"
        f");\n"
    )


def configure_math(
    dest_acc: str,
    old_formats,
    new_formats,
) -> str:
    # Each FPU op init programs the ALU itself via configure_alu_cfg (as in tt-metal),
    # so a format change between nodes needs no separate reconfig here.
    return ""


def configure_alu_cfg(
    config: "GlobalConfig", compute_unit: "FpuNode", cfg_type: str
) -> str:
    """Emit the ALU format config an FPU op init owns, as every metal llk_api op init does."""
    src_a, src_b = (fmt.cpp_enum_value for fmt in compute_unit.alu_formats(config))
    dest_acc = config.dest_acc.cpp_enum_value
    return (
        f"_configure_alu_cfg_<{cfg_type}, {dest_acc}>(\n"
        f"    {src_a}, {src_b}\n"
        f");\n"
    )


def math_pack_sync_init(config: "GlobalConfig", operation: "L1Operation") -> str:
    dest_sync = operation.dest_sync.cpp_enum_value
    if config.quasar_use_dvalid:
        if config.perf_run_type in (None, PerfRunType.L1_TO_L1):
            return "set_up_dest_dvalid_per_thread<dest_dvalid_client::FPU>({dest_dvalid_client::FPU, dest_dvalid_client::PACK});\n"
        return "set_up_zero_dest_dvalid_handshake_for_math();\n"
    if operation.stage_id != 1:
        return ""
    code = ""
    # The member tests init the math-pack sync for the runs that use it: not PACK_ISOLATE, not SFPU_ISOLATE (no
    # section done on either thread), and UNPACK_ISOLATE only when its stand-in lender runs the section done
    # (unpack to Dest).
    if config.perf_run_type not in (
        PerfRunType.PACK_ISOLATE,
        PerfRunType.SFPU_ISOLATE,
    ) and (
        config.perf_run_type != PerfRunType.UNPACK_ISOLATE
        or config.quasar_unpack_to_dest
    ):
        code += f"_llk_math_pack_sync_init_<{dest_sync}>();\n"
    if config.uses_unpack_to_dest_sync and config.perf_run_type != PerfRunType.L1_TO_L1:
        code += "set_up_zero_dest_dvalid_handshake_for_math();\n"
    return code


def math_wait_for_dest(config: "GlobalConfig", operation: "L1Operation") -> str:
    if config.uses_unpack_to_dest_sync:
        code = ""
        if config.uses_unpack_to_dest_pack_sync:
            code += "_llk_math_wait_for_dest_available_();\n"
        code += (
            "_llk_tile_regs_borrow_<DstClient::MATH, DstClient::UNPACK>();\n"
            "_llk_tile_regs_return_<DstClient::MATH, DstClient::UNPACK>();\n"
        )
        return code
    if config.skip_sync or config.quasar_use_dvalid:
        return ""
    return "_llk_math_wait_for_dest_available_();\n"


def math_dest_section_done(config: "GlobalConfig", operation: "L1Operation") -> str:
    dest_sync = operation.dest_sync.cpp_enum_value
    dest_acc = config.dest_acc.cpp_enum_value
    if config.quasar_use_dvalid:
        if config.skip_sync:
            return ""
        return f"_llk_math_set_dvalid_<p_cleardvalid::FPU, {dest_sync}>();\n"
    # SFPU_ISOLATE runs no Dest handoff between math and pack, as every skip_sync run type did on main.
    if config.perf_run_type in (PerfRunType.PACK_ISOLATE, PerfRunType.SFPU_ISOLATE) or (
        config.perf_run_type == PerfRunType.UNPACK_ISOLATE
        and not config.uses_unpack_to_dest_sync
    ):
        return ""
    code = f"_llk_math_dest_section_done_<{dest_sync}, {dest_acc}>();\n"
    if config.skip_sync:
        # Stands in for the idle pack's release, so MATH_PACK never fills up.
        code += (
            "ckernel::trisc::t6_semaphore_get(ckernel::trisc::semaphore::MATH_PACK);\n"
        )
    return code


def math_dest_remap_config(required: bool) -> str:
    return ""
