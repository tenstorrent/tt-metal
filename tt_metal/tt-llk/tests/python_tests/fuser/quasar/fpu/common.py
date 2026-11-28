# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from typing import TYPE_CHECKING

from helpers.format_config import DataFormat
from helpers.llk_params import PerfRunType

if TYPE_CHECKING:
    from fuser.fpu_node import FpuNode
    from fuser.fuser_config import GlobalConfig
    from fuser.l1_operation import L1Operation


def fidelity_source_formats(
    config: "GlobalConfig", operation: "L1Operation", compute_unit: "FpuNode"
) -> tuple[str, str]:
    output_format = operation._get_pack_nodes()[0].output.data_format
    _, src_a, _, src_b, _, _ = config.sentinel._infer_node_formats(
        config, compute_unit, output_format, operation
    )
    src_a, src_b = compute_unit.unpacker.physical_order(src_a, src_b)
    return src_a.cpp_enum_value, src_b.cpp_enum_value


def hw_configure_math(dest_acc: str, math_fmt: DataFormat) -> str:
    return (
        f"_llk_math_srcAB_hw_configure_<{dest_acc}>(\n"
        f"    {math_fmt.cpp_enum_value}, {math_fmt.cpp_enum_value}\n"
        f");\n"
    )


def configure_math(
    dest_acc: str,
    old_math: DataFormat,
    new_math: DataFormat,
) -> str:
    # Quasar matches tt-metal: each FPU op init programs the ALU itself via configure_alu_cfg,
    # so the sentinel only tracks the format here and emits nothing.
    return ""


def configure_alu_cfg(config: "GlobalConfig", cfg_type: str) -> str:
    """Emit the ALU format config an FPU op init owns, as every metal llk_api op init does."""
    math_fmt = config.sentinel._math_format.cpp_enum_value
    dest_acc = config.dest_acc.cpp_enum_value
    return (
        f"_configure_alu_cfg_<{cfg_type}, {dest_acc}>(\n"
        f"    {math_fmt}, {math_fmt}\n"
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
    # The member tests init the math-pack sync for the runs that use it: not PACK_ISOLATE, and UNPACK_ISOLATE only
    # when its stand-in lender runs the section done (unpack to Dest).
    if config.perf_run_type != PerfRunType.PACK_ISOLATE and (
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
    if config.perf_run_type == PerfRunType.PACK_ISOLATE or (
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
