# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from typing import List

from fuser.base_unpacker import Unpacker
from fuser.block_data import BlockData
from fuser.fpu_node import FpuNode
from fuser.fuser_config import GlobalConfig
from fuser.golden.unpack.unpack_a import unpack_a_golden
from fuser.indexing import InvocationGranularity
from fuser.l1_operation import L1Operation
from helpers.format_config import DataFormat
from helpers.llk_params import BroadcastType, UnpackToDest

_DEST_32BIT = (DataFormat.Float32, DataFormat.Int32)


class UnpackerA(Unpacker):
    granularity = InvocationGranularity.TILE
    golden_fn = staticmethod(unpack_a_golden)

    def get_headers(self) -> List[str]:
        return [
            "llk_unpack_A.h",
            "llk_unpack_common.h",
            "llk_unpack_tilize.h",
        ]

    def perf_set_valid(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        if not self._unpacks_to_dest(config, operation, compute_unit):
            return self._perf_set_source_valid(compute_unit)
        # A 32-bit unpack to Dest posts no source dvalids; math takes the tile back through the mailbox and
        # UNPACK_TO_DEST (as unpack_A_bcast_test.cpp does). Mocked source dvalids would stall both threads.
        # _llk_unpack_A_ also hands math one SrcB bank per such broadcast tile; the datacopy waits for it.
        srcb_bank = (
            "TTI_UNPACR_NOP(p_srcs::SrcB, 0, 0, p_unpacr_nop::SET_DVALID, 0, p_unpacr_nop::WAIT_LIKE_UNPACR, 0, 0, p_unpacr_nop::UNP_ZEROSRC);\n"
            if compute_unit.broadcast_type != BroadcastType.None_
            else ""
        )
        return (
            "(void)mailbox_read(ThreadId::MathThreadId);\n"
            "wait_for_dest_available();\n"
            "t6_semaphore_post<p_stall::UNPACK0>(semaphore::UNPACK_TO_DEST);\n"
            f"{srcb_bank}"
        )

    @staticmethod
    def _unpacks_to_dest(
        config: GlobalConfig, operation: L1Operation, compute_unit: FpuNode
    ) -> bool:
        # Decided from the node's own formats: the sentinel formats are not reconfigured in the isolate runs
        # that skip unpack/math configuration. Mirrors should_unpack_to_dest in cunpack_common.h.
        output_format = operation._get_pack_nodes()[0].output.data_format
        src, dst, *_ = config.sentinel._infer_node_formats(
            config, compute_unit, output_format, operation
        )
        return (
            compute_unit.unpack_to_dest == UnpackToDest.Yes
            and src in _DEST_32BIT
            and dst in _DEST_32BIT
        )

    @staticmethod
    def _perf_set_source_valid(compute_unit: FpuNode) -> str:
        if compute_unit.broadcast_type == BroadcastType.Scalar:
            return "_perf_unpack_loop_set_valid<false, true>(1);\n"
        elif compute_unit.broadcast_type == BroadcastType.Column:
            return (
                "_perf_unpack_loop_set_valid<false, true>(2);\n"
                "_perf_unpack_loop_set_valid<true, false>(1);\n"
            )
        elif compute_unit.broadcast_type == BroadcastType.Row:
            return "_perf_unpack_loop_set_valid<false, true>(4);\n"
        else:
            num_faces = compute_unit.src_a.tile_shape.total_num_faces()
            return f"_perf_unpack_loop_set_valid<true, true>({num_faces});\n"

    def perf_clear_valid(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        if not self._unpacks_to_dest(config, operation, compute_unit):
            return self._perf_clear_source_valid(compute_unit)
        # No source dvalid is posted for a 32-bit unpack to Dest; do the datacopy's per-tile Dest handshake instead.
        srcb_bank = (
            "_perf_math_loop_clear_valid<false, true>(1);\n"
            if compute_unit.broadcast_type != BroadcastType.None_
            else ""
        )
        # The Blackhole datacopy also clears the Dest zero flags of each face after the handshake.
        num_faces = compute_unit.src_a.tile_shape.total_num_faces()
        zero_flags = "".join(
            f"TT_ZEROACC(p_zeroacc::CLR_16, 1, 1, ADDR_MOD_3, ckernel::math::get_dest_index_in_faces({block.tile_id_dest} & 3, {face}));\n"
            for face in range(num_faces)
        )
        return (
            "ckernel::math::math_unpack_to_dest_math_ready();\n"
            f"ckernel::math::set_dst_write_addr<ckernel::DstTileShape::Tile32x32, ckernel::UnpackDestination::DestReg>({block.tile_id_dest});\n"
            "ckernel::math::math_unpack_to_dest_tile_ready();\n"
            f"{zero_flags}"
            f"{srcb_bank}"
        )

    @staticmethod
    def _perf_clear_source_valid(compute_unit: FpuNode) -> str:
        if compute_unit.broadcast_type == BroadcastType.Scalar:
            return "_perf_math_loop_clear_valid<false, true>(1);\n"
        elif compute_unit.broadcast_type == BroadcastType.Column:
            return (
                "_perf_math_loop_clear_valid<false, true>(2);\n"
                "_perf_math_loop_clear_valid<true, false>(1);\n"
            )
        elif compute_unit.broadcast_type == BroadcastType.Row:
            return "_perf_math_loop_clear_valid<false, true>(4);\n"
        else:
            num_faces = compute_unit.src_a.tile_shape.total_num_faces()
            return f"_perf_math_loop_clear_valid<true, true>({num_faces});\n"

    def init(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        unpack_to_dest = compute_unit.unpack_to_dest.cpp_enum_value
        broadcast_type = compute_unit.broadcast_type.cpp_enum_value
        reuse_dest = compute_unit.reuse_dest.cpp_enum_value
        tensor_shape = compute_unit.src_a.tile_shape.cpp_value
        transpose_faces = compute_unit.transpose_faces.cpp_enum_value
        transpose_within_face = compute_unit.transpose_within_face.cpp_enum_value
        acc_to_dest = compute_unit.acc_to_dest.cpp_enum_value

        return (
            f"    _llk_unpack_A_init_<{broadcast_type}, {acc_to_dest}, {reuse_dest}, {unpack_to_dest}>(\n"
            f"        {transpose_faces}, {transpose_within_face}, {tensor_shape}, {compute_unit.unpack_A_src.cpp_underlying_value}, {compute_unit.unpack_A_dst.cpp_underlying_value}\n"
            f"    );\n"
        )

    def unpack(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        unpack_to_dest = compute_unit.unpack_to_dest.cpp_enum_value
        broadcast_type = compute_unit.broadcast_type.cpp_enum_value
        reuse_dest = compute_unit.reuse_dest.cpp_enum_value
        acc_to_dest = compute_unit.acc_to_dest.cpp_enum_value
        buffer_a = compute_unit.src_a.cpp_name

        return (
            f"_llk_unpack_A_<{broadcast_type}, {acc_to_dest}, {reuse_dest}, {unpack_to_dest}>(\n"
            f"    L1_ADDRESS({buffer_a}[{block.tile_id_src_a}]), {compute_unit.unpack_A_src.cpp_underlying_value}, {compute_unit.unpack_A_dst.cpp_underlying_value}\n"
            f");\n"
        )

    def uninit(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        broadcast_type = compute_unit.broadcast_type.cpp_enum_value
        return f"_llk_unpack_A_uninit_<{broadcast_type}>();\n"
