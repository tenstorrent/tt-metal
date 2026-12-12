# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from fuser.block_data import BlockData
from fuser.fpu_node import FpuNode
from fuser.fuser_config import GlobalConfig
from fuser.golden.unpack.transpose_dest import unpack_transpose_dest_golden
from fuser.l1_operation import L1Operation

from .unpack_a import UnpackerA


class TransposeDestUnpacker(UnpackerA):

    golden_fn = staticmethod(unpack_transpose_dest_golden)

    def perf_set_valid(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        # Transpose-dest has no SrcA/SrcB input of its own (in0 is None): each tile's
        # dummy-valid call in unpack() publishes one SrcA and one SrcB pulse.
        return "_perf_unpack_loop_set_valid<true, true>(1);\n"

    def perf_clear_valid(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        return "_perf_math_loop_clear_valid<true, true>(1);\n"

    def init(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        return ""

    def unpack(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        return "_llk_unpack_set_srcb_dummy_valid_();\n"

    def uninit(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        return ""
