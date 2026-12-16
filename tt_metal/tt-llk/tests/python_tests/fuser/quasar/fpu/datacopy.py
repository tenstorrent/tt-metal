# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from typing import List

from fuser.base_fpu import Fpu
from fuser.block_data import BlockData
from fuser.fpu_node import FpuNode
from fuser.fuser_config import GlobalConfig
from fuser.golden.fpu.datacopy import datacopy_golden
from fuser.indexing import InvocationGranularity
from fuser.l1_operation import L1Operation
from fuser.quasar.fpu.common import configure_alu_cfg


class DatacopyFpu(Fpu):
    granularity = InvocationGranularity.ROW
    golden_fn = staticmethod(datacopy_golden)

    per_block_init = True

    def get_headers(self) -> List[str]:
        return [
            "llk_math_common.h",
            "llk_math_eltwise_unary_datacopy.h",
        ]

    def init(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        # Metal's datacopy init programs the ALU before the unpack-to-dest guard.
        alu_cfg = configure_alu_cfg(
            config, compute_unit, cfg_type="AluCfgType::DEFAULT"
        )
        if compute_unit.unpack_to_dest.value:
            return alu_cfg

        stage = operation.stage_id
        data_copy_type = compute_unit.data_copy_type.cpp_enum_value
        tensor_shape = operation.tile_shape.cpp_value
        en_32bit_dest = config.dest_acc.cpp_enum_value
        num_tiles = (
            block.block_cols
        )  # ROW granularity: one execute copies the whole block row

        return alu_cfg + (
            f"// Operation {stage}: Datacopy FPU\n"
            f"_llk_math_eltwise_unary_datacopy_init_<{data_copy_type}, {en_32bit_dest}>"
            f"({tensor_shape}, {num_tiles});\n"
        )

    def calculate(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        if compute_unit.unpack_to_dest.value:
            return ""

        return f"_llk_math_eltwise_unary_datacopy_({block.tile_id_dest});\n"
