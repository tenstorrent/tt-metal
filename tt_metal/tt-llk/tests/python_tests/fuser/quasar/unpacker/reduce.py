# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from typing import List

from fuser.base_unpacker import Unpacker
from fuser.block_data import BlockData
from fuser.fpu_node import FpuNode
from fuser.fuser_config import GlobalConfig
from fuser.golden.unpack.unpack import unpack_golden
from fuser.indexing import InvocationGranularity
from fuser.l1_operation import L1Operation
from fuser.operand import BfdId
from helpers.llk_params import ReduceDimension, ReducePool


class ReduceUnpacker(Unpacker):
    granularity = InvocationGranularity.TILE
    golden_fn = staticmethod(unpack_golden)

    def __init__(self, reduce_dim, reduce_pool):
        self.reduce_dim = reduce_dim
        self.reduce_pool = reduce_pool
        self.reverse_operands = (
            reduce_dim == ReduceDimension.Row and reduce_pool != ReducePool.Max
        )
        self.data_valid = "false, true" if self.reverse_operands else "true, false"
        self.scaler_valid = "true, false" if self.reverse_operands else "false, true"
        self.row_max = (
            reduce_dim == ReduceDimension.Row and reduce_pool == ReducePool.Max
        )

    def data_valids(self, compute_unit: FpuNode) -> str:
        num_faces = compute_unit.src_a.tile_shape.total_num_faces()
        if not self.row_max:
            return str(num_faces)
        # The LLK decides it, so the stand-in cannot drift from it
        shape = compute_unit.src_a.tile_shape.cpp_value
        return f"(ckernel::trisc::reduce_row_max_tile_bank({shape}) ? 1 : {num_faces})"

    def get_headers(self) -> List[str]:
        return [
            "llk_unpack_common.h",
            "llk_unpack_reduce.h",
        ]

    def perf_set_valid(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        return (
            f"_perf_unpack_loop_set_valid<{self.scaler_valid}>(1);\n"
            f"_perf_unpack_loop_set_valid<{self.data_valid}>({self.data_valids(compute_unit)});\n"
        )

    def perf_clear_valid(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        return (
            f"_perf_math_loop_clear_valid<{self.data_valid}>({self.data_valids(compute_unit)});\n"
            f"_perf_math_loop_clear_valid<{self.scaler_valid}>(1);\n"
        )

    def init(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        bfd_program = compute_unit.src_a.program_bfd(
            BfdId.UNP0, result_name="bfd_a"
        ) + compute_unit.src_b.program_bfd(BfdId.UNP1, result_name="bfd_b")
        reduce_dim = self.reduce_dim.cpp_enum_value
        reduce_pool = self.reduce_pool.cpp_enum_value

        return (
            "{\n"
            + bfd_program
            + f"_llk_unpack_reduce_init_<{reduce_pool}, {reduce_dim}>"
            "(bfd_a, bfd_b, "
            f"{compute_unit.src_a.tile_shape.cpp_value}, "
            "1);\n}\n"
        )

    def unpack(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        reduce_dim = self.reduce_dim.cpp_enum_value
        reduce_pool = self.reduce_pool.cpp_enum_value
        return (
            f"_llk_unpack_reduce_<{reduce_pool}, {reduce_dim}>({block.tile_id_src_a}, {block.tile_id_src_b}, "
            f"{compute_unit.src_a.tile_shape.cpp_value});\n"
        )
