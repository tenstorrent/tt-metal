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
        num_faces = compute_unit.src_a.tile_shape.total_num_faces()
        return (
            f"_perf_unpack_loop_set_valid<{self.scaler_valid}>(1);\n"
            f"_perf_unpack_loop_set_valid<{self.data_valid}>({num_faces});\n"
        )

    def perf_clear_valid(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: FpuNode,
        block: BlockData,
    ) -> str:
        num_faces = compute_unit.src_a.tile_shape.total_num_faces()
        return (
            f"_perf_math_loop_clear_valid<{self.data_valid}>({num_faces});\n"
            f"_perf_math_loop_clear_valid<{self.scaler_valid}>(1);\n"
        )

    def perf_prime(self, operation, config, compute_unit) -> str:
        # GMPOOL needs a SrcB of ones (0 or 1.0 only); MATH_ISOLATE would leave in SrcB whatever
        # the run unpacked last. Unpack the scaler for real into both SrcB banks.
        if self.reduce_pool != ReducePool.Max:
            return ""
        block = BlockData(1, 1, tile_id_src_a=0, tile_id_src_b=0)
        unpack = self.unpack(operation, config, compute_unit, block)
        return (
            compute_unit.configure_unpack(config, None)
            + self.init(operation, config, compute_unit, block)
            + unpack
            + unpack
        )

    def perf_prime_consume(self, operation, config, compute_unit) -> str:
        if self.reduce_pool != ReducePool.Max:
            return ""
        return 2 * self.perf_clear_valid(operation, config, compute_unit, None)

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
