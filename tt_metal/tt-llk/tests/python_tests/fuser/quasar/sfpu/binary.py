# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

from typing import List

from fuser.base_sfpu import Sfpu
from fuser.block_data import BlockData
from fuser.fuser_config import GlobalConfig
from fuser.golden.sfpu.binary import binary_golden
from fuser.indexing import InvocationGranularity
from fuser.l1_operation import L1Operation
from fuser.sfpu_node import SfpuNode
from helpers.llk_params import (
    ApproximationMode,
    DstRoundingMode,
    MathOperation,
)

# The only binary op whose production kernel reads APPROX (perf_eltwise_binary_sfpu_quasar.py _perf_approx_modes).
_APPROX_MATHOPS = (MathOperation.SfpuAtan2,)

# gcd_tile and lcm_tile leave SIGN_MAGNITUDE_FORMAT false (perf_eltwise_binary_sfpu_quasar.py _perf_int_sign_magnitude).
# Functional runs keep the case's flag: the fuser stages its Int32 operands as SMAG32.
_PERF_NO_SIGN_MAGNITUDE = (MathOperation.SfpuGcd, MathOperation.SfpuLcm)


class BinarySfpu(Sfpu):
    granularity = InvocationGranularity.TILE
    input_count = 2
    golden_fn = staticmethod(binary_golden)

    def __init__(
        self,
        operation: MathOperation,
        approx_mode: ApproximationMode = ApproximationMode.No,
        iterations: int = 8,
        dst_rounding_mode: DstRoundingMode = DstRoundingMode.Default,
        sign_magnitude: bool = False,
    ):
        if not operation in MathOperation.get_sfpu_binary_operations():
            raise ValueError(
                f"Operation {operation} is not a valid SFPU binary operation."
            )
        self.operation = operation
        self.approx_mode = approx_mode
        self.iterations = iterations
        self.dst_rounding_mode = dst_rounding_mode
        self.sign_magnitude = sign_magnitude

    @property
    def kernel_approx_mode(self) -> str:
        if self.operation in _APPROX_MATHOPS:
            return self.approx_mode.cpp_enum_value
        return ApproximationMode.No.cpp_enum_value

    def kernel_sign_magnitude(self, config: GlobalConfig) -> str:
        if (
            config.perf_run_type is not None
            and self.operation in _PERF_NO_SIGN_MAGNITUDE
        ):
            return "false"
        return str(self.sign_magnitude).lower()

    def get_headers(self) -> List[str]:
        return [
            "llk_math_common.h",
            "llk_math_eltwise_binary_sfpu.h",
            "sfpu_operations_quasar.h",
        ]

    def init(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: SfpuNode,
        block: BlockData,
    ) -> str:
        stage = operation.stage_id
        op = f"ckernel::BinaryOp::{self.operation.cpp_enum_value}"
        en_32bit_dest = config.dest_acc.cpp_enum_value
        approx_mode = self.kernel_approx_mode
        sign_magnitude = self.kernel_sign_magnitude(config)

        return (
            f"    // Operation {stage}: Binary {self.operation.cpp_enum_value} SFPU\n"
            f"    _llk_math_eltwise_sfpu_init_();\n"
            f"    test_utils::init_binary_sfpu_operation_quasar<"
            f"{op}, {en_32bit_dest}, {sign_magnitude}, {approx_mode}>();\n"
        )

    def calculate(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: SfpuNode,
        block: BlockData,
    ) -> str:
        op = f"ckernel::BinaryOp::{self.operation.cpp_enum_value}"
        dest_sync = operation.dest_sync.cpp_enum_value
        en_32bit_dest = config.dest_acc.cpp_enum_value
        approx_mode = self.kernel_approx_mode
        quasar_iterations = self.iterations // 4
        sign_magnitude = self.kernel_sign_magnitude(config)
        src1 = block.dest_src0
        src2 = block.dest_src1
        dst = block.tile_id_dest
        data_format = config.sentinel._sfpu_format.cpp_enum_value
        dst_rounding_mode = self.dst_rounding_mode.cpp_enum_value
        dst_tile_shape = operation.tile_shape.dst_tile_shape
        vector_mode = self._vector_mode(operation)

        return (
            f"test_utils::call_binary_sfpu_operation_quasar<"
            f"{op}, {dest_sync}, {en_32bit_dest}, {dst_rounding_mode}, "
            f"{quasar_iterations}, {sign_magnitude}, {approx_mode}, ckernel::BroadcastType::NONE, {dst_tile_shape}, {vector_mode}"
            f">({src1} /* src0_tile */, {src2} /* src1_tile */, {dst} /* dst_tile */, {data_format});\n"
        )

    def __str__(self) -> str:
        return f"BinarySfpu({self.operation})"
