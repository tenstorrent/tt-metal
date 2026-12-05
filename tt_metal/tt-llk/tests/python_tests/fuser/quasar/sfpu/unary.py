# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0

import struct
from typing import List, Tuple

from fuser.base_sfpu import Sfpu
from fuser.block_data import BlockData
from fuser.fuser_config import GlobalConfig
from fuser.golden.sfpu.unary import unary_golden
from fuser.indexing import InvocationGranularity
from fuser.l1_operation import L1Operation
from fuser.sfpu_node import SfpuNode
from helpers.llk_params import (
    ApproximationMode,
    MathOperation,
)
from helpers.sfpu_dispatch_constants import (
    DROPOUT_PROBABILITY_MAX,
    DROPOUT_SCALE,
    DROPOUT_SEED,
)

# Ops whose kernel reads APPROX: test_eltwise_unary_sfpu_quasar.py _APPROX_MATHOPS, plus Mish, I1, Polygamma and Rdiv,
# which branch on APPROXIMATION_MODE (Mish directly, the others through the reciprocal), GeluTanh (APPROX picks
# calculate_gelu_tanh_fast) and GeluDerivative (calculate_gelu_derivative_polynomial); the rest run exact.
_APPROX_MATHOPS = (
    MathOperation.Erf,
    MathOperation.Exp,
    MathOperation.Gelu,
    MathOperation.GeluDerivative,
    MathOperation.GeluTanh,
    MathOperation.I1,
    MathOperation.Log,
    MathOperation.LogWithBase,
    MathOperation.Log10,
    MathOperation.Mish,
    MathOperation.Polygamma,
    MathOperation.Rdiv,
    MathOperation.Reciprocal,
    MathOperation.Rsqrt,
    MathOperation.Softsign,
)


class UnarySfpu(Sfpu):
    granularity = InvocationGranularity.TILE
    golden_fn = staticmethod(unary_golden)

    def __init__(
        self,
        operation: MathOperation,
        approx_mode: ApproximationMode = ApproximationMode.No,
        iterations: int = 8,
        fill_const_value=5,
    ):
        if not operation in MathOperation.get_sfpu_unary_operations():
            raise ValueError(
                f"Operation {operation} is not a valid SFPU unary operation."
            )
        self.iterations = iterations
        self.approx_mode = approx_mode
        self.operation = operation
        self.fill_const_value = fill_const_value
        # Dropout operands; the defaults match the dispatcher's kDropout* (p = 0, scale 2.0).
        self.dropout_probability = 0
        self.dropout_scale = DROPOUT_SCALE
        self.dropout_seed = DROPOUT_SEED

    @property
    def dropout_probability_operand(self) -> int:
        """p * INT_MAX, as calculate_dropout takes it."""
        return DROPOUT_PROBABILITY_MAX if self.dropout_probability else 0

    @property
    def dropout_scale_bits(self) -> int:
        """fp32 bit pattern of the scale, as calculate_dropout takes it."""
        return struct.unpack("<I", struct.pack("<f", self.dropout_scale))[0]

    def dropout_operands(self, config: GlobalConfig) -> Tuple[int, int, int]:
        """(probability operand, scale bits, seed) the kernel runs: a perf build runs production's fixed values.

        Production calls dropout_kernel_init(0xDEADBEEF) and dropout_tile(tile, 0, 0x40000000). The case's own
        values are for the functional runs, whose golden they set.
        """
        if config.profiler_enabled:
            return (
                0,
                struct.unpack("<I", struct.pack("<f", DROPOUT_SCALE))[0],
                DROPOUT_SEED,
            )
        return (
            self.dropout_probability_operand,
            self.dropout_scale_bits,
            self.dropout_seed,
        )

    @property
    def kernel_approx_mode(self) -> str:
        if self.operation in _APPROX_MATHOPS:
            return self.approx_mode.cpp_enum_value
        return ApproximationMode.No.cpp_enum_value

    def get_headers(self) -> List[str]:
        return [
            "llk_math_common.h",
            "llk_math_eltwise_unary_sfpu.h",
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
        op = f"SfpuType::{self.operation.cpp_enum_value}"
        en_32bit_dest = config.dest_acc.cpp_enum_value
        approx_mode = self.kernel_approx_mode
        if self.operation == MathOperation.Dropout:
            seed = self.dropout_operands(config)[2]
            op_init = f"test_utils::init_dropout_quasar<{approx_mode}>({seed:#x} /* seed */);\n"
        else:
            op_init = f"test_utils::init_unary_sfpu_operation_quasar<{op}, {en_32bit_dest}, {approx_mode}>();\n"
        # Some op inits are the whole Compute API init, which runs _llk_math_eltwise_sfpu_init_ itself.
        return (
            f"// Operation {stage}: Unary {self.operation.cpp_enum_value} SFPU\n"
            f"if constexpr (!test_utils::unary_sfpu_init_runs_sfpu_init({op}))\n"
            f"{{\n_llk_math_eltwise_sfpu_init_();\n}}\n" + op_init
        )

    def calculate(
        self,
        operation: L1Operation,
        config: GlobalConfig,
        compute_unit: SfpuNode,
        block: BlockData,
    ) -> str:
        op = f"SfpuType::{self.operation.cpp_enum_value}"
        dest_sync = operation.dest_sync.cpp_enum_value
        en_32bit_dest = config.dest_acc.cpp_enum_value
        sfpu_format = config.sentinel._sfpu_format.cpp_enum_value
        approx_mode = self.kernel_approx_mode
        dst_tile_shape = operation.tile_shape.dst_tile_shape
        vector_mode = self._vector_mode(operation)
        quasar_iterations = self.iterations // operation.tile_shape.total_num_faces()
        if self.operation == MathOperation.Dropout:
            probability, scale, _ = self.dropout_operands(config)
            return (
                f"test_utils::call_dropout_quasar<"
                f"{dest_sync}, {en_32bit_dest}, {approx_mode}, {quasar_iterations}, {dst_tile_shape}, {vector_mode}"
                f">({block.tile_id_dest}, {probability:#x} /* probability */, "
                f"{scale:#x} /* scale */);\n"
            )
        return (
            f"test_utils::call_unary_sfpu_operation_quasar<"
            f"{op}, {dest_sync}, {en_32bit_dest}, {approx_mode}, {quasar_iterations}"
            f", DataFormat::Float32, DataFormat::Float16_b, {dst_tile_shape}, {vector_mode}"
            f">({block.tile_id_dest}, {sfpu_format}, true, {self.fill_const_value});\n"
        )

    def __str__(self) -> str:
        return f"UnarySfpu({self.operation})"
