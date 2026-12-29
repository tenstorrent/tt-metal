// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "fill_pad_device_operation.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/data_movement/common/common.hpp"
#include "ttnn/tensor/tensor_utils.hpp"
#include "fill_pad_program_factory.hpp"

namespace ttnn::prim {

using namespace tt::tt_metal;

FillPadDeviceOperation::program_factory_t FillPadDeviceOperation::select_program_factory(
    const operation_attributes_t& /*attrs*/, const tensor_args_t& tensor_args) {
    const auto& input = tensor_args.input;
    // L1-sharded: each core processes its own shard (no cross-core NOC).
    // DRAM interleaved / DRAM-sharded (rare): fall through to the regular factory.
    if (input.is_sharded() && input.memory_config().is_l1()) {
        return FillPadL1ShardedProgramFactory{};
    }
    return FillPadProgramFactory{};
}

void FillPadDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    TT_FATAL(input_tensor.layout() == TILE_LAYOUT, "FillPad should only be used for tile layout");
    TT_FATAL(detail::data_type_to_size.contains(input_tensor.dtype()), "Unsupported datatype {}", input_tensor.dtype());
    // Quasar cannot run this op on INT32: the compute kernel chooses between the data and the fill value with
    // `where_tile`, and the Quasar LLK for `where_tile` supports floating-point data only.
    const auto* device = input_tensor.device();
    TT_FATAL(
        !(device != nullptr && device->arch() == tt::ARCH::QUASAR && input_tensor.dtype() == DataType::INT32),
        "ttnn.fill_implicit_tile_padding does not support INT32 on Quasar (the Quasar LLK for where_tile supports "
        "floating-point data only; see issue #69015).");
}

tt::tt_metal::TensorSpec FillPadDeviceOperation::compute_output_specs(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    return input_tensor.tensor_spec();
}

Tensor FillPadDeviceOperation::create_output_tensors(
    const operation_attributes_t& /*args*/, const tensor_args_t& tensor_args) {
    const auto& input_tensor = tensor_args.input;
    return input_tensor;
}

ttnn::Tensor fill_pad(
    const Tensor& input,
    ttnn::PadValue fill_value,
    const MemoryConfig& output_memory_config,
    const std::optional<CoreRangeSet>& sub_core_grids) {
    using OperationType = ttnn::prim::FillPadDeviceOperation;
    return ttnn::device_operation::launch<OperationType>(
        OperationType::operation_attributes_t{
            .fill_value = fill_value,
            .output_mem_config = output_memory_config,
            .sub_core_grids = sub_core_grids,
        },
        OperationType::tensor_args_t{.input = input});
}

}  // namespace ttnn::prim
