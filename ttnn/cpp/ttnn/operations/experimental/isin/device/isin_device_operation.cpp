// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "isin_device_operation.hpp"

#include "../isin_common.hpp"

#include <enchantum/enchantum.hpp>
#include <tt-metalium/utils/math.hpp>
#include "ttnn/device_operation.hpp"

#include <algorithm>
#include <cstdint>

namespace ttnn::experimental::prim {

// Thresholds measured on all three paths; see Strategy Selection in docs/IsIn.md.
IsInDeviceOperation::program_factory_t IsInDeviceOperation::select_program_factory(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    const auto& elements = tensor_args.elements_tensor;
    const auto in_l1 = [](const Tensor& tensor) {
        return tensor.memory_config().buffer_type() == tt::tt_metal::BufferType::L1;
    };
    // Tensors in L1 can leave little room; only the multi-core compare's buffers shrink with each core's share.
    if (in_l1(elements) || in_l1(tensor_args.test_elements_tensor) ||
        (tensor_args.optional_out.has_value() && in_l1(*tensor_args.optional_out))) {
        return IsInProgramFactory{};
    }
    const uint64_t elements_size = elements.logical_volume();
    const uint64_t test_elements_size = tensor_args.test_elements_tensor.logical_volume();
    const auto grid = elements.device()->compute_with_storage_grid_size();
    const uint64_t elements_per_core =
        std::min(elements_size, tt::round_up(tt::div_up(elements_size, uint64_t{grid.x} * grid.y), 64));
    const bool is_float32 = elements.dtype() == tt::tt_metal::DataType::FLOAT32;
    if ((test_elements_size == 1 && !is_float32) ||
        elements_per_core * test_elements_size * (is_float32 ? 4 : 1) <= 1024) {
        return IsInProgramFactory{};
    }
    const uint64_t max_sfpu_test_elements = elements.element_size() == 4 ? 256 : 128;
    if (elements_per_core >= std::max<uint64_t>(512, 16 * test_elements_size) &&
        test_elements_size <= max_sfpu_test_elements) {
        return IsInSfpuProgramFactory{};
    }
    return IsInMapProgramFactory{};
}

void IsInDeviceOperation::validate_on_program_cache_miss(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    const auto& elements = tensor_args.elements_tensor;
    const auto& test_elements = tensor_args.test_elements_tensor;

    TT_FATAL(
        elements.dtype() == test_elements.dtype(),
        "Elements and test elements tensors don't share the same dtype (elements: {}, test_elements: {})",
        enchantum::to_string(elements.dtype()),
        enchantum::to_string(test_elements.dtype()));

    TT_FATAL(!elements.is_sharded(), "Elements tensor is sharded");
    TT_FATAL(elements.is_allocated(), "Elements tensor's buffer is null");
    TT_FATAL(elements.storage_type() == StorageType::DEVICE, "Elements tensor is not on a device");

    TT_FATAL(!test_elements.is_sharded(), "Test elements tensor is sharded");
    TT_FATAL(test_elements.is_allocated(), "Test elements tensor's buffer is null");
    TT_FATAL(test_elements.storage_type() == StorageType::DEVICE, "Test elements tensor is not on a device");
}

// this method creates an `uint8` tensor serving as a boolean mask, which is "semi-compliant" to Torch's behavior
// although Torch returns a strict `bool` tensor, the `uint8` available in ttnn usually carries the same meaning
// e.g. check out https://docs.pytorch.org/docs/stable/generated/torch.any.html
IsInDeviceOperation::spec_return_value_t IsInDeviceOperation::compute_output_specs(
    const operation_attributes_t&, const tensor_args_t& tensor_args) {
    return {
        Shape{tensor_args.elements_tensor.logical_volume()},
        {OUTPUT_TENSOR_DATA_TYPE, {OUTPUT_TENSOR_LAYOUT}, tensor_args.elements_tensor.memory_config()},
    };
}

IsInDeviceOperation::tensor_return_value_t IsInDeviceOperation::create_output_tensors(
    const operation_attributes_t& args, const tensor_args_t& tensor_args) {
    if (tensor_args.optional_out) {
        TT_FATAL(
            tensor_args.optional_out->dtype() == OUTPUT_TENSOR_DATA_TYPE,
            "Preallocated output should be of uint32 dtype");
        return *tensor_args.optional_out;
    }
    return create_device_tensor(compute_output_specs(args, tensor_args), tensor_args.elements_tensor.device());
}

Tensor isin(
    const Tensor& elements,
    const Tensor& test_elements,
    uint32_t single_fetch_subchunk_size,
    bool assume_unique,
    bool invert,
    const std::optional<Tensor>& optional_out) {
    auto operation_attributes = IsinParams{
        .assume_unique = assume_unique,
        .invert = invert,
        .single_fetch_subchunk_size = single_fetch_subchunk_size,
    };
    auto tensor_args = IsinInputs{
        .elements_tensor = elements,
        .test_elements_tensor = test_elements,
        .optional_out = optional_out,
    };
    return ttnn::device_operation::launch<IsInDeviceOperation>(operation_attributes, tensor_args);
}

}  // namespace ttnn::experimental::prim
