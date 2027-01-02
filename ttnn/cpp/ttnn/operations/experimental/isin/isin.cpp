// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "isin.hpp"

#include "isin_common.hpp"
#include "device/isin_device_operation.hpp"

#include "tt-metalium/vocabulary/shape.hpp"
#include "ttnn/operations/core/core.hpp"
#include "ttnn/operations/creation/creation.hpp"
#include "ttnn/operations/data_movement/copy/copy.hpp"

#include <enchantum/enchantum.hpp>

namespace ttnn::experimental {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {
struct IsInPreprocessingResult {
    Tensor preprocessed_elements_tensor;
    Tensor preprocessed_test_elements_tensor;
    Shape original_elements_shape{};
    Layout original_elements_layout{};
    uint32_t elements_size{};
    uint32_t test_elements_size{};
    uint32_t single_fetch_elements_number{};
};

void validate_inputs(const Tensor& elements, const Tensor& test_elements) {
    TT_FATAL(elements.storage_type() == StorageType::DEVICE, "Elements tensor is not on a device");
    TT_FATAL(elements.is_allocated(), "Elements tensor's buffer is null");
    TT_FATAL(test_elements.storage_type() == StorageType::DEVICE, "Test elements tensor is not on a device");
    TT_FATAL(test_elements.is_allocated(), "Test elements tensor's buffer is null");

    // Ensure both input tensors have the same data type for element comparison
    TT_FATAL(
        elements.dtype() == test_elements.dtype(),
        "elements.dtype: {}, test_elements.dtype: {}, they must be equal",
        enchantum::to_string(elements.dtype()),
        enchantum::to_string(test_elements.dtype()));

    const auto dtype = elements.dtype();
    TT_FATAL(
        dtype == DataType::BFLOAT16 || dtype == DataType::FLOAT32 || dtype == DataType::INT32 ||
            dtype == DataType::UINT32 || dtype == DataType::UINT16 || dtype == DataType::UINT8,
        "elements.dtype: {} is not supported, supported dtypes are BFLOAT16, FLOAT32, INT32, UINT32, UINT16 and UINT8",
        enchantum::to_string(dtype));
}

// Untilizing or flattening an L1 input would make it one page as large as the whole input, held in every bank.
bool needs_dram_copy(const Tensor& tensor) {
    if (tensor.is_sharded()) {
        return true;
    }
    return tensor.memory_config().buffer_type() == BufferType::L1 &&
           (tensor.layout() != ttnn::experimental::prim::OUTPUT_TENSOR_LAYOUT ||
            tensor.logical_shape().rank() > ttnn::experimental::prim::OUTPUT_TENSOR_RANK);
}

Tensor to_dram_if_needed(const Tensor& tensor) {
    return needs_dram_copy(tensor) ? ttnn::to_memory_config(tensor, ttnn::DRAM_MEMORY_CONFIG) : tensor;
}

// The device operation writes one flat row-major row, so it can write such an out directly.
bool writes_out_directly(const Tensor& out, uint64_t elements_size) {
    return out.logical_shape().rank() == ttnn::experimental::prim::OUTPUT_TENSOR_RANK &&
           out.logical_volume() == elements_size && out.layout() == ttnn::experimental::prim::OUTPUT_TENSOR_LAYOUT &&
           !out.is_sharded();
}

void validate_out(const Tensor& out, const Tensor& elements) {
    TT_FATAL(
        out.dtype() == ttnn::experimental::prim::OUTPUT_TENSOR_DATA_TYPE,
        "Preallocated output should be of uint32 dtype");
    TT_FATAL(
        out.logical_shape() == elements.logical_shape() || writes_out_directly(out, elements.logical_volume()),
        "Preallocated output must have the shape of elements ({}) or be a 1-D row-major interleaved tensor of {} "
        "values, got shape {}",
        elements.logical_shape(),
        elements.logical_volume(),
        out.logical_shape());
}

uint32_t calculate_max_fetch_size(const Tensor& elements, const Tensor& test_elements) {
    // Get available L1 memory per core
    const auto l1_size_per_core = elements.device()->l1_size_per_core();
    // Apply 80% margin for safety to avoid memory overflow
    const auto confidence_margin = 0.8f;
    // Calculate size of individual elements in bytes
    const auto elements_datum_size = elements.element_size();
    const auto test_elements_datum_size = test_elements.element_size();
    // L1 budget counts the output mask, not the input width.
    const auto output_datum_size = ttnn::experimental::prim::OUTPUT_TENSOR_DATUM_SIZE;

    // Calculate max elements that fit in L1 considering all three buffers (elements, test_elements, output)
    // Round down to nearest multiple of 64 for alignment
    return (static_cast<uint32_t>(
               l1_size_per_core * confidence_margin /
               (elements_datum_size + test_elements_datum_size + output_datum_size))) &
           static_cast<uint32_t>(~(63U));
}

IsInPreprocessingResult preprocess_isin_inputs(const Tensor& elements, const Tensor& test_elements) {
    IsInPreprocessingResult is_in_preprocessing_result;
    // Initialize with input tensors, sharded and L1 inputs that need reshaping moved to DRAM interleaved
    is_in_preprocessing_result.preprocessed_elements_tensor = to_dram_if_needed(elements);
    is_in_preprocessing_result.preprocessed_test_elements_tensor = to_dram_if_needed(test_elements);
    // Store original shape and layout for restoration in postprocessing
    is_in_preprocessing_result.original_elements_shape =
        is_in_preprocessing_result.preprocessed_elements_tensor.logical_shape();
    is_in_preprocessing_result.original_elements_layout =
        is_in_preprocessing_result.preprocessed_elements_tensor.layout();
    // Calculate total number of elements in each tensor
    is_in_preprocessing_result.elements_size = is_in_preprocessing_result.preprocessed_elements_tensor.logical_volume();
    is_in_preprocessing_result.test_elements_size =
        is_in_preprocessing_result.preprocessed_test_elements_tensor.logical_volume();
    // Determine optimal batch size based on L1 memory constraints
    is_in_preprocessing_result.single_fetch_elements_number = calculate_max_fetch_size(
        is_in_preprocessing_result.preprocessed_elements_tensor,
        is_in_preprocessing_result.preprocessed_test_elements_tensor);

    // Convert elements tensor to row-major layout if needed for efficient processing
    if (is_in_preprocessing_result.preprocessed_elements_tensor.layout() !=
        ttnn::experimental::prim::OUTPUT_TENSOR_LAYOUT) {
        is_in_preprocessing_result.preprocessed_elements_tensor = ttnn::to_layout(
            is_in_preprocessing_result.preprocessed_elements_tensor, ttnn::experimental::prim::OUTPUT_TENSOR_LAYOUT);
    }
    // Convert test_elements tensor to row-major layout if needed
    if (is_in_preprocessing_result.preprocessed_test_elements_tensor.layout() != Layout::ROW_MAJOR) {
        is_in_preprocessing_result.preprocessed_test_elements_tensor =
            ttnn::to_layout(is_in_preprocessing_result.preprocessed_test_elements_tensor, Layout::ROW_MAJOR);
    }

    // Flatten elements tensor to 1D if it has multiple dimensions
    if (elements.logical_shape().rank() > ttnn::experimental::prim::OUTPUT_TENSOR_RANK) {
        is_in_preprocessing_result.preprocessed_elements_tensor = ttnn::reshape(
            is_in_preprocessing_result.preprocessed_elements_tensor, Shape{is_in_preprocessing_result.elements_size});
    }
    // Flatten test_elements tensor to 1D if needed
    if (test_elements.logical_shape().rank() > ttnn::experimental::prim::OUTPUT_TENSOR_RANK) {
        is_in_preprocessing_result.preprocessed_test_elements_tensor = ttnn::reshape(
            is_in_preprocessing_result.preprocessed_test_elements_tensor,
            Shape{is_in_preprocessing_result.test_elements_size});
    }

    return is_in_preprocessing_result;
}

Tensor process_isin_output(
    Tensor& output_tensor, const IsInPreprocessingResult& is_in_preprocessing_result, Layout output_layout) {
    // Restore original shape if it was flattened during preprocessing
    if (is_in_preprocessing_result.original_elements_shape.rank() != ttnn::experimental::prim::OUTPUT_TENSOR_RANK) {
        output_tensor = ttnn::reshape(output_tensor, is_in_preprocessing_result.original_elements_shape);
    }
    if (output_layout != ttnn::experimental::prim::OUTPUT_TENSOR_LAYOUT) {
        output_tensor = ttnn::to_layout(output_tensor, output_layout);
    }

    return output_tensor;
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace

Tensor isin(
    const Tensor& elements,
    const Tensor& test_elements,
    bool assume_unique,
    bool invert,
    const std::optional<Tensor>& opt_out,
    const std::optional<MemoryConfig>& memory_config) {
    using namespace CMAKE_UNIQUE_NAMESPACE;

    // Validate the input tensors
    validate_inputs(elements, test_elements);

    // An empty elements tensor gives an empty mask, as in torch.isin
    if (elements.logical_volume() == 0) {
        if (!opt_out.has_value()) {
            return ttnn::empty_like(
                elements, ttnn::experimental::prim::OUTPUT_TENSOR_DATA_TYPE, std::nullopt, std::nullopt, memory_config);
        }
        TT_FATAL(
            opt_out->dtype() == ttnn::experimental::prim::OUTPUT_TENSOR_DATA_TYPE,
            "Preallocated output should be of uint32 dtype");
        TT_FATAL(
            opt_out->logical_volume() == 0,
            "Preallocated output should be empty when elements is empty, got shape {}",
            opt_out->logical_shape());
        return *opt_out;
    }

    if (opt_out.has_value()) {
        validate_out(*opt_out, elements);
    }
    const bool out_written_directly = opt_out.has_value() && writes_out_directly(*opt_out, elements.logical_volume());

    // Prepare tensors: convert to row-major layout, flatten to 1D, and calculate batch size
    const auto is_in_preprocessing_result = preprocess_isin_inputs(elements, test_elements);

    // Execute the device operation to check which elements are in test_elements
    Tensor output_tensor = ttnn::experimental::prim::isin(
        is_in_preprocessing_result.preprocessed_elements_tensor,
        is_in_preprocessing_result.preprocessed_test_elements_tensor,
        is_in_preprocessing_result.single_fetch_elements_number,
        assume_unique,
        invert,
        out_written_directly ? opt_out : std::optional<Tensor>{});

    if (out_written_directly) {
        return process_isin_output(
            output_tensor, is_in_preprocessing_result, is_in_preprocessing_result.original_elements_layout);
    }

    // Any other out gets the mask in its own layout and memory configuration
    if (opt_out.has_value()) {
        output_tensor = process_isin_output(output_tensor, is_in_preprocessing_result, opt_out->layout());
        if (output_tensor.memory_config() != opt_out->memory_config()) {
            output_tensor = ttnn::to_memory_config(output_tensor, opt_out->memory_config());
        }
        ttnn::copy(output_tensor, *opt_out);
        return *opt_out;
    }

    output_tensor = process_isin_output(
        output_tensor, is_in_preprocessing_result, is_in_preprocessing_result.original_elements_layout);
    const MemoryConfig output_memory_config = memory_config.value_or(elements.memory_config());
    if (output_tensor.memory_config() != output_memory_config) {
        output_tensor = ttnn::to_memory_config(output_tensor, output_memory_config);
    }
    return output_tensor;
}

}  // namespace ttnn::experimental
