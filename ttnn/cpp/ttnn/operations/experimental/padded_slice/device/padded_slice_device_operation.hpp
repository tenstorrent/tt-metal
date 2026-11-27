// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <functional>
#include <optional>
#include <variant>

#include "ttnn/tensor/tensor.hpp"
#include "ttnn/types.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include "padded_slice_device_operation_types.hpp"
#include "padded_slice_rm_program_factory.hpp"
#include "padded_slice_tile_program_factory.hpp"

namespace ttnn::experimental::prim {

struct PaddedSliceDeviceOperation {
    using operation_attributes_t = PaddedSliceParams;
    using tensor_args_t = PaddedSliceInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<PaddedSliceRMProgramFactory, PaddedSliceTileProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t&);
};

// Returns true when a call's program serves every start and input size. That
// needs runtime_shapes, a row-major interleaved input, a sharded output and no
// preallocated output. Its per-core args are then recomputed on every hit, and
// the H and W ends may lie past the input.
bool padded_slice_rm_is_shape_free(const PaddedSliceParams& args, const PaddedSliceInputs& tensor_args);

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

ttnn::experimental::prim::PaddedSliceDeviceOperation::tensor_return_value_t padded_slice(
    const Tensor& input,
    const ttnn::Shape& padded_slice_start,
    const ttnn::Shape& padded_slice_end,
    const ttnn::Shape& step,
    const MemoryConfig& output_mem_config,
    const std::optional<Tensor>& preallocated_output = std::nullopt,
    const std::optional<float>& pad_value = std::nullopt,
    bool runtime_shapes = false);

}  // namespace ttnn::prim
