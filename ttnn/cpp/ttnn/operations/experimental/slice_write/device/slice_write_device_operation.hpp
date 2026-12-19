// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <variant>

#include <tt_stl/reflection.hpp>

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "slice_write_device_operation_types.hpp"
#include "slice_write_rm_sharded_input_program_factory.hpp"
#include "slice_write_tiled_sharded_input_program_factory.hpp"
#include "slice_write_tiled_interleaved_program_factory.hpp"
#include "slice_write_rm_interleaved_program_factory.hpp"

namespace ttnn::experimental::prim {

struct SliceWriteDeviceOperation {
    using operation_attributes_t = SliceWriteParams;
    using tensor_args_t = SliceWriteInputs;
    using spec_return_value_t = tt::tt_metal::TensorSpec;
    using tensor_return_value_t = Tensor;
    using program_factory_t = std::variant<
        SliceWriteRMShardedInputProgramFactory,
        SliceWriteTiledShardedInputProgramFactory,
        SliceWriteTiledInterleavedProgramFactory,
        SliceWriteRMInterleavedProgramFactory>;

    static program_factory_t select_program_factory(const operation_attributes_t&, const tensor_args_t&);

    static void validate_on_program_cache_miss(const operation_attributes_t&, const tensor_args_t&);

    static ttsl::hash::hash_t compute_program_hash(const operation_attributes_t&, const tensor_args_t&);

    static spec_return_value_t compute_output_specs(const operation_attributes_t&, const tensor_args_t&);

    static tensor_return_value_t create_output_tensors(
        const operation_attributes_t& operation_attributes, const tensor_args_t&);

    static std::vector<tt::tt_metal::TensorTopology> compute_output_topologies(
        const operation_attributes_t&, const tensor_args_t&);
};

}  // namespace ttnn::experimental::prim

namespace ttnn::prim {

Tensor slice_write(
    const Tensor& input_tensor,
    Tensor& output_tensor,
    const ttnn::Shape& slice_start,
    const ttnn::Shape& slice_end,
    const ttnn::Shape& step);

}  // namespace ttnn::prim
