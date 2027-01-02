// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <vector>

#include "ttnn/tensor/tensor.hpp"
#include <tt-metalium/experimental/mesh_program_descriptor.hpp>
#include <tt-metalium/experimental/program_performance_descriptor.hpp>

namespace ttnn::operations::generic {

// The programs generic_op runs, and the work they declare for the op profiler.
struct operation_attributes_t {
    // The caller's MeshProgramDescriptor's programs; like tensor_args_t's tensors, they outlive the call.
    const tt::tt_metal::experimental::MeshProgramDescriptor::MeshPrograms& mesh_programs;
    // The declared work of each program, in the order of mesh_programs; empty when no program declares any.
    std::vector<std::optional<tt::tt_metal::experimental::ProgramPerformanceDescriptor>> performance;

    // ProgramDescriptor too large for reflection inline storage.
    // The declared_* attributes report the largest value any device's program declares (std::nullopt if none does).
    static constexpr auto attribute_names = std::forward_as_tuple(
        "num_mesh_programs",
        "declared_dram_bytes_read",
        "declared_dram_bytes_written",
        "declared_flops",
        "declared_math_fidelity");
    std::tuple<
        std::size_t,
        std::optional<std::uint64_t>,
        std::optional<std::uint64_t>,
        std::optional<std::uint64_t>,
        std::optional<tt::tt_metal::MathFidelity>>
    attribute_values() const;
};

using tensor_return_value_t = Tensor;
using spec_return_value_t = tt::tt_metal::TensorSpec;

// NOTE: output tensor is the last element in the vector io_tensors
struct tensor_args_t {
    const std::vector<Tensor>& io_tensors;
    const Tensor& output_tensor;
};

}  // namespace ttnn::operations::generic
