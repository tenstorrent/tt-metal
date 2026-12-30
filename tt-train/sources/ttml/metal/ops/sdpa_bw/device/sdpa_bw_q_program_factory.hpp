// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <vector>

#include "metal/ttnn_all_includes.hpp"
#include "sdpa_bw_q_device_operation_types.hpp"

namespace ttml::metal::ops::sdpa_bw::device {

struct SDPABackwardQProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const q::operation_attributes_t& operation_attributes,
        const q::tensor_args_t& tensor_args,
        q::tensor_return_value_t& tensor_return_value);

    // Runs on every cache hit instead of buffer-binding patching. Every shape is in the program hash, so only the
    // buffer addresses and the tile ranges change: it rewrites them on every core with work.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const q::operation_attributes_t& operation_attributes,
        const q::tensor_args_t& tensor_args,
        q::tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);

    // The two above for one list of tile ranges (empty: every tile).
    static tt::tt_metal::ProgramDescriptor create_with_ranges(
        const q::operation_attributes_t& operation_attributes,
        const q::tensor_args_t& tensor_args,
        q::tensor_return_value_t& tensor_return_value,
        const std::vector<uint32_t>& tile_ranges);
    static void override_with_ranges(
        tt::tt_metal::Program& program,
        const q::operation_attributes_t& operation_attributes,
        const q::tensor_args_t& tensor_args,
        q::tensor_return_value_t& tensor_return_value,
        const std::vector<uint32_t>& tile_ranges);
};

// The same programs with tile ranges per device: one program per mesh coordinate, holding its device's ranges.
struct SDPABackwardQPerDeviceProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const q::operation_attributes_t& operation_attributes,
        const q::tensor_args_t& tensor_args,
        q::tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);

    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const q::operation_attributes_t& operation_attributes,
        const q::tensor_args_t& tensor_args,
        q::tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);
};

}  // namespace ttml::metal::ops::sdpa_bw::device
