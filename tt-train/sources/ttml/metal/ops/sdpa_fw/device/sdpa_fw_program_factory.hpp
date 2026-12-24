// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/workload_descriptor.hpp>

#include "metal/ttnn_all_includes.hpp"
#include "sdpa_fw_device_operation_types.hpp"

namespace ttml::metal::ops::sdpa_fw::device {

struct SDPAForwardProgramFactory {
    // The program alone, for callers that build their own workload (ring SDPA). It cannot own the partials
    // scratch, so it throws when the schedule splits items; those callers pin a placement that never cuts.
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value);

    // What the op runs: the program on every coordinate, plus the partials scratch of a split schedule, which
    // the cached workload owns.
    static tt::tt_metal::WorkloadDescriptor create_workload_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const ttnn::MeshCoordinateRangeSet& tensor_coords);

    // Runs on every cache hit instead of buffer-binding patching. Every shape is in the program hash, so only the
    // buffer addresses change: it rewrites them on the reader and writer of every core with work.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);
};

}  // namespace ttml::metal::ops::sdpa_fw::device
