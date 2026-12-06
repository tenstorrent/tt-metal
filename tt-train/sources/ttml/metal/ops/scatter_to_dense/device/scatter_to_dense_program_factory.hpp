// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "metal/ttnn_all_includes.hpp"
#include "scatter_to_dense_device_operation_types.hpp"

namespace ttml::metal::ops::scatter_to_dense::device {

// Descriptor factory with one program per mesh coordinate: each device's vocabulary window depends on its TP rank.
// All non-buffer runtime arguments (work split and vocabulary window) are determined by the program hash and
// mesh coordinate, so the descriptor framework re-patches buffer addresses automatically on cache hits.
struct ScatterToDenseProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);
};

}  // namespace ttml::metal::ops::scatter_to_dense::device
