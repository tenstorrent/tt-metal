// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "chunk_gated_delta_rule_bw_device_operation_types.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::chunk_gated_delta_rule_bw::device {

// Every shape-derived count of one call, solved once on the host.  The kernels receive the extents and Vb as
// compile-time args and derive the rest through chunk_gated_delta_rule_bw_layout.hpp, as the host does.
struct Geometry {
    uint32_t B{}, T{}, HV{}, HK{}, G{}, K{}, V{};
    uint32_t Ct{}, Kt{}, Vt{}, NC{}, BH{}, NI{};
    uint32_t Vb{};             // V tiles per compute pass: the largest divisor of Vt whose L1 footprint fits
    uint32_t NVB{};            // Vt / Vb
    uint32_t load_vb_depth{};  // cb_load_vb blocks: 2 when they fit L1 next to Vb, else 1
    uint32_t scratch_tiles{};  // the f32 scratch tensor's size

    // With G > 1 the dq / dk planes are FLOAT32, so the G per-value-head contributions are summed before the one
    // rounding to q's dtype.
    bool dqk_f32() const {
        return G > 1U;
    }
};

// Throws unless the backward can run: at most kChunkGatedDeltaRuleBwMaxValueHeads value heads, and the circular
// buffers of a one-tile V block fit L1 (on Blackhole they do not at chunk 64 with K = 256).  V does not enter: a wider
// V only takes more V blocks.
void check_limits(
    const ttnn::distributed::MeshDevice& device,
    uint32_t HV,
    uint32_t K,
    uint32_t chunk_size,
    tt::tt_metal::DataType dtype,
    tt::tt_metal::DataType gate_dtype);

// Checks the input shapes and the limits first: ttnn builds the outputs, whose specs need the geometry, before it
// validates the operation.
Geometry make_geometry(const operation_attributes_t& args, const tensor_args_t& tensor_args);

struct ChunkGatedDeltaRuleBackwardProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value);

    // Runs on every cache hit instead of buffer-binding patching. scale is left out of the program hash, so it
    // re-applies every buffer address and scale on every core.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);
};

}  // namespace ttml::metal::ops::chunk_gated_delta_rule_bw::device
