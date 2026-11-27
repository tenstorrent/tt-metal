// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "chunk_gated_delta_rule_bw_device_operation_types.hpp"
#include "metal/ttnn_all_includes.hpp"

namespace ttml::metal::ops::chunk_gated_delta_rule_bw::device {

// Every shape-derived count of one call, solved once on the host.  The kernels receive these as
// compile-time args and never recompute them.
struct Geometry {
    uint32_t B{}, T{}, HV{}, HK{}, G{}, K{}, V{};
    uint32_t Ct{}, Kt{}, Vt{}, Tt{}, NC{}, BH{}, NI{};
    uint32_t Vb{};   // V tiles per compute pass: the largest divisor of Vt whose L1 footprint fits
    uint32_t NVB{};  // Vt / Vb
    uint32_t load_vb_depth{};  // cb_load_vb blocks: 2 when they fit L1 next to Vb, else 1

    // Tile-index bases of the per-item blocks inside the f32 scratch tensor.
    uint32_t sc_kcdt{}, sc_p{}, sc_vec{}, sc_u{}, sc_c{}, sc_ds{}, sc_dvnew{};
    uint32_t scratch_tiles{};

    // With G > 1 the dq / dk planes are FLOAT32, so the G per-value-head contributions are summed before the one
    // rounding to q's dtype.
    bool dqk_f32() const {
        return G > 1U;
    }
};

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
