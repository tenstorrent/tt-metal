// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <optional>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>

#include "metal/common/const_utils.hpp"
#include "metal/ops/sdpa_fw/sdpa_fw_program_config.hpp"
#include "metal/ttnn_all_includes.hpp"
#include "ring_sdpa_fw_device_operation_types.hpp"

namespace ttml::metal::ops::ring_sdpa_fw {

// The program main ran for a ring shard of St sequence tiles, so ring SDPA is unchanged by the chunk knobs
// and the cost-based scheduler: one query tile-row per item, the largest of four, two or one K/V tiles per
// step that divides St (main's pick_sk_chunk_t; a shard can be a tile or two long), no head stacking, and
// the causal items placed as heavy/light pairs, never cut. The kernels it runs are the shared sdpa_fw ones,
// so sdpa_fw_op_test drives this config through the ring steps on one device; the multi-device coverage is
// GalaxyRingSDPATest (Galaxy) and Mesh1x2RingSDPATest (two chips), both in ring_sdpa_test.cpp. So every
// context-parallel ring step still runs main's chunking: letting the ring resolve its own (a shard can be a
// tile or two long, so the pick's shape rule does not obviously transfer) and adding a ring CI run is
// https://github.com/tenstorrent/tt-metal/issues/66072.
SDPAForwardProgramConfig ring_program_config(uint32_t St);

// Builds one sdpa_fw program per device for this ring step, on the chunk and with the mask that device uses at this
// step. A device that sits the step out gets an empty descriptor, which the framework skips.
struct RingSDPAFwProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);

    // Runs on every cache hit: sdpa_fw's override on the device's program.
    static void override_runtime_arguments(
        tt::tt_metal::Program& program,
        const operation_attributes_t& operation_attributes,
        const tensor_args_t& tensor_args,
        tensor_return_value_t& tensor_return_value,
        const std::optional<ttnn::MeshCoordinate>& mesh_coordinate);
};

}  // namespace ttml::metal::ops::ring_sdpa_fw
