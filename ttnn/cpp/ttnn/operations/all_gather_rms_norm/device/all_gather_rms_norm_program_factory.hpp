// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/legacy/program_descriptors.hpp>
#include <tt-metalium/workload/legacy/runtime_args_data.hpp>

#include "ttnn/device_operation.hpp"
#include "ttnn/distributed/types.hpp"
#include "all_gather_rms_norm_device_operation_types.hpp"
#include "kernels/all_gather_rms_norm_args.hpp"

namespace ttnn::operations::all_gather_rms_norm {

// One program per mesh coordinate (create_descriptor takes the coordinate). Kernel order: agrn_args::kernel.
//   create_descriptor  cache miss: looks the mesh plan, mesh resources and the solved ProgramPlan up
//                      (planner, by const&) and builds this chip's program.
struct AllGatherRmsNormProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AllGatherRmsNormParams& attrs,
        const AllGatherRmsNormInputs& tensors,
        Tensor& output,
        const std::optional<ttnn::MeshCoordinate>& mesh_dispatch_coordinate);
};

// Owns the mesh workload: every program comes from AllGatherRmsNormProgramFactory::create_descriptor. On the miss it
// keeps, per program, the argument objects a hit writes (the worker common args, each port reader / sender core's
// args with its DST_ADDR slot and, under gather_first, its X_ADDR slot) and the handles of the tensor-backed CBs
// (X / X_STATS on the input, OUT_BLOCK on the output). A hit reads the call's addresses once and writes only the
// programs whose record of the last completed write differs; the key pins every other slot.
struct AllGatherRmsNormMeshWorkloadFactory {
    using descriptor_factory_t = AllGatherRmsNormProgramFactory;

    static constexpr uint32_t kNoSlot = 0xFFFFFFFFu;
    using Addresses = std::array<uint32_t, ::agrn_args::worker_common::NUM_ADDRESS_SLOTS>;

    struct PortSlots {
        std::reference_wrapper<tt::tt_metal::RuntimeArgsData> args;
        uint32_t dst_slot = kNoSlot;
        uint32_t x_slot = kNoSlot;  // gather_first port reader only
    };

    struct shared_variables_t {
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> worker_common;  // reader, writer, compute
        std::vector<PortSlots> port_reader;
        std::vector<PortSlots> port_sender;
        std::vector<tt::tt_metal::CBHandle> input_cbs;   // X / X_STATS
        std::vector<tt::tt_metal::CBHandle> output_cbs;  // OUT_BLOCK
        uint32_t output_cb_offset = 0;                   // p * Wlt * out_page
        Addresses record{};                              // the addresses the program holds
        bool record_valid = false;                       // false while a write is in progress
    };
    using cached_mesh_workload_t = ttnn::device_operation::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const AllGatherRmsNormParams& attrs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const AllGatherRmsNormInputs& tensors,
        Tensor& output);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const AllGatherRmsNormParams& attrs,
        const AllGatherRmsNormInputs& tensors,
        Tensor& output);
};

}  // namespace ttnn::operations::all_gather_rms_norm
