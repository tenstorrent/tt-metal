// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <vector>

#include <tt-metalium/program.hpp>
#include <tt-metalium/program_cache.hpp>
#include <tt-metalium/program_descriptors.hpp>
#include <tt-metalium/runtime_args_data.hpp>

#include "ttnn/distributed/types.hpp"
#include "aten_layer_norm_device_operation_types.hpp"

namespace ttnn::operations::aten_layer_norm {

// The op's kernels, root-relative (CMakeLists.txt installs them at this path).
constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/aten_layer_norm/device/kernels/";

// gen_layer_norm's default_compute_kernel_config: the only config the op ever runs.
constexpr bool kMathApproxMode = false;
constexpr bool kFp32DestAccEn = true;
constexpr bool kDstFullSyncEn = false;

// create_descriptor plans once (detail::solve_plan, by const&) and emits the kernels in Plan::kernels order, so
// kernel index i of the program is Plan::kernels[i]: per variant its readers, its writers, then its compute.
struct AtenLayerNormProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenLayerNormParams& attrs,
        const AtenLayerNormInputs& tensor_args,
        std::vector<std::optional<Tensor>>& outputs);
};

// The cache entry: the workload of create_descriptor's programs and what a hit writes into them. A hit writes only
// the common args the key leaves out: reader input / weight / bias addresses, writer output / weight / bias / mean /
// rstd addresses, compute epsilon bits. Per-core args (work split, wave chain, peers' NoC coordinates) are fixed by
// the key and never rewritten. A hit whose values equal what the last completed hit wrote writes nothing.
struct AtenLayerNormMeshWorkloadFactory {
    using descriptor_factory_t = AtenLayerNormProgramFactory;

    // The values a hit writes, one field per common slot it writes (the same value goes to every kernel of a role).
    struct CommonArgValues {
        uint32_t input_addr = 0;
        uint32_t weight_addr = 0;
        uint32_t bias_addr = 0;
        uint32_t output_addr = 0;
        uint32_t mean_addr = 0;
        uint32_t rstd_addr = 0;
        uint32_t epsilon_bits = 0;
        bool operator==(const CommonArgValues&) const = default;
    };

    struct shared_variables_t {
        // The common args of the program's kernels, by role, in kernel order. The argument objects, never their
        // data(): dispatch may relocate the payload.
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> compute_common;
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> reader_common;
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> writer_common;
        // What the last completed hit wrote to every program of the workload. Empty after the miss, and cleared before
        // a hit's first write. Kept on the first program's shared variables only: every program gets the same values.
        std::optional<CommonArgValues> applied;
    };
    using cached_mesh_workload_t = tt::tt_metal::program_cache::detail::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const AtenLayerNormParams& attrs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const AtenLayerNormInputs& tensor_args,
        std::vector<std::optional<Tensor>>& outputs);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const AtenLayerNormParams& attrs,
        const AtenLayerNormInputs& tensor_args,
        std::vector<std::optional<Tensor>>& outputs);
};

}  // namespace ttnn::operations::aten_layer_norm
