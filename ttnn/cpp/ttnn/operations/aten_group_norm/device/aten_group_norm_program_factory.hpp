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
#include "aten_group_norm_device_operation_types.hpp"

namespace ttnn::operations::aten_group_norm {

// The op's kernels, root-relative (CMakeLists.txt installs them at this path).
constexpr const char* kKernelDir = "ttnn/cpp/ttnn/operations/aten_group_norm/device/kernels/";

// compute_kernel_config() of aten_group_norm.py: the only config the op runs.
constexpr bool kMathApproxMode = false;
constexpr bool kFp32DestAccEn = true;
constexpr bool kDstFullSyncEn = false;

// create_descriptor solves the call's plan (detail::solve_* by const&) and emits the program of its path, kernels in
// the order of the args header's `kernel` namespaces.
struct AtenGroupNormProgramFactory {
    static tt::tt_metal::ProgramDescriptor create_descriptor(
        const AtenGroupNormParams& attrs,
        const AtenGroupNormInputs& tensor_args,
        std::vector<std::optional<Tensor>>& outputs);
};

// The cache entry: the workload of create_descriptor's programs and what a hit writes. A hit writes only the common
// address slots (reader x / weight / bias [/ mean / rstd], writer out [/ mean / rstd]); every scalar is in the key.
// A hit whose addresses equal the last completed hit's writes nothing.
struct AtenGroupNormMeshWorkloadFactory {
    using descriptor_factory_t = AtenGroupNormProgramFactory;

    struct CommonArgValues {
        uint32_t input_addr = 0;
        uint32_t weight_addr = 0;
        uint32_t bias_addr = 0;
        uint32_t output_addr = 0;
        uint32_t mean_addr = 0;
        uint32_t rstd_addr = 0;
        bool operator==(const CommonArgValues&) const = default;
    };

    struct shared_variables_t {
        ProgramPath path = ProgramPath::NCHW;
        // Common args of every reader / writer kernel of the program, in kernel order (argument objects, never data()).
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> reader_common;
        std::vector<std::reference_wrapper<tt::tt_metal::RuntimeArgsData>> writer_common;
        // What the last completed hit wrote; cleared before a hit's first write.
        std::optional<CommonArgValues> applied;
    };
    using cached_mesh_workload_t = tt::tt_metal::program_cache::detail::AdaptedCachedMeshWorkload<shared_variables_t>;

    static cached_mesh_workload_t create_mesh_workload(
        const AtenGroupNormParams& attrs,
        const ttnn::MeshCoordinateRangeSet& tensor_coords,
        const AtenGroupNormInputs& tensor_args,
        std::vector<std::optional<Tensor>>& outputs);

    static void override_runtime_arguments(
        cached_mesh_workload_t& cached_workload,
        const AtenGroupNormParams& attrs,
        const AtenGroupNormInputs& tensor_args,
        std::vector<std::optional<Tensor>>& outputs);
};

}  // namespace ttnn::operations::aten_group_norm
