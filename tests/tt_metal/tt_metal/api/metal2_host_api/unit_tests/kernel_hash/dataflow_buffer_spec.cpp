// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// DataflowBufferSpec fields that must change the bound kernels' JIT cache key (compute_hash).

#include <gtest/gtest.h>
#include <gmock/gmock.h>
#include <optional>

#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>

#include "impl/kernels/kernel.hpp"
#include "impl/program/program_impl.hpp"
#include "metal2_host_api/test_helpers/test_helpers.hpp"
#include "metal2_host_api/test_helpers/mock_device_fixtures.hpp"

namespace tt::tt_metal::experimental {
namespace {

using test_helpers::MakeMinimalValidProgramSpec;
using test_helpers::ProgramSpecTestQuasar;

TEST_F(ProgramSpecTestQuasar, DFBTileMetadataAffectsKernelHash) {
    auto make_spec = [](std::optional<Tile> tile) {
        ProgramSpec spec = MakeMinimalValidProgramSpec();
        spec.dataflow_buffers[0].tile_format_metadata = tile;
        return spec;
    };

    Program prog_default(*mesh_device_, make_spec(std::nullopt));
    Program prog_wide(*mesh_device_, make_spec(Tile{{16, 32}}));

    auto hash_default = prog_default.impl().get_kernel_by_spec_name("compute_kernel")->compute_hash();
    auto hash_wide = prog_wide.impl().get_kernel_by_spec_name("compute_kernel")->compute_hash();
    EXPECT_NE(hash_default, hash_wide);
}

// Only the DFB's TRISC role mask differs (unpacked on trisc3 vs trisc0), and it is baked into the kernel.
TEST_F(ProgramSpecTestQuasar, DFBSfpuPipelineConsumerAffectsKernelHash) {
    auto make_spec = [](bool sfpu_pipeline) {
        ProgramSpec spec = MakeMinimalValidProgramSpec();
        auto& compute_cfg = std::get<ComputeHardwareConfig>(spec.kernels[1].hw_config);
        compute_cfg.config_2xx = ComputeHardwareConfig::Compute2XXConfig{};
        if (sfpu_pipeline) {
            compute_cfg.config_2xx->sfpu_pipeline_consumed_dfbs.push_back(DFBSpecName{"dfb_0"});
        }
        return spec;
    };

    Program prog_trisc0(*mesh_device_, make_spec(false));
    Program prog_trisc3(*mesh_device_, make_spec(true));

    auto hash_trisc0 = prog_trisc0.impl().get_kernel_by_spec_name("compute_kernel")->compute_hash();
    auto hash_trisc3 = prog_trisc3.impl().get_kernel_by_spec_name("compute_kernel")->compute_hash();
    EXPECT_NE(hash_trisc0, hash_trisc3);
}

}  // namespace
}  // namespace tt::tt_metal::experimental
