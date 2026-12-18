// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>

#include <cstdint>
#include <cstdlib>
#include <fstream>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <nlohmann/json.hpp>

#include <tt-metalium/experimental/context/metal_env.hpp>
#include <tt-metalium/experimental/mock_device/mock_device.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include <tt-umd/types/arch.hpp>

#include "matmul_kernel_surface_common.hpp"
#include "ttnn/operations/core/compute_kernel/compute_kernel_config.hpp"
#include "ttnn/tensor/tensor_ops.hpp"
#include "ttnn/operations/matmul/device/config/model/matmul_candidates.hpp"
#include "ttnn/operations/matmul/device/config/model/matmul_model_hook.hpp"
#include "ttnn/operations/matmul/device/factory/matmul_multicore_reuse_mcast_2d_program_factory.hpp"
#include "ttnn/operations/matmul/device/matmul_device_operation.hpp"
#include "ttnn/tensor/tensor_spec.hpp"
#include "ttnn/tensor/types.hpp"
#include "ttnn/types.hpp"

namespace ttnn::operations::matmul::model {
namespace {
namespace CMAKE_UNIQUE_NAMESPACE {

using namespace surface;

class MatmulKernelSurfaceMockDevice : public ::testing::Test {
protected:
    std::unique_ptr<tt::tt_metal::MetalEnv> env_;
    std::shared_ptr<tt::tt_metal::distributed::MeshDevice> device_;

    void SetUp() override {
        env_ = std::make_unique<tt::tt_metal::MetalEnv>(tt::tt_metal::MetalEnvDescriptor{
            .mock_cluster_desc_path = tt::tt_metal::experimental::get_mock_cluster_desc_name(tt::ARCH::BLACKHOLE, 1)});
        device_ = tt::tt_metal::distributed::MeshDevice::open_mesh_device(
            *env_, tt::tt_metal::distributed::MeshDeviceConfig(env_->get_system_mesh().shape()));
        ASSERT_GT(device_->num_devices(), 0u);
        device_->disable_and_clear_program_cache();
    }

    void TearDown() override {
        device_.reset();
        env_.reset();
    }
};

TEST_F(MatmulKernelSurfaceMockDevice, Dump2DMcastKernelSurfaces) {
    const char* out_path = std::getenv("TT_MATMUL_KERNEL_SURFACE_OUT");
    if (out_path == nullptr) {
        GTEST_SKIP() << "set TT_MATMUL_KERNEL_SURFACE_OUT to a .jsonl path";
    }
    std::ofstream out(out_path);
    ASSERT_TRUE(out.good()) << out_path;

    const auto grid = device_->compute_with_storage_grid_size();
    HardwareDesc hw = HardwareDesc::blackhole(grid.x, grid.y, kBudget);
    hw.dram_alignment = tt::tt_metal::hal::get_dram_alignment();
    const std::size_t per_shape = std::getenv("TT_MATMUL_KERNEL_SURFACE_PER_SHAPE")
                                      ? std::stoul(std::getenv("TT_MATMUL_KERNEL_SURFACE_PER_SHAPE"))
                                      : 6;

    std::size_t built = 0, rejected = 0, other_factory = 0, model_skipped = 0;
    const auto shape_list = shapes();
    const auto emit = [&](const Shape2& s,
                          const Knobs& k,
                          const MatmulDesc& p,
                          const MatmulMultiCoreReuseMultiCastProgramConfig& config,
                          json& line) {
        try {
            const auto mc = make_case(device_.get(), s, k, p, config);
            const auto attributes = ttnn::prim::create_matmul_attributes(mc.a, mc.b, mc.params, {std::nullopt});
            const auto inputs = mc.inputs();
            ttnn::prim::MatmulDeviceOperation::validate_on_program_cache_miss(attributes, inputs);
            const auto factory = ttnn::prim::MatmulDeviceOperation::select_program_factory(attributes, inputs);
            if (!std::holds_alternative<ttnn::prim::MatmulMultiCoreReuseMcast2DProgramFactory>(factory)) {
                ++other_factory;
                return;
            }
            auto outputs = ttnn::prim::MatmulDeviceOperation::create_output_tensors(attributes, inputs);
            const auto artifacts = ttnn::prim::MatmulMultiCoreReuseMcast2DProgramFactory::create_program_artifacts(
                attributes, inputs, outputs);
            line["status"] = "built";
            line["kernels"] = json::array();
            for (const auto& kernel : artifacts.spec.kernels) {
                line["kernels"].push_back(kernel_json(artifacts.spec, kernel));
            }
            ++built;
        } catch (const std::exception& e) {
            line["status"] = "rejected";
            line["reason"] = std::string(e.what()).substr(0, 400);
            ++rejected;
        }
        out << line.dump() << '\n';
    };
    const auto knob_list = knob_variants();
    for (std::size_t si = 0; si < shape_list.size(); ++si) {
        const auto& s = shape_list[si];
        for (std::size_t ki = 0; ki < knob_list.size(); ++ki) {
            const auto& k = knob_list[ki];
            const std::string model_refusal = unsupported_reason(desc_of(s, k));
            const MatmulDesc p = enumeration_desc(s, k);
            if (!unsupported_reason(p).empty()) {
                ++model_skipped;
                continue;
            }
            for (const auto& c : sample_2d(enumerate_candidates_with_narrower_grid(p, hw), per_shape)) {
                const auto config = std::get<MatmulMultiCoreReuseMultiCastProgramConfig>(to_program_config(c));
                json line = knobs_json(s, k, c);
                line["shape_idx"] = si;
                line["knob_idx"] = ki;
                line["candidate"] = config_json(config);
                line["model_refusal"] = model_refusal;
                emit(s, k, p, config, line);
            }
        }
    }
    for (const auto& pc : hand_cases()) {
        const auto& s = shape_list.at(pc.shape_idx);
        const auto& k = knob_list.at(pc.knob_idx);
        json line = {
            {"shape", s.name},
            {"shape_idx", pc.shape_idx},
            {"knob_idx", pc.knob_idx},
            {"hand_written", true},
            {"candidate", config_json(pc.config)}};
        emit(s, k, enumeration_desc(s, k), pc.config, line);
    }
    std::cout << "built " << built << " rejected " << rejected << " other_factory " << other_factory
              << " model_skipped " << model_skipped << std::endl;
    EXPECT_GT(built, 0u);
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
}  // namespace
}  // namespace ttnn::operations::matmul::model
