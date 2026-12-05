// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Yukon router on the Quasar TT-sim: mocked modules (one per tensix column or row), each with a pretend DE running the
// router and the mock DMA engine. Requires TT_METAL_SIMULATOR; skipped otherwise.

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <span>
#include <vector>

#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/experimental/metal2_host_api/program.hpp>

#include "tt_metal/tt_metal/common/device_fixture.hpp"
#include "tt_metal/fabric/yukon/yukon_router_builder.hpp"

namespace {

using namespace tt::tt_metal;
using namespace tt::tt_fabric::yukon;

constexpr const char* kWorkerKernel = "tests/tt_metal/tt_fabric/yukon/kernels/yukon_test_worker.cpp";

class YukonRouterSim : public QuasarMeshDeviceSingleCardFixture, public ::testing::WithParamInterface<MockModuleAxis> {
protected:
    void SetUp() override {
        if (std::getenv("TT_METAL_SIMULATOR") == nullptr) {
            GTEST_SKIP() << "Yukon router sim tests run only on TT-sim (set TT_METAL_SIMULATOR)";
        }
        QuasarMeshDeviceSingleCardFixture::SetUp();
    }
};

std::vector<uint32_t> read_words(IDevice* dev, const CoreCoord& core, uint32_t addr, uint32_t bytes) {
    std::vector<uint32_t> out(bytes / sizeof(uint32_t));
    EXPECT_TRUE(detail::ReadFromDeviceL1(
        dev, core, addr, std::span<uint8_t>(reinterpret_cast<uint8_t*>(out.data()), bytes)));
    return out;
}

void write_words(IDevice* dev, const CoreCoord& core, uint32_t addr, const std::vector<uint32_t>& words) {
    ASSERT_TRUE(detail::WriteToDeviceL1(
        dev,
        core,
        addr,
        std::span<const uint8_t>(reinterpret_cast<const uint8_t*>(words.data()), words.size() * sizeof(uint32_t))));
}

TEST_P(YukonRouterSim, UnicastWrite) {
    const MockModuleAxis axis = GetParam();
    auto mesh_device = devices_[0];
    IDevice* dev = mesh_device->get_devices()[0];

    constexpr uint32_t kModules = 2;
    constexpr uint32_t kBytes = 4096;
    const YukonRouterBuildResult build = build_yukon_router(dev, axis, kModules, /*common_queue_enabled=*/false);

    const YukonWorkerConnection& src = build.modules[0].workers[0];
    const YukonWorkerConnection& dst = build.modules[1].workers[0];
    const uint32_t src_addr = build.worker_user_base;
    const uint32_t dst_addr = build.worker_user_base + 2 * kBytes;

    std::vector<uint32_t> pattern(kBytes / sizeof(uint32_t));
    for (uint32_t i = 0; i < pattern.size(); i++) {
        pattern[i] = 0xA5000000u | i;
    }
    write_words(dev, src.logical, src_addr, pattern);
    write_words(dev, dst.logical, dst_addr, std::vector<uint32_t>(pattern.size(), 0));

    experimental::KernelSpec worker_spec{
        .unique_id = experimental::KernelSpecName{"yukon_test_worker"},
        .source = std::filesystem::path(kWorkerKernel),
        .num_threads = 1,
        .hw_config = experimental::DataMovementGen2Config{},
    };
    std::vector<uint32_t> worker_args = {
        static_cast<uint32_t>(src.router_noc.x),
        static_cast<uint32_t>(src.router_noc.y),
        src.first_slot_addr,
        src.slots_per_worker,
        src.published_addr,
        src.slot_free_addr,
        src.txn_counter_base,
        src.scratch_addr,
        src_addr,
        kBytes,
        static_cast<uint32_t>(dst.noc.x),
        static_cast<uint32_t>(dst.noc.y),
        dst_addr,
        /*peer_mask=*/0b10u,
        build.teardown_addr,
        kModules,
    };
    for (const auto& de : build.modules) {
        worker_args.push_back(static_cast<uint32_t>(de.noc.x));
        worker_args.push_back(static_cast<uint32_t>(de.noc.y));
    }
    worker_spec.advanced_options.num_runtime_varargs = worker_args.size();

    experimental::ProgramSpec spec{.name = "yukon_unicast_write"};
    spec.kernels = build.kernels;
    spec.kernels.push_back(worker_spec);
    spec.work_units = build.work_units;
    spec.work_units.push_back(experimental::WorkUnitSpec{
        .name = "worker", .kernels = {worker_spec.unique_id}, .target_nodes = src.logical});
    Program program = experimental::MakeProgramFromSpec(*mesh_device, spec);

    experimental::ProgramRunArgs params;
    params.kernel_run_args = build.run_args;
    experimental::KernelRunArgs worker_run{.kernel = worker_spec.unique_id};
    worker_run.advanced_options.runtime_varargs[src.logical] = worker_args;
    params.kernel_run_args.push_back(worker_run);
    experimental::SetProgramRunArgs(program, params);

    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), workload, /*blocking=*/true);

    for (uint32_t m = 0; m < kModules; m++) {
        EXPECT_EQ(read_yukon_router_status(dev, build, m), RouterStatus::Ok) << "module " << m;
        EXPECT_EQ(read_yukon_mock_fault(dev, build, m), 0u) << "module " << m;
    }
    EXPECT_EQ(read_words(dev, dst.logical, dst_addr, kBytes), pattern);
}

INSTANTIATE_TEST_SUITE_P(
    Axes,
    YukonRouterSim,
    ::testing::Values(MockModuleAxis::Column, MockModuleAxis::Row),
    [](const ::testing::TestParamInfo<MockModuleAxis>& info) {
        return info.param == MockModuleAxis::Column ? std::string("Column") : std::string("Row");
    });

}  // namespace
