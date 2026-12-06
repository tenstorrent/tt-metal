// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Yukon router on the Quasar TT-sim: mocked modules (one per tensix column or row), each with a pretend DE running the
// router and the mock DMA engine. Requires TT_METAL_SIMULATOR; skipped otherwise.

#include <gtest/gtest.h>

#include <cstdlib>
#include <cstring>
#include <memory>
#include <span>
#include <vector>

#include <tt-metalium/device.hpp>
#include <tt-metalium/distributed.hpp>
#include <tt-metalium/host_api.hpp>
#include <tt-metalium/tt_metal.hpp>
#include <tt-metalium/experimental/metal2_host_api/program.hpp>

#include "tt_metal/tt_metal/common/device_fixture.hpp"
#include <tt-metalium/experimental/fabric/fabric_edm_types.hpp>
#include "tt_metal/fabric/yukon/yukon_router_builder.hpp"
#include "fabric/fabric_edm_packet_header.hpp"

namespace {

using namespace tt::tt_metal;
using namespace tt::tt_fabric::yukon;

constexpr const char* kProducerKernel = "tests/tt_metal/tt_fabric/yukon/kernels/yukon_test_producer.cpp";
constexpr const char* kSenderKernel = "tests/tt_metal/tt_fabric/yukon/kernels/yukon_test_sender.cpp";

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

// One worker sends num_writes back-to-back writes (distinct transaction ids 0..num_writes-1) to a peer node.
void run_unicast_writes(
    const std::vector<std::shared_ptr<distributed::MeshDevice>>& devices, MockModuleAxis axis, uint32_t num_writes) {
    auto mesh_device = devices[0];
    IDevice* dev = mesh_device->get_devices()[0];

    constexpr uint32_t kModules = 2;
    constexpr uint32_t kBytes = 4096;
    const YukonRouterBuildResult build = build_yukon_router(dev, axis, kModules, /*common_queue_enabled=*/false);

    const YukonWorkerConnection& src = build.modules[0].workers[0];
    const YukonWorkerConnection& dst = build.modules[1].workers[0];
    const uint32_t dst_addr = build.worker_user_base + 2 * kBytes;
    const uint32_t words_per_write = kBytes / sizeof(uint32_t);
    std::vector<uint32_t> pattern(words_per_write * num_writes);
    for (uint32_t e = 0; e < num_writes; e++) {
        for (uint32_t i = 0; i < words_per_write; i++) {
            pattern[e * words_per_write + i] = 0xA5000000u | (e << 16) | i;  // same pattern as yukon_test_producer.cpp
        }
    }
    write_words(dev, dst.logical, dst_addr, std::vector<uint32_t>(pattern.size(), 0));

    // Worker: a producer fills one payload DFB entry; the sender sends it through Fabric (pull_all_gather's shape).
    namespace m2 = experimental;
    const m2::DFBSpecName kPayloadDfb{"payload"};
    const m2::ScratchpadSpecName kRequests{"fabric_requests"};
    const auto defines = yukon_worker_defines();
    m2::KernelSpec producer{
        .unique_id = m2::KernelSpecName{"yukon_test_producer"},
        .source = std::filesystem::path(kProducerKernel),
        .num_threads = 1,
        .hw_config = m2::DataMovementGen2Config{},
    };
    producer.dfb_bindings = {m2::ProducerOf(kPayloadDfb, "payload")};
    producer.compile_time_args = {{"num_bytes", kBytes}, {"num_writes", num_writes}};
    m2::KernelSpec sender{
        .unique_id = m2::KernelSpecName{"yukon_test_sender"},
        .source = std::filesystem::path(kSenderKernel),
        .num_threads = 1,
        .hw_config = m2::DataMovementGen2Config{.disable_dfb_implicit_sync_for = {kPayloadDfb}},
    };
    sender.dfb_bindings = {m2::ConsumerOf(kPayloadDfb, "payload")};
    sender.scratchpad_bindings = {{.scratchpad_spec_name = kRequests, .accessor_name = "fabric_requests"}};
    sender.compile_time_args = {{"num_bytes", kBytes}, {"num_writes", num_writes}};
    for (const auto& [k, v] : defines) {
        sender.compiler_options.defines[k] = v;
    }
    std::vector<uint32_t> sender_args = {
        /*peer_mask=*/0b11u,  // includes the local node; the Fabric API strips it
        /*self_node=*/0u,
        static_cast<uint32_t>(dst.noc.x),
        static_cast<uint32_t>(dst.noc.y),
        dst_addr,
        build.teardown_addr,
        kModules,
    };
    for (const auto& de : build.modules) {
        sender_args.push_back(static_cast<uint32_t>(de.noc.x));
        sender_args.push_back(static_cast<uint32_t>(de.noc.y));
    }
    sender.advanced_options.num_runtime_varargs = sender_args.size();

    m2::ProgramSpec spec{.name = "yukon_unicast_write"};
    spec.kernels = build.kernels;
    spec.kernels.push_back(producer);
    spec.kernels.push_back(sender);
    spec.dataflow_buffers = {{
        .unique_id = kPayloadDfb,
        .entry_size = kBytes,
        .num_entries = 2,
        .data_format_metadata = tt::DataFormat::Float16_b,  // raw bytes; the format is only metadata
    }};
    spec.scratchpads = {{
        .unique_id = kRequests,
        .size_per_node = sizeof(tt::tt_fabric::FabricPullRequestSet<
                                tt::tt_fabric::YukonPacketHeader,
                                tt::tt_fabric::fabric_max_routes<tt::tt_fabric::Topology::AllToAll>>),
    }};
    spec.work_units = build.work_units;
    spec.work_units.push_back(m2::WorkUnitSpec{
        .name = "worker", .kernels = {producer.unique_id, sender.unique_id}, .target_nodes = src.logical});

    Program program = m2::MakeProgramFromSpec(*mesh_device, spec);
    m2::ProgramRunArgs params;
    params.kernel_run_args = build.run_args;
    m2::KernelRunArgs sender_run{.kernel = sender.unique_id};
    sender_run.advanced_options.runtime_varargs[src.logical] = sender_args;
    params.kernel_run_args.push_back(sender_run);
    m2::SetProgramRunArgs(program, params);

    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(), workload, /*blocking=*/true);

    for (uint32_t m = 0; m < kModules; m++) {
        EXPECT_EQ(read_yukon_router_status(dev, build, m), RouterStatus::Ok) << "module " << m;
        EXPECT_EQ(read_yukon_mock_fault(dev, build, m), 0u) << "module " << m;
    }
    EXPECT_EQ(read_words(dev, dst.logical, dst_addr, kBytes * num_writes), pattern);
}

TEST_P(YukonRouterSim, UnicastWrite) { run_unicast_writes(devices_, GetParam(), 1); }

// Credits return per transaction id by NoC atomic; ids that are not multiples of 4 only work with the 16 B counter stride.
TEST_P(YukonRouterSim, MultiTxnCredits) { run_unicast_writes(devices_, GetParam(), 6); }

INSTANTIATE_TEST_SUITE_P(
    Axes,
    YukonRouterSim,
    ::testing::Values(MockModuleAxis::Column, MockModuleAxis::Row),
    [](const ::testing::TestParamInfo<MockModuleAxis>& info) {
        return info.param == MockModuleAxis::Column ? std::string("Column") : std::string("Row");
    });

}  // namespace
