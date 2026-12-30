// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Horizon x2 all-to-all (a2a) fabric API tests.
// All tests run under FABRIC_ALL_TO_ALL and exercise the a2a stateless APIs directly.

#include "common/device_fixture.hpp"
#include "context/metal_context.hpp"

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>

#include <cstdint>
#include <filesystem>
#include <cstdlib>
#include <vector>

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

using namespace tt;
using namespace tt::tt_metal;

class HorizonA2AFabricApiFixture : public QuasarMeshDeviceSingleCardFixture {
protected:
    void create_devices() override { AnyDispatchMeshDeviceSingleCardFixture::create_devices({0, 1}); }

    void SetUp() override {
        if (MetalContext::instance().get_cluster().arch() != tt::ARCH::QUASAR ||
            std::getenv("TT_METAL_SIMULATOR") == nullptr ||
            MetalContext::instance().get_cluster().number_of_devices() < 2) {
            GTEST_SKIP() << "needs Quasar arch with horizon_x2 emulator and both chips visible";
        }
        auto mgd_path = (std::filesystem::path(MetalContext::instance().rtoptions().get_root_dir()) /
                         "tt_metal/fabric/mesh_graph_descriptors/horizon_x2_mesh_graph_descriptor.textproto")
                            .string();
        MetalContext::instance().set_custom_fabric_topology(
            mgd_path,
            {{tt::tt_fabric::FabricNodeId(tt::tt_fabric::MeshId{0}, 0), 0},
             {tt::tt_fabric::FabricNodeId(tt::tt_fabric::MeshId{0}, 1), 1}});
        tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::FABRIC_ALL_TO_ALL);
        QuasarMeshDeviceSingleCardFixture::SetUp();
    }

    void TearDown() override {
        for (auto& device : devices_) {
            device->close();
        }
        id_to_device_.clear();
        devices_.clear();
        QuasarMeshDeviceSingleCardFixture::TearDown();
        tt::tt_fabric::SetFabricConfig(tt::tt_fabric::FabricConfig::DISABLED);
        MetalContext::instance().set_default_fabric_topology();
    }
};

namespace CMAKE_UNIQUE_NAMESPACE {

constexpr uint32_t TEST_WORDS = 16;
constexpr uint32_t TEST_BYTES = TEST_WORDS * sizeof(uint32_t);
constexpr uint32_t HALF_WORDS = TEST_WORDS / 2;
constexpr uint32_t HALF_BYTES = HALF_WORDS * sizeof(uint32_t);

constexpr uint32_t NOC_UNICAST_WRITE = 0u;
constexpr uint32_t NOC_UNICAST_SCATTER_WRITE = 4u;

std::shared_ptr<distributed::MeshBuffer> make_l1_buffer(
    distributed::MeshDevice& device, const CoreCoord& core = CoreCoord{0, 0}) {
    const ShardSpecBuffer shard_spec(
        CoreRangeSet(CoreRange(core, core)), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});
    const distributed::DeviceLocalBufferConfig local_cfg{
        .page_size = TEST_BYTES,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = true,
    };
    return distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = TEST_BYTES}, local_cfg, &device);
}

void zero_l1(ChipId chip, const CoreCoord& virtual_core, uint32_t addr) {
    std::vector<uint32_t> zeros(TEST_WORDS, 0);
    MetalContext::instance().get_cluster().write_core(zeros.data(), TEST_BYTES, tt_cxy_pair(chip, virtual_core), addr);
}

std::vector<uint32_t> make_pattern(uint32_t base, uint32_t n = TEST_WORDS) {
    std::vector<uint32_t> pat(n);
    for (uint32_t i = 0; i < n; ++i) {
        pat[i] = base | i;
    }
    return pat;
}

// ─────────────────────────────────────────────────────────────────────────────
// HorizonA2AUnicastCommon
//
// Stateless unicast/scatter write using the a2a API directly.
// noc_packet_type: 0 = NOC_UNICAST_WRITE, 4 = NOC_UNICAST_SCATTER_WRITE.
// ─────────────────────────────────────────────────────────────────────────────
void HorizonA2AUnicastCommon(
    distributed::MeshDevice& src_device,
    distributed::MeshDevice& tgt_device,
    ChipId src_chip,
    ChipId tgt_chip,
    uint32_t noc_packet_type) {
    auto& cluster = MetalContext::instance().get_cluster();
    distributed::MeshCommandQueue& src_cq = src_device.mesh_command_queue();
    distributed::MeshCommandQueue& tgt_cq = tgt_device.mesh_command_queue();

    const CoreCoord logical_core{0, 0};
    const CoreCoord tgt_virt =
        cluster.get_virtual_coordinate_from_logical_coordinates(tgt_chip, logical_core, CoreType::WORKER);

    auto src_buf = make_l1_buffer(src_device, logical_core);
    auto recv_buf_a = make_l1_buffer(tgt_device, logical_core);
    auto recv_buf_b = make_l1_buffer(tgt_device, logical_core);
    auto result_buf = make_l1_buffer(tgt_device, logical_core);

    const uint32_t base = 0xA2A00000u | (src_chip << 8) | tgt_chip;
    auto pattern = make_pattern(base);
    distributed::EnqueueWriteMeshBuffer(src_cq, src_buf, pattern, true);
    zero_l1(tgt_chip, tgt_virt, recv_buf_a->address());
    zero_l1(tgt_chip, tgt_virt, recv_buf_b->address());
    zero_l1(tgt_chip, tgt_virt, result_buf->address());

    const uint32_t chunk_size_a = (noc_packet_type == NOC_UNICAST_SCATTER_WRITE) ? HALF_BYTES : TEST_BYTES;
    const uint32_t chunk_words_a = (noc_packet_type == NOC_UNICAST_SCATTER_WRITE) ? HALF_WORDS : TEST_WORDS;

    // ── Sender ───────────────────────────────────────────────────────────────
    const KernelSpecName SENDER{"a2a_unicast_write_sender"};
    ProgramSpec sender_spec{
        .name = "horizon_a2a_unicast_write_sender",
        .kernels = {KernelSpec{
            .unique_id = SENDER,
            .source = OVERRIDE_KERNEL_PREFIX
            "tests/tt_metal/tt_metal/test_kernels/dataflow/horizon_a2a_unicast_write_sender.cpp",
            .num_threads = 1,
            .compiler_options = {.defines = {{"FABRIC_ALL_TO_ALL", ""}}},
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"src_l1_addr",
                      "dst_noc_x",
                      "dst_noc_y",
                      "dst_dev_id",
                      "dst_l1_addr_a",
                      "dst_l1_addr_b",
                      "chunk_size_a",
                      "total_size",
                      "noc_packet_type"}},
            .hw_config = DataMovementHardwareConfig{},
        }},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {SENDER}, .target_nodes = logical_core}},
    };
    Program sender_prog(src_device, sender_spec);
    ProgramRunArgs sender_run;
    sender_run.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = SENDER,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            logical_core,
            {{"src_l1_addr", src_buf->address()},
             {"dst_noc_x", static_cast<uint32_t>(tgt_virt.x)},
             {"dst_noc_y", static_cast<uint32_t>(tgt_virt.y)},
             {"dst_dev_id", static_cast<uint32_t>(tgt_chip)},
             {"dst_l1_addr_a", recv_buf_a->address()},
             {"dst_l1_addr_b", recv_buf_b->address()},
             {"chunk_size_a", chunk_size_a},
             {"total_size", TEST_BYTES},
             {"noc_packet_type", noc_packet_type}}),
    }};
    sender_prog.set_program_run_args(sender_run);
    distributed::MeshWorkload sender_workload;
    sender_workload.add_program(distributed::MeshCoordinateRange(src_device.shape()), std::move(sender_prog));
    distributed::EnqueueMeshWorkload(src_cq, sender_workload, true);

    // ── Checker (reuses mesh checker kernel) ─────────────────────────────────
    const KernelSpecName CHECKER{"mesh_unicast_write_checker"};
    ProgramSpec checker_spec{
        .name = "horizon_mesh_unicast_write_checker",
        .kernels = {KernelSpec{
            .unique_id = CHECKER,
            .source = OVERRIDE_KERNEL_PREFIX
            "tests/tt_metal/tt_metal/test_kernels/dataflow/horizon_mesh_unicast_write_checker.cpp",
            .num_threads = 1,
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"recv_l1_addr_a",
                      "recv_l1_addr_b",
                      "num_words",
                      "base_value",
                      "result_l1_addr",
                      "chunk_words_a",
                      "noc_packet_type"}},
            .hw_config = DataMovementHardwareConfig{},
        }},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {CHECKER}, .target_nodes = logical_core}},
    };
    Program checker_prog(tgt_device, checker_spec);
    ProgramRunArgs checker_run;
    checker_run.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = CHECKER,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            logical_core,
            {{"recv_l1_addr_a", recv_buf_a->address()},
             {"recv_l1_addr_b", recv_buf_b->address()},
             {"num_words", TEST_WORDS},
             {"base_value", base},
             {"result_l1_addr", result_buf->address()},
             {"chunk_words_a", chunk_words_a},
             {"noc_packet_type", noc_packet_type}}),
    }};
    checker_prog.set_program_run_args(checker_run);
    distributed::MeshWorkload checker_workload;
    checker_workload.add_program(distributed::MeshCoordinateRange(tgt_device.shape()), std::move(checker_prog));
    distributed::EnqueueMeshWorkload(tgt_cq, checker_workload, true);

    std::vector<uint32_t> result(1, 0);
    cluster.read_core(result.data(), sizeof(uint32_t), tt_cxy_pair(tgt_chip, tgt_virt), result_buf->address());
    EXPECT_EQ(result[0], 1u) << "a2a checker failed: 0x" << std::hex << result[0];
}

// ── Mcast helper ─────────────────────────────────────────────────────────────
void HorizonA2AMcastCommon(
    distributed::MeshDevice& src_device,
    distributed::MeshDevice& tgt_device,
    ChipId src_chip,
    ChipId tgt_chip,
    uint32_t noc_packet_type) {
    auto& cluster = MetalContext::instance().get_cluster();
    distributed::MeshCommandQueue& src_cq = src_device.mesh_command_queue();
    distributed::MeshCommandQueue& tgt_cq = tgt_device.mesh_command_queue();

    const CoreCoord logical_core{0, 0};
    const CoreCoord tgt_virt =
        cluster.get_virtual_coordinate_from_logical_coordinates(tgt_chip, logical_core, CoreType::WORKER);

    auto src_buf = make_l1_buffer(src_device, logical_core);
    auto recv_buf_a = make_l1_buffer(tgt_device, logical_core);
    auto recv_buf_b = make_l1_buffer(tgt_device, logical_core);
    auto result_buf = make_l1_buffer(tgt_device, logical_core);

    const uint32_t base = 0xA2AC0000u | (src_chip << 8) | tgt_chip;
    auto pattern = make_pattern(base);
    distributed::EnqueueWriteMeshBuffer(src_cq, src_buf, pattern, true);
    zero_l1(tgt_chip, tgt_virt, recv_buf_a->address());
    zero_l1(tgt_chip, tgt_virt, recv_buf_b->address());
    zero_l1(tgt_chip, tgt_virt, result_buf->address());

    const uint32_t chunk_size_a = (noc_packet_type == NOC_UNICAST_SCATTER_WRITE) ? HALF_BYTES : TEST_BYTES;
    const uint32_t chunk_words_a = (noc_packet_type == NOC_UNICAST_SCATTER_WRITE) ? HALF_WORDS : TEST_WORDS;

    // ── Sender ───────────────────────────────────────────────────────────────
    const KernelSpecName SENDER{"a2a_mcast_write_sender"};
    ProgramSpec sender_spec{
        .name = "horizon_a2a_mcast_write_sender",
        .kernels = {KernelSpec{
            .unique_id = SENDER,
            .source = OVERRIDE_KERNEL_PREFIX
            "tests/tt_metal/tt_metal/test_kernels/dataflow/horizon_a2a_mcast_write_sender.cpp",
            .num_threads = 1,
            .compiler_options = {.defines = {{"FABRIC_ALL_TO_ALL", ""}}},
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"src_l1_addr",
                      "dst_noc_x",
                      "dst_noc_y",
                      "dst_dev_id_0",
                      "dst_l1_addr_a",
                      "dst_l1_addr_b",
                      "chunk_size_a",
                      "total_size",
                      "noc_packet_type"}},
            .hw_config = DataMovementHardwareConfig{},
        }},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {SENDER}, .target_nodes = logical_core}},
    };
    Program sender_prog(src_device, sender_spec);
    ProgramRunArgs sender_run;
    sender_run.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = SENDER,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            logical_core,
            {{"src_l1_addr", src_buf->address()},
             {"dst_noc_x", static_cast<uint32_t>(tgt_virt.x)},
             {"dst_noc_y", static_cast<uint32_t>(tgt_virt.y)},
             {"dst_dev_id_0", static_cast<uint32_t>(tgt_chip)},
             {"dst_l1_addr_a", recv_buf_a->address()},
             {"dst_l1_addr_b", recv_buf_b->address()},
             {"chunk_size_a", chunk_size_a},
             {"total_size", TEST_BYTES},
             {"noc_packet_type", noc_packet_type}}),
    }};
    sender_prog.set_program_run_args(sender_run);
    distributed::MeshWorkload sender_workload;
    sender_workload.add_program(distributed::MeshCoordinateRange(src_device.shape()), std::move(sender_prog));
    distributed::EnqueueMeshWorkload(src_cq, sender_workload, true);

    // ── Checker (reuses mesh checker kernel) ─────────────────────────────────
    const KernelSpecName CHECKER{"mesh_unicast_write_checker"};
    ProgramSpec checker_spec{
        .name = "horizon_mesh_unicast_write_checker_mcast",
        .kernels = {KernelSpec{
            .unique_id = CHECKER,
            .source = OVERRIDE_KERNEL_PREFIX
            "tests/tt_metal/tt_metal/test_kernels/dataflow/horizon_mesh_unicast_write_checker.cpp",
            .num_threads = 1,
            .runtime_arg_schema =
                {.runtime_arg_names =
                     {"recv_l1_addr_a",
                      "recv_l1_addr_b",
                      "num_words",
                      "base_value",
                      "result_l1_addr",
                      "chunk_words_a",
                      "noc_packet_type"}},
            .hw_config = DataMovementHardwareConfig{},
        }},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {CHECKER}, .target_nodes = logical_core}},
    };
    Program checker_prog(tgt_device, checker_spec);
    ProgramRunArgs checker_run;
    checker_run.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = CHECKER,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            logical_core,
            {{"recv_l1_addr_a", recv_buf_a->address()},
             {"recv_l1_addr_b", recv_buf_b->address()},
             {"num_words", TEST_WORDS},
             {"base_value", base},
             {"result_l1_addr", result_buf->address()},
             {"chunk_words_a", chunk_words_a},
             {"noc_packet_type", noc_packet_type}}),
    }};
    checker_prog.set_program_run_args(checker_run);
    distributed::MeshWorkload checker_workload;
    checker_workload.add_program(distributed::MeshCoordinateRange(tgt_device.shape()), std::move(checker_prog));
    distributed::EnqueueMeshWorkload(tgt_cq, checker_workload, true);

    std::vector<uint32_t> result(1, 0);
    cluster.read_core(result.data(), sizeof(uint32_t), tt_cxy_pair(tgt_chip, tgt_virt), result_buf->address());
    EXPECT_EQ(result[0], 1u) << "a2a mcast checker failed: 0x" << std::hex << result[0];
}

// ── Unicast write ─────────────────────────────────────────────────────────────

TEST_F(HorizonA2AFabricApiFixture, HorizonX2A2AUnicastWriteStateless) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonA2AUnicastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_WRITE);
    }
}

// ── Scatter write ─────────────────────────────────────────────────────────────

TEST_F(HorizonA2AFabricApiFixture, HorizonX2A2AScatterWriteStateless) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonA2AUnicastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_SCATTER_WRITE);
    }
}

// ── Multicast unicast write ───────────────────────────────────────────────────

TEST_F(HorizonA2AFabricApiFixture, HorizonX2A2AMcastUnicastWriteStateless) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonA2AMcastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_WRITE);
    }
}

// ── Multicast scatter write ───────────────────────────────────────────────────

TEST_F(HorizonA2AFabricApiFixture, HorizonX2A2AMcastScatterWriteStateless) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonA2AMcastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_SCATTER_WRITE);
    }
}

}  // namespace CMAKE_UNIQUE_NAMESPACE
