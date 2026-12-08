// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0

// Horizon x2 mesh fabric API tests — unified common helpers.
// All tests run under FABRIC_ALL_TO_ALL (the Horizon mesh fabric topology).
// Uses sender + checker kernel pattern matching NightlyFabric2DFixture.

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

class HorizonX2MeshFabricApiFixture : public QuasarMeshDeviceSingleCardFixture {
protected:
    void create_devices() override { AnyDispatchMeshDeviceSingleCardFixture::create_devices({0, 1}); }

    void SetUp() override {
        if (std::getenv("TT_METAL_SIMULATOR") == nullptr ||
            MetalContext::instance().get_cluster().number_of_devices() < 2) {
            GTEST_SKIP() << "needs horizon_x2 emulator with both chips visible";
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

    void TearDown() override { QuasarMeshDeviceSingleCardFixture::TearDown(); }
};

namespace {

constexpr uint32_t TEST_WORDS = 16;
constexpr uint32_t TEST_BYTES = TEST_WORDS * sizeof(uint32_t);
constexpr uint32_t HALF_WORDS = TEST_WORDS / 2;
constexpr uint32_t HALF_BYTES = HALF_WORDS * sizeof(uint32_t);

constexpr uint32_t NOC_UNICAST_WRITE = 0u;
constexpr uint32_t NOC_UNICAST_SCATTER_WRITE = 4u;

std::shared_ptr<distributed::MeshBuffer> make_l1_buffer(
    distributed::MeshDevice& device, const CoreCoord& core = CoreCoord{0, 0}, bool bottom_up = true) {
    const ShardSpecBuffer shard_spec(
        CoreRangeSet(CoreRange(core, core)), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});
    const distributed::DeviceLocalBufferConfig local_cfg{
        .page_size = TEST_BYTES,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = bottom_up,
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
// HorizonFabricUnicastCommon
//
// Unified helper for unicast write and scatter write tests.
// noc_packet_type: 0 = NOC_UNICAST_WRITE, 4 = NOC_UNICAST_SCATTER_WRITE.
// with_state: false = stateless API, true = set_state + with_state.
// recv_in_upper_l1: the first receive buffer sits above the target L1's first 1 MB.
//
// Two-kernel pattern: sender runs blocking on src_device, then checker runs
// blocking on tgt_device. Host reads result_buf to confirm pass.
// ─────────────────────────────────────────────────────────────────────────────
void HorizonFabricUnicastCommon(
    distributed::MeshDevice& src_device,
    distributed::MeshDevice& tgt_device,
    ChipId src_chip,
    ChipId tgt_chip,
    uint32_t noc_packet_type,
    bool with_state,
    bool recv_in_upper_l1 = false) {
    auto& cluster = MetalContext::instance().get_cluster();
    distributed::MeshCommandQueue& src_cq = src_device.mesh_command_queue();
    distributed::MeshCommandQueue& tgt_cq = tgt_device.mesh_command_queue();

    const CoreCoord logical_core{0, 0};
    const CoreCoord tgt_virt =
        cluster.get_virtual_coordinate_from_logical_coordinates(tgt_chip, logical_core, CoreType::WORKER);

    auto src_buf = make_l1_buffer(src_device, logical_core);
    // Top-down allocation puts the receive buffer at the top of L1.
    auto recv_buf_a = make_l1_buffer(tgt_device, logical_core, /*bottom_up=*/!recv_in_upper_l1);
    if (recv_in_upper_l1) {
        ASSERT_GE(recv_buf_a->address(), 1u << 20) << "the receive buffer must sit above L1's first 1 MB";
    }
    auto recv_buf_b = make_l1_buffer(tgt_device, logical_core);
    auto result_buf = make_l1_buffer(tgt_device, logical_core);

    const uint32_t base = 0xC0FE0000u | (src_chip << 8) | tgt_chip;
    auto pattern = make_pattern(base);
    distributed::EnqueueWriteMeshBuffer(src_cq, src_buf, pattern, true);
    zero_l1(tgt_chip, tgt_virt, recv_buf_a->address());
    zero_l1(tgt_chip, tgt_virt, recv_buf_b->address());
    zero_l1(tgt_chip, tgt_virt, result_buf->address());

    const uint32_t chunk_size_a = (noc_packet_type == NOC_UNICAST_SCATTER_WRITE) ? HALF_BYTES : TEST_BYTES;
    const uint32_t chunk_words_a = (noc_packet_type == NOC_UNICAST_SCATTER_WRITE) ? HALF_WORDS : TEST_WORDS;

    // ── Sender ───────────────────────────────────────────────────────────────
    const KernelSpecName SENDER{"mesh_unicast_write_sender"};
    ProgramSpec sender_spec{
        .name = "horizon_mesh_unicast_write_sender",
        .kernels = {KernelSpec{
            .unique_id = SENDER,
            .source = OVERRIDE_KERNEL_PREFIX
            "tests/tt_metal/tt_metal/test_kernels/dataflow/horizon_mesh_unicast_write_sender.cpp",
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
                      "noc_packet_type",
                      "with_state"}},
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
             {"noc_packet_type", noc_packet_type},
             {"with_state", static_cast<uint32_t>(with_state)}}),
    }};
    sender_prog.set_program_run_args(sender_run);
    distributed::MeshWorkload sender_workload;
    sender_workload.add_program(distributed::MeshCoordinateRange(src_device.shape()), std::move(sender_prog));
    distributed::EnqueueMeshWorkload(src_cq, sender_workload, true);

    // ── Checker ──────────────────────────────────────────────────────────────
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
    EXPECT_EQ(result[0], 1u) << "checker failed: 0x" << std::hex << result[0];
}

// ─────────────────────────────────────────────────────────────────────────────
// HorizonConnectionManagerCommon
//
// Unified CM helper for unicast and scatter write, stateless and stateful.
// noc_pkt_type: 0 = NOC_UNICAST_WRITE, 4 = NOC_UNICAST_SCATTER_WRITE.
// with_state:   false = stateless, true = set_state + with_state.
//
// Allocates 4 recv bufs (a_0, b_0, a_1, b_1). For unicast, b_N is zeroed but
// unused by the sender. Runs checker twice — once per CM slot.
// ─────────────────────────────────────────────────────────────────────────────
void HorizonConnectionManagerCommon(
    distributed::MeshDevice& src_device,
    distributed::MeshDevice& tgt_device,
    ChipId tgt_chip,
    uint32_t noc_pkt_type,
    bool with_state) {
    auto& cluster = MetalContext::instance().get_cluster();
    distributed::MeshCommandQueue& src_cq = src_device.mesh_command_queue();
    distributed::MeshCommandQueue& tgt_cq = tgt_device.mesh_command_queue();

    const CoreCoord logical_core{0, 0};
    const CoreCoord tgt_virt =
        cluster.get_virtual_coordinate_from_logical_coordinates(tgt_chip, logical_core, CoreType::WORKER);

    bool is_scatter = (noc_pkt_type == NOC_UNICAST_SCATTER_WRITE);
    uint32_t chunk_size_a = is_scatter ? HALF_BYTES : TEST_BYTES;
    uint32_t chunk_words_a = is_scatter ? HALF_WORDS : TEST_WORDS;

    auto src_buf = make_l1_buffer(src_device, logical_core);
    auto recv_buf_a_0 = make_l1_buffer(tgt_device, logical_core);
    auto recv_buf_b_0 = make_l1_buffer(tgt_device, logical_core);
    auto recv_buf_a_1 = make_l1_buffer(tgt_device, logical_core);
    auto recv_buf_b_1 = make_l1_buffer(tgt_device, logical_core);
    auto result_buf_0 = make_l1_buffer(tgt_device, logical_core);
    auto result_buf_1 = make_l1_buffer(tgt_device, logical_core);

    const uint32_t base = 0xC0FE0100u;
    auto pattern = make_pattern(base);
    distributed::EnqueueWriteMeshBuffer(src_cq, src_buf, pattern, true);
    zero_l1(tgt_chip, tgt_virt, recv_buf_a_0->address());
    zero_l1(tgt_chip, tgt_virt, recv_buf_b_0->address());
    zero_l1(tgt_chip, tgt_virt, recv_buf_a_1->address());
    zero_l1(tgt_chip, tgt_virt, recv_buf_b_1->address());
    zero_l1(tgt_chip, tgt_virt, result_buf_0->address());
    zero_l1(tgt_chip, tgt_virt, result_buf_1->address());

    // ── Sender ───────────────────────────────────────────────────────────────
    // For unicast, dst_l1_addr_b_N is passed but unused by the kernel.
    std::vector<uint32_t> sender_rt_args = {
        src_buf->address(),
        static_cast<uint32_t>(tgt_virt.x),
        static_cast<uint32_t>(tgt_virt.y),
        recv_buf_a_0->address(),
        is_scatter ? recv_buf_b_0->address() : recv_buf_a_0->address(),
        recv_buf_a_1->address(),
        is_scatter ? recv_buf_b_1->address() : recv_buf_a_1->address(),
        chunk_size_a,
        TEST_BYTES,
        noc_pkt_type,
        static_cast<uint32_t>(with_state),
    };

    auto dst_node = tt::tt_fabric::FabricNodeId(tt::tt_fabric::MeshId{0}, tgt_chip);

    const KernelSpecName SENDER{"mesh_cm_sender"};
    KernelSpec sender_kernel_spec{
        .unique_id = SENDER,
        .source = OVERRIDE_KERNEL_PREFIX
        "tests/tt_metal/tt_metal/test_kernels/dataflow/"
        "horizon_mesh_connection_manager_unicast_write_sender.cpp",
        .num_threads = 1,
        .compiler_options = {.defines = {{"FABRIC_ALL_TO_ALL", ""}}},
        .runtime_arg_schema =
            {.runtime_arg_names =
                 {"src_l1_addr",
                  "dst_noc_x",
                  "dst_noc_y",
                  "dst_l1_addr_a_0",
                  "dst_l1_addr_b_0",
                  "dst_l1_addr_a_1",
                  "dst_l1_addr_b_1",
                  "chunk_size_a",
                  "total_size",
                  "noc_pkt_type",
                  "with_state"}},
        .hw_config = DataMovementHardwareConfig{},
    };

    using tt::tt_metal::experimental::Fabric2DTargets;
    using tt::tt_metal::experimental::FabricConnectionBinding;
    using tt::tt_metal::experimental::FabricConnectionsSpec;
    using tt::tt_metal::experimental::FabricConnectionsSpecName;
    const FabricConnectionsSpecName CM_CONN_NAME{"cm_conn"};
    sender_kernel_spec.advanced_options.fabric_connection_bindings = {
        FabricConnectionBinding{.fabric_connections_spec_name = CM_CONN_NAME, .accessor_name = "conn"}};

    FabricConnectionsSpec cm_conn{
        .unique_id = CM_CONN_NAME, .targets = Fabric2DTargets{dst_node, dst_node}, .links = {{logical_core, 0}}};

    ProgramSpec sender_spec{
        .name = "horizon_mesh_cm_write",
        .kernels = {std::move(sender_kernel_spec)},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {SENDER}, .target_nodes = logical_core}},
    };
    sender_spec.advanced_options.fabric_connections = {std::move(cm_conn)};
    Program sender_prog(src_device, sender_spec);
    ProgramRunArgs sender_run;
    sender_run.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = SENDER,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            logical_core,
            {{"src_l1_addr", sender_rt_args[0]},
             {"dst_noc_x", sender_rt_args[1]},
             {"dst_noc_y", sender_rt_args[2]},
             {"dst_l1_addr_a_0", sender_rt_args[3]},
             {"dst_l1_addr_b_0", sender_rt_args[4]},
             {"dst_l1_addr_a_1", sender_rt_args[5]},
             {"dst_l1_addr_b_1", sender_rt_args[6]},
             {"chunk_size_a", sender_rt_args[7]},
             {"total_size", sender_rt_args[8]},
             {"noc_pkt_type", sender_rt_args[9]},
             {"with_state", sender_rt_args[10]}}),
    }};
    sender_prog.set_program_run_args(sender_run);
    distributed::MeshWorkload sender_workload;
    sender_workload.add_program(distributed::MeshCoordinateRange(src_device.shape()), std::move(sender_prog));
    distributed::EnqueueMeshWorkload(src_cq, sender_workload, true);

    // ── Checker (reused for both CM slots) ───────────────────────────────────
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

    auto run_checker = [&](uint32_t recv_addr_a, uint32_t recv_addr_b, uint32_t result_addr) {
        Program prog(tgt_device, checker_spec);
        ProgramRunArgs run;
        run.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
            .kernel = CHECKER,
            .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                logical_core,
                {{"recv_l1_addr_a", recv_addr_a},
                 {"recv_l1_addr_b", recv_addr_b},
                 {"num_words", TEST_WORDS},
                 {"base_value", base},
                 {"result_l1_addr", result_addr},
                 {"chunk_words_a", chunk_words_a},
                 {"noc_packet_type", noc_pkt_type}}),
        }};
        prog.set_program_run_args(run);
        distributed::MeshWorkload wl;
        wl.add_program(distributed::MeshCoordinateRange(tgt_device.shape()), std::move(prog));
        distributed::EnqueueMeshWorkload(tgt_cq, wl, true);
    };

    // For unicast, recv_b_N == recv_a_N (checker ignores recv_b for NOC_UNICAST_WRITE).
    uint32_t check_b_0 = is_scatter ? recv_buf_b_0->address() : recv_buf_a_0->address();
    uint32_t check_b_1 = is_scatter ? recv_buf_b_1->address() : recv_buf_a_1->address();
    run_checker(recv_buf_a_0->address(), check_b_0, result_buf_0->address());
    run_checker(recv_buf_a_1->address(), check_b_1, result_buf_1->address());

    std::vector<uint32_t> r0(1, 0), r1(1, 0);
    cluster.read_core(r0.data(), sizeof(uint32_t), tt_cxy_pair(tgt_chip, tgt_virt), result_buf_0->address());
    cluster.read_core(r1.data(), sizeof(uint32_t), tt_cxy_pair(tgt_chip, tgt_virt), result_buf_1->address());
    EXPECT_EQ(r0[0], 1u) << "CM checker slot0 failed: 0x" << std::hex << r0[0];
    EXPECT_EQ(r1[0], 1u) << "CM checker slot1 failed: 0x" << std::hex << r1[0];
}

// ─────────────────────────────────────────────────────────────────────────────
// HorizonFabricMcastCommon
//
// Mcast helper for unicast and scatter write tests.
// Sets mcast_e=1 for D0->D1, mcast_w=1 for D1->D0.
// noc_packet_type: 0 = NOC_UNICAST_WRITE, 4 = NOC_UNICAST_SCATTER_WRITE.
// with_state: false = stateless API, true = set_state + with_state.
// ─────────────────────────────────────────────────────────────────────────────
void HorizonFabricMcastCommon(
    distributed::MeshDevice& src_device,
    distributed::MeshDevice& tgt_device,
    ChipId src_chip,
    ChipId tgt_chip,
    uint32_t noc_packet_type,
    bool with_state) {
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

    const uint32_t base = 0xC0FE0200u | (src_chip << 8) | tgt_chip;
    auto pattern = make_pattern(base);
    distributed::EnqueueWriteMeshBuffer(src_cq, src_buf, pattern, true);
    zero_l1(tgt_chip, tgt_virt, recv_buf_a->address());
    zero_l1(tgt_chip, tgt_virt, recv_buf_b->address());
    zero_l1(tgt_chip, tgt_virt, result_buf->address());

    const uint32_t chunk_size_a = (noc_packet_type == NOC_UNICAST_SCATTER_WRITE) ? HALF_BYTES : TEST_BYTES;
    const uint32_t chunk_words_a = (noc_packet_type == NOC_UNICAST_SCATTER_WRITE) ? HALF_WORDS : TEST_WORDS;

    const uint32_t mcast_e = (tgt_chip > src_chip) ? 1u : 0u;
    const uint32_t mcast_w = (tgt_chip < src_chip) ? 1u : 0u;

    // ── Sender ───────────────────────────────────────────────────────────────
    const KernelSpecName SENDER{"mesh_mcast_write_sender"};
    ProgramSpec sender_spec{
        .name = "horizon_mesh_mcast_write_sender",
        .kernels = {KernelSpec{
            .unique_id = SENDER,
            .source = OVERRIDE_KERNEL_PREFIX
            "tests/tt_metal/tt_metal/test_kernels/dataflow/horizon_mesh_mcast_write_sender.cpp",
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
                      "noc_packet_type",
                      "with_state",
                      "mcast_e",
                      "mcast_w",
                      "mcast_n",
                      "mcast_s"}},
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
             {"noc_packet_type", noc_packet_type},
             {"with_state", static_cast<uint32_t>(with_state)},
             {"mcast_e", mcast_e},
             {"mcast_w", mcast_w},
             {"mcast_n", 0u},
             {"mcast_s", 0u}}),
    }};
    sender_prog.set_program_run_args(sender_run);
    distributed::MeshWorkload sender_workload;
    sender_workload.add_program(distributed::MeshCoordinateRange(src_device.shape()), std::move(sender_prog));
    distributed::EnqueueMeshWorkload(src_cq, sender_workload, true);

    // ── Checker ──────────────────────────────────────────────────────────────
    const KernelSpecName CHECKER{"mesh_mcast_write_checker"};
    ProgramSpec checker_spec{
        .name = "horizon_mesh_mcast_write_checker",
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
    EXPECT_EQ(result[0], 1u) << "mcast checker failed: 0x" << std::hex << result[0];
}
// ─────────────────────────────────────────────────────────────────────────────
// HorizonFabricAtomicIncCommon
//
// Adds ATOMIC_INC_VALUE to a word of the target core's L1 ATOMIC_INC_COUNT times through
// fabric_unicast_noc_unicast_atomic_inc(), then expects the word to hold their sum.
// ─────────────────────────────────────────────────────────────────────────────
constexpr uint32_t ATOMIC_INC_COUNT = 4;
constexpr uint32_t ATOMIC_INC_VALUE = 3;

void HorizonFabricAtomicIncCommon(
    distributed::MeshDevice& src_device,
    distributed::MeshDevice& tgt_device,
    ChipId src_chip,
    ChipId tgt_chip,
    const CoreCoord& src_logical_core = CoreCoord{0, 0}) {
    auto& cluster = MetalContext::instance().get_cluster();
    const CoreCoord tgt_logical_core{0, 0};
    const CoreCoord tgt_virt =
        cluster.get_virtual_coordinate_from_logical_coordinates(tgt_chip, tgt_logical_core, CoreType::WORKER);
    auto counter_buf = make_l1_buffer(tgt_device, tgt_logical_core);
    zero_l1(tgt_chip, tgt_virt, counter_buf->address());

    const KernelSpecName SENDER{"fabric_unicast_atomic_inc_sender"};
    ProgramSpec sender_spec{
        .name = "horizon_fabric_unicast_atomic_inc_sender",
        .kernels = {KernelSpec{
            .unique_id = SENDER,
            .source = OVERRIDE_KERNEL_PREFIX
            "tests/tt_metal/tt_metal/test_kernels/dataflow/horizon_fabric_unicast_atomic_inc_sender.cpp",
            .num_threads = 1,
            .runtime_arg_schema =
                {.runtime_arg_names = {"dst_l1_addr", "dst_noc_x", "dst_noc_y", "dst_dev_id", "count", "value"}},
            .hw_config = DataMovementHardwareConfig{},
        }},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {SENDER}, .target_nodes = src_logical_core}},
    };
    Program sender_prog(src_device, sender_spec);
    ProgramRunArgs sender_run;
    sender_run.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = SENDER,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            src_logical_core,
            {{"dst_l1_addr", counter_buf->address()},
             {"dst_noc_x", static_cast<uint32_t>(tgt_virt.x)},
             {"dst_noc_y", static_cast<uint32_t>(tgt_virt.y)},
             {"dst_dev_id", static_cast<uint32_t>(tgt_chip)},
             {"count", ATOMIC_INC_COUNT},
             {"value", ATOMIC_INC_VALUE}}),
    }};
    sender_prog.set_program_run_args(sender_run);
    distributed::MeshWorkload sender_workload;
    sender_workload.add_program(distributed::MeshCoordinateRange(src_device.shape()), std::move(sender_prog));
    distributed::EnqueueMeshWorkload(src_device.mesh_command_queue(), sender_workload, true);

    std::vector<uint32_t> counter(1, 0);
    cluster.read_core(counter.data(), sizeof(uint32_t), tt_cxy_pair(tgt_chip, tgt_virt), counter_buf->address());
    EXPECT_EQ(counter[0], 12u) << "on chip " << tgt_chip;
}

}  // namespace

// ── Unicast write ─────────────────────────────────────────────────────────────

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshUnicastWriteStateless) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonFabricUnicastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_WRITE, false);
    }
}

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshUnicastWriteStateful) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonFabricUnicastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_WRITE, true);
    }
}

// A tile's whole L1 sits behind its slot of flat addresses, not only the first 1 MB.
TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshUnicastWriteUpperL1) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonFabricUnicastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_WRITE, false, true);
    }
}

// ── Scatter write ─────────────────────────────────────────────────────────────

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshScatterWriteStateless) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonFabricUnicastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_SCATTER_WRITE, false);
    }
}

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshScatterWriteStateful) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonFabricUnicastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_SCATTER_WRITE, true);
    }
}

// ── Connection Manager ────────────────────────────────────────────────────────

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshConnectionManagerUnicastWrite) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonConnectionManagerCommon(*devices_[src], *devices_[dst], dst, NOC_UNICAST_WRITE, false);
    }
}

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshConnectionManagerUnicastWriteStateful) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonConnectionManagerCommon(*devices_[src], *devices_[dst], dst, NOC_UNICAST_WRITE, true);
    }
}

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshConnectionManagerScatterWriteStateless) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonConnectionManagerCommon(*devices_[src], *devices_[dst], dst, NOC_UNICAST_SCATTER_WRITE, false);
    }
}

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshConnectionManagerScatterWriteStateful) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonConnectionManagerCommon(*devices_[src], *devices_[dst], dst, NOC_UNICAST_SCATTER_WRITE, true);
    }
}

// ── Multicast write ───────────────────────────────────────────────────────────

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshMcastUnicastWriteStateless) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonFabricMcastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_WRITE, false);
    }
}

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshMcastUnicastWriteStateful) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonFabricMcastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_WRITE, true);
    }
}

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshMcastScatterWriteStateless) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonFabricMcastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_SCATTER_WRITE, false);
    }
}

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshMcastScatterWriteStateful) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonFabricMcastCommon(*devices_[src], *devices_[dst], src, dst, NOC_UNICAST_SCATTER_WRITE, true);
    }
}

// ── Atomic increment ──────────────────────────────────────────────────────────

TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshAtomicInc) {
    for (auto [src, dst] : {std::pair{0, 1}, std::pair{1, 0}}) {
        HorizonFabricAtomicIncCommon(*devices_[src], *devices_[dst], src, dst);
    }
}

// On the sender's own device the NoC increments the word itself, from another core.
TEST_F(HorizonX2MeshFabricApiFixture, HorizonX2MeshAtomicIncOwnDevice) {
    if (devices_[0]->compute_with_storage_grid_size().x < 2) {
        GTEST_SKIP() << "needs a second core on the device; a column device has one";
    }
    HorizonFabricAtomicIncCommon(*devices_[0], *devices_[0], 0, 0, CoreCoord{1, 0});
}
