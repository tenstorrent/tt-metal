// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Tests flat-address writes between two chips, each opened as a separate MeshDevice. A sender kernel on the source chip
// writes via flat address to the target chip's L1; a checker kernel on the target spins until the data arrives,
// verifies all words, and writes pass/fail to a result buffer. Host asserts result == 1u.

#include "common/device_fixture.hpp"
#include "context/metal_context.hpp"

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-umd/tt_device/tt_device.hpp>
#include <hostdevcommon/fabric_common.h>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

using namespace tt;
using namespace tt::tt_metal;

namespace {

constexpr uint32_t FLAT_WRITE_2DEV_WORDS = 16;
constexpr uint32_t FLAT_WRITE_2DEV_BYTES = FLAT_WRITE_2DEV_WORDS * sizeof(uint32_t);

std::shared_ptr<distributed::MeshBuffer> flat_write_2dev_l1_buffer(distributed::MeshDevice& device) {
    const ShardSpecBuffer shard_spec(
        CoreRangeSet(CoreRange({0, 0}, {0, 0})), {1, 1}, ShardOrientation::ROW_MAJOR, {1, 1}, {1, 1});
    const distributed::DeviceLocalBufferConfig local_cfg{
        .page_size = FLAT_WRITE_2DEV_BYTES,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = true,
    };
    return distributed::MeshBuffer::create(
        distributed::ReplicatedBufferConfig{.size = FLAT_WRITE_2DEV_BYTES}, local_cfg, &device);
}

bool flat_write_2dev_two_chips() {
    const auto& cluster = MetalContext::instance().get_cluster();
    bool is_horizon = cluster.arch() == tt::ARCH::QUASAR &&
                      cluster.get_soc_desc(0).get_arch_descriptor().get_ip_variant() == tt::IpVariant::HORIZON;
    return is_horizon && std::getenv("TT_METAL_SIMULATOR") != nullptr && cluster.number_of_devices() >= 2;
}
}  // namespace

// Opens chip 0 and chip 1 as separate unit MeshDevices.
// After SetUp: devices_[0] = chip 0, devices_[1] = chip 1.
class FlatWrite2DevBothChipsFixture : public QuasarMeshDeviceSingleCardFixture {
protected:
    void create_devices() override { AnyDispatchMeshDeviceSingleCardFixture::create_devices({0, 1}); }

    void SetUp() override {
        if (MetalContext::instance().get_cluster().number_of_devices() < 2) {
            GTEST_SKIP() << "needs a horizon_x2 build with both chips visible";
        }
        // The routing table the flat writes read comes from the fabric control plane, so the fixture can't rely on
        // another Horizon fixture having set the topology earlier in the process.
        auto mgd_path = (std::filesystem::path(MetalContext::instance().rtoptions().get_root_dir()) /
                         "tt_metal/fabric/mesh_graph_descriptors/horizon_x2_mesh_graph_descriptor.textproto")
                            .string();
        MetalContext::instance().set_custom_fabric_topology(
            mgd_path,
            {{tt::tt_fabric::FabricNodeId(tt::tt_fabric::MeshId{0}, 0), 0},
             {tt::tt_fabric::FabricNodeId(tt::tt_fabric::MeshId{0}, 1), 1}});
        QuasarMeshDeviceSingleCardFixture::SetUp();
    }
};

namespace {

// Sends FLAT_WRITE_2DEV_WORDS words from src_device (chip @p source) to tgt_device (chip @p target)
// via flat address, then runs a checker kernel on the target to verify. Asserts checker result == 1u.
// With @p global_exit, the kernel writes through the tile ATT's GLOBAL window, leaving its chip through
// that exit, NOC2AXI (0,2) or (1,2).
void expect_flat_write_2dev_with_checker(
    distributed::MeshDevice& src_device,
    distributed::MeshDevice& tgt_device,
    ChipId source,
    ChipId target,
    size_t access_point_index,
    bool posted,
    std::optional<uint32_t> global_exit = std::nullopt) {
    auto& cluster = MetalContext::instance().get_cluster();
    distributed::MeshCommandQueue& src_cq = src_device.mesh_command_queue(0);
    distributed::MeshCommandQueue& tgt_cq = tgt_device.mesh_command_queue(0);

    auto src_buf = flat_write_2dev_l1_buffer(src_device);
    auto recv_buf = flat_write_2dev_l1_buffer(tgt_device);
    auto result_buf = flat_write_2dev_l1_buffer(tgt_device);

    const uint32_t base_value = 0xC0DE0000u | (source << 12) | (target << 8);
    std::vector<uint32_t> pattern(FLAT_WRITE_2DEV_WORDS), zeros(FLAT_WRITE_2DEV_WORDS, 0);
    for (uint32_t i = 0; i < FLAT_WRITE_2DEV_WORDS; i++) {
        pattern[i] = base_value | i;
    }
    distributed::EnqueueWriteMeshBuffer(src_cq, src_buf, pattern, true);

    const CoreCoord tgt_core =
        cluster.get_virtual_coordinate_from_logical_coordinates(target, {0, 0}, CoreType::WORKER);
    cluster.write_core(zeros.data(), FLAT_WRITE_2DEV_BYTES, tt_cxy_pair(target, tgt_core), recv_buf->address());
    cluster.write_core(zeros.data(), FLAT_WRITE_2DEV_BYTES, tt_cxy_pair(target, tgt_core), result_buf->address());

    tt::umd::TTDevice* target_tt_device = cluster.get_driver()->get_tt_device(target);
    const std::vector<tt::umd::AccessPointId> access_points = target_tt_device->get_access_points();
    ASSERT_GT(access_points.size(), access_point_index);
    const std::optional<uint64_t> flat = target_tt_device->get_flat_address(
        access_points[access_point_index],
        tt::umd::CoreCoord(0, 0, CoreType::TENSIX, CoordSystem::LITERAL),
        tt::umd::WindowFlags::UnicastWrite,
        tt::umd::IoOrdering::Posted,
        recv_buf->address());
    ASSERT_TRUE(flat.has_value()) << "chip " << target << " has no flat address";
    const uint64_t dst = global_exit.has_value()
                             ? tt::tt_fabric::HORIZON_GLOBAL_WINDOW_COMPARE |
                                   (uint64_t{*global_exit} << tt::tt_fabric::HORIZON_GLOBAL_EXIT_SHIFT) | *flat
                             : *flat;

    // Sender kernel on source chip.
    const NodeCoord src_node{0, 0};
    const KernelSpecName SENDER{"flat_write_2dev"};
    ProgramSpec sender_spec{
        .name = "horizon_x2_flat_address_write_2_device",
        .kernels = {KernelSpec{
            .unique_id = SENDER,
            .source = OVERRIDE_KERNEL_PREFIX
            "tests/tt_metal/tt_metal/test_kernels/dataflow/horizon_x2_flat_address_write_2_device.cpp",
            .num_threads = 1,
            .runtime_arg_schema = {.runtime_arg_names = {"src", "dst_lo", "dst_hi", "size", "posted"}},
            .hw_config = DataMovementHardwareConfig{},
        }},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {SENDER}, .target_nodes = src_node}},
    };
    Program sender_prog(src_device, sender_spec);
    ProgramRunArgs sender_run_args;
    sender_run_args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = SENDER,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            src_node,
            {{"src", src_buf->address()},
             {"dst_lo", static_cast<uint32_t>(dst)},
             {"dst_hi", static_cast<uint32_t>(dst >> 32)},
             {"size", FLAT_WRITE_2DEV_BYTES},
             {"posted", posted ? 1u : 0u}}),
    }};
    sender_prog.set_program_run_args(sender_run_args);
    distributed::MeshWorkload sender_workload;
    sender_workload.add_program(distributed::MeshCoordinateRange(src_device.shape()), std::move(sender_prog));
    distributed::EnqueueMeshWorkload(src_cq, sender_workload, true);

    // Checker kernel on target chip — spins until first word arrives, verifies all words, writes 1u/fail.
    const NodeCoord tgt_node{0, 0};
    const KernelSpecName CHECKER{"flat_write_2dev_checker"};
    ProgramSpec checker_spec{
        .name = "horizon_x2_flat_address_write_2_device_checker",
        .kernels = {KernelSpec{
            .unique_id = CHECKER,
            .source = OVERRIDE_KERNEL_PREFIX
            "tests/tt_metal/tt_metal/test_kernels/dataflow/horizon_x2_flat_address_write_2_device_checker.cpp",
            .num_threads = 1,
            .runtime_arg_schema = {.runtime_arg_names = {"recv_l1_addr", "num_words", "base_value", "result_l1_addr"}},
            .hw_config = DataMovementHardwareConfig{},
        }},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {CHECKER}, .target_nodes = tgt_node}},
    };
    Program checker_prog(tgt_device, checker_spec);
    ProgramRunArgs checker_run_args;
    checker_run_args.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = CHECKER,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            tgt_node,
            {{"recv_l1_addr", recv_buf->address()},
             {"num_words", FLAT_WRITE_2DEV_WORDS},
             {"base_value", base_value},
             {"result_l1_addr", result_buf->address()}}),
    }};
    checker_prog.set_program_run_args(checker_run_args);
    distributed::MeshWorkload checker_workload;
    checker_workload.add_program(distributed::MeshCoordinateRange(tgt_device.shape()), std::move(checker_prog));
    distributed::EnqueueMeshWorkload(tgt_cq, checker_workload, true);

    std::vector<uint32_t> result(1, 0);
    cluster.read_core(result.data(), sizeof(uint32_t), tt_cxy_pair(target, tgt_core), result_buf->address());
    EXPECT_EQ(result[0], 1u) << "checker failed on chip " << target << ": 0x" << std::hex << result[0];
}

}  // namespace

TEST_F(FlatWrite2DevBothChipsFixture, HorizonX2FlatWrite2DevPosted) {
    if (!flat_write_2dev_two_chips()) {
        GTEST_SKIP() << "needs a horizon_x2 build with both chips visible";
    }
    expect_flat_write_2dev_with_checker(*devices_[0], *devices_[1], 0, 1, 0, true);
}

TEST_F(FlatWrite2DevBothChipsFixture, HorizonX2FlatWrite2DevNonPosted) {
    if (!flat_write_2dev_two_chips()) {
        GTEST_SKIP() << "needs a horizon_x2 build with both chips visible";
    }
    expect_flat_write_2dev_with_checker(*devices_[0], *devices_[1], 0, 1, 0, false);
}

// Disabled: the kernel writes chip 0's flat address as is, without the tile ATT's GLOBAL prefix, which breaks
// the rule that cross-XBAR traffic goes through GLOBAL (0x200_0000_0000 | exit << 40 | flat). Chip 0's first
// NOC2AXI sits at 0x10_..., inside the tile ATT's REMOTE window (0x10_0000_0000-0x10_FFFF_FFFF), so a
// write there stays on the sender's own NoC. The test works only by taking access point 1 (0x11_..., which
// matches no tile window), and fails on a column device (UE), which has a single access point.
// HorizonX2GlobalWindow covers chip 1 -> chip 0 through both access points.
TEST_F(FlatWrite2DevBothChipsFixture, DISABLED_HorizonX2FlatWrite2DevReversePosted) {
    if (!flat_write_2dev_two_chips()) {
        GTEST_SKIP() << "needs a horizon_x2 build with both chips visible";
    }
    expect_flat_write_2dev_with_checker(*devices_[1], *devices_[0], 1, 0, 1, true);
}

// Writes through GLOBAL: any access point of the target, the own chip's included, through either exit.
struct GlobalWriteCase {
    ChipId source;
    ChipId target;
    size_t access_point;
    uint32_t exit;
};

class FlatWrite2DevGlobalFixture : public FlatWrite2DevBothChipsFixture,
                                   public ::testing::WithParamInterface<GlobalWriteCase> {};

TEST_P(FlatWrite2DevGlobalFixture, HorizonX2GlobalWrite) {
    if (!flat_write_2dev_two_chips()) {
        GTEST_SKIP() << "needs a horizon_x2 build with both chips visible";
    }
    const GlobalWriteCase& c = GetParam();
    if (MetalContext::instance().get_cluster().get_driver()->get_tt_device(c.target)->get_access_points().size() <=
        c.access_point) {
        GTEST_SKIP() << "chip " << c.target << " has no access point " << c.access_point;
    }
    expect_flat_write_2dev_with_checker(
        *devices_[c.source], *devices_[c.target], c.source, c.target, c.access_point, /*posted=*/true, c.exit);
}

INSTANTIATE_TEST_SUITE_P(
    HorizonX2GlobalWindow,
    FlatWrite2DevGlobalFixture,
    ::testing::Values(
        GlobalWriteCase{0, 1, 0, 0},
        GlobalWriteCase{0, 1, 0, 1},
        GlobalWriteCase{0, 1, 1, 0},
        GlobalWriteCase{0, 1, 1, 1},
        GlobalWriteCase{1, 0, 0, 0},
        GlobalWriteCase{1, 0, 0, 1},
        GlobalWriteCase{1, 0, 1, 0},
        GlobalWriteCase{1, 0, 1, 1},
        GlobalWriteCase{0, 0, 0, 1},
        GlobalWriteCase{0, 0, 1, 0}),
    [](const ::testing::TestParamInfo<GlobalWriteCase>& info) {
        return "Chip" + std::to_string(info.param.source) + "ToChip" + std::to_string(info.param.target) + "Ap" +
               std::to_string(info.param.access_point) + "Exit" + std::to_string(info.param.exit);
    });
