// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// A kernel on one chip writes to another chip's Tensix L1 through that chip's flat address (UMD
// TTDevice::get_flat_address), and the host checks that it landed there and not on the writer's own chip. Needs a
// horizon_x2 run dir with both chips visible (TT_VISIBLE_DEVICES unset), TT_UMD_NOC_ATT=horizon_x2,
// TT_METAL_NOC_ATT=horizon_2x3, and ATT tables with the cross-chip tile routes (tt-umd-simulators
// emu/horizon_x2/horizon_x2_att.yaml).

#include "common/device_fixture.hpp"
#include "context/metal_context.hpp"

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include <tt-metalium/experimental/fabric/fabric.hpp>
#include <tt-umd/tt_device/tt_device.hpp>

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <vector>

#ifndef OVERRIDE_KERNEL_PREFIX
#define OVERRIDE_KERNEL_PREFIX ""
#endif

using namespace tt;
using namespace tt::tt_metal;

namespace {

constexpr uint32_t FLAT_WRITE_WORDS = 16;
constexpr uint32_t FLAT_WRITE_BYTES = FLAT_WRITE_WORDS * sizeof(uint32_t);

std::shared_ptr<distributed::MeshBuffer> flat_write_l1_buffer(distributed::MeshDevice& device) {
    const ShardSpecBuffer shard_spec(CoreRangeSet(CoreRange({0, 0}, {0, 0})), {1, 1}, ShardOrientation::ROW_MAJOR,
                                     {1, 1}, {1, 1});
    const distributed::DeviceLocalBufferConfig local_cfg{
        .page_size = FLAT_WRITE_BYTES,
        .buffer_type = BufferType::L1,
        .sharding_args = BufferShardingArgs(shard_spec, TensorMemoryLayout::HEIGHT_SHARDED),
        .bottom_up = true,
    };
    return distributed::MeshBuffer::create(distributed::ReplicatedBufferConfig{.size = FLAT_WRITE_BYTES}, local_cfg, &device);
}

// A kernel on @p device's (chip @p source) Tensix (0,0) writes a pattern to Tensix (0,0) of chip
// @p target, at the offset of a guard buffer, through the target's access point @p access_point_index.
void expect_flat_write_lands(
    distributed::MeshDevice& device, ChipId source, ChipId target, size_t access_point_index, bool posted) {
    auto& cluster = MetalContext::instance().get_cluster();
    distributed::MeshCommandQueue& cq = device.mesh_command_queue(0);

    auto src = flat_write_l1_buffer(device);
    auto guard = flat_write_l1_buffer(device);
    std::vector<uint32_t> pattern(FLAT_WRITE_WORDS), zeros(FLAT_WRITE_WORDS, 0), before(FLAT_WRITE_WORDS, 0xDEADBEEF);
    for (uint32_t i = 0; i < FLAT_WRITE_WORDS; i++) {
        pattern[i] = 0xC0DE0000 | (source << 12) | (target << 8) | i;
    }
    distributed::EnqueueWriteMeshBuffer(cq, src, pattern, true);
    distributed::EnqueueWriteMeshBuffer(cq, guard, zeros, true);

    const uint64_t offset = guard->address();
    const CoreCoord target_core = cluster.get_virtual_coordinate_from_logical_coordinates(target, {0, 0}, CoreType::WORKER);
    cluster.write_core(before.data(), FLAT_WRITE_BYTES, tt_cxy_pair(target, target_core), offset);
    std::vector<uint32_t> readback(FLAT_WRITE_WORDS);
    cluster.read_core(readback.data(), FLAT_WRITE_BYTES, tt_cxy_pair(target, target_core), offset);
    ASSERT_EQ(readback, before) << "host can't pre-clear chip " << target;

    tt::umd::TTDevice* target_device = cluster.get_driver()->get_tt_device(target);
    const std::vector<tt::umd::AccessPointId> access_points = target_device->get_access_points();
    ASSERT_GT(access_points.size(), access_point_index);
    const std::optional<uint64_t> flat = target_device->get_flat_address(
        access_points[access_point_index],
        tt::umd::CoreCoord(0, 0, CoreType::TENSIX, CoordSystem::LITERAL),
        tt::umd::WindowFlags::UnicastWrite,
        tt::umd::IoOrdering::Posted,
        offset);
    ASSERT_TRUE(flat.has_value()) << "chip " << target << " has no flat address";

    const NodeCoord node{0, 0};
    const KernelSpecName KERNEL{"flat_write"};
    ProgramSpec spec{
        .name = "horizon_x2_flat_address_write",
        .kernels = {KernelSpec{
            .unique_id = KERNEL,
            .source = OVERRIDE_KERNEL_PREFIX
            "tests/tt_metal/tt_metal/test_kernels/dataflow/horizon_x2_flat_address_write.cpp",
            .num_threads = 1,
            .runtime_arg_schema = {.runtime_arg_names = {"src", "dst_lo", "dst_hi", "size", "posted"}},
            .hw_config = DataMovementHardwareConfig{},
        }},
        .work_units = {WorkUnitSpec{.name = "main", .kernels = {KERNEL}, .target_nodes = node}},
    };
    Program program(device, spec);
    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = KERNEL,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(
            node,
            {{"src", src->address()},
             {"dst_lo", static_cast<uint32_t>(*flat)},
             {"dst_hi", static_cast<uint32_t>(*flat >> 32)},
             {"size", FLAT_WRITE_BYTES},
             {"posted", posted ? 1u : 0u}}),
    }};
    program.set_program_run_args(params);
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(device.shape()), std::move(program));
    distributed::EnqueueMeshWorkload(cq, workload, true);

    // A posted write may still be in flight when the kernel ends: poll briefly.
    for (int attempt = 0; attempt < 20; attempt++) {
        cluster.read_core(readback.data(), FLAT_WRITE_BYTES, tt_cxy_pair(target, target_core), offset);
        if (readback == pattern) {
            break;
        }
    }
    EXPECT_EQ(readback, pattern) << "the write did not land on chip " << target;

    std::vector<uint32_t> local;
    distributed::EnqueueReadMeshBuffer(cq, local, guard, true);
    EXPECT_EQ(local, zeros) << "the write landed on chip " << source << " itself";
}

bool flat_write_two_chips() {
    const auto& cluster = MetalContext::instance().get_cluster();
    bool is_horizon = cluster.arch() == tt::ARCH::QUASAR &&
                      cluster.get_soc_desc(0).get_arch_descriptor().get_ip_variant() == tt::IpVariant::HORIZON;
    return is_horizon && std::getenv("TT_METAL_SIMULATOR") != nullptr && cluster.number_of_devices() >= 2;
}
}  // namespace

// Sets the horizon_x2 chip mapping so get_fabric_node_id_from_physical_chip_id resolves
// chips 0 and 1. Required because Horizon x2 has no Ethernet links and auto-discovery
// maps nothing. Does NOT set FABRIC_1D — flat-address writes bypass the fabric router.
class HorizonX2FlatWriteFixture : public QuasarMeshDeviceSingleCardFixture {
protected:
    void SetUp() override {
        if (tt::get_arch_from_string(tt::test_utils::get_umd_arch_name()) != tt::ARCH::QUASAR) {
            GTEST_SKIP() << "Not a Quasar device";
        }
        if (!flat_write_two_chips()) {
            GTEST_SKIP() << "needs a horizon_x2 build with both chips visible";
        }
        auto mgd_path = (std::filesystem::path(MetalContext::instance().rtoptions().get_root_dir()) /
                         "tt_metal/fabric/mesh_graph_descriptors/horizon_x2_mesh_graph_descriptor.textproto")
                            .string();
        MetalContext::instance().set_custom_fabric_topology(
            mgd_path,
            {{tt::tt_fabric::FabricNodeId(tt::tt_fabric::MeshId{0}, 0), 0},
             {tt::tt_fabric::FabricNodeId(tt::tt_fabric::MeshId{0}, 1), 1}});
        // With fabric disabled, setting the topology does not rebuild a control plane that already exists.
        MetalContext::instance().initialize_control_plane();
        QuasarMeshDeviceSingleCardFixture::SetUp();
    }

    void TearDown() override {
        for (auto& device : devices_) {
            device->close();
        }
        id_to_device_.clear();
        devices_.clear();
        QuasarMeshDeviceSingleCardFixture::TearDown();
        MetalContext::instance().set_default_fabric_topology();
    }
};

// Opens chip 1 instead of chip 0, for the reverse direction.
class HorizonX2Chip1Fixture : public QuasarMeshDeviceSingleCardFixture {
protected:
    void create_devices() override { AnyDispatchMeshDeviceSingleCardFixture::create_devices({1}); }

    void SetUp() override {
        if (tt::get_arch_from_string(tt::test_utils::get_umd_arch_name()) != tt::ARCH::QUASAR) {
            GTEST_SKIP() << "Not a Quasar device";
        }
        if (MetalContext::instance().get_cluster().number_of_devices() < 2) {
            GTEST_SKIP() << "needs a horizon_x2 build with both chips visible";
        }
        auto mgd_path = (std::filesystem::path(MetalContext::instance().rtoptions().get_root_dir()) /
                         "tt_metal/fabric/mesh_graph_descriptors/horizon_x2_mesh_graph_descriptor.textproto")
                            .string();
        MetalContext::instance().set_custom_fabric_topology(
            mgd_path,
            {{tt::tt_fabric::FabricNodeId(tt::tt_fabric::MeshId{0}, 0), 0},
             {tt::tt_fabric::FabricNodeId(tt::tt_fabric::MeshId{0}, 1), 1}});
        // With fabric disabled, setting the topology does not rebuild a control plane that already exists.
        MetalContext::instance().initialize_control_plane();
        QuasarMeshDeviceSingleCardFixture::SetUp();
    }

    void TearDown() override {
        for (auto& device : devices_) {
            device->close();
        }
        id_to_device_.clear();
        devices_.clear();
        QuasarMeshDeviceSingleCardFixture::TearDown();
        MetalContext::instance().set_default_fabric_topology();
    }
};

// Chip 1's first access point is its NOC2AXI 0, at 0x20_...
TEST_F(HorizonX2FlatWriteFixture, HorizonX2FlatWritePosted) { expect_flat_write_lands(*devices_[0], 0, 1, 0, true); }

TEST_F(HorizonX2FlatWriteFixture, HorizonX2FlatWriteNonPosted) {
    expect_flat_write_lands(*devices_[0], 0, 1, 0, false);
}

// Chip 0's second access point, its NOC2AXI 1 at 0x11_...: chip 1's kernels can't use 0x10_..., which
// is tt-metal's own REMOTE window.
TEST_F(HorizonX2Chip1Fixture, HorizonX2FlatWriteReversePosted) {
    if (!flat_write_two_chips()) {
        GTEST_SKIP() << "needs a horizon_x2 build with both chips visible";
    }
    expect_flat_write_lands(*devices_[0], 1, 0, 1, true);
}
