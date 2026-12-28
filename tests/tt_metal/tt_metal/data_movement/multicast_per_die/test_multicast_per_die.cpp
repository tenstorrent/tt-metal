// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// One sender multicasts a buffer and then a flag down a worker column. On a Quasar package of several dies (QSR3.A2)
// the column spans dies, and the NOC API splits each multicast per die; every receiver must still get both.
// The sender sits at logical row first_row and multicasts to rows first_row..7 of column 0.

#include "device_fixture.hpp"
#include "dm_common.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "context/metal_context.hpp"

namespace tt::tt_metal {
namespace {

void run_column_multicast(distributed::MeshDevice& mesh_device, bool loopback, bool linked, uint32_t first_row = 0) {
    constexpr uint32_t rows = 8, size = 2048;
    if (mesh_device.compute_with_storage_grid_size().y < rows) {
        GTEST_SKIP() << "Needs a worker column of " << rows << " rows";
    }
    // L1: the sender's buffer at base, received at base + size; the flag, then the sender's flag source 16 B on.
    const uint32_t base = MetalContext::instance().hal().get_dev_addr(
        HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    const uint32_t flag_addr = base + (2 * size);
    const CoreCoord first{0, first_row}, last{0, rows - 1};
    const CoreCoord start = mesh_device.worker_core_from_logical_core(first);
    const CoreCoord end = mesh_device.worker_core_from_logical_core(last);

    std::vector<uint32_t> data(size / sizeof(uint32_t)), zeros(data.size(), 0), flags{0, 0, 0, 0, 1};
    std::iota(data.begin(), data.end(), 0x5000);
    for (uint32_t y = first_row; y < rows; y++) {
        slow_dispatch::WriteToL1(mesh_device, CoreCoord{0, y}, base + size, zeros);
        slow_dispatch::WriteToL1(mesh_device, CoreCoord{0, y}, flag_addr, flags);
    }
    slow_dispatch::WriteToL1(mesh_device, first, base, data);

    const std::string dir = "tests/tt_metal/tt_metal/data_movement/multicast_per_die/kernels/";
    KernelSpec sender{
        .unique_id = KernelSpecName{"sender"},
        .source = dir + "sender.cpp",
        .compile_time_args =
            {{"loopback", loopback},
             {"linked", linked},
             {"num_dests", loopback ? rows - first_row : rows - first_row - 1},
             {"base", base},
             {"size", size},
             {"flag_addr", flag_addr},
             {"start_x", start.x},
             {"start_y", start.y},
             {"end_x", end.x},
             {"end_y", end.y}},
        .hw_config = DataMovementHardwareConfig{}};
    KernelSpec receiver{
        .unique_id = KernelSpecName{"receiver"},
        .source = dir + "receiver.cpp",
        .compile_time_args = {{"flag_addr", flag_addr}},
        .hw_config = DataMovementHardwareConfig{}};
    ProgramSpec spec{
        .name = "multicast_per_die",
        .kernels = {sender, receiver},
        .work_units = {
            WorkUnitSpec{.name = "sender", .kernels = {sender.unique_id}, .target_nodes = NodeCoord{0, first_row}},
            WorkUnitSpec{
                .name = "receivers",
                .kernels = {receiver.unique_id},
                .target_nodes = CoreRange({0, first_row + 1}, last)}}};
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device.shape()), Program(mesh_device, spec));
    distributed::EnqueueMeshWorkload(mesh_device.mesh_command_queue(0), workload, true);

    for (uint32_t y = loopback ? first_row : first_row + 1; y < rows; y++) {
        std::vector<uint32_t> got;
        slow_dispatch::ReadFromL1(mesh_device, CoreCoord{0, y}, base + size, size, got);
        EXPECT_EQ(got, data) << "receiver (0, " << y << ")";
        slow_dispatch::ReadFromL1(mesh_device, CoreCoord{0, y}, flag_addr, sizeof(uint32_t), got);
        EXPECT_EQ(got.at(0), 1u) << "flag at receiver (0, " << y << ")";
    }
}

}  // namespace

TEST_F(QuasarMeshDeviceSingleCardFixture, TensixDataMovementMulticastAcrossDies) {
    run_column_multicast(this->device(), false, false);
}

TEST_F(QuasarMeshDeviceSingleCardFixture, TensixDataMovementMulticastAcrossDiesLoopback) {
    run_column_multicast(this->device(), true, false);
}

// The linked variants run the split path with linked set. The simulator delivers in order either way, so they
// don't check that the flag can't overtake the data.
TEST_F(QuasarMeshDeviceSingleCardFixture, TensixDataMovementMulticastAcrossDiesLinked) {
    run_column_multicast(this->device(), false, true);
}

TEST_F(QuasarMeshDeviceSingleCardFixture, TensixDataMovementMulticastAcrossDiesLinkedLoopback) {
    run_column_multicast(this->device(), true, true);
}

// On QSR3.A2 logical row 3 is the last row of die 0, so die 0's piece holds only the sender and must be skipped.
TEST_F(QuasarMeshDeviceSingleCardFixture, TensixDataMovementMulticastAcrossDiesSenderAloneOnDie) {
    run_column_multicast(this->device(), false, false, 3);
}

}  // namespace tt::tt_metal
