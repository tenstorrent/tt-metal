// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <cstdint>
#include <sys/types.h>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <algorithm>
#include <map>
#include <string>
#include <set>
#include <utility>
#include <variant>
#include <vector>

#include <tt-metalium/workload/legacy/circular_buffer_config.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include "device_fixture.hpp"
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "hostdevcommon/kernel_structs.h"
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "impl/program/program_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/buffers/semaphore.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-umd/types/core_coordinates.hpp>

using std::vector;
using namespace tt;
using namespace tt::tt_metal;

namespace unit_tests::initialize_semaphores {

SemaphoreSpecName semaphore_name(uint32_t idx) {
    return SemaphoreSpecName{"sem_" + std::to_string(idx)};
}

// One semaphore of a test program: the cores it lives on and its initial value.
struct TestSemaphore {
    CoreRangeSet cores;
    uint32_t initial_value = 0;
};

// A Metal 2.0 ProgramSpec with the given semaphores (named semaphore_name(0), semaphore_name(1), ... in order) and a
// blank data-movement kernel on kernel_cores (a ProgramSpec needs a kernel; the kernel does not touch the
// semaphores).
ProgramSpec make_semaphore_program_spec(
    const std::vector<TestSemaphore>& semaphores, const CoreRangeSet& kernel_cores) {
    const KernelSpecName BLANK{"blank"};
    KernelSpec blank_kernel{
        .unique_id = BLANK,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp",
        .hw_config =
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = tt_metal::DataMovementProcessor::RISCV_1,
                        .noc = tt_metal::NOC::RISCV_1_default,
                    },
            },
    };

    std::vector<SemaphoreSpec> semaphore_specs;
    semaphore_specs.reserve(semaphores.size());
    for (uint32_t i = 0; i < semaphores.size(); i++) {
        SemaphoreSpec semaphore_spec{
            .unique_id = semaphore_name(i),
            .target_nodes = semaphores[i].cores,
        };
// A non-zero initial value is a deprecated SemaphoreSpec option; it is what this test has always checked on
// Wormhole and Blackhole.
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wdeprecated-declarations"
        semaphore_spec.advanced_options.initial_value = semaphores[i].initial_value;
#pragma GCC diagnostic pop
        semaphore_specs.push_back(std::move(semaphore_spec));
    }

    return ProgramSpec{
        .name = "semaphores",
        .kernels = {blank_kernel},
        .semaphores = semaphore_specs,
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {BLANK},
            .target_nodes = kernel_cores,
        }},
    };
}

// The core range the semaphore tests use: (0, 0) to (1, 1), clipped to the compute grid of a smaller device (the
// Quasar 2x3_DISPATCH device has a 2x1 compute grid).
CoreRange get_test_core_range(const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
    return CoreRange({0, 0}, {std::min<size_t>(1, grid.x - 1), std::min<size_t>(1, grid.y - 1)});
}

// num_semaphores semaphores on core_range. Semaphore i starts at value i, except on Quasar, where a SemaphoreSpec
// only supports an initial value of zero.
// With every initial value zero on Quasar, create_and_read_max_num_semaphores overwrites the semaphores with a
// non-zero pattern and runs the program a second time to see them initialized. Wormhole and Blackhole check the
// distinct values 0..NUM_SEMAPHORES-1.
std::vector<TestSemaphore> make_test_semaphores(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const CoreRange& core_range, uint32_t num_semaphores) {
    const bool is_quasar = mesh_device->arch() == tt::ARCH::QUASAR;
    std::vector<TestSemaphore> semaphores;
    semaphores.reserve(num_semaphores);
    for (uint32_t i = 0; i < num_semaphores; i++) {
        semaphores.push_back(TestSemaphore{.cores = CoreRangeSet(core_range), .initial_value = is_quasar ? 0 : i});
    }
    return semaphores;
}

void create_and_read_max_num_semaphores(
    std::shared_ptr<distributed::MeshDevice> mesh_device, const CoreRange& core_range) {
    auto& cq = mesh_device->mesh_command_queue(0);
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    const auto semaphores = make_test_semaphores(mesh_device, core_range, tt::tt_metal::NUM_SEMAPHORES);
    distributed::MeshWorkload workload;
    workload.add_program(
        device_range,
        Program(
            *mesh_device, make_semaphore_program_spec(semaphores, CoreRangeSet(core_range))));
    auto& program = workload.get_programs().at(device_range);

    std::vector<uint32_t> golden;
    for (uint32_t i = 0; i < tt::tt_metal::NUM_SEMAPHORES; i++) {
        golden.push_back(semaphores[i].initial_value);
        ASSERT_TRUE(program.impl().get_semaphore_handle(semaphore_name(i).get()) == i);
    }

    distributed::EnqueueMeshWorkload(cq, workload, false);

    auto semaphore_addr = [&](const CoreCoord& logical_core, uint32_t i) {
        return workload.get_sem_base_addr(mesh_device, logical_core, CoreType::WORKER) +
               (tt::tt_metal::MetalContext::instance().hal().get_alignment(tt::tt_metal::HalMemType::L1) * i);
    };
    auto check_semaphore_values = [&] {
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                auto logical_core = CoreCoord{x, y};
                std::vector<uint32_t> res;
                for (uint32_t i = 0; i < tt::tt_metal::NUM_SEMAPHORES; i++) {
                    std::vector<uint32_t> single_val;
                    uint32_t semaphore_size = sizeof(uint32_t);
                    slow_dispatch::ReadFromL1(
                        *mesh_device, logical_core, semaphore_addr(logical_core, i), semaphore_size, single_val);
                    ASSERT_TRUE(single_val.size() == 1);
                    res.push_back(single_val.at(0));
                }
                ASSERT_TRUE(res == golden);
            }
        }
    };
    check_semaphore_values();

    if (mesh_device->arch() == tt::ARCH::QUASAR) {
        // On Quasar every initial value is zero, so the check above also passes on L1 that merely happened to be
        // zero. Make the initialization observable: overwrite the semaphores with a non-zero pattern (their address
        // is known now that the program has run once), run the program again, and expect the initial values back.
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                auto logical_core = CoreCoord{x, y};
                for (uint32_t i = 0; i < tt::tt_metal::NUM_SEMAPHORES; i++) {
                    std::vector<uint32_t> pattern{0xA5A50000u + i};
                    slow_dispatch::WriteToL1(*mesh_device, logical_core, semaphore_addr(logical_core, i), pattern);
                }
            }
        }
        for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
            for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                auto logical_core = CoreCoord{x, y};
                for (uint32_t i = 0; i < tt::tt_metal::NUM_SEMAPHORES; i++) {
                    std::vector<uint32_t> written;
                    slow_dispatch::ReadFromL1(
                        *mesh_device, logical_core, semaphore_addr(logical_core, i), sizeof(uint32_t), written);
                    ASSERT_EQ(written.size(), 1u);
                    ASSERT_EQ(written.at(0), 0xA5A50000u + i) << "The pattern was not written to semaphore " << i;
                }
            }
        }
        distributed::EnqueueMeshWorkload(cq, workload, false);
        check_semaphore_values();
    }
}

void try_creating_more_than_max_num_semaphores(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, const CoreRange& core_range) {
    create_and_read_max_num_semaphores(mesh_device, core_range);
    std::cout << "created max num semaphores" << std::endl;
    // One semaphore more than fits on a core.
    const auto semaphores = make_test_semaphores(mesh_device, core_range, tt::tt_metal::NUM_SEMAPHORES + 1);
    ASSERT_ANY_THROW(Program(
        *mesh_device, make_semaphore_program_spec(semaphores, CoreRangeSet(core_range))));
}

void try_creating_semaphores_out_of_bounds(const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    // An out-of-bounds coordinate
    CoreRange core_range({0, 0}, {0, 20});
    const uint32_t val = mesh_device->arch() == tt::ARCH::QUASAR ? 0 : 5;
    ASSERT_ANY_THROW(Program(
        *mesh_device,
        make_semaphore_program_spec(
            {TestSemaphore{.cores = CoreRangeSet(core_range), .initial_value = val}},
            CoreRangeSet(CoreRange({0, 0})))));
}

// The id the program gave the idx-th semaphore of its spec.
uint32_t semaphore_id(const Program& program, uint32_t idx) {
    return program.impl().get_semaphore_handle(semaphore_name(idx).get());
}

}  // namespace unit_tests::initialize_semaphores

namespace tt::tt_metal {

TEST_F(MeshDeviceFixture, TensixInitializeLegalSemaphores) {
    for (auto& device : this->devices_) {
        CoreRange core_range = unit_tests::initialize_semaphores::get_test_core_range(device);
        unit_tests::initialize_semaphores::create_and_read_max_num_semaphores(device, core_range);
    }
}

TEST_F(MeshDeviceFixture, TensixInitializeIllegalSemaphores) {
    for (auto& device : this->devices_) {
        CoreRange core_range = unit_tests::initialize_semaphores::get_test_core_range(device);
        unit_tests::initialize_semaphores::try_creating_semaphores_out_of_bounds(device);
        unit_tests::initialize_semaphores::try_creating_more_than_max_num_semaphores(device, core_range);
    }
}

TEST_F(MeshDeviceFixture, TensixCreateMultipleSemaphoresOnSameCore) {
    {
        const CoreCoord grid = this->devices_[0]->compute_with_storage_grid_size();
        if (grid.x < 7 || grid.y < 1) {
            GTEST_SKIP() << "Needs a compute grid of at least 7x1 (the test uses cores up to (6, 0)); this device has "
                         << grid.x << "x" << grid.y << ".";
        }
    }
    using unit_tests::initialize_semaphores::TestSemaphore;
    const bool is_quasar = this->devices_[0]->arch() == tt::ARCH::QUASAR;
    // Semaphore i starts at value i, except on Quasar, where only an initial value of zero is supported.
    auto initial_value = [&](uint32_t value) { return is_quasar ? 0u : value; };

    CoreCoord core0(0, 0);
    CoreCoord core1(4, 0);

    CoreRange core_range({1, 0}, {3, 0});
    CoreRangeSet core_range_set({core_range});
    CoreRangeSet core_range_set2 = core_range_set.merge(std::set<CoreRange>{core1});
    std::set<CoreRange> set_of_cores({CoreRange({2, 0}, {2, 0}), CoreRange({3, 0}, {3, 0}), CoreRange({5, 0}, {5, 0})});
    CoreRangeSet core_range_set3(set_of_cores);
    CoreRangeSet core_range_set4({CoreRange({5, 0}, {6, 0})});

    Program program = Program(
        *this->devices_[0],
        unit_tests::initialize_semaphores::make_semaphore_program_spec(
            {TestSemaphore{CoreRangeSet(CoreRange(core0)), initial_value(0)},
             TestSemaphore{CoreRangeSet(CoreRange(core1)), initial_value(1)},
             TestSemaphore{core_range_set, initial_value(2)},
             TestSemaphore{core_range_set2, initial_value(3)},
             TestSemaphore{core_range_set2, initial_value(4)},
             TestSemaphore{core_range_set3, initial_value(5)},
             TestSemaphore{core_range_set4, initial_value(6)}},
            CoreRangeSet(CoreRange(core0))));

    using unit_tests::initialize_semaphores::semaphore_id;
    EXPECT_EQ(semaphore_id(program, 0), 0);
    EXPECT_EQ(semaphore_id(program, 1), 0);
    EXPECT_EQ(semaphore_id(program, 2), 0);
    EXPECT_EQ(semaphore_id(program, 3), 1);
    EXPECT_EQ(semaphore_id(program, 4), 2);
    EXPECT_EQ(semaphore_id(program, 5), 3);
    EXPECT_EQ(semaphore_id(program, 6), 0);
}

TEST_F(MeshDeviceFixture, TensixCreateSemaphoreOnMultipleRanges) {
    {
        const CoreCoord grid = this->devices_[0]->compute_with_storage_grid_size();
        if (grid.x < 5 || grid.y < 1) {
            GTEST_SKIP() << "Needs a compute grid of at least 5x1 (the test uses cores up to (4, 0)); this device has "
                         << grid.x << "x" << grid.y << ".";
        }
    }
    using unit_tests::initialize_semaphores::TestSemaphore;

    CoreCoord core_a(0, 0);
    CoreCoord core_b(2, 0);
    CoreCoord core_c(4, 0);

    CoreRangeSet ac_set(std::set<CoreRange>{CoreRange(core_a), CoreRange(core_c)});
    CoreRangeSet bc_set(std::set<CoreRange>{CoreRange(core_b), CoreRange(core_c)});
    CoreRangeSet ab_set(std::set<CoreRange>{CoreRange(core_a), CoreRange(core_b)});

    Program program = Program(
        *this->devices_[0],
        unit_tests::initialize_semaphores::make_semaphore_program_spec(
            {TestSemaphore{ac_set, 0}, TestSemaphore{bc_set, 0}, TestSemaphore{ab_set, 0}},
            CoreRangeSet(CoreRange(core_a))));

    using unit_tests::initialize_semaphores::semaphore_id;
    EXPECT_EQ(semaphore_id(program, 0), 0u);
    EXPECT_EQ(semaphore_id(program, 1), 1u);
    EXPECT_EQ(semaphore_id(program, 2), 2u);
}

}  // namespace tt::tt_metal
