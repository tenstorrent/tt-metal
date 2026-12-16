// SPDX-FileCopyrightText: © 2025 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <cstdlib>
#include <string>
#include <cstring>
#include <unordered_set>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/base.h>
#include <gtest/gtest.h>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/memory/buffer/buffer.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/discovery/hal.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/discovery/cluster.hpp>
#include <tt-metalium/workload/program.hpp>
#include "impl/buffers/semaphore.hpp"
#include <tt-metalium/mesh/sub_device_types.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt_stl/span.hpp>

#include <tt-metalium/workload/specification/kernel_spec.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "tt-metalium/memory/buffer/buffer_types.hpp"
#include "command_queue_fixture.hpp"
#include "dispatch_test_utils.hpp"
#include "common/env_lib.hpp"
#include "impl/context/metal_context.hpp"
#include "llrt.hpp"
#include "multi_command_queue_fixture.hpp"
#include "random_program_fixture.hpp"
#include "unit_tests_dispatch_utils.hpp"
#include <tt-umd/types/core_coordinates.hpp>
#include <tt-umd/types/arch.hpp>
#include <tt-umd/types/xy_pair.hpp>

#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include "distributed/mesh_device_impl.hpp"

namespace tt::tt_metal {

using std::vector;

struct DummyProgramConfig {
    CoreRangeSet cr_set;
};

namespace local_test_functions {

bool test_dummy_EnqueueProgram_with_runtime_args(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    distributed::MeshCommandQueue& cq,
    const DummyProgramConfig& program_config,
    uint32_t num_runtime_args_dm0,
    uint32_t num_runtime_args_dm1,
    uint32_t num_runtime_args_compute,
    uint32_t num_iterations,
    bool do_checks = true) {
    distributed::MeshWorkload workload;
    distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims());
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    bool pass = true;

    CoreRangeSet cr_set = program_config.cr_set;

    uint32_t rta_base_dm0 = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
    uint32_t rta_base_dm1 = rta_base_dm0 + (num_runtime_args_dm0 * sizeof(uint32_t));
    uint32_t rta_base_compute = rta_base_dm1 + (num_runtime_args_dm1 * sizeof(uint32_t));
    std::map<std::string, std::string> dm_defines0 = {
        {"DATA_MOVEMENT", "1"},
        {"NUM_RUNTIME_ARGS", std::to_string(num_runtime_args_dm0)},
        {"RESULTS_ADDR", std::to_string(rta_base_dm0)}};
    std::map<std::string, std::string> dm_defines1 = {
        {"DATA_MOVEMENT", "1"},
        {"NUM_RUNTIME_ARGS", std::to_string(num_runtime_args_dm1)},
        {"RESULTS_ADDR", std::to_string(rta_base_dm1)}};
    std::map<std::string, std::string> compute_defines = {
        {"COMPUTE", "1"},
        {"NUM_RUNTIME_ARGS", std::to_string(num_runtime_args_compute)},
        {"RESULTS_ADDR", std::to_string(rta_base_compute)}};

    vector<uint32_t> dm_kernel0_args;
    vector<uint32_t> dm_kernel1_args;
    vector<uint32_t> compute_kernel_args;

    uint32_t idx;
    for (idx = 0; idx < num_runtime_args_dm0; idx++) {
        dm_kernel0_args.push_back(idx);
    }
    for (; idx < num_runtime_args_dm0 + num_runtime_args_dm1; idx++) {
        dm_kernel1_args.push_back(idx);
    }
    for (; idx < num_runtime_args_dm0 + num_runtime_args_dm1 + num_runtime_args_compute; idx++) {
        compute_kernel_args.push_back(idx);
    }

    using namespace tt::tt_metal::experimental;
    const std::filesystem::path kernel_path{"tests/tt_metal/tt_metal/test_kernels/misc/runtime_args_kernel_2_0.cpp"};

    auto make_spec = [&](const std::string& name,
                         const std::map<std::string, std::string>& defines,
                         uint32_t num_args,
                         const std::variant<DataMovementHardwareConfig, ComputeHardwareConfig>& hw_config) {
        KernelSpec::CompilerOptions::Defines kernel_defines;
        for (const auto& [key, value] : defines) {
            kernel_defines.emplace(key, value);
        }
        return KernelSpec{
            .unique_id = KernelSpecName{name},
            .source = kernel_path,
            .num_threads = 1,
            .compiler_options = {.defines = std::move(kernel_defines)},
            .hw_config = hw_config,
            .advanced_options = KernelAdvancedOptions{.num_runtime_varargs = num_args},
        };
    };

    const std::vector<KernelSpec> kernel_specs{
        make_spec(
            "rta_dm0",
            dm_defines0,
            num_runtime_args_dm0,
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default},
            }),
        make_spec(
            "rta_dm1",
            dm_defines1,
            num_runtime_args_dm1,
            DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = DataMovementProcessor::RISCV_1, .noc = NOC::RISCV_1_default},
            }),
        make_spec("rta_compute", compute_defines, num_runtime_args_compute, ComputeHardwareConfig{})};

    ProgramSpec spec{
        .name = "runtime_args",
        .kernels = kernel_specs,
        .work_units = {WorkUnitSpec{
            .name = "work_unit",
            .kernels = {kernel_specs[0].unique_id, kernel_specs[1].unique_id, kernel_specs[2].unique_id},
            .target_nodes = cr_set,
        }},
    };
    Program program = Program(*mesh_device, spec);

    ProgramRunArgs run_args;
    for (const auto& [name, args] :
         {std::pair{kernel_specs[0].unique_id, dm_kernel0_args},
          std::pair{kernel_specs[1].unique_id, dm_kernel1_args},
          std::pair{kernel_specs[2].unique_id, compute_kernel_args}}) {
        ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = name};
        for (const CoreRange& core_range : cr_set.ranges()) {
            for (const CoreCoord& core_coord : core_range) {
                kernel_run_args.advanced_options.runtime_varargs[core_coord] = args;
            }
        }
        run_args.kernel_run_args.push_back(std::move(kernel_run_args));
    }
    program.set_program_run_args(run_args);

    workload.add_program(device_range, std::move(program));
    for (uint32_t i = 0; i < num_iterations; i++) {
        distributed::EnqueueMeshWorkload(cq, workload, false);
    }
    Finish(cq);

    // Early return to skip slow dispatch path
    if (!do_checks) {
        return pass;
    }

    for (const CoreRange& core_range : program_config.cr_set.ranges()) {
        for (const CoreCoord& core_coord : core_range) {
            vector<uint32_t> dm_kernel0_args_readback;
            slow_dispatch::ReadFromL1(
                *mesh_device,
                core_coord,
                rta_base_dm0,
                dm_kernel0_args.size() * sizeof(uint32_t),
                dm_kernel0_args_readback);
            pass &= (dm_kernel0_args == dm_kernel0_args_readback);

            vector<uint32_t> dm_kernel1_args_readback;
            slow_dispatch::ReadFromL1(
                *mesh_device,
                core_coord,
                rta_base_dm1,
                dm_kernel1_args.size() * sizeof(uint32_t),
                dm_kernel1_args_readback);
            pass &= (dm_kernel1_args == dm_kernel1_args_readback);

            vector<uint32_t> compute_kernel_args_readback;
            slow_dispatch::ReadFromL1(
                *mesh_device,
                core_coord,
                rta_base_compute,
                compute_kernel_args.size() * sizeof(uint32_t),
                compute_kernel_args_readback);
            pass &= (compute_kernel_args == compute_kernel_args_readback);
        }
    }

    return pass;
}

bool test_dummy_EnqueueProgram_with_runtime_args_multi_crs(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    distributed::MeshCommandQueue& cq,
    const DummyProgramConfig& program_config,
    uint32_t num_runtime_args_for_cr0,
    uint32_t num_runtime_args_for_cr1,
    uint32_t num_iterations) {
    distributed::MeshWorkload workload;
    distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims());
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    bool pass = true;

    // This varies the unique arg count across the two core ranges; TODO: it could also vary the kernel type.

    CoreRangeSet cr_set = program_config.cr_set;
    constexpr uint32_t kCommonRTASeparation = 1024 * sizeof(uint32_t);

    uint32_t rta_base_dm0 = mesh_device->allocator()->get_base_allocator_addr(HalMemType::L1);
    uint32_t rta_base_dm1 = rta_base_dm0 + (2048 * sizeof(uint32_t));
    uint32_t rta_base_compute = rta_base_dm1 + (4096 * sizeof(uint32_t));

    TT_FATAL(cr_set.ranges().size() >= 2, "Expected two core ranges, got {}", cr_set.ranges().size());
    auto it = cr_set.ranges().begin();
    CoreRange core_range_0 = *it;
    std::advance(it, 1);
    CoreRange core_range_1 = *it;

    // The ranges are given different unique-arg counts; a vararg count is fixed per kernel, so each range gets its
    // own set of kernels. Common args are uniform across all cores.
    constexpr uint32_t num_common_runtime_args = 13;
    const uint32_t rta_bases[] = {rta_base_dm0, rta_base_dm1, rta_base_compute};

    // Kernel names, indexed [core range][result base].
    std::vector<std::vector<KernelSpecName>> range_kernels;

    {
        using namespace tt::tt_metal::experimental;
        const CoreRange ranges[] = {core_range_0, core_range_1};
        const uint32_t num_args_per_range[] = {num_runtime_args_for_cr0, num_runtime_args_for_cr1};

        std::vector<KernelSpec> kernel_specs;
        std::vector<WorkUnitSpec> work_units;
        for (size_t r = 0; r < 2; r++) {
            range_kernels.emplace_back();
            std::vector<KernelSpecName> work_unit_kernels;
            for (size_t role = 0; role < 3; role++) {
                const bool compute = role == 2;
                const KernelSpecName name{"multi_crs_" + std::to_string(r) + "_" + std::to_string(role)};
                range_kernels[r].push_back(name);

                KernelSpec::CompilerOptions::Defines defines;
                defines.emplace("COMMON_RUNTIME_ARGS", "1");
                defines.emplace(compute ? "COMPUTE" : "DATA_MOVEMENT", "1");
                defines.emplace("NUM_RUNTIME_ARGS", std::to_string(num_args_per_range[r]));
                defines.emplace("NUM_COMMON_RUNTIME_ARGS", std::to_string(num_common_runtime_args));
                defines.emplace("RESULTS_ADDR", std::to_string(rta_bases[role]));

                kernel_specs.push_back(KernelSpec{
                    .unique_id = name,
                    .source =
                        std::filesystem::path{"tests/tt_metal/tt_metal/test_kernels/misc/runtime_args_kernel_2_0.cpp"},
                    .num_threads = 1,
                    .compiler_options = {.defines = std::move(defines)},
                    .hw_config =
                        compute
                            ? std::variant<DataMovementHardwareConfig, ComputeHardwareConfig>{ComputeHardwareConfig{}}
                            : std::
                                  variant<DataMovementHardwareConfig, ComputeHardwareConfig>{DataMovementHardwareConfig{
                                      .config_1xx =
                                          DataMovementHardwareConfig::DataMovement1XXConfig{
                                              .processor = static_cast<DataMovementProcessor>(role),
                                              .noc = static_cast<NOC>(role)},
                                  }},
                    .advanced_options =
                        KernelAdvancedOptions{
                            .num_runtime_varargs = num_args_per_range[r],
                            .num_common_runtime_varargs = num_common_runtime_args,
                        },
                });
                work_unit_kernels.push_back(name);
            }

            // Work units must not overlap in target nodes, so the range's kernels share one.
            work_units.push_back(WorkUnitSpec{
                .name = "wu_" + std::to_string(r),
                .kernels = work_unit_kernels,
                .target_nodes = CoreRangeSet{ranges[r]},
            });
        }

        ProgramSpec spec{
            .name = "multi_crs_runtime_args",
            .kernels = kernel_specs,
            .work_units = work_units,
        };
        workload.add_program(device_range, Program(*mesh_device, spec));
    }

    uint32_t idx = 0;

    for (uint32_t iter = 0; iter < num_iterations; iter++) {
        auto& program_ = workload.get_programs().at(device_range);
        SCOPED_TRACE(iter);

        // cr0 cores are set num_runtime_args_for_cr0 unique args and cr1 cores num_runtime_args_for_cr1. Common args
        // are uniform. Values change each iteration to exercise in-place RTA/CRTA updates.
        std::vector<uint32_t> cr0_args, cr1_args, common_args;
        for (uint32_t i = 0; i < num_runtime_args_for_cr0; i++) {
            cr0_args.push_back(idx++);
        }
        for (uint32_t i = 0; i < num_runtime_args_for_cr1; i++) {
            cr1_args.push_back(idx++);
        }
        for (uint32_t i = 0; i < num_common_runtime_args; i++) {
            common_args.push_back(idx++);
        }

        {
            using namespace tt::tt_metal::experimental;
            const CoreRange ranges[] = {core_range_0, core_range_1};
            const std::vector<uint32_t>* args_per_range[] = {&cr0_args, &cr1_args};

            ProgramRunArgs run_args;
            for (size_t r = 0; r < range_kernels.size(); r++) {
                for (const auto& name : range_kernels[r]) {
                    ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = name};
                    for (const CoreCoord& core_coord : ranges[r]) {
                        kernel_run_args.advanced_options.runtime_varargs[core_coord] = *args_per_range[r];
                    }
                    kernel_run_args.advanced_options.common_runtime_varargs = common_args;
                    run_args.kernel_run_args.push_back(std::move(kernel_run_args));
                }
            }
            if (iter == 0) {
                program_.set_program_run_args(run_args);
            } else {
                program_.update_program_run_args(run_args);
            }
        }

        distributed::EnqueueMeshWorkload(cq, workload, false);
        Finish(cq);

        // Each of the three kernels on a core writes its own copy of the unique args to a distinct result address
        // and the common args at kCommonRTASeparation past it; verify every core got its args back.
        auto check_range = [&](const CoreRange& range, const std::vector<uint32_t>& unique_args) {
            for (const CoreCoord& core_coord : range) {
                for (uint32_t base : rta_bases) {
                    std::vector<uint32_t> unique_readback;
                    slow_dispatch::ReadFromL1(
                        *mesh_device, core_coord, base, unique_args.size() * sizeof(uint32_t), unique_readback);
                    pass &= (unique_args == unique_readback);

                    std::vector<uint32_t> common_readback;
                    slow_dispatch::ReadFromL1(
                        *mesh_device,
                        core_coord,
                        base + kCommonRTASeparation,
                        common_args.size() * sizeof(uint32_t),
                        common_readback);
                    EXPECT_EQ(common_args, common_readback);
                    pass &= (common_args == common_readback);
                }
            }
        };
        check_range(core_range_0, cr0_args);
        check_range(core_range_1, cr1_args);
    }

    return pass;
}

// Verify RT args for a core at a given address by comparing to expected values.
bool verify_rt_args(
    bool unique,
    distributed::MeshDevice& mesh_device,
    CoreCoord logical_core,
    uint32_t addr,
    std::vector<uint32_t> expected_rt_args,
    uint32_t incr_val) {
    if (expected_rt_args.empty()) {
        return true;
    }
    bool pass = true;
    std::string label = unique ? "Unique" : "Common";
    const auto device_id = mesh_device.get_device_ids()[0];
    tt::tt_metal::MetalContext::instance().get_cluster().l1_barrier(device_id);
    auto noc_xy = mesh_device.worker_core_from_logical_core(logical_core);
    std::vector<uint32_t> args_readback = tt::tt_metal::MetalContext::instance().get_cluster().read_core(
        device_id, noc_xy, addr, expected_rt_args.size() * sizeof(uint32_t));
    log_debug(
        tt::LogTest,
        "Verifying {} {} RT args for {} (Logical: {}) at addr: 0x{:x} w/ incr_val: {}",
        expected_rt_args.size(),
        label,
        noc_xy,
        logical_core.str(),
        addr,
        incr_val);

    for (int i = 0; i < expected_rt_args.size(); i++) {
        uint32_t expected_val = expected_rt_args[i] + incr_val;
        log_debug(
            tt::LogTest,
            "Checking {} RT Arg. i: {} expected: {} observed: {}",
            label,
            i,
            expected_val,
            args_readback[i]);
        EXPECT_EQ(args_readback[i], expected_val);
        pass &= (args_readback[i] == expected_val);
    }
    return pass;
}

// Returns L1 address for {unique RTA, common RTA}
std::pair<uint32_t, uint32_t> get_args_addr(
    const distributed::MeshDevice* device, HalProcessorIdentifier processor) {
    uint32_t unique_args_addr;
    uint32_t common_args_addr;
    auto [core_type, processor_class, processor_id] = processor;
    switch (core_type) {
        case HalProgrammableCoreType::TENSIX:
            switch (processor_class) {
                case HalProcessorClassType::DM:
                    TT_FATAL(
                        0 <= processor_id && processor_id < 2, "processor_id {} must be 0 or 1 for DM", processor_id);
                    unique_args_addr = device->allocator()->get_base_allocator_addr(HalMemType::L1) +
                                       processor_id * 256 * sizeof(uint32_t);
                    common_args_addr = unique_args_addr + (3 + processor_id) * 256 * sizeof(uint32_t);
                    break;
                case HalProcessorClassType::COMPUTE:
                    unique_args_addr =
                        device->allocator()->get_base_allocator_addr(HalMemType::L1) + 2 * 256 * sizeof(uint32_t);
                    common_args_addr = unique_args_addr + 5 * 256 * sizeof(uint32_t);
                    break;
            }
            break;
        case HalProgrammableCoreType::ACTIVE_ETH:
        case HalProgrammableCoreType::IDLE_ETH:
        case HalProgrammableCoreType::DRAM:
        case HalProgrammableCoreType::DISPATCH:
        case HalProgrammableCoreType::COUNT: TT_THROW("bad core type");
    }
    return {unique_args_addr, common_args_addr};
}

// Quasar's 2x1 worker grid can't fit the desired ranges, so fall back to a single core each.
std::pair<CoreRange, CoreRange> two_disjoint_core_ranges(const distributed::MeshDevice& mesh_device) {
    const CoreRange desired_0{{1, 1}, {2, 2}};
    const CoreRange desired_1{{3, 3}, {4, 4}};
    const CoreRangeSet workers =
        mesh_device.worker_cores(HalProgrammableCoreType::TENSIX, tt::tt_metal::SubDeviceId{0});
    if (workers.contains(desired_0) && workers.contains(desired_1)) {
        return {desired_0, desired_1};
    }

    std::vector<CoreCoord> cores;
    for (const auto& core_range : workers.ranges()) {
        for (const CoreCoord& core : core_range) {
            cores.push_back(core);
        }
    }
    TT_FATAL(cores.size() >= 2, "Need at least two worker cores, found {}", cores.size());
    return {CoreRange{cores[0], cores[0]}, CoreRange{cores[1], cores[1]}};
}

// Write unique and common RT args, increment in kernel, and verify correctness via readback.
// Multiple program_configs may be provided to create multiple kernels on the same program.
bool test_increment_runtime_args_sanity(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const std::vector<DummyProgramConfig>& program_configs,
    uint32_t num_unique_rt_args,
    uint32_t num_common_rt_args,
    HalProcessorIdentifier processor) {
    distributed::MeshWorkload workload;
    distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims());
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    bool pass = true;
    TT_FATAL(processor.core_type == HalProgrammableCoreType::TENSIX, "Metal 2.0 programs run on Tensix only");

    // Generate Runtime Args.
    std::vector<uint32_t> unique_runtime_args;
    unique_runtime_args.reserve(num_unique_rt_args);
    for (uint32_t i = 0; i < num_unique_rt_args; i++) {
        unique_runtime_args.push_back(i * 0x10101010);
    }

    // Generate Common Runtime Args.
    std::vector<uint32_t> common_runtime_args;
    common_runtime_args.reserve(num_common_rt_args);
    for (uint32_t i = 0; i < num_common_rt_args; i++) {
        common_runtime_args.push_back(1000 + 0x10101010);
    }

    // Args will be at this addr in L1
    const auto [unique_args_addr, common_args_addr] = get_args_addr(mesh_device.get(), processor);

    {
        using namespace tt::tt_metal::experimental;

        const bool is_compute = processor.processor_class == HalProcessorClassType::COMPUTE;
        const std::filesystem::path kernel_source =
            is_compute
                ? std::filesystem::path{"tests/tt_metal/tt_metal/test_kernels/compute/increment_runtime_arg_2_0.cpp"}
                : std::filesystem::path{"tests/tt_metal/tt_metal/test_kernels/misc/increment_runtime_arg_2_0.cpp"};
        std::variant<DataMovementHardwareConfig, ComputeHardwareConfig> hw_config;
        if (is_compute) {
            hw_config = ComputeHardwareConfig{};
        } else {
            hw_config = DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = static_cast<DataMovementProcessor>(processor.processor_type),
                        .noc = static_cast<NOC>(processor.processor_type),
                    },
            };
        }

        std::vector<KernelSpec> kernel_specs;
        std::vector<WorkUnitSpec> work_units;
        for (size_t i = 0; i < program_configs.size(); i++) {
            const KernelSpecName name{"increment_rta_" + std::to_string(i)};
            kernel_specs.push_back(KernelSpec{
                .unique_id = name,
                .source = kernel_source,
                .num_threads = 1,
                .compile_time_args =
                    {{"num_unique_rt_args", num_unique_rt_args},
                     {"num_common_rt_args", num_common_rt_args},
                     {"rt_args_base", unique_args_addr},
                     {"common_rt_args_base", common_args_addr}},
                .hw_config = hw_config,
                .advanced_options =
                    KernelAdvancedOptions{
                        .num_runtime_varargs = num_unique_rt_args,
                        .num_common_runtime_varargs = num_common_rt_args,
                    },
            });
            work_units.push_back(WorkUnitSpec{
                .name = "work_unit_" + std::to_string(i),
                .kernels = {name},
                .target_nodes = program_configs[i].cr_set,
            });
        }

        ProgramSpec spec{
            .name = "increment_runtime_args",
            .kernels = kernel_specs,
            .work_units = work_units,
        };
        Program program(*mesh_device, spec);

        ProgramRunArgs run_args;
        for (size_t i = 0; i < kernel_specs.size(); i++) {
            ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = kernel_specs[i].unique_id};
            for (const CoreRange& core_range : program_configs[i].cr_set.ranges()) {
                for (const CoreCoord& core_coord : core_range) {
                    kernel_run_args.advanced_options.runtime_varargs[core_coord] = unique_runtime_args;
                }
            }
            kernel_run_args.advanced_options.common_runtime_varargs = common_runtime_args;
            run_args.kernel_run_args.push_back(std::move(kernel_run_args));
        }
        program.set_program_run_args(run_args);
        workload.add_program(device_range, std::move(program));
    }

    // Compile and Launch the Program now.
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(0), workload, false);
    Finish(mesh_device->mesh_command_queue(0));

    // Read all cores for all kernels
    constexpr uint32_t unique_arg_incr_val = 10;
    constexpr uint32_t common_arg_incr_val = 100;
    for (const auto& program_config : program_configs) {
        for (const auto& core_range : program_config.cr_set.ranges()) {
            for (const CoreCoord& core_coord : core_range) {
                pass &= verify_rt_args(
                    true, *mesh_device, core_coord, unique_args_addr, unique_runtime_args, unique_arg_incr_val);
                pass &= verify_rt_args(
                    false, *mesh_device, core_coord, common_args_addr, common_runtime_args, common_arg_incr_val);
            }
        }
    }

    return pass;
}

bool test_increment_runtime_args_sanity(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const DummyProgramConfig& program_config,
    uint32_t num_unique_rt_args,
    uint32_t num_common_rt_args,
    HalProcessorIdentifier processor) {
    return test_increment_runtime_args_sanity(
        mesh_device,
        std::vector<DummyProgramConfig>{program_config},
        num_unique_rt_args,
        num_common_rt_args,
        processor);
}

// Quasar's grid is smaller than {2, 2}-{6, 6} and starts at logical y = 1, so take the cores from the device.
CoreRangeSet my_coordinates_cores(const distributed::MeshDevice& mesh_device, SubDeviceId sub_device_id) {
    const CoreRangeSet workers = mesh_device.worker_cores(HalProgrammableCoreType::TENSIX, sub_device_id);
    const CoreRange desired{{2, 2}, {6, 6}};
    return workers.contains(desired) ? CoreRangeSet{desired} : workers;
}

void test_my_coordinates(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device, HalProcessorIdentifier processor, size_t cq_id = 0) {
    constexpr tt::tt_metal::SubDeviceId k_sub_device_id{0};
    // All logical cores
    CoreRangeSet cr = my_coordinates_cores(*mesh_device, k_sub_device_id);

    uint32_t cb_addr = mesh_device->allocator()->get_base_allocator_addr(tt_metal::HalMemType::L1);

    distributed::MeshWorkload workload;
    distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(mesh_device->shape().dims());
    distributed::MeshCoordinateRange device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    workload.add_program(
        device_range,
        make_single_kernel_program(
            *mesh_device,
            "read_my_coordinates",
            "tests/tt_metal/tt_metal/test_kernels/misc/read_my_coordinates_2_0.cpp",
            cr,
            processor,
            {{"results_addr", cb_addr}}));
    distributed::EnqueueMeshWorkload(mesh_device->mesh_command_queue(cq_id), workload, false);
    Finish(mesh_device->mesh_command_queue(cq_id));

    tt::tt_metal::verify_kernel_coordinates(processor.core_type, cr, mesh_device.get(), k_sub_device_id, cb_addr);
}

}  // namespace local_test_functions

namespace basic_tests {

namespace compiler_workaround_hardware_bug_tests {

TEST_F(UnitMeshCQFixture, TensixTestArbiterDoesNotHang) {
    for (const auto& device : devices_) {
        distributed::MeshWorkload workload;

        CoreRange cr({0, 0}, {0, 0});
        CoreRangeSet cr_set({cr});
        const std::string kernel_path =
            "tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/command_queue/arbiter_hang.cpp";
        Program program = make_single_kernel_program(
            *device,
            "arbiter_hang",
            kernel_path,
            cr_set,
            {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 1});

        workload.add_program(device_range_, std::move(program));
        distributed::EnqueueMeshWorkload(device->mesh_command_queue(0), workload, false);
        Finish(device->mesh_command_queue(0));
    }
}
}  // namespace compiler_workaround_hardware_bug_tests
namespace single_core_tests {

TEST_F(UnitMeshCQFixture, TensixTestAutoInsertedBlankBriscKernelInDeviceDispatchMode) {
    for (const auto& device : devices_) {
        if (device->arch() == ARCH::QUASAR) {
            GTEST_SKIP() << "Skipping on Quasar: Gen2 has no BRISC/NCRISC split, so there is no "
                            "auto-inserted BRISC blank kernel for this test to observe";
        }

        distributed::MeshWorkload workload;
        CoreRange cr({0, 0}, {0, 0});
        CoreRangeSet cr_set({cr});
        const std::string kernel_path = "tests/tt_metal/tt_metal/test_kernels/dataflow/blank.cpp";

        // Add an NCRISC blank manually, but in compile program, the BRISC blank will be
        // added separately
        workload.add_program(
            device_range_,
            make_single_kernel_program(
                *device,
                "ncrisc_blank",
                kernel_path,
                cr_set,
                {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 1}));

        distributed::EnqueueMeshWorkload(device->mesh_command_queue(0), workload, false);
        Finish(device->mesh_command_queue(0));
    }
}

// Sanity test for setting and verifying common and unique runtime args to a single core, the simplest case.
TEST_F(UnitMeshCQFixture, TensixIncrementRuntimeArgsSanitySingleCoreCompute) {
    CoreRange cr0({0, 0}, {0, 0});
    CoreRangeSet cr_set({cr0});
    DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
    for (const auto& device : devices_) {
        EXPECT_TRUE(local_test_functions::test_increment_runtime_args_sanity(
            device, dummy_program_config, 8, 8, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE, 0}));
    }
}

// Two kernels in one program, on disjoint core ranges, each with its own common runtime args.
// Each kernel's common runtime args must be dispatched as a separate write to its own cores.
TEST_F(UnitMeshCQFixture, TensixSetCommonRuntimeArgsMultipleCreateKernel) {
    for (const auto& device : devices_) {
        if (!has_at_least_worker_cores(*device, 2)) {
            GTEST_SKIP();
        }
        const auto [core_range_0, core_range_1] = local_test_functions::two_disjoint_core_ranges(*device);

        std::vector<DummyProgramConfig> configs{
            {.cr_set = CoreRangeSet(std::vector{core_range_0})},
            {.cr_set = CoreRangeSet(std::vector{core_range_1})},
        };

        EXPECT_TRUE(local_test_functions::test_increment_runtime_args_sanity(
            device, configs, 8, 8, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE, 0}));
    }
}

TEST_F(UnitMeshCQFixture, TensixTestRuntimeArgsCorrectlySentSingleCore) {
    CoreRange cr({0, 0}, {0, 0});
    CoreRangeSet cr_set({cr});

    DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
    for (auto& device : devices_) {
        EXPECT_TRUE(local_test_functions::test_dummy_EnqueueProgram_with_runtime_args(
            device, device->mesh_command_queue(0), dummy_program_config, 9, 12, 15, 1));
    }
}

}  // end namespace single_core_tests

namespace multicore_tests {
TEST_F(UnitMeshCQFixture, TensixTestAllRuntimeArgsCorrectlySentMultiCore) {
    for (const auto& device : devices_) {
        CoreCoord worker_grid_size = device->compute_with_storage_grid_size();

        CoreRange cr({0, 0}, {worker_grid_size.x - 1, worker_grid_size.y - 1});
        CoreRangeSet cr_set(cr);

        DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
        EXPECT_TRUE(local_test_functions::test_dummy_EnqueueProgram_with_runtime_args(
            device, device->mesh_command_queue(0), dummy_program_config, 13, 17, 19, 1));
    }
}

TEST_F(UnitMeshCQFixture, TensixTestAllRuntimeArgsCorrectlySentMultiCore_MaxRuntimeArgs_PerKernel) {
    for (const auto& device : devices_) {
        CoreCoord worker_grid_size = device->compute_with_storage_grid_size();

        CoreRange cr({0, 0}, {worker_grid_size.x - 1, worker_grid_size.y - 1});
        CoreRangeSet cr_set(cr);

        DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
        auto n_rt = kMaxTestRuntimeArgs;
        EXPECT_TRUE(local_test_functions::test_dummy_EnqueueProgram_with_runtime_args(
            device, device->mesh_command_queue(0), dummy_program_config, n_rt, n_rt, n_rt, 1));
    }
}

TEST_F(UnitMeshCQFixture, TensixTestSendRuntimeArgsMultiCoreRange) {
    for (const auto& device : devices_) {
        if (!has_at_least_worker_cores(*device, 2)) {
            GTEST_SKIP();
        }
        CoreCoord worker_grid_size = device->compute_with_storage_grid_size();

        const auto [cr0, cr1] = worker_grid_size.y > 4
                                    ? std::pair{
                                          CoreRange({0, 0}, {worker_grid_size.x - 1, 3}),
                                          CoreRange({0, 4}, {worker_grid_size.x - 1, worker_grid_size.y - 1})}
                                    : local_test_functions::two_disjoint_core_ranges(*device);
        CoreRangeSet cr_set(std::vector{cr0, cr1});

        DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
        EXPECT_TRUE(local_test_functions::test_dummy_EnqueueProgram_with_runtime_args_multi_crs(
            device, device->mesh_command_queue(0), dummy_program_config, 12, 9, 2));
    }
}

TEST_F(UnitMeshCQFixture, TensixTestSendRuntimeArgsMultiNonOverlappingCoreRange) {
    // Core ranges get merged in kernel groups, this one does not
    for (const auto& device : devices_) {
        if (!has_at_least_worker_cores(*device, 2)) {
            GTEST_SKIP();
        }
        CoreCoord worker_grid_size = device->compute_with_storage_grid_size();

        const auto [cr0, cr1] = worker_grid_size.y > 5
                                    ? std::pair{
                                          CoreRange({0, 0}, {worker_grid_size.x - 1, 3}),
                                          CoreRange({0, 5}, {worker_grid_size.x - 1, worker_grid_size.y - 1})}
                                    : local_test_functions::two_disjoint_core_ranges(*device);
        CoreRangeSet cr_set(std::vector{cr0, cr1});

        DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
        EXPECT_TRUE(local_test_functions::test_dummy_EnqueueProgram_with_runtime_args_multi_crs(
            device, device->mesh_command_queue(0), dummy_program_config, 9, 12, 2));
    }
}

TEST_F(UnitMeshCQFixture, TensixTestUpdateRuntimeArgsMultiCoreRange) {
    for (const auto& device : devices_) {
        if (!has_at_least_worker_cores(*device, 2)) {
            GTEST_SKIP();
        }
        CoreCoord worker_grid_size = device->compute_with_storage_grid_size();

        // Quasar's 2x1 grid has no row 5.
        const auto [cr0, cr1] = worker_grid_size.y > 5
                                    ? std::pair{
                                          CoreRange({0, 0}, {worker_grid_size.x - 1, 3}),
                                          CoreRange({0, 5}, {worker_grid_size.x - 1, worker_grid_size.y - 1})}
                                    : local_test_functions::two_disjoint_core_ranges(*device);
        CoreRangeSet cr_set(std::vector{cr0, cr1});

        DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
        EXPECT_TRUE(local_test_functions::test_dummy_EnqueueProgram_with_runtime_args_multi_crs(
            device, device->mesh_command_queue(0), dummy_program_config, 9, 31, 10));
    }
}

// Sanity test for setting and verifying common and unique runtime args to multiple cores.
TEST_F(UnitMeshCQFixture, TensixIncrementRuntimeArgsSanityMultiCoreCompute) {
    for (const auto& device : devices_) {
        if (!has_at_least_worker_cores(*device, 2)) {
            GTEST_SKIP();
        }
        const auto [cr0, cr1] = local_test_functions::two_disjoint_core_ranges(*device);
        const CoreRangeSet cr_set(std::vector{cr0, cr1});
        const DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
        EXPECT_TRUE(local_test_functions::test_increment_runtime_args_sanity(
            device,
            dummy_program_config,
            16,
            16,
            {HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE, 0}));
    }
}

// Max number of max_runtime_args unique RT args.
TEST_F(UnitMeshCQFixture, TensixIncrementRuntimeArgsSanityMultiCoreCompute_MaxRuntimeArgs_UniqueArgs) {
    for (const auto& device : devices_) {
        if (!has_at_least_worker_cores(*device, 2)) {
            GTEST_SKIP();
        }
        const auto [cr0, cr1] = local_test_functions::two_disjoint_core_ranges(*device);
        const CoreRangeSet cr_set(std::vector{cr0, cr1});
        const DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
        EXPECT_TRUE(local_test_functions::test_increment_runtime_args_sanity(
            device,
            dummy_program_config,
            kMaxTestRuntimeArgs,
            0,
            {HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE, 0}));
    }
}

// Max number of max_runtime_args common RT args.
TEST_F(UnitMeshCQFixture, TensixIncrementRuntimeArgsSanityMultiCoreCompute_MaxRuntimeArgs_CommonArgs) {
    for (const auto& device : devices_) {
        if (!has_at_least_worker_cores(*device, 2)) {
            GTEST_SKIP();
        }
        const auto [cr0, cr1] = local_test_functions::two_disjoint_core_ranges(*device);
        const CoreRangeSet cr_set(std::vector{cr0, cr1});
        const DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
        EXPECT_TRUE(local_test_functions::test_increment_runtime_args_sanity(
            device,
            dummy_program_config,
            0,
            kMaxTestRuntimeArgs,
            {HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE, 0}));
    }
}

// Unique RTAs whose per-core payload exceeds one 4096B dispatch page (> 1024 words) are dispatched via
// CQ_DISPATCH_CMD_WRITE_PACKED_LARGE_UNICAST instead of the page-limited packed-write path. Uses the full
// worker grid (> 35 cores) to also exercise the multi-command chunk boundary
// (CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_UNICAST_MAX_SUB_CMDS = 35).
TEST_F(UnitMeshCQFixture, TensixLargeUniqueRuntimeArgsLargeUnicast) {
    for (const auto& device : devices_) {
        CoreCoord worker_grid_size = device->compute_with_storage_grid_size();
        CoreRange cr({0, 0}, {worker_grid_size.x - 1, worker_grid_size.y - 1});
        CoreRangeSet cr_set(cr);
        DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
        // 1100 words * 4 = 4400 B > 4096 B page. COMPUTE unique-arg L1 slot has 1280 words of headroom
        // before the common-arg region (see get_args_addr), so 1100 unique + 0 common fits.
        EXPECT_TRUE(local_test_functions::test_increment_runtime_args_sanity(
            device,
            dummy_program_config,
            1100,
            0,
            {HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE, 0}));
    }
}

// Large common (multicast) RTAs: > 341 words, sent via the multicast CQ_DISPATCH_CMD_WRITE_PACKED_LARGE
// path (BatchedTransferGenerator). Confirms the raised RTA ceiling permits large common args and that they
// are delivered correctly. Uses the full worker grid.
TEST_F(UnitMeshCQFixture, TensixLargeCommonRuntimeArgsLargeMulticast) {
    for (const auto& device : devices_) {
        CoreCoord worker_grid_size = device->compute_with_storage_grid_size();
        CoreRange cr({0, 0}, {worker_grid_size.x - 1, worker_grid_size.y - 1});
        CoreRangeSet cr_set(cr);
        DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
        // 0 unique, 1100 common words (> 341); COMPUTE common-arg L1 slot is offset well past the unique
        // slot (see get_args_addr) so it does not overlap.
        EXPECT_TRUE(local_test_functions::test_increment_runtime_args_sanity(
            device,
            dummy_program_config,
            0,
            1100,
            {HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE, 0}));
    }
}

// Patch large unique RTAs and re-run: after the first enqueue repoints RuntimeArgsData into the command
// stream, a second update of the args must patch the large-unicast payload in place so the next enqueue sends
// the new values. Full grid (> 35 cores) so the update spans multiple LARGE_UNICAST commands.
TEST_F(UnitMeshCQFixture, TensixLargeUniqueRuntimeArgsPatchedAcrossRuns) {
    constexpr uint32_t kNumArgs = 1100;  // > 1024 words → large-unicast path
    for (const auto& device : devices_) {
        CoreCoord worker_grid_size = device->compute_with_storage_grid_size();
        CoreRange cr({0, 0}, {worker_grid_size.x - 1, worker_grid_size.y - 1});
        CoreRangeSet cr_set(cr);

        distributed::MeshCoordinate zero_coord = distributed::MeshCoordinate::zero_coordinate(device->shape().dims());
        distributed::MeshCoordinateRange device_range(zero_coord, zero_coord);

        const uint32_t rta_base = device->allocator()->get_base_allocator_addr(HalMemType::L1);
        KernelSpec::CompilerOptions::Defines kernel_defines;
        kernel_defines.emplace("DATA_MOVEMENT", "1");
        kernel_defines.emplace("NUM_RUNTIME_ARGS", std::to_string(kNumArgs));
        kernel_defines.emplace("RESULTS_ADDR", std::to_string(rta_base));
        const KernelSpecName kernel_name{"large_unique_runtime_args"};
        const KernelSpec kernel_spec{
            .unique_id = kernel_name,
            .source = std::filesystem::path{"tests/tt_metal/tt_metal/test_kernels/misc/runtime_args_kernel_2_0.cpp"},
            .num_threads = 1,
            .compiler_options = {.defines = std::move(kernel_defines)},
            .hw_config =
                DataMovementHardwareConfig{
                    .config_1xx =
                        DataMovementHardwareConfig::DataMovement1XXConfig{
                            .processor = DataMovementProcessor::RISCV_0, .noc = NOC::RISCV_0_default},
                },
            .advanced_options = experimental::KernelAdvancedOptions{.num_runtime_varargs = kNumArgs},
        };
        const ProgramSpec program_spec{
            .name = "large_unique_runtime_args",
            .kernels = {kernel_spec},
            .work_units = {WorkUnitSpec{
                .name = "work_unit",
                .kernels = {kernel_name},
                .target_nodes = cr_set,
            }},
        };
        Program program = Program(*device, program_spec);

        auto make_args = [](const CoreCoord& c, uint32_t phase) {
            std::vector<uint32_t> args(kNumArgs);
            const uint32_t base = (c.x * 100000) + (c.y * 1000) + (phase * 7);
            for (uint32_t i = 0; i < kNumArgs; i++) {
                args[i] = base + i;
            }
            return args;
        };

        auto make_run_args = [&](uint32_t phase) {
            ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = kernel_name};
            for (const CoreCoord& core : cr) {
                kernel_run_args.advanced_options.runtime_varargs[core] = make_args(core, phase);
            }
            ProgramRunArgs run_args;
            run_args.kernel_run_args.push_back(std::move(kernel_run_args));
            return run_args;
        };

        distributed::MeshWorkload workload;
        program.set_program_run_args(make_run_args(0));
        workload.add_program(device_range, std::move(program));

        // Run twice: phase 0 initial, then patch in place with phase 1 values and re-run.
        for (uint32_t phase = 0; phase < 2; phase++) {
            auto& prog = workload.get_programs().at(device_range);
            if (phase == 1) {
                prog.update_program_run_args(make_run_args(1));
            }
            distributed::EnqueueMeshWorkload(device->mesh_command_queue(0), workload, false);
            Finish(device->mesh_command_queue(0));

            for (const CoreCoord& core : cr) {
                std::vector<uint32_t> readback;
                slow_dispatch::ReadFromL1(*device, core, rta_base, kNumArgs * sizeof(uint32_t), readback);
                EXPECT_EQ(readback, make_args(core, phase)) << "core " << core.str() << " phase " << phase;
            }
        }
    }
}

// Sanity test for setting and verifying common and unique runtime args to multiple cores via BRISC.
TEST_F(UnitMeshCQFixture, TensixIncrementRuntimeArgsSanityMultiCoreDataMovementBrisc) {
    for (const auto& device : devices_) {
        if (!has_at_least_worker_cores(*device, 2)) {
            GTEST_SKIP();
        }
        const auto [cr0, cr1] = local_test_functions::two_disjoint_core_ranges(*device);
        CoreRangeSet cr_set(std::vector{cr0, cr1});
        DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
        EXPECT_TRUE(local_test_functions::test_increment_runtime_args_sanity(
            device, dummy_program_config, 16, 16, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 0}));
    }
}

// Sanity test for setting and verifying common and unique runtime args to multiple cores via NCRISC.
TEST_F(UnitMeshCQFixture, TensixIncrementRuntimeArgsSanityMultiCoreDataMovementNcrisc) {
    for (const auto& device : devices_) {
        if (!has_at_least_worker_cores(*device, 2)) {
            GTEST_SKIP();
        }
        const auto [cr0, cr1] = local_test_functions::two_disjoint_core_ranges(*device);
        CoreRangeSet cr_set(std::vector{cr0, cr1});
        DummyProgramConfig dummy_program_config = {.cr_set = cr_set};
        EXPECT_TRUE(local_test_functions::test_increment_runtime_args_sanity(
            device, dummy_program_config, 16, 16, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 1}));
    }
}

// Ensure the data movement core can access their own logical coordinate. Same binary enqueued to multiple cores.
TEST_F(UnitMeshCQFixture, TestLogicalCoordinatesDataMovement) {
    for (const auto& device : devices_) {
        local_test_functions::test_my_coordinates(
            device, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 0});
        local_test_functions::test_my_coordinates(
            device, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 1});
    }
}

// Ensure the compute core can access their own logical coordinate. Same binary enqueued to multiple cores.
TEST_F(UnitMeshCQFixture, TestLogicalCoordinatesCompute) {
    for (const auto& device : devices_) {
        local_test_functions::test_my_coordinates(
            device, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE, 0});
    }
}

// Ensure the data movement core can access their own logical coordinate. Same binary enqueued to multiple cores.
TEST_F(UnitMeshMultiCQSingleDeviceProgramFixture, TestLogicalCoordinatesDataMovement) {
    local_test_functions::test_my_coordinates(device_, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 0});
    local_test_functions::test_my_coordinates(
        device_, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 0}, 1);
    local_test_functions::test_my_coordinates(device_, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 1});
    local_test_functions::test_my_coordinates(
        device_, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, 1}, 1);
}

// Ensure the compute core can access their own logical coordinate. Same binary enqueued to multiple cores.
TEST_F(UnitMeshMultiCQSingleDeviceProgramFixture, TestLogicalCoordinatesCompute) {
    local_test_functions::test_my_coordinates(
        device_, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE, 0});
    local_test_functions::test_my_coordinates(
        device_, {HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE, 0}, 1);
}

}  // end namespace multicore_tests
}  // namespace basic_tests

namespace stress_tests {

// A dataflow buffer needs one producer and one consumer, so only draws with both a DM and a compute
// kernel get buffers.
Program make_gen2_random_program(
    distributed::MeshDevice& mesh_device,
    const CoreRangeSet& cr_set,
    const uint32_t max_loop,
    const uint32_t entry_size_step,
    const uint32_t num_dfbs,
    const uint32_t num_sems,
    const bool use_max_rt_args,
    const bool use_max_loop) {
    using namespace tt::tt_metal::experimental;

    struct KernelPlan {
        KernelSpecName name;
        bool is_compute = false;
        DataMovementProcessor processor = DataMovementProcessor::RISCV_0;
        bool binds_dfbs = false;
        bool checks_sems = false;
        std::vector<uint32_t> unique_rt_args;
        std::vector<uint32_t> common_rt_args;
    };
    std::vector<KernelPlan> plans;
    bool want_dm = use_max_loop || rand() % 2 == 0;
    const bool want_second_dm = use_max_loop || rand() % 2 == 0;
    bool want_compute = use_max_loop || rand() % 2 == 0;
    if (!want_dm && !want_second_dm && !want_compute) {
        if (rand() % 2 == 0) {
            want_dm = true;
        } else {
            want_compute = true;
        }
    }
    if (want_dm) {
        plans.push_back(KernelPlan{.name = KernelSpecName{"dm_0"}, .is_compute = false});
    }
    if (want_second_dm) {
        plans.push_back(KernelPlan{
            .name = KernelSpecName{"dm_1"}, .is_compute = false, .processor = DataMovementProcessor::RISCV_1});
    }
    if (want_compute) {
        plans.push_back(KernelPlan{.name = KernelSpecName{"compute_0"}, .is_compute = true});
    }

    const bool has_dfbs = (want_dm || want_second_dm) && want_compute;
    bool producer_assigned = false;
    for (KernelPlan& plan : plans) {
        if (!has_dfbs) {
            break;
        }
        if (plan.is_compute) {
            plan.binds_dfbs = true;
        } else if (!producer_assigned) {
            plan.binds_dfbs = true;
            producer_assigned = true;
        }
    }
    // Only one kernel may check semaphores, since the check leaves the value non-zero.
    for (KernelPlan& plan : plans) {
        if (!plan.is_compute) {
            plan.checks_sems = true;
            break;
        }
    }

    Group<DataflowBufferSpec> dataflow_buffers;
    Group<KernelSpec::DFBBinding> producer_bindings;
    Group<KernelSpec::DFBBinding> consumer_bindings;
    for (uint32_t i = 0; has_dfbs && i < num_dfbs; i++) {
        const DFBSpecName dfb_name{"dfb_" + std::to_string(i)};
        dataflow_buffers.push_back(DataflowBufferSpec{
            .unique_id = dfb_name,
            .entry_size = (i + 1) * entry_size_step,
            .num_entries = 1,
            // Required for any DFB bound to a compute kernel.
            .data_format_metadata = tt::DataFormat::Float16_b,
        });
        producer_bindings.push_back(KernelSpec::DFBBinding{
            .dfb_spec_name = dfb_name,
            .accessor_name = dfb_name.get(),
            .endpoint_type = KernelSpec::DFBBinding::EndpointType::PRODUCER,
        });
        consumer_bindings.push_back(KernelSpec::DFBBinding{
            .dfb_spec_name = dfb_name,
            .accessor_name = dfb_name.get(),
            .endpoint_type = KernelSpec::DFBBinding::EndpointType::CONSUMER,
        });
    }

    Group<SemaphoreSpec> semaphores;
    Group<KernelSpec::SemaphoreBinding> semaphore_bindings;
    for (uint32_t i = 0; i < num_sems; i++) {
        const SemaphoreSpecName sem_name{"sem_" + std::to_string(i)};
        semaphores.push_back(SemaphoreSpec{
            .unique_id = sem_name,
            .target_nodes = cr_set,
        });
        semaphore_bindings.push_back(KernelSpec::SemaphoreBinding{
            .semaphore_spec_name = sem_name,
            .accessor_name = sem_name.get(),
        });
    }

    Group<KernelSpec> kernels;
    Group<KernelSpecName> work_unit_kernels;
    for (KernelPlan& plan : plans) {
        std::tie(plan.unique_rt_args, plan.common_rt_args) = create_runtime_args(use_max_rt_args);

        const uint32_t outer_loop = use_max_loop ? max_loop : rand() % max_loop + 1;
        const uint32_t middle_loop = use_max_loop ? max_loop : rand() % max_loop + 1;
        const uint32_t inner_loop = use_max_loop ? max_loop : rand() % max_loop + 1;
        const uint32_t kernel_num_dfbs = plan.binds_dfbs ? dataflow_buffers.size() : 0;
        const uint32_t kernel_num_sems = plan.checks_sems ? num_sems : 0;

        KernelSpec::CompilerOptions::Defines defines;
        // NUM_DFBS would collide with the firmware's dfb::NUM_DFBS constant.
        defines.emplace("NUM_TEST_DFBS", std::to_string(kernel_num_dfbs));
        defines.emplace("NUM_TEST_SEMS", std::to_string(kernel_num_sems));

        std::variant<DataMovementHardwareConfig, ComputeHardwareConfig> hw_config;
        if (plan.is_compute) {
            hw_config = ComputeHardwareConfig{};
        } else {
            // Implicit sync takes a transaction id per DFB from a pool of 24.
            hw_config = DataMovementHardwareConfig{
                .config_1xx =
                    DataMovementHardwareConfig::DataMovement1XXConfig{
                        .processor = plan.processor, .noc = static_cast<NOC>(plan.processor)},
                .config_2xx =
                    DataMovementHardwareConfig::DataMovement2XXConfig{
                        .disable_dfb_implicit_sync_for_all = true,
                    },
            };
        }

        Group<KernelSpec::DFBBinding> dfb_bindings;
        if (plan.binds_dfbs) {
            dfb_bindings = plan.is_compute ? consumer_bindings : producer_bindings;
        }

        kernels.push_back(KernelSpec{
            .unique_id = plan.name,
            .source = std::filesystem::path{"tests/tt_metal/tt_metal/test_kernels/dataflow/unit_tests/command_queue/"
                                            "random_program_2_0.cpp"},
            .num_threads = 1,
            .compiler_options = {.defines = std::move(defines)},
            .dfb_bindings = dfb_bindings,
            .semaphore_bindings = plan.checks_sems ? semaphore_bindings : Group<KernelSpec::SemaphoreBinding>{},
            .compile_time_args =
                {{"outer_loop", outer_loop},
                 {"middle_loop", middle_loop},
                 {"inner_loop", inner_loop},
                 {"num_unique_rt_args", static_cast<uint32_t>(plan.unique_rt_args.size())},
                 {"num_common_rt_args", static_cast<uint32_t>(plan.common_rt_args.size())},
                 {"entry_size_step", entry_size_step}},
            .hw_config = hw_config,
            .advanced_options =
                KernelAdvancedOptions{
                    .num_runtime_varargs = static_cast<uint32_t>(plan.unique_rt_args.size()),
                    .num_common_runtime_varargs = static_cast<uint32_t>(plan.common_rt_args.size()),
                },
        });
        work_unit_kernels.push_back(plan.name);
    }

    ProgramSpec spec{
        .name = "random_program",
        .kernels = kernels,
        .dataflow_buffers = dataflow_buffers,
        .semaphores = semaphores,
        .work_units = {WorkUnitSpec{
            .name = "work_unit",
            .kernels = work_unit_kernels,
            .target_nodes = cr_set,
        }},
    };
    Program program(mesh_device, spec);

    ProgramRunArgs run_args;
    for (const KernelPlan& plan : plans) {
        if (plan.unique_rt_args.empty() && plan.common_rt_args.empty()) {
            continue;
        }
        ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = plan.name};
        for (const CoreRange& core_range : cr_set.ranges()) {
            for (const CoreCoord& core_coord : core_range) {
                kernel_run_args.advanced_options.runtime_varargs[core_coord] = plan.unique_rt_args;
            }
        }
        kernel_run_args.advanced_options.common_runtime_varargs = plan.common_rt_args;
        run_args.kernel_run_args.push_back(std::move(kernel_run_args));
    }
    if (!run_args.kernel_run_args.empty()) {
        program.set_program_run_args(run_args);
    }
    return program;
}

TEST_F(UnitMeshMultiCQSingleDeviceProgramFixture, TensixTestRandomizedProgram) {
    const bool is_quasar = this->arch_ == tt::ARCH::QUASAR;
    // Half the single-CQ budget, since the dispatch loop below repeats per command queue.
    uint32_t NUM_WORKLOADS = is_quasar ? 25 : 100;
    uint32_t MAX_LOOP = is_quasar ? 16 : 100;
    // Smaller page size for architectures with more DFB slots so all test CBs still fit in L1
    constexpr uint32_t l1_cb_test_budget = 1024 * 32;
    const uint32_t max_buffers = std::min(max_dfbs_, k_gen2_max_num_dfbs);
    uint32_t page_size = l1_cb_test_budget / max_dfbs_;

    if (this->arch_ == tt::ARCH::BLACKHOLE) {
        GTEST_SKIP();  // Running on second CQ is hanging on CI
    }

    // Make random
    auto random_seed = 0;  // (unsigned int)time(NULL);
    uint32_t seed = tt::parse_env("TT_METAL_SEED", random_seed);
    log_info(tt::LogTest, "Using Test Seed: {}", seed);
    srand(seed);

    CoreCoord worker_grid_size = device_->compute_with_storage_grid_size();
    CoreRange cr({0, 0}, {worker_grid_size.x - 1, worker_grid_size.y - 1});
    CoreRangeSet cr_set({cr});

    log_info(tt::LogTest, "Starting compile of {} programs now.", NUM_WORKLOADS);

    vector<distributed::MeshWorkload> workloads;
    for (uint32_t i = 0; i < NUM_WORKLOADS; i++) {
        workloads.push_back(distributed::MeshWorkload());
        distributed::MeshWorkload& workload = workloads.back();

        const bool use_max = i == 0;
        workload.add_program(
            this->device_range_,
            make_gen2_random_program(
                *device_,
                cr_set,
                MAX_LOOP,
                page_size,
                use_max ? max_buffers : rand() % max_buffers + 1,
                use_max ? NUM_SEMAPHORES : rand() % NUM_SEMAPHORES + 1,
                /*use_max_rt_args=*/use_max,
                /*use_max_loop=*/use_max));
    }

    for (uint8_t cq_id = 0; cq_id < device_->num_hw_cqs(); ++cq_id) {
        log_info(tt::LogTest, "Running {} MeshWorkloads on cq {} for cache warmup.", workloads.size(), (uint32_t)cq_id);
        // This loop caches program and runs
        for (distributed::MeshWorkload& wl : workloads) {
            distributed::EnqueueMeshWorkload(device_->mesh_command_queue(0), wl, false);
        }

        // This loops assumes already cached
        uint32_t NUM_ITERATIONS = is_quasar ? 2 : 500;  // TODO(agrebenisan): Bump this to 5000, saw hangs for very
                                                        // large number of iterations, need to come back to that
        const uint32_t log_interval = std::max<uint32_t>(NUM_ITERATIONS / 10, 1);

        log_info(
            tt::LogTest,
            "Running {} programs on cq {} for {} iterations now.",
            workloads.size(),
            (uint32_t)cq_id,
            NUM_ITERATIONS);
        for (uint32_t i = 0; i < NUM_ITERATIONS; i++) {
            auto rng = std::default_random_engine{};
            std::shuffle(std::begin(workloads), std::end(workloads), rng);
            if (i % log_interval == 0) {
                log_debug(
                    tt::LogTest,
                    "Enqueuing {} programs on cq {} for iter: {}/{} now.",
                    workloads.size(),
                    (uint32_t)cq_id,
                    i + 1,
                    NUM_ITERATIONS);
            }
            for (distributed::MeshWorkload& wl : workloads) {
                EnqueueMeshWorkload(device_->mesh_command_queue(0), wl, false);
            }
        }

        log_info(tt::LogTest, "Calling Finish.");
        Finish(device_->mesh_command_queue(cq_id));
    }
}

TEST_F(UnitMeshCQFixture, DISABLED_TensixTestFillDispatchCoreBuffer) {
    uint32_t NUM_ITER = 100000;
    for (const auto& device : devices_) {
        CoreCoord worker_grid_size = device->compute_with_storage_grid_size();

        CoreRange cr({0, 0}, {worker_grid_size.x - 1, worker_grid_size.y - 1});
        CoreRangeSet cr_set(cr);

        DummyProgramConfig dummy_program_config = {.cr_set = cr_set};

        EXPECT_TRUE(local_test_functions::test_dummy_EnqueueProgram_with_runtime_args(
            device, device->mesh_command_queue(0), dummy_program_config, 256, 256, 256, NUM_ITER));
    }
}

TEST_F(UnitMeshCQProgramFixture, TensixTestRandomizedProgram) {
    auto device = this->devices_.at(0);
    const bool is_quasar = device->arch() == ARCH::QUASAR;
    // Quasar only runs on the emulator, where a session is capped at 1800s.
    uint32_t NUM_WORKLOADS = is_quasar ? 50 : 100;
    uint32_t MAX_LOOP = is_quasar ? 16 : 100;
    // Smaller page size for architectures with more DFB slots so all test CBs still fit in L1
    constexpr uint32_t l1_cb_test_budget = 1024 * 32;
    const uint32_t max_buffers = std::min(max_dfbs_, k_gen2_max_num_dfbs);
    uint32_t page_size = l1_cb_test_budget / max_dfbs_;

    // Make random
    auto random_seed = 0;  // (unsigned int)time(NULL);
    uint32_t seed = tt::parse_env("TT_METAL_SEED", random_seed);
    log_info(tt::LogTest, "Using Test Seed: {}", seed);
    srand(seed);

    CoreCoord worker_grid_size = device->compute_with_storage_grid_size();
    CoreRange cr({0, 0}, {worker_grid_size.x - 1, worker_grid_size.y - 1});
    CoreRangeSet cr_set(cr);

    log_info(tt::LogTest, "Starting compile of {} programs now.", NUM_WORKLOADS);

    vector<distributed::MeshWorkload> workloads;
    for (uint32_t i = 0; i < NUM_WORKLOADS; i++) {
        workloads.push_back(distributed::MeshWorkload());
        distributed::MeshWorkload& workload = workloads.back();

        if (i % 10 == 0) {
            log_info(tt::LogTest, "Compiling program {} of {}", i + 1, NUM_WORKLOADS);
        }

        const bool use_max = i == 0;
        workload.add_program(
            this->device_range_,
            make_gen2_random_program(
                *device,
                cr_set,
                MAX_LOOP,
                page_size,
                use_max ? max_buffers : rand() % max_buffers + 1,
                use_max ? NUM_SEMAPHORES : rand() % NUM_SEMAPHORES + 1,
                /*use_max_rt_args=*/use_max,
                /*use_max_loop=*/use_max));
    }

    log_info(tt::LogTest, "Running {} programs for cache warmup.", workloads.size());
    // This loop caches program and runs
    for (distributed::MeshWorkload& wl : workloads) {
        distributed::EnqueueMeshWorkload(device->mesh_command_queue(0), wl, false);
    }

    // This loops assumes already cached
    uint32_t NUM_ITERATIONS = is_quasar ? 3 : 500;  // TODO(agrebenisan): Bump this to 5000, saw hangs for very large
                                                    // number of iterations, need to come back to that
    const uint32_t log_interval = std::max<uint32_t>(NUM_ITERATIONS / 10, 1);

    log_info(tt::LogTest, "Running {} programs for {} iterations now.", workloads.size(), NUM_ITERATIONS);
    for (uint32_t i = 0; i < NUM_ITERATIONS; i++) {
        auto rng = std::default_random_engine{};
        std::shuffle(std::begin(workloads), std::end(workloads), rng);
        if (i % log_interval == 0) {
            log_info(
                tt::LogTest, "Enqueuing {} programs for iter: {}/{} now.", workloads.size(), i + 1, NUM_ITERATIONS);
        }
        for (distributed::MeshWorkload& wl : workloads) {
            distributed::EnqueueMeshWorkload(device->mesh_command_queue(0), wl, false);
        }
    }

    log_info(tt::LogTest, "Calling Finish.");
    Finish(device->mesh_command_queue(0));
}

TEST_F(UnitMeshRandomProgramFixture, TensixTestSimplePrograms) {
    for (uint32_t i = 0; i < NUM_WORKLOADS; i++) {
        if (i % 10 == 0) {
            log_info(tt::LogTest, "Creating Program {}", i);
        }
        distributed::MeshWorkload workload;
        workload.add_program(device_range_, this->create_program_with_kernel(true));
        distributed::EnqueueMeshWorkload(device_->mesh_command_queue(0), workload, false);
    }

    Finish(device_->mesh_command_queue(0));
}

TEST_F(UnitMeshRandomProgramFixture, TensixTestAlternatingLargeAndSmallPrograms) {
    for (uint32_t i = 0; i < NUM_WORKLOADS; i++) {
        if (i % 10 == 0) {
            log_info(tt::LogTest, "Creating Program {}", i);
        }
        distributed::MeshWorkload workload;
        KernelProperties kernel_properties;
        if (i % 2 == 0) {
            kernel_properties = this->get_large_kernel_properties();
        } else {
            kernel_properties = this->get_small_kernel_properties();
        }

        workload.add_program(device_range_, this->create_program_with_kernel(false, kernel_properties));
        distributed::EnqueueMeshWorkload(device_->mesh_command_queue(0), workload, false);
    }

    Finish(device_->mesh_command_queue(0));
}

TEST_F(UnitMeshRandomProgramFixture, NIGHTLY_TensixTestLargeProgramFollowedBySmallPrograms) {
    for (uint32_t i = 0; i < NUM_WORKLOADS; i++) {
        if (i % 10 == 0) {
            log_info(tt::LogTest, "Creating Program {}", i);
        }
        distributed::MeshWorkload workload;
        ;
        KernelProperties kernel_properties;
        if (i == 0) {
            kernel_properties = this->get_large_kernel_properties();
        } else {
            kernel_properties = this->get_small_kernel_properties();
        }

        workload.add_program(device_range_, this->create_program_with_kernel(false, kernel_properties));
        distributed::EnqueueMeshWorkload(device_->mesh_command_queue(0), workload, false);
    }

    Finish(device_->mesh_command_queue(0));
}

TEST_F(UnitMeshRandomProgramFixture, TensixTestLargeProgramInBetweenFiveSmallPrograms) {
    for (uint32_t i = 0; i < NUM_WORKLOADS; i++) {
        if (i % 10 == 0) {
            log_info(tt::LogTest, "Creating Program {}", i);
        }
        distributed::MeshWorkload workload;
        KernelProperties kernel_properties;
        if (i % 6 == 0) {
            kernel_properties = this->get_large_kernel_properties();
        } else {
            kernel_properties = this->get_small_kernel_properties();
        }

        workload.add_program(device_range_, this->create_program_with_kernel(false, kernel_properties));
        distributed::EnqueueMeshWorkload(device_->mesh_command_queue(0), workload, false);
    }

    Finish(device_->mesh_command_queue(0));
}

}  // namespace stress_tests

}  // namespace tt::tt_metal
