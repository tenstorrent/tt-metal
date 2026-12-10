// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <algorithm>
#include <map>
#include <memory>
#include <optional>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <variant>
#include <vector>

#include <fmt/base.h>
#include <gtest/gtest.h>

#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/mesh/allocator.hpp>
#include <tt_stl/assert.hpp>
#include <tt-metalium/workload/specification/compute_modes.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/data_formats/data_format.hpp>
#include <tt-metalium/execution/slow_dispatch.hpp>
#include <tt_stl/span.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>

#include "device_fixture.hpp"
#include "quasar_skip.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"
#include <tt-umd/types/xy_pair.hpp>

// Access to internal API: ProgramImpl::num_kernel, get_kernel
#include "impl/program/program_impl.hpp"
#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include "distributed/mesh_device_impl.hpp"

using namespace tt;
using namespace tt::tt_metal;

namespace unit_tests::runtime_args {

// Metal 2.0 on Quasar reserves DM0 and DM1 for runtime use, leaving DM2..DM7 (6 cores) for user kernels.
// See: docs/source/tt-metalium/tt_metal/apis/host_apis/metal_2.0/metal2_migration_guide_quasar.md
constexpr uint32_t kQuasarReservedDms = 2;
constexpr uint32_t kQuasarFirstUserDm = kQuasarReservedDms;
constexpr uint32_t kQuasarNumUserDms = 6;

enum class KernelType {
    DATA_MOVEMENT = 0,
    COMPUTE = 1,
};

uint32_t get_runtime_arg_addr(
    uint32_t l1_unreserved_base, tt_metal::HalProcessorClassType processor_class, int processor_id, bool is_common) {
    uint32_t result_base = 0;

    // Spread results out a bit, overly generous
    constexpr uint32_t runtime_args_space = 1024 * sizeof(uint32_t);

    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    uint32_t num_dm = hal.get_processor_types_count(
        HalProgrammableCoreType::TENSIX, ttsl::as_underlying_type(tt::tt_metal::HalProcessorClassType::DM));

    switch (processor_class) {
        case tt::tt_metal::HalProcessorClassType::DM:
            TT_FATAL(
                0 <= processor_id && processor_id < num_dm,
                "processor_id {} must be 0 to {} for DM",
                processor_id,
                num_dm - 1);
            result_base = l1_unreserved_base + processor_id * runtime_args_space;
            break;
        case tt::tt_metal::HalProcessorClassType::COMPUTE:
            result_base = l1_unreserved_base + num_dm * runtime_args_space;
            break;
        default: TT_THROW("Unknown processor");
    }

    // Common args go after all unique arg slots
    uint32_t total_processors = hal.get_num_risc_processors(HalProgrammableCoreType::TENSIX);
    uint32_t offset = is_common ? total_processors * runtime_args_space : 0;
    // Always return the cached L1 address. Host reads/writes go over the NOC (no cache) and must use
    // the cached address; only DM cores access the uncached alias, which they add device-side.
    return (result_base + offset);
};

distributed::MeshWorkload initialize_program_data_movement_rta(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const CoreRangeSet& core_range_set,
    uint32_t num_unique_rt_args,
    bool common_rtas = false) {
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    uint32_t rta_base_dm = get_runtime_arg_addr(
        mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1),
        tt::tt_metal::HalProcessorClassType::DM,
        0,
        common_rtas);
    // MAX_DMS is only consumed inside the kernel's `#ifdef COMPILE_FOR_DM` block,
    // which is Quasar-only (gen1 compiles for COMPILE_FOR_BRISC/NCRISC instead),
    // so defining it unconditionally is harmless on gen1.
    uint32_t max_dms = MetalContext::instance().hal().get_processor_types_count(
        HalProgrammableCoreType::TENSIX, ttsl::as_underlying_type(HalProcessorClassType::DM));
    KernelSpec::CompilerOptions::Defines dm_defines = {
        {"DATA_MOVEMENT", "1"},
        {"NUM_RUNTIME_ARGS", std::to_string(num_unique_rt_args)},
        {"RESULTS_ADDR", std::to_string(rta_base_dm)},
        {"MAX_DMS", std::to_string(max_dms)}};
    if (common_rtas) {
        dm_defines.emplace("COMMON_RUNTIME_ARGS", "1");
    }

    const KernelSpecName KERNEL{"dm_runtime_args"};

    // DM config is chosen per arch; WH/BH pins processor/NOC via config_1xx. On Quasar all 6
    // user DMs (DM2..DM7) run the kernel; on WH/BH the legacy DM was a single RISCV_0 thread.
    DataMovementHardwareConfig dm_cfg;
    if (mesh_device->arch() == tt::ARCH::QUASAR) {
        dm_cfg = DataMovementHardwareConfig{};
    } else {
        dm_cfg = DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = tt_metal::DataMovementProcessor::RISCV_0,
                    .noc = tt_metal::NOC::RISCV_0_default,
                },
        };
    }
    const bool is_quasar = MetalContext::instance().hal().get_arch() == tt::ARCH::QUASAR;
    const uint32_t num_threads = is_quasar ? kQuasarNumUserDms : 1u;

    KernelSpec kernel_spec{
        .unique_id = KERNEL,
        .source =

            "tests/tt_metal/tt_metal/test_kernels/misc/runtime_args_kernel_2_0.cpp",
        .num_threads = num_threads,
        .compiler_options = {.defines = dm_defines},
        .hw_config = dm_cfg,
        .advanced_options =
            tt_metal::experimental::KernelAdvancedOptions{
                .num_runtime_varargs = common_rtas ? 0u : num_unique_rt_args,
                .num_common_runtime_varargs = common_rtas ? num_unique_rt_args : 0u,
            },
    };

    WorkUnitSpec wu{
        .name = "main",
        .kernels = {KERNEL},
        .target_nodes = core_range_set,
    };
    ProgramSpec spec{
        .name = "dm_runtime_args",
        .kernels = {kernel_spec},
        .work_units = {wu},
    };
    Program program(*mesh_device, spec);

    workload.add_program(device_range, std::move(program));
    return workload;
}

ProgramRunArgs make_data_movement_program_run_args(
    const std::map<CoreCoord, std::vector<uint32_t>>& core_to_rt_args,
    const std::vector<uint32_t>& common_runtime_args = {}) {
    ProgramRunArgs::KernelRunArgs kernel_args{.kernel = KernelSpecName{"dm_runtime_args"}};
    for (const auto& [core, runtime_args] : core_to_rt_args) {
        kernel_args.advanced_options.runtime_varargs[core] = runtime_args;
    }
    kernel_args.advanced_options.common_runtime_varargs = common_runtime_args;

    ProgramRunArgs params;
    params.kernel_run_args.push_back(std::move(kernel_args));
    return params;
}

// Quasar-specific helper - handles all Quasar DM kernel patterns
std::pair<distributed::MeshWorkload, std::vector<std::string>> initialize_program_data_movement_rta_quasar(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const CoreRangeSet& core_range_set,
    uint32_t num_runtime_args,
    bool common_rtas,
    uint32_t num_kernels,
    uint32_t dm_processors_per_kernel) {
    TT_ASSERT(MetalContext::instance().hal().get_arch() == tt::ARCH::QUASAR, "This helper is only for Quasar");

    TT_ASSERT(
        dm_processors_per_kernel <= kQuasarNumUserDms,
        "dm_processors_per_kernel ({}) exceeds the {} user DMs available on Quasar Metal 2.0",
        dm_processors_per_kernel,
        kQuasarNumUserDms);

    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    // The kernel uses raw `hartid` (= 2..7 for Quasar user DMs) as the L1 slot index,
    // so anchor RESULTS_ADDR at the DM0 slot to keep the kernel's stride math (MAX_DMS) correct.
    uint32_t rta_base = get_runtime_arg_addr(
        mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1),
        tt::tt_metal::HalProcessorClassType::DM,
        0,
        common_rtas);

    uint32_t max_dms = MetalContext::instance().hal().get_processor_types_count(
        HalProgrammableCoreType::TENSIX, ttsl::as_underlying_type(HalProcessorClassType::DM));
    KernelSpec::CompilerOptions::Defines defines_vec = {
        {"DATA_MOVEMENT", "1"},
        {"NUM_RUNTIME_ARGS", std::to_string(num_runtime_args)},
        {"RESULTS_ADDR", std::to_string(rta_base)},
        {"MAX_DMS", std::to_string(max_dms)}};
    if (common_rtas) {
        defines_vec.emplace("COMMON_RUNTIME_ARGS", "1");
    }

    std::vector<std::string> kernel_names(num_kernels);
    std::vector<KernelSpec> kernel_specs;
    std::vector<KernelSpecName> wu_kernel_names;
    kernel_specs.reserve(num_kernels);
    wu_kernel_names.reserve(num_kernels);

    for (uint32_t k = 0; k < num_kernels; k++) {
        kernel_names[k] = "dm_kernel_" + std::to_string(k);
        kernel_specs.push_back(KernelSpec{
            .unique_id = KernelSpecName{kernel_names[k]},
            .source =

                "tests/tt_metal/tt_metal/test_kernels/misc/runtime_args_kernel_2_0.cpp",
            .num_threads = dm_processors_per_kernel,
            .compiler_options = {.defines = defines_vec},
            .hw_config = DataMovementHardwareConfig{},
            .advanced_options =
                tt_metal::experimental::KernelAdvancedOptions{
                    .num_runtime_varargs = num_runtime_args,
                    .num_common_runtime_varargs = common_rtas ? static_cast<size_t>(num_runtime_args) : size_t{0},
                },
        });
        wu_kernel_names.push_back(KernelSpecName{kernel_names[k]});
    }

    WorkUnitSpec main_wu{
        .name = "main",
        .kernels = wu_kernel_names,
        .target_nodes = core_range_set,
    };

    ProgramSpec spec{
        .name = "quasar_crta_test",
        .kernels = kernel_specs,
        .work_units = {main_wu},
    };
    Program program(*mesh_device, spec);

    workload.add_program(device_range, std::move(program));
    return {std::move(workload), kernel_names};
}

KernelSpecName compute_rta_kernel_name(size_t kernel_idx) {
    return KernelSpecName{"compute_runtime_args_" + std::to_string(kernel_idx)};
}

// Builds a Metal 2.0 program with one compute KernelSpec per entry of core_range_sets. Each kernel reads
// num_unique_rt_args positional runtime args and num_common_rt_args positional common runtime args, adds a fixed
// increment to each and writes the results to L1 (see increment_runtime_arg_2_0.cpp).
//
// By default every core gets num_unique_rt_args runtime args. If unique_rt_args_per_core is given, it holds the
// number of runtime args each core is given instead (cores that are not listed get none); the kernel still reads
// num_unique_rt_args of them, so a core with fewer just increments unused memory.
distributed::MeshWorkload initialize_program_compute(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const std::vector<CoreRangeSet>& core_range_sets,
    uint32_t num_unique_rt_args,
    uint32_t num_common_rt_args,
    const std::map<CoreCoord, uint32_t>* unique_rt_args_per_core = nullptr) {
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);

    // Tell kernel how many unique and common RT args to expect. Will increment each.
    uint32_t rta_base_compute = get_runtime_arg_addr(
        mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1),
        tt::tt_metal::HalProcessorClassType::COMPUTE,
        0,
        false);
    uint32_t common_rta_base_compute = get_runtime_arg_addr(
        mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1),
        tt::tt_metal::HalProcessorClassType::COMPUTE,
        0,
        true);

    std::vector<KernelSpec> kernel_specs;
    std::vector<WorkUnitSpec> work_units;
    for (size_t i = 0; i < core_range_sets.size(); i++) {
        experimental::KernelAdvancedOptions advanced_options{
            .num_runtime_varargs = unique_rt_args_per_core ? 0u : num_unique_rt_args,
            .num_common_runtime_varargs = num_common_rt_args,
        };
        // num_runtime_varargs_per_node is deprecated. It is used here because it is the subject of the two tests
        // that pass unique_rt_args_per_core (TensixSetRuntimeArgsSubsetOfCoresCompute and
        // TensixSetRuntimeArgsVaryingLengthPerCore): they check that cores of one kernel can have different numbers
        // of unique runtime args, and Metal 2.0 has no other way to say that.
        if (unique_rt_args_per_core) {
            for (const CoreRange& core_range : core_range_sets[i].ranges()) {
                for (const CoreCoord& core : core_range) {
                    auto it = unique_rt_args_per_core->find(core);
                    if (it != unique_rt_args_per_core->end() && it->second > 0) {
                        advanced_options.num_runtime_varargs_per_node.emplace(core, it->second);
                    }
                }
            }
        }
        kernel_specs.push_back(KernelSpec{
            .unique_id = compute_rta_kernel_name(i),
            .source = "tests/tt_metal/tt_metal/test_kernels/compute/increment_runtime_arg_2_0.cpp",
            .compile_time_args =
                {{"num_unique_rt_args", num_unique_rt_args},
                 {"num_common_rt_args", num_common_rt_args},
                 {"rt_args_base", rta_base_compute},
                 {"common_rt_args_base", common_rta_base_compute}},
            .hw_config =
                ComputeHardwareConfig{
                    .fpu_math_fidelity = MathFidelity::HiFi4,
                    .enable_32_bit_dest = false,
                },
            .advanced_options = advanced_options,
        });
        work_units.push_back(WorkUnitSpec{
            .name = "work_unit_" + std::to_string(i),
            .kernels = {compute_rta_kernel_name(i)},
            .target_nodes = core_range_sets[i],
        });
    }

    ProgramSpec spec{
        .name = "compute_runtime_args",
        .kernels = kernel_specs,
        .work_units = work_units,
    };
    workload.add_program(device_range, Program(*mesh_device, spec));
    return workload;
}

// Run args for a program made by initialize_program_compute with the same core_range_sets. A core that is missing
// from core_to_rt_args (or has no args there) is given no runtime args.
ProgramRunArgs make_compute_program_run_args(
    const std::vector<CoreRangeSet>& core_range_sets,
    const std::map<CoreCoord, std::vector<uint32_t>>& core_to_rt_args,
    const std::vector<uint32_t>& common_runtime_args) {
    ProgramRunArgs params;
    for (size_t i = 0; i < core_range_sets.size(); i++) {
        ProgramRunArgs::KernelRunArgs kernel_args{.kernel = compute_rta_kernel_name(i)};
        for (const CoreRange& core_range : core_range_sets[i].ranges()) {
            for (const CoreCoord& core : core_range) {
                auto it = core_to_rt_args.find(core);
                if (it != core_to_rt_args.end() && !it->second.empty()) {
                    kernel_args.advanced_options.runtime_varargs[core] = it->second;
                }
            }
        }
        kernel_args.advanced_options.common_runtime_varargs = common_runtime_args;
        params.kernel_run_args.push_back(std::move(kernel_args));
    }
    return params;
}

// Two disjoint core ranges for the multi-core compute tests. On a compute grid of at least 6x6 these are the ranges
// the tests have always used. On a smaller grid (e.g. the 2x1 compute grid of the Quasar 2x3_DISPATCH device) each
// range is a single core. Empty if the device has fewer than two compute cores.
std::optional<std::pair<CoreRange, CoreRange>> pick_two_core_ranges(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
    if (grid.x >= 6 && grid.y >= 6) {
        return std::make_pair(CoreRange(CoreCoord(0, 0), CoreCoord(1, 1)), CoreRange(CoreCoord(3, 3), CoreCoord(5, 5)));
    }
    if (grid.x >= 2 && grid.y >= 1) {
        return std::make_pair(CoreRange(CoreCoord(0, 0)), CoreRange(CoreCoord(1, 0)));
    }
    if (grid.x >= 1 && grid.y >= 2) {
        return std::make_pair(CoreRange(CoreCoord(0, 0)), CoreRange(CoreCoord(0, 1)));
    }
    return std::nullopt;
}

// Verify the runtime args for a single core (apply optional non-zero increment amounts to values written to match
// compute kernel)
void verify_core_rt_args(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    bool is_common,
    CoreCoord core,
    uint32_t base_addr,
    const std::vector<uint32_t>& written_args,
    const uint32_t incr_val) {
    std::vector<uint32_t> observed_args;
    slow_dispatch::ReadFromL1(*mesh_device, core, base_addr, written_args.size() * sizeof(uint32_t), observed_args);

    for (size_t i = 0; i < written_args.size(); i++) {
        uint32_t expected_result = written_args.at(i) + incr_val;
        log_debug(
            tt::LogTest,
            "Validating {} Args. Core: {} at addr: 0x{:x} idx: {} - Expected: {:#x} Observed: {:#x}",
            is_common ? "Common" : "Unique",
            core.str(),
            base_addr,
            i,
            expected_result,
            observed_args[i]);
        EXPECT_EQ(observed_args.at(i), expected_result) << (is_common ? "(common rta)" : "(unique rta)");
    }
}

// Iterate over all cores unique and common runtime args, and verify they match expected values.
void verify_results(
    bool are_args_incremented,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const distributed::MeshWorkload& workload,
    const std::map<CoreCoord, std::vector<uint32_t>>& core_to_rt_args,
    const std::vector<uint32_t>& common_rt_args = {}) {
    // These increment amounts model what is done by compute kernel in this test.
    uint32_t unique_arg_incr_val = are_args_incremented ? 10 : 0;
    uint32_t common_arg_incr_val = are_args_incremented ? 100 : 0;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    const auto& program = workload.get_programs().at(device_range);

    // A Quasar data-movement kernel (runtime_args_kernel_2_0.cpp) runs on the user DMs (DM2..DM7), not on DM0, but
    // publishes relative to RESULTS_ADDR, which initialize_program_data_movement_rta anchors at the DM0 slot:
    // every DM writes the unique args to the start of that slot, and DM<hartid> writes the common args
    // kCommonRTASeparation + hartid * num_common_args words into it.
    const bool is_quasar = mesh_device->arch() == tt::ARCH::QUASAR;

    for (size_t kernel_id = 0; kernel_id < program.impl().num_kernels(); kernel_id++) {
        const auto kernel = program.impl().get_kernel(kernel_id);
        const bool is_quasar_dm_kernel =
            is_quasar && kernel->get_kernel_processor_class() == tt::tt_metal::HalProcessorClassType::DM;
        auto rt_args_base_addr = get_runtime_arg_addr(
            mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1),
            kernel->get_kernel_processor_class(),
            is_quasar_dm_kernel ? 0 : kernel->get_kernel_processor_type(0),
            false);

        // Verify Unique RT Args (per core)
        for (const auto& logical_core : kernel->cores_with_runtime_args()) {
            const auto& expected_rt_args = core_to_rt_args.at(logical_core);
            auto rt_args = kernel->runtime_args(logical_core);
            EXPECT_EQ(rt_args, expected_rt_args) << "(unique rta)";

            verify_core_rt_args(
                mesh_device, false, logical_core, rt_args_base_addr, expected_rt_args, unique_arg_incr_val);
        }

        // Verify common RT Args (same for all cores) if they exist.
        if (!common_rt_args.empty()) {
            // Where each processor that runs the kernel publishes the common args.
            std::vector<uint32_t> common_rt_args_addrs;
            if (is_quasar_dm_kernel) {
                constexpr uint32_t kCommonRTASeparation = 1024;
                const uint32_t results_addr = get_runtime_arg_addr(
                    mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1),
                    tt::tt_metal::HalProcessorClassType::DM,
                    0,
                    true);
                for (uint32_t dm_id = kQuasarFirstUserDm; dm_id < kQuasarFirstUserDm + kQuasarNumUserDms; dm_id++) {
                    common_rt_args_addrs.push_back(
                        results_addr + ((kCommonRTASeparation + dm_id * common_rt_args.size()) * sizeof(uint32_t)));
                }
            } else {
                common_rt_args_addrs.push_back(get_runtime_arg_addr(
                    mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1),
                    kernel->get_kernel_processor_class(),
                    kernel->get_kernel_processor_type(0),
                    true));
            }

            for (auto& core_range : kernel->logical_coreranges()) {
                for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
                    for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                        CoreCoord logical_core({x, y});
                        auto rt_args = kernel->common_runtime_args();
                        EXPECT_EQ(rt_args, common_rt_args) << "(common rta)";
                        for (uint32_t common_rt_args_base_addr : common_rt_args_addrs) {
                            verify_core_rt_args(
                                mesh_device,
                                true,
                                logical_core,
                                common_rt_args_base_addr,
                                common_rt_args,
                                common_arg_incr_val);
                        }
                    }
                }
            }
        }
    }
}

// `per_user_dm_crtas` is indexed by user-DM index (0..kQuasarNumUserDms-1), corresponding to
// physical DMs DM2..DM(2+kQuasarNumUserDms-1). DM0/DM1 are reserved by Metal 2.0 runtime.
// The kernel uses raw `hartid` (= 2..7) to index into a MAX_DMS-wide L1 region anchored at DM0's slot.
void verify_quasar_crtas(
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    const CoreCoord& core,
    const std::vector<std::vector<uint32_t>>& per_user_dm_crtas,
    bool expect_shared_address) {
    uint32_t l1_base = mesh_device->allocator()->get_base_allocator_addr(tt::tt_metal::HalMemType::L1);
    uint32_t results_base = get_runtime_arg_addr(l1_base, tt::tt_metal::HalProcessorClassType::DM, 0, true);
    uint32_t max_dms = MetalContext::instance().hal().get_processor_types_count(
        HalProgrammableCoreType::TENSIX, ttsl::as_underlying_type(HalProcessorClassType::DM));

    uint32_t num_verified_user_dms = per_user_dm_crtas.size();
    TT_ASSERT(
        num_verified_user_dms <= kQuasarNumUserDms,
        "per_user_dm_crtas.size() ({}) exceeds the {} user DMs available on Quasar Metal 2.0",
        num_verified_user_dms,
        kQuasarNumUserDms);

    constexpr uint32_t kCommonRTASeparation = 1024;
    // For this test, all CRTAs in all kernels are the same size
    const uint32_t num_crtas = per_user_dm_crtas[0].size();
    std::vector<uint32_t> crta_addrs;

    for (uint32_t user_dm_idx = 0; user_dm_idx < num_verified_user_dms; user_dm_idx++) {
        uint32_t physical_dm_id = kQuasarFirstUserDm + user_dm_idx;
        const auto& expected_crtas = per_user_dm_crtas[user_dm_idx];
        uint32_t crta_addr = results_base + ((kCommonRTASeparation + physical_dm_id * num_crtas) * sizeof(uint32_t));

        std::vector<uint32_t> observed;
        slow_dispatch::ReadFromL1(*mesh_device, core, crta_addr, num_crtas * sizeof(uint32_t), observed);

        for (size_t j = 0; j < num_crtas; j++) {
            EXPECT_EQ(observed[j], expected_crtas[j]) << "DM" << physical_dm_id << " CRTA[" << j << "]";
        }
    }

    uint32_t addr_base = results_base + ((kCommonRTASeparation + max_dms * num_crtas) * sizeof(uint32_t));
    for (uint32_t user_dm_idx = 0; user_dm_idx < num_verified_user_dms; user_dm_idx++) {
        uint32_t physical_dm_id = kQuasarFirstUserDm + user_dm_idx;
        uint32_t addr_offset = addr_base + (physical_dm_id * sizeof(uint32_t));
        std::vector<uint32_t> addr;
        slow_dispatch::ReadFromL1(*mesh_device, core, addr_offset, sizeof(uint32_t), addr);
        crta_addrs.push_back(addr[0]);
    }

    if (expect_shared_address) {
        // All DMs should have same CRTA address
        for (size_t i = 1; i < crta_addrs.size(); i++) {
            EXPECT_EQ(crta_addrs[0], crta_addrs[i]) << "All DMs should share same CRTA L1 address";
        }
    } else {
        // All DMs should have different CRTA addresses
        for (size_t i = 0; i < crta_addrs.size(); i++) {
            for (size_t j = i + 1; j < crta_addrs.size(); j++) {
                uint32_t physical_dm_i = kQuasarFirstUserDm + i;
                uint32_t physical_dm_j = kQuasarFirstUserDm + j;
                EXPECT_NE(crta_addrs[i], crta_addrs[j]) << "DM" << physical_dm_i << " and DM" << physical_dm_j
                                                        << " have same CRTA address: 0x" << std::hex << crta_addrs[i];
            }
        }
    }
}

}  // namespace unit_tests::runtime_args

namespace tt::tt_metal {

// Write unique and common runtime args to device and readback to verify written correctly.
TEST_F(MeshDeviceFixture, TensixLegallyModifyRTArgsDataMovement) {
    for (auto& mesh_device : this->devices_) {
        const auto core_ranges = unit_tests::runtime_args::pick_two_core_ranges(mesh_device);
        if (!core_ranges) {
            const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
            GTEST_SKIP() << "Needs at least 2 compute cores; this device has a " << grid.x << "x" << grid.y
                         << " compute grid.";
        }
        // First run the program with the initial runtime args
        const auto& [first_core_range, second_core_range] = *core_ranges;
        CoreRangeSet core_range_set(std::vector{first_core_range, second_core_range});
        auto& cq = mesh_device->mesh_command_queue();
        auto workload = unit_tests::runtime_args::initialize_program_data_movement_rta(mesh_device, core_range_set, 2);
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        auto& program = workload.get_programs().at(device_range);
        ASSERT_TRUE(program.impl().num_kernels() == 1);
        std::vector<uint32_t> initial_runtime_args = {0xfeadbeef, 0xabababab};

        std::map<CoreCoord, std::vector<uint32_t>> core_to_rt_args;
        for (auto core_range : core_range_set.ranges()) {
            for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
                for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                    CoreCoord logical_core(x, y);
                    core_to_rt_args[logical_core] = initial_runtime_args;
                }
            }
        }
        program.set_program_run_args(unit_tests::runtime_args::make_data_movement_program_run_args(core_to_rt_args));

        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        unit_tests::runtime_args::verify_results(false, mesh_device, workload, core_to_rt_args);

        std::vector<uint32_t> second_runtime_args = {0x12341234, 0xcafecafe};
        for (auto x = first_core_range.start_coord.x; x <= first_core_range.end_coord.x; x++) {
            for (auto y = first_core_range.start_coord.y; y <= first_core_range.end_coord.y; y++) {
                CoreCoord logical_core(x, y);
                core_to_rt_args[logical_core] = second_runtime_args;
            }
        }
        program.set_program_run_args(unit_tests::runtime_args::make_data_movement_program_run_args(core_to_rt_args));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        unit_tests::runtime_args::verify_results(false, mesh_device, workload, core_to_rt_args);

        auto workload2 =
            unit_tests::runtime_args::initialize_program_data_movement_rta(mesh_device, core_range_set, 4, true);
        auto& program2 = workload2.get_programs().at(device_range);
        // Set common runtime args, automatically sent to all cores used by kernel.
        std::vector<uint32_t> common_runtime_args = {0x30303030, 0x60606060, 0x90909090, 1234};
        program2.set_program_run_args(
            unit_tests::runtime_args::make_data_movement_program_run_args({}, common_runtime_args));
        distributed::EnqueueMeshWorkload(cq, workload2, false);
        distributed::Finish(cq);
        unit_tests::runtime_args::verify_results(false, mesh_device, workload2, core_to_rt_args, common_runtime_args);
    }
}

TEST_F(MeshDeviceFixture, TensixLegallyModifyRTArgsCompute) {
    for (auto& mesh_device : this->devices_) {
        auto& cq = mesh_device->mesh_command_queue();
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        const auto core_ranges = unit_tests::runtime_args::pick_two_core_ranges(mesh_device);
        if (!core_ranges) {
            const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
            GTEST_SKIP() << "Needs at least 2 compute cores; this device has a " << grid.x << "x" << grid.y
                         << " compute grid.";
        }
        // First run the program with the initial runtime args
        const auto& [first_core_range, second_core_range] = *core_ranges;
        CoreRangeSet core_range_set(std::vector{first_core_range, second_core_range});
        std::vector<uint32_t> initial_runtime_args = {0xfeadbeee, 0xabababab};
        std::vector<uint32_t> common_runtime_args = {0x11001100, 0x22002200, 0x33003300, 0x44004400};
        auto workload = unit_tests::runtime_args::initialize_program_compute(
            mesh_device, {core_range_set}, initial_runtime_args.size(), common_runtime_args.size());

        auto& program = workload.get_programs().at(device_range);

        std::map<CoreCoord, std::vector<uint32_t>> core_to_rt_args;
        for (auto core_range : core_range_set.ranges()) {
            for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
                for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                    CoreCoord logical_core(x, y);
                    core_to_rt_args[logical_core] = initial_runtime_args;
                }
            }
        }

        // Common runtime args are automatically sent to all cores used by kernel.
        program.set_program_run_args(unit_tests::runtime_args::make_compute_program_run_args(
                {core_range_set}, core_to_rt_args, common_runtime_args));

        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        unit_tests::runtime_args::verify_results(true, mesh_device, workload, core_to_rt_args, common_runtime_args);
    }
}

// Don't give all cores of the kernel unique runtime args. Verify that correct offset used to access common runtime
// args.
TEST_F(MeshDeviceFixture, TensixSetRuntimeArgsSubsetOfCoresCompute) {
    for (auto& mesh_device : this->devices_) {
        auto& cq = mesh_device->mesh_command_queue();
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        const auto core_ranges = unit_tests::runtime_args::pick_two_core_ranges(mesh_device);
        if (!core_ranges) {
            const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
            GTEST_SKIP() << "Needs at least 2 compute cores; this device has a " << grid.x << "x" << grid.y
                         << " compute grid.";
        }
        // First run the program with the initial runtime args
        const auto& [first_core_range, second_core_range] = *core_ranges;
        CoreRangeSet core_range_set(std::vector{first_core_range, second_core_range});
        std::vector<uint32_t> initial_runtime_args = {0xfeadbeee, 0xabababab};
        std::vector<uint32_t> common_runtime_args = {0x11001100, 0x22002200, 0x33003300, 0x44004400};

        // Unique runtime args on the first core range only.
        std::map<CoreCoord, std::vector<uint32_t>> core_to_rt_args;
        std::map<CoreCoord, uint32_t> unique_rt_args_per_core;
        for (auto x = first_core_range.start_coord.x; x <= first_core_range.end_coord.x; x++) {
            for (auto y = first_core_range.start_coord.y; y <= first_core_range.end_coord.y; y++) {
                CoreCoord logical_core(x, y);
                core_to_rt_args[logical_core] = initial_runtime_args;
                unique_rt_args_per_core[logical_core] = initial_runtime_args.size();
            }
        }

        auto workload = unit_tests::runtime_args::initialize_program_compute(
            mesh_device,
            {core_range_set},
            initial_runtime_args.size(),
            common_runtime_args.size(),
            &unique_rt_args_per_core);
        auto& program = workload.get_programs().at(device_range);

        // Common runtime args are automatically sent to all cores used by kernel.
        program.set_program_run_args(unit_tests::runtime_args::make_compute_program_run_args(
                {core_range_set}, core_to_rt_args, common_runtime_args));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        unit_tests::runtime_args::verify_results(true, mesh_device, workload, core_to_rt_args, common_runtime_args);
    }
}

// Different unique runtime args per core. Not overly special, but verify that it works.
TEST_F(MeshDeviceFixture, TensixSetRuntimeArgsUniqueValuesCompute) {
    for (auto& mesh_device : this->devices_) {
        auto& cq = mesh_device->mesh_command_queue();
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        const auto core_ranges = unit_tests::runtime_args::pick_two_core_ranges(mesh_device);
        if (!core_ranges) {
            const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
            GTEST_SKIP() << "Needs at least 2 compute cores; this device has a " << grid.x << "x" << grid.y
                         << " compute grid.";
        }
        // First run the program with the initial runtime args
        const auto& [first_core_range, second_core_range] = *core_ranges;
        CoreRangeSet core_range_set(std::vector{first_core_range, second_core_range});
        std::vector<uint32_t> common_runtime_args = {0x11001100, 0x22002200, 0x33003300, 0x44004400};
        auto workload = unit_tests::runtime_args::initialize_program_compute(
            mesh_device, {core_range_set}, 2, common_runtime_args.size());
        auto& program = workload.get_programs().at(device_range);

        std::map<CoreCoord, std::vector<uint32_t>> core_to_rt_args;
        for (auto core_range : core_range_set.ranges()) {
            for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
                for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                    CoreCoord logical_core(x, y);
                    // Generate an rt arg val based on x and y.
                    uint32_t val_offset = (x * 100) + (y * 10);
                    core_to_rt_args[logical_core] = {101 + val_offset, 202 + val_offset};
                }
            }
        }

        // Common runtime args are automatically sent to all cores used by kernel.
        program.set_program_run_args(unit_tests::runtime_args::make_compute_program_run_args(
                {core_range_set}, core_to_rt_args, common_runtime_args));

        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        unit_tests::runtime_args::verify_results(true, mesh_device, workload, core_to_rt_args, common_runtime_args);
    }
}

// Some cores have more unique runtime args than others. Unused in kernel, but API supports it, so verify it works and
// that common runtime args are appropriately offset by amount from core(s) with most unique runtime args.
TEST_F(MeshDeviceFixture, TensixSetRuntimeArgsVaryingLengthPerCore) {
    for (auto& mesh_device : this->devices_) {
        auto& cq = mesh_device->mesh_command_queue();
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        const auto core_ranges = unit_tests::runtime_args::pick_two_core_ranges(mesh_device);
        if (!core_ranges) {
            const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
            GTEST_SKIP() << "Needs at least 2 compute cores; this device has a " << grid.x << "x" << grid.y
                         << " compute grid.";
        }
        // First run the program with the initial runtime args
        const auto& [first_core_range, second_core_range] = *core_ranges;
        CoreRangeSet core_range_set(std::vector{first_core_range, second_core_range});
        std::vector<uint32_t> common_runtime_args = {0x11001100, 0x22002200, 0x33003300, 0x44004400};

        // Generate rt args length and val based on x,y arbitrarily. Also figure out max number of unique runtime
        // args across all cores, so kernel can attempt to increment that many unique rt args per core. Kernels
        // with fewer will just increment unused memory, no big deal.
        uint32_t max_unique_rt_args = 0;
        std::map<CoreCoord, std::vector<uint32_t>> core_to_rt_args;
        std::map<CoreCoord, uint32_t> unique_rt_args_per_core;
        for (auto core_range : core_range_set.ranges()) {
            for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
                for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                    CoreCoord logical_core(x, y);
                    uint32_t val_offset = (x * 100) + (y * 10);
                    uint32_t num_rt_args = 2 + x + y;
                    max_unique_rt_args = std::max(max_unique_rt_args, num_rt_args);
                    std::vector<uint32_t> initial_runtime_args;
                    initial_runtime_args.reserve(num_rt_args);
                    for (uint32_t i = 0; i < num_rt_args; i++) {
                        initial_runtime_args.push_back(101 + val_offset + (i * 66));
                    }
                    core_to_rt_args[logical_core] = initial_runtime_args;
                    unique_rt_args_per_core[logical_core] = num_rt_args;
                }
            }
        }

        auto workload = unit_tests::runtime_args::initialize_program_compute(
            mesh_device, {core_range_set}, max_unique_rt_args, common_runtime_args.size(), &unique_rt_args_per_core);
        auto& program = workload.get_programs().at(device_range);

        // Common runtime args are automatically sent to all cores used by kernel.
        program.set_program_run_args(unit_tests::runtime_args::make_compute_program_run_args(
                {core_range_set}, core_to_rt_args, common_runtime_args));

        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        unit_tests::runtime_args::verify_results(true, mesh_device, workload, core_to_rt_args, common_runtime_args);
    }
}

// Too many unique and common runtime args, overflows allowed space and throws expected exception whichever of the
// two is the oversized one.
TEST_F(MeshDeviceFixture, TensixIllegalTooManyRuntimeArgs) {
    for (auto& mesh_device : this->devices_) {
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        // Kernel isn't run here. Use the cores the test has always used where the grid has them.
        const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
        CoreRange first_core_range =
            (grid.x >= 3 && grid.y >= 3) ? CoreRange(CoreCoord(1, 1), CoreCoord(2, 2)) : CoreRange(CoreCoord(0, 0));
        CoreRangeSet core_range_set(first_core_range);

        // A count comfortably above the enforced TENSIX ceiling (see Kernel::validate_runtime_args_size).
        // The RTA-offset field is a uint16_t region size in bytes, so its hard maximum is 65535 B = 16383 words;
        // 16384 words (65536 B) is one word past that, so it exceeds any valid TENSIX ceiling regardless of the
        // exact enforced cap.
        constexpr uint32_t over_tensix_ceiling_rt_args = 16384;

        // The argument counts of a Metal 2.0 kernel are fixed by its KernelSpec, so each case is its own program.
        auto make_program_and_set_args = [&](uint32_t num_unique_rt_args, uint32_t num_common_rt_args) {
            auto workload = unit_tests::runtime_args::initialize_program_compute(
                mesh_device, {core_range_set}, num_unique_rt_args, num_common_rt_args);
            auto& program = workload.get_programs().at(device_range);
            std::map<CoreCoord, std::vector<uint32_t>> core_to_rt_args;
            for (const CoreCoord& core : first_core_range) {
                core_to_rt_args[core] = std::vector<uint32_t>(num_unique_rt_args);
            }
            program.set_program_run_args(unit_tests::runtime_args::make_compute_program_run_args(
                    {core_range_set}, core_to_rt_args, std::vector<uint32_t>(num_common_rt_args)));
        };

        // 100 unique args and 100 common args fit.
        EXPECT_NO_THROW(make_program_and_set_args(100, 100));
        // 100 unique args, plus enough common args to overflow the combined ceiling, fails.
        EXPECT_ANY_THROW(make_program_and_set_args(100, over_tensix_ceiling_rt_args));
        // 100 common args, plus enough unique args to overflow the combined ceiling, fails.
        EXPECT_ANY_THROW(make_program_and_set_args(over_tensix_ceiling_rt_args, 100));
    }
}

TEST_F(MeshDeviceFixture, TensixIllegallyModifyRTArgs) {
    for (auto& mesh_device : this->devices_) {
        auto& cq = mesh_device->mesh_command_queue();
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        const auto core_ranges = unit_tests::runtime_args::pick_two_core_ranges(mesh_device);
        if (!core_ranges) {
            const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
            GTEST_SKIP() << "Needs at least 2 compute cores; this device has a " << grid.x << "x" << grid.y
                         << " compute grid.";
        }
        // First run the program with the initial runtime args
        const auto& [first_core_range, second_core_range] = *core_ranges;
        CoreRangeSet core_range_set(std::vector{first_core_range, second_core_range});
        auto workload = unit_tests::runtime_args::initialize_program_data_movement_rta(mesh_device, core_range_set, 2);
        auto& program = workload.get_programs().at(device_range);
        ASSERT_TRUE(program.impl().num_kernels() == 1);
        std::vector<uint32_t> initial_runtime_args = {101, 202};

        std::map<CoreCoord, std::vector<uint32_t>> core_to_rt_args;
        for (auto core_range : core_range_set.ranges()) {
            for (auto x = core_range.start_coord.x; x <= core_range.end_coord.x; x++) {
                for (auto y = core_range.start_coord.y; y <= core_range.end_coord.y; y++) {
                    CoreCoord logical_core(x, y);
                    core_to_rt_args[logical_core] = initial_runtime_args;
                }
            }
        }
        program.set_program_run_args(unit_tests::runtime_args::make_data_movement_program_run_args(core_to_rt_args));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        unit_tests::runtime_args::verify_results(false, mesh_device, workload, core_to_rt_args);

        std::vector<uint32_t> invalid_runtime_args = {303, 404, 505};
        auto invalid_core_to_rt_args = core_to_rt_args;
        for (auto& [core, runtime_args] : invalid_core_to_rt_args) {
            runtime_args = invalid_runtime_args;
        }
        EXPECT_ANY_THROW(program.set_program_run_args(
            unit_tests::runtime_args::make_data_movement_program_run_args(invalid_core_to_rt_args)));

        // The common runtime argument count is fixed by the ProgramSpec schema.
        std::vector<uint32_t> common_runtime_args = {11, 22, 33, 44};
        auto common_workload =
            unit_tests::runtime_args::initialize_program_data_movement_rta(mesh_device, core_range_set, 4, true);
        auto& common_program = common_workload.get_programs().at(device_range);
        common_program.set_program_run_args(
            unit_tests::runtime_args::make_data_movement_program_run_args({}, common_runtime_args));
        std::vector<uint32_t> illegal_common_runtime_args = {0, 1, 2, 3, 4, 5};
        EXPECT_ANY_THROW(common_program.set_program_run_args(
            unit_tests::runtime_args::make_data_movement_program_run_args({}, illegal_common_runtime_args)));
    }
}

TEST_F(MeshDeviceFixture, Metal2RejectsLegacyRuntimeArgsAPIs) {
    for (const auto& mesh_device : devices_) {
        const CoreCoord core(0, 0);
        CoreRangeSet core_range_set{CoreRange(core)};
        auto workload =
            unit_tests::runtime_args::initialize_program_data_movement_rta(mesh_device, core_range_set, 1, true);
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        auto& program = workload.get_programs().at(device_range);

        std::vector<uint32_t> runtime_args{0x12345678};
        EXPECT_ANY_THROW(SetRuntimeArgs(program, 0, core, runtime_args));
        EXPECT_ANY_THROW(SetRuntimeArgs(program, 0, core, {0x12345678}));

        std::vector<CoreCoord> cores{core};
        std::vector<std::vector<uint32_t>> runtime_args_per_core{runtime_args};
        EXPECT_ANY_THROW(SetRuntimeArgs(program, 0, cores, runtime_args_per_core));

        EXPECT_ANY_THROW(SetCommonRuntimeArgs(program, 0, runtime_args));
        EXPECT_ANY_THROW(SetCommonRuntimeArgs(program, 0, {0x12345678}));

        EXPECT_ANY_THROW(GetRuntimeArgs(program, 0, core));
        EXPECT_ANY_THROW(GetRuntimeArgs(program, 0));
        EXPECT_ANY_THROW(GetCommonRuntimeArgs(program, 0));
    }
}

TEST_F(MeshDeviceFixture, TensixSetCommonRuntimeArgsMultipleCreateKernel) {
    for (auto& mesh_device : this->devices_) {
        auto& cq = mesh_device->mesh_command_queue();
        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        auto grid_size = mesh_device->logical_grid_size();
        if (grid_size.x * grid_size.y < 2) {
            GTEST_SKIP() << "Needs at least 2 cores (one per kernel); this device has a " << grid_size.x << "x"
                         << grid_size.y << " grid.";
        }
        auto max_x = grid_size.x - 1;
        auto max_y = grid_size.y - 1;

        // Two kernels, each on its own half of the grid.
        // Slow dispatch test. All coords are available for use
        std::vector<CoreRangeSet> core_range_sets;
        if (max_x >= 1 && max_y >= 1) {
            // Split into 4 quads
            CoreRange core_range_0(CoreCoord(0, 0), CoreCoord(max_x / 2, max_y / 2));
            CoreRange core_range_1(CoreCoord((max_x / 2) + 1, 0), CoreCoord(max_x, max_y / 2));
            CoreRange core_range_2(CoreCoord(0, (max_y / 2) + 1), CoreCoord(max_x / 2, max_y));
            CoreRange core_range_3(CoreCoord((max_x / 2) + 1, (max_y / 2) + 1), CoreCoord(max_x, max_y));
            core_range_sets = {
                CoreRangeSet(std::vector{core_range_0, core_range_1}),
                CoreRangeSet(std::vector{core_range_2, core_range_3})};
        } else if (max_x >= 1) {
            // A single row (e.g. the Quasar 2x3_DISPATCH device) cannot be split into quads: split it in two.
            core_range_sets = {
                CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(max_x / 2, 0))),
                CoreRangeSet(CoreRange(CoreCoord((max_x / 2) + 1, 0), CoreCoord(max_x, 0)))};
        } else {
            // A single column: split it in two.
            core_range_sets = {
                CoreRangeSet(CoreRange(CoreCoord(0, 0), CoreCoord(0, max_y / 2))),
                CoreRangeSet(CoreRange(CoreCoord(0, (max_y / 2) + 1), CoreCoord(0, max_y)))};
        }

        std::vector<uint32_t> common_rtas{0xdeadbeef, 0xabcd1234, 101};

        auto workload =
            unit_tests::runtime_args::initialize_program_compute(mesh_device, core_range_sets, 0, common_rtas.size());
        auto& program = workload.get_programs().at(device_range);
        ASSERT_EQ(program.impl().num_kernels(), core_range_sets.size());
        program.set_program_run_args(unit_tests::runtime_args::make_compute_program_run_args(core_range_sets, {}, common_rtas));
        distributed::EnqueueMeshWorkload(cq, workload, false);
        distributed::Finish(cq);
        unit_tests::runtime_args::verify_results(true, mesh_device, workload, {}, common_rtas);
    }
}

// Test that active ethernet cores correctly validate max runtime args
TEST_F(MeshDeviceFixture, ActiveEthIllegalTooManyRuntimeArgs) {
    // Ethernet kernels exist only in the Gen 1 API (EthernetConfig): a Metal 2.0 KernelSpec is either a
    // data-movement or a compute kernel on a Tensix node, so there is nothing to port this to.
    SKIP_ON_QUASAR(
        "this test checks the runtime-argument limit of a kernel on an active ethernet core, and Quasar has no "
        "ethernet cores.");
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    // Mirror the enforced ceiling in Kernel::validate_runtime_args_size: 2 words are reserved for the watcher
    // count words (one for the unique RTA region, one for the common) unconditionally, whether or not watcher
    // asserts are enabled, so the usable max is the kernel-config size minus those 2 words.
    constexpr uint32_t watcher_reserved_count_words = 2;
    uint32_t active_eth_max_runtime_args =
        hal.get_dev_size(HalProgrammableCoreType::ACTIVE_ETH, HalL1MemAddrType::KERNEL_CONFIG) / sizeof(uint32_t) -
        watcher_reserved_count_words;
    for (auto& mesh_device : this->devices_) {
        auto* device = mesh_device->impl().get_devices()[0];
        auto active_eth_cores = device->get_active_ethernet_cores(true);

        // Skip test if no active ethernet cores available
        if (active_eth_cores.empty()) {
            log_info(LogTest, "Skipping ActiveEthIllegalTooManyRuntimeArgs test - no active ethernet cores available");
            continue;
        }

        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload;
        tt::tt_metal::Program program = tt_metal::CreateProgram(*mesh_device);

        // Create kernel on first active ethernet core
        CoreCoord eth_core = *active_eth_cores.begin();
        CoreRange eth_core_range(eth_core, eth_core);

        auto kernel = tt_metal::CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/misc/add_two_ints.cpp",
            eth_core_range,
            tt_metal::EthernetConfig{.eth_mode = Eth::RECEIVER, .noc = tt_metal::NOC::NOC_0});

        workload.add_program(device_range, std::move(program));
        auto& program_ref = workload.get_programs().at(device_range);

        // Verify that setting exactly max common args works when no unique args are set (should not throw)
        // Note: We test this FIRST because even failed SetRuntimeArgs calls can pollute max_runtime_args_per_core_
        std::vector<uint32_t> max_common_args(active_eth_max_runtime_args);
        EXPECT_NO_THROW(SetCommonRuntimeArgs(program_ref, kernel, max_common_args));

        // Try to set too many unique runtime args (should fail)
        // Note: This must come after testing max common args because it pollutes the kernel state
        std::vector<uint32_t> too_many_args(active_eth_max_runtime_args + 1);
        EXPECT_ANY_THROW(SetRuntimeArgs(program_ref, kernel, eth_core, too_many_args));

        // Try to set too many common runtime args (should fail)
        // Create a new kernel for this test since common args can only be set once
        tt::tt_metal::Program program_common_test = tt_metal::CreateProgram(*mesh_device);
        auto kernel_common_test = tt_metal::CreateKernel(
            program_common_test,
            "tests/tt_metal/tt_metal/test_kernels/misc/add_two_ints.cpp",
            eth_core_range,
            tt_metal::EthernetConfig{.eth_mode = Eth::RECEIVER, .noc = tt_metal::NOC::NOC_0});

        auto device_range_common_test = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload_common_test;
        workload_common_test.add_program(device_range_common_test, std::move(program_common_test));
        auto& program_common_test_ref = workload_common_test.get_programs().at(device_range_common_test);

        std::vector<uint32_t> too_many_common_args(active_eth_max_runtime_args + 1);
        EXPECT_ANY_THROW(SetCommonRuntimeArgs(program_common_test_ref, kernel_common_test, too_many_common_args));

        // Verify that setting exactly max active eth unique runtime args works (should not throw)
        // However, we can't do this now because common args are already set to max, and unique+common must <= max
        // So we create a new program/kernel for this test
        tt::tt_metal::Program program2 = tt_metal::CreateProgram(*mesh_device);
        auto kernel2 = tt_metal::CreateKernel(
            program2,
            "tests/tt_metal/tt_metal/test_kernels/misc/add_two_ints.cpp",
            eth_core_range,
            tt_metal::EthernetConfig{.eth_mode = Eth::RECEIVER, .noc = tt_metal::NOC::NOC_0});

        auto device_range2 = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload2;
        workload2.add_program(device_range2, std::move(program2));
        auto& program2_ref = workload2.get_programs().at(device_range2);

        std::vector<uint32_t> max_unique_args(active_eth_max_runtime_args);
        EXPECT_NO_THROW(SetRuntimeArgs(program2_ref, kernel2, eth_core, max_unique_args));
    }
}

// Test that idle ethernet cores correctly validate max runtime args using IDLE_ETH kernel config size
TEST_F(MeshDeviceFixture, IdleEthIllegalTooManyRuntimeArgs) {
    // Ethernet kernels exist only in the Gen 1 API (EthernetConfig): a Metal 2.0 KernelSpec is either a
    // data-movement or a compute kernel on a Tensix node, so there is nothing to port this to.
    SKIP_ON_QUASAR(
        "this test checks the runtime-argument limit of a kernel on an idle ethernet core, and Quasar has no "
        "ethernet cores.");
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    // Mirror the enforced ceiling in Kernel::validate_runtime_args_size: 2 words are reserved for the watcher
    // count words (one for the unique RTA region, one for the common) unconditionally, whether or not watcher
    // asserts are enabled, so the usable max is the kernel-config size minus those 2 words.
    constexpr uint32_t watcher_reserved_count_words = 2;
    uint32_t idle_eth_max_runtime_args =
        hal.get_dev_size(HalProgrammableCoreType::IDLE_ETH, HalL1MemAddrType::KERNEL_CONFIG) / sizeof(uint32_t) -
        watcher_reserved_count_words;
    for (auto& mesh_device : this->devices_) {
        auto* device = mesh_device->impl().get_devices()[0];
        auto idle_eth_cores = device->get_inactive_ethernet_cores();

        // Skip test if no idle ethernet cores available
        if (idle_eth_cores.empty()) {
            log_info(LogTest, "Skipping IdleEthIllegalTooManyRuntimeArgs test - no idle ethernet cores available");
            continue;
        }

        auto zero_coord = distributed::MeshCoordinate(0, 0);
        auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload;
        tt::tt_metal::Program program = tt_metal::CreateProgram(*mesh_device);

        // Create kernel on first idle ethernet core
        CoreCoord eth_core = *idle_eth_cores.begin();
        CoreRange eth_core_range(eth_core, eth_core);

        auto kernel = tt_metal::CreateKernel(
            program,
            "tests/tt_metal/tt_metal/test_kernels/misc/add_two_ints.cpp",
            eth_core_range,
            tt_metal::EthernetConfig{.eth_mode = Eth::IDLE, .noc = tt_metal::NOC::NOC_0});

        workload.add_program(device_range, std::move(program));
        auto& program_ref = workload.get_programs().at(device_range);

        // Verify that setting exactly max common args works when no unique args are set (should not throw)
        // Note: We test this FIRST because even failed SetRuntimeArgs calls can pollute max_runtime_args_per_core_
        std::vector<uint32_t> max_common_args(idle_eth_max_runtime_args);
        EXPECT_NO_THROW(SetCommonRuntimeArgs(program_ref, kernel, max_common_args));

        // Try to set too many unique runtime args (should fail)
        // Note: This must come after testing max common args because it pollutes the kernel state
        std::vector<uint32_t> too_many_args(idle_eth_max_runtime_args + 1);
        EXPECT_ANY_THROW(SetRuntimeArgs(program_ref, kernel, eth_core, too_many_args));

        // Try to set too many common runtime args (should fail)
        // Create a new kernel for this test since common args can only be set once
        tt::tt_metal::Program program_common_test = tt_metal::CreateProgram(*mesh_device);
        auto kernel_common_test = tt_metal::CreateKernel(
            program_common_test,
            "tests/tt_metal/tt_metal/test_kernels/misc/add_two_ints.cpp",
            eth_core_range,
            tt_metal::EthernetConfig{.eth_mode = Eth::IDLE, .noc = tt_metal::NOC::NOC_0});

        auto device_range_common_test = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload_common_test;
        workload_common_test.add_program(device_range_common_test, std::move(program_common_test));
        auto& program_common_test_ref = workload_common_test.get_programs().at(device_range_common_test);

        std::vector<uint32_t> too_many_common_args(idle_eth_max_runtime_args + 1);
        EXPECT_ANY_THROW(SetCommonRuntimeArgs(program_common_test_ref, kernel_common_test, too_many_common_args));

        // Verify that setting exactly max idle eth unique runtime args works (should not throw)
        // However, we can't do this now because common args are already set to max, and unique+common must <= max
        // So we create a new program/kernel for this test
        tt::tt_metal::Program program2 = tt_metal::CreateProgram(*mesh_device);
        auto kernel2 = tt_metal::CreateKernel(
            program2,
            "tests/tt_metal/tt_metal/test_kernels/misc/add_two_ints.cpp",
            eth_core_range,
            tt_metal::EthernetConfig{.eth_mode = Eth::IDLE, .noc = tt_metal::NOC::NOC_0});

        auto device_range2 = distributed::MeshCoordinateRange(zero_coord, zero_coord);
        distributed::MeshWorkload workload2;
        workload2.add_program(device_range2, std::move(program2));
        auto& program2_ref = workload2.get_programs().at(device_range2);

        std::vector<uint32_t> max_unique_args(idle_eth_max_runtime_args);
        EXPECT_NO_THROW(SetRuntimeArgs(program2_ref, kernel2, eth_core, max_unique_args));
    }
}

// Quasar only test: Single kernel running on all 6 user DM processors (DM2..DM7) with shared CRTAs.
// Verifies all DMs receive identical CRTA values at the same L1 address.
// Metal 2.0 reserves DM0/DM1 on Quasar, leaving DM2..DM7 (6 cores) available for user kernels.
// TODO: Once SW supports multiple quasar clusters/cores, expand to multiple NodeRangeSets
// to verify CRTA dispatch across different Kernel groups
TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarCRTASharedL1Address) {
    auto mesh_device = devices_[0];
    constexpr CoreCoord core = {0, 0};
    CoreRange core_range(core);
    CoreRangeSet core_range_set(std::vector{core_range});

    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue();

    std::vector<uint32_t> common_rtas{0xdeadbeef, 0xabcd1234, 0x101};
    // Single kernel on all 6 user DMs (DM2..DM7): all DMs should receive identical CRTAs
    std::vector<std::vector<uint32_t>> all_crtas(unit_tests::runtime_args::kQuasarNumUserDms, common_rtas);
    auto [workload, kernel_names] = unit_tests::runtime_args::initialize_program_data_movement_rta_quasar(
        mesh_device,
        core_range_set,
        common_rtas.size(),
        true,
        /*num_kernels*/ 1,
        unit_tests::runtime_args::kQuasarNumUserDms);
    auto& program = workload.get_programs().at(device_range);

    ProgramRunArgs params;
    params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = KernelSpecName{kernel_names[0]},
        .advanced_options =
            experimental::AdvancedKernelRunArgs{
                .runtime_varargs = {{core, std::vector<uint32_t>(common_rtas.size(), 0)}},
                .common_runtime_varargs = common_rtas,
            },
    }};
    program.set_program_run_args(params);

    distributed::EnqueueMeshWorkload(cq, workload, true);
    // Verify all 6 user DMs (DM2..DM7) share the same CRTA L1 address
    unit_tests::runtime_args::verify_quasar_crtas(mesh_device, core, all_crtas, /*expect_shared_address*/ true);
}

// Quasar only test: 6 separate kernels, each running on a unique user DM processor (DM2..DM7), with unique CRTAs.
// Verifies each kernel receives its own distinct CRTA values at different L1 addresses.
// Metal 2.0 reserves DM0/DM1 on Quasar, leaving DM2..DM7 (6 cores) available -- one kernel per user DM
// TODO: Once SW supports multiple quasar clusters/cores, expand to multiple NodeRangeSets
// to verify CRTA dispatch across different Kernel groups
TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarCRTAUniqueL1Addresses) {
    auto mesh_device = devices_[0];
    constexpr CoreCoord core = {0, 0};
    CoreRange core_range(core);
    CoreRangeSet core_range_set(std::vector{core_range});

    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshCommandQueue& cq = mesh_device->mesh_command_queue();
    std::vector<uint32_t> base_crtas = {0x101, 0x202, 0x303};
    // One kernel per user DM (DM2..DM7): each kernel gets its own CRTA offset
    constexpr uint32_t num_kernels = unit_tests::runtime_args::kQuasarNumUserDms;

    auto [workload, kernel_names] = unit_tests::runtime_args::initialize_program_data_movement_rta_quasar(
        mesh_device, core_range_set, base_crtas.size(), true, num_kernels, /*dm_processors_per_kernel*/ 1);
    auto& program = workload.get_programs().at(device_range);

    ProgramRunArgs params;
    std::vector<std::vector<uint32_t>> all_crtas(num_kernels);
    for (uint32_t i = 0; i < num_kernels; i++) {
        std::vector<uint32_t> kernel_crtas = {base_crtas[0] + i, base_crtas[1] + i, base_crtas[2] + i};
        all_crtas[i] = kernel_crtas;
        params.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
            .kernel = KernelSpecName{kernel_names[i]},
            .advanced_options =
                experimental::AdvancedKernelRunArgs{
                    .runtime_varargs = {{core, std::vector<uint32_t>(base_crtas.size(), 0)}},
                    .common_runtime_varargs = kernel_crtas,
                },
        });
    }
    program.set_program_run_args(params);

    distributed::EnqueueMeshWorkload(cq, workload, true);
    // Verify each user DM (DM2..DM7) has a unique CRTA L1 address
    unit_tests::runtime_args::verify_quasar_crtas(mesh_device, core, all_crtas, /*expect_shared_address*/ false);
}

TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarMergeProgramRunArgs) {
    const NodeCoord node{0, 0};
    CoreRange core_range(CoreCoord{0, 0});
    CoreRangeSet core_range_set(std::vector{core_range});

    const uint32_t address_1 = MetalContext::instance().hal().get_dev_addr(
        HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    const uint32_t address_2 = address_1 + sizeof(uint32_t);
    const uint32_t value_1 = 0xaaaabbbb;
    const uint32_t value_2 = 0xccccdddd;

    // Zero-init both output slots.
    std::vector<uint32_t> zeros(2, 0);
    slow_dispatch::WriteToL1(this->device(), node, address_1, zeros);

    // Two kernels, each using one DM thread, writing to distinct L1 addresses.
    const KernelSpecName K1{"k1"}, K2{"k2"};
    auto make_dm_spec = [&](const KernelSpecName& id) {
        return KernelSpec{
            .unique_id = id,
            .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/simple_l1_write.cpp",
            .num_threads = 1,
            .runtime_arg_schema = {.runtime_arg_names = {"address"}, .common_runtime_arg_names = {"value"}},
            .hw_config = DataMovementHardwareConfig{},
        };
    };
    WorkUnitSpec main_wu{.name = "main", .kernels = {K1, K2}, .target_nodes = core_range_set};
    ProgramSpec spec{.name = "merge_test", .kernels = {make_dm_spec(K1), make_dm_spec(K2)}, .work_units = {main_wu}};
    Program program(this->device(), spec);

    // Build two partial ProgramRunArgs, one per kernel.
    ProgramRunArgs part1;
    part1.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = K1,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"address", address_1}}),
        .common_runtime_arg_values = {{"value", value_1}},
    }};
    ProgramRunArgs part2;
    part2.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = K2,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"address", address_2}}),
        .common_runtime_arg_values = {{"value", value_2}},
    }};

    // Merge and set.
    std::vector<ProgramRunArgs> rest = {part2};
    ProgramRunArgs merged = MergeProgramRunArgs(std::move(part1), rest);
    program.set_program_run_args(merged);

    LaunchProgram(this->device(), std::move(program));

    std::vector<uint32_t> out(2, 0);
    slow_dispatch::ReadFromL1(this->device(), node, address_1, 2 * sizeof(uint32_t), out);
    ASSERT_EQ(out, std::vector<uint32_t>({value_1, value_2}));
}

TEST_F(QuasarMeshDeviceSingleCardFixture, QuasarUpdateProgramRunArgs) {
    const NodeCoord node{0, 0};
    CoreRange core_range(CoreCoord{0, 0});
    CoreRangeSet core_range_set(std::vector{core_range});

    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    distributed::MeshCommandQueue& cq = this->device().mesh_command_queue();

    const uint32_t address_1 = MetalContext::instance().hal().get_dev_addr(
        HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED);
    const uint32_t address_2 = address_1 + sizeof(uint32_t);
    const uint32_t value_1 = 0x11223344;
    const uint32_t value_2 = 0x99aabbcc;

    const KernelSpecName DM_KERNEL{"dm_kernel"};
    KernelSpec dm_kernel_spec{
        .unique_id = DM_KERNEL,
        .source = "tests/tt_metal/tt_metal/test_kernels/dataflow/simple_l1_write.cpp",
        .num_threads = unit_tests::runtime_args::kQuasarNumUserDms,
        .runtime_arg_schema = {.runtime_arg_names = {"address"}, .common_runtime_arg_names = {"value"}},
        .hw_config = DataMovementHardwareConfig{},
    };
    WorkUnitSpec main_wu{.name = "main", .kernels = {DM_KERNEL}, .target_nodes = core_range_set};
    ProgramSpec spec{.name = "update_run_args_test", .kernels = {dm_kernel_spec}, .work_units = {main_wu}};

    distributed::MeshWorkload workload;
    workload.add_program(device_range, Program(this->device(), spec));
    Program& prog = workload.get_programs().at(device_range);

    std::vector<uint32_t> zeros(2, 0);
    slow_dispatch::WriteToL1(this->device(), node, address_1, zeros);

    // First enqueue: write value_1 to address_1.
    ProgramRunArgs params1;
    params1.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = DM_KERNEL,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"address", address_1}}),
        .common_runtime_arg_values = {{"value", value_1}},
    }};
    prog.set_program_run_args(params1);
    distributed::EnqueueMeshWorkload(cq, workload, true);

    // Second enqueue: update to value_2 and re-dispatch to address_2.
    ProgramRunArgs params2;
    params2.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
        .kernel = DM_KERNEL,
        .runtime_arg_values = MakeRuntimeArgsForSingleNode(node, {{"address", address_2}}),
        .common_runtime_arg_values = {{"value", value_2}},
    }};
    prog.update_program_run_args(params2);
    distributed::EnqueueMeshWorkload(cq, workload, true);

    std::vector<uint32_t> outputs(2, 0);
    slow_dispatch::ReadFromL1(this->device(), node, address_1, 2 * sizeof(uint32_t), outputs);
    ASSERT_EQ(outputs, std::vector<uint32_t>({value_1, value_2}));
}

}  // namespace tt::tt_metal
