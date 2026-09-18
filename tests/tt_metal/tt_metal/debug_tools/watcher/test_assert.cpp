// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <gtest/gtest.h>
#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <regex>
#include <string>
#include <unordered_set>
#include <variant>
#include <vector>
#include <thread>
#include <chrono>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt_stl/assert.hpp>
#include "debug_tools_fixture.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include "internal/tt-2xx/quasar/tensix_neo_reg.h"
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt_stl/span.hpp>
#include "impl/kernels/kernel.hpp"
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/memory/buffer/mesh_buffer.hpp>
#include "internal/tt-2xx/quasar/error_handling.h"
#include "impl/debug/debug_helpers.hpp"
#include "impl/dispatch/dispatch_engine_cores.hpp"
#include "host_api/temp_quasar_api.hpp"
#include <tt-umd/types/core_coordinates.hpp>
#include "distributed/mesh_device_impl.hpp"
#include "tt_metal/impl/dispatch/slow_dispatch.hpp"

//////////////////////////////////////////////////////////////////////////////////////////
// A test for checking watcher asserts.
//////////////////////////////////////////////////////////////////////////////////////////
using namespace tt;
using namespace tt::tt_metal;

namespace CMAKE_UNIQUE_NAMESPACE {
static std::string regex_escape(const std::string& s) {
    std::string result;
    for (char c : s) {
        if (std::string("\\^$.|?*+()[]{}").find(c) != std::string::npos) {
            result += '\\';
        }
        result += c;
    }
    return result;
}

static void RunTest(
    MeshWatcherFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    HalProcessorIdentifier processor,
    dev_msgs::debug_assert_type_t assert_type = dev_msgs::DebugAssertTripped,
    uint32_t hw_assert_cause = 0) {
    const auto device_id = mesh_device->get_device_ids()[0];
    // Set up program
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    Program program = CreateProgram(*mesh_device);
    auto* device = mesh_device->impl().get_devices()[0];
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    bool is_quasar = hal.get_arch() == tt::ARCH::QUASAR;
    // TENSIX cores use the Metal 2.0 host API and the *_2_0.cpp kernel; ETH/DRAM cores remain on the legacy
    // host API and continue to use the original kernel.
    const bool use_legacy_api = processor.core_type != HalProgrammableCoreType::TENSIX;
    const std::string kernel = use_legacy_api ? "tests/tt_metal/tt_metal/test_kernels/misc/watcher_asserts.cpp"
                                              : "tests/tt_metal/tt_metal/test_kernels/misc/watcher_asserts_2_0.cpp";

    // Depending on riscv type, choose one core to run the test on (since the test hangs the board).
    CoreCoord logical_core, virtual_core;
    // Set up the kernel on the correct risc
    KernelHandle assert_kernel = 0;
    const KernelSpecName ASSERT_KERNEL_NAME{"assert_kernel"};
    auto processor_idx =
        hal.get_processor_index(processor.core_type, processor.processor_class, processor.processor_type);
    std::string risc = hal.get_processor_class_name(processor.core_type, processor_idx, false);
    switch (processor.core_type) {
        case HalProgrammableCoreType::TENSIX: {
            logical_core = {0, 0};
            virtual_core = mesh_device->worker_core_from_logical_core(logical_core);
            KernelSpec assert_kernel_spec{
                .unique_id = ASSERT_KERNEL_NAME,
                .source = kernel,
                .runtime_arg_schema = {.runtime_arg_names = {"a", "b", "assert_type", "hw_assert_cause"}},
            };
            switch (processor.processor_class) {
                case HalProcessorClassType::DM: {
                    // On Quasar, all 6 user DMs (DM2..DM7) launch the kernel; only the one whose
                    // kernel-local thread id matches target_thread_id executes the test, others exit early.
                    // DM0/DM1 are reserved for internal use and are skipped by the outer test fixture.
                    // On gen1, the test pins to a specific BRISC/NCRISC processor (no target_thread_id needed).
                    auto gen1_processor =
                        is_quasar ? tt::tt_metal::DataMovementProcessor::RISCV_0
                                  : static_cast<tt::tt_metal::DataMovementProcessor>(processor.processor_type);
                    auto gen1_noc = (gen1_processor == tt::tt_metal::DataMovementProcessor::RISCV_1)
                                        ? tt_metal::NOC::RISCV_1_default
                                        : tt_metal::NOC::RISCV_0_default;
                    // Configure the KernelSpec per arch so it runs on either.
                    if (is_quasar) {
                        // processor.processor_type is the absolute DM index (2..7 for DM2..DM7).
                        // Map to kernel-local thread id (0..5) since the kernel launches on the 6 user DMs.
                        constexpr uint32_t kFirstUserDm = 2;
                        uint32_t target_thread_id = static_cast<uint32_t>(processor.processor_type) - kFirstUserDm;
                        assert_kernel_spec.num_threads = 6;
                        assert_kernel_spec.compile_time_args = {{"target_thread_id", target_thread_id}};
                        assert_kernel_spec.hw_config = DataMovementHardwareConfig{};
                    } else {
                        assert_kernel_spec.num_threads = 1;
                        assert_kernel_spec.hw_config = DataMovementHardwareConfig{
                            .config_1xx =
                                DataMovementHardwareConfig::DataMovement1XXConfig{
                                    .processor = gen1_processor,
                                    .noc = gen1_noc,
                                },
                        };
                    }
                    break;
                }
                case HalProcessorClassType::COMPUTE: {
                    uint32_t trisc_id = static_cast<uint32_t>(processor.processor_type);
                    assert_kernel_spec.num_threads = 1;
                    assert_kernel_spec.compiler_options = {
                        .defines = {{fmt::format("TRISC{}", trisc_id), "1"}}};
                    // Bind trisc_id so the kernel can early-return on TRISCs that aren't the target
                    // of a Quasar compute HW-fault test.
                    assert_kernel_spec.compile_time_args = {{"trisc_id", trisc_id}};
                    assert_kernel_spec.hw_config = ComputeHardwareConfig{};
                    break;
                }
                default: TT_THROW("Unsupported processor class type for TENSIX");
            }
            WorkUnitSpec wu{
                .name = "main",
                .kernels = {ASSERT_KERNEL_NAME},
                .target_nodes = NodeCoord{logical_core},
            };
            ProgramSpec spec{
                .name = "watcher_assert",
                .kernels = {assert_kernel_spec},
                .work_units = {wu},
            };
            program = tt_metal::Program(*mesh_device, spec);
            break;
        }
        case HalProgrammableCoreType::ACTIVE_ETH:
        case HalProgrammableCoreType::IDLE_ETH: {
            bool is_active = (processor.core_type == HalProgrammableCoreType::ACTIVE_ETH);
            auto eth_cores =
                is_active ? device->get_active_ethernet_cores(true) : device->get_inactive_ethernet_cores();
            if (eth_cores.empty()) {
                log_info(LogTest, "Skipping: device has no {} ethernet cores.", is_active ? "active" : "inactive");
                GTEST_SKIP();
            }
            logical_core = *eth_cores.begin();
            virtual_core = mesh_device->ethernet_core_from_logical_core(logical_core);
            EthernetConfig eth_config{.noc = tt_metal::NOC::NOC_0};
            if (!is_active) {
                eth_config.eth_mode = Eth::IDLE;
            }
            assert_kernel = CreateKernel(program, kernel, logical_core, eth_config);
            // TODO: replace string literals with hal.get_processor_class_name() after
            // unifying all tests + watcher_device_reader::get_riscv_name() with same method
            risc = is_active ? "erisc" : "ierisc";
            break;
        }
        case HalProgrammableCoreType::DRAM: {
            if (!hal.has_programmable_core_type(HalProgrammableCoreType::DRAM)) {
                log_info(LogTest, "Skipping: DRAM programmable cores not available on this architecture.");
                GTEST_SKIP();
            }
            // Blackhole subchannel 0 is syseng-owned and has no DRISC firmware. Mimir exposes one
            // CCE per logical DRAM channel, with no subchannel dimension.
            logical_core = is_quasar ? CoreCoord{0, 0} : CoreCoord{0, 1};
            virtual_core = mesh_device->virtual_core_from_logical_core(logical_core, CoreType::DRAM);
            assert_kernel = CreateKernel(
                program,
                kernel,
                logical_core,
                DramConfig{
                    .processor = static_cast<DataMovementProcessor>(processor.processor_type),
                    .noc = tt_metal::NOC::NOC_0});
            // watcher_device_reader::get_riscv_name labels CCE harts drisc0..drisc7; Blackhole stays "drisc".
            risc = is_quasar ? fmt::format("drisc{}", processor.processor_type) : "drisc";
            break;
        }
        case HalProgrammableCoreType::DISPATCH: {
            if (!hal.has_programmable_core_type(HalProgrammableCoreType::DISPATCH)) {
                log_info(LogTest, "Skipping: dispatch-engine programmable cores not available on this architecture.");
                GTEST_SKIP();
            }
            if (detail::sd_cq_kernel_tests_should_skip(*mesh_device)) {
                log_info(LogTest, "Skipping: soc descriptor has no dispatch-engine cores.");
                GTEST_SKIP();
            }
            if (MetalContext::instance().rtoptions().get_use_quasar_tensix_dispatch_cores()) {
                log_info(
                    LogTest,
                    "Skipping: dispatch-engine watcher test requires default dispatch-engine path (unset "
                    "TT_METAL_TENSIX_DISPATCH_CORES).");
                GTEST_SKIP();
            }
            logical_core = detail::dispatch_engine_core(*mesh_device, 0);
            virtual_core = detail::dispatch_engine_virtual_core(*mesh_device, 0);
            const auto dm_processor = static_cast<DataMovementProcessor>(processor.processor_type);
            assert_kernel = tt::tt_metal::detail::CreateDispatchEngineKernel(
                program,
                kernel,
                logical_core,
                dm_processor,
                experimental::quasar::QuasarDataMovementConfig{.num_threads_per_cluster = 1, .is_legacy_kernel = true});
            break;
        }
        case HalProgrammableCoreType::COUNT: TT_THROW("Unsupported programmable core type");
    }
    log_info(LogTest, "Running test on device {} core {}[{}]...", device_id, logical_core, virtual_core);

    // Build runtime arg setter that targets either the Metal 2.0 named-name path (TENSIX) or
    // the legacy handle (ETH/DRAM).
    auto set_args = [&](Program& prog, const std::vector<uint32_t>& args) {
        if (use_legacy_api) {
            SetRuntimeArgs(prog, assert_kernel, logical_core, args);
        } else {
            ProgramRunArgs params;
            params.kernel_run_args = {ProgramRunArgs::KernelRunArgs{
                .kernel = ASSERT_KERNEL_NAME,
                .runtime_arg_values = MakeRuntimeArgsForSingleNode(
                    NodeCoord{logical_core},
                    {
                        {"a", args[0]},
                        {"b", args[1]},
                        {"assert_type", args[2]},
                        {"hw_assert_cause", args[3]},
                    }),
            }};
            prog.set_program_run_args(params);
        }
    };

    // Write runtime args that should not trip an assert.
    const std::vector<uint32_t> safe_args = {3, 4, static_cast<uint32_t>(assert_type), hw_assert_cause};
    set_args(program, safe_args);
    workload.add_program(device_range, std::move(program));

    // Run the kernel, don't expect an issue here.
    log_info(LogTest, "Running args that shouldn't assert...");
    fixture->RunProgram(mesh_device, workload, true);
    log_info(LogTest, "Args did not assert!");

    // Write runtime args that should trip an assert.
    auto& program_ref = workload.get_programs().at(device_range);
    const std::vector<uint32_t> unsafe_args = {3, 3, static_cast<uint32_t>(assert_type), hw_assert_cause};
    set_args(program_ref, unsafe_args);

    // Run the kernel, expect an exit due to the assert.
    log_info(LogTest, "Running args that should assert...");
    fixture->RunProgramExpectingWatcherError(mesh_device, workload);

    // Wait for watcher to catch the assert with a timeout of 5s
    std::string exception;
    constexpr auto timeout = std::chrono::milliseconds(5000);
    auto start = std::chrono::steady_clock::now();
    while (std::chrono::steady_clock::now() - start < timeout) {
        exception = MetalContext::instance().watcher_server()->exception_message();
        if (!exception.empty()) {
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
    }
    ASSERT_FALSE(exception.empty()) << "Timeout (" << timeout.count() << "ms) waiting for watcher exception.\n"
                                    << "Expected assert type: " << static_cast<int>(assert_type) << " on " << risc;

    // The semaphore fault leaves the unsafe SEMPOST/SEMGET chicken bit set on NEO 0, and nothing resets it.
    // TRISC0 is parked in its fault handler by now, so clearing it cannot race the faulting SEMGET.
    if (processor.processor_class == HalProcessorClassType::COMPUTE && hw_assert_cause == 9) {
        const auto& cluster = MetalContext::instance().get_cluster();
        const tt_cxy_pair target(device_id, virtual_core);
        uint32_t chicken_bits = 0;
        cluster.read_reg(&chicken_bits, target, NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_CHICKEN_BITS_REG_ADDR);
        chicken_bits &= ~T6_DEBUG_REGS_CHICKEN_BITS_ALLOW_UNSAFE_SEMPOST_SEMGET_MASK;
        cluster.write_reg(&chicken_bits, target, NEO_REGS_0__LOCAL_REGS_DEBUG_REGS_CHICKEN_BITS_REG_ADDR);
    }

    // We should be able to find the expected watcher error in the log as well,
    // expected error message depends on the risc we're running on and the assert type.
    // TODO: replace below code snippet with helper after unifying all tests + watcher_device_reader
    std::string core_str;
    switch (processor.core_type) {
        case HalProgrammableCoreType::ACTIVE_ETH: core_str = "acteth"; break;
        case HalProgrammableCoreType::IDLE_ETH: core_str = "idleth"; break;
        case HalProgrammableCoreType::DRAM: core_str = "dram"; break;
        case HalProgrammableCoreType::DISPATCH: core_str = "dispatch"; break;
        default: core_str = "worker";
    }

    uint64_t hw_fault_info = 0;
    // DM errors are using the error values, as they are directly returned by the hardware
    // TRISC errors are spread and have different meanings, so using 5,7 the same as DM (illegal access)
    // and adding new cases 8 and 9.
    //
    // Build the compute codes from the TRISC under test instead of hardcoding them, so a cause
    // can run on any TRISC. Layout is [13:8] block, [7:0] index.
    if (processor.processor_class == HalProcessorClassType::COMPUTE) {
        const uint32_t trisc = static_cast<uint32_t>(processor.processor_type);
        switch (hw_assert_cause) {
            // ERROR_TRISC<n>, illegal access.
            case 5:
            case 7:
                hw_assert_cause = (trisc << 8) | static_cast<uint32_t>(TriscRiscErrors::L1_ILLEGAL_ACCESS);
                break;
            // ILLEGAL_INSTRUCTION_TRISC<n>, backwards numbered, plus the opcode the kernel hits.
            case 8:
                hw_assert_cause =
                    ((static_cast<uint32_t>(TriscErrors::ILLEGAL_INSTRUCTION_TRISC0) - trisc) << 8) | 0xbc;
                break;
            // Neo level, so the same code on every TRISC.
            case 9:
                hw_assert_cause = (static_cast<uint32_t>(TriscErrors::NEO_SEMAPHORES) << 8) |
                                  static_cast<uint32_t>(SemaphoreErrors::GET_UNDERFLOW);
                break;
            default: hw_assert_cause = 0; break;
        }
    } else {
        switch (hw_assert_cause) {
            case static_cast<uint32_t>(DmErrors::ILLEGAL_INSTRUCTION): hw_fault_info = 0x0; break;
            case static_cast<uint32_t>(DmErrors::UNALIGNED_LOAD):
            case static_cast<uint32_t>(DmErrors::UNALIGNED_STORE): hw_fault_info = 0x2; break;
            case static_cast<uint32_t>(DmErrors::LOAD_ACCESS_FAULT):
            case static_cast<uint32_t>(DmErrors::STORE_ACCESS_FAULT): hw_fault_info = 0xffffffffff000000; break;
            default: hw_fault_info = 0; break;
        }
    }
    // Don't hardcode line number, the ASSERT location in watcher_asserts.cpp kernel
    // can shift as code changes. Use regex to match any line number for DebugAssertTripped
    // (get_debug_assert_message defaults to line 0, which we replace with \d+ below)
    const std::string msg = get_debug_assert_message(
        assert_type,
        0,
        // hard code cause/line info for HW faults, as we know them exactly
        hw_fault_info << 32 | hw_assert_cause);
    ASSERT_FALSE(msg.empty()) << "Unhandled assert type " << static_cast<int>(assert_type);

    std::string expected = fmt::format(
        "Device {} {} core(x={:2},y={:2}) virtual(x={:2},y={:2}): {} {} Current kernel: {}.",
        device_id,
        core_str,
        logical_core.x,
        logical_core.y,
        virtual_core.x,
        virtual_core.y,
        risc,
        msg,
        kernel);

    if (assert_type == dev_msgs::DebugAssertTripped) {
        // Build regex pattern from string expected, replacing "on line 0" with "on line \d+"
        std::string pattern = regex_escape(expected);
        const std::string placeholder = "on line 0";
        size_t pos = pattern.find(placeholder);
        ASSERT_NE(pos, std::string::npos)
            << "Expected placeholder '" << placeholder << "' not found in escaped pattern: " << pattern;
        pattern.replace(pos, placeholder.length(), "on line \\d+");
        EXPECT_TRUE(std::regex_match(exception, std::regex(pattern)))
            << "Expected pattern: " << pattern << "\nActual: " << exception;
    } else if (assert_type == dev_msgs::DebugAssertHwFault) {
        // Build regex pattern from string expected, replacing PC 0x0 with PC 0x[\da-fA-F]+
        // or the trailing ERR_DATA value 0x00000000 with 0x[\da-fA-F]+
        std::string pattern = regex_escape(expected);
        if (processor.processor_class == HalProcessorClassType::DM) {
            const std::string pc_placeholder = "PC 0x0";
            size_t pos = pattern.find(pc_placeholder);
            ASSERT_NE(pos, std::string::npos)
                << "Expected placeholder '" << pc_placeholder << "' not found in escaped pattern: " << pattern;
            pattern.replace(pos, pc_placeholder.length(), "PC 0x[\\da-fA-F]+");
        } else if (processor.processor_class == HalProcessorClassType::COMPUTE) {
            // Where ERR_DATA appears and what it's called both depend on the error block: a
            // leading PC for per-TRISC errors, otherwise a trailing semaphore index, counter
            // index or instruction. Match on the value, which is the only 8-digit field.
            const std::string data_placeholder = "0x00000000";
            size_t pos = pattern.rfind(data_placeholder);
            ASSERT_NE(pos, std::string::npos)
                << "Expected placeholder '" << data_placeholder << "' not found in escaped pattern: " << pattern;
            pattern.replace(pos, data_placeholder.length(), "0x[\\da-fA-F]+");
        }
        EXPECT_TRUE(std::regex_match(exception, std::regex(pattern)))
            << "Expected pattern: " << pattern << "\nActual: " << exception;
    } else {
        // Other assert types have fixed messages, exact match
        EXPECT_EQ(expected, exception);
    }
}
}

// Test parameters structure
struct WatcherTestParams {
    std::string test_name;
    HalProcessorIdentifier processor;
    dev_msgs::debug_assert_type_t assert_type = dev_msgs::DebugAssertTripped;
    uint32_t hw_assert_cause = 0;
};

class WatcherAssertTest : public MeshWatcherFixture, public ::testing::WithParamInterface<WatcherTestParams> {};

TEST_P(WatcherAssertTest, TestWatcherAssert) {
    using namespace CMAKE_UNIQUE_NAMESPACE;

    const auto& params = GetParam();

    // Skip if processor type is not available on this architecture
    const auto& hal = MetalContext::instance().hal();
    if (!hal.has_programmable_core_type(params.processor.core_type)) {
        GTEST_SKIP() << "Test " << params.test_name << " skipped: core type not available on this architecture";
    }
    uint32_t core_type_index = hal.get_programmable_core_type_index(params.processor.core_type);
    uint32_t available_processors =
        hal.get_processor_types_count(core_type_index, static_cast<uint32_t>(params.processor.processor_class));
    if (params.processor.processor_type >= available_processors) {
        GTEST_SKIP() << "Test " << params.test_name << " requires processor type " << params.processor.processor_type
                     << " but only " << available_processors << " available on this architecture";
    }

    // Dispatch mode validation:
    // - IDLE_ETH and DRAM cores only support SD (FD not yet implemented)
    // - TENSIX/ACTIVE_ETH cores: SD only used for Quasar watcher tests (TODO: Remove once FD enabled on Quasar)
    bool is_idle_eth = (params.processor.core_type == HalProgrammableCoreType::IDLE_ETH);
    bool is_dram = (params.processor.core_type == HalProgrammableCoreType::DRAM);
    bool is_dispatch = (params.processor.core_type == HalProgrammableCoreType::DISPATCH);
    bool is_quasar = (tt::tt_metal::MetalContext::instance().hal().get_arch() == tt::ARCH::QUASAR);
    bool using_slow_dispatch = this->IsSlowDispatch();

    // On Quasar, DM0 and DM1 are reserved for internal use; user kernels can only land on DM2..DM7.
    if (is_quasar && params.processor.core_type == HalProgrammableCoreType::TENSIX &&
        params.processor.processor_class == HalProcessorClassType::DM && params.processor.processor_type < 2) {
        GTEST_SKIP() << "DM0/DM1 are reserved for internal use on Quasar";
    }
    if (is_quasar && is_dispatch && params.processor.processor_class == HalProcessorClassType::DM &&
        params.processor.processor_type < 2) {
        GTEST_SKIP() << "DM0/DM1 are reserved for internal use on dispatch-engine cores";
    }

    if ((is_idle_eth || is_dram || is_dispatch) && !using_slow_dispatch) {
        log_info(
            tt::LogTest,
            "{} requires Slow Dispatch (Fast Dispatch not yet supported).",
            is_dram ? "DRAM" : (is_dispatch ? "DISPATCH" : "IDLE_ETH"));
        GTEST_SKIP();
    }
    bool is_active_eth = (params.processor.core_type == HalProgrammableCoreType::ACTIVE_ETH);
    if (is_active_eth && !using_slow_dispatch) {
        GTEST_SKIP() << "fast dispatch to active ethernet has been removed";
    }
    if (using_slow_dispatch && !is_quasar && !is_idle_eth && !is_dram && !is_dispatch) {
        GTEST_SKIP() << "Slow Dispatch tests only run on Quasar, IDLE_ETH, DRAM, or DISPATCH cores";
    }
    if (!is_quasar && params.assert_type == dev_msgs::DebugAssertHwFault) {
        GTEST_SKIP() << "HW Fault tests only run on Quasar";
    }
    if (params.assert_type == dev_msgs::DebugAssertHwFault &&
        MetalContext::instance().rtoptions().is_ttsim_simulator()) {
        GTEST_SKIP() << "ttsim stops at the first hardware fault by design";
    }
    this->RunTestOnDevice(
        [&params](MeshWatcherFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
            RunTest(fixture, mesh_device, params.processor, params.assert_type, params.hw_assert_cause);
        },
        this->devices_[0]);
}

namespace {

using enum HalProgrammableCoreType;
using enum HalProcessorClassType;

INSTANTIATE_TEST_SUITE_P(
    WatcherAssertTests,
    WatcherAssertTest,
    ::testing::Values(
        WatcherTestParams{"Brisc", {TENSIX, DM, 0}},
        WatcherTestParams{"NCrisc", {TENSIX, DM, 1}},
        // DM2 to DM7 only run on Quasar
        WatcherTestParams{"DM2", {TENSIX, DM, 2}},
        WatcherTestParams{"DM3", {TENSIX, DM, 3}},
        WatcherTestParams{"DM4", {TENSIX, DM, 4}},
        WatcherTestParams{"DM5", {TENSIX, DM, 5}},
        WatcherTestParams{"DM6", {TENSIX, DM, 6}},
        WatcherTestParams{"DM7", {TENSIX, DM, 7}},
        WatcherTestParams{"Trisc0", {TENSIX, COMPUTE, 0}},
        WatcherTestParams{"Trisc1", {TENSIX, COMPUTE, 1}},
        WatcherTestParams{"Trisc2", {TENSIX, COMPUTE, 2}},
        WatcherTestParams{"Trisc3", {TENSIX, COMPUTE, 3}},  // Trisc3 only Runs on Quasar
        WatcherTestParams{"Erisc", {ACTIVE_ETH, DM, 0}},
        WatcherTestParams{"IErisc", {IDLE_ETH, DM, 0}},
        WatcherTestParams{"Drisc0", {DRAM, DM, 0}},
        WatcherTestParams{"Drisc1", {DRAM, DM, 1}},
        WatcherTestParams{"Drisc2", {DRAM, DM, 2}},
        WatcherTestParams{"Drisc3", {DRAM, DM, 3}},
        WatcherTestParams{"Drisc4", {DRAM, DM, 4}},
        WatcherTestParams{"Drisc5", {DRAM, DM, 5}},
        WatcherTestParams{"Drisc6", {DRAM, DM, 6}},
        WatcherTestParams{"Drisc7", {DRAM, DM, 7}},
        WatcherTestParams{"DispatchDM2", {DISPATCH, DM, 2}}),
    [](const ::testing::TestParamInfo<WatcherTestParams>& info) { return info.param.test_name; });

INSTANTIATE_TEST_SUITE_P(
    WatcherNonDefaultAssertTests,
    WatcherAssertTest,
    ::testing::Values(
        WatcherTestParams{"Brisc", {TENSIX, DM, 0}, dev_msgs::DebugAssertTripped},
        WatcherTestParams{"NCrisc", {TENSIX, DM, 1}, dev_msgs::DebugAssertNCriscNOCNonpostedAtomicsFlushedTripped},
        WatcherTestParams{"NCriscPacketTag", {TENSIX, DM, 1}, dev_msgs::DebugAssertNCriscNOCPacketTagClearedTripped},
        WatcherTestParams{"NCriscNocMid", {TENSIX, DM, 1}, dev_msgs::DebugAssertNocMidNotClearedTripped},
        // DM2 to DM7 only run on Quasar
        WatcherTestParams{"DM2", {TENSIX, DM, 2}, dev_msgs::DebugAssertTripped},
        WatcherTestParams{"DM3", {TENSIX, DM, 3}, dev_msgs::DebugAssertNCriscNOCReadsFlushedTripped},
        WatcherTestParams{"DM4", {TENSIX, DM, 4}, dev_msgs::DebugAssertNCriscNOCNonpostedWritesSentTripped},
        WatcherTestParams{"DM5", {TENSIX, DM, 5}, dev_msgs::DebugAssertNCriscNOCNonpostedAtomicsFlushedTripped},
        WatcherTestParams{"DM6", {TENSIX, DM, 6}, dev_msgs::DebugAssertRtaOutOfBounds},
        WatcherTestParams{"DM7", {TENSIX, DM, 7}, dev_msgs::DebugAssertCrtaOutOfBounds},
        WatcherTestParams{
            "DMHWFaultIllegalInstruction",
            {TENSIX, DM, 2},
            dev_msgs::DebugAssertHwFault,
            static_cast<uint32_t>(DmErrors::ILLEGAL_INSTRUCTION)},
        WatcherTestParams{
            "DMHWFaultUnalignedLoad",
            {TENSIX, DM, 3},
            dev_msgs::DebugAssertHwFault,
            static_cast<uint32_t>(DmErrors::UNALIGNED_LOAD)},
        WatcherTestParams{
            "DMHWFaultLoadAccessFault",
            {TENSIX, DM, 5},
            dev_msgs::DebugAssertHwFault,
            static_cast<uint32_t>(DmErrors::LOAD_ACCESS_FAULT)},
        WatcherTestParams{
            "DMHWFaultUnalignedStore",
            {TENSIX, DM, 6},
            dev_msgs::DebugAssertHwFault,
            static_cast<uint32_t>(DmErrors::UNALIGNED_STORE)},
        WatcherTestParams{
            "DMHWFaultStoreAccessFault",
            {TENSIX, DM, 7},
            dev_msgs::DebugAssertHwFault,
            static_cast<uint32_t>(DmErrors::STORE_ACCESS_FAULT)},
        WatcherTestParams{"ComputeHWFaultRead", {TENSIX, COMPUTE, 1}, dev_msgs::DebugAssertHwFault, 5},
        WatcherTestParams{"ComputeHWFaultWrite", {TENSIX, COMPUTE, 1}, dev_msgs::DebugAssertHwFault, 7},
        WatcherTestParams{"ComputeHWFaultIllegalInstruction", {TENSIX, COMPUTE, 0}, dev_msgs::DebugAssertHwFault, 8},
        WatcherTestParams{"ComputeHWFaultSemaphore", {TENSIX, COMPUTE, 0}, dev_msgs::DebugAssertHwFault, 9},
        // Both ends of the block numbering on real silicon: block 0, and block 32 where the
        // backwards ordering starts. These hang the board, so keep it to two.
        WatcherTestParams{"ComputeHWFaultReadTrisc0", {TENSIX, COMPUTE, 0}, dev_msgs::DebugAssertHwFault, 5},
        WatcherTestParams{
            "ComputeHWFaultIllegalInstructionTrisc3", {TENSIX, COMPUTE, 3}, dev_msgs::DebugAssertHwFault, 8},
        WatcherTestParams{"Trisc0", {TENSIX, COMPUTE, 0}, dev_msgs::DebugAssertNCriscNOCNonpostedWritesSentTripped},
        WatcherTestParams{"Trisc1", {TENSIX, COMPUTE, 1}, dev_msgs::DebugAssertNCriscNOCPostedWritesSentTripped},
        WatcherTestParams{"Trisc2", {TENSIX, COMPUTE, 2}, dev_msgs::DebugAssertNCriscNOCReadsFlushedTripped},
        WatcherTestParams{
            "Trisc3", {TENSIX, COMPUTE, 3}, dev_msgs::DebugAssertRtaOutOfBounds},  // Trisc3 only Runs on Quasar
        WatcherTestParams{"Erisc", {ACTIVE_ETH, DM, 0}, dev_msgs::DebugAssertNCriscNOCNonpostedAtomicsFlushedTripped},
        WatcherTestParams{"IErisc", {IDLE_ETH, DM, 0}, dev_msgs::DebugAssertNCriscNOCReadsFlushedTripped},
        WatcherTestParams{"Drisc0", {DRAM, DM, 0}, dev_msgs::DebugAssertTripped},
        WatcherTestParams{"DispatchDM2", {DISPATCH, DM, 2}, dev_msgs::DebugAssertTripped}),
    [](const ::testing::TestParamInfo<WatcherTestParams>& info) { return info.param.test_name; });

}  // namespace

// The watcher publishes its error before it reaches the catch that checks test mode, so a test can see the error and
// restore test mode (as teardown does) in between. The watcher must still stop quietly instead of rethrowing, which
// would terminate the process after the test has passed.
TEST_F(MeshWatcherFixture, TensixTestWatcherAssertTestModeOffAfterTrip) {
    using namespace CMAKE_UNIQUE_NAMESPACE;

    const bool is_quasar = MetalContext::instance().hal().get_arch() == tt::ARCH::QUASAR;
    if (this->IsSlowDispatch() && !is_quasar) {
        GTEST_SKIP() << "Slow Dispatch tests only run on Quasar for TENSIX cores";
    }
    // DM0/DM1 are reserved on Quasar.
    const HalProcessorIdentifier processor{
        HalProgrammableCoreType::TENSIX, HalProcessorClassType::DM, is_quasar ? 2 : 0};

    auto& rtoptions = MetalContext::instance().rtoptions();
    auto& watcher = *MetalContext::instance().watcher_server();
    this->RunTestOnDevice(
        [&](MeshWatcherFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
            // RunTest waits for the program until the watcher trips, so run it beside the check below.
            // An exception escaping a std::thread would terminate the process, so carry it back to this thread.
            std::atomic<bool> runner_done = false;
            std::exception_ptr runner_error;
            std::thread runner([&] {
                try {
                    RunTest(fixture, mesh_device, processor);
                } catch (...) {
                    runner_error = std::current_exception();
                }
                runner_done = true;
            });

            // Spin without sleeping: test mode has to go off in the short gap before the watcher's catch.
            const auto trip_deadline = std::chrono::steady_clock::now() + std::chrono::minutes(5);
            while (watcher.exception_message().empty() && !runner_done &&
                   std::chrono::steady_clock::now() < trip_deadline) {
            }
            const bool tripped = !watcher.exception_message().empty();
            if (tripped) {
                rtoptions.set_test_mode_enabled(false);

                // Give the watcher thread time to reach its catch. On the error path it stops the server.
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
                while (!watcher.killed_due_to_error() && std::chrono::steady_clock::now() < deadline) {
                    std::this_thread::sleep_for(std::chrono::milliseconds(1));
                }

                // Test mode lets RunTest's wait give up on the hung core.
                rtoptions.set_test_mode_enabled(true);
            }
            runner.join();
            if (runner_error) {
                std::rethrow_exception(runner_error);
            }
            ASSERT_TRUE(tripped) << "Watcher did not report the assert";
            EXPECT_TRUE(watcher.killed_due_to_error());
        },
        this->devices_[0]);
}

//////////////////////////////////////////////////////////////////////////////////////////
// Decoding of the Quasar hw fault error codes. No device needed here, so we can cover the
// codes the tests above can't reach: the kernel only knows how to trigger a few real faults.
// Checking substrings, otherwise every reworded message churns the whole table.
//////////////////////////////////////////////////////////////////////////////////////////
namespace {

struct HwFaultMessageParams {
    std::string test_name;
    uint32_t error_code;
    uint32_t err_data;
    std::vector<std::string> expected;
    std::vector<std::string> forbidden;
};

class WatcherHwFaultMessageTest : public ::testing::TestWithParam<HwFaultMessageParams> {};

TEST_P(WatcherHwFaultMessageTest, Decodes) {
    const auto& p = GetParam();
    const uint64_t hw_fault_info = (static_cast<uint64_t>(p.err_data) << 32) | p.error_code;
    const std::string msg = get_debug_assert_message(dev_msgs::DebugAssertHwFault, 0, hw_fault_info);

    ASSERT_FALSE(msg.empty()) << "no message for error_code 0x" << std::hex << p.error_code;
    for (const auto& s : p.expected) {
        EXPECT_NE(msg.find(s), std::string::npos) << "missing \"" << s << "\" in: " << msg;
    }
    for (const auto& s : p.forbidden) {
        EXPECT_EQ(msg.find(s), std::string::npos) << "unexpected \"" << s << "\" in: " << msg;
    }
}

INSTANTIATE_TEST_SUITE_P(
    WatcherHwFaultMessageTests,
    WatcherHwFaultMessageTest,
    ::testing::Values(
        // These report the PC up front, same as the DM faults.
        HwFaultMessageParams{
            "Trisc0TtiBufferHang", 0x0016, 0x1234, {"at PC 0x00001234", "Neo 0 TRISC0", "TTI_BUFFER_HANG"}, {}},
        HwFaultMessageParams{
            "Trisc1MemReadNoResponse", 0x0119, 0x1234, {"Neo 0 TRISC1", "MEM_READ_NO_RESPONSE"}, {}},
        HwFaultMessageParams{"Trisc2StackOverflow", 0x021f, 0x1234, {"Neo 0 TRISC2", "STACK_OVERFLOW"}, {}},
        HwFaultMessageParams{"Trisc3L1IllegalAccess", 0x0328, 0x1234, {"Neo 0 TRISC3", "L1_ILLEGAL_ACCESS"}, {}},
        HwFaultMessageParams{"Neo3Trisc1", 0xc128, 0x1234, {"Neo 3 TRISC1", "L1_ILLEGAL_ACCESS"}, {}},
        HwFaultMessageParams{"TriscUnknownIndex", 0x0099, 0x1234, {"Neo 0 TRISC0", "unknown code 0x99"}, {}},

        // Blocks 32..35 run backwards: 32 is TRISC3, 35 is TRISC0.
        HwFaultMessageParams{
            "IllegalInstructionTrisc3",
            0x2041,
            0x1234,
            {"Neo 0 TRISC3", "ILLEGAL_INSTRUCTION_TRISC3", "opcode 0x41", "offending instruction: 0x00001234"},
            {"at PC"}},
        HwFaultMessageParams{
            "IllegalInstructionTrisc0", 0x2341, 0x1234, {"Neo 0 TRISC0", "ILLEGAL_INSTRUCTION_TRISC0"}, {}},

        // Blocks 5,6,7 are the unpackers, 8,9 the packers.
        HwFaultMessageParams{"Unpacker0BadFormat", 0x0500, 0, {"UNPACKER_0", "ILLEGAL_FORMAT_CONVERSION"}, {"TRISC"}},
        HwFaultMessageParams{"Unpacker2LimitBelowStart", 0x0701, 0, {"UNPACKER_2", "BUFFER_LIMIT_BELOW_START"}, {}},
        HwFaultMessageParams{"Packer0BadTileSize", 0x0802, 0, {"PACKER_0", "ILLEGAL_TILE_SIZE"}, {}},
        HwFaultMessageParams{"Packer1BadFormat", 0x0900, 0, {"PACKER_1", "ILLEGAL_FORMAT_CONVERSION"}, {}},

        // Semaphore number comes back in ERR_DATA.
        HwFaultMessageParams{
            "NeoSemaphoreGetUninit",
            0x0c03,
            0x0100,
            {"NEO_SEMAPHORES", "GET_ON_UNINITIALIZED", "semaphore index: 0x00000100"},
            {"TRISC", "at PC"}},
        HwFaultMessageParams{"NeoSemaphoreWaitUninit", 0x0c01, 0, {"WAIT_ON_UNINITIALIZED"}, {}},
        HwFaultMessageParams{"GlobalSemaphoreGetUnderflow", 0x0d05, 0, {"GLOBAL_SEMAPHORES", "GET_UNDERFLOW"}, {}},
        HwFaultMessageParams{"GlobalSemaphorePostOverflow", 0x0d04, 0, {"GLOBAL_SEMAPHORES", "POST_OVERFLOW"}, {}},
        HwFaultMessageParams{"SemaphoreUnknownIndex", 0x0c07, 0, {"NEO_SEMAPHORES", "unknown code 0x07"}, {}},

        // Sticky bitmask, so both bits can be set at once.
        HwFaultMessageParams{"SfpuCcStackOverflow", 0x0e01, 0, {"SFPU", "CC_STACK_OVERFLOW"}, {"CC_STACK_UNDERFLOW"}},
        HwFaultMessageParams{"SfpuCcStackUnderflow", 0x0e02, 0, {"SFPU", "CC_STACK_UNDERFLOW"}, {}},
        HwFaultMessageParams{
            "SfpuCcStackBothBits", 0x0e03, 0, {"SFPU", "CC_STACK_OVERFLOW + CC_STACK_UNDERFLOW"}, {}},

        // No error index on these, so nothing in parens.
        HwFaultMessageParams{"EdcFatal", 0x0a00, 0, {"EDC_FATAL_ERROR"}, {"(", "TRISC"}},
        HwFaultMessageParams{"EdcCorrectable", 0x0b00, 0, {"EDC_CORRECTABLE_ERROR"}, {"("}},

        // Index is which counter tripped, not a reason code.
        HwFaultMessageParams{
            "TileCounter7", 0x0f07, 0x0008, {"TILE_COUNTERS", "counter 7", "tile counter index: 0x00000008"}, {}},
        HwFaultMessageParams{"TileCounter31", 0x0f1f, 0, {"counter 31"}, {}},

        // Should still print something instead of a blank cause.
        HwFaultMessageParams{"UnallocatedBlock04", 0x0400, 0, {"unknown code 0x04"}, {}},
        HwFaultMessageParams{"UnallocatedBlock3f", 0x3f00, 0, {"unknown code 0x3f"}, {}},

        // Anything <= 7 is a DM mcause, not a block code.
        HwFaultMessageParams{
            "DmLoadAccessFault",
            static_cast<uint32_t>(DmErrors::LOAD_ACCESS_FAULT),
            0x1234,
            {"at PC", "LOAD_ACCESS_FAULT"},
            {"Neo"}}),
    [](const ::testing::TestParamInfo<HwFaultMessageParams>& info) { return info.param.test_name; });

// Neo used to be read from the wrong bits and always came out as 0.
TEST(WatcherHwFaultMessage, ReportsEveryNeoAndTrisc) {
    for (uint32_t neo = 0; neo < 4; neo++) {
        for (uint32_t trisc = 0; trisc < 4; trisc++) {
            const uint32_t error_code = (neo << 14) | (trisc << 8) | 0x28;  // L1_ILLEGAL_ACCESS
            const std::string msg = get_debug_assert_message(dev_msgs::DebugAssertHwFault, 0, error_code);
            EXPECT_NE(msg.find(fmt::format("Neo {} TRISC{}", neo, trisc)), std::string::npos) << msg;
        }
    }
}

// Block 32 is the one an exclusive bound misses.
TEST(WatcherHwFaultMessage, IllegalInstructionThreadOrderIsReversed) {
    for (uint32_t block = 32; block <= 35; block++) {
        const std::string msg =
            get_debug_assert_message(dev_msgs::DebugAssertHwFault, 0, (block << 8) | 0x41);
        EXPECT_NE(msg.find(fmt::format("Neo 0 TRISC{}", 35 - block)), std::string::npos) << msg;
    }
}

// Full expected strings for a handful of codes. The table above covers breadth but only checks
// pieces, so a scrambled field order or stray text would slip through it. Deliberately short:
// every message reword has to touch these by hand.
TEST(WatcherHwFaultMessage, ExactMessages) {
    struct Golden {
        uint32_t error_code;
        uint32_t err_data;
        std::string expected;
    };
    const std::vector<Golden> golden = {
        // 0x19 and 0x16 are the pair that's easy to mix up, so pin both.
        {0x0119,
         0x00001234,
         "hardware fault occurred at PC 0x00001234 on Neo 0 TRISC1 with cause: ERROR_TRISC1 (MEM_READ_NO_RESPONSE), "
         "error_code 0x0119"},
        {0x0016,
         0x00001234,
         "hardware fault occurred at PC 0x00001234 on Neo 0 TRISC0 with cause: ERROR_TRISC0 (TTI_BUFFER_HANG), "
         "error_code 0x0016"},
        // Backwards thread numbering plus the trailing-field shape.
        {0x2041,
         0x00001234,
         "hardware fault occurred on Neo 0 TRISC3 with cause: ILLEGAL_INSTRUCTION_TRISC3 (opcode 0x41), "
         "error_code 0x2041, offending instruction: 0x00001234"},
        // Both sticky bits joined.
        {0x0e03,
         0,
         "hardware fault occurred on Neo 0 with cause: SFPU (CC_STACK_OVERFLOW + CC_STACK_UNDERFLOW), "
         "error_code 0x0e03, faulting address or instruction: 0x00000000"},
        {0x0c03,
         0x00000100,
         "hardware fault occurred on Neo 0 with cause: NEO_SEMAPHORES (GET_ON_UNINITIALIZED), error_code 0x0c03, "
         "semaphore index: 0x00000100"},
        {0x3f00,
         0,
         "hardware fault occurred on Neo 0 with cause: unknown code 0x3f, error_code 0x3f00, "
         "faulting address or instruction: 0x00000000"},
        // A DM mcause, which takes the other branch entirely.
        {static_cast<uint32_t>(DmErrors::LOAD_ACCESS_FAULT),
         0x00001234,
         "hardware fault occurred at PC 0x0. Cause: LOAD_ACCESS_FAULT, faulting address or instruction: 0x00001234"},
    };
    for (const auto& g : golden) {
        const uint64_t hw_fault_info = (static_cast<uint64_t>(g.err_data) << 32) | g.error_code;
        EXPECT_EQ(get_debug_assert_message(dev_msgs::DebugAssertHwFault, 0, hw_fault_info), g.expected)
            << "error_code 0x" << std::hex << g.error_code;
    }
}

// The caller reads an empty message as data corruption, so nothing should produce one.
TEST(WatcherHwFaultMessage, NeverEmptyForAnyErrorCode) {
    for (uint32_t error_code = 0; error_code <= 0xffff; error_code++) {
        ASSERT_FALSE(get_debug_assert_message(dev_msgs::DebugAssertHwFault, 0, error_code).empty())
            << "empty message for error_code 0x" << std::hex << error_code;
    }
}

}  // namespace

namespace {

// A DM and a TRISC claim the same word many times, as two asserting cores would. Exactly one must win each round.
void RunAssertClaimRaceTest(MeshWatcherFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    constexpr uint32_t scratch_bytes = 256;
    // ttsim advances one cycle per host read, so 1000 rounds take over 20 minutes there.
    const uint32_t iterations = MetalContext::instance().rtoptions().is_ttsim_simulator() ? 100 : 1000;
    const NodeCoord node{0, 0};

    distributed::DeviceLocalBufferConfig local_cfg{.page_size = scratch_bytes, .buffer_type = BufferType::L1};
    distributed::ReplicatedBufferConfig global_cfg{.size = scratch_bytes};
    auto buffer = distributed::MeshBuffer::create(global_cfg, local_cfg, mesh_device.get());
    const uint32_t scratch = buffer->address();
    ASSERT_EQ(scratch % 64, 0u);
    std::vector<uint32_t> zeros(scratch_bytes / sizeof(uint32_t), 0);
    slow_dispatch::WriteToL1(*mesh_device, node, scratch, zeros);

    const std::filesystem::path source = "tests/tt_metal/tt_metal/test_kernels/misc/watcher_assert_claim_race.cpp";
    const KernelSpecName dm{"dm"};
    const KernelSpecName trisc{"trisc"};
    const KernelSpec::RuntimeArgSchema schema{.runtime_arg_names = {"scratch", "iterations"}};
    KernelSpec dm_spec{
        .unique_id = dm,
        .source = source,
        .num_threads = 1,
        .runtime_arg_schema = schema,
        .hw_config = DataMovementHardwareConfig{}};
    KernelSpec trisc_spec{
        .unique_id = trisc,
        .source = source,
        .num_threads = 1,
        .runtime_arg_schema = schema,
        .hw_config = ComputeHardwareConfig{}};
    WorkUnitSpec work_unit{.name = "main", .kernels = {dm, trisc}, .target_nodes = node};
    ProgramSpec spec{.name = "assert_claim_race", .kernels = {dm_spec, trisc_spec}, .work_units = {work_unit}};
    Program program(*mesh_device, spec);
    ProgramRunArgs params;
    for (const auto& kernel : {dm, trisc}) {
        params.kernel_run_args.push_back(ProgramRunArgs::KernelRunArgs{
            .kernel = kernel,
            .runtime_arg_values =
                MakeRuntimeArgsForSingleNode(node, {{"scratch", scratch}, {"iterations", iterations}}),
        });
    }
    program.set_program_run_args(params);
    distributed::MeshWorkload workload;
    workload.add_program(distributed::MeshCoordinateRange(mesh_device->shape()), std::move(program));
    fixture->RunProgram(mesh_device, workload);

    std::vector<uint32_t> results;
    slow_dispatch::ReadFromL1(*mesh_device, node, scratch, 5 * sizeof(uint32_t), results);
    log_info(
        LogTest,
        "assert claim race: {} rounds, both won {}, none won {}, DM won {}, TRISC won {}",
        results[2],
        results[0],
        results[1],
        results[3],
        results[4]);
    EXPECT_EQ(results[2], iterations);
    EXPECT_EQ(results[0], 0u) << "rounds in which both the DM and the TRISC won the claim";
    EXPECT_EQ(results[1], 0u) << "rounds in which neither won the claim";
    // If one side always won, the claims never overlapped and the test proves nothing.
    EXPECT_GT(results[3], 0u) << "rounds the DM won";
    EXPECT_GT(results[4], 0u) << "rounds the TRISC won";
}

}  // namespace

TEST_F(MeshWatcherFixture, QuasarAssertClaimDmTriscRace) {
    if (MetalContext::instance().hal().get_arch() != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Quasar only";
    }
    const auto& rtoptions = MetalContext::instance().rtoptions();
    if (!rtoptions.get_noc_att_map().has_value() && rtoptions.get_quasar_noc_api_version() < 2) {
        GTEST_SKIP() << "The DM claim needs the NoC CAS, which NoC API v1 lacks";
    }
    this->RunTestOnDevice(RunAssertClaimRaceTest, this->devices_[0]);
}
