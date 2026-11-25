// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <fmt/base.h>
#include <gtest/gtest.h>
#include <functional>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/vocabulary/core_coord.hpp>
#include <tt-metalium/workload/legacy/kernel_types.hpp>
#include <tt_stl/assert.hpp>
#include "debug_tools_fixture.hpp"
#include "debug_tools_test_utils.hpp"
#include <tt-metalium/vocabulary/hal_types.hpp>
#include <tt-metalium/mesh/legacy/device.hpp>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/mesh_workload.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include "impl/context/metal_context.hpp"
#include "impl/kernels/kernel.hpp"
#include <tt-umd/types/core_coordinates.hpp>
#include "impl/debug/debug_helpers.hpp"
#include "impl/dispatch/dispatch_engine_cores.hpp"
#include "host_api/temp_quasar_api.hpp"
#include "impl/metal2_host_api/helpers.hpp"
#include "distributed/mesh_device_impl.hpp"

//////////////////////////////////////////////////////////////////////////////////////////
// A test for checking debug ring buffer feature.
//////////////////////////////////////////////////////////////////////////////////////////
using namespace tt;
using namespace tt::tt_metal;

// 22 Quasar writers x 5 = 110 entries, within the 128-entry buffer so nothing is evicted
constexpr uint32_t NUM_PUSHES_MULTI = 5;
// 6 dispatch-engine writers x 21 = 126 entries: as many as fit, so the writers overlap.
constexpr uint32_t num_pushes_multi_dispatch_engine = 21;

// Newest-first, limited to buffer capacity.
std::vector<std::string> get_expected_single_processor(
    const Hal& hal, HalProgrammableCoreType core_type, uint32_t thread_idx, uint32_t num_pushes) {
    bool is_mpsc = hal.has_mpsc_ring_buffer();
    uint32_t capacity = hal.get_ring_buffer_capacity();
    uint32_t first_visible = (num_pushes > capacity) ? num_pushes - capacity : 0;

    std::vector<uint32_t> data;
    for (uint32_t seq = num_pushes - 1; seq >= first_visible && seq < num_pushes; seq--) {
        data.push_back(is_mpsc ? ((thread_idx << 16) | seq) : ((seq << 16) | (seq + 1)));
    }

    std::vector<uint32_t> thread_indices;
    if (is_mpsc) {
        thread_indices.assign(data.size(), thread_idx);
    }
    std::vector<std::string> result = {"debug_ring_buffer="};
    auto lines = FormatRingBuffer(hal, data, thread_indices, core_type);
    result.insert(result.end(), lines.begin(), lines.end());
    return result;
}

// The kernel encodes get_hw_thread_idx(), so hw_id_offset shifts the loop index onto the physical
// ids actually launched (Quasar user DMs run on DM2...DM7, so hw_id_offset=2)
void append_expected_writers(
    std::vector<std::string>& expected,
    const std::function<std::string(uint32_t)>& prefix_for_thread,
    uint32_t num_threads,
    uint32_t hw_id_offset = 0,
    uint32_t num_pushes = NUM_PUSHES_MULTI) {
    for (uint32_t local_idx = 0; local_idx < num_threads; local_idx++) {
        uint32_t hw_id = local_idx + hw_id_offset;
        for (uint32_t seq = 0; seq < num_pushes; seq++) {
            expected.push_back(fmt::format("[{}]0x{:08x}", prefix_for_thread(hw_id), (hw_id << 16) | seq));
        }
    }
}

namespace {

constexpr const char* kernel_legacy = "tests/tt_metal/tt_metal/test_kernels/misc/watcher_ringbuf.cpp";

bool dispatch_engine_unavailable(const distributed::MeshDevice& mesh_device) {
    if (detail::resolve_sd_cq_kernel_core_type(mesh_device) != CoreType::DISPATCH) {
        log_info(LogTest, "Skipping: needs dispatch-engine cores (none here, or TT_METAL_TENSIX_DISPATCH_CORES set).");
        return true;
    }
    return false;
}

experimental::quasar::QuasarDataMovementConfig dispatch_engine_config(uint32_t num_pushes) {
    return {.num_threads_per_cluster = 1, .compile_args = {num_pushes}, .is_legacy_kernel = true};
}

void RunTest(
    MeshWatcherFixture* fixture,
    const std::shared_ptr<distributed::MeshDevice>& mesh_device,
    HalProcessorIdentifier processor) {
    // Set up program
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    Program program = CreateProgram(*mesh_device);
    auto* device = mesh_device->impl().get_devices()[0];

    // Depending on riscv type, choose one core to run the test on
    // and set up the kernel on the correct risc
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    bool is_quasar = device->arch() == tt::ARCH::QUASAR;
    // Push past capacity so the oldest entries are overwritten, whatever the buffer size.
    uint32_t num_pushes = hal.get_ring_buffer_capacity() + 12;
    constexpr const char* kernel_metal2 = "tests/tt_metal/tt_metal/test_kernels/misc/watcher_ringbuf_2_0.cpp";
    const KernelSpecName kRingbufKernelName{"ringbuf_kernel"};

    CoreCoord logical_core, virtual_core;
    switch (processor.core_type) {
        case HalProgrammableCoreType::TENSIX: {
            logical_core = CoreCoord{0, 0};
            virtual_core = device->worker_core_from_logical_core(logical_core);
            // ETH/DRAM below stay on the legacy host API; it has no Metal 2.0 equivalent.
            KernelSpec kernel_spec{.unique_id = kRingbufKernelName, .source = kernel_metal2};
            switch (processor.processor_class) {
                case HalProcessorClassType::DM: {
                    kernel_spec.compile_time_args["num_pushes"] = num_pushes;
                    if (is_quasar) {
                        // Launch on all 6 user DM threads (DM0/DM1 are reserved for the runtime) and filter in-kernel.
                        kernel_spec.num_threads = 6;
                        kernel_spec.compile_time_args["dm_id"] = processor.processor_type;
                        kernel_spec.hw_config = DataMovementHardwareConfig{};
                    } else {
                        kernel_spec.hw_config = DataMovementHardwareConfig{
                            .config_1xx =
                                DataMovementHardwareConfig::DataMovement1XXConfig{
                                    .processor = static_cast<tt_metal::DataMovementProcessor>(processor.processor_type),
                                    .noc = (processor.processor_type == 0) ? tt_metal::NOC::RISCV_0_default
                                                                           : tt_metal::NOC::RISCV_1_default,
                                },
                        };
                    }
                    break;
                }
                case HalProcessorClassType::COMPUTE: {
                    kernel_spec.compile_time_args["num_pushes"] = num_pushes;
                    kernel_spec.compiler_options.defines = {
                        {fmt::format("WATCHER_RINGBUF_TRISC{}", processor.processor_type), "1"}};
                    if (is_quasar) {
                        kernel_spec.num_threads = 1;
                        kernel_spec.hw_config = ComputeHardwareConfig{};
                    } else {
                        kernel_spec.hw_config = ComputeHardwareConfig{};
                    }
                    break;
                }
            }
            WorkUnitSpec wu{
                .name = "main",
                .kernels = {kRingbufKernelName},
                .target_nodes = NodeCoord{logical_core},
            };
            ProgramSpec spec{.name = "watcher_ringbuf", .kernels = {kernel_spec}, .work_units = {wu}};
            program = tt_metal::Program(*mesh_device, spec);
            break;
        }
        case HalProgrammableCoreType::ACTIVE_ETH:
            if (device->get_active_ethernet_cores(true).empty()) {
                log_info(LogTest, "Skipping this test since device has no active ethernet cores.");
                GTEST_SKIP();
            }
            logical_core = *(device->get_active_ethernet_cores(true).begin());
            virtual_core = device->ethernet_core_from_logical_core(logical_core);
            CreateKernel(
                program,
                kernel_legacy,
                logical_core,
                EthernetConfig{.noc = tt_metal::NOC::NOC_0, .compile_args = {num_pushes}});
            break;
        case HalProgrammableCoreType::IDLE_ETH:
            if (device->get_inactive_ethernet_cores().empty()) {
                log_info(LogTest, "Skipping this test since device has no inactive ethernet cores.");
                GTEST_SKIP();
            }
            logical_core = *(device->get_inactive_ethernet_cores().begin());
            virtual_core = device->ethernet_core_from_logical_core(logical_core);
            CreateKernel(
                program,
                kernel_legacy,
                logical_core,
                EthernetConfig{.eth_mode = Eth::IDLE, .noc = tt_metal::NOC::NOC_0, .compile_args = {num_pushes}});
            break;
        case HalProgrammableCoreType::DRAM: {
            if (!hal.has_programmable_core_type(HalProgrammableCoreType::DRAM)) {
                log_info(LogTest, "Skipping: DRAM programmable cores not available on this architecture.");
                GTEST_SKIP();
            }
            // Blackhole subchannel 0 is syseng-owned and has no DRISC firmware. Mimir exposes one
            // CCE per logical DRAM channel, with no subchannel dimension.
            logical_core = is_quasar ? CoreCoord{0, 0} : CoreCoord{0, 1};
            virtual_core = device->virtual_core_from_logical_core(logical_core, CoreType::DRAM);
            CreateKernel(
                program,
                kernel_legacy,
                logical_core,
                DramConfig{
                    .processor = static_cast<DataMovementProcessor>(processor.processor_type),
                    .noc = tt_metal::NOC::NOC_0,
                    .compile_args = {num_pushes}});
            break;
        }
        case HalProgrammableCoreType::DISPATCH: {
            if (!hal.has_programmable_core_type(HalProgrammableCoreType::DISPATCH)) {
                log_info(LogTest, "Skipping: dispatch-engine programmable cores not available on this architecture.");
                GTEST_SKIP();
            }
            if (dispatch_engine_unavailable(*mesh_device)) {
                GTEST_SKIP();
            }
            logical_core = detail::dispatch_engine_core(*mesh_device, 0);
            virtual_core = detail::dispatch_engine_virtual_core(*mesh_device, 0);
            detail::CreateDispatchEngineKernel(
                program,
                kernel_legacy,
                logical_core,
                static_cast<DataMovementProcessor>(processor.processor_type),
                dispatch_engine_config(num_pushes));
            break;
        }
        case HalProgrammableCoreType::COUNT: TT_THROW("Unsupported core type");
    }
    log_info(LogTest, "Running test on device {} core {}[{}]...", device->id(), logical_core, virtual_core);
    workload.add_program(device_range, std::move(program));

    // Run the program
    fixture->RunProgram(mesh_device, workload, true);

    log_info(tt::LogTest, "Checking file: {}", fixture->log_file_name);

    // Check log
    uint32_t thread_idx =
        hal.get_processor_index(processor.core_type, processor.processor_class, processor.processor_type);
    EXPECT_TRUE(FileContainsAllStringsInOrder(
        fixture->log_file_name, get_expected_single_processor(hal, processor.core_type, thread_idx, num_pushes)));
}

void RunCceMultiWriterTest(MeshWatcherFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    if (!hal.has_programmable_core_type(HalProgrammableCoreType::DRAM) || mesh_device->arch() != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "CCE multi-writer ringbuf requires Quasar DRAM/CCE cores";
    }
    const uint32_t num_harts = hal.get_num_risc_processors(HalProgrammableCoreType::DRAM);
    if (num_harts < 2) {
        GTEST_SKIP() << "CCE multi-writer ringbuf requires more than one DRAM processor";
    }

    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    Program program = Program();
    auto* device = mesh_device->get_devices()[0];
    const CoreCoord logical_core{0, 0};
    const CoreCoord virtual_core = device->virtual_core_from_logical_core(logical_core, CoreType::DRAM);
    constexpr const char* kernel_legacy = "tests/tt_metal/tt_metal/test_kernels/misc/watcher_ringbuf.cpp";

    for (uint32_t hart = 0; hart < num_harts; hart++) {
        CreateKernel(
            program,
            kernel_legacy,
            logical_core,
            DramConfig{
                .processor = static_cast<DataMovementProcessor>(hart),
                .noc = tt_metal::NOC::NOC_0,
                .compile_args = {NUM_PUSHES_MULTI}});
    }

    log_info(
        LogTest,
        "Running CCE multi-writer test on device {} core {}[{}] ({} harts)...",
        device->id(),
        logical_core,
        virtual_core,
        num_harts);
    workload.add_program(device_range, std::move(program));
    fixture->RunProgram(mesh_device, workload, true);

    // Every (hart, seq) pair must appear. 8 harts x 5 pushes fits in the 128-entry MPSC buffer, so
    // a missing tag is a lost write rather than eviction. Order is not asserted: the lock serializes
    // claims, not completion order.
    std::vector<std::string> expected = {"debug_ring_buffer="};
    auto dram_name = [&hal](uint32_t hw_id) {
        return hal.get_processor_class_name(HalProgrammableCoreType::DRAM, hw_id, false);
    };
    for (uint32_t hart = 0; hart < num_harts; hart++) {
        for (uint32_t seq = 0; seq < NUM_PUSHES_MULTI; seq++) {
            expected.push_back(fmt::format("[{}]0x{:08x}", dram_name(hart), (hart << 16) | seq));
        }
    }
    log_info(tt::LogTest, "Checking file: {}", fixture->log_file_name);
    EXPECT_TRUE(FileContainsAllStrings(fixture->log_file_name, expected));
}

// sem_wrap (Quasar only): the kernel starts the head so that half the pushes land before the rewind, then
// every entry and the final head are checked.
void RunMultiWriterTest(
    MeshWatcherFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device, bool sem_wrap) {
    const CoreCoord grid = mesh_device->compute_with_storage_grid_size();
    if (grid.x == 0 || grid.y == 0) {
        GTEST_SKIP() << "Tensix multi-writer ringbuf requires a non-empty compute grid";
    }
    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    auto device_range = distributed::MeshCoordinateRange(zero_coord, zero_coord);
    const auto& hal = tt::tt_metal::MetalContext::instance().hal();
    const auto& cluster = tt::tt_metal::MetalContext::instance().get_cluster();
    const bool is_quasar = mesh_device->arch() == tt::ARCH::QUASAR;
    CoreCoord logical_core{0, 0};
    const tt_cxy_pair core{
        static_cast<size_t>(mesh_device->impl().get_devices()[0]->id()),
        mesh_device->worker_core_from_logical_core(logical_core)};
    std::optional<uint32_t> expected_head;
    // Where the kernel hands the final head to the host.
    const auto head_addr =
        static_cast<uint32_t>(hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::DEFAULT_UNRESERVED));
    constexpr const char* kernel = "tests/tt_metal/tt_metal/test_kernels/misc/watcher_ringbuf_2_0.cpp";

    std::vector<KernelSpec> specs;
    std::vector<KernelSpecName> names;
    auto add_spec = [&](const char* name, KernelSpec spec) {
        spec.unique_id = KernelSpecName{name};
        spec.source = kernel;
        spec.compile_time_args["num_pushes"] = NUM_PUSHES_MULTI;
        if (sem_wrap) {
            spec.compiler_options.defines["WATCHER_RINGBUF_SEM_WRAP"] = "1";
            spec.compile_time_args["num_dm_threads"] = QUASAR_USER_DM_CORES_PER_NODE;
            spec.compile_time_args["num_tensixes"] = QUASAR_TENSIX_ENGINES_PER_NODE;
            spec.compile_time_args["head_addr"] = head_addr;
        }
        names.push_back(spec.unique_id);
        specs.push_back(std::move(spec));
    };
    auto tensix_name = [&hal](uint32_t hw_id) {
        return hal.get_processor_class_name(HalProgrammableCoreType::TENSIX, hw_id, false);
    };

    std::vector<std::string> expected = {"debug_ring_buffer="};
    if (is_quasar) {
        add_spec(
            "dm",
            {.num_threads = QUASAR_USER_DM_CORES_PER_NODE,
             .compiler_options = {.defines = {{"MULTI_DM_TEST", "1"}}},
             .hw_config = DataMovementHardwareConfig{}});
        add_spec(
            "compute",
            {.num_threads = QUASAR_TENSIX_ENGINES_PER_NODE,
             .compiler_options = {.defines = {{"MULTI_DM_TEST", "1"}}},
             .hw_config = ComputeHardwareConfig{}});
        // DM0/DM1 are reserved, so the launched threads land on DM2...DM7.
        const uint32_t num_trisc_writers = hal.get_processor_types_count(
            HalProgrammableCoreType::TENSIX, static_cast<uint32_t>(HalProcessorClassType::COMPUTE));
        const uint32_t first_trisc_hw_id =
            hal.get_processor_index(HalProgrammableCoreType::TENSIX, HalProcessorClassType::COMPUTE, 0);
        append_expected_writers(
            expected, tensix_name, QUASAR_USER_DM_CORES_PER_NODE, QUASAR_RESERVED_DM_CORES_PER_NODE);
        append_expected_writers(expected, tensix_name, num_trisc_writers, first_trisc_hw_id);
        if (sem_wrap) {
            const uint32_t total_pushes = (QUASAR_USER_DM_CORES_PER_NODE + num_trisc_writers) * NUM_PUSHES_MULTI;
            expected_head = total_pushes - total_pushes / 2;
            // Cleared so a kernel that never hands the head over fails the check.
            const uint32_t zero = 0;
            cluster.write_core(&zero, sizeof(zero), core, head_addr);
        }
    } else {
        add_spec(
            "brisc",
            {.hw_config = DataMovementHardwareConfig{
                 .config_1xx =
                     DataMovementHardwareConfig::DataMovement1XXConfig{
                         .processor = tt_metal::DataMovementProcessor::RISCV_0,
                         .noc = tt_metal::NOC::RISCV_0_default,
                     },
             }});
        add_spec(
            "ncrisc",
            {.hw_config = DataMovementHardwareConfig{
                 .config_1xx =
                     DataMovementHardwareConfig::DataMovement1XXConfig{
                         .processor = tt_metal::DataMovementProcessor::RISCV_1,
                         .noc = tt_metal::NOC::RISCV_1_default,
                     },
             }});
        // One compute kernel builds all 3 TRISC binaries; each needs its own define.
        add_spec(
            "trisc",
            {.compiler_options =
                 {.defines =
                      {{"WATCHER_RINGBUF_TRISC0", "1"},
                       {"WATCHER_RINGBUF_TRISC1", "1"},
                       {"WATCHER_RINGBUF_TRISC2", "1"}}},
             .hw_config = ComputeHardwareConfig{}});
        append_expected_writers(expected, tensix_name, 5);
    }

    WorkUnitSpec wu{.name = "main", .kernels = names, .target_nodes = NodeCoord{logical_core}};
    ProgramSpec spec{.name = "watcher_ringbuf_multi", .kernels = specs, .work_units = {wu}};
    workload.add_program(device_range, tt_metal::Program(*mesh_device, spec));

    const int dumps_before_run = MetalContext::instance().watcher_server()->dump_count();
    fixture->RunProgram(mesh_device, workload, true);

    if (expected_head) {
        const uint32_t max_head =
            *expected_head + (MetalContext::instance().watcher_server()->dump_count() - dumps_before_run);
        uint32_t head = 0;
        cluster.read_core(&head, sizeof(head), core, head_addr);
        EXPECT_GE(head, *expected_head);
        EXPECT_LE(head, max_head);
    }

    log_info(tt::LogTest, "Checking file: {}", fixture->log_file_name);
    EXPECT_TRUE(FileContainsAllStrings(fixture->log_file_name, expected));
}

// Every user DM on one dispatch engine pushes at once.
void RunDispatchEngineMultiWriterTest(
    MeshWatcherFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
    const auto& hal = MetalContext::instance().hal();
    const uint32_t num_dms = hal.get_processor_types_count(
        HalProgrammableCoreType::DISPATCH, static_cast<uint32_t>(HalProcessorClassType::DM));
    const uint32_t first_user_dm = QUASAR_RESERVED_DM_CORES_PER_NODE;
    const CoreCoord logical_core = detail::dispatch_engine_core(*mesh_device, 0);

    Program program = CreateProgram(*mesh_device);
    for (uint32_t dm = first_user_dm; dm < num_dms; dm++) {
        detail::CreateDispatchEngineKernel(
            program,
            kernel_legacy,
            logical_core,
            static_cast<DataMovementProcessor>(dm),
            dispatch_engine_config(num_pushes_multi_dispatch_engine));
    }
    std::vector<std::string> expected = {"debug_ring_buffer="};
    append_expected_writers(
        expected,
        [&hal](uint32_t hw_id) {
            return hal.get_processor_class_name(HalProgrammableCoreType::DISPATCH, hw_id, false);
        },
        num_dms - first_user_dm,
        first_user_dm,
        num_pushes_multi_dispatch_engine);

    distributed::MeshWorkload workload;
    auto zero_coord = distributed::MeshCoordinate(0, 0);
    workload.add_program(distributed::MeshCoordinateRange(zero_coord, zero_coord), std::move(program));
    fixture->RunProgram(mesh_device, workload, true);

    log_info(tt::LogTest, "Checking file: {}", fixture->log_file_name);
    EXPECT_TRUE(FileContainsAllStrings(fixture->log_file_name, expected));
}

struct RingBufferTestParams {
    std::string test_name;
    HalProcessorIdentifier processor;
};

class WatcherRingBufferTest : public MeshWatcherFixture, public ::testing::WithParamInterface<RingBufferTestParams> {};

TEST_P(WatcherRingBufferTest, TestWatcherRingBuffer) {
    const auto& params = GetParam();
    const auto& hal = MetalContext::instance().hal();
    const bool is_quasar = (hal.get_arch() == tt::ARCH::QUASAR);

    if (!hal.has_programmable_core_type(params.processor.core_type)) {
        GTEST_SKIP() << "Test " << params.test_name << ": core type not available on this architecture";
    }

    uint32_t available_processors = hal.get_processor_types_count(
        params.processor.core_type, static_cast<uint32_t>(params.processor.processor_class));
    if (params.processor.processor_type >= available_processors) {
        GTEST_SKIP() << "Test " << params.test_name << " requires processor type " << params.processor.processor_type
                     << " but only " << available_processors << " available on this architecture";
    }

    const bool is_dispatch = (params.processor.core_type == HalProgrammableCoreType::DISPATCH);
    const bool is_reserved_quasar_dm =
        is_quasar && (params.processor.core_type == HalProgrammableCoreType::TENSIX || is_dispatch) &&
        params.processor.processor_class == HalProcessorClassType::DM && params.processor.processor_type < 2;
    if (is_reserved_quasar_dm) {
        GTEST_SKIP() << "Test " << params.test_name << ": DM0/DM1 are reserved for the runtime on Quasar";
    }

    const bool is_idle_eth = (params.processor.core_type == HalProgrammableCoreType::IDLE_ETH);
    const bool is_dram = (params.processor.core_type == HalProgrammableCoreType::DRAM);
    if ((is_idle_eth || is_dram || is_dispatch) && !this->IsSlowDispatch()) {
        GTEST_SKIP() << "Test " << params.test_name << " requires Slow Dispatch";
    }

    const bool is_active_eth = (params.processor.core_type == HalProgrammableCoreType::ACTIVE_ETH);
    if (is_active_eth && !this->IsSlowDispatch()) {
        GTEST_SKIP() << "fast dispatch to active ethernet has been removed";
    }

    for (auto& mesh_device : this->devices_) {
        this->RunTestOnDevice(
            [&params](MeshWatcherFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
                RunTest(fixture, mesh_device, params.processor);
            },
            mesh_device);
    }
}

using enum HalProgrammableCoreType;
using enum HalProcessorClassType;

INSTANTIATE_TEST_SUITE_P(
    WatcherRingBufferTests,
    WatcherRingBufferTest,
    ::testing::Values(
        RingBufferTestParams{"Brisc", {TENSIX, DM, 0}},
        RingBufferTestParams{"NCrisc", {TENSIX, DM, 1}},
        RingBufferTestParams{"DM2", {TENSIX, DM, 2}},
        RingBufferTestParams{"DM3", {TENSIX, DM, 3}},
        RingBufferTestParams{"DM4", {TENSIX, DM, 4}},
        RingBufferTestParams{"DM5", {TENSIX, DM, 5}},
        RingBufferTestParams{"DM6", {TENSIX, DM, 6}},
        RingBufferTestParams{"DM7", {TENSIX, DM, 7}},
        RingBufferTestParams{"Trisc0", {TENSIX, COMPUTE, 0}},
        RingBufferTestParams{"Trisc1", {TENSIX, COMPUTE, 1}},
        RingBufferTestParams{"Trisc2", {TENSIX, COMPUTE, 2}},
        RingBufferTestParams{"Trisc3", {TENSIX, COMPUTE, 3}},  // Quasar only
        RingBufferTestParams{"Erisc", {ACTIVE_ETH, DM, 0}},
        RingBufferTestParams{"IErisc", {IDLE_ETH, DM, 0}},
        RingBufferTestParams{"Drisc0", {DRAM, DM, 0}},
        RingBufferTestParams{"Drisc1", {DRAM, DM, 1}},
        RingBufferTestParams{"Drisc2", {DRAM, DM, 2}},
        RingBufferTestParams{"Drisc3", {DRAM, DM, 3}},
        RingBufferTestParams{"Drisc4", {DRAM, DM, 4}},
        RingBufferTestParams{"Drisc5", {DRAM, DM, 5}},
        RingBufferTestParams{"Drisc6", {DRAM, DM, 6}},
        RingBufferTestParams{"Drisc7", {DRAM, DM, 7}},
        RingBufferTestParams{"DispatchDM2", {DISPATCH, DM, 2}}),
    [](const ::testing::TestParamInfo<RingBufferTestParams>& info) { return info.param.test_name; });

// Every writer on the core pushes from one program: 22 on Quasar (6 DMs + 16 TRISCs), 5 on
// Blackhole. The DM-vs-TRISC overlap is what the Quasar semaphore exists to serialize.
TEST_F(MeshWatcherFixture, TestWatcherRingBufferMpscMultiWriter) {
    const auto& hal = MetalContext::instance().hal();
    if (!hal.has_mpsc_ring_buffer()) {
        GTEST_SKIP() << "Multi-writer test requires the MPSC ring buffer";
    }
    for (auto& mesh_device : this->devices_) {
        this->RunTestOnDevice(
            [](MeshWatcherFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
                RunMultiWriterTest(fixture, mesh_device, false);
            },
            mesh_device);
    }
}

TEST_F(MeshWatcherFixture, TestWatcherRingBufferMpscDispatchEngineMultiWriter) {
    if (!MetalContext::instance().hal().has_programmable_core_type(HalProgrammableCoreType::DISPATCH)) {
        GTEST_SKIP() << "Dispatch-engine cores not available on this architecture";
    }
    if (!this->IsSlowDispatch()) {
        GTEST_SKIP() << "Dispatch-engine kernels require Slow Dispatch";
    }
    for (auto& mesh_device : this->devices_) {
        if (dispatch_engine_unavailable(*mesh_device)) {
            GTEST_SKIP();
        }
        this->RunTestOnDevice(
            [](MeshWatcherFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
                RunDispatchEngineMultiWriterTest(fixture, mesh_device);
            },
            mesh_device);
    }
}

// All user processors on the core push across the point where push_to_ring_buffer() rewinds the head
// before its semaphore saturates.
TEST_F(MeshWatcherFixture, TestWatcherRingBufferMpscSemaphoreRewind) {
    if (MetalContext::instance().hal().get_arch() != tt::ARCH::QUASAR) {
        GTEST_SKIP() << "Only Quasar keeps the MPSC head in a saturating semaphore";
    }
    for (auto& mesh_device : this->devices_) {
        this->RunTestOnDevice(
            [](MeshWatcherFixture* fixture, const std::shared_ptr<distributed::MeshDevice>& mesh_device) {
                RunMultiWriterTest(fixture, mesh_device, true);
            },
            mesh_device);
    }
}

// All CCE harts push concurrently through the cached atomic lock. Sequential Drisc0..Drisc7
// cases never contend that lock.
TEST_F(MeshWatcherFixture, TestWatcherRingBufferCceMultiWriter) {
    const auto& hal = MetalContext::instance().hal();
    if (!this->IsSlowDispatch()) {
        GTEST_SKIP() << "DRAM/CCE ringbuf requires Slow Dispatch";
    }
    if (!hal.has_programmable_core_type(HalProgrammableCoreType::DRAM)) {
        GTEST_SKIP() << "CCE multi-writer ringbuf requires DRAM programmable cores";
    }
    for (auto& mesh_device : this->devices_) {
        this->RunTestOnDevice(RunCceMultiWriterTest, mesh_device);
    }
}

}  // namespace
