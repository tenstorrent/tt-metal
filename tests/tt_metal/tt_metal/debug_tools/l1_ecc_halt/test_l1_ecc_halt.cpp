// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Blackhole silicon L1 ECC halt. The tests come in three kinds:
// 1. Emulated halt: Blackhole has no L1 error injection, so the host writes the halt record the BRISC handler would
//    write. These cover the host side: Finish and EventSynchronize report the halt, and the message names the cause.
// 2. Real ECC errors: a NoC read or a load past the end of L1 raises real SBEs and DBEs from the unpopulated rows.
//    Every DBE must interrupt, and the handler must return without halting.
// 3. Real interrupt: the watchdog's software interrupt raises IRQ 3, and the real handler halts the core and announces
//    the halt to ARC's PMM. Reopening the device must then release the BRISC from the handler.

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <tt-metalium/mesh/allocator.hpp>
#include <tt-metalium/memory/buffer/buffer_types.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <tt-metalium/workload/program.hpp>
#include <tt-metalium/workload/specification/program_spec.hpp>
#include <tt-metalium/workload/run_args/program_run_args.hpp>
#include <tt-logger/tt-logger.hpp>
#include <tt-umd/device_events/device_event_reader.hpp>

#include <tt-metalium/vocabulary/hal_types.hpp>
#include "device_event_test_utils.hpp"
#include "hostdev/device_events.h"
#include "hostdev/l1_ecc_halt_constants.h"
#include "impl/context/metal_context.hpp"
#include "tt_metal/impl/debug/device_error_watch.hpp"
#include "llrt/hal.hpp"
#include "llrt/tt_cluster.hpp"
#include "mesh_dispatch_fixture.hpp"

using namespace tt;
using namespace tt::tt_metal;
using ::testing::HasSubstr;
using ::testing::ThrowsMessage;

namespace {

constexpr const char* hang_kernel = "tests/tt_metal/tt_metal/test_kernels/misc/l1_ecc_halt_hang.cpp";
constexpr const char* overread_kernel = "tests/tt_metal/tt_metal/test_kernels/misc/l1_ecc_overread.cpp";
constexpr const char* mret_btb_alias_kernel = "tests/tt_metal/tt_metal/test_kernels/misc/l1_ecc_mret_btb_alias.cpp";
constexpr const char* sbe_then_dbe_kernel = "tests/tt_metal/tt_metal/test_kernels/misc/l1_ecc_sbe_then_dbe.cpp";
constexpr const char* shared_noc_kernel = "tests/tt_metal/tt_metal/test_kernels/misc/l1_ecc_halt_shared_noc.cpp";
const CoreCoord test_core{0, 0};
constexpr auto report_deadline = std::chrono::seconds(30);
// Within the 10 s a wait stalls before it reads the halt records without an event.
constexpr auto event_report_deadline = std::chrono::seconds(5);

}  // namespace

class L1EccHaltTest : public MeshDispatchFixture {
protected:
    void SetUp() override {
        auto& ctx = MetalContext::instance();
        if (ctx.get_cluster().arch() != tt::ARCH::BLACKHOLE ||
            ctx.get_cluster().get_target_device_type() != tt::TargetDevice::Silicon ||
            !ctx.rtoptions().get_l1_ecc_halt_enabled()) {
            GTEST_SKIP() << "L1 ECC halt runs only on Blackhole silicon with the feature enabled";
        }
        MeshDispatchFixture::SetUp();
        test_target_ =
            tt_cxy_pair(devices_[0]->get_device_ids()[0], devices_[0]->worker_core_from_logical_core(test_core));
    }

    // One data-movement kernel on `nodes`, every node getting the same positional runtime args (read with
    // get_arg_val, which a kernel with no named args shares with the runtime varargs).
    distributed::MeshWorkload dm_workload(
        const char* kernel_path,
        const NodeRange& nodes,
        const std::vector<uint32_t>& runtime_args,
        DataMovementProcessor processor = DataMovementProcessor::RISCV_0) {
        const KernelSpecName name{"dm"};
        const NOC noc = processor == DataMovementProcessor::RISCV_0 ? NOC::RISCV_0_default : NOC::RISCV_1_default;
        ProgramSpec spec{
            .name = "l1_ecc_halt",
            .kernels = {KernelSpec{
                .unique_id = name,
                .source = kernel_path,
                .hw_config =
                    DataMovementHardwareConfig{
                        .config_1xx =
                            DataMovementHardwareConfig::DataMovement1XXConfig{.processor = processor, .noc = noc},
                    },
                .advanced_options =
                    experimental::KernelAdvancedOptions{.num_runtime_varargs = static_cast<uint32_t>(runtime_args.size())},
            }},
            .work_units = {WorkUnitSpec{.name = "main", .kernels = {name}, .target_nodes = nodes}},
        };
        Program program(*devices_[0], spec);
        ProgramRunArgs::KernelRunArgs kernel_run_args{.kernel = name};
        for (const auto& node : nodes) {
            kernel_run_args.advanced_options.runtime_varargs[node] = runtime_args;
        }
        ProgramRunArgs run_args;
        run_args.kernel_run_args.push_back(std::move(kernel_run_args));
        program.set_program_run_args(run_args);
        distributed::MeshWorkload workload;
        auto zero = distributed::MeshCoordinate(0, 0);
        workload.add_program(distributed::MeshCoordinateRange(zero, zero), std::move(program));
        return workload;
    }

    distributed::MeshWorkload single_core_workload(
        const char* kernel_path,
        const std::vector<uint32_t>& runtime_args,
        DataMovementProcessor processor = DataMovementProcessor::RISCV_0) {
        return dm_workload(kernel_path, NodeRange{test_core}, runtime_args, processor);
    }

    uint64_t halt_record_addr() {
        const auto& hal = MetalContext::instance().hal();
        return hal.get_dev_addr(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::L1_ECC_HALT) +
               hal.get_dev_msgs_factory(HalProgrammableCoreType::TENSIX)
                   .offset_of<dev_msgs::l1_ecc_halt_slot_t>(dev_msgs::l1_ecc_halt_slot_t::Field::record);
    }

    // A halt record stays on the shared device, so every test that reports one reopens it before the next test.
    void expect_check_reports(const std::string& text) {
        get_shared_devices().needs_recovery = true;
        EXPECT_THAT(
            [&] { internal::DeviceErrorWatch(devices_[0].get()).check_now(); },
            ThrowsMessage<std::runtime_error>(HasSubstr(text)));
    }

    void expect_halt_reported_by(const std::function<void()>& wait) {
        get_shared_devices().needs_recovery = true;
        auto start = std::chrono::steady_clock::now();
        EXPECT_THAT(wait, ThrowsMessage<std::runtime_error>(HasSubstr("Reopening the device releases it")));
        EXPECT_LT(std::chrono::steady_clock::now() - start, report_deadline);
    }

    dev_msgs::l1_ecc_halt_msg_t record_ = MetalContext::instance()
                                              .hal()
                                              .get_dev_msgs_factory(HalProgrammableCoreType::TENSIX)
                                              .create<dev_msgs::l1_ecc_halt_msg_t>();
    tt_cxy_pair test_target_{0, CoreCoord{}};
};

TEST_F(L1EccHaltTest, EmulatedHaltIsReported) {
    record_.view().reason() = L1_ECC_HALT_REASON_UNEXPECTED;
    // The record survives until the next firmware init, so it can be written before the launch.
    MetalContext::instance().get_cluster().write_core(record_.data(), record_.size(), test_target_, halt_record_addr());
    auto workload = single_core_workload(hang_kernel, {0});
    auto& cq = devices_[0]->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, workload, false);
    expect_halt_reported_by([&] { distributed::Finish(cq); });
    EXPECT_TRUE(MetalContext::instance().device_error_detected());
    // A retry after the caught error must not return as if the work had completed.
    EXPECT_THROW(distributed::Finish(cq), std::runtime_error);
}

// The L1 address is (row * 32 + bank) * 16. Banks 16-31 are in the second last-error word.
TEST_F(L1EccHaltTest, HaltMessageNamesTheCause) {
    record_.view().reason() = L1_ECC_HALT_REASON_DBE;
    record_.view().last_l1_error_banks_0_15() = 0x8002000A;  // valid [31], bank 5 [17], row 10
    MetalContext::instance().get_cluster().write_core(record_.data(), record_.size(), test_target_, halt_record_addr());
    expect_check_reports("bank 5 row 10 (L1 0x1450)");

    MetalContext::instance().clear_device_error();
    record_.view().last_l1_error_banks_0_15() = 0x8000000A;  // valid [31], row 10
    record_.view().last_l1_error_banks_16_31() = 0x10000;    // bank 20 [16]
    MetalContext::instance().get_cluster().write_core(record_.data(), record_.size(), test_target_, halt_record_addr());
    expect_check_reports("bank 20 row 10 (L1 0x1540)");
}

TEST_F(L1EccHaltTest, EventSynchronizeReportsHalt) {
    if (this->IsSlowDispatch()) {
        GTEST_SKIP() << "Events are fast dispatch only";
    }
    record_.view().reason() = L1_ECC_HALT_REASON_UNEXPECTED;
    MetalContext::instance().get_cluster().write_core(record_.data(), record_.size(), test_target_, halt_record_addr());
    auto workload = single_core_workload(hang_kernel, {0});
    auto& cq = devices_[0]->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, workload, false);
    auto event = cq.enqueue_record_event_to_host();
    expect_halt_reported_by([&] { distributed::EventSynchronize(event); });
}

// The ECC scrubber reports false errors from the L1 rows past the populated end. A NoC read of the core's own L1
// past the end raises the same errors on demand: they must be detected and must not halt the core.
TEST_F(L1EccHaltTest, UnpopulatedRowErrorsAreIgnored) {
    auto& ctx = MetalContext::instance();
    if (ctx.rtoptions().get_watcher_enabled()) {
        GTEST_SKIP() << "Watcher NoC sanitize rejects the read past the end of L1";
    }
    const auto& hal = ctx.hal();
    constexpr uint32_t bytes = 1024;
    const uint32_t l1_end = hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE);
    const uint32_t dst = devices_[0]->allocator()->get_base_allocator_addr(HalMemType::L1);
    auto workload = single_core_workload(overread_kernel, {l1_end, dst, bytes});
    this->RunProgram(devices_[0], workload);

    uint32_t ctrl = 0, int_no = 0, irq3 = 0;
    ctx.get_cluster().read_reg(&ctrl, test_target_, hal.get_tensix_debug_reg_addr(TensixDebugReg::L1_ECC_CTRL));
    ctx.get_cluster().read_reg(&int_no, test_target_, hal.get_tensix_debug_reg_addr(TensixDebugReg::BRISC_INT_NO));
    ctx.get_cluster().read_reg(&irq3, test_target_, hal.get_tensix_debug_reg_addr(TensixDebugReg::PIC_HW_INT_3));
    // Firmware arms the L1 DBE interrupt on every error and leaves view 2 selected.
    EXPECT_EQ(ctrl, l1_ecc_ctrl_armed) << "ECC interrupts not armed, ECC_CTRL 0x" << std::hex << ctrl;
    EXPECT_EQ(int_no, 0u) << "BRISC interrupt left latched";
    // The DBEs raised IRQ 3, and only the handler's clear drops it.
    EXPECT_EQ(irq3, 0u) << "IRQ 3 still raised: the handler did not run";
    EXPECT_NO_THROW(internal::DeviceErrorWatch(devices_[0].get()).check_now());
    EXPECT_FALSE(ctx.device_error_detected());
}

// After a power cycle, most cores log a false error at another word's address, a populated row, unless firmware flushes
// the stale state first (flush_l1_ecc_error_banks). Only a power cycle brings it back and core (0,0) is usually clean,
// so this runs on every core, and without the flush it fails only on a freshly booted chip.
TEST_F(L1EccHaltTest, UnpopulatedRowErrorsAreIgnoredOnEveryCore) {
    auto& ctx = MetalContext::instance();
    if (ctx.rtoptions().get_watcher_enabled()) {
        GTEST_SKIP() << "Watcher NoC sanitize rejects the read past the end of L1";
    }
    const auto& hal = ctx.hal();
    constexpr uint32_t bytes = 1024;
    const uint32_t l1_end = hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE);
    const uint32_t dst = devices_[0]->allocator()->get_base_allocator_addr(HalMemType::L1);
    const CoreCoord grid = devices_[0]->compute_with_storage_grid_size();
    const CoreRange all({0, 0}, {grid.x - 1, grid.y - 1});
    auto workload = dm_workload(overread_kernel, all, {l1_end, dst, bytes});
    std::string error;
    try {
        this->RunProgram(devices_[0], workload);
    } catch (const std::exception& e) {
        error = e.what();
        get_shared_devices().needs_recovery = true;
    }

    uint32_t num_halted = 0;
    std::string halted;
    for (uint32_t y = 0; y < grid.y; y++) {
        for (uint32_t x = 0; x < grid.x; x++) {
            tt_cxy_pair target(test_target_.chip, devices_[0]->worker_core_from_logical_core({x, y}));
            ctx.get_cluster().read_core(record_.data(), record_.size(), target, halt_record_addr());
            if (record_.view().reason() != 0) {
                num_halted++;
                halted += fmt::format(" ({},{}) row {}", x, y, record_.view().last_l1_error_banks_0_15() & 0xFFF);
            }
        }
    }
    EXPECT_EQ(num_halted, 0u) << "cores halted on a false error, with the logged row:" << halted;
    EXPECT_TRUE(error.empty() || num_halted > 0) << "the program failed without an L1 ECC halt: " << error;
}

// The branch predictor indexes by a hash of the PC, so a taken branch elsewhere can make it predict the handler's mret
// as taken. The handler must still return. The kernel runs such a branch before each of its false errors.
TEST_F(L1EccHaltTest, MretWithAliasedBranchReturns) {
    auto& ctx = MetalContext::instance();
    if (ctx.rtoptions().get_watcher_enabled()) {
        GTEST_SKIP() << "Watcher NoC sanitize rejects the read past the end of L1";
    }
    const auto& hal = ctx.hal();
    constexpr uint32_t bytes = 1024;
    // The jump needs the same low byte as mret and the same byte2 ^ byte1. Stepping 256 B at a time through one 64 KB
    // block covers every byte1 once, so 128 KB always has a match.
    constexpr uint32_t scratch_bytes = 128 * 1024;
    constexpr uint32_t iterations = 10000;
    const uint32_t l1_end = hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE);
    // One L1 page holds the read destination, then the scratch, at the same address on every core.
    distributed::DeviceLocalBufferConfig local_config{
        .page_size = bytes + scratch_bytes, .buffer_type = BufferType::L1};
    distributed::ReplicatedBufferConfig buffer_config{.size = bytes + scratch_bytes};
    auto buffer = distributed::MeshBuffer::create(buffer_config, local_config, devices_[0].get());
    const uint32_t dst = buffer->address();
    const uint32_t scratch = dst + bytes;
    auto workload =
        single_core_workload(mret_btb_alias_kernel, {l1_end, dst, bytes, scratch, scratch_bytes, iterations});
    this->RunProgram(devices_[0], workload);

    std::vector<uint32_t> results(2, 0);
    ctx.get_cluster().read_core(results.data(), results.size() * sizeof(uint32_t), test_target_, scratch);
    ASSERT_NE(results[0], 0u) << "no mret found from the IRQ 3 handler to the end of BRISC firmware";
    ASSERT_NE(results[1], 0u) << "no scratch address aliases mret 0x" << std::hex << results[0];

    uint32_t int_no = 0, irq3 = 0;
    ctx.get_cluster().read_reg(&int_no, test_target_, hal.get_tensix_debug_reg_addr(TensixDebugReg::BRISC_INT_NO));
    ctx.get_cluster().read_reg(&irq3, test_target_, hal.get_tensix_debug_reg_addr(TensixDebugReg::PIC_HW_INT_3));
    EXPECT_EQ(int_no, 0u) << "BRISC still in the interrupt handler";
    EXPECT_EQ(irq3, 0u) << "IRQ 3 still raised";
    EXPECT_NO_THROW(internal::DeviceErrorWatch(devices_[0].get()).check_now());
    EXPECT_FALSE(ctx.device_error_detected());
}

// A DBE in the word of the last logged SBE must interrupt (#63755). False errors from the unpopulated rows change type
// from load to load, so NCRISC loads the first unpopulated word until the core's counts show only an SBE, and checks
// that the very next load clears them through BRISC's handler. Without that interrupt the counts stay stuck on the SBE.
// The scrubber can raise a DBE elsewhere in those rows, which interrupts either way, so the test wants several of these
// in a row.
TEST_F(L1EccHaltTest, DbeInWordOfLoggedSbeInterrupts) {
    auto& ctx = MetalContext::instance();
    const auto& hal = ctx.hal();
    auto& cluster = ctx.get_cluster();
    constexpr uint32_t handler_wait = 2000;
    constexpr uint32_t wanted = 3;
    constexpr auto timeout = std::chrono::seconds(30);
    const uint32_t l1_end = hal.get_dev_size(HalProgrammableCoreType::TENSIX, HalL1MemAddrType::BASE);
    const auto status_addr = static_cast<uint32_t>(hal.get_tensix_debug_reg_addr(TensixDebugReg::L1_ECC_STATUS));
    distributed::DeviceLocalBufferConfig local_config{.page_size = 32, .buffer_type = BufferType::L1};
    distributed::ReplicatedBufferConfig buffer_config{.size = 32};
    auto buffer = distributed::MeshBuffer::create(buffer_config, local_config, devices_[0].get());
    const uint32_t stop_addr = buffer->address(), result_addr = stop_addr + 16;
    std::vector<uint32_t> zeros(8, 0);
    cluster.write_core(zeros.data(), zeros.size() * sizeof(uint32_t), test_target_, stop_addr);

    auto workload = single_core_workload(
        sbe_then_dbe_kernel,
        {l1_end, handler_wait, status_addr, wanted, stop_addr, result_addr},
        DataMovementProcessor::RISCV_1);
    auto& cq = devices_[0]->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, workload, false);

    std::vector<uint32_t> result(2, 0);
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (result[0] < wanted && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(100));
        cluster.read_core(result.data(), result.size() * sizeof(uint32_t), test_target_, result_addr);
    }
    const uint32_t stop = 1;
    cluster.write_core(&stop, sizeof(stop), test_target_, stop_addr);
    distributed::Finish(cq);
    cluster.read_core(result.data(), result.size() * sizeof(uint32_t), test_target_, result_addr);
    log_info(tt::LogTest, "SBE then DBE: longest run {} of {} after {} loads", result[0], wanted, result[1]);
    EXPECT_EQ(result[0], wanted) << "at most " << result[0] << " of " << wanted
                                 << " DBEs in a row in the word of a logged SBE interrupted in " << result[1]
                                 << " loads";
    EXPECT_NO_THROW(internal::DeviceErrorWatch(devices_[0].get()).check_now());
    EXPECT_FALSE(ctx.device_error_detected());
}

TEST_F(L1EccHaltTest, WatchdogHaltIsReleasedOnReopen) {
    auto& ctx = MetalContext::instance();
    const tt_cxy_pair arc(test_target_.chip, arc_noc_x, arc_noc_y);
    // The handler's message, and so its mailbox word, carry the core's NOC0 coordinates.
    const auto noc0 =
        ctx.get_cluster()
            .get_soc_desc(test_target_.chip)
            .translate_coord_to(
                tt_xy_pair(test_target_.x, test_target_.y), tt::CoordSystem::TRANSLATED, tt::CoordSystem::NOC0);
    const uint32_t x = noc0.x;
    const uint32_t y = noc0.y;
    // The core's PMM mailbox word keeps the last message until an ARC reset, across processes. Clearing it first
    // means a match below comes from this run.
    const uint32_t pmm_clear = arc_pmm_clear_message(x, y);
    ctx.get_cluster().write_reg(&pmm_clear, arc, arc_pmm_message_addr);

    const auto chip = static_cast<ChipId>(test_target_.chip);
    // Created before the halt.
    const std::unique_ptr<tt::umd::DeviceEventReader> events = create_firmware_event_reader(chip);
    // Without NOC translation the halt handler does not send.
    const bool noc_translation = ctx.get_cluster().get_cluster_desc()->get_noc_translation_table_en().at(chip);
    const bool arc_handles = arc_handles_pmm(chip);
    const bool host_gets_events = arc_handles && events != nullptr;

    auto workload = single_core_workload(hang_kernel, {1});  // raises IRQ 3
    auto& cq = devices_[0]->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, workload, false);
    const auto halt_start = std::chrono::steady_clock::now();
    expect_halt_reported_by([&] { distributed::Finish(cq); });
    // The runtime's own listener gets the halt event, which ends the wait early.
    if (host_gets_events) {
        EXPECT_LT(std::chrono::steady_clock::now() - halt_start, event_report_deadline);
    }

    // Firmware never clears the watchdog interrupt, so the test does, first: left raised, it would halt the core again
    // as soon as the next firmware init arms IRQ 3.
    const uint32_t wdt_cntl = 0;
    ctx.get_cluster().write_reg(&wdt_cntl, test_target_, ctx.hal().get_tensix_debug_reg_addr(TensixDebugReg::WDT_CNTL));

    // The real handler wrote the record and is still running.
    uint32_t int_no = 0;
    ctx.get_cluster().read_reg(
        &int_no, test_target_, ctx.hal().get_tensix_debug_reg_addr(TensixDebugReg::BRISC_INT_NO));
    EXPECT_EQ(int_no, pic_num_sw_ints + pic_hw_int_err);
    ctx.get_cluster().read_core(record_.data(), record_.size(), test_target_, halt_record_addr());
    EXPECT_EQ(record_.view().reason(), L1_ECC_HALT_REASON_UNEXPECTED);
    // The handler selects other views before it halts, so only the interrupt enables are checked.
    EXPECT_EQ(record_.view().ecc_ctrl() & ~ECC_CTRL_VIEW_MASK, l1_ecc_ctrl_irq_enables);
    EXPECT_EQ(record_.view().type(), DEVICE_EVENT_L1_ECC_HALT);

    // BRISC announced the record to ARC through the PMM. ARC firmware that handles the message clears the mailbox word
    // and then the record's magic, after it publishes the event the wait above may already have seen; without such
    // firmware, both keep what BRISC wrote.
    uint32_t pmm_word = 0;
    uint32_t magic = 0;
    const auto read_pmm_state = [&] {
        ctx.get_cluster().read_reg(&pmm_word, arc, arc_pmm_mailbox_addr + sizeof(uint32_t) * (arc_pmm_grid_x * y + x));
        ctx.get_cluster().read_core(record_.data(), record_.size(), test_target_, halt_record_addr());
        magic = record_.view().magic();
    };
    read_pmm_state();
    const auto ack_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
    while (arc_handles && (pmm_word != 0 || magic != 0) && std::chrono::steady_clock::now() < ack_deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        read_pmm_state();
    }
    const uint32_t pmm_sent =
        arc_pmm_record_message(x, y, static_cast<uint32_t>(halt_record_addr())) & arc_pmm_mailbox_mask;
    log_info(
        tt::LogTest,
        "Core ({}, {}): PMM mailbox word 0x{:x}, record magic 0x{:x}: NOC translation {}, ARC firmware {} PMM "
        "messages, the host {} its events",
        x,
        y,
        pmm_word,
        magic,
        noc_translation ? "on" : "off",
        arc_handles ? "handles" : "does not handle",
        events != nullptr ? "reads" : "does not read");
    if (!noc_translation) {
        EXPECT_EQ(pmm_word, 0u) << "the halt handler sent a message without NOC translation";
        EXPECT_EQ(magic, tile_event_record_magic) << "record magic changed";
    } else if (!arc_handles) {
        EXPECT_EQ(pmm_word, pmm_sent) << "the halt message did not land";
        EXPECT_EQ(magic, tile_event_record_magic) << "record magic changed";
    } else {
        // ARC clears the mailbox word even when it rejects the record, and the magic only when it takes it.
        EXPECT_EQ(pmm_word, 0u) << "ARC did not clear the mailbox word";
        EXPECT_EQ(magic, 0u) << "ARC did not take the record";
    }
    if (host_gets_events) {
        // The event carries the record's header and its first 3 data words; the host reads the rest from L1.
        const uint16_t source = device_event_source_tile(test_target_.x, test_target_.y);
        bool found = false;
        // Other events on the chip can arrive first, so read until this core's arrives.
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(1);
        while (!found && std::chrono::steady_clock::now() < deadline) {
            const auto left =
                std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
            for (const tt::umd::DeviceEvent& e : events->read_for(16, left).events) {
                if (e.source != source) {
                    continue;
                }
                found = true;
                EXPECT_EQ(e.type, DEVICE_EVENT_L1_ECC_HALT);
                EXPECT_EQ(e.cause, L1_ECC_HALT_REASON_UNEXPECTED);
                EXPECT_EQ(e.data[0], record_.view().ecc_ctrl());
                EXPECT_EQ(e.data[1], record_.view().l1_counts());
                EXPECT_EQ(e.data[2], record_.view().last_l1_error_banks_0_15());
                log_info(
                    tt::LogTest,
                    "Event seq {} source 0x{:x} type 0x{:x} cause 0x{:x} data 0x{:x} 0x{:x} 0x{:x}",
                    e.seq,
                    e.source,
                    e.type,
                    e.cause,
                    e.data[0],
                    e.data[1],
                    e.data[2]);
                break;
            }
        }
        EXPECT_TRUE(found) << "no device event from translated (" << test_target_.x << ", " << test_target_.y << ")";
    }

    // Reopening must release the BRISC from its handler without a chip reset.
    destroy_shared_devices();
    create_shared_devices(l1_small_size_, trace_region_size_);
    devices_ = get_shared_devices().devices;
    ctx.get_cluster().read_reg(
        &int_no, test_target_, ctx.hal().get_tensix_debug_reg_addr(TensixDebugReg::BRISC_INT_NO));
    EXPECT_EQ(int_no, 0u) << "BRISC still in the interrupt handler after reopening";
    const uint32_t l1 = devices_[0]->allocator()->get_base_allocator_addr(HalMemType::L1);
    auto copy = single_core_workload(overread_kernel, {l1, l1 + 64, 64});
    this->RunProgram(devices_[0], copy);
}

// With both kernels on one NOC (SHARED_DISJOINT_TRAFFIC), NCRISC writes through the command buffer the halt handler's
// PMM message uses. The handler must stop NCRISC first: left running, NCRISC could change the message, and its
// stateful writes would follow the message's coordinate to ARC.
TEST_F(L1EccHaltTest, HaltStopsNcriscSharingTheNoc) {
    auto& ctx = MetalContext::instance();
    const auto chip = static_cast<ChipId>(test_target_.chip);
    const std::unique_ptr<tt::umd::DeviceEventReader> events = create_firmware_event_reader(chip);
    const bool host_gets_events = arc_handles_pmm(chip) && events != nullptr;

    constexpr uint32_t min_ncrisc_writes = 1000;
    const uint32_t l1 = devices_[0]->allocator()->get_base_allocator_addr(HalMemType::L1);
    const CoreCoord dst_virtual = devices_[0]->worker_core_from_logical_core(CoreCoord{1, 0});
    const tt_cxy_pair dst_target(test_target_.chip, dst_virtual);
    // Words 0 and 4: NCRISC's count and the count of its last issued write (l1_ecc_halt_shared_noc.cpp).
    std::array<uint32_t, 8> count{};
    ctx.get_cluster().write_core(count.data(), sizeof(count), test_target_, l1);
    ctx.get_cluster().write_core(count.data(), sizeof(count), dst_target, l1);

    const auto shared_noc0 = [](DataMovementProcessor processor) {
        return DataMovementHardwareConfig{
            .config_1xx =
                DataMovementHardwareConfig::DataMovement1XXConfig{
                    .processor = processor,
                    .noc = NOC::NOC_0,
                    .noc_mode = NOC_MODE::DM_DEDICATED_NOC,
                    .dedicated_noc_sharing = DedicatedNocSharing::SHARED_DISJOINT_TRAFFIC,
                },
        };
    };
    const KernelSpecName brisc_name{"brisc_halt"};
    const KernelSpecName ncrisc_name{"ncrisc_writer"};
    ProgramSpec spec{
        .name = "l1_ecc_halt_shared_noc",
        .kernels =
            {KernelSpec{
                 .unique_id = brisc_name,
                 .source = shared_noc_kernel,
                 .compile_time_args = {{"count_addr", l1}, {"min_writes", min_ncrisc_writes}},
                 .hw_config = shared_noc0(DataMovementProcessor::RISCV_0),
             },
             KernelSpec{
                 .unique_id = ncrisc_name,
                 .source = shared_noc_kernel,
                 .compile_time_args =
                     {{"count_addr", l1},
                      {"dst_x", static_cast<uint32_t>(dst_virtual.x)},
                      {"dst_y", static_cast<uint32_t>(dst_virtual.y)},
                      {"dst_addr", l1}},
                 .hw_config = shared_noc0(DataMovementProcessor::RISCV_1),
             }},
        .work_units = {WorkUnitSpec{
            .name = "main",
            .kernels = {brisc_name, ncrisc_name},
            .target_nodes = NodeCoord{test_core},
        }},
    };
    distributed::MeshWorkload workload;
    auto zero = distributed::MeshCoordinate(0, 0);
    workload.add_program(distributed::MeshCoordinateRange(zero, zero), Program(*devices_[0], spec));
    auto& cq = devices_[0]->mesh_command_queue(0);
    distributed::EnqueueMeshWorkload(cq, workload, false);
    const auto halt_start = std::chrono::steady_clock::now();
    expect_halt_reported_by([&] { distributed::Finish(cq); });
    // A lost message leaves the wait to the halt-record scan.
    if (host_gets_events) {
        EXPECT_LT(std::chrono::steady_clock::now() - halt_start, event_report_deadline);
    }

    // NCRISC is stopped: neither its count nor the copy on the destination core changes any more.
    std::array<uint32_t, 4> dst{};
    ctx.get_cluster().read_core(count.data(), sizeof(count), test_target_, l1);
    ctx.get_cluster().read_core(dst.data(), sizeof(dst), dst_target, l1);
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    std::array<uint32_t, 8> count_later{};
    std::array<uint32_t, 4> dst_later{};
    ctx.get_cluster().read_core(count_later.data(), sizeof(count_later), test_target_, l1);
    ctx.get_cluster().read_core(dst_later.data(), sizeof(dst_later), dst_target, l1);
    log_info(
        tt::LogTest, "NCRISC count {}, last issued write {}, the destination holds {}", count[0], count[4], dst[0]);
    EXPECT_GE(count[0], min_ncrisc_writes);
    EXPECT_EQ(count_later[0], count[0]) << "NCRISC still running after the halt";
    EXPECT_EQ(dst_later[0], dst[0]) << "NCRISC still writing after the halt";
    // Every write NCRISC issued has landed by now, so a destination behind the last one means a write went elsewhere.
    // The destination can be one ahead: NCRISC stopped between issuing a write and recording it.
    EXPECT_GE(dst[0], count[4]) << "a write NCRISC issued did not reach its destination";
    EXPECT_LE(dst[0], count[0]);

    // Reopening must start NCRISC again.
    const uint32_t wdt_cntl = 0;
    ctx.get_cluster().write_reg(&wdt_cntl, test_target_, ctx.hal().get_tensix_debug_reg_addr(TensixDebugReg::WDT_CNTL));
    destroy_shared_devices();
    create_shared_devices(l1_small_size_, trace_region_size_);
    devices_ = get_shared_devices().devices;
    auto copy = single_core_workload(overread_kernel, {l1, l1 + 64, 64}, DataMovementProcessor::RISCV_1);
    this->RunProgram(devices_[0], copy);
}
