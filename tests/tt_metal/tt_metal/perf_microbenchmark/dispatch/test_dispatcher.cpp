// SPDX-FileCopyrightText: © 2023 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include <gtest/gtest.h>
#include <tt-metalium/workload/legacy/host_api.hpp>
#include <tt-metalium/mesh/mesh_device.hpp>
#include <tt-metalium/execution/distributed.hpp>
#include <chrono>

#include "tests/tt_metal/tt_metal/common/mesh_dispatch_fixture.hpp"
#include "tt_metal/distributed/fd_mesh_command_queue.hpp"
#include "tt_metal/impl/dispatch/device_command.hpp"
#include "tt_metal/test_utils/stimulus.hpp"
#include "tt_metal/impl/dispatch/kernels/cq_commands.hpp"
#include <tt-umd/types/core_coordinates.hpp>
#include "tt_metal/impl/context/metal_context.hpp"
#include "tt_metal/impl/context/context_types.hpp"
#include <tt-metalium/utils/math.hpp>
#include "tt_metal/impl/host_api/temp_quasar_api.hpp"
#include "tt_metal/impl/dispatch/topology.hpp"
#include "tt_metal/impl/program/program_impl.hpp"
#include "tests/tt_metal/tt_metal/perf_microbenchmark/dispatch/common.h"
#include "distributed/mesh_device_impl.hpp"

/*
 * DISPATCHER MICROBENCHMARK SUITE (Fast Dispatch + Slow Dispatch)
 *
 * Architecture Overview:
 * This test suite validates the Dispatcher kernel in both Fast Dispatch (FD) and Slow Dispatch (SD)
 * modes by bypassing the standard high-level Enqueue APIs and directly constructing low-level command sequences.
 *
 * The test flow follows a "Shadow Model" pattern:
 * 1. Plan: Determine transfer sizes, destinations, and command types.
 * 2. Shadow: Update `Common::DeviceData` (the expectation model) to reflect what should happen.
 * 3. Build: Use `DeviceCommand` and `DeviceCommandCalculator` to construct binary
 *    command packets (HostMemDeviceCommand) exactly as the runtime would.
 * 4. Execute and Validate: Push commands to the hardware and validate device memory against
 *    `Common::DeviceData`.
 *
 * Execution backends:
 * - FD: Commands are pushed into the Issue Queue via FDMeshCommandQueue; the Prefetcher relays
 *   them to the Dispatcher.
 * - SD: Commands are serialized into a flat L1 buffer; spoof_prefetch.cpp replaces the real
 *   Prefetcher and drives cq_dispatch.cpp directly. Useful for bringup on new hardware where
 *   the FD host stack is not yet stable.
 *
 * Key Concepts:
 * - Issue Queue: Host-resident ring buffer where FD commands are written.
 * - Fetch Queue: Device-resident ring buffer (pointers) telling the Prefetcher where to look.
 * - Prefetcher: Kernel that pulls commands from Host/DRAM and relays them to the Dispatcher.
 * - Dispatcher: Kernel that parses commands and issues writes/signals to Worker cores.
 */

namespace tt::tt_metal::tt_dispatch_tests::dispatcher_tests {

constexpr uint32_t DEFAULT_ITERATIONS_LINEAR_WRITE = 3;
constexpr uint32_t DEFAULT_ITERATIONS_PAGED_WRITE = 1;
constexpr uint32_t DEFAULT_ITERATIONS_PACKED_WRITE = 1;
constexpr uint32_t DEFAULT_ITERATIONS_PACKED_WRITE_LARGE = 1;

// Packed writes accumulate into worker L1, which on the Quasar simulator is limited to the same
// device-data budget the prefetcher tests use. Transfers above this are clamped so they fit and the
// generated command count stays bounded.
constexpr uint32_t QUASAR_SIMULATION_PACKED_WRITE_MAX_BYTES = 96 * 1024;

// Params that control the data volume, iteration count, and multicast/unicast
// for the linear write test
struct LinearWriteParams {
    uint32_t transfer_size_bytes{};  // Total transfer size in bytes for the test iteration
    uint32_t num_iterations{};       // Number of iterations for the test
    bool is_mcast{};                 // Whether to use multicast or unicast
};

// How the paged write test reads PagedWriteParams::page_size. Random draws a size per run with
// page_size as the ceiling, so those cases sweep sizes across runs; Exact emits page_size itself,
// for cases that cover a property of one particular size.
enum class PageSizeMode : uint8_t { Random, Exact };

// Params that control the data volume, iteration count, and DRAM/L1
// for the paged write test
struct PagedWriteParams {
    uint32_t page_size{};                                // Page size in bytes
    uint32_t num_pages{};                                // Number of pages
    uint32_t num_iterations{};                           // Number of iterations for the test
    bool is_dram{};                                      // Whether to use DRAM or L1
    PageSizeMode page_size_mode = PageSizeMode::Random;  // Whether page_size is a ceiling or the size to emit
};

// Params that control the data volume, iteration count
// for the packed / large packed write test
struct PackedWriteParams {
    uint32_t transfer_size_bytes{};  // Total transfer size in bytes for the test iteration
    uint32_t num_iterations{};       // Number of iterations for the test
    // Zero retains the randomized transaction count. Stress cases can request a dense
    // packed-large command while the generator still observes the fetch-size limit.
    uint32_t target_sub_cmds{};
};

namespace DeviceDataUpdater {

// Update Common::DeviceData for packed large write
// Populates Common::DeviceData for the packed-large multicast path
void update_packed_large_write(
    const std::vector<uint32_t>& payload,
    Common::DeviceData& device_data,
    const CoreRange& worker_range,
    uint32_t l1_alignment) {
    // Update expected data model for all cores in range
    for (uint32_t y = worker_range.start_coord.y; y <= worker_range.end_coord.y; y++) {
        for (uint32_t x = worker_range.start_coord.x; x <= worker_range.end_coord.x; x++) {
            const CoreCoord core = {x, y};
            for (const uint32_t datum : payload) {
                device_data.push_one(core, 0, datum);
            }
            device_data.pad(core, 0, l1_alignment);
        }
    }
}

// Update Common::DeviceData for packed large unicast write
void update_packed_large_unicast_write(
    const std::vector<uint32_t>& payload,
    Common::DeviceData& device_data,
    const CoreCoord& worker_core,
    uint32_t l1_alignment) {
    for (const uint32_t datum : payload) {
        device_data.push_one(worker_core, 0, datum);
    }
    device_data.pad(worker_core, 0, l1_alignment);
}
}  // namespace DeviceDataUpdater

// Host-side helpers used by tests to emit the same CQ commands
// that dispatcher code emits. This namespace replicates the production code's command generation logic
// for testing purposes.
namespace CommandBuilder {

//  Builds a multi-transaction packed-large command
//  payload spans map 1:1 with the sub-command list
HostMemDeviceCommand build_packed_large_write_command(
    MetalContext& metal_ctx,
    const std::vector<CQDispatchWritePackedLargeSubCmd>& sub_cmds,
    const std::vector<std::vector<uint32_t>>& payloads,
    uint32_t cumulative_payload_bytes,
    uint32_t l1_alignment) {
    // Calculate the command size
    DeviceCommandCalculator cmd_calc(metal_ctx);
    cmd_calc.add_dispatch_write_packed_large(sub_cmds.size(), cumulative_payload_bytes);
    const uint32_t command_size_bytes = cmd_calc.write_offset_bytes();

    // Create the HostMemDeviceCommand with pre-calculated size
    HostMemDeviceCommand cmd(metal_ctx, command_size_bytes);

    // Build data spans pointing to the generated payloads
    std::vector<ttsl::Span<const uint8_t>> data_spans;
    data_spans.reserve(payloads.size());

    for (const auto& payload : payloads) {
        data_spans.emplace_back(reinterpret_cast<const uint8_t*>(payload.data()), payload.size() * sizeof(uint32_t));
    }

    // Add write packed large command with data inlined
    cmd.add_dispatch_write_packed_large(
        CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_TYPE_UNKNOWN,
        static_cast<uint16_t>(l1_alignment),
        sub_cmds.size(),
        sub_cmds,
        data_spans,
        nullptr);

    return cmd;
}

//  Builds a multi-transaction packed-large unicast command
//  payload spans map 1:1 with the sub-command list
HostMemDeviceCommand build_packed_large_unicast_write_command(
    MetalContext& metal_ctx,
    const std::vector<CQDispatchWritePackedLargeUnicastSubCmd>& sub_cmds,
    const std::vector<std::vector<uint32_t>>& payloads,
    uint32_t cumulative_payload_bytes,
    uint32_t l1_alignment) {
    // Calculate the command size
    DeviceCommandCalculator cmd_calc(metal_ctx);
    cmd_calc.add_dispatch_write_packed_large_unicast(sub_cmds.size(), cumulative_payload_bytes);
    const uint32_t command_size_bytes = cmd_calc.write_offset_bytes();

    // Create the HostMemDeviceCommand with pre-calculated size
    HostMemDeviceCommand cmd(metal_ctx, command_size_bytes);

    // Build data spans pointing to the generated payloads
    std::vector<ttsl::Span<const uint8_t>> data_spans;
    data_spans.reserve(payloads.size());

    for (const auto& payload : payloads) {
        data_spans.emplace_back(reinterpret_cast<const uint8_t*>(payload.data()), payload.size() * sizeof(uint32_t));
    }

    // Add write packed large unicast command with data inlined
    cmd.add_dispatch_write_packed_large_unicast(
        CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_TYPE_UNKNOWN,
        static_cast<uint16_t>(l1_alignment),
        sub_cmds.size(),
        sub_cmds,
        data_spans,
        nullptr);

    return cmd;
}
}  // namespace CommandBuilder

class BaseDispatchTestFixture : public Common::BaseTestFixture {
protected:
    // Common constants
    static constexpr uint32_t MAX_XFER_SIZE_16B = 4 * 1024;  // Shouldn't exceed max_fetch_bytes_
};

class DispatchLinearWriteTestFixture : public BaseDispatchTestFixture,
                                       public ::testing::WithParamInterface<LinearWriteParams> {
    uint32_t transfer_size_bytes_{};
    uint32_t num_iterations_{};
    bool is_mcast_{};

protected:
    // Default values for inline data and flush prefetch for linear write commands
    static constexpr bool inline_data_ = true;
    static constexpr bool flush_prefetch_ = true;

    void init_params(const LinearWriteParams& p) {
        transfer_size_bytes_ = p.transfer_size_bytes;
        num_iterations_ = p.num_iterations;
        is_mcast_ = p.is_mcast;
    }

public:
    void SetUp() override {
        BaseDispatchTestFixture::SetUp();
        init_params(GetParam());
    }

protected:
    uint32_t linear_write_noc_encoding(const CoreRange& worker_range) const {
        const CoreCoord first_virt =
            device_->virtual_core_from_logical_core(worker_range.start_coord, CoreType::WORKER);
        if (!is_mcast_) {
            return device_->get_noc_unicast_encoding(k_dispatch_downstream_noc, first_virt);
        }
        const CoreCoord last_virt = device_->virtual_core_from_logical_core(worker_range.end_coord, CoreType::WORKER);
        return device_->get_noc_multicast_encoding(k_dispatch_downstream_noc, CoreRange(first_virt, last_virt));
    }

    // Append random-sized linear write commands consuming budget_bytes, updating device_data.
    void append_random_linear_writes(
        std::vector<HostMemDeviceCommand>& commands,
        const CoreRange& worker_range,
        uint32_t noc_xy,
        uint32_t max_payload_per_cmd_bytes,
        uint32_t budget_bytes,
        Common::DeviceData& device_data) {
        const CoreCoord first_worker = worker_range.start_coord;
        auto& metal_ctx = MetalContext::instance(extract_context_id(device_));
        for (uint32_t remaining_bytes = budget_bytes; remaining_bytes > 0;) {
            uint32_t xfer_size_bytes =
                payload_generator_->get_random_size(MAX_XFER_SIZE_16B, bytes_per_16B_unit, remaining_bytes);
            xfer_size_bytes = std::min(xfer_size_bytes, max_payload_per_cmd_bytes);
            const uint32_t addr = device_data.get_result_data_addr(first_worker, 0);
            std::vector<uint32_t> payload = payload_generator_->generate_payload(xfer_size_bytes);
            Common::DeviceDataUpdater::update_linear_write(payload, device_data, worker_range, is_mcast_);
            commands.push_back(Common::CommandBuilder::build_linear_write_command<flush_prefetch_, inline_data_>(
                metal_ctx, payload, worker_range, is_mcast_, noc_xy, addr, xfer_size_bytes));
            remaining_bytes -= xfer_size_bytes;
        }
    }

    // Stress variants prepend dispatch-CB-boundary-crossing commands ahead of the random stream and
    // return the transfer bytes the crossing command consumed. Default: no prefix.
    virtual uint32_t prepend_linear_boundary_crossing(
        std::vector<HostMemDeviceCommand>&, const CoreRange&, uint32_t, uint32_t, Common::DeviceData&) {
        return 0;
    }

public:
    uint32_t get_transfer_size_bytes() const { return transfer_size_bytes_; }
    uint32_t get_num_iterations() const { return num_iterations_; }
    bool get_is_mcast() const { return is_mcast_; }

    void run_linear_write_test() {
        const uint32_t total_target_bytes = get_transfer_size_bytes();
        ASSERT_EQ(total_target_bytes % 16, 0) << "Require 16B alignment for write payload";

        log_info(
            tt::LogTest,
            "Target total: {} bytes, Iterations: {}, Multicast: {}",
            total_target_bytes,
            get_num_iterations(),
            is_mcast_);

        const CoreCoord first_worker = worker_start();
        const CoreRange worker_range = this->worker_range(first_worker, is_mcast_);

        const uint32_t l1_base = device_->allocator_impl()->get_base_allocator_addr(HalMemType::L1);
        const uint32_t dram_base = device_->allocator_impl()->get_base_allocator_addr(HalMemType::DRAM);

        // L1-only inline writes; skip DRAM prepopulation.
        Common::DeviceData device_data(
            device_, worker_range, l1_base, dram_base, nullptr, false, /*dram_data_size_words=*/0, cfg_);

        auto& metal_ctx = MetalContext::instance(extract_context_id(device_));
        DeviceCommandCalculator cmd_calc(metal_ctx);
        cmd_calc.add_dispatch_write_linear<flush_prefetch_, inline_data_>(0);
        const uint32_t max_payload_per_cmd_bytes = max_fetch_bytes_ - cmd_calc.write_offset_bytes();
        const uint32_t noc_xy = linear_write_noc_encoding(worker_range);

        if (is_mcast_) {
            device_data.relevel(tt::CoreType::WORKER);
        }

        std::vector<HostMemDeviceCommand> commands;
        const uint32_t prefix_bytes =
            prepend_linear_boundary_crossing(commands, worker_range, noc_xy, max_payload_per_cmd_bytes, device_data);
        append_random_linear_writes(
            commands, worker_range, noc_xy, max_payload_per_cmd_bytes, total_target_bytes - prefix_bytes, device_data);

        execute_generated_commands(commands, device_data, worker_range.size(), get_num_iterations());
    }
};

// Paged Writes to L1/DRAM
class DispatchPagedWriteTestFixture : public BaseDispatchTestFixture,
                                      public ::testing::WithParamInterface<PagedWriteParams> {
    uint32_t page_size_{};
    uint32_t num_pages_{};
    uint32_t num_iterations_{};
    bool is_dram_{};
    PageSizeMode page_size_mode_ = PageSizeMode::Random;

    // Get the logical core for this bank
    CoreCoord get_bank_core(uint32_t bank_id) const {
        // If DRAM, get the logical core from the DRAM channel
        if (is_dram_) {
            const auto dram_channel = device_->allocator_impl()->get_dram_channel_from_bank_id(bank_id);
            return device_->logical_core_from_dram_channel(dram_channel);
        }

        // If L1, get logical core from the bank id
        return device_->allocator_impl()->get_logical_core_from_bank_id(bank_id);
    }

protected:
    static constexpr bool inline_data_ = true;

    void init_params(const PagedWriteParams& p) {
        page_size_ = p.page_size;
        num_pages_ = p.num_pages;
        num_iterations_ = p.num_iterations;
        is_dram_ = p.is_dram;
        page_size_mode_ = p.page_size_mode;
    }

    // Base FD test fuzzes the page size up to the requested value unless the case asks for it exactly;
    // stress variants fix it.
    virtual uint32_t paged_write_page_size_bytes(uint32_t requested_page_size) {
        return get_page_size_mode() == PageSizeMode::Exact
                   ? requested_page_size
                   : payload_generator_->get_random_size(
                         MAX_XFER_SIZE_16B - 1, bytes_per_16B_unit, requested_page_size);
    }

    // Stress variants prepend dispatch-CB-boundary-crossing commands (transient, not modeled). Default: none.
    virtual void prepend_paged_boundary_crossing(std::vector<HostMemDeviceCommand>&, uint32_t) {}

public:
    void SetUp() override {
        BaseDispatchTestFixture::SetUp();
        init_params(GetParam());
    }

    // Tiles the requested page count into fetch-sized chunks,
    // preserving bank order, and emits one paged-write command per chunk
    std::vector<HostMemDeviceCommand> generate_paged_write_commands(
        uint32_t page_size_bytes,
        uint32_t page_size_alignment_bytes,
        uint32_t num_banks,
        uint32_t max_payload_per_cmd_bytes,
        tt::CoreType core_type,
        Common::DeviceData& device_data  // Pass by ref to update the expectation model
    ) {
        // This vector stores commands related information for each iteration
        std::vector<HostMemDeviceCommand> commands_per_iteration;
        const uint32_t page_size_words = page_size_bytes / sizeof(uint32_t);

        // A whole page has to fit in one command for the chunk loop below to make progress. Random
        // page sizes are bounded by MAX_XFER_SIZE_16B; a PageSizeMode::Exact case is bounded only by
        // what it asks for.
        TT_FATAL(
            page_size_bytes <= max_payload_per_cmd_bytes,
            "Paged write page size of {} B exceeds the {} B payload one command can carry; lower the page size or "
            "raise the fetch size",
            page_size_bytes,
            max_payload_per_cmd_bytes);

        uint32_t remaining_pages = num_pages_;
        uint32_t absolute_start_page = 0;

        auto& metal_ctx = MetalContext::instance(extract_context_id(device_));
        // This loop generates commands, payloads, and updates expectations all at once
        // Each iteration represents one "chunk" that fits in max_payload_per_cmd_bytes
        while (remaining_pages > 0) {
            // Calculate how many pages fit in this chunk
            const uint32_t max_pages_in_chunk = max_payload_per_cmd_bytes / page_size_bytes;
            const uint32_t pages_in_chunk = std::min(remaining_pages, max_pages_in_chunk);

            // Generate payload & update expectations *for this chunk*
            std::vector<uint32_t> chunk_payload;
            chunk_payload.reserve(pages_in_chunk * page_size_words);

            for (uint32_t page = 0; page < pages_in_chunk; ++page) {
                const uint32_t page_id = absolute_start_page + page;
                const uint32_t bank_id = page_id % num_banks;

                // Get the logical core for this bank
                CoreCoord bank_core = get_bank_core(bank_id);

                // Generate payload with page id
                std::vector<uint32_t> page_payload =
                    payload_generator_->generate_payload_with_page_id(page_size_words, page_id);

                // Update Common::DeviceData for paged write
                Common::DeviceDataUpdater::update_paged_write(
                    page_payload,
                    device_data,
                    bank_core,
                    bank_id,
                    page_size_alignment_bytes,
                    is_dram_ ? tt::CoreType::DRAM : tt::CoreType::WORKER);

                // Append page payload to chunk payload
                chunk_payload.insert(chunk_payload.end(), page_payload.begin(), page_payload.end());
            }

            // Calculate base address for the command
            const uint32_t bank_offset =
                tt::align(page_size_bytes, page_size_alignment_bytes) * (absolute_start_page / num_banks);
            const uint32_t base_addr = device_data.get_base_result_addr(core_type) + bank_offset;
            // Calculate start page for the command
            const uint16_t start_page_cmd = absolute_start_page % num_banks;

            // Create the HostMemDeviceCommand
            HostMemDeviceCommand cmd = Common::CommandBuilder::build_paged_write_command<inline_data_>(
                metal_ctx, chunk_payload, base_addr, page_size_bytes, pages_in_chunk, start_page_cmd, is_dram_);

            commands_per_iteration.push_back(std::move(cmd));

            // Update loop state
            remaining_pages -= pages_in_chunk;
            absolute_start_page += pages_in_chunk;
        }

        log_info(
            tt::LogTest,
            "Generated {} paged write command chunks for {} total pages",
            commands_per_iteration.size(),
            num_pages_);

        return commands_per_iteration;
    }

    uint32_t get_page_size() const { return page_size_; }
    PageSizeMode get_page_size_mode() const { return page_size_mode_; }
    uint32_t get_num_pages() const { return num_pages_; }
    uint32_t get_num_iterations() const { return num_iterations_; }
    bool get_is_dram() const { return is_dram_; }

    void run_paged_write_test() {
        const bool is_dram = get_is_dram();

        const CoreCoord first_worker = worker_start();
        const CoreRange worker_range = this->worker_range(first_worker, true);

        const uint32_t l1_base = device_->allocator_impl()->get_base_allocator_addr(HalMemType::L1);
        const uint32_t dram_base = device_->allocator_impl()->get_base_allocator_addr(HalMemType::DRAM);

        // Inline paged payloads; skip DRAM prepopulation (destinations start at the DRAM/L1 result base).
        Common::DeviceData device_data(
            device_, worker_range, l1_base, dram_base, nullptr, true, /*dram_data_size_words=*/0, cfg_);

        const auto buf_type = is_dram ? BufferType::DRAM : BufferType::L1;
        const uint32_t page_size_alignment_bytes = device_->allocator_impl()->get_alignment(buf_type);
        const uint32_t num_banks = device_->allocator_impl()->get_num_banks(buf_type);
        const tt::CoreType core_type = is_dram ? tt::CoreType::DRAM : tt::CoreType::WORKER;
        const uint32_t page_size_bytes = paged_write_page_size_bytes(get_page_size());

        auto& metal_ctx = MetalContext::instance(extract_context_id(device_));
        DeviceCommandCalculator cmd_calc(metal_ctx);
        cmd_calc.add_dispatch_write_paged<inline_data_>(page_size_bytes, 0);
        const uint32_t max_payload_per_cmd_bytes = max_fetch_bytes_ - cmd_calc.write_offset_bytes();

        log_info(
            tt::LogTest,
            "Paged Write test to {} - page_size: {} bytes, num_pages: {}, iterations: {}",
            is_dram ? "DRAM" : "L1",
            page_size_bytes,
            get_num_pages(),
            get_num_iterations());

        std::vector<HostMemDeviceCommand> commands;
        prepend_paged_boundary_crossing(commands, device_data.get_base_result_addr(core_type));
        auto paged_commands = generate_paged_write_commands(
            page_size_bytes, page_size_alignment_bytes, num_banks, max_payload_per_cmd_bytes, core_type, device_data);
        for (auto& cmd : paged_commands) {
            commands.push_back(std::move(cmd));
        }

        execute_generated_commands(commands, device_data, worker_range.size(), get_num_iterations());
    }
};

class DispatchPackedWriteTestFixture : public BaseDispatchTestFixture,
                                       public ::testing::WithParamInterface<PackedWriteParams> {
    uint32_t transfer_size_bytes_{};
    uint32_t num_iterations_{};
    uint32_t target_sub_cmds_{};

    // Clamp xfer_size to fit within max_fetch_bytes_
    uint32_t clamp_to_max_fetch(
        uint32_t xfer_size_bytes,
        uint32_t num_sub_cmds,
        uint32_t packed_write_max_unicast_sub_cmds,
        bool no_stride,
        uint32_t l1_alignment) {
        auto& metal_ctx = MetalContext::instance(extract_context_id(device_));
        return Common::PackedWriteUtils::clamp_to_max_fetch(
            metal_ctx,
            max_fetch_bytes_,
            xfer_size_bytes,
            num_sub_cmds,
            packed_write_max_unicast_sub_cmds,
            no_stride,
            l1_alignment);
    };

protected:
    void init_params(const PackedWriteParams& p) {
        transfer_size_bytes_ = p.transfer_size_bytes;
        if (Common::is_quasar_sim()) {
            transfer_size_bytes_ = std::min(transfer_size_bytes_, QUASAR_SIMULATION_PACKED_WRITE_MAX_BYTES);
        }
        num_iterations_ = p.num_iterations;
        target_sub_cmds_ = p.target_sub_cmds;
    }

public:
    void SetUp() override {
        BaseDispatchTestFixture::SetUp();
        init_params(GetParam());
    }

    // Picks a random subset of workers, then emits packed-unicast
    // commands with or without stride,
    // clamping sizes to both max-fetch and dispatch-page limits
    std::vector<HostMemDeviceCommand> generate_packed_write_commands(
        const std::vector<CoreCoord>& worker_cores,
        uint32_t l1_alignment,
        uint32_t packed_write_max_unicast_sub_cmds,
        Common::DeviceData& device_data) {
        // This vector stores commands related information for each iteration
        std::vector<HostMemDeviceCommand> commands_per_iteration;

        uint32_t remaining_bytes = get_transfer_size_bytes();

        const uint32_t num_sub_cmds = static_cast<uint32_t>(worker_cores.size());
        const uint32_t sub_cmds_bytes =
            tt::align(num_sub_cmds * sizeof(CQDispatchWritePackedUnicastSubCmd), l1_alignment);

        // Build subcmds once - reused for all commands
        std::vector<CQDispatchWritePackedUnicastSubCmd> sub_cmds =
            Common::PackedWriteUtils::build_sub_cmds(device_, worker_cores, k_dispatch_downstream_noc);

        // Relevel once before generating commands
        device_data.relevel(tt::CoreType::WORKER);
        constexpr uint32_t payload_unit = sizeof(uint32_t);
        auto& metal_ctx = MetalContext::instance(extract_context_id(device_));

        // Generate random-sized packed write commands until transfer_size_bytes_ is consumed
        // Each command is constrained by:
        // 1. Command entry size <= max_fetch_bytes_ : the whole packet must within prefetcher buffer limits
        // 2. Payload <= dispatch_cb_page_size_bytes : when 'no_stride' mode is used (data replication),
        // the payload + header + sub-commands must fit within the dispatch buffer page size
        while (remaining_bytes > payload_unit) {
            // Generate random transfer size
            uint32_t xfer_size_bytes = payload_generator_->get_random_size(
                dispatch_buffer_page_size_ / payload_unit, payload_unit, remaining_bytes);

            // Random no_stride flag
            bool no_stride = payload_generator_->get_rand_bool();

            // Clamp for dispatch page size (no_stride mode)
            if (no_stride) {
                const uint32_t max_allowed = dispatch_buffer_page_size_ - sizeof(CQDispatchCmd) - sub_cmds_bytes;
                if (xfer_size_bytes > max_allowed) {
                    log_warning(
                        tt::LogTest,
                        "Clamping packed_write cmd w/ no_stride to fit dispatch page, max allowed: {}, "
                        "xfer_size_bytes: {}",
                        max_allowed,
                        xfer_size_bytes);
                }
                xfer_size_bytes = std::min(xfer_size_bytes, max_allowed);
            }
            uint32_t prev_xfer_size_bytes = xfer_size_bytes;

            // Clamp to fit within max_fetch_bytes_
            xfer_size_bytes = clamp_to_max_fetch(
                xfer_size_bytes, num_sub_cmds, packed_write_max_unicast_sub_cmds, no_stride, l1_alignment);

            const CoreCoord& fw = worker_cores[0];
            // Capture address before updating device_data
            uint32_t common_addr = device_data.get_result_data_addr(fw);

            // Generate payload
            std::vector<uint32_t> payload = payload_generator_->generate_payload_with_core(fw, xfer_size_bytes);
            TT_FATAL(
                !payload.empty(),
                "Generated payload size is 0, xfer_size_bytes: {}, prev_xfer_size_bytes: {}",
                xfer_size_bytes,
                prev_xfer_size_bytes);

            // Update expected device_data for all cores
            Common::DeviceDataUpdater::update_packed_write(payload, device_data, worker_cores, l1_alignment);

            HostMemDeviceCommand cmd = Common::CommandBuilder::build_packed_write_command(
                metal_ctx, payload, sub_cmds, common_addr, l1_alignment, packed_write_max_unicast_sub_cmds, no_stride);

            // Add command to batch
            commands_per_iteration.push_back(std::move(cmd));
            remaining_bytes -= xfer_size_bytes;
        }

        log_info(
            tt::LogTest,
            "Generated {} packed write commands totaling {} bytes",
            commands_per_iteration.size(),
            transfer_size_bytes_ - remaining_bytes);

        return commands_per_iteration;
    }

    uint32_t get_transfer_size_bytes() const { return transfer_size_bytes_; }
    uint32_t get_num_iterations() const { return num_iterations_; }
    uint32_t get_target_sub_cmds() const { return target_sub_cmds_; }

    void run_packed_write_test() {
        const uint32_t num_iterations = get_num_iterations();
        const uint32_t total_target_bytes = get_transfer_size_bytes();

        log_info(tt::LogTest, "Target total: {} bytes, Iterations: {}", total_target_bytes, num_iterations);

        const CoreCoord first_worker = worker_start();
        const CoreRange worker_range = this->worker_range(first_worker, true);

        const uint32_t l1_base = device_->allocator_impl()->get_base_allocator_addr(HalMemType::L1);
        const uint32_t dram_base = device_->allocator_impl()->get_base_allocator_addr(HalMemType::DRAM);

        // L1-only packed writes; skip DRAM prepopulation.
        Common::DeviceData device_data(
            device_, worker_range, l1_base, dram_base, nullptr, false, /*dram_data_size_words=*/0, cfg_);

        const uint32_t l1_alignment = tt::tt_metal::MetalContext::instance().hal().get_alignment(HalMemType::L1);
        const uint32_t packed_write_max_unicast_sub_cmds =
            device_->compute_with_storage_grid_size().x * device_->compute_with_storage_grid_size().y;

        std::vector<CoreCoord> worker_cores;
        for (uint32_t y = worker_range.start_coord.y; y <= worker_range.end_coord.y; ++y) {
            for (uint32_t x = worker_range.start_coord.x; x <= worker_range.end_coord.x; ++x) {
                if (send_to_all_ || payload_generator_->get_rand_bool()) {
                    worker_cores.push_back({x, y});
                }
            }
        }

        if (worker_cores.empty()) {
            worker_cores.push_back(worker_start());
        }

        ASSERT_LE(worker_cores.size(), packed_write_max_unicast_sub_cmds);

        // PHASE 1: Generate random-sized packed write commands metadata
        auto commands_per_iteration =
            generate_packed_write_commands(worker_cores, l1_alignment, packed_write_max_unicast_sub_cmds, device_data);

        // PHASE 2, 3, 4: Execute and Validate
        execute_generated_commands(commands_per_iteration, device_data, worker_range.size(), num_iterations);
    }
};

class DispatchPackedWriteLargeTestFixture : public DispatchPackedWriteTestFixture {
    static constexpr uint32_t max_pages_per_transaction = 4;

    struct TransactionBatch {
        std::vector<uint32_t> sizes;
        uint32_t total_payload_bytes;
    };

    // Helper function to generate random-sized transactions
    // until remaining_bytes is exhausted or max_transactions is reached
    // Packed large is used when sub-commands exceed the limits of packed write
    // Packed large supports large payloads by splitting them into multiple transactions
    // with a single command
    TransactionBatch generate_packed_large_transactions(
        uint32_t& remaining_bytes, uint32_t max_transactions, uint32_t l1_alignment) {
        std::vector<uint32_t> transaction_sizes;
        transaction_sizes.reserve(max_transactions);

        // Track payload size for this command
        uint32_t cumulative_payload_bytes = 0;

        auto& metal_ctx = MetalContext::instance(extract_context_id(device_));
        for (int i = 0; i < max_transactions && remaining_bytes > 0; i++) {
            // Generate a random transfer size
            // We're first converting the max payload allowed by the packed large format into alignment units
            // get_random_size will clamp the size to remaining_bytes
            uint32_t max_allowed = dispatch_buffer_page_size_ * max_pages_per_transaction / l1_alignment;
            if (get_target_sub_cmds() != 0) {
                max_allowed = std::min(
                    max_allowed, std::max(1U, max_fetch_bytes_ / (2U * get_target_sub_cmds() * bytes_per_16B_unit)));
            }
            uint32_t xfer_size_bytes =
                payload_generator_->get_random_size(max_allowed, bytes_per_16B_unit, remaining_bytes);

            // Verify adding this transaction won't exceed max_fetch_bytes_
            // Use a projected command size to see if we would exceed the max_fetch_bytes_
            // We speculatively calculate the command size to ensure we don't overflow
            DeviceCommandCalculator cmd_calc(metal_ctx);
            cmd_calc.add_dispatch_write_packed_large(
                transaction_sizes.size() + 1, cumulative_payload_bytes + xfer_size_bytes);
            const uint32_t projected_cmd_size = cmd_calc.write_offset_bytes();

            if (projected_cmd_size > max_fetch_bytes_) {
                log_info(
                    tt::LogTest,
                    "Command would exceed max_fetch_bytes ({} > {}), finalizing with {} transactions",
                    projected_cmd_size,
                    max_fetch_bytes_,
                    transaction_sizes.size());
                break;  // This transaction would make command too large
            }

            transaction_sizes.push_back(xfer_size_bytes);
            cumulative_payload_bytes += xfer_size_bytes;
            remaining_bytes -= xfer_size_bytes;
        }

        return TransactionBatch{transaction_sizes, cumulative_payload_bytes};
    }

    void build_sub_cmd(
        std::vector<CQDispatchWritePackedLargeSubCmd>& sub_cmds,
        uint32_t xfer_size_bytes,
        uint32_t addr,
        const CoreCoord& /*worker_coord*/,
        const CoreCoord& virtual_start,
        const CoreCoord& virtual_end,
        uint32_t num_mcast_dests) {
        // Build sub-command
        CQDispatchWritePackedLargeSubCmd sub_cmd{};
        sub_cmd.noc_xy_addr =
            device_->get_noc_multicast_encoding(k_dispatch_downstream_noc, CoreRange(virtual_start, virtual_end));
        sub_cmd.addr = addr;
        sub_cmd.length_minus1 = static_cast<uint16_t>(xfer_size_bytes) - 1;
        sub_cmd.num_mcast_dests = num_mcast_dests;
        sub_cmd.flags = CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_FLAG_UNLINK;

        sub_cmds.push_back(sub_cmd);
    }

protected:
    // Builds multi-transaction packed-large commands by sampling random transaction
    // sizes until max-fetch would be exceeded, updating Common::DeviceData for every multicast target
    std::vector<HostMemDeviceCommand> generate_packed_large_write_commands(
        const CoreRange& worker_range, uint32_t l1_alignment, Common::DeviceData& device_data) {
        // Generate multiple packed-large commands with random transactions
        std::vector<HostMemDeviceCommand> commands_per_iteration;
        uint32_t remaining_bytes = get_transfer_size_bytes();

        const CoreCoord virtual_start =
            device_->virtual_core_from_logical_core(worker_range.start_coord, CoreType::WORKER);
        const CoreCoord virtual_end = device_->virtual_core_from_logical_core(worker_range.end_coord, CoreType::WORKER);
        const uint32_t num_mcast_dests = (worker_range.end_coord.x - worker_range.start_coord.x + 1) *
                                         (worker_range.end_coord.y - worker_range.start_coord.y + 1);

        // Relevel once at start (all transactions target same fixed range)
        device_data.relevel(worker_range);

        auto& metal_ctx = MetalContext::instance(extract_context_id(device_));
        // This loop generates random-sized packed-large commands until remaining_bytes is exhausted
        while (remaining_bytes > 0) {
            const int max_transactions =
                get_target_sub_cmds() == 0
                    ? payload_generator_->get_rand<int>(1, CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_MAX_SUB_CMDS)
                    : static_cast<int>(get_target_sub_cmds());

            // These are temporary containers for building one multi-transaction command
            std::vector<CQDispatchWritePackedLargeSubCmd> sub_cmds;
            std::vector<std::vector<uint32_t>> payloads;

            TransactionBatch transaction_batch =
                generate_packed_large_transactions(remaining_bytes, max_transactions, l1_alignment);
            // Exit if no transactions could be generated
            if (transaction_batch.sizes.empty()) {
                break;
            }

            // Build sub-commands and payloads for each transaction
            sub_cmds.reserve(transaction_batch.sizes.size());
            payloads.reserve(transaction_batch.sizes.size());

            for (const uint32_t xfer_size_bytes : transaction_batch.sizes) {
                const CoreCoord& fw = worker_range.start_coord;
                uint32_t addr = device_data.get_result_data_addr(fw);

                // Build sub-command
                build_sub_cmd(sub_cmds, xfer_size_bytes, addr, fw, virtual_start, virtual_end, num_mcast_dests);

                // Generate payload
                std::vector<uint32_t> payload = payload_generator_->generate_payload_with_core(fw, xfer_size_bytes);

                // Update expected data model for all cores in range
                DeviceDataUpdater::update_packed_large_write(payload, device_data, worker_range, l1_alignment);

                payloads.push_back(std::move(payload));
            }

            // Create the HostMemDeviceCommand
            HostMemDeviceCommand cmd = CommandBuilder::build_packed_large_write_command(
                metal_ctx, sub_cmds, payloads, transaction_batch.total_payload_bytes, l1_alignment);

            log_info(
                tt::LogTest,
                "Generated packed-large command {} with {} transactions, {} bytes",
                commands_per_iteration.size(),
                sub_cmds.size(),
                transaction_batch.total_payload_bytes);

            commands_per_iteration.push_back(std::move(cmd));
        }

        log_info(tt::LogTest, "Generated {} packed-large commands total", commands_per_iteration.size());

        return commands_per_iteration;
    }

public:
    void run_packed_large_write_test() {
        const uint32_t num_iterations = get_num_iterations();
        const uint32_t total_target_bytes = get_transfer_size_bytes();

        log_info(tt::LogTest, "Max transfer: {} bytes, Iterations: {}", total_target_bytes, num_iterations);

        const CoreCoord first_worker = worker_start();
        const CoreRange worker_range = this->worker_range(first_worker, true);

        const uint32_t l1_base = device_->allocator_impl()->get_base_allocator_addr(HalMemType::L1);
        const uint32_t dram_base = device_->allocator_impl()->get_base_allocator_addr(HalMemType::DRAM);

        // L1-only packed-large writes; skip DRAM prepopulation.
        Common::DeviceData device_data(
            device_, worker_range, l1_base, dram_base, nullptr, false, /*dram_data_size_words=*/0, cfg_);

        const uint32_t l1_alignment = tt::tt_metal::MetalContext::instance().hal().get_alignment(HalMemType::L1);

        // PHASE 1: Generate packed-large write commands metadata
        auto commands_per_iteration = generate_packed_large_write_commands(worker_range, l1_alignment, device_data);

        // PHASE 2, 3, 4: Execute and Validate
        execute_generated_commands(commands_per_iteration, device_data, worker_range.size(), num_iterations);
    }
};

class DispatchPackedWriteLargeUnicastTestFixture : public DispatchPackedWriteTestFixture {
    static constexpr uint32_t max_pages_per_transaction = 4;

    struct TransactionBatch {
        std::vector<uint32_t> sizes;
        uint32_t total_payload_bytes;
    };

    // Helper function to generate random-sized transactions
    TransactionBatch generate_packed_large_unicast_transactions(
        uint32_t& remaining_bytes, uint32_t max_transactions, uint32_t l1_alignment) {
        std::vector<uint32_t> transaction_sizes;
        transaction_sizes.reserve(max_transactions);

        uint32_t cumulative_payload_bytes = 0;

        auto& metal_ctx = MetalContext::instance(extract_context_id(device_));
        for (int i = 0; i < max_transactions && remaining_bytes > 0; i++) {
            uint32_t max_allowed = dispatch_buffer_page_size_ * max_pages_per_transaction / l1_alignment;
            if (get_target_sub_cmds() != 0) {
                max_allowed = std::min(
                    max_allowed, std::max(1U, max_fetch_bytes_ / (2U * get_target_sub_cmds() * bytes_per_16B_unit)));
            }
            uint32_t xfer_size_bytes =
                payload_generator_->get_random_size(max_allowed, bytes_per_16B_unit, remaining_bytes);

            // Verify adding this transaction won't exceed max_fetch_bytes_
            DeviceCommandCalculator cmd_calc(metal_ctx);
            cmd_calc.add_dispatch_write_packed_large_unicast(
                transaction_sizes.size() + 1, cumulative_payload_bytes + xfer_size_bytes);
            const uint32_t projected_cmd_size = cmd_calc.write_offset_bytes();

            if (projected_cmd_size > max_fetch_bytes_) {
                log_info(
                    tt::LogTest,
                    "Command would exceed max_fetch_bytes ({} > {}), finalizing with {} transactions",
                    projected_cmd_size,
                    max_fetch_bytes_,
                    transaction_sizes.size());
                break;
            }

            transaction_sizes.push_back(xfer_size_bytes);
            cumulative_payload_bytes += xfer_size_bytes;
            remaining_bytes -= xfer_size_bytes;
        }

        return TransactionBatch{transaction_sizes, cumulative_payload_bytes};
    }

    void build_sub_cmd(
        std::vector<CQDispatchWritePackedLargeUnicastSubCmd>& sub_cmds,
        uint32_t xfer_size_bytes,
        uint32_t addr,
        const CoreCoord& worker_coord,
        bool is_discard) {
        CQDispatchWritePackedLargeUnicastSubCmd sub_cmd{};

        if (is_discard) {
            // Use sentinel value to discard data
            sub_cmd.noc_xy_addr = 0;  // Unused for discard
            sub_cmd.addr_16B = CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_UNICAST_ADDR_DISCARD;
        } else {
            // Normal unicast write
            const CoreCoord virtual_coord = device_->virtual_core_from_logical_core(worker_coord, CoreType::WORKER);
            sub_cmd.noc_xy_addr = device_->get_noc_unicast_encoding(k_dispatch_downstream_noc, virtual_coord);
            sub_cmd.addr_16B = encode_addr_16B(addr);
        }
        sub_cmd.length = xfer_size_bytes;

        sub_cmds.push_back(sub_cmd);
    }

protected:
    // Builds multi-transaction packed-large unicast commands
    std::vector<HostMemDeviceCommand> generate_packed_large_unicast_write_commands(
        const std::vector<CoreCoord>& worker_cores, uint32_t l1_alignment, Common::DeviceData& device_data) {
        std::vector<HostMemDeviceCommand> commands_per_iteration;
        uint32_t remaining_bytes = get_transfer_size_bytes();

        auto& metal_ctx = MetalContext::instance(extract_context_id(device_));
        // This loop generates random-sized packed-large unicast commands until remaining_bytes is exhausted
        while (remaining_bytes > 0) {
            const int max_transactions =
                get_target_sub_cmds() == 0
                    ? payload_generator_->get_rand<int>(1, CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_UNICAST_MAX_SUB_CMDS)
                    : static_cast<int>(get_target_sub_cmds());

            std::vector<CQDispatchWritePackedLargeUnicastSubCmd> sub_cmds;
            std::vector<std::vector<uint32_t>> payloads;

            TransactionBatch transaction_batch =
                generate_packed_large_unicast_transactions(remaining_bytes, max_transactions, l1_alignment);

            if (transaction_batch.sizes.empty()) {
                break;
            }

            sub_cmds.reserve(transaction_batch.sizes.size());
            payloads.reserve(transaction_batch.sizes.size());

            for (const uint32_t xfer_size_bytes : transaction_batch.sizes) {
                // Randomly select a worker core for this transaction
                const CoreCoord& worker_core =
                    worker_cores[payload_generator_->get_rand<size_t>(0, worker_cores.size() - 1)];

                // Randomly decide if this transaction should be discarded (20% chance)
                bool is_discard = payload_generator_->get_rand<int>(0, 4) == 0;

                uint32_t addr = 0;
                if (!is_discard) {
                    addr = device_data.get_result_data_addr(worker_core);
                }

                // Build sub-command
                build_sub_cmd(sub_cmds, xfer_size_bytes, addr, worker_core, is_discard);

                // Generate payload
                std::vector<uint32_t> payload =
                    payload_generator_->generate_payload_with_core(worker_core, xfer_size_bytes);

                // Update expected data model only for non-discarded writes
                if (!is_discard) {
                    DeviceDataUpdater::update_packed_large_unicast_write(
                        payload, device_data, worker_core, l1_alignment);
                }

                payloads.push_back(std::move(payload));
            }

            // Create the HostMemDeviceCommand
            HostMemDeviceCommand cmd = CommandBuilder::build_packed_large_unicast_write_command(
                metal_ctx, sub_cmds, payloads, transaction_batch.total_payload_bytes, l1_alignment);

            log_info(
                tt::LogTest,
                "Generated packed-large unicast command {} with {} transactions, {} bytes",
                commands_per_iteration.size(),
                sub_cmds.size(),
                transaction_batch.total_payload_bytes);

            commands_per_iteration.push_back(std::move(cmd));
        }

        log_info(tt::LogTest, "Generated {} packed-large unicast commands total", commands_per_iteration.size());

        return commands_per_iteration;
    }

public:
    void run_packed_large_unicast_write_test() {
        const uint32_t num_iterations = get_num_iterations();
        const uint32_t total_target_bytes = get_transfer_size_bytes();

        log_info(tt::LogTest, "Max transfer: {} bytes, Iterations: {}", total_target_bytes, num_iterations);

        const CoreCoord first_worker = worker_start();
        const CoreRange worker_range = this->worker_range(first_worker, true);

        const uint32_t l1_base = device_->allocator_impl()->get_base_allocator_addr(HalMemType::L1);
        const uint32_t dram_base = device_->allocator_impl()->get_base_allocator_addr(HalMemType::DRAM);

        // L1-only packed-large unicast writes; skip DRAM prepopulation.
        Common::DeviceData device_data(
            device_, worker_range, l1_base, dram_base, nullptr, false, /*dram_data_size_words=*/0, cfg_);

        const uint32_t l1_alignment = tt::tt_metal::MetalContext::instance().hal().get_alignment(HalMemType::L1);

        std::vector<CoreCoord> worker_cores;
        for (uint32_t y = worker_range.start_coord.y; y <= worker_range.end_coord.y; ++y) {
            for (uint32_t x = worker_range.start_coord.x; x <= worker_range.end_coord.x; ++x) {
                worker_cores.push_back({x, y});
            }
        }

        // PHASE 1: Generate packed-large unicast write commands metadata
        auto commands_per_iteration =
            generate_packed_large_unicast_write_commands(worker_cores, l1_alignment, device_data);

        // PHASE 2, 3, 4: Execute and Validate
        execute_generated_commands(commands_per_iteration, device_data, worker_range.size(), num_iterations);
    }
};

// Shared SD infrastructure: device lifecycle, execute_generated_commands override, SetUp.
// FDFixture must expose: device_, cfg_, payload_generator_, dispatch_buffer_page_size_,
// send_to_all_, max_fetch_bytes_, init_params(GetParam()), and gtest's GetParam().
template <typename FDFixture>
class SDDispatchTestBase : public FDFixture {
public:
    void SetUp() override {
        if (tt_metal::MetalContext::instance().rtoptions().get_fast_dispatch()) {
            GTEST_SKIP() << "Requires TT_METAL_SLOW_DISPATCH_MODE";
        }
        this->mesh_device_ = tt_metal::distributed::MeshDevice::create_unit_mesh(0);
        this->device_ = this->mesh_device_->impl().get_devices()[0];
        if (detail::sd_cq_kernel_tests_should_skip(*this->mesh_device_)) {
            GTEST_SKIP() << "Quasar SD cq-kernel tests require dispatch-engine cores in the soc descriptor";
        }
        Common::DispatchPayloadGenerator::Config pgcfg;
        pgcfg.use_coherent_data = this->cfg_.use_coherent_data;
        pgcfg.perf_test = this->cfg_.perf_test;
        pgcfg.min_xfer_size_bytes = this->cfg_.min_xfer_size_bytes;
        pgcfg.max_xfer_size_bytes = this->cfg_.max_xfer_size_bytes;
        std::random_device rd;
        pgcfg.seed = rd();
        this->payload_generator_ = std::make_unique<Common::DispatchPayloadGenerator>(pgcfg);
        log_info(tt::LogTest, "Random seed set to {}", pgcfg.seed);
        this->dispatch_buffer_page_size_ = this->cfg_.dispatch_buffer_page_size;
        this->send_to_all_ = this->cfg_.send_to_all;
        this->max_fetch_bytes_ = tt_metal::MetalContext::instance().dispatch_mem_map().max_prefetch_command_size();
        this->init_params(this->GetParam());
    }

    void TearDown() override {
        this->device_ = nullptr;
        this->mesh_device_.reset();
    }

    // Executes pre-built dispatch commands via the spoof_prefetch kernel in SD mode.
    // Serializes commands to a flat L1 buffer, launches spoof_prefetch + cq_dispatch,
    // then validates results against device_data.
    //
    // Layout contract: HostMemDeviceCommand prepends a CQPrefetchCmd relay-inline header and appends
    // pcie padding. FD's prefetcher strips both, so in SD, we must do the same too. We rely on
    // relay_inline.length holding the exact dispatch payload size (set by DeviceCommand, before pcie padding).
    //
    // num_cores_to_log / wait_for_* are accepted to match the FD virtual signature but unused -
    // LaunchProgram is synchronous.
    void execute_generated_commands(
        const std::vector<HostMemDeviceCommand>& commands_per_iteration,
        Common::DeviceData& device_data,
        size_t /*num_cores_to_log*/,
        uint32_t num_iterations,
        bool /*wait_for_completion*/ = true,
        bool /*wait_for_host_writes*/ = false) override {
        const uint32_t page_size = Common::SD_DISPATCH_BUFFER_PAGE_SIZE;
        constexpr size_t prefetch_hdr = sizeof(CQPrefetchCmd);

        // cq_dispatch.cpp page aligns cmd_ptr after every command, so each command starts on its own page
        auto append_dispatch_payload = [&](std::vector<uint8_t>& v, const HostMemDeviceCommand& cmd) {
            const size_t content = reinterpret_cast<const CQPrefetchCmd*>(cmd.data())->relay_inline.length;
            const auto* p = reinterpret_cast<const uint8_t*>(cmd.data()) + prefetch_hdr;
            v.insert(v.end(), p, p + content);
            if (uint32_t r = v.size() % page_size) {
                v.resize(v.size() + (page_size - r), 0);
            }
        };

        std::vector<uint8_t> raw;
        raw.reserve(static_cast<size_t>(num_iterations) * commands_per_iteration.size() * page_size);
        for (uint32_t i = 0; i < num_iterations; ++i) {
            for (const auto& cmd : commands_per_iteration) {
                append_dispatch_payload(raw, cmd);
            }
        }

        // Append terminate command as its own page
        {
            auto& metal_ctx = MetalContext::instance(extract_context_id(this->device_));
            DeviceCommandCalculator calc(metal_ctx);
            calc.add_dispatch_terminate();
            HostMemDeviceCommand term_cmd(metal_ctx, calc.write_offset_bytes());
            term_cmd.add_dispatch_terminate();
            append_dispatch_payload(raw, term_cmd);
        }

        const auto& memmap = Common::sd_dispatch_mem_map();
        const tt::CoreType cq_core_type = detail::resolve_sd_cq_kernel_core_type(*this->mesh_device_);
        // CQ0: this is a slow-dispatch (SD) test with no real command queue.
        const uint32_t l1_buf_base = memmap.dispatch_buffer_base(/*cq_id=*/0);
        const uint32_t dispatch_buffer_pages = memmap.dispatch_buffer_pages();
        const uint32_t dispatch_buffer_size = dispatch_buffer_pages * page_size;

        const uint32_t cmd_cb_pages = raw.size() / page_size;
        log_info(
            tt::LogTest,
            "SD: cmd_cb_pages={} dispatch_buffer_pages={} raw_bytes={}",
            cmd_cb_pages,
            dispatch_buffer_pages,
            raw.size());

        const uint32_t cmd_cb_bytes = cmd_cb_pages * page_size;

        const CoreCoord spoof_logical = detail::sd_cq_prefetch_core(*this->mesh_device_);
        const CoreCoord disp_logical = detail::sd_cq_dispatch_core(*this->mesh_device_);
        const CoreCoord phys_spoof = detail::sd_cq_virtual_core(*this->mesh_device_, spoof_logical);
        const CoreCoord phys_disp = detail::sd_cq_virtual_core(*this->mesh_device_, disp_logical);
        const bool fd_kernels_on_same_core = (phys_spoof == phys_disp);

        // When both FD kernels share a core, each kernel writes into its own L1 region, so the dispatcher
        // CB must be stacked after the spoof prefetcher CB to avoid overlap. On separate cores both CBs
        // start at l1_buf_base independently.
        const uint32_t dispatch_cb_base = fd_kernels_on_same_core ? (l1_buf_base + cmd_cb_bytes) : l1_buf_base;

        const uint32_t dispatch_l1_size =
            (cq_core_type == tt::CoreType::DISPATCH)
                ? tt_metal::MetalContext::instance().hal().get_dev_size(
                      tt_metal::HalProgrammableCoreType::DISPATCH, tt_metal::HalL1MemAddrType::BASE)
                : tt_metal::MetalContext::instance()
                      .get_cluster()
                      .get_soc_desc(this->device_->id())
                      .get_worker_l1_size();
        if (fd_kernels_on_same_core) {
            TT_FATAL(
                l1_buf_base + cmd_cb_bytes + dispatch_buffer_size <= dispatch_l1_size,
                "SD cmd CB + dispatch CB too large for L1");
        } else {
            TT_FATAL(raw.size() + l1_buf_base <= dispatch_l1_size, "SD command buffer too large for L1");
            TT_FATAL(dispatch_buffer_size + l1_buf_base <= dispatch_l1_size, "SD dispatch buffer too large for L1");
        }

        tt_metal::MetalContext::instance().get_cluster().write_core(
            raw.data(), raw.size(), tt_cxy_pair(this->device_->id(), phys_spoof), l1_buf_base);

        tt_metal::Program program = tt_metal::CreateProgram(*this->mesh_device_);

        const uint32_t spoof_prefetch_sem_id =
            tt_metal::CreateSemaphore(program, {spoof_logical}, dispatch_buffer_pages, cq_core_type);
        const uint32_t dispatch_core_sem_id = tt_metal::CreateSemaphore(program, {disp_logical}, 0, cq_core_type);
        const uint32_t prefetch_sync_sem = tt_metal::CreateSemaphore(program, {spoof_logical}, 0, cq_core_type);

        const std::vector<uint32_t> spoof_args = {
            dispatch_cb_base,                                               // 0: dispatch_cb_base
            tt::tt_metal::DispatchSettings::DISPATCH_BUFFER_LOG_PAGE_SIZE,  // 1
            dispatch_buffer_pages,                                          // 2
            dispatch_core_sem_id,                                           // 3: downstream sem (produced-count)
            l1_buf_base,                                                    // 4: cmd_cb_base (pre-loaded by host)
            cmd_cb_pages,                                                   // 5
            Common::SD_PREFETCHER_PAGE_BATCH_SIZE,                          // 6
            spoof_prefetch_sem_id,                                          // 7: my sem (credit pool)
        };
        const std::map<std::string, std::string> prefetch_defines = {
            {"DISPATCH_NOC_X", std::to_string(phys_disp.x)},
            {"DISPATCH_NOC_Y", std::to_string(phys_disp.y)},
        };

        const tt_metal::KernelHandle sp = Common::create_sd_cq_kernel(
            program,
            *this->mesh_device_,
            "tests/tt_metal/tt_metal/perf_microbenchmark/dispatch/kernels/spoof_prefetch.cpp",
            spoof_logical,
            detail::prefetch_dm_processor(),
            prefetch_defines,
            spoof_args);
        tt_metal::SetRuntimeArgs(program, sp, spoof_logical, {1u});

        auto dispatch_defines = Common::make_sd_dispatch_defines(
            this->device_,
            dispatch_buffer_pages,
            dispatch_core_sem_id,
            spoof_prefetch_sem_id,
            prefetch_sync_sem,
            phys_spoof,
            phys_disp,
            memmap,
            dispatch_cb_base);

        const tt_metal::KernelHandle dispatch_kernel = Common::create_sd_cq_kernel(
            program,
            *this->mesh_device_,
            "tt_metal/impl/dispatch/kernels/cq_dispatch.cpp",
            disp_logical,
            detail::dispatch_dm_processor(),
            dispatch_defines);
        tt_metal::SetRuntimeArgs(program, dispatch_kernel, disp_logical, {0u, 0u, 0u});

        device_data.overflow_check(this->device_);
        tt_metal::LaunchProgram(*this->mesh_device_, std::move(program));
        const bool pass = device_data.validate(this->device_);
        EXPECT_TRUE(pass) << "SD Dispatcher test failed validation";
    }
};

// SD test fixtures: validate the dispatcher kernel in isolation via spoof_prefetch.cpp.
// Each one only adds SD execution; command generation is inherited unchanged from the FD fixture.
class DispatchLinearWriteSDTestFixture : public SDDispatchTestBase<DispatchLinearWriteTestFixture> {};
class DispatchPagedWriteSDTestFixture : public SDDispatchTestBase<DispatchPagedWriteTestFixture> {};
class DispatchPackedWriteSDTestFixture : public SDDispatchTestBase<DispatchPackedWriteTestFixture> {};
class DispatchPackedWriteLargeSDTestFixture : public SDDispatchTestBase<DispatchPackedWriteLargeTestFixture> {};
class DispatchPackedWriteLargeUnicastSDTestFixture
    : public SDDispatchTestBase<DispatchPackedWriteLargeUnicastTestFixture> {};

// Quasar FD fixtures. QuasarSimulatorVariant<> sets quasar_simulator_variant_=true so the gate in
// BaseTestFixture::SetUp skips the default FD fixture on Quasar and these on WH/BH.
class DispatchLinearWriteQuasarSimulatorTestFixture
    : public Common::QuasarSimulatorVariant<DispatchLinearWriteTestFixture> {};
class DispatchPagedWriteQuasarSimulatorTestFixture
    : public Common::QuasarSimulatorVariant<DispatchPagedWriteTestFixture> {};
class DispatchPackedWriteQuasarSimulatorTestFixture
    : public Common::QuasarSimulatorVariant<DispatchPackedWriteTestFixture> {};
class DispatchPackedWriteLargeQuasarSimulatorTestFixture
    : public Common::QuasarSimulatorVariant<DispatchPackedWriteLargeTestFixture> {};
class DispatchPackedWriteLargeUnicastQuasarSimulatorTestFixture
    : public Common::QuasarSimulatorVariant<DispatchPackedWriteLargeUnicastTestFixture> {};

class DispatchPagedWriteQuasarSimulatorStressTestFixture
    : public Common::QuasarSimulatorVariant<DispatchPagedWriteTestFixture> {
protected:
    uint32_t paged_write_page_size_bytes(uint32_t requested_page_size) override { return requested_page_size; }

    void prepend_paged_boundary_crossing(std::vector<HostMemDeviceCommand>& commands, uint32_t base_addr) override {
        const bool is_dram = get_is_dram();
        const auto& mem_map = MetalContext::instance().dispatch_mem_map();
        const uint32_t dispatch_cb_pages = mem_map.dispatch_buffer_pages();
        constexpr uint32_t dispatch_cb_page_size = 1u << DispatchSettings::DISPATCH_BUFFER_LOG_PAGE_SIZE;
        const uint32_t dispatch_cb_size = dispatch_cb_pages * dispatch_cb_page_size;
        const uint32_t dispatch_cb_prefix_bytes = (dispatch_cb_pages - 1) * dispatch_cb_page_size;

        // Fill every dispatch CB page except the last with small paged writes. They target page zero, which the real
        // stress stream overwrites before validation.
        constexpr uint32_t filler_page_size = 16;
        const std::vector<uint32_t> filler_payload(filler_page_size / sizeof(uint32_t), 0xA5A5A5A5);
        auto& metal_ctx = MetalContext::instance(extract_context_id(device_));
        for (uint32_t page = 1; page < dispatch_cb_pages; ++page) {
            HostMemDeviceCommand prefix_cmd = Common::CommandBuilder::build_paged_write_command<inline_data_>(
                metal_ctx,
                filler_payload,
                base_addr,
                filler_page_size,
                /*pages_in_chunk=*/1,
                /*start_page_cmd=*/0,
                is_dram);
            const auto* prefetch_cmd = reinterpret_cast<const CQPrefetchCmd*>(prefix_cmd.data());
            TT_FATAL(
                tt::align(prefetch_cmd->relay_inline.length, dispatch_cb_page_size) == dispatch_cb_page_size,
                "Dispatch CB filler must consume one page (relay payload {} B, page {} B)",
                prefetch_cmd->relay_inline.length,
                dispatch_cb_page_size);
            commands.push_back(std::move(prefix_cmd));
        }

        // A paged write larger than a dispatch CB page: with the prefix above it starts in the final page and must
        // use the end-of-ring remainder.
        const uint32_t crossing_page_size = dispatch_cb_page_size;
        const std::vector<uint32_t> crossing_payload(crossing_page_size / sizeof(uint32_t), 0x5A5A5A5A);
        HostMemDeviceCommand crossing_cmd = Common::CommandBuilder::build_paged_write_command<inline_data_>(
            metal_ctx,
            crossing_payload,
            base_addr,
            crossing_page_size,
            /*pages_in_chunk=*/1,
            /*start_page_cmd=*/0,
            is_dram);
        const auto* crossing_prefetch_cmd = reinterpret_cast<const CQPrefetchCmd*>(crossing_cmd.data());
        const uint32_t crossing_dispatch_payload_bytes = crossing_prefetch_cmd->relay_inline.length;
        TT_FATAL(
            dispatch_cb_prefix_bytes + crossing_dispatch_payload_bytes > dispatch_cb_size,
            "Dispatch CB crossing command does not cross the buffer end ({} + {} <= {})",
            dispatch_cb_prefix_bytes,
            crossing_dispatch_payload_bytes,
            dispatch_cb_size);
        commands.push_back(std::move(crossing_cmd));
    }
};
class DispatchPackedWriteLargeQuasarSimulatorStressTestFixture
    : public Common::QuasarSimulatorVariant<DispatchPackedWriteLargeTestFixture> {};
class DispatchPackedWriteLargeUnicastQuasarSimulatorStressTestFixture
    : public Common::QuasarSimulatorVariant<DispatchPackedWriteLargeUnicastTestFixture> {};
class DispatchLinearWriteQuasarSimulatorStressTestFixture
    : public Common::QuasarSimulatorVariant<DispatchLinearWriteTestFixture> {
protected:
    uint32_t prepend_linear_boundary_crossing(
        std::vector<HostMemDeviceCommand>& commands,
        const CoreRange& worker_range,
        uint32_t noc_xy,
        uint32_t max_payload_per_cmd_bytes,
        Common::DeviceData& device_data) override {
        const bool is_mcast = get_is_mcast();
        const auto& mem_map = MetalContext::instance().dispatch_mem_map();
        const uint32_t dispatch_cb_pages = mem_map.dispatch_buffer_pages();
        constexpr uint32_t dispatch_cb_page_size = 1u << DispatchSettings::DISPATCH_BUFFER_LOG_PAGE_SIZE;
        const uint32_t dispatch_cb_size = dispatch_cb_pages * dispatch_cb_page_size;
        const uint32_t dispatch_cb_prefix_bytes = (dispatch_cb_pages - 1) * dispatch_cb_page_size;
        const uint32_t addr = device_data.get_result_data_addr(worker_range.start_coord, 0);

        // Fill every page except the last with exact-page commands. The synthetic commands
        // target the normal stream's initial destination but are not added to DeviceData.
        constexpr uint32_t filler_payload_size = 16;
        const std::vector<uint32_t> filler_payload(filler_payload_size / sizeof(uint32_t), 0xA5A5A5A5);
        auto& metal_ctx = MetalContext::instance(extract_context_id(device_));
        for (uint32_t page = 1; page < dispatch_cb_pages; ++page) {
            HostMemDeviceCommand filler_cmd =
                Common::CommandBuilder::build_linear_write_command<flush_prefetch_, inline_data_>(
                    metal_ctx, filler_payload, worker_range, is_mcast, noc_xy, addr, filler_payload_size);
            const auto* prefetch_cmd = reinterpret_cast<const CQPrefetchCmd*>(filler_cmd.data());
            TT_FATAL(
                tt::align(prefetch_cmd->relay_inline.length, dispatch_cb_page_size) == dispatch_cb_page_size,
                "Dispatch CB filler must consume one page (relay payload {} B, page {} B)",
                prefetch_cmd->relay_inline.length,
                dispatch_cb_page_size);
            commands.push_back(std::move(filler_cmd));
        }

        const uint32_t crossing_payload_size = std::min(get_transfer_size_bytes(), max_payload_per_cmd_bytes);
        std::vector<uint32_t> crossing_payload = payload_generator_->generate_payload(crossing_payload_size);
        HostMemDeviceCommand crossing_cmd =
            Common::CommandBuilder::build_linear_write_command<flush_prefetch_, inline_data_>(
                metal_ctx, crossing_payload, worker_range, is_mcast, noc_xy, addr, crossing_payload_size);
        const auto* crossing_prefetch_cmd = reinterpret_cast<const CQPrefetchCmd*>(crossing_cmd.data());
        TT_FATAL(
            dispatch_cb_prefix_bytes + crossing_prefetch_cmd->relay_inline.length > dispatch_cb_size,
            "Dispatch CB crossing command does not cross the buffer end ({} + {} <= {})",
            dispatch_cb_prefix_bytes,
            crossing_prefetch_cmd->relay_inline.length,
            dispatch_cb_size);
        Common::DeviceDataUpdater::update_linear_write(crossing_payload, device_data, worker_range, is_mcast);
        commands.push_back(std::move(crossing_cmd));

        return crossing_payload_size;
    }
};

// Linear Write Unicast/Multicast
TEST_P(DispatchLinearWriteTestFixture, LinearWrite) {
    log_info(tt::LogTest, "DispatchLinearWriteTestFixture - LinearWrite (Fast Dispatch) - Test Start");
    run_linear_write_test();
}

// Paged Write CMD to DRAM/L1
TEST_P(DispatchPagedWriteTestFixture, PagedWrite) {
    log_info(tt::LogTest, "DispatchPagedWriteTestFixture - PagedWrite (Fast Dispatch) - Test Start");
    run_paged_write_test();
}

// Packed Write Unicast
// TODO: Add multicast support
TEST_P(DispatchPackedWriteTestFixture, WritePackedUnicast) {
    log_info(tt::LogTest, "DispatchPackedWriteTestFixture - WritePackedUnicast (Fast Dispatch) - Test Start");
    run_packed_write_test();
}

// Large Packed Write - Multiple Commands with Random Transactions
TEST_P(DispatchPackedWriteLargeTestFixture, WriteLargePackedMulticast) {
    log_info(
        tt::LogTest, "DispatchPackedWriteLargeTestFixture - WriteLargePackedMulticast (Fast Dispatch) - Test Start");
    run_packed_large_write_test();
}

// Large Packed Write Unicast - Multiple Commands with Random Transactions
TEST_P(DispatchPackedWriteLargeUnicastTestFixture, WriteLargePackedUnicast) {
    log_info(
        tt::LogTest,
        "DispatchPackedWriteLargeUnicastTestFixture - WriteLargePackedUnicast (Fast Dispatch) - Test Start");
    run_packed_large_unicast_write_test();
}

// Linear Write Unicast/Multicast (SD)
TEST_P(DispatchLinearWriteSDTestFixture, LinearWrite) {
    log_info(tt::LogTest, "DispatchLinearWriteSDTestFixture - LinearWrite (Slow Dispatch) - Test Start");
    run_linear_write_test();
}

// Paged Write CMD to DRAM/L1 (SD)
TEST_P(DispatchPagedWriteSDTestFixture, PagedWrite) {
    log_info(tt::LogTest, "DispatchPagedWriteSDTestFixture - PagedWrite (Slow Dispatch) - Test Start");
    run_paged_write_test();
}

// Packed Write Unicast (SD)
// TODO: Add multicast support
TEST_P(DispatchPackedWriteSDTestFixture, WritePackedUnicast) {
    log_info(tt::LogTest, "DispatchPackedWriteSDTestFixture - WritePackedUnicast (Slow Dispatch) - Test Start");
    run_packed_write_test();
}

// Large Packed Write - Multiple Commands with Random Transactions (SD)
TEST_P(DispatchPackedWriteLargeSDTestFixture, WriteLargePackedMulticast) {
    log_info(
        tt::LogTest, "DispatchPackedWriteLargeSDTestFixture - WriteLargePackedMulticast (Slow Dispatch) - Test Start");
    run_packed_large_write_test();
}

// Large Packed Write Unicast - Multiple Commands with Random Transactions (SD)
TEST_P(DispatchPackedWriteLargeUnicastSDTestFixture, WriteLargePackedUnicast) {
    log_info(
        tt::LogTest,
        "DispatchPackedWriteLargeUnicastSDTestFixture - WriteLargePackedUnicast (Slow Dispatch) - Test Start");
    run_packed_large_unicast_write_test();
}

// Quasar simulator FD tests — The default FD fixtures skip on Quasar simulator and these skip on WH/BH.
TEST_P(DispatchLinearWriteQuasarSimulatorTestFixture, LinearWrite) {
    log_info(
        tt::LogTest, "DispatchLinearWriteQuasarSimulatorTestFixture - LinearWrite (Quasar simulator FD) - Test Start");
    run_linear_write_test();
}

TEST_P(DispatchPagedWriteQuasarSimulatorTestFixture, PagedWrite) {
    log_info(
        tt::LogTest, "DispatchPagedWriteQuasarSimulatorTestFixture - PagedWrite (Quasar simulator FD) - Test Start");
    run_paged_write_test();
}

TEST_P(DispatchPackedWriteQuasarSimulatorTestFixture, WritePackedUnicast) {
    log_info(
        tt::LogTest,
        "DispatchPackedWriteQuasarSimulatorTestFixture - WritePackedUnicast (Quasar simulator FD) - Test Start");
    run_packed_write_test();
}

TEST_P(DispatchPackedWriteLargeQuasarSimulatorTestFixture, WriteLargePackedMulticast) {
    log_info(
        tt::LogTest,
        "DispatchPackedWriteLargeQuasarSimulatorTestFixture - WriteLargePackedMulticast (Quasar simulator FD) - Test "
        "Start");
    run_packed_large_write_test();
}

TEST_P(DispatchPackedWriteLargeUnicastQuasarSimulatorTestFixture, WriteLargePackedUnicast) {
    log_info(
        tt::LogTest,
        "DispatchPackedWriteLargeUnicastQuasarSimulatorTestFixture - WriteLargePackedUnicast (Quasar simulator FD) - "
        "Test Start");
    run_packed_large_unicast_write_test();
}

TEST_P(DispatchPagedWriteQuasarSimulatorStressTestFixture, PagedWrite) {
    log_info(
        tt::LogTest,
        "DispatchPagedWriteQuasarSimulatorStressTestFixture - PagedWrite (Quasar simulator FD) - Test Start");
    run_paged_write_test();
}

TEST_P(DispatchLinearWriteQuasarSimulatorStressTestFixture, LinearWrite) {
    log_info(
        tt::LogTest,
        "DispatchLinearWriteQuasarSimulatorStressTestFixture - LinearWrite (Quasar simulator FD) - Test Start");
    run_linear_write_test();
}

TEST_P(DispatchPackedWriteLargeQuasarSimulatorStressTestFixture, WriteLargePackedMulticast) {
    log_info(
        tt::LogTest,
        "DispatchPackedWriteLargeQuasarSimulatorStressTestFixture - WriteLargePackedMulticast (Quasar simulator FD) - "
        "Test Start");
    run_packed_large_write_test();
}

TEST_P(DispatchPackedWriteLargeUnicastQuasarSimulatorStressTestFixture, WriteLargePackedUnicast) {
    log_info(
        tt::LogTest,
        "DispatchPackedWriteLargeUnicastQuasarSimulatorStressTestFixture - WriteLargePackedUnicast (Quasar simulator "
        "FD) - Test Start");
    run_packed_large_unicast_write_test();
}

INSTANTIATE_TEST_SUITE_P(
    DispatcherTests,
    DispatchLinearWriteTestFixture,
    ::testing::Values(
        // Testcase: 49152 bytes (Unicast)
        LinearWriteParams{49152, DEFAULT_ITERATIONS_LINEAR_WRITE, false},
        // Testcase: 196608 bytes (Unicast)
        LinearWriteParams{196608, DEFAULT_ITERATIONS_LINEAR_WRITE, false},
        // Testcase: 49152 bytes (Multicast)
        LinearWriteParams{49152, DEFAULT_ITERATIONS_LINEAR_WRITE, true},
        // Testcase: 196608 bytes (Multicast)
        LinearWriteParams{196608, DEFAULT_ITERATIONS_LINEAR_WRITE, true}),
    [](const testing::TestParamInfo<LinearWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter_" + (info.param.is_mcast ? "mcast" : "unicast");
    });

INSTANTIATE_TEST_SUITE_P(
    DispatcherTests,
    DispatchPagedWriteTestFixture,
    ::testing::Values(
        // Testcase: 512 pages x 16 bytes (DRAM)
        PagedWriteParams{16, 512, DEFAULT_ITERATIONS_PAGED_WRITE, true},
        // Testcase: 512 pages x 16 bytes (L1)
        PagedWriteParams{16, 512, DEFAULT_ITERATIONS_PAGED_WRITE, false},
        // Testcase: 128 pages x 2048 bytes (DRAM)
        PagedWriteParams{2048, 128, DEFAULT_ITERATIONS_PAGED_WRITE, true},
        // Testcase: 128 pages x 2048 bytes (L1)
        PagedWriteParams{2048, 128, DEFAULT_ITERATIONS_PAGED_WRITE, false},
        // Testcase: 10 pages x 4128 bytes (not 4K-aligned) (DRAM). Exact: a smaller drawn size would be 4K-aligned or
        // no longer straddle a dispatch buffer page, either of which drops the property being covered.
        PagedWriteParams{4128, 10, DEFAULT_ITERATIONS_PAGED_WRITE, true, PageSizeMode::Exact},
        // Testcase: 13 pages x 16 bytes (arbitrary non-even numbers) (DRAM)
        PagedWriteParams{16, 13, DEFAULT_ITERATIONS_PAGED_WRITE, true},
        // Testcase: 13 pages x 16 bytes (arbitrary non-even numbers) (L1)
        PagedWriteParams{16, 13, DEFAULT_ITERATIONS_PAGED_WRITE, false},
        // Testcase: 100 pages x 8192 bytes (high BW) (DRAM)
        PagedWriteParams{8192, 100, DEFAULT_ITERATIONS_PAGED_WRITE, true},
        // Testcase: 40 pages x 4112 bytes (DRAM). A page occupies a whole allocation-aligned slot in its bank, so the
        // in-bank stride between rows of pages is the page size rounded up to that alignment. 4112 is not a multiple
        // of either DRAM alignment -- 32 B on Wormhole, 64 B on Blackhole -- so the stride differs from the page size
        // on both, and being larger than a 4 KB dispatch buffer page it also splits across the data the dispatcher has
        // available, which reaches the row advance on the split-page path as well as the whole-page one. 40 pages
        // wraps the bank cycle at least three times on either arch. Exact, since every one of those properties is a
        // property of 4112 specifically.
        PagedWriteParams{4112, 40, DEFAULT_ITERATIONS_PAGED_WRITE, true, PageSizeMode::Exact},
        // Testcase: 40 pages x 4112 bytes (L1). The control for the case above: L1 is 16 B aligned, so the same page
        // size strides by itself and only the DRAM case can tell the two strides apart. Exact for the same reason, and
        // so the two cases are guaranteed to run the same page size.
        PagedWriteParams{4112, 40, DEFAULT_ITERATIONS_PAGED_WRITE, false, PageSizeMode::Exact}),
    [](const testing::TestParamInfo<PagedWriteParams>& info) {
        std::stringstream ss;
        ss << "page_size" << info.param.page_size << "_np" << info.param.num_pages << "_iter"
           << info.param.num_iterations << "_" << (info.param.is_dram ? "DRAM" : "L1");
        return ss.str();
    });

INSTANTIATE_TEST_SUITE_P(
    DispatcherTests,
    DispatchPackedWriteTestFixture,
    ::testing::Values(
        // Testcase: 786432 bytes (Unicast)
        PackedWriteParams{786432, DEFAULT_ITERATIONS_PACKED_WRITE},
        // Testcase: 819200 bytes (Unicast)
        PackedWriteParams{819200, DEFAULT_ITERATIONS_PACKED_WRITE}),
    [](const testing::TestParamInfo<PackedWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter";
    });

INSTANTIATE_TEST_SUITE_P(
    DispatcherTests,
    DispatchPackedWriteLargeTestFixture,
    ::testing::Values(
        // Testcase: 40960 bytes
        PackedWriteParams{40960, DEFAULT_ITERATIONS_PACKED_WRITE_LARGE},
        // Testcase: 409600 bytes
        PackedWriteParams{409600, DEFAULT_ITERATIONS_PACKED_WRITE_LARGE}),
    [](const testing::TestParamInfo<PackedWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter";
    });

INSTANTIATE_TEST_SUITE_P(
    DispatcherTests,
    DispatchPackedWriteLargeUnicastTestFixture,
    ::testing::Values(
        // Testcase: 40960 bytes
        PackedWriteParams{40960, DEFAULT_ITERATIONS_PACKED_WRITE_LARGE},
        // Testcase: 409600 bytes
        PackedWriteParams{409600, DEFAULT_ITERATIONS_PACKED_WRITE_LARGE}),
    [](const testing::TestParamInfo<PackedWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter";
    });

INSTANTIATE_TEST_SUITE_P(
    QuasarSimulatorDispatcherTests,
    DispatchLinearWriteQuasarSimulatorTestFixture,
    ::testing::Values(
        // Testcase: 49152 bytes (Unicast)
        LinearWriteParams{49152, DEFAULT_ITERATIONS_LINEAR_WRITE, false},
        // Testcase: 196608 bytes (Unicast)
        LinearWriteParams{196608, DEFAULT_ITERATIONS_LINEAR_WRITE, false},
        // Testcase: 49152 bytes (Multicast)
        LinearWriteParams{49152, DEFAULT_ITERATIONS_LINEAR_WRITE, true},
        // Testcase: 196608 bytes (Multicast)
        LinearWriteParams{196608, DEFAULT_ITERATIONS_LINEAR_WRITE, true}),
    [](const testing::TestParamInfo<LinearWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter_" + (info.param.is_mcast ? "mcast" : "unicast");
    });

INSTANTIATE_TEST_SUITE_P(
    QuasarSimulatorDispatcherTests,
    DispatchPagedWriteQuasarSimulatorTestFixture,
    ::testing::Values(
        // Testcase: 512 pages x 16 bytes (DRAM)
        PagedWriteParams{16, 512, DEFAULT_ITERATIONS_PAGED_WRITE, true},
        // Testcase: 512 pages x 16 bytes (L1)
        PagedWriteParams{16, 512, DEFAULT_ITERATIONS_PAGED_WRITE, false},
        // Testcase: 128 pages x 2048 bytes (DRAM)
        PagedWriteParams{2048, 128, DEFAULT_ITERATIONS_PAGED_WRITE, true},
        // Testcase: 128 pages x 2048 bytes (L1)
        PagedWriteParams{2048, 128, DEFAULT_ITERATIONS_PAGED_WRITE, false},
        // Testcase: 10 pages x 4128 bytes (not 4K-aligned) (DRAM)
        PagedWriteParams{4128, 10, DEFAULT_ITERATIONS_PAGED_WRITE, true, PageSizeMode::Exact},
        // Testcase: 13 pages x 16 bytes (arbitrary non-even numbers) (DRAM)
        PagedWriteParams{16, 13, DEFAULT_ITERATIONS_PAGED_WRITE, true},
        // Testcase: 13 pages x 16 bytes (arbitrary non-even numbers) (L1)
        PagedWriteParams{16, 13, DEFAULT_ITERATIONS_PAGED_WRITE, false},
        // Testcase: 45 pages x 8192 bytes (high BW) (DRAM)
        PagedWriteParams{8192, 45, DEFAULT_ITERATIONS_PAGED_WRITE, true}),
    [](const testing::TestParamInfo<PagedWriteParams>& info) {
        std::stringstream ss;
        ss << "page_size" << info.param.page_size << "_np" << info.param.num_pages << "_iter"
           << info.param.num_iterations << "_" << (info.param.is_dram ? "DRAM" : "L1");
        return ss.str();
    });

INSTANTIATE_TEST_SUITE_P(
    QuasarSimulatorDispatcherTests,
    DispatchPackedWriteQuasarSimulatorTestFixture,
    ::testing::Values(
        // Testcase: 40960 bytes (Unicast)
        PackedWriteParams{40960, DEFAULT_ITERATIONS_PACKED_WRITE},
        // Testcase: 98304 bytes (= QUASAR_SIMULATION_PACKED_WRITE_MAX_BYTES = 96 KB) (Unicast)
        PackedWriteParams{QUASAR_SIMULATION_PACKED_WRITE_MAX_BYTES, DEFAULT_ITERATIONS_PACKED_WRITE}),
    [](const testing::TestParamInfo<PackedWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter";
    });

INSTANTIATE_TEST_SUITE_P(
    QuasarSimulatorDispatcherTests,
    DispatchPackedWriteLargeQuasarSimulatorTestFixture,
    ::testing::Values(
        // Testcase: 40960 bytes (fits within 96 KB budget)
        PackedWriteParams{40960, DEFAULT_ITERATIONS_PACKED_WRITE_LARGE},
        // Testcase: 98304 bytes (= QUASAR_SIMULATION_PACKED_WRITE_MAX_BYTES = 96 KB)
        PackedWriteParams{QUASAR_SIMULATION_PACKED_WRITE_MAX_BYTES, DEFAULT_ITERATIONS_PACKED_WRITE_LARGE}),
    [](const testing::TestParamInfo<PackedWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter";
    });

INSTANTIATE_TEST_SUITE_P(
    QuasarSimulatorDispatcherTests,
    DispatchPackedWriteLargeUnicastQuasarSimulatorTestFixture,
    ::testing::Values(
        // Testcase: 40960 bytes (fits within 96 KB budget)
        PackedWriteParams{40960, DEFAULT_ITERATIONS_PACKED_WRITE_LARGE},
        // Testcase: 98304 bytes (= QUASAR_SIMULATION_PACKED_WRITE_MAX_BYTES = 96 KB)
        PackedWriteParams{QUASAR_SIMULATION_PACKED_WRITE_MAX_BYTES, DEFAULT_ITERATIONS_PACKED_WRITE_LARGE}),
    [](const testing::TestParamInfo<PackedWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter";
    });

INSTANTIATE_TEST_SUITE_P(
    QuasarSimulatorDispatcherStressTests,
    DispatchPagedWriteQuasarSimulatorStressTestFixture,
    ::testing::Values(
        PagedWriteParams{1024, 256, 1, true},
        PagedWriteParams{1024, 256, 1, false},
        PagedWriteParams{16384, 36, 3, true},
        PagedWriteParams{16384, 36, 3, false}),
    [](const testing::TestParamInfo<PagedWriteParams>& info) {
        std::stringstream ss;
        ss << "page_size" << info.param.page_size << "_np" << info.param.num_pages << "_iter"
           << info.param.num_iterations << "_" << (info.param.is_dram ? "DRAM" : "L1");
        return ss.str();
    });

INSTANTIATE_TEST_SUITE_P(
    QuasarSimulatorDispatcherStressTests,
    DispatchLinearWriteQuasarSimulatorStressTestFixture,
    ::testing::Values(
        LinearWriteParams{614400, 3, /*is_mcast=*/false}, LinearWriteParams{1228800, 5, /*is_mcast=*/false}),
    [](const testing::TestParamInfo<LinearWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter_" + (info.param.is_mcast ? "mcast" : "unicast");
    });

INSTANTIATE_TEST_SUITE_P(
    QuasarSimulatorDispatcherStressTests,
    DispatchPackedWriteLargeQuasarSimulatorStressTestFixture,
    ::testing::Values(PackedWriteParams{
        QUASAR_SIMULATION_PACKED_WRITE_MAX_BYTES, 3, CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_MAX_SUB_CMDS}),
    [](const testing::TestParamInfo<PackedWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter_" + std::to_string(info.param.target_sub_cmds) + "subcmds";
    });

INSTANTIATE_TEST_SUITE_P(
    QuasarSimulatorDispatcherStressTests,
    DispatchPackedWriteLargeUnicastQuasarSimulatorStressTestFixture,
    ::testing::Values(PackedWriteParams{
        QUASAR_SIMULATION_PACKED_WRITE_MAX_BYTES, 3, CQ_DISPATCH_CMD_PACKED_WRITE_LARGE_UNICAST_MAX_SUB_CMDS}),
    [](const testing::TestParamInfo<PackedWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter_" + std::to_string(info.param.target_sub_cmds) + "subcmds";
    });

INSTANTIATE_TEST_SUITE_P(
    SlowDispatch,
    DispatchLinearWriteSDTestFixture,
    ::testing::Values(
        // Testcase: 49152 bytes (Unicast)
        LinearWriteParams{49152, DEFAULT_ITERATIONS_LINEAR_WRITE, false},
        // Testcase: 196608 bytes (Unicast)
        LinearWriteParams{196608, DEFAULT_ITERATIONS_LINEAR_WRITE, false},
        // Testcase: 49152 bytes (Multicast)
        LinearWriteParams{49152, DEFAULT_ITERATIONS_LINEAR_WRITE, true},
        // Testcase: 196608 bytes (Multicast)
        LinearWriteParams{196608, DEFAULT_ITERATIONS_LINEAR_WRITE, true}),
    [](const testing::TestParamInfo<LinearWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter_" + (info.param.is_mcast ? "mcast" : "unicast");
    });

INSTANTIATE_TEST_SUITE_P(
    SlowDispatch,
    DispatchPagedWriteSDTestFixture,
    // L1 paged writes (is_dram=false) are excluded from SD mode: process_write_paged<false> requires
    // L1 bank coordinate setup via CRTA that the SD spoof-prefetch fixture does not provide.
    ::testing::Values(
        PagedWriteParams{16, 512, DEFAULT_ITERATIONS_PAGED_WRITE, true},
        PagedWriteParams{2048, 128, DEFAULT_ITERATIONS_PAGED_WRITE, true},
        PagedWriteParams{4128, 10, DEFAULT_ITERATIONS_PAGED_WRITE, true, PageSizeMode::Exact},
        PagedWriteParams{16, 13, DEFAULT_ITERATIONS_PAGED_WRITE, true},
        PagedWriteParams{8192, 100, DEFAULT_ITERATIONS_PAGED_WRITE, true},
        // Page size that is not a multiple of either DRAM alignment, so the in-bank row stride differs from it; see
        // the FD instantiation above.
        PagedWriteParams{4112, 40, DEFAULT_ITERATIONS_PAGED_WRITE, true, PageSizeMode::Exact}),
    [](const testing::TestParamInfo<PagedWriteParams>& info) {
        return std::to_string(info.param.page_size) + "B_" + std::to_string(info.param.num_pages) + "pages_" +
               std::to_string(info.param.num_iterations) + "iter_" + (info.param.is_dram ? "dram" : "l1");
    });

INSTANTIATE_TEST_SUITE_P(
    SlowDispatch,
    DispatchPackedWriteSDTestFixture,
    // SD sizes < FD: spoof prefetcher serves commands from worker L1, not a host huge page.
    ::testing::Values(
        PackedWriteParams{131072, DEFAULT_ITERATIONS_PACKED_WRITE},
        PackedWriteParams{262144, DEFAULT_ITERATIONS_PACKED_WRITE}),
    [](const testing::TestParamInfo<PackedWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter";
    });

INSTANTIATE_TEST_SUITE_P(
    SlowDispatch,
    DispatchPackedWriteLargeSDTestFixture,
    // SD sizes < FD: bounded by spoof L1 (see DispatchPackedWriteSDTestFixture).
    ::testing::Values(
        PackedWriteParams{40960, DEFAULT_ITERATIONS_PACKED_WRITE_LARGE},
        PackedWriteParams{409600, DEFAULT_ITERATIONS_PACKED_WRITE_LARGE}),
    [](const testing::TestParamInfo<PackedWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter";
    });

INSTANTIATE_TEST_SUITE_P(
    SlowDispatch,
    DispatchPackedWriteLargeUnicastSDTestFixture,
    // SD sizes < FD: bounded by spoof L1 (see DispatchPackedWriteSDTestFixture).
    ::testing::Values(
        PackedWriteParams{40960, DEFAULT_ITERATIONS_PACKED_WRITE_LARGE},
        PackedWriteParams{409600, DEFAULT_ITERATIONS_PACKED_WRITE_LARGE}),
    [](const testing::TestParamInfo<PackedWriteParams>& info) {
        return std::to_string(info.param.transfer_size_bytes) + "B_" + std::to_string(info.param.num_iterations) +
               "iter";
    });

}  // namespace tt::tt_metal::tt_dispatch_tests::dispatcher_tests
