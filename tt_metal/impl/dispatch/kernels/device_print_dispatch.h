// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include "api/dataflow/dataflow_api.h"
#include "api/debug/device_print.h"
#include "cq_common.hpp"
#include "internal/quiesce_common.h"
#include "internal/risc_attribs.h"
#include "noc_parameters.h"
#include "risc_common.h"

namespace device_print_dispatch {

#if defined(ARCH_WORMHOLE)
constexpr uint32_t DEFAULT_MAX_NOC_LOCATIONS = 8 * 10    // Tensix cores
                                               + 8 * 2;  // ETH cores
// Noc reads/writes must be 16-byte aligned.
constexpr uint32_t NOC_L1_TO_L1_ALIGNMENT = L1_ALIGNMENT;      // 16
constexpr uint32_t NOC_L1_TO_DRAM_ALIGNMENT = DRAM_ALIGNMENT;  // 32
#elif defined(ARCH_BLACKHOLE)
constexpr uint32_t DEFAULT_MAX_NOC_LOCATIONS = 14 * 10    // Tensix cores
                                               + 14 * 1   // ETH cores
                                               + 2 * 12;  // DRAM cores
// Noc reads/writes must be 16-byte aligned. Locations flagged use_dram_alignment use NOC_L1_TO_DRAM_ALIGNMENT instead.
constexpr uint32_t NOC_L1_TO_L1_ALIGNMENT = L1_ALIGNMENT;      // 16
constexpr uint32_t NOC_L1_TO_DRAM_ALIGNMENT = DRAM_ALIGNMENT;  // 64
#elif defined(ARCH_QUASAR)
constexpr uint32_t DEFAULT_MAX_NOC_LOCATIONS =
    10 * 10;  // TODO: This should be updated to reflect the actual number of Tensix cores in Quasar
// Noc reads/writes must be 16-byte aligned.
constexpr uint32_t NOC_L1_TO_L1_ALIGNMENT = L1_ALIGNMENT;      // 16
constexpr uint32_t NOC_L1_TO_DRAM_ALIGNMENT = DRAM_ALIGNMENT;  // 64
#else
constexpr uint32_t DEFAULT_MAX_NOC_LOCATIONS = 0;
constexpr uint32_t NOC_L1_TO_L1_ALIGNMENT = 0;
constexpr uint32_t NOC_L1_TO_DRAM_ALIGNMENT = 0;
static_assert(false, "Unsupported architecture");
#endif

// Default no-op guard. DevicePrintDispatch is generic and makes no assumptions about the
// caller's NOC cmd_buf state; callers that need to snapshot/restore cmd_buf state around
// the dispatcher's NOC traffic pass their own RAII type as the NocCmdBufGuard template
// argument.
struct EmptyNocCmdBufGuard {};

// Default guard with initialization of cmd_buf state.
template <typename DerivedGuard>
struct NocCmdBufGuardWithInit : DerivedGuard {
    NocCmdBufGuardWithInit() {
        noc_read_init_state<NCRISC_RD_CMD_BUF>(NOC_INDEX);
        noc_write_init_state<NCRISC_WR_CMD_BUF>(NOC_INDEX, NOC_UNICAST_WRITE_VC);
    }
};

}  // namespace device_print_dispatch

template <
    bool EnableNocLocationCache = true,
    uint32_t MaxNocLocations = device_print_dispatch::DEFAULT_MAX_NOC_LOCATIONS,
    uint32_t NocL1ToL1Alignment = device_print_dispatch::NOC_L1_TO_L1_ALIGNMENT,
    uint32_t NocL1ToDramAlignment = device_print_dispatch::NOC_L1_TO_DRAM_ALIGNMENT,
    typename NocCmdBufGuard = device_print_dispatch::EmptyNocCmdBufGuard>
class DevicePrintDispatch {
    static constexpr uint32_t rw_pointers_entry_size =
        std::max(NocL1ToL1Alignment, static_cast<uint32_t>(sizeof(uint32_t) * 2));
    static constexpr uint32_t dram_aligned_rw_pointers_entry_size =
        std::max(NocL1ToDramAlignment, static_cast<uint32_t>(sizeof(uint32_t) * 2));
    static_assert((NocL1ToL1Alignment & (NocL1ToL1Alignment - 1)) == 0, "NocL1ToL1Alignment must be power of 2");
    static_assert((NocL1ToDramAlignment & (NocL1ToDramAlignment - 1)) == 0, "NocL1ToDramAlignment must be power of 2");
    using DramRWHeader = device_print_dispatch::DramRWHeader;
    static_assert(sizeof(DramRWHeader) <= NocL1ToDramAlignment, "DRAM rw cell must fit in one DRAM alignment unit");
    using NocCmdBufGuardWithInit = device_print_dispatch::NocCmdBufGuardWithInit<NocCmdBufGuard>;

public:
    void init(
        uintptr_t noc_locations_ptr,
        uint32_t noc_locations_count,
        uintptr_t l1_cache_buffer_address,
        uint32_t l1_cache_buffer_size,
        uint16_t dram_x,
        uint16_t dram_y,
        uint64_t dram_rw_pointers,
        uint64_t dram_buffer_start,
        uint32_t dram_buffer_size,
        uint64_t cycles_for_stall_detection,
        uint64_t cycles_for_full_dispatch) {
        noc_locations = local_l1_ptr<device_print_dispatch::NocLocationInputInfo>(noc_locations_ptr);
        this->noc_locations_count = noc_locations_count;
        this->l1_cache_buffer_address = l1_cache_buffer_address;
        this->l1_cache_buffer_end = l1_cache_buffer_address + l1_cache_buffer_size;
        this->cycles_for_stall_detection = cycles_for_stall_detection;
        this->cycles_for_full_dispatch = cycles_for_full_dispatch;
        num_noc_locations_to_process = 0;
        dram_noc_xy = NOC_XY_ENCODING(DYNAMIC_NOC_X(NOC_INDEX, dram_x), DYNAMIC_NOC_Y(NOC_INDEX, dram_y));
        dram_rw_pointers_addr = dram_rw_pointers;
        dram_buffer_start_addr = dram_buffer_start;
        this->dram_buffer_size = dram_buffer_size;
        dram_read_pointer = 0;
        dram_write_pointer = 0;
        enabled = true;

        // The host lists locations that need DRAM alignment first; find where they end.
        dram_aligned_locations_end = 0;
        for (uint32_t i = 0; i < noc_locations_count; i++) {
            if (noc_locations[i].use_dram_alignment) {
                dram_aligned_locations_end = i + 1;
            }
        }

        // Align the start of rw pointers buffer. DRAM-aligned entries come before the others.
        l1_dram_aligned_rw_pointers_start = dram_align(l1_cache_buffer_address);
        l1_rw_pointers_buffer_start =
            l1_dram_aligned_rw_pointers_start + dram_aligned_rw_pointers_entry_size * dram_aligned_locations_end;
        l1_dram_rw_pointers = dram_align(
            l1_rw_pointers_buffer_start + rw_pointers_entry_size * (noc_locations_count - dram_aligned_locations_end));
        l1_device_print_buffer_start = dram_align(l1_dram_rw_pointers + sizeof(DramRWHeader));

        // Check if buffer is large enough to hold necessary data and turn off feature in DRAM if needed.
        uintptr_t min_buffer_end = l1_device_print_buffer_start;
        for (uint32_t i = 0; i < noc_locations_count; i++) {
            uint32_t buffer_size = noc_locations[i].buf_size + std::max(NocL1ToDramAlignment, NocL1ToL1Alignment);

            min_buffer_end = std::max<uintptr_t>(min_buffer_end, l1_device_print_buffer_start + buffer_size);
        }

        NocCmdBufGuardWithInit guard;

        if (min_buffer_end > l1_cache_buffer_address + l1_cache_buffer_size) {
            // Buffer is not large enough to hold data for all NOC locations read/write pointers and the biggest
            // device_print buffer. Disable dispatching to DRAM and fallback to host only reading buffers.
            enabled = false;

            // Write disabled magic plus the provided and minimum L1 cache sizes, which the host reports in an
            // actionable warning. They are staged at the start of the cache, because the layout above may extend
            // past its end; the location table they overwrite there is not needed once the aggregator is disabled.
            uintptr_t l1_diagnostics = dram_align(l1_cache_buffer_address);
            volatile tt_l1_ptr DramRWHeader* header = local_l1_ptr<DramRWHeader>(l1_diagnostics);
            header->wpos = DEBUG_PRINT_SERVER_DISABLED_MAGIC;
            header->rpos = 0;
            header->provided_size = l1_cache_buffer_size;
            header->required_size = static_cast<uint32_t>(min_buffer_end - l1_cache_buffer_address);
            noc_wwrite_with_state<DM_DEDICATED_NOC, NCRISC_WR_CMD_BUF, CQ_NOC_SNDL>(
                NOC_INDEX, noc_local(l1_diagnostics), dram_noc_xy, dram_rw_pointers_addr, sizeof(DramRWHeader));
            noc_async_write_barrier();
        } else {
            // Clear STARTING_MAGIC the host wrote at attach time so it can distinguish
            // "kernel hasn't booted yet" (STARTING_MAGIC) from "kernel is alive but has
            // produced no payload yet" (write_pointer == 0).
            volatile tt_l1_ptr DramRWHeader* header = dram_rw_header();
            header->wpos = 0;
            header->rpos = 0;
            header->pass_count = 0;
            header->finished_flag = 0;
            noc_wwrite_with_state<DM_DEDICATED_NOC, NCRISC_WR_CMD_BUF, CQ_NOC_SNDL>(
                NOC_INDEX, noc_local(l1_dram_rw_pointers), dram_noc_xy, dram_rw_pointers_addr, sizeof(DramRWHeader));
            noc_async_write_barrier();
        }

        // Initialize cache for noc addresses if enabled
        if constexpr (EnableNocLocationCache) {
            for (uint32_t i = 0; i < noc_locations_count; i++) {
                cache_x[i] = noc_locations[i].x;
                cache_y[i] = noc_locations[i].y;
                cache_noc_xy_encodings[i] = NOC_XY_ENCODING(
                    DYNAMIC_NOC_X(NOC_INDEX, noc_locations[i].x), DYNAMIC_NOC_Y(NOC_INDEX, noc_locations[i].y));
                cache_rw_ptr_addrs[i] = noc_locations[i].rw_ptr_addr;
                cache_buffer_offsets[i] = noc_locations[i].buf_offset;
                cache_buffer_sizes[i] = noc_locations[i].buf_size;
            }
        }
    }

    void notify_kernel_start() { next_stall_detection_timestamp = get_timestamp() + cycles_for_stall_detection; }

    void shutdown() {
        if (!enabled) {
            return;
        }

        NocCmdBufGuardWithInit guard;

        // Execute last full dispatch to drain any remaining buffers in DRAM before shutdown.
        read_rw_pointers();
        find_noc_locations_to_process<false>();
        process_noc_locations();

        // Mark the DRAM rw-pointer cell as "finished" so the host knows
        // it can stop polling DRAM and fall back to per-L1 polling.
        dram_rw_header()->finished_flag = 1;
        write_dram_rw_field(offsetof(DramRWHeader, finished_flag));
    }

    void execute(bool force_stall = false) {
        if (!enabled) {
            return;
        }

        // Execute stall detection if needed
        if (force_stall || (get_timestamp() >= next_stall_detection_timestamp)) {
            NocCmdBufGuardWithInit guard;

            read_rw_pointers();
            find_noc_locations_to_process<true>();
            process_noc_locations();

            // Update timestamp for next stall detection
            next_stall_detection_timestamp = get_timestamp() + cycles_for_stall_detection;
        }

        // Execute full dispatch if needed
        uint64_t current_timestamp = get_timestamp();
        if (enabled && current_timestamp >= next_full_dispatch_timestamp) {
            NocCmdBufGuardWithInit guard;

            // Check if we should execute fetch read/write pointers or we can reuse what stall detection read recently.
            if (current_timestamp - last_rw_pointers_read_timestamp >= cycles_for_full_dispatch / 2) {
                read_rw_pointers();
            }

            find_noc_locations_to_process<false>();

            // Everything up until now was only in local L1. Before we do any processing,
            // that might involve DRAM, check for host reset. On host side, we will wait
            // for at least one full dispatch window after writing the reset magic before
            // we rely on it, so we are guaranteed to see it here if the host reset happened.
            check_for_host_reset();

            process_noc_locations();

            // Count finished full passes so the host can wait on device progress instead of wall time.
            dram_rw_header()->pass_count = dram_rw_header()->pass_count + 1;
            write_dram_rw_field(offsetof(DramRWHeader, pass_count));

            // Update timestamp for next full dispatch
            next_full_dispatch_timestamp = get_timestamp() + cycles_for_full_dispatch;
        }
    }

private:
    uint32_t location_alignment(uint32_t location_index) const {
        return location_index < dram_aligned_locations_end ? NocL1ToDramAlignment : NocL1ToL1Alignment;
    }

    uintptr_t l1_rw_pointers_address(uint32_t location_index, uint64_t remote_rw_ptr_address) const {
        uintptr_t entry =
            location_index < dram_aligned_locations_end
                ? l1_dram_aligned_rw_pointers_start + location_index * dram_aligned_rw_pointers_entry_size
                : l1_rw_pointers_buffer_start + (location_index - dram_aligned_locations_end) * rw_pointers_entry_size;
        return entry + ((uint32_t)remote_rw_ptr_address & (location_alignment(location_index) - 1));
    }

    void read_rw_pointers() {
        for (uint32_t i = 0; i < noc_locations_count; i++) {
            uint32_t noc_xy;
            uint64_t rw_ptr_addr;
            if constexpr (EnableNocLocationCache) {
                noc_xy = cache_noc_xy_encodings[i];
                rw_ptr_addr = cache_rw_ptr_addrs[i];
            } else {
                noc_xy = NOC_XY_ENCODING(
                    DYNAMIC_NOC_X(NOC_INDEX, noc_locations[i].x), DYNAMIC_NOC_Y(NOC_INDEX, noc_locations[i].y));
                rw_ptr_addr = noc_locations[i].rw_ptr_addr;
            }

            // Issue NOC read to read the read/write pointers into L1 buffer.
            noc_read_with_state<DM_DEDICATED_NOC, NCRISC_RD_CMD_BUF, CQ_NOC_SNDL>(
                NOC_INDEX, noc_xy, rw_ptr_addr, noc_local(l1_rw_pointers_address(i, rw_ptr_addr)), 8);
        }
        noc_async_read_barrier();
        last_rw_pointers_read_timestamp = get_timestamp();
    }

    template <bool stall_detection>
    void find_noc_locations_to_process() {
        uint32_t num_noc_locations_to_process = 0;

        for (uint32_t i = 0; i < noc_locations_count; i++) {
            uint64_t remote_l1_address;
            if constexpr (EnableNocLocationCache) {
                remote_l1_address = cache_rw_ptr_addrs[i];
            } else {
                remote_l1_address = noc_locations[i].rw_ptr_addr;
            }
            volatile tt_l1_ptr uint32_t* rw_pointers =
                local_l1_ptr<uint32_t>(l1_rw_pointers_address(i, remote_l1_address));
            uint32_t write_position = rw_pointers[0];
            [[maybe_unused]] uint32_t read_position = rw_pointers[1];

            // Ignore cores that have their write pointer in starting magic or disabled magic, as those cores are not
            // active in printing.
            if (write_position == DEBUG_PRINT_SERVER_STARTING_MAGIC ||
                write_position == DEBUG_PRINT_SERVER_DISABLED_MAGIC) {
                continue;
            }

            if constexpr (stall_detection) {
                // Check if write pointer has stall flag active
                if ((write_position & DEVICE_PRINT_WRITE_STALL_FLAG) == 0) {
                    continue;
                }
            } else {
                // Ignore if write pointer is equal to read pointer, as there are no new messages in the buffer.
                if (write_position == read_position) {
                    continue;
                }
                // Skip cores whose cached state reflects an in-flight stall handshake.
                if ((write_position & DEVICE_PRINT_WRITE_STALL_FLAG) != 0 ||
                    read_position == DEVICE_PRINT_RESET_BUFFER_MAGIC) {
                    continue;
                }
            }
            noc_locations_to_process[num_noc_locations_to_process++] = i;
        }
        this->num_noc_locations_to_process = num_noc_locations_to_process;
    }

    void check_for_host_reset() {
        volatile tt_l1_ptr DramRWHeader* header = dram_rw_header();
        noc_read_with_state<DM_DEDICATED_NOC, NCRISC_RD_CMD_BUF, CQ_NOC_SNDL>(
            NOC_INDEX, dram_noc_xy, dram_rw_pointers_addr, noc_local(l1_dram_rw_pointers), sizeof(uint32_t));
        noc_async_read_barrier();
        if (header->wpos == DEBUG_PRINT_SERVER_STARTING_MAGIC) {
            dram_read_pointer = 0;
            dram_write_pointer = 0;
            header->wpos = 0;
            // The host zeroed the pass count with the magic; restart from it.
            header->pass_count = 0;
            noc_wwrite_with_state<DM_DEDICATED_NOC, NCRISC_WR_CMD_BUF, CQ_NOC_SNDL>(
                NOC_INDEX, noc_local(l1_dram_rw_pointers), dram_noc_xy, dram_rw_pointers_addr, sizeof(uint32_t));
            noc_async_write_barrier();
        }
    }

    void process_noc_locations() {
        uintptr_t current_l1_buffer_address = l1_device_print_buffer_start;
        uint32_t next_index_to_dispatch = 0;

        for (uint32_t i = 0; i < num_noc_locations_to_process; i++) {
            uint32_t location_index = noc_locations_to_process[i];
            auto* noc_location = &noc_locations[location_index];
            uint32_t remote_noc_xy;
            uint64_t remote_rw_ptr_address;
            if constexpr (EnableNocLocationCache) {
                remote_noc_xy = cache_noc_xy_encodings[location_index];
                remote_rw_ptr_address = cache_rw_ptr_addrs[location_index];
            } else {
                remote_noc_xy = NOC_XY_ENCODING(
                    DYNAMIC_NOC_X(NOC_INDEX, noc_location->x), DYNAMIC_NOC_Y(NOC_INDEX, noc_location->y));
                remote_rw_ptr_address = noc_location->rw_ptr_addr;
            }
            volatile tt_l1_ptr uint32_t* rw_pointers =
                local_l1_ptr<uint32_t>(l1_rw_pointers_address(location_index, remote_rw_ptr_address));
            uint32_t write_position = rw_pointers[0];
            uint32_t read_position = rw_pointers[1];
            // The kernel sets STALL_FLAG bit on wpos right before entering one of the
            // three wait_for_space busy loops. Each of those loops explicitly checks for
            // rpos == DEVICE_PRINT_RESET_BUFFER_MAGIC and atomically resets the buffer.
            // So when the flag is present we can safely send RESET_MAGIC. When the flag
            // is absent the kernel may be actively writing — racing it with RESET_MAGIC
            // would clobber in-flight writes — so we send rpos = wpos instead and let
            // the kernel catch up next iteration.
            bool kernel_in_wait_loop = (write_position & DEVICE_PRINT_WRITE_STALL_FLAG) != 0;
            write_position = write_position & ~DEVICE_PRINT_WRITE_STALL_FLAG;

            uint64_t remote_buffer_address;
            uint32_t remote_buffer_size;

            if constexpr (EnableNocLocationCache) {
                remote_buffer_address = cache_buffer_offsets[location_index] + remote_rw_ptr_address;
                remote_buffer_size = cache_buffer_sizes[location_index];
            } else {
                remote_buffer_address = noc_location->buf_offset + remote_rw_ptr_address;
                remote_buffer_size = noc_location->buf_size;
            }

            if (write_position > read_position) {
                remote_buffer_size = write_position - read_position;
                remote_buffer_address = remote_buffer_address + read_position;
            }

            // Find the location's alignment for copying buffer here.
            uint32_t alignment = location_alignment(location_index);
            uint32_t buffer_l1_alignment = remote_buffer_address & (alignment - 1);

            // If there isn't enough space for DRAM stream message header, we need to slide the buffer in L1 to make
            // space and align it properly.
            if (buffer_l1_alignment < sizeof(device_print_dispatch::DramStreamMessageHeader)) {
                buffer_l1_alignment += alignment;
            }

            // Check if there is enough space in the buffer
            uintptr_t local_buffer_end =
                dram_align(current_l1_buffer_address + buffer_l1_alignment + remote_buffer_size);

            if (local_buffer_end > l1_cache_buffer_end) {
                // Wait for all NOC read transfers to finish.
                noc_async_read_barrier();

                // Push data to DRAM before processing next buffers.
                push_data_to_dram(static_cast<uint32_t>(current_l1_buffer_address - l1_device_print_buffer_start));

                // Issue writes to NOC locations to update read pointers.
                update_read_pointers(next_index_to_dispatch, i);

                // Update next index to dispatch.
                next_index_to_dispatch = i;

                // After processing reset the current buffer address to the start of device_print buffers in L1.
                current_l1_buffer_address = l1_device_print_buffer_start;
            }

            // Start NOC read to copy device_print buffer from remote L1 to local L1 for processing.
            buffer_read_chunked(
                remote_noc_xy,
                remote_buffer_address,
                current_l1_buffer_address + buffer_l1_alignment,
                remote_buffer_size);

            // Write DRAM stream message header to the buffer start.
            volatile tt_l1_ptr device_print_dispatch::DramStreamMessageHeader* header =
                local_l1_ptr<device_print_dispatch::DramStreamMessageHeader>(current_l1_buffer_address);
            bool buffer_wrapped = write_position < read_position;

            if constexpr (EnableNocLocationCache) {
                header->x = cache_x[location_index];
                header->y = cache_y[location_index];
            } else {
                header->x = noc_location->x;
                header->y = noc_location->y;
            }
            header->align = buffer_l1_alignment / sizeof(uint32_t);
            header->buffer_wrapped = buffer_wrapped;
            header->length = remote_buffer_size;

            // Check if we need second DRAM stream message for read/write pointers.
            if (buffer_wrapped) {
                volatile tt_l1_ptr uint16_t* rw_pointers;
                constexpr uint32_t rw_pointers_size = sizeof(uint16_t) * 2;

                // Check if we should write second message right after header message, or after buffer.
                if (buffer_l1_alignment >= sizeof(device_print_dispatch::DramStreamMessageHeader) + rw_pointers_size) {
                    rw_pointers = local_l1_ptr<uint16_t>(
                        current_l1_buffer_address + sizeof(device_print_dispatch::DramStreamMessageHeader));
                } else {
                    rw_pointers =
                        local_l1_ptr<uint16_t>(current_l1_buffer_address + buffer_l1_alignment + remote_buffer_size);
                    remote_buffer_size += rw_pointers_size;
                }
                rw_pointers[0] = write_position;
                rw_pointers[1] = read_position;
            }

            // Update read position that will be sent to NOC location later. See comment
            // on `kernel_in_wait_loop` above for why MAGIC is safe iff that's true.
            rw_pointers[1] = kernel_in_wait_loop ? DEVICE_PRINT_RESET_BUFFER_MAGIC : write_position;

            // Update current buffer address for next iterations.
            current_l1_buffer_address += dram_align(buffer_l1_alignment + remote_buffer_size);
        }

        if (next_index_to_dispatch < num_noc_locations_to_process) {
            // Wait for all NOC read transfers to finish.
            noc_async_read_barrier();

            // Push data to DRAM before processing next buffers.
            push_data_to_dram(static_cast<uint32_t>(current_l1_buffer_address - l1_device_print_buffer_start));

            // Issue writes to NOC locations to update read pointers.
            update_read_pointers(next_index_to_dispatch, num_noc_locations_to_process);
        }
    }

    // Write `size` bytes from local L1 `src_addr` to DRAM at (`dram_noc_xy`, `dst_addr`), split into
    // <= NOC_MAX_BURST_SIZE packets. A single noc_wwrite_with_state with size > NOC_MAX_BURST_SIZE is
    // fragmented by the NIU into multiple packets (each bumping the hardware NIU_MST_NONPOSTED_WR_REQ_SENT
    // / NIU_MST_WR_ACK_RECEIVED counters) while the software counters are incremented only once. That
    // desync makes noc_async_write_barrier (exact HW==SW) unsatisfiable. Issuing each burst-sized packet
    // explicitly keeps the software counters in step with the NIU. (Device-print DRAM buffers can reach
    // tens of KB, far above the 8 KB burst, so this matters here; the 4-byte rw-pointer writes do not.)
    FORCE_INLINE void dram_write_chunked(uintptr_t src_addr, uint64_t dst_addr, uint32_t size) {
        while (size > NOC_MAX_BURST_SIZE) {
            noc_wwrite_with_state<DM_DEDICATED_NOC, NCRISC_WR_CMD_BUF, CQ_NOC_SNDL>(
                NOC_INDEX, noc_local(src_addr), dram_noc_xy, dst_addr, NOC_MAX_BURST_SIZE);
            src_addr += NOC_MAX_BURST_SIZE;
            dst_addr += NOC_MAX_BURST_SIZE;
            size -= NOC_MAX_BURST_SIZE;
        }
        noc_wwrite_with_state<DM_DEDICATED_NOC, NCRISC_WR_CMD_BUF, CQ_NOC_SNDL>(
            NOC_INDEX, noc_local(src_addr), dram_noc_xy, dst_addr, size);
    }

    // Read `size` bytes from remote L1 (`noc_xy` + `src_addr`) into local L1 `dst_addr`, split into
    // <= NOC_MAX_BURST_SIZE packets — same reasoning as dram_write_chunked, but for the read counters
    // (NIU_MST_RD_RESP_RECEIVED vs noc_reads_num_issued) that noc_async_read_barrier checks.
    FORCE_INLINE void buffer_read_chunked(uint32_t noc_xy, uint64_t src_addr, uintptr_t dst_addr, uint32_t size) {
        while (size > NOC_MAX_BURST_SIZE) {
            noc_read_with_state<DM_DEDICATED_NOC, NCRISC_RD_CMD_BUF, CQ_NOC_SNDL>(
                NOC_INDEX, noc_xy, src_addr, noc_local(dst_addr), NOC_MAX_BURST_SIZE);
            src_addr += NOC_MAX_BURST_SIZE;
            dst_addr += NOC_MAX_BURST_SIZE;
            size -= NOC_MAX_BURST_SIZE;
        }
        noc_read_with_state<DM_DEDICATED_NOC, NCRISC_RD_CMD_BUF, CQ_NOC_SNDL>(
            NOC_INDEX, noc_xy, src_addr, noc_local(dst_addr), size);
    }

    void push_data_to_dram(uint32_t buffer_size) {
        if (quiesce_requested()) {
            return;
        }
        // All buffers and pointers are DRAM aligned. We don't need to think about that.
        // We just need to align local buffer size.
        uintptr_t buffer_address = l1_device_print_buffer_start;

        buffer_size = static_cast<uint32_t>(dram_align(buffer_size));

        // DRAM read/write pointers in our local L1.
        volatile tt_l1_ptr DramRWHeader* header = dram_rw_header();

        if (buffer_size > 0) {
            // The write pointer must never be advanced to equal the read pointer. Both this producer and
            // the host reader treat dram_write_pointer == dram_read_pointer as EMPTY. If a write ever
            // made wp == rp while the ring actually held unread data (a FULL ring), the host would stop
            // draining and we would overwrite it — silent, timing-dependent data loss. We therefore
            // reserve a one-alignment-unit gap and wait until the ring has room for the WHOLE message
            // before writing any of it.
            while (true) {
                if (quiesce_requested()) {
                    return;
                }
                // Free space that keeps wp != rp. When wp == rp the ring is empty (whole ring free).
                uint32_t free;
                if (dram_read_pointer == dram_write_pointer) {
                    free = dram_buffer_size;
                } else if (dram_read_pointer > dram_write_pointer) {
                    free = dram_read_pointer - dram_write_pointer;
                } else {
                    free = dram_buffer_size - (dram_write_pointer - dram_read_pointer);
                }
                free -= static_cast<uint32_t>(dram_align(1));
                if (free >= buffer_size) {
                    break;
                }
                // Not enough room yet — re-read the host's read pointer from DRAM and wait.
                noc_read_with_state<DM_DEDICATED_NOC, NCRISC_RD_CMD_BUF, CQ_NOC_SNDL>(
                    NOC_INDEX,
                    dram_noc_xy,
                    dram_rw_pointers_addr + offsetof(DramRWHeader, rpos),
                    noc_local(l1_dram_rw_pointers + offsetof(DramRWHeader, rpos)),
                    sizeof(uint32_t));
                noc_async_read_barrier();
                dram_read_pointer = header->rpos;
            }

            // Write the message, splitting across the ring-end boundary if needed. The space check
            // above guarantees the resulting dram_write_pointer stays strictly short of the read
            // pointer (>= one gap unit away), so it can never alias the read pointer.
            uint32_t until_end = dram_buffer_size - dram_write_pointer;
            if (buffer_size <= until_end) {
                dram_write_chunked(buffer_address, dram_buffer_start_addr + dram_write_pointer, buffer_size);
                dram_write_pointer += buffer_size;
                if (dram_write_pointer == dram_buffer_size) {
                    dram_write_pointer = 0;
                }
            } else {
                dram_write_chunked(buffer_address, dram_buffer_start_addr + dram_write_pointer, until_end);
                dram_write_chunked(buffer_address + until_end, dram_buffer_start_addr, buffer_size - until_end);
                dram_write_pointer = buffer_size - until_end;
            }
        }

        // Wait until all data is written to DRAM before returning to make sure data is visible to host.
        noc_async_write_barrier();

        // Update write pointer in DRAM.
        header->wpos = dram_write_pointer;
        write_dram_rw_field(offsetof(DramRWHeader, wpos));
    }

    volatile tt_l1_ptr DramRWHeader* dram_rw_header() const { return local_l1_ptr<DramRWHeader>(l1_dram_rw_pointers); }

    // Copy the 32-bit field at `offset` of the local rw-pointer cell to the DRAM rw-pointer cell.
    void write_dram_rw_field(uint32_t offset) {
        noc_wwrite_with_state<DM_DEDICATED_NOC, NCRISC_WR_CMD_BUF, CQ_NOC_SNDL>(
            NOC_INDEX,
            noc_local(l1_dram_rw_pointers + offset),
            dram_noc_xy,
            dram_rw_pointers_addr + offset,
            sizeof(uint32_t));
        noc_async_write_barrier();
    }

    void update_read_pointers(uint32_t start_index, uint32_t end_index) {
        for (uint32_t j = start_index; j < end_index; j++) {
            uint32_t i = noc_locations_to_process[j];
            uint32_t remote_noc_xy;
            uint64_t remote_l1_address;

            if constexpr (EnableNocLocationCache) {
                remote_noc_xy = cache_noc_xy_encodings[i];
                remote_l1_address = cache_rw_ptr_addrs[i];
            } else {
                remote_noc_xy = NOC_XY_ENCODING(
                    DYNAMIC_NOC_X(NOC_INDEX, noc_locations[i].x), DYNAMIC_NOC_Y(NOC_INDEX, noc_locations[i].y));
                remote_l1_address = noc_locations[i].rw_ptr_addr;
            }

            // +sizeof(uint32_t) is to update read pointer which is after write pointer.
            noc_wwrite_with_state<DM_DEDICATED_NOC, NCRISC_WR_CMD_BUF, CQ_NOC_SNDL>(
                NOC_INDEX,
                noc_local(l1_rw_pointers_address(i, remote_l1_address) + sizeof(uint32_t)),
                remote_noc_xy,
                remote_l1_address + sizeof(uint32_t),
                sizeof(uint32_t));
        }

        // Wait for NOC writes to finish.
        noc_async_write_barrier();
    }

    // Local L1 addresses are tracked as uintptr_t so they can be cast to pointers on a 64-bit
    // dispatch RISC, but the NOC APIs take a local L1 address as uint32_t. Narrow explicitly here
    // so the conversion is visible at every call boundary. L1 is far below 4 GiB on every arch.
    static uint32_t noc_local(uintptr_t address) { return static_cast<uint32_t>(address); }

    // CPU view of a local L1 location that the NOC also reads or writes.
    template <typename T>
    static volatile T tt_l1_ptr* local_l1_ptr(uintptr_t address) {
        return uncached_l1_ptr<T>(address);
    }

    static uintptr_t dram_align(uintptr_t address) {
        if constexpr (NocL1ToDramAlignment > NocL1ToL1Alignment) {
            return (address + NocL1ToDramAlignment - 1) & ~static_cast<uintptr_t>(NocL1ToDramAlignment - 1);
        } else {
            return (address + NocL1ToL1Alignment - 1) & ~static_cast<uintptr_t>(NocL1ToL1Alignment - 1);
        }
    }

    // NOTE: None of the fields cannot be initialized here because this
    // class needs to be zero-initializable and any non-zero field would
    // generate .init_array entries for static instances of this class on
    // dispatch_s, which the dispatch_s ELF linker script rejects.

    // Input data from host about NOC locations and their device_print buffer info
    volatile tt_l1_ptr device_print_dispatch::NocLocationInputInfo* noc_locations;
    uint32_t noc_locations_count;

    // Buffer in L1 for copying read/write pointers and device_print buffers of remote NOC locations for processing.
    uintptr_t l1_cache_buffer_address;
    uintptr_t l1_cache_buffer_end;
    uintptr_t l1_dram_aligned_rw_pointers_start;
    uintptr_t l1_rw_pointers_buffer_start;
    uintptr_t l1_dram_rw_pointers;
    uintptr_t l1_device_print_buffer_start;
    bool enabled;

    // NOC locations before this index use DRAM alignment.
    uint32_t dram_aligned_locations_end;

    // NOC locations that are marked to be processed in current iteration.
    uint8_t noc_locations_to_process[MaxNocLocations];
    uint32_t num_noc_locations_to_process;

    // DRAM address where we will push data for host to read.
    uint32_t dram_read_pointer;
    uint32_t dram_write_pointer;
    uint32_t dram_noc_xy;
    uint64_t dram_rw_pointers_addr;
    uint64_t dram_buffer_start_addr;
    uint32_t dram_buffer_size;

    // Number of cycles for events
    uint64_t cycles_for_stall_detection;
    uint64_t cycles_for_full_dispatch;

    // Timestamps for last events
    uint64_t last_rw_pointers_read_timestamp;
    uint64_t next_stall_detection_timestamp;
    uint64_t next_full_dispatch_timestamp;

    // Cache for the NOC xy encoding and local rw-pointer address per remote NOC location.
    uint32_t cache_noc_xy_encodings[EnableNocLocationCache ? MaxNocLocations : 0];
    uint64_t cache_rw_ptr_addrs[EnableNocLocationCache ? MaxNocLocations : 0];
    uint16_t cache_buffer_offsets[EnableNocLocationCache ? MaxNocLocations : 0];
    uint16_t cache_buffer_sizes[EnableNocLocationCache ? MaxNocLocations : 0];
    uint8_t cache_x[EnableNocLocationCache ? MaxNocLocations : 0];
    uint8_t cache_y[EnableNocLocationCache ? MaxNocLocations : 0];
};
