// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Tensix poster for one scheduled host RDMA flow (experiment 09). Posts the flow's requests into the host_rdma
// service's queue over the NoC, exactly as the host does over PCIe: the request bytes into the next queue slots, a
// write barrier, then the channel's `produced` count. The service polls only its own L1, so it cannot tell the two
// posters apart.
//
// Schedule: `burst` requests in every `burst_period`-th lap, for `laps` laps; with a gate, only in laps where
// (lap / gate_block) is odd. Laps follow a beacon (a paced stream sender on this chip: its live count of laps started,
// read over the NoC), as the host poster does, or the kernel's own clock when there is no beacon. Lap k's burst is due
// at lap k's start on the lap grid (origin: when the beacon first shows lap 0 started; same chip, same clock) plus a
// phase offset (k mod phases) x phase_step, so bursts sample every part of the model's lap (exp 09 phase B).
// Gate cutoff (with a beacon and a gate): a burst whose ON block has already ended when it comes due is not posted;
// one marker request (16 B, carrying the whole burst's counter increment) goes in its place, so the receiver's counter
// and per-burst stamps stay aligned with the schedule. Marker bursts are flagged in the results.
//
// Must run on the NoC whose NIU on the service core is in stream mode (the routers' credit NoC): the queue is addressed
// at its plain L1 address, which on a DRAM core's NOC2AXI NIU would be GDDR (host_rdma.hpp, DevicePostingChannel).
//
// Runtime args: {local args address, result buffer address, scratch address (64 B aligned)}.
// Local args: POSTER_ARG_WORDS words (kernels/tt_fabric_test_pattern.hpp).
// Results: status; word count = requests posted (markers included); delivery-stamp header word 0 = bursts posted,
// word 1 = marker bursts; data = each burst's post time (wall clock low word), and from POSTER_MARKER_FLAGS_OFFSET one
// word per burst, 1 for a marker.

#include <cstddef>
#include <cstdint>

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_status.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/host_rdma_service_abi.hpp"
#include "tt_fabric_test_pattern.hpp"
#include "tt_fabric_test_kernels_utils.hpp"

using namespace tt::tt_fabric::fabric_tests;
namespace sabi = tt::tt_fabric::host_rdma::service_abi;

void kernel_main() {
    size_t rt_args_idx = 0;
    const uint32_t local_args_address = get_arg_val<uint32_t>(rt_args_idx++);
    const uint32_t result_buffer_address = get_arg_val<uint32_t>(rt_args_idx++);
    const uint32_t scratch_address = get_arg_val<uint32_t>(rt_args_idx++);

    auto* results = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result_buffer_address);
    results[TT_FABRIC_WORD_CNT_INDEX] = 0;
    results[TT_FABRIC_WORD_CNT_INDEX + 1] = 0;
    results[TT_FABRIC_STATUS_INDEX] = TT_FABRIC_STATUS_STARTED;

    const auto* args = reinterpret_cast<const tt_l1_ptr uint32_t*>(local_args_address);
    const uint32_t laps = args[0];
    const uint32_t lap_period = args[1];
    const uint32_t burst = args[2];
    const uint32_t burst_period = args[3];
    const uint32_t gate_block = args[4];
    const uint32_t beacon_x = args[5];
    const uint32_t beacon_y = args[6];
    const uint32_t beacon_addr = args[7];
    const uint32_t service_x = args[8];
    const uint32_t service_y = args[9];
    const uint32_t channel = args[10];

    // The encoded request at the scratch base (a 64 B queue slot's worth), then one word for remote reads.
    auto* request = reinterpret_cast<tt_l1_ptr uint32_t*>(scratch_address);
    const uint32_t phases = args[11];
    const uint32_t phase_step = args[12];
    for (uint32_t i = 0; i < POSTER_REQUEST_WORDS; i++) {
        request[i] = args[POSTER_REQUEST_ARG_INDEX + i];
    }
    // The marker request (gate cutoff): the same request with a 16 B payload and the whole burst's increment.
    const uint32_t marker_address = scratch_address + 2 * sizeof(sabi::Request);
    auto* marker = reinterpret_cast<tt_l1_ptr sabi::Request*>(marker_address);
    *marker = *reinterpret_cast<const tt_l1_ptr sabi::Request*>(scratch_address);
    marker->size = 16;
    marker->completion_inc = marker->completion_inc * burst;
    // A NoC read lands at the same offset within a 16 B block as its source, so the landing word follows the source's
    // low address bits (exp 09: reading `consumed`, at offset 8, into an aligned word returned `active`).
    const uint32_t read_block_address = scratch_address + sizeof(sabi::Request);
    const auto read_remote = [&](uint64_t noc_addr) {
        const uint32_t landing = read_block_address + static_cast<uint32_t>(noc_addr & (sabi::NOC_ALIGNMENT - 1));
        noc_async_read(noc_addr, landing, sizeof(uint32_t));
        noc_async_read_barrier();
        invalidate_l1_cache();
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(landing);
    };

    const uint64_t queue_base = get_noc_addr(service_x, service_y, channel + offsetof(sabi::Channel, queue));
    const uint64_t produced_noc = get_noc_addr(service_x, service_y, channel + offsetof(sabi::Channel, produced));
    const uint64_t consumed_noc = get_noc_addr(service_x, service_y, channel + offsetof(sabi::Channel, consumed));
    const uint64_t beacon_noc = get_noc_addr(beacon_x, beacon_y, beacon_addr);

    auto* stamp_header = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result_buffer_address) + DLOG_BASE_WORD_INDEX;
    auto* stamps = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(result_buffer_address) + DLOG_DATA_WORD_INDEX;
    auto* marker_flags = stamps + POSTER_MARKER_FLAGS_OFFSET;

    uint32_t produced = 0;
    uint32_t consumed = 0;
    uint32_t bursts = 0;
    uint32_t markers = 0;
    // Queues `count` copies of the request at `source` (64 B each) and publishes them. A run longer than the queue
    // publishes what is queued before waiting for room, so the service can drain it.
    const auto post_requests = [&](uint32_t source, uint32_t count) {
        for (uint32_t i = 0; i < count; i++) {
            if (produced - consumed >= sabi::QUEUE_DEPTH) {
                noc_async_write_barrier();
                noc_inline_dw_write(produced_noc, produced);
                while (produced - consumed >= sabi::QUEUE_DEPTH) {
                    consumed = read_remote(consumed_noc);
                }
            }
            noc_async_write(
                source, queue_base + (produced % sabi::QUEUE_DEPTH) * sizeof(sabi::Request), sizeof(sabi::Request));
            produced++;
        }
        // The requests land before the count that publishes them.
        noc_async_write_barrier();
        noc_inline_dw_write(produced_noc, produced);
    };
    // exp 14: a flow into another domain waits until the host has seen both domains launched (start gate), so the
    // receiver in the other domain is running before the first burst.
    {
        const auto* gate = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(local_args_address) + POSTER_START_GATE_INDEX;
        while (*gate == 0) {
            invalidate_l1_cache();
        }
    }
    // The lap grid runs on a 64-bit clock extended from the 32-bit wall clock (fabric_domains_perf exp 103): a
    // backlogged poster falls behind its grid by (burst time - lap_period) every lap, and once that passed 2^31 cycles
    // (1.59 s) a 32-bit signed comparison read "late" as "early" and the poster waited ~1.6 s. Read at least once per
    // 2^32 cycles (3.2 s): every lap and every wait loop does.
    uint64_t clock = 0;
    uint32_t clock_last = get_timestamp_32b();
    const auto now64 = [&]() {
        const uint32_t t = get_timestamp_32b();
        clock += static_cast<uint32_t>(t - clock_last);
        clock_last = t;
        return clock;
    };
    // Lap grid origin: lap 0's start (with a beacon, when it first shows lap 0 started; the read adds well under 1 us).
    uint64_t grid_origin = now64();
    for (uint32_t lap = 0; lap < laps; lap++) {
        // Lap `lap` begins once the beacon sender has started its lap `lap` (its laps-started count exceeds `lap`;
        // lap 0 included, so nothing is posted before the model runs), or at its point on the kernel's own grid.
        if (beacon_addr != 0) {
            while (read_remote(beacon_noc) <= lap) {
                const uint64_t t = now64();
                while (now64() - t < 256) {
                }
            }
            if (lap == 0) {
                grid_origin = now64();
            }
        }
        if (lap % burst_period != 0 || (gate_block != 0 && ((lap / gate_block) & 1u) == 0)) {
            continue;
        }
        // Gate cutoff: the beacon sender's current lap (laps started - 1) is past this burst's ON block.
        if (beacon_addr != 0 && gate_block != 0 && (read_remote(beacon_noc) - 1) / gate_block != lap / gate_block) {
            const uint32_t post_time = get_timestamp_32b();
            post_requests(marker_address, 1);
            if (bursts < POSTER_MARKER_FLAGS_OFFSET) {
                stamps[bursts] = post_time;
                marker_flags[bursts] = 1;
            }
            bursts++;
            markers++;
            continue;
        }
        // Due at the lap's start on the grid plus its phase offset, on the 64-bit clock (no length limit).
        const uint64_t due =
            grid_origin + static_cast<uint64_t>(lap) * lap_period + static_cast<uint64_t>(lap % phases) * phase_step;
        while (now64() < due) {
        }
        const uint32_t post_time = get_timestamp_32b();
        post_requests(scratch_address, burst);
        if (bursts < POSTER_MARKER_FLAGS_OFFSET) {
            stamps[bursts] = post_time;
            marker_flags[bursts] = 0;
        }
        bursts++;
    }
    noc_async_full_barrier();

    stamp_header[0] = bursts;
    stamp_header[1] = markers;
    results[TT_FABRIC_WORD_CNT_INDEX] = produced;
    results[TT_FABRIC_STATUS_INDEX] = TT_FABRIC_STATUS_PASS;
}
