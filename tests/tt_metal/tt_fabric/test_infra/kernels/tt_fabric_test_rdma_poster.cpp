// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// Tensix poster for one scheduled host RDMA flow (experiment 09). Posts the flow's requests into the host_rdma
// service's queue over the NoC, exactly as the host does over PCIe: the request bytes into the next queue slots, a
// write barrier, then the channel's `produced` count. The service polls only its own L1, so it cannot tell the two
// posters apart.
//
// Schedule: `burst` requests at the start of every `burst_period`-th lap, for `laps` laps; with a gate, only in laps
// where (lap / gate_block) is odd. Laps follow a beacon (a paced stream sender's live lap count, read over the NoC), as
// the host poster does, or the kernel's own clock when there is no beacon.
//
// Must run on the NoC whose NIU on the service core is in stream mode (the routers' credit NoC): the queue is addressed
// at its plain L1 address, which on a DRAM core's NOC2AXI NIU would be GDDR (host_rdma.hpp, DevicePostingChannel).
//
// Runtime args: {local args address, result buffer address, scratch address (64 B aligned)}.
// Local args: POSTER_ARG_WORDS words (kernels/tt_fabric_test_pattern.hpp).
// Results: status; word count = requests posted; delivery-stamp header word 0 = bursts posted, data = each burst's post
// time (wall clock low word).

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
    for (uint32_t i = 0; i < POSTER_REQUEST_WORDS; i++) {
        request[i] = args[11 + i];
    }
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

    uint32_t produced = 0;
    uint32_t consumed = 0;
    uint32_t bursts = 0;
    const uint32_t start = get_timestamp_32b();
    for (uint32_t lap = 0; lap < laps; lap++) {
        // Lap `lap` begins once the beacon sender has started its lap `lap` (its laps-started count exceeds `lap`;
        // lap 0 included, so nothing is posted before the model runs), or at its point on the kernel's own grid.
        if (beacon_addr != 0) {
            while (read_remote(beacon_noc) <= lap) {
                const uint32_t t = get_timestamp_32b();
                while (get_timestamp_32b() - t < 256) {
                }
            }
        } else {
            while (static_cast<int32_t>(get_timestamp_32b() - (start + lap * lap_period)) < 0) {
            }
        }
        if (lap % burst_period != 0 || (gate_block != 0 && ((lap / gate_block) & 1u) == 0)) {
            continue;
        }
        const uint32_t post_time = get_timestamp_32b();
        for (uint32_t i = 0; i < burst; i++) {
            if (produced - consumed >= sabi::QUEUE_DEPTH) {
                // A burst longer than the queue: publish what is queued so the service can drain it, then wait for
                // room (without this, a burst > QUEUE_DEPTH waits forever on requests the service cannot see).
                noc_async_write_barrier();
                noc_inline_dw_write(produced_noc, produced);
                while (produced - consumed >= sabi::QUEUE_DEPTH) {
                    consumed = read_remote(consumed_noc);
                }
            }
            noc_async_write(
                scratch_address,
                queue_base + (produced % sabi::QUEUE_DEPTH) * sizeof(sabi::Request),
                sizeof(sabi::Request));
            produced++;
        }
        // The requests land before the count that publishes them.
        noc_async_write_barrier();
        noc_inline_dw_write(produced_noc, produced);
        if (bursts < DLOG_DATA_CAPACITY) {
            stamps[bursts] = post_time;
        }
        bursts++;
    }
    noc_async_full_barrier();

    stamp_header[0] = bursts;
    results[TT_FABRIC_WORD_CNT_INDEX] = produced;
    results[TT_FABRIC_STATUS_INDEX] = TT_FABRIC_STATUS_PASS;
}
