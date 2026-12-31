// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

// clang-format off
#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/tt_fabric_mux.hpp"
#include "tt_metal/fabric/hw/inc/tt_fabric_utils.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_stream_regs.hpp"
// clang-format on

#include <cstddef>

constexpr uint8_t NUM_BUFFERS = get_compile_time_arg_val(0);
constexpr size_t status_address = get_compile_time_arg_val(1);
constexpr size_t connection_info_address = get_compile_time_arg_val(2);
constexpr size_t connection_handshake_address = get_compile_time_arg_val(3);
constexpr uint8_t upstream_free_slots_stream_id = get_compile_time_arg_val(4);

constexpr uint32_t timestamps_address = get_compile_time_arg_val(5);
#ifndef DRAINER_CREDIT_RTT_CYCLES
#define DRAINER_CREDIT_RTT_CYCLES 0
#endif
constexpr uint32_t credit_rtt_cycles = DRAINER_CREDIT_RTT_CYCLES;
// Dithered hold: each credit is held for a pseudo-random time in [base, base + dither), so the credit loop cannot
// settle into one fixed alignment with the producer. The mean stays credit_rtt_cycles when that is at least half the
// dither range. With no delay requested, the mean is half the range: a different workload from zero delay.
#ifndef DRAINER_CREDIT_DITHER_CYCLES
#define DRAINER_CREDIT_DITHER_CYCLES 0
#endif
constexpr uint32_t credit_dither_cycles = DRAINER_CREDIT_DITHER_CYCLES;
constexpr uint32_t credit_hold_base =
    credit_rtt_cycles >= credit_dither_cycles / 2 ? credit_rtt_cycles - credit_dither_cycles / 2 : 0;

static inline uint64_t arrival_cycle() {
    // Avoid a torn timestamp when the low word rolls over.
    const uint64_t first = get_timestamp();
    const uint64_t second = get_timestamp();
    return static_cast<uint32_t>(second) < static_cast<uint32_t>(first) ? second : first;
}

namespace tt::tt_fabric {
using DrainerChannelClientLocationInfo = EDMChannelWorkerLocationInfo;
using DrainerChannelWorkerInterface =
    StaticSizedSenderChannelWorkerInterface<tt::tt_fabric::worker_handshake_noc, NUM_BUFFERS>;
using DrainerStatus = EDMStatus;
}  // namespace tt::tt_fabric

void kernel_main() {
    size_t rt_args_idx = 0;
    const uint32_t expected_total_packets_low = get_arg_val<uint32_t>(rt_args_idx++);
    const uint32_t expected_total_packets_high = get_arg_val<uint32_t>(rt_args_idx++);
    const uint64_t expected_total_packets =
        static_cast<uint64_t>(expected_total_packets_low) | (static_cast<uint64_t>(expected_total_packets_high) << 32);

    auto status_ptr = reinterpret_cast<tt_l1_ptr uint32_t*>(status_address);
    status_ptr[0] = tt::tt_fabric::DrainerStatus::STARTED;
    init_ptr_val(upstream_free_slots_stream_id, NUM_BUFFERS);
    auto connection_worker_info_ptr =
        reinterpret_cast<volatile tt::tt_fabric::DrainerChannelClientLocationInfo*>(connection_info_address);

    auto connection_handshake_ptr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(connection_handshake_address);
    tt::tt_fabric::DrainerChannelWorkerInterface worker_interface(
        connection_worker_info_ptr,
        nullptr,
        connection_handshake_ptr,
        0,
        tt::tt_fabric::MUX_TO_WORKER_INTERFACE_STARTING_READ_COUNTER_VALUE);

    status_ptr[0] = tt::tt_fabric::DrainerStatus::READY_FOR_TRAFFIC;
    while (true) {
        invalidate_l1_cache();
        const auto connection_state = connection_handshake_ptr[0];
        if (connection_state == tt::tt_fabric::connection_interface::open_connection_value ||
            connection_state == tt::tt_fabric::connection_interface::close_connection_request_value) {
            break;
        }
    }

    worker_interface.template cache_producer_noc_addr<true>();
    worker_interface.notify_worker_of_read_counter_update();

    const uint32_t warmup_packets = get_arg_val<uint32_t>(rt_args_idx++);
    const uint64_t measured_packets = expected_total_packets - warmup_packets;
    uint64_t first = 0;
    uint64_t last = 0;

    if constexpr (credit_rtt_cycles == 0 && credit_dither_cycles == 0) {
        uint64_t remaining_packets = expected_total_packets;
        while (remaining_packets != 0) {
            while (get_ptr_val(upstream_free_slots_stream_id) == NUM_BUFFERS) {
                invalidate_l1_cache();
            }

            if constexpr (timestamps_address != 0) {
                if (remaining_packets == measured_packets) {
                    first = arrival_cycle();
                }
            }
            // Hoist the stream reg update early to avoid stale reads for the next packet since read and writes are to
            // different addresses and CPU can't guarantee ordering.
            increment_local_update_ptr_val(upstream_free_slots_stream_id, 1);

            worker_interface.local_read_counter.increment();
            worker_interface.notify_worker_of_read_counter_update();
            remaining_packets -= 1;
        }
        if constexpr (timestamps_address != 0) {
            last = arrival_cycle();
        }
    } else {
        // Pipelined RTT model: acknowledge arrivals on the drainer-private doorbell stream, timestamp
        // each arrival, and hold the producer credit return for `credit_rtt_cycles`.
        uint64_t release_at[NUM_BUFFERS];
        uint32_t head = 0;
        uint32_t tail = 0;
        uint32_t pending = 0;
        uint64_t arrived = 0;
        uint64_t credited = 0;
        [[maybe_unused]] uint32_t lcg = get_arg_val<uint32_t>(rt_args_idx++);

        while (credited < expected_total_packets) {
            if (arrived < expected_total_packets && pending < NUM_BUFFERS &&
                get_ptr_val(upstream_free_slots_stream_id) != NUM_BUFFERS) {
                increment_local_update_ptr_val(upstream_free_slots_stream_id, 1);
                const uint64_t now = arrival_cycle();
                if constexpr (timestamps_address != 0) {
                    if (arrived == warmup_packets) {
                        first = now;
                    }
                    if (arrived + 1 == expected_total_packets) {
                        last = now;
                    }
                }
                if constexpr (credit_dither_cycles != 0) {
                    lcg = lcg * 1664525u + 1013904223u;
                    release_at[tail] = now + credit_hold_base + (lcg >> 8) % credit_dither_cycles;
                } else {
                    release_at[tail] = now + credit_rtt_cycles;
                }
                if (++tail == NUM_BUFFERS) {
                    tail = 0;
                }
                ++pending;
                ++arrived;
            }

            if (pending != 0) {
                const uint64_t now = arrival_cycle();
                if (static_cast<int64_t>(now - release_at[head]) >= 0) {
                    worker_interface.local_read_counter.increment();
                    worker_interface.notify_worker_of_read_counter_update();
                    if (++head == NUM_BUFFERS) {
                        head = 0;
                    }
                    --pending;
                    ++credited;
                }
            }
        }
    }

    if constexpr (timestamps_address != 0) {
        auto* times = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(timestamps_address);
        times[0] = first;
        times[1] = first >> 32;
        times[2] = last;
        times[3] = last >> 32;
    }

    while (!worker_interface.has_worker_teardown_request()) {
        invalidate_l1_cache();
    }
    worker_interface.template teardown_worker_connection<true, true>();

    noc_async_write_barrier();
    noc_async_atomic_barrier();
    status_ptr[0] = tt::tt_fabric::DrainerStatus::TERMINATED;
}
