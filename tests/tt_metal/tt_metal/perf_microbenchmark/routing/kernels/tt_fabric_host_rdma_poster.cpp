// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
//
// SPDX-License-Identifier: Apache-2.0

#include "api/dataflow/dataflow_api.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/host_rdma_service_abi.hpp"

namespace abi = tt::tt_fabric::host_rdma::service_abi;

// Before polling a blocked queue, wait a pseudo-random 0 to POSTER_DITHER_CYCLES - 1 cycles. Otherwise the poll loop
// and the service settle into one fixed alignment, and a few cycles' change in either moves single-request latency by
// up to a read round trip. The seed (runtime argument 10) is fixed, so runs reproduce exactly.
#ifndef POSTER_DITHER_CYCLES
#define POSTER_DITHER_CYCLES 0
#endif
constexpr uint32_t dither_cycles = POSTER_DITHER_CYCLES;

// One producer per channel. The host preloads a repeating sequence of descriptors
// on this worker. The DRISC sees exactly the same queue protocol as a host client.
void kernel_main() {
    const auto service = get_noc_addr(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), get_arg_val<uint32_t>(2));
    const uint32_t control = get_arg_val<uint32_t>(3);
    const uint32_t descriptors = control + abi::LAYOUT_ALIGNMENT;
    const uint32_t period = get_arg_val<uint32_t>(4);
    const uint32_t batch = get_arg_val<uint32_t>(5);
    const uint32_t limit = get_arg_val<uint32_t>(6);
    const uint32_t total = get_arg_val<uint32_t>(7);
    const uint32_t pause_after = get_arg_val<uint32_t>(8);
    const uint32_t pause_cycles = get_arg_val<uint32_t>(9);
    [[maybe_unused]] uint32_t lcg = dither_cycles != 0 ? get_arg_val<uint32_t>(10) : 0;
    // The channel's posted count is one byte of a word that other posters write too. noc_inline_dw_write would write
    // the whole word (Blackhole ignores its byte enables for L1), so the byte goes out of L1, from the same offset in a
    // 16-byte block. The barrier before each count leaves the previous one's source free.
    const uint32_t posted_l1 = get_arg_val<uint32_t>(11);
    const auto posted_addr = get_noc_addr(get_arg_val<uint32_t>(0), get_arg_val<uint32_t>(1), posted_l1);
    const uint32_t posted_src = control + 2 * abi::NOC_ALIGNMENT + posted_l1 % abi::NOC_ALIGNMENT;
    static_assert(3 * abi::NOC_ALIGNMENT <= abi::LAYOUT_ALIGNMENT);
    const auto consumed_addr = service + offsetof(abi::Channel, consumed);
    // NoC reads preserve the source offset inside a 16-byte block.
    const uint32_t scratch = control + abi::NOC_ALIGNMENT + (consumed_addr % abi::NOC_ALIGNMENT);
    const auto read_consumed = [&]() {
        noc_async_read(consumed_addr, scratch, sizeof(uint32_t));
        noc_async_read_barrier();
        invalidate_l1_cache();
        return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch);
    };

    while (*reinterpret_cast<volatile tt_l1_ptr uint32_t*>(control) == 0) {
        invalidate_l1_cache();
    }
    uint32_t consumed = 0;
    for (uint32_t posted = 0; posted < total; posted += batch) {
        if (pause_cycles && posted == pause_after) {
            while (read_consumed() != posted) {
            }
            const uint32_t start = get_timestamp_32b();
            while (get_timestamp_32b() - start < pause_cycles) {
            }
        }
        if constexpr (dither_cycles != 0) {
            if (posted + batch - consumed > limit) {
                lcg = lcg * 1664525u + 1013904223u;
                const uint32_t wait = (lcg >> 8) % dither_cycles;
                const uint32_t start = get_timestamp_32b();
                while (get_timestamp_32b() - start < wait) {
                }
            }
        }
        while (posted + batch - consumed > limit) {
            consumed = read_consumed();
        }
        noc_async_write(
            descriptors + (posted % period) * sizeof(abi::Request),
            service + offsetof(abi::Channel, queue) + (posted % abi::QUEUE_DEPTH) * sizeof(abi::Request),
            batch * sizeof(abi::Request));
        noc_async_write_barrier();
        *reinterpret_cast<volatile tt_l1_ptr uint8_t*>(posted_src) = static_cast<uint8_t>(posted + batch);
        noc_async_write(posted_src, posted_addr, sizeof(uint8_t));
    }
    noc_async_full_barrier();
}
