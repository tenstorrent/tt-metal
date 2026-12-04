// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 ring combine (ring_experts.combine_ring), sender: one core per (link, direction). For each item of its
// direction at steps 0 .. S - 2 (ring_combine_sched.hpp), once every combine core has written its tiles of it (the
// DONE semaphore reaches NC per item so far), sends the item's token tiles m with m % L == l (DT bf16 tiles each,
// pages tt * DT + j of the ring buffer) to the same pages of the next device's buffer, then increments the item's
// arrival slot (s, p, l) on the next device's gate core, after the data on the same route.
// Compile-time args: 0 DT, 1 DONE_SEM, then TensorAccessorArgs of the buffer.
// Common runtime args: 0 buffer, 1 gate noc x, 2 gate noc y, 3 slot base, 4 ring index r.
// Runtime args: 0 link l, 1 direction (0 forward, 1 backward), then the fabric connection.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "ring_combine_sched.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

using namespace tt::tt_fabric::linear::experimental;

void kernel_main() {
    constexpr uint32_t DT = get_compile_time_arg_val(0);
    constexpr uint32_t DONE_SEM = get_compile_time_arg_val(1);
    constexpr auto buf_args = TensorAccessorArgs<2>();
    constexpr uint32_t BF_TILE = 2048;
    constexpr uint32_t S = RC_S, L = RC_L;
    size_t arg = 0;
    const uint32_t l = get_arg_val<uint32_t>(arg++);
    const uint32_t dir = get_arg_val<uint32_t>(arg++);
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    const auto buf = TensorAccessor(buf_args, get_common_arg_val<uint32_t>(0), BF_TILE);
    const uint32_t gate_x = get_common_arg_val<uint32_t>(1), gate_y = get_common_arg_val<uint32_t>(2);
    const uint32_t slot_base = get_common_arg_val<uint32_t>(3);
    const uint32_t r = get_common_arg_val<uint32_t>(4);
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(DONE_SEM));

    Noc noc;
    CircularBuffer cbs(0);
    cbs.reserve_back(2);
    const uint32_t l1 = cbs.get_write_ptr();
    fabric.open_finish();
    auto& link = fabric.has_forward_connection() ? fabric.get_forward_connection() : fabric.get_backward_connection();
    volatile PACKET_HEADER_TYPE* hdr = PacketHeaderPool::allocate_header();

    uint32_t idx = 0;
    for (uint32_t i = 0; i < S * 2 * RC_C; ++i) {
        const ring_combine::Item it = ring_combine::item<S, RC_C, RC_TS, RC_HL>(r, i);
        if (it.k == S - 1 || (it.p < RC_C ? 0u : 1u) != dir) {
            continue;
        }
        ++idx;
        do {
            invalidate_l1_cache();
        } while (*done < idx * RC_NC);
        const uint32_t first = l;
        auto read_row = [&](uint32_t m, uint32_t slot) {
            const uint32_t tt = ring_combine::token_tile<IX_T, RC_TS>(it, m);
            for (uint32_t j = 0; j < DT; ++j) {
                noc.async_read(buf, CoreLocalMem<uint32_t>(l1 + (slot * DT + j) * BF_TILE), BF_TILE,
                               {.page_id = tt * DT + j}, {});
            }
        };
        if (first < it.m) {
            read_row(first, 0);
        }
        uint32_t slot = 0;
        for (uint32_t m = first; m < it.m; m += L, slot ^= 1) {
            noc.async_read_barrier();
            if (m + L < it.m) {
                read_row(m + L, slot ^ 1);
            }
            const uint32_t tt = ring_combine::token_tile<IX_T, RC_TS>(it, m);
            for (uint32_t j = 0; j < DT; ++j) {
                const uint64_t dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(buf, tt * DT + j, 0);
                fabric_unicast_noc_unicast_write(&link, hdr, l1 + (slot * DT + j) * BF_TILE, BF_TILE,
                                                 tt::tt_fabric::NocUnicastCommandHeader{dst}, 1);
                noc.async_writes_flushed();
            }
        }
        noc.async_read_barrier();
        const uint32_t sl = (it.s * 2 * RC_C + it.p) * L + l;
        const uint64_t slot_noc = safe_get_noc_addr(gate_x, gate_y, slot_base + 4 * sl, 0);
        fabric_unicast_noc_unicast_atomic_inc(&link, hdr, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{slot_noc, 1},
                                              1);
        noc.async_writes_flushed();
    }
    fabric.close();
}
