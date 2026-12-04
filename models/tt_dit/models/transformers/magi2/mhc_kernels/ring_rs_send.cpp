// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// a70 ring2 combine + reduce-scatter (ring_rs.py), sender: one core per (link, direction). For each item of its
// direction at steps 0 .. S - 2 (ring_rs_sched.hpp), once every work core has written its tiles of it (the DONE
// semaphore reaches NC per item so far), sends the item's token tiles m with m % L == l (one 16 KB ring buffer page
// each, in CH-byte packets) to the same page of the next device's buffer, K pages per bank, two banks (one flush per
// bank), then increments the item's arrival slot (s, p, l) on the next device's gate core, after the data on the same
// route. Compile-time args: 0 DONE_SEM, 1 CH, then TensorAccessorArgs of the buffer.
// Common runtime args: 0 buffer, 1 gate noc x, 2 gate noc y, 3 slot base, 4 ring index r.
// Runtime args: 0 link l, 1 direction (0 forward, 1 backward), then the fabric connection.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "ring_rs_sched.hpp"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

using namespace tt::tt_fabric::linear::experimental;

void kernel_main() {
    constexpr uint32_t DONE_SEM = get_compile_time_arg_val(0);
    constexpr uint32_t CH = get_compile_time_arg_val(1);
    constexpr auto buf_args = TensorAccessorArgs<2>();
    constexpr uint32_t PAGE = 32 * 32 * 2 * RC_DT;  // 16 KB: a token tile's 32 rows
    constexpr uint32_t NCH = PAGE / CH;
    constexpr uint32_t K = RC_SEND_K;
    constexpr uint32_t S = RC_S, L = RC_LW;  // L: sender shares per direction (links x workers per link)
    size_t arg = 0;
    const uint32_t l = get_arg_val<uint32_t>(arg++);
    const uint32_t dir = get_arg_val<uint32_t>(arg++);
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);
    const auto buf = TensorAccessor(buf_args, get_common_arg_val<uint32_t>(0), PAGE);
    const uint32_t gate_x = get_common_arg_val<uint32_t>(1), gate_y = get_common_arg_val<uint32_t>(2);
    const uint32_t slot_base = get_common_arg_val<uint32_t>(3);
    const uint32_t r = get_common_arg_val<uint32_t>(4);
    // per-item done counters (persistent L1, common arg 5), cleared after use
    volatile tt_l1_ptr uint32_t* done = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_common_arg_val<uint32_t>(5));
    (void)DONE_SEM;

    constexpr uint32_t HDR_STRIDE = (PACKET_HEADER_MAX_SIZE + 31) & ~31u;
    Noc noc;
    CircularBuffer cbs(0), cbh(1);
    cbs.reserve_back(1);
    cbh.reserve_back(1);
    const uint32_t l1 = cbs.get_write_ptr();  // 2 K pages
    const uint32_t hdr_l1 = cbh.get_write_ptr();  // 2 K NCH + 1 headers
    auto hdr_of = [&](uint32_t slot) {
        return reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_l1 + slot * HDR_STRIDE);
    };
    volatile PACKET_HEADER_TYPE* hdr_inc = hdr_of(2 * K * NCH);
    fabric.open_finish();
    auto& link = fabric.has_forward_connection() ? fabric.get_forward_connection() : fabric.get_backward_connection();

#ifndef RS_SPLIT
#define RS_SPLIT 0
#endif
#if RS_SPLIT
    // a70 split sender: ring_rs_read.cpp (the core's other RISC) waits for the items and reads the pages into CB 0
    {
        const uint32_t cb_lim = get_local_cb_interface(0).fifo_limit, cb_size = get_local_cb_interface(0).fifo_size;
        (void)l1;
        (void)done;
        for (uint32_t i = 0; i < S * 2 * RC_C; ++i) {
            const ring_rs::Item it = ring_rs::item<S, RC_C, RC_TS, RC_HL>(r, i);
            if (it.k == S - 1 || (it.p < RC_C ? 0u : 1u) != dir) {
                continue;
            }
            const uint32_t n = it.m > l ? (it.m - l + L - 1) / L : 0;
            for (uint32_t j0 = 0; j0 < n; j0 += K) {
                const uint32_t nb = n - j0 < K ? n - j0 : K;
                cbs.wait_front(nb);
                const uint32_t src0 = cbs.get_read_ptr();
                for (uint32_t q = 0; q < nb; ++q) {
                    uint32_t src = src0 + q * PAGE;
                    if (src >= cb_lim) {
                        src -= cb_size;
                    }
                    const uint32_t tt = ring_rs::token_tile<IX_T, RC_TS>(it, l + (j0 + q) * L);
                    for (uint32_t c = 0; c < NCH; ++c) {
                        const uint64_t dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(buf, tt, c * CH);
                        fabric_unicast_noc_unicast_write(&link, hdr_of(q * NCH + c), src + c * CH, CH,
                                                         tt::tt_fabric::NocUnicastCommandHeader{dst}, 1);
                    }
                }
                noc.async_writes_flushed();
                cbs.pop_front(nb);
            }
            const uint32_t sl = (it.s * 2 * RC_C + it.p) * L + l;
            const uint64_t slot_noc = safe_get_noc_addr(gate_x, gate_y, slot_base + 4 * sl, 0);
            fabric_unicast_noc_unicast_atomic_inc(&link, hdr_inc,
                                                  tt::tt_fabric::NocUnicastAtomicIncCommandHeader{slot_noc, 1}, 1);
            noc.async_writes_flushed();
        }
        fabric.close();
        return;
    }
#endif
    uint32_t idx = 0;
    for (uint32_t i = 0; i < S * 2 * RC_C; ++i) {
        const ring_rs::Item it = ring_rs::item<S, RC_C, RC_TS, RC_HL>(r, i);
        if (it.k == S - 1 || (it.p < RC_C ? 0u : 1u) != dir) {
            continue;
        }
        do {
            invalidate_l1_cache();
        } while (done[idx] < RC_NC);
        done[idx] = 0;
        ++idx;
        const uint32_t n = it.m > l ? (it.m - l + L - 1) / L : 0;  // this link's tiles: m = l + j L
        auto read_bank = [&](uint32_t b, uint32_t j0) {
            for (uint32_t q = 0; q < K && j0 + q < n; ++q) {
                const uint32_t tt = ring_rs::token_tile<IX_T, RC_TS>(it, l + (j0 + q) * L);
                noc.async_read(buf, CoreLocalMem<uint32_t>(l1 + (b * K + q) * PAGE), PAGE, {.page_id = tt}, {});
            }
        };
        if (n > 0) {
            read_bank(0, 0);
        }
        uint32_t b = 0;
        for (uint32_t j0 = 0; j0 < n; j0 += K, b ^= 1) {
            noc.async_read_barrier();
            noc.async_writes_flushed();  // the other bank's packets left its L1 before it is refilled
            if (j0 + K < n) {
                read_bank(b ^ 1, j0 + K);
            }
            for (uint32_t q = 0; q < K && j0 + q < n; ++q) {
                const uint32_t tt = ring_rs::token_tile<IX_T, RC_TS>(it, l + (j0 + q) * L);
                for (uint32_t c = 0; c < NCH; ++c) {
                    const uint64_t dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(buf, tt, c * CH);
                    fabric_unicast_noc_unicast_write(&link, hdr_of((b * K + q) * NCH + c),
                                                     l1 + (b * K + q) * PAGE + c * CH, CH,
                                                     tt::tt_fabric::NocUnicastCommandHeader{dst}, 1);
                }
            }
        }
        noc.async_writes_flushed();
        noc.async_read_barrier();
        const uint32_t sl = (it.s * 2 * RC_C + it.p) * L + l;
        const uint64_t slot_noc = safe_get_noc_addr(gate_x, gate_y, slot_base + 4 * sl, 0);
        fabric_unicast_noc_unicast_atomic_inc(&link, hdr_inc, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{slot_noc, 1},
                                              1);
        noc.async_writes_flushed();
    }
    fabric.close();
}
