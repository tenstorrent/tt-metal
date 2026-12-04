// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// MAGI-2 ring experts (a48's, used by a70's ring_x.py), x sender: one core per (link, direction) of the SP ring. Moves the x shards
// around the ring while the expert cores of the same program run their experts on the shards already here (store and
// forward: each shard crosses every link once in each direction it travels, as an all-gather's multicast does).
//
// Items, in order: (shard t, kind, ready count). The forward sender of ring position r sends its own shard r, then
// forwards r - 1, r - 2, ... (full shards up to distance F = (S - 1) / 2), and for an even ring half A of the shard at
// distance S / 2 (the backward sender: the mirror, half B). A forwarded shard is read from this device's x_all once
// its arrival is announced (the READY semaphore, multicast by the gate in this device's hop order, reaches the item's
// count). Link l takes the pages q of the shard (q over [0, PAGES), half A: q < PAGES / 2) with q % L == l, one page
// per packet, to the same page of the next device's x_all (one mesh buffer: same address on every device); then one
// atomic increment of slot (t, l) on the next device's gate core, after the data on the same route.
//
// x_local: this device's rows, [HL * R, d] bf16 row-major (512 B pages). x_all: [HL * N / PR, PR * d] (PR rows per
// page); shard t's page q = h * QS + qq is x_all page h * NP + t * QS + qq (QS = R / PR, NP = N / PR).
//
// Compile-time args: 0 PAGES, 1 QS, 2 NP, 3 PR, 4 ROW_BYTES, 5 L, 6 READY_SEM, then TensorAccessorArgs of x_local,
// x_all. Common runtime args: 0 x_local, 1 x_all, 2 gate noc x, 3 gate noc y, 4 slot base address.
// Runtime args: 0 link l, 1 number of items, then (t, kind (0 full, 1 half A, 2 half B), own, ready count) per item,
// then the fabric connection [has_fwd, args..., has_bwd, args...] with exactly one of the two set.

#include <cstdint>

#include "api/core_local_mem.h"
#include "api/dataflow/circular_buffer.h"
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/noc.h"
#include "api/tensor/noc_traits.h"
#include "tt_metal/fabric/hw/inc/edm_fabric/fabric_connection_manager.hpp"
#include "tt_metal/fabric/hw/inc/linear/addrgen_api.h"
#include "tt_metal/fabric/hw/inc/linear/api.h"
#include "tt_metal/fabric/hw/inc/noc_addr.h"
#include "tt_metal/fabric/hw/inc/packet_header_pool.h"

using namespace tt::tt_fabric::linear::experimental;

namespace {
constexpr uint32_t cb_send = 0;
constexpr uint32_t MAX_ITEMS = 16;
}  // namespace

void kernel_main() {
    constexpr uint32_t PAGES = get_compile_time_arg_val(0);
    constexpr uint32_t QS = get_compile_time_arg_val(1);
    constexpr uint32_t NP = get_compile_time_arg_val(2);
    constexpr uint32_t PR = get_compile_time_arg_val(3);
    constexpr uint32_t ROW_BYTES = get_compile_time_arg_val(4);
    constexpr uint32_t L = get_compile_time_arg_val(5);
    constexpr uint32_t READY_SEM = get_compile_time_arg_val(6);
    constexpr auto xl_args = TensorAccessorArgs<7>();
    constexpr auto xa_args = TensorAccessorArgs<xl_args.next_compile_time_args_offset()>();
    constexpr uint32_t PAGE_BYTES = PR * ROW_BYTES;

    size_t arg = 0;
    const uint32_t l = get_arg_val<uint32_t>(arg++);
    const uint32_t n_items = get_arg_val<uint32_t>(arg++);
    ASSERT(n_items <= MAX_ITEMS);
    uint32_t it_t[MAX_ITEMS], it_kind[MAX_ITEMS], it_own[MAX_ITEMS], it_ready[MAX_ITEMS];
    for (uint32_t i = 0; i < n_items; ++i) {
        it_t[i] = get_arg_val<uint32_t>(arg++);
        it_kind[i] = get_arg_val<uint32_t>(arg++);
        it_own[i] = get_arg_val<uint32_t>(arg++);
        it_ready[i] = get_arg_val<uint32_t>(arg++);
    }
    if (n_items == 0 || (RDIAG & 2)) {  // RDIAG 2 (timing diagnostic): no transfers
        return;
    }
    auto fabric = FabricConnectionManager::build_from_args<
        FabricConnectionManager::BuildFromArgsMode::BUILD_AND_OPEN_CONNECTION_START_ONLY>(arg);

    const auto xl = TensorAccessor(xl_args, get_common_arg_val<uint32_t>(0), ROW_BYTES);
    const auto xa = TensorAccessor(xa_args, get_common_arg_val<uint32_t>(1), PAGE_BYTES);
    const uint32_t gate_x = get_common_arg_val<uint32_t>(2), gate_y = get_common_arg_val<uint32_t>(3);
    const uint32_t slot_base = get_common_arg_val<uint32_t>(4);
    volatile tt_l1_ptr uint32_t* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(READY_SEM));

    // SEND_K pages per bank, two banks: a bank's packets go out back to back (one header per page slot, in this
    // core's own L1, CB 1), and one flush per bank before it is refilled (the first version flushed every packet)
    constexpr uint32_t K = SEND_K;
    constexpr uint32_t HDR_STRIDE = (PACKET_HEADER_MAX_SIZE + 31) & ~31u;  // <= 192 (CB 1: 192 B per header)
    Noc noc;
    CircularBuffer cbs(cb_send), cbh(1);
    cbs.reserve_back(2 * K);
    cbh.reserve_back(1);
    const uint32_t buf = cbs.get_write_ptr();
    const uint32_t hdr_l1 = cbh.get_write_ptr();
    auto hdr_of = [&](uint32_t slot) {
        return reinterpret_cast<volatile tt_l1_ptr PACKET_HEADER_TYPE*>(hdr_l1 + slot * HDR_STRIDE);
    };
    volatile PACKET_HEADER_TYPE* hdr = hdr_of(2 * K);

    fabric.open_finish();
    auto& link = fabric.has_forward_connection() ? fabric.get_forward_connection() : fabric.get_backward_connection();

#ifndef SEND_SPLIT
#define SEND_SPLIT 0
#endif
#if SEND_SPLIT
    // a70 split sender: the core's other RISC (ring_x_read.cpp) reads the pages into CB 0 in the same batches
    // (the reserve_back above only checked for free space: nothing pushed)
    const uint32_t cb_lim = get_local_cb_interface(cb_send).fifo_limit, cb_size = get_local_cb_interface(cb_send).fifo_size;
    (void)buf;
    for (uint32_t i = 0; i < n_items; ++i) {
        const uint32_t t = it_t[i];
        const uint32_t q0 = it_kind[i] == 2 ? PAGES / 2 : 0;
        const uint32_t q1 = it_kind[i] == 1 ? PAGES / 2 : PAGES;
        const uint32_t first = q0 + ((l + L - (q0 % L)) % L);
        const uint32_t n = first < q1 ? (q1 - first + L - 1) / L : 0;
        uint32_t hslot = 0;
        for (uint32_t j0 = 0; j0 < n; j0 += K) {
            const uint32_t nb = n - j0 < K ? n - j0 : K;
            cbs.wait_front(nb);
            const uint32_t src0 = cbs.get_read_ptr();
            for (uint32_t b = 0; b < nb; ++b) {
                const uint32_t q = first + (j0 + b) * L;
                const uint32_t h = q / QS, qq = q - h * QS;
                uint32_t src = src0 + b * PAGE_BYTES;
                if (src >= cb_lim) {
                    src -= cb_size;
                }
                const uint64_t dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(xa, h * NP + t * QS + qq, 0);
                fabric_unicast_noc_unicast_write(&link, hdr_of(hslot), src, PAGE_BYTES,
                                                 tt::tt_fabric::NocUnicastCommandHeader{dst}, 1);
                hslot = hslot + 1 == 2 * K ? 0 : hslot + 1;
            }
            noc.async_writes_flushed();  // the batch left L1 (and its headers are free again)
            cbs.pop_front(nb);
        }
        const uint64_t slot_noc = safe_get_noc_addr(gate_x, gate_y, slot_base + 4 * (t * L + l), 0);
        fabric_unicast_noc_unicast_atomic_inc(&link, hdr, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{slot_noc, 1},
                                              1);
        noc.async_writes_flushed();
    }
    fabric.close();
    return;
#endif
    for (uint32_t i = 0; i < n_items; ++i) {
        const uint32_t t = it_t[i];
        const bool own = it_own[i] != 0;
        if (it_ready[i] > 0) {
            do {
                invalidate_l1_cache();
            } while (*ready < it_ready[i]);
        }
        const uint32_t q0 = it_kind[i] == 2 ? PAGES / 2 : 0;
        const uint32_t q1 = it_kind[i] == 1 ? PAGES / 2 : PAGES;
        uint32_t first = q0 + ((l + L - (q0 % L)) % L);  // first q >= q0 with q % L == l
        auto xa_page = [&](uint32_t q) {
            const uint32_t h = q / QS, qq = q - h * QS;
            return h * NP + t * QS + qq;
        };
        auto read_page = [&](uint32_t q, uint32_t slot) {
            const uint32_t dst = buf + slot * PAGE_BYTES;
            if (own) {
                for (uint32_t k = 0; k < PR; ++k) {
                    noc.async_read(xl, CoreLocalMem<uint32_t>(dst + k * ROW_BYTES), ROW_BYTES, {.page_id = q * PR + k},
                                   {});
                }
            } else {
                noc.async_read(xa, CoreLocalMem<uint32_t>(dst), PAGE_BYTES, {.page_id = xa_page(q)}, {});
            }
        };
        const uint32_t n = first < q1 ? (q1 - first + L - 1) / L : 0;  // this link's pages: q = first + j L
        auto read_bank = [&](uint32_t b, uint32_t j0) {
            for (uint32_t i = 0; i < K && j0 + i < n; ++i) {
                read_page(first + (j0 + i) * L, b * K + i);
            }
        };
        if (n > 0) {
            read_bank(0, 0);
        }
        uint32_t b = 0;
        for (uint32_t j0 = 0; j0 < n; j0 += K, b ^= 1) {
            noc.async_read_barrier();
            // the other bank's packets (sent last round) must have left its L1 before it is refilled
            noc.async_writes_flushed();
            if (j0 + K < n) {
                read_bank(b ^ 1, j0 + K);
            }
            for (uint32_t i = 0; i < K && j0 + i < n; ++i) {
                const uint32_t q = first + (j0 + i) * L;
                const uint64_t dst = tt::tt_fabric::linear::addrgen_detail::get_noc_address(xa, xa_page(q), 0);
                fabric_unicast_noc_unicast_write(&link, hdr_of(b * K + i), buf + (b * K + i) * PAGE_BYTES, PAGE_BYTES,
                                                 tt::tt_fabric::NocUnicastCommandHeader{dst}, 1);
            }
        }
        noc.async_writes_flushed();
        noc.async_read_barrier();
        const uint64_t slot_noc = safe_get_noc_addr(gate_x, gate_y, slot_base + 4 * (t * L + l), 0);
        fabric_unicast_noc_unicast_atomic_inc(&link, hdr, tt::tt_fabric::NocUnicastAtomicIncCommandHeader{slot_noc, 1},
                                              1);
        noc.async_writes_flushed();
    }
    fabric.close();
}
