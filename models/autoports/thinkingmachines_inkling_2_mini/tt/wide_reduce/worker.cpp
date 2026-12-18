// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#ifdef COMPILE_FOR_TRISC
#include "api/compute/compute_kernel_api.h"
#include "api/compute/compute_kernel_hw_startup.h"
#include "api/compute/common.h"
#include "api/compute/eltwise_binary_sfpu.h"
#include "api/compute/pack.h"
#include "api/compute/reg_api.h"
#include "api/compute/reconfig_data_format.h"
#include "api/compute/tile_move_copy.h"
#else
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#include "api/tensor/noc_traits.h"
#endif
#include "api/dataflow/dataflow_buffer.h"
#ifdef INK_WIDE_CONV
#include "conv.hpp"
#endif

#ifdef COMPILE_FOR_TRISC
using namespace ckernel;

template <uint32_t Local, uint32_t Other, uint32_t Dest>
inline void pair_sum(uint32_t n, uint32_t reverse, [[maybe_unused]] uint32_t first = 0) {
#if defined(INK_WIDE_CONV) && defined(INK_SUM_VECTOR)
    if constexpr (Dest == 17) {
        // CB16 and CB2 are immutable for this program. PACK can
        // combine them with the FIR loop without another DST copy.
        for (uint32_t i = 0; i < n; ++i) {
            ink::wide::convolve(first + i);
        }
        return;
    }
#endif
    DataflowBuffer local(Local), other(Other), out(Dest);
    local.wait_front(n);
    other.wait_front(n);
    copy_init(Local);
#ifdef INK_TP_SIGNS
    if constexpr (Dest == 16) {
        sub_binary_tile_init();
    } else
#endif
    {
        add_binary_tile_init();
    }
    for (uint32_t i = 0; i < n; ++i) {
        tile_regs_acquire();
        copy_tile(Local, i, reverse);
        copy_tile(Other, i, 1 - reverse);
#ifdef INK_TP_SIGNS
        if constexpr (Dest == 16) {
            sub_binary_tile(0, 1, 0);
        } else
#endif
        {
            add_binary_tile(0, 1, 0);
        }
        tile_regs_commit();
        out.reserve_back(1);
        tile_regs_wait();
        pack_tile(0, Dest);
        tile_regs_release();
        out.push_back(1);
#ifdef INK_WIDE_CONV
        if constexpr (Dest == 17) {
            ink::wide::convolve(first + i);
        }
#endif
    }
    local.pop_front(n);
    other.pop_front(n);
}
#endif

void kernel_main() {
#ifdef COMPILE_FOR_TRISC
    const uint32_t rank = get_arg_val<uint32_t>(0);
    const uint32_t blocks = get_arg_val<uint32_t>(1);
    compute_kernel_hw_startup(0, 0, 16);
#ifdef INK_SUM_GROUP
    // CB16 is never overwritten. Local reads may advance while the
    // remote transport still pulls from the original physical address.
    DataflowBuffer signal(18);
    for (uint32_t first = 0; first < blocks; first += INK_SUM_GROUP) {
        uint32_t n = blocks - first < INK_SUM_GROUP ? blocks - first : INK_SUM_GROUP;
        pair_sum<0, 1, 16>(n, rank & 1);
        signal.reserve_back(1);
        signal.push_back(1);
        pair_sum<16, 2, 17>(n, rank >> 1, first);
    }
#else
    pair_sum<0, 1, 16>(blocks, rank & 1);
    // The paired stripe remains intact until both the local reducer and
    // the second transport RISC have consumed it. No CB16 slot is reused.
    DataflowBuffer signal(18);
    signal.reserve_back(1);
    signal.push_back(1);
    pair_sum<16, 2, 17>(blocks, rank >> 1);
#endif
#else
    constexpr auto args = TensorAccessorArgs<0>();
    [[maybe_unused]] const auto tensor = TensorAccessor(args, get_arg_val<uint32_t>(0));
    [[maybe_unused]] const uint32_t worker = get_arg_val<uint32_t>(1);
    const uint32_t blocks = get_arg_val<uint32_t>(2);
    [[maybe_unused]] const Noc noc;
#ifdef COMPILE_FOR_NCRISC
    const uint32_t slot = get_arg_val<uint32_t>(3);
    const uint32_t px = get_arg_val<uint32_t>(4), py = get_arg_val<uint32_t>(5);
    DataflowBuffer x(0), other(1), pair(2), scratch(3), signal(18);
    x.reserve_back(blocks);
    other.reserve_back(blocks);
    pair.reserve_back(blocks);
#ifndef INK_SUM_PROJECT
    for (uint32_t i = 0; i < blocks; ++i) {
        noc.async_read(tensor, x, 4096, {.page_id = i * 72 + worker}, {.offset_bytes = 4096 * i});
    }
    noc.async_read_barrier();
    x.push_back(blocks);
    Semaphore<>(0).up(noc, px, py, 1);
#endif
#ifdef INK_SUM_GROUP
    // A worker on each peer has exactly one sender on each edge.
    // Atomic increments follow their payloads on that ordered stream.
    auto* incoming = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(6));
    auto* partial = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(7));
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch.get_write_ptr());
    for (uint32_t first = 0; first < blocks; first += INK_SUM_GROUP) {
        uint32_t n = blocks - first < INK_SUM_GROUP ? blocks - first : INK_SUM_GROUP;
#ifdef INK_SUM_PROJECT
        // A single producer publishes this worker's entire immutable
        // CB0 in four-tile groups. Only expose fully written rows.
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), first + n);
        x.push_back(n);
        ready[0] = first + n;
        noc.async_write(
            scratch,
            UnicastEndpoint{},
            16,
            {},
            {.noc_x = px, .noc_y = py, .addr = scratch.get_write_ptr() + 1024 + slot * 16});
        noc.async_write_barrier();
        if (!first) {
            Semaphore<>(0).up(noc, px, py, 1);
        }
#endif
        noc_semaphore_wait_min(incoming, first + n);
        other.push_back(n);
        signal.wait_front(1);
        signal.pop_front(1);
        ready[0] = first + n;
        noc.async_write(
            scratch,
            UnicastEndpoint{},
            16,
            {},
            {.noc_x = px, .noc_y = py, .addr = scratch.get_write_ptr() + slot * 16});
        noc.async_write_barrier();
        noc_semaphore_wait_min(partial, first + n);
        pair.push_back(n);
    }
    noc_semaphore_set(incoming, 0);
    noc_semaphore_set(partial, 0);
#else
    auto receive = [&](uint32_t arg) {
        auto* count = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_arg_val<uint32_t>(arg));
        noc_semaphore_wait_min(count, blocks);
        noc_semaphore_set(count, 0);
    };
    receive(6);
    other.push_back(blocks);
    signal.wait_front(1);
    signal.pop_front(1);
    auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scratch.get_write_ptr());
    ready[0] = 1;
    noc.async_write(
        scratch, UnicastEndpoint{}, 16, {}, {.noc_x = px, .noc_y = py, .addr = scratch.get_write_ptr() + slot * 16});
    noc.async_write_barrier();
    receive(7);
    pair.push_back(blocks);
#endif
    noc.async_atomic_barrier();
#elif defined(INK_WIDE_CONV)
    ink::wide::write_rows(tensor, worker, blocks);
#else
    DataflowBuffer result(17);
    for (uint32_t i = 0; i < blocks; ++i) {
        result.wait_front(1);
        noc.async_write(result, tensor, 4096, {}, {.page_id = i * 72 + worker});
        noc.async_write_barrier();
        result.pop_front(1);
    }
#endif
#endif
}
