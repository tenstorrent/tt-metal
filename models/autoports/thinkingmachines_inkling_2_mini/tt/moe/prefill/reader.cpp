// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../../kernels/stream.hpp"
#include "api/semaphore.h"
#include "layout.hpp"
#ifdef INK_MOE_TEAM
#include "team/reader.hpp"
#ifdef INK_MOE_ROUTER_BANK
#include "team/router_bank.hpp"
#endif
#ifdef INK_MOE_DUAL_ROUTE
#include "team/select.hpp"
#endif
#elif defined(INK_MOE_RESIDENT)
#include "long/reader.hpp"
#endif

#ifdef INK_MOE_REUSE_PAIR
// If adjacent rows of the worker grid process the same expert, load
// each 32-channel stripe once and broadcast down that worker column.
template <typename Tensor>
inline void shared_pair(
    const Tensor& pair, uint32_t base, uint32_t x, uint32_t first, uint32_t last, [[maybe_unused]] uint32_t wave) {
    constexpr uint32_t chunk = 16;
    const uint32_t peers = last - first;
    const Noc noc;
    Semaphore<> ready(3), sent(4);
    DataflowBuffer buf(1);
    for (uint32_t offset = 0; offset < 144; offset += chunk) {
        buf.reserve_back(chunk);
        if (my_y[0] == first) {
            for (uint32_t i = 0; i < chunk; ++i) {
                noc.async_read(pair, buf, 2048, {.page_id = base + offset + i}, {.offset_bytes = i * 2048});
            }
            noc.async_read_barrier();
            ready.wait_min(peers);
            ready.set(0);
            // CB1 is still being produced. The source address must follow
            // the reserved chunk, even when the consumer trails by a chunk.
            const auto reserved = buf.get_write_ptr();
            if (peers == 1) {
                noc.async_write(
                    UnicastEndpoint{},
                    UnicastEndpoint{},
                    chunk * 2048,
                    {.addr = reserved},
                    {.noc_x = x, .noc_y = last, .addr = reserved});
                noc.async_write_barrier();
                sent.up(noc, x, last, 1);
            } else {
                const uint32_t y_start = noc_index == 0 ? first + 1 : last;
                const uint32_t y_end = noc_index == 0 ? last : first + 1;
                noc.async_write_multicast(
                    UnicastEndpoint{},
                    MulticastEndpoint{},
                    chunk * 2048,
                    peers,
                    {.addr = reserved},
                    {.noc_x_start = x,
                     .noc_y_start = y_start,
                     .noc_x_end = x,
                     .noc_y_end = y_end,
                     .addr = buf.get_write_ptr()});
                noc.async_write_barrier();
                sent.set(1);
                sent.set_multicast(noc, x, y_start, x, y_end, peers);
                noc.async_write_barrier();
                sent.set(0);
            }
        } else {
            ready.up(noc, x, first, 1);
            sent.wait_min(1);
            sent.set(0);
        }
        buf.push_back(chunk);
    }
}
#endif

void kernel_main() {
    auto mark = []([[maybe_unused]] uint32_t i) {
#ifdef INK_MOE_TIMES
        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(DataflowBuffer(53).get_write_ptr())[i] = get_timestamp_32b();
#endif
    };
    mark(0);
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto d = TensorAccessorArgs<c.next_compile_time_args_offset()>();
    const auto router = TensorAccessor(a, get_arg_val<uint32_t>(0));
    const auto bias = TensorAccessor(b, get_arg_val<uint32_t>(1));
    const auto pair = TensorAccessor(c, get_arg_val<uint32_t>(2));
    [[maybe_unused]] const auto down = TensorAccessor(d, get_arg_val<uint32_t>(3));
    const uint32_t worker = get_arg_val<uint32_t>(4);
    const uint32_t rows = get_arg_val<uint32_t>(5);
    const Noc noc;
#ifdef INK_MOE_ROUTER_BANK
    const ink::moe::prefill::RouterBank bank{worker};
    bank.stage(router);
#endif
    using ink::moe::prefill::router_burst;
    using ink::moe::prefill::router_columns;
    using ink::moe::prefill::router_parts;
    using ink::moe::prefill::router_rows;
    using ink::moe::prefill::router_step;
    using ink::moe::prefill::router_weights;
    for (uint32_t part = 0; part < router_rows && worker / router_parts * router_rows + part < rows;
         part += router_step) {
        DataflowBuffer bias_tile(43);
        const uint32_t first_col = (worker % router_parts) * router_columns;
#ifdef INK_MOE_FOLD_STAGGER
        for (uint32_t i = first_col; i < first_col + router_columns; ++i) {
            const auto col = ink::moe::prefill::shift_column(worker, i);
#else
        for (uint32_t col = first_col; col < first_col + router_columns; ++col) {
#endif
            bias_tile.reserve_back(1);
            noc.async_read(bias, bias_tile, 4096, {.page_id = col}, {});
            noc.async_read_barrier();
            bias_tile.push_back(1);
#ifdef INK_MOE_ROUTER_BANK
            bank.feed(col);
#elif defined(INK_ROUTE_PLANES)
            ink::stream<router_weights, 72 * INK_ROUTE_PLANES, router_burst>(router, col * 72 * INK_ROUTE_PLANES);
#else
            ink::stream<router_weights, 72, router_burst>(router, col * 72);
#endif
        }
    }
#ifdef INK_MOE_OUTER
#ifdef INK_MOE_DUAL_ROUTE
    if (worker * 32 < rows) {
        ink::moe::prefill::resident::select_half<true>(rows - worker * 32);
    }
#endif
    DataflowBuffer factors(52);
    factors.reserve_back(1);
    noc.async_read(TensorAccessor(b, get_arg_val<uint32_t>(6)), factors, 1024, {.page_id = 0}, {.offset_bytes = 2048});
    noc.async_read_barrier();
#endif
    mark(1);
#ifdef INK_MOE_RESIDENT
    ink::moe::prefill::resident::read(worker, pair, down, factors, mark);
#else
    Semaphore<>(6).wait_min(2);
    const auto plan = reinterpret_cast<volatile tt_l1_ptr ink::moe::prefill::Plan*>(DataflowBuffer(50).get_read_ptr());
    const uint32_t waves = plan->waves;
#ifdef INK_MOE_OUTER
    auto* pairs = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(factors.get_write_ptr());
    for (uint32_t i = 0; i < waves; ++i) {
        const uint32_t expert = plan->expert[i * 8 + worker / 9];
        pairs[2 * i] = pairs[512 + 2 * expert];
        pairs[2 * i + 1] = pairs[513 + 2 * expert];
#ifdef INK_MOE_REUSE_DOWN
        // Mark the last use of each down stripe within this wave.
        uint32_t retire = 1u << 7;
        for (uint32_t k = 0; k < 7; ++k) {
            const uint32_t slot = 8 * i + k;
            if (plan->expert[slot] != plan->expert[slot + 1]) {
                retire |= 1u << k;
            }
        }
        pairs[768 + i] = retire;
#endif
    }
    factors.push_back(1);
#endif
    [[maybe_unused]] DataflowBuffer weights(48);
    for (uint32_t wave = 0; wave < waves; ++wave) {
        mark(16 + wave * 7);
        const uint32_t slot = wave * 8 + worker / 9;
        const uint32_t expert = plan->expert[slot];
        const uint32_t base = (expert * 9 + worker % 9) * 144;
#ifdef INK_MOE_REUSE_PAIR
        // The previous activation barrier retires all previous column
        // groups before a new group can post to a reused semaphore.
#ifndef INK_MOE_LOOKAHEAD
        Semaphore<>(6).wait_min(2 + wave);
#endif
        uint32_t first = slot, last = slot;
        while (first > wave * 8 && plan->expert[first - 1] == expert) {
            --first;
        }
        while (last < wave * 8 + 7 && plan->expert[last + 1] == expert) {
            ++last;
        }
        if (first != last) {
#ifdef INK_MOE_LOOKAHEAD
            // Singleton groups need only local CB space. A shared group
            // still waits for retirement of all earlier semaphore users.
            Semaphore<>(6).wait_min(2 + wave);
#endif
            const uint32_t y0 = my_y[0] - worker / 9;
            shared_pair(pair, base, my_x[0], y0 + first % 8, y0 + last % 8, wave);
        } else
#endif
        {
#ifdef INK_MOE_DUAL_WEIGHT
            ink::stream<1, 144, 16>(pair, base);
#else
            ink::stream<1, 144, 8>(pair, base);
#endif
        }
        mark(17 + wave * 7);
#ifndef INK_MOE_DUAL_WEIGHT
        for (uint32_t col = wave * 8; col < wave * 8 + 8; ++col) {
#ifdef INK_MOE_REUSE_DOWN
            if (col != wave * 8 && plan->expert[col] == plan->expert[col - 1]) {
                continue;
            }
#endif
            const uint32_t start = (plan->expert[col] * 72 + worker) * 9;
            weights.reserve_back(9);
            for (uint32_t j = 0; j < 9; ++j) {
                noc.async_read(down, weights, 2048, {.page_id = start + j}, {.offset_bytes = 2048 * j});
            }
            noc.async_read_barrier();
            weights.push_back(9);
        }
        mark(18 + wave * 7);
#endif
    }
#ifdef INK_MOE_REUSE_PAIR
    noc.async_atomic_barrier();
#endif
#endif
}
