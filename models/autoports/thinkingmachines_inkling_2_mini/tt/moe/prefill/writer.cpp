// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../writer.hpp"
#include "api/tensor/noc_traits.h"
#include "layout.hpp"

namespace ink::moe::prefill {
using Schedule = volatile tt_l1_ptr Plan*;

inline void make_plan(Words records, Schedule plan, uint32_t rows, Words count, Words cursor) {
    for (uint32_t e = 0; e < 128; ++e) {
        count[e] = 0;
    }
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t e = records[i * 16 + j];
            count[e] = count[e] + 1;
        }
    }
    uint32_t blocks = 0;
    for (uint32_t e = 0; e < 128; ++e) {
        cursor[e] = blocks * 32;
        const uint32_t n = count[e];
        for (uint32_t start = 0; start < n; start += 32) {
            plan->expert[blocks] = e;
            plan->length[blocks++] = n - start >= 32 ? 32 : n - start;
        }
    }
    while (blocks % 8) {
        plan->expert[blocks] = 0;
        plan->length[blocks++] = 0;
    }
    plan->waves = blocks / 8;
    for (uint32_t i = 0; i < rows; ++i) {
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t e = records[i * 16 + j];
            const uint32_t pos = cursor[e];
            plan->items[pos / 32][pos % 32].token = i;
            plan->items[pos / 32][pos % 32].weight = records[i * 16 + j + 8];
            cursor[e] = pos + 1;
        }
    }
}
}  // namespace ink::moe::prefill

void kernel_main() {
    using namespace ink::moe;
    using namespace ink::moe::prefill;
    constexpr auto a = TensorAccessorArgs<0>();
    constexpr auto b = TensorAccessorArgs<a.next_compile_time_args_offset()>();
    const auto x = TensorAccessor(a, get_arg_val<uint32_t>(0));
    const auto out = TensorAccessor(b, get_arg_val<uint32_t>(1));
    const uint32_t worker = get_arg_val<uint32_t>(2);
    const uint32_t rows = get_arg_val<uint32_t>(3);
    const uint32_t blocks = (rows + 31) / 32;
    const Noc noc;
    Semaphore<> epoch(6), arrivals(7);
    DataflowBuffer stripe(6), dense(7), output(16), scratch(42), scores(44), scales(45), source(46), gathered(47),
        meta(50);
    const auto storage = reinterpret_cast<Words>(scratch.get_write_ptr());
    auto column = [](uint32_t i) { return i % 9 + (i % 9 >= 7 ? 2 : 0); };
    const uint32_t x0 = my_x[0] - column(worker);
    const uint32_t y0 = my_y[0] - worker / 9;
    constexpr bool reverse = noc_index != 0;
    const uint32_t sy = reverse ? y0 + 7 : y0;
    const uint32_t ey = reverse ? y0 : y0 + 7;
    auto release = [&](uint32_t value) {
        epoch.set(value);
        epoch.set_multicast<NocOptions::MCAST_INCL_SRC>(noc, reverse ? x0 + 6 : x0, sy, reverse ? x0 : x0 + 6, ey, 56);
        epoch.set_multicast(noc, reverse ? x0 + 10 : x0 + 9, sy, reverse ? x0 + 9 : x0 + 10, ey, 16);
        noc.async_write_barrier();
    };

    auto barrier = [&](uint32_t step) {
        arrivals.up(noc, x0, y0, 1);
        if (worker == 0) {
            arrivals.wait_min(72 * step);
            release(1 + step);
        } else {
            epoch.wait_min(1 + step);
        }
    };

    const uint32_t stripe_addr = stripe.get_write_ptr();
    if (worker < blocks) {
        stripe.reserve_back(72);
        for (uint32_t row = 0; row < 32; ++row) {
            noc.async_read(x, stripe, 4608, {.page_id = worker * 32 + row}, {.offset_bytes = 4608 * row});
        }
        noc.async_read_barrier();
        stripe.push_back(72);
    }
    // The output is written directly by TRISC2 after it sees the schedule.
    noc.async_write_zeros(output, blocks * 4096);
    noc.write_zeros_l1_barrier();
    meta.reserve_back(plan_pages);
    const auto plan = reinterpret_cast<Schedule>(meta.get_write_ptr());
    if (worker < blocks) {
        scores.wait_front(8);
        const auto logits = reinterpret_cast<Words>(scores.get_read_ptr());
        const uint32_t remaining = rows - worker * 32;
        for (uint32_t i = 0; i < 32 && i < remaining; ++i) {
            for (uint32_t col = 0; col < 4; ++col) {
                for (uint32_t half = 0; half < 2; ++half) {
                    const uint32_t src = col * 2048 + (i / 16) * 512 + half * 256 + (i % 16) * 16;
                    const uint32_t dst = col * 32 + half * 16;
#pragma GCC unroll 16
                    for (uint32_t j = 0; j < 16; ++j) {
                        storage[dst + j] = logits[src + j];
                        storage[128 + dst + j] = logits[src + 1024 + j];
                    }
                }
            }
            route(storage, storage + 256 + 16 * i);
        }
        scores.pop_front(8);
#ifdef INK_MOE_RECORDS
        constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
        const auto debug = TensorAccessor(c, get_arg_val<uint32_t>(4));
        noc.async_write(scratch, debug, 2048, {.offset_bytes = 1024}, {.page_id = worker});
#endif
        // CB47 is scratch until the schedule is published. Reuse it for
        // the 72 gathered activation tiles after dispatch.
        noc.async_write(
            scratch,
            UnicastEndpoint{},
            2048,
            {.offset_bytes = 1024},
            {.noc_x = x0, .noc_y = y0, .addr = gathered.get_write_ptr() + worker * 2048});
        noc.async_write_barrier();
    }
    arrivals.up(noc, x0, y0, 1);
    if (worker == 0) {
        arrivals.wait_min(72);
        make_plan(reinterpret_cast<Words>(gathered.get_write_ptr()), plan, rows, storage, storage + 128);
        const uint32_t bytes = 5184 + 2048 * plan->waves;
        auto broadcast = [&](uint32_t left, uint32_t right, uint32_t peers) {
            noc.async_write_multicast(
                meta,
                MulticastEndpoint{},
                bytes,
                peers,
                {},
                {.noc_x_start = reverse ? right : left,
                 .noc_y_start = sy,
                 .noc_x_end = reverse ? left : right,
                 .noc_y_end = ey,
                 .addr = meta.get_write_ptr()});
        };
        broadcast(x0, x0 + 6, 55);
        broadcast(x0 + 9, x0 + 10, 16);
        noc.async_write_barrier();
        release(2);
    } else {
        epoch.wait_min(2);
    }
    const uint32_t waves = plan->waves;
    meta.push_back(plan_pages);
    for (uint32_t wave = 0; wave < waves; ++wave) {
        const uint32_t slot = wave * 8 + worker / 9;
        const uint32_t length = plan->length[slot];
        dense.reserve_back(72);
        if (length < 32) {
            noc.async_write_zeros(dense, (32 - length) * 4608, {.offset_bytes = length * 4608});
            noc.write_zeros_l1_barrier();
        }
        for (uint32_t i = 0; i < length; ++i) {
            const uint32_t token = plan->items[slot][i].token;
            noc.async_read(
                UnicastEndpoint{},
                dense,
                4608,
                {.noc_x = x0 + column(token / 32),
                 .noc_y = y0 + token / 288,
                 .addr = stripe_addr + (token % 32) * 4608},
                {.offset_bytes = i * 4608});
        }
        noc.async_read_barrier();
        dense.push_back(72);
        scales.reserve_back(1);
        const auto tile = reinterpret_cast<Words>(scales.get_write_ptr());
        for (uint32_t i = 0; i < 32; ++i) {
            const uint32_t value = i < length ? plan->items[slot][i].weight : 0;
            const uint32_t offset = (i / 16) * 512 + (i % 16) * 16;
#pragma GCC unroll 16
            for (uint32_t j = 0; j < 16; ++j) {
                tile[offset + j] = value;
                tile[offset + j + 256] = value;
            }
        }
        scales.push_back(1);
        // All writers reserve a receive slot before any worker sends.
        // A slow reader can still stream projection weights in parallel.
        gathered.reserve_back(72);
        barrier(2 + 2 * wave);
        source.wait_front(1);
        auto send = [&](uint32_t left, uint32_t right, uint32_t peers, bool local) {
            const auto target = noc_dst_args_mcast_t<DataflowBuffer>{
                .noc_x_start = reverse ? right : left,
                .noc_y_start = sy,
                .noc_x_end = reverse ? left : right,
                .noc_y_end = ey,
                .offset_bytes = worker * 2048};
            if (local) {
                noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(source, gathered, 2048, peers, {}, target);
            } else {
                noc.async_write_multicast(source, gathered, 2048, peers, {}, target);
            }
        };
        send(x0, x0 + 6, 56, worker % 9 < 7);
        send(x0 + 9, x0 + 10, 16, worker % 9 >= 7);
        noc.async_write_barrier();
        barrier(3 + 2 * wave);
        gathered.push_back(72);
        source.pop_front(1);
    }
    output.wait_front(blocks);
    for (uint32_t i = 0; i < blocks; ++i) {
        noc.async_write(output, out, 4096, {.offset_bytes = i * 4096}, {.page_id = i * 72 + worker});
    }
    noc.async_write_barrier();
    output.pop_front(blocks);
    noc.async_atomic_barrier();
}
