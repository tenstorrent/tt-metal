// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#include "../writer.hpp"
#include "api/tensor/noc_traits.h"
#include "layout.hpp"
#ifdef INK_MOE_TEAM
#include "team/writer.hpp"
#ifdef INK_MOE_SHORT_COLUMNS
#include "team/route_short.hpp"
#endif
#ifdef INK_MOE_DUAL_ROUTE
#include "team/select.hpp"
#endif
#elif defined(INK_MOE_RESIDENT)
#include "long/writer.hpp"
#endif

namespace ink::moe::prefill {
#ifdef INK_MOE_PACKED
using Schedule = volatile tt_l1_ptr resident::Full*;
#else
using Schedule = volatile tt_l1_ptr Plan*;
#endif

inline void assign_blocks(Schedule plan, Words count, Words cursor) {
    uint32_t blocks = 0;
    for (uint32_t e = 0; e < 128; ++e) {
        cursor[e] = blocks * group_size;
        const uint32_t n = count[e];
        for (uint32_t start = 0; start < n; start += group_size) {
            plan->expert[blocks] = e;
            plan->length[blocks++] = n - start >= group_size ? group_size : n - start;
        }
    }
    while (blocks % 8) {
#if defined(INK_MOE_PACKED) || defined(INK_MOE_PAD_LAST)
        plan->expert[blocks] = plan->expert[blocks - 1];
#else
        plan->expert[blocks] = 0;
#endif
        plan->length[blocks++] = 0;
    }
    plan->waves = blocks / 8;
}

#ifndef INK_MOE_PACKED
#ifdef INK_MOE_COUNT8
// One token's eight selected experts are distinct. Move all
// independent L1 loads ahead of the dependent stores.
inline void claim_routes(Words token, Words cursor, uint32_t (&positions)[8]) {
    uint32_t ids[8];
#pragma GCC unroll 8
    for (uint32_t j = 0; j < 8; ++j) {
        ids[j] = token[j];
    }
#pragma GCC unroll 8
    for (uint32_t j = 0; j < 8; ++j) {
        positions[j] = cursor[ids[j]];
    }
#pragma GCC unroll 8
    for (uint32_t j = 0; j < 8; ++j) {
        cursor[ids[j]] = positions[j] + 1;
    }
}
#endif

inline void make_plan(Words records, Schedule plan, uint32_t rows, Words count, Words cursor) {
    for (uint32_t e = 0; e < 128; ++e) {
        count[e] = 0;
    }
    for (uint32_t i = 0; i < rows; ++i) {
#ifdef INK_MOE_COUNT8
        uint32_t starts[8];
        claim_routes(records + i * 16, count, starts);
#else
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t e = records[i * 16 + j];
            count[e] = count[e] + 1;
        }
#endif
    }
    assign_blocks(plan, count, cursor);
    for (uint32_t i = 0; i < rows; ++i) {
#ifdef INK_MOE_COUNT8
        uint32_t starts[8];
        claim_routes(records + i * 16, cursor, starts);
#pragma GCC unroll 8
        for (uint32_t j = 0; j < 8; ++j) {
            auto& item = plan->items[starts[j] / group_size][starts[j] % group_size];
            item.token = i;
            item.weight = records[i * 16 + 8 + j];
        }
#else
        for (uint32_t j = 0; j < 8; ++j) {
            const uint32_t e = records[i * 16 + j];
            const uint32_t pos = cursor[e];
            plan->items[pos / group_size][pos % group_size].token = i;
            plan->items[pos / group_size][pos % group_size].weight = records[i * 16 + j + 8];
            cursor[e] = pos + 1;
        }
#endif
    }
}
#endif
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
#ifdef INK_MOE_DUAL_WEIGHT
#ifdef INK_MOE_LOW_X
    constexpr uint32_t extra_input = 1;
#else
    constexpr uint32_t extra_input = 0;
#endif
#ifdef INK_MOE_RECORDS
    constexpr auto dbg = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    constexpr auto w2 = TensorAccessorArgs<dbg.next_compile_time_args_offset()>();
    const auto down = TensorAccessor(w2, get_arg_val<uint32_t>(5 + extra_input));
#else
    constexpr auto w2 = TensorAccessorArgs<b.next_compile_time_args_offset()>();
    const auto down = TensorAccessor(w2, get_arg_val<uint32_t>(4 + extra_input));
#endif
    DataflowBuffer weights(48);
#endif
    const Noc noc;
#ifndef INK_MOE_TEAM
    Semaphore<> epoch(6), arrivals(7);
#endif
    DataflowBuffer dense(7), output(16), scratch(42), scores(44), scales(45), source(46), gathered(47), meta(50);
    auto mark = []([[maybe_unused]] uint32_t i) {
#ifdef INK_MOE_TIMES
        reinterpret_cast<Words>(DataflowBuffer(53).get_write_ptr())[i] = get_timestamp_32b();
#endif
    };
    mark(2);
    const auto storage = reinterpret_cast<Words>(scratch.get_write_ptr());
#ifdef INK_MOE_TEAM
    const uint32_t x0 = resident::xy(0) & 255;
    const uint32_t y0 = resident::xy(0) >> 8;
#else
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
#endif

#ifdef INK_MOE_LOW_X
#ifdef INK_MOE_RECORDS
    constexpr uint32_t low_index = 5;
#else
    constexpr uint32_t low_index = 4;
#endif
    const auto low = TensorAccessor(a, get_arg_val<uint32_t>(low_index));
#endif
#if !defined(INK_MOE_LOW_X) && !defined(INK_MOE_LOW_A)
#ifdef INK_MOE_SHARE_INPUT
    DataflowBuffer stripe(7);
#else
    DataflowBuffer stripe(6);
    const uint32_t stripe_addr = stripe.get_write_ptr();
#endif
    if (worker < blocks) {
        stripe.reserve_back(72);
        for (uint32_t row = 0; row < 32; ++row) {
            noc.async_read(x, stripe, 4608, {.page_id = worker * 32 + row}, {.offset_bytes = 4608 * row});
        }
        noc.async_read_barrier();
        stripe.push_back(72);
    }
#endif
    DataflowBuffer dispatch(47);
#ifdef INK_MOE_SCATTER_INPUT
    DataflowBuffer(6).reserve_back(resident::x_pages);
#elif defined(INK_MOE_RESIDENT)
    resident::cache_input(worker, rows, x, low);
#else
    // The output is written directly by TRISC2 after it sees the schedule.
    noc.async_write_zeros(output, terms * blocks * 4096);
    noc.write_zeros_l1_barrier();
#endif
    [[maybe_unused]] const auto relay_addr = scores.get_write_ptr();
    meta.reserve_back(plan_pages);
    const auto plan = reinterpret_cast<Schedule>(meta.get_write_ptr());
#ifdef INK_MOE_ROUTE_GROUP
    // Each router group projects one tile row. Distribute its
    // scalar top-k work over 64 workers for shorter prompts.
    constexpr uint32_t prior_arrivals = 72;
    constexpr uint32_t owned = INK_MOE_ROUTE_GROUP;
    const uint32_t router_group = worker / router_parts;
    if (router_group * router_rows < rows) {
#if defined(INK_MOE_LOW_X) || defined(INK_MOE_LOW_A)
        dense.reserve_back(72);
        for (uint32_t row = 0; row < 16; ++row) {
            const uint32_t token = router_group * 16 + row;
            noc.async_read(x, dense, 4608, {.page_id = token}, {.offset_bytes = 4608 * row});
#ifdef INK_MOE_LOW_X
            noc.async_read(low, dense, 4608, {.page_id = token}, {.offset_bytes = 4608 * (16 + row)});
#endif
        }
        noc.async_read_barrier();
        dense.push_back(72);
#endif
        scores.wait_front(2 * router_columns);
    }
    arrivals.up(noc, x0, y0, 1);
    if (worker == 0) {
        arrivals.wait_min(72);
        release(1);
    } else {
        epoch.wait_min(1);
    }
    const uint32_t first_token = worker * owned;
    if (first_token < rows) {
        const uint32_t count = rows - first_token < owned ? rows - first_token : owned;
#ifndef INK_MOE_ROUTE_QUARTERS
        const uint32_t sx = x0 + column(first_token / router_rows);
        const uint32_t sy_peer = y0 + first_token / (9 * router_rows);
#endif
        for (uint32_t start = 0; start < count; start += 2) {
            for (uint32_t r = 0; r < 2; ++r) {
                const uint32_t i = (first_token + start + r) % router_rows;
                for (uint32_t col = 0; col < 4; ++col) {
#ifdef INK_MOE_ROUTE_QUARTERS
                    const uint32_t owner = first_token / router_rows * 4 + col;
                    const uint32_t sx = x0 + column(owner);
                    const uint32_t sy_peer = y0 + owner / 9;
#endif
                    for (uint32_t b = 0; b < 2; ++b) {
                        for (uint32_t half = 0; half < 2; ++half) {
                            const uint32_t src =
                                (col % router_columns * 2 + b) * 4096 + (i / 16) * 2048 + half * 1024 + (i % 16) * 64;
                            noc.async_read(
                                UnicastEndpoint{},
                                scratch,
                                64,
                                {.noc_x = sx, .noc_y = sy_peer, .addr = scores.get_read_ptr() + src},
                                {.offset_bytes = r * 1024 + b * 512 + col * 128 + half * 64});
                        }
                    }
                }
            }
            noc.async_read_barrier();
            for (uint32_t r = 0; r < 2 && start + r < count; ++r) {
                route(storage + r * 256, storage + 512 + 16 * (start + r));
            }
        }
#ifdef INK_MOE_RECORDS
        constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
        const auto debug = TensorAccessor(c, get_arg_val<uint32_t>(4));
        noc.async_write(
            scratch,
            debug,
            64 * count,
            {.offset_bytes = 2048},
            {.page_id = first_token / 32, .offset_bytes = 64 * (first_token % 32)});
#endif
        noc.async_write(
            scratch,
            UnicastEndpoint{},
            64 * count,
            {.offset_bytes = 2048},
            {.noc_x = x0, .noc_y = y0, .addr = dispatch.get_write_ptr() + first_token * 64});
        noc.async_write_barrier();
    }
    if (router_group * router_rows < rows) {
        scores.pop_front(2 * router_columns);
    }
#else
#ifdef INK_MOE_PARALLEL
    constexpr uint32_t prior_arrivals = 72;
#else
    constexpr uint32_t prior_arrivals = 0;
#endif
#ifdef INK_MOE_SHORT_COLUMNS
    resident::route_short(worker, rows, x, low);
#endif
    if (worker < blocks) {
        const uint32_t remaining = rows - worker * 32;
#ifndef INK_MOE_SHORT_COLUMNS
        for (uint32_t part = 0; part < 32 && part < remaining; part += router_step) {
#ifdef INK_MOE_ROUTER_PAIR
            resident::paired_input(worker, rows, dense, x, low);
            scores.wait_front(16);
#else
#if defined(INK_MOE_LOW_X) || defined(INK_MOE_LOW_A)
            dense.reserve_back(72);
            for (uint32_t row = 0; row < 16; ++row) {
                uint32_t token = worker * 32 + part + row;
                noc.async_read(x, dense, 4608, {.page_id = token}, {.offset_bytes = 4608 * row});
#ifdef INK_MOE_LOW_X
                noc.async_read(low, dense, 4608, {.page_id = token}, {.offset_bytes = 4608 * (16 + row)});
#endif
            }
            noc.async_read_barrier();
            dense.push_back(72);
#endif
            scores.wait_front(8);
#endif
#ifdef INK_MOE_DUAL_ROUTE
            resident::select_half<false>(remaining);
#else
            const auto logits = reinterpret_cast<Words>(scores.get_read_ptr());
            for (uint32_t i = 0; i < router_step && part + i < remaining; ++i) {
                for (uint32_t col = 0; col < 4; ++col) {
                    for (uint32_t half = 0; half < 2; ++half) {
#ifdef INK_MOE_FOLD_STAGGER
                        static_assert(router_step == 16, "Staggered column stores require 16 rows");
                        const uint32_t src = stored_column(worker, col) * 2048 + half * 256 + (i % 16) * 16;
#elif defined(INK_MOE_ROUTER_PAIR)
                        const uint32_t src = (2 * col + i / 16) * 2048 + half * 256 + (i % 16) * 16;
#else
                        const uint32_t src = col * 2048 + (i / 16) * 512 + half * 256 + (i % 16) * 16;
#endif
                        const uint32_t dst = col * 32 + half * 16;
#pragma GCC unroll 16
                        for (uint32_t j = 0; j < 16; ++j) {
                            storage[dst + j] = logits[src + j];
                            storage[128 + dst + j] = logits[src + 1024 + j];
                        }
                    }
                }
                route(storage, storage + 256 + 16 * (part + i));
            }
#endif
#ifdef INK_MOE_ROUTER_PAIR
            scores.pop_front(16);
#else
            scores.pop_front(8);
#endif
        }
#endif
#ifdef INK_MOE_RECORDS
        constexpr auto c = TensorAccessorArgs<b.next_compile_time_args_offset()>();
        const auto debug = TensorAccessor(c, get_arg_val<uint32_t>(4));
        noc.async_write(scratch, debug, 2048, {.offset_bytes = 1024}, {.page_id = worker});
#endif
#ifdef INK_MOE_PARALLEL
        for (uint32_t e = 0; e < 128; ++e) {
            storage[e] = 0;
        }
        for (uint32_t i = 0; i < 32 && i < remaining; ++i) {
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t expert = storage[256 + 16 * i + j];
                storage[expert] = storage[expert] + 1;
            }
        }
        // Keep the per-token records local. The coordinator needs just
        // 128 counts per worker to compute the output ranges.
        noc.async_write(
            scratch,
            UnicastEndpoint{},
            512,
            {},
            {.noc_x = x0, .noc_y = y0, .addr = dispatch.get_write_ptr() + worker * 512});
#else
        // CB47 is scratch until the schedule is published. Reuse it for
        // the 72 gathered activation tiles after dispatch.
        noc.async_write(
            scratch,
            UnicastEndpoint{},
            2048,
            {.offset_bytes = 1024},
            {.noc_x = x0, .noc_y = y0, .addr = dispatch.get_write_ptr() + worker * 2048});
#endif
        noc.async_write_barrier();
    }
#endif
    mark(3);
#ifdef INK_MOE_TEAM
    [[maybe_unused]] const uint32_t waves = resident::write(worker, rows, blocks, plan, storage, mark);
    constexpr uint32_t out_pages = resident::output_pages;
#else
#ifdef INK_MOE_PARALLEL
    const auto prefixes = reinterpret_cast<Words>(dispatch.get_write_ptr());
    const auto bases = prefixes + blocks * 128;
    arrivals.up(noc, x0, y0, 1);
    if (worker == 0) {
        arrivals.wait_min(72);
        for (uint32_t e = 0; e < 128; ++e) {
            storage[e] = 0;
        }
        for (uint32_t b = 0; b < blocks; ++b) {
            const auto values = prefixes + 128 * b;
#pragma GCC unroll 8
            for (uint32_t e = 0; e < 128; ++e) {
                const uint32_t prefix = storage[e];
                storage[e] = prefix + values[e];
                values[e] = prefix;
            }
        }
        assign_blocks(plan, storage, bases);
        auto publish = [&](uint32_t left, uint32_t right, uint32_t peers) {
            noc.async_write_multicast(
                dispatch,
                MulticastEndpoint{},
                512 * (blocks + 1),
                peers,
                {},
                {.noc_x_start = reverse ? right : left,
                 .noc_y_start = sy,
                 .noc_x_end = reverse ? left : right,
                 .noc_y_end = ey,
                 .addr = dispatch.get_write_ptr()});
        };
        publish(x0, x0 + 6, 55);
        publish(x0 + 9, x0 + 10, 16);
        noc.async_write_barrier();
        release(1);
    } else {
        epoch.wait_min(1);
    }
    if (worker < blocks) {
        for (uint32_t e = 0; e < 128; ++e) {
            storage[e] = bases[e] + prefixes[worker * 128 + e];
        }
        for (uint32_t i = 0; i < 32 && worker * 32 + i < rows; ++i) {
            for (uint32_t j = 0; j < 8; ++j) {
                const uint32_t expert = storage[256 + 16 * i + j];
                const uint32_t pos = storage[expert];
                storage[expert] = pos + 1;
#ifdef INK_MOE_PACKED
                // Send each entry to its identical offset in the coordinator. Every worker
                // needs all token IDs but only a local span of weights.
                auto publish = [&](auto& entry, uint32_t value) {
                    entry = value;
                    if (worker != 0) {
                        const auto addr = reinterpret_cast<uint32_t>(&entry);
                        noc.async_write(
                            UnicastEndpoint{},
                            UnicastEndpoint{},
                            sizeof(entry),
                            {.addr = addr},
                            {.noc_x = x0, .noc_y = y0, .addr = addr});
                    }
                };
                publish(plan->token[pos / group_size][pos % group_size], worker * 32 + i);
                publish(plan->weight[pos / group_size][pos % group_size], storage[256 + 16 * i + j + 8]);
#else
                auto& entry = plan->items[pos / group_size][pos % group_size];
                entry.token = worker * 32 + i;
                entry.weight = storage[256 + 16 * i + j + 8];
                // Same offset on both workers. Each assignment has a
                // disjoint 8-byte destination, including the final block.
                if (worker != 0) {
                    const auto addr = reinterpret_cast<uint32_t>(&entry);
                    noc.async_write(
                        UnicastEndpoint{},
                        UnicastEndpoint{},
                        sizeof(Entry),
                        {.addr = addr},
                        {.noc_x = x0, .noc_y = y0, .addr = addr});
                }
#endif
            }
        }
        noc.async_write_barrier();
    }
#endif
    arrivals.up(noc, x0, y0, 1);
    if (worker == 0) {
        arrivals.wait_min(prior_arrivals + 72);
#ifndef INK_MOE_PARALLEL
        make_plan(reinterpret_cast<Words>(dispatch.get_write_ptr()), plan, rows, storage, storage + 128);
#endif
#ifdef INK_MOE_PACKED
        const uint32_t bytes = resident::header_bytes + 8 * resident::token_bytes * plan->waves;
#else
        constexpr uint32_t header = 64 + 8 * capacity;
        const uint32_t bytes = header + 8 * sizeof(Entry) * group_size * plan->waves;
#endif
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
    [[maybe_unused]] const uint32_t waves = plan->waves;
#ifdef INK_MOE_RESIDENT
    mark(4);
    resident::write(worker, blocks, x0, y0, plan, release, mark);
    constexpr uint32_t out_pages = resident::output_pages;
#else
    meta.push_back(plan_pages);
    mark(4);
    for (uint32_t wave = 0; wave < waves; ++wave) {
        const uint32_t slot = wave * 8 + worker / 9;
        const uint32_t total = plan->length[slot];
        for (uint32_t part = 0; part < input_tiles; ++part) {
            auto& raw_slab = dense;
            const uint32_t left = total > (part % row_tiles) * 32 ? total - (part % row_tiles) * 32 : 0;
            const uint32_t length = left < active_rows ? left : active_rows;
            raw_slab.reserve_back(72);
            if (length < active_rows) {
                noc.async_write_zeros(raw_slab, (active_rows - length) * 4608, {.offset_bytes = length * 4608});
#ifdef INK_MOE_LOW_X
                noc.async_write_zeros(raw_slab, (active_rows - length) * 4608, {.offset_bytes = (16 + length) * 4608});
#endif
                noc.write_zeros_l1_barrier();
            }
#ifdef INK_MOE_SHARE_INPUT
            // Each row's nine workers use the same tokens. Partition those
            // tokens, then broadcast to both contiguous pieces of the row.
            const uint32_t col = worker % 9;
            const uint32_t first = length * col / 9;
            const uint32_t last = length * (col + 1) / 9;
#else
            const uint32_t first = 0;
            const uint32_t last = length;
#endif
            for (uint32_t i = first; i < last; ++i) {
                const uint32_t token = plan->items[slot][(part % row_tiles) * 32 + i].token;
#if defined(INK_MOE_LOW_X) || defined(INK_MOE_LOW_A) || defined(INK_MOE_SHARE_INPUT)
                // The old stripe memory can hold more weight tiles or a second FP32 accumulator.
                noc.async_read(x, raw_slab, 4608, {.page_id = token}, {.offset_bytes = i * 4608});
#ifdef INK_MOE_LOW_X
                noc.async_read(low, raw_slab, 4608, {.page_id = token}, {.offset_bytes = (16 + i) * 4608});
#endif
#else
                noc.async_read(
                    UnicastEndpoint{},
                    raw_slab,
                    4608,
                    {.noc_x = x0 + column(token / 32),
                     .noc_y = y0 + token / 288,
                     .addr = stripe_addr + (token % 32) * 4608},
                    {.offset_bytes = i * 4608});
#endif
            }
            noc.async_read_barrier();
#ifdef INK_MOE_SHARE_INPUT
            // The preceding global barrier guarantees every peer completed
            // tilizing this buffer before it was reused in the present wave.
            Semaphore<> ready(5);
            const uint32_t y = y0 + worker / 9;
            if (first < last) {
                auto share = [&](uint32_t start) {
                    const uint32_t local = 4608 * start;
                    auto send = [&](uint32_t left, uint32_t right, uint32_t n) {
                        noc.async_write_multicast(
                            raw_slab,
                            MulticastEndpoint{},
                            4608 * (last - first),
                            n,
                            {.offset_bytes = local},
                            {.noc_x_start = reverse ? right : left,
                             .noc_y_start = y,
                             .noc_x_end = reverse ? left : right,
                             .noc_y_end = y,
                             .addr = raw_slab.get_write_ptr() + local});
                    };
                    send(x0, x0 + 6, col < 7 ? 6 : 7);
                    if (col < 7) {
                        send(x0 + 9, x0 + 10, 2);
                    } else {
                        noc.async_write(
                            raw_slab,
                            UnicastEndpoint{},
                            4608 * (last - first),
                            {.offset_bytes = local},
                            {.noc_x = x0 + (col == 7 ? 10u : 9u),
                             .noc_y = y,
                             .addr = raw_slab.get_write_ptr() + local});
                    }
                };
                share(first);
#ifdef INK_MOE_LOW_X
                share(16 + first);
#endif
                noc.async_write_barrier();
            }
            for (uint32_t j = 0; j < 9; ++j) {
                if (j != col) {
                    ready.up(noc, x0 + column(j), y, 1);
                }
            }
            ready.wait_min(8 * (wave * input_tiles + part + 1));
#endif
            raw_slab.push_back(72);
        }
        mark(19 + wave * 7);
        scales.reserve_back(row_tiles);
        const auto tile = reinterpret_cast<Words>(scales.get_write_ptr());
        for (uint32_t i = 0; i < 32 * row_tiles; ++i) {
            const uint32_t value = i < total ? plan->items[slot][i].weight : 0;
            const uint32_t offset = (i / 16) * 512 + (i % 16) * 16;
#pragma GCC unroll 16
            for (uint32_t j = 0; j < 16; ++j) {
                tile[offset + j] = value;
                tile[offset + j + 256] = value;
            }
        }
        scales.push_back(row_tiles);
#ifdef INK_MOE_DUAL_WEIGHT
        // Stream down stripes on NoC1 while NoC0 prefetches gate/up.
#ifdef INK_MOE_REUSE_DOWN
        constexpr uint32_t slots = 1;
#else
        constexpr uint32_t slots = 2;
#endif
        for (uint32_t col = wave * 8; col < wave * 8 + 8; col += slots) {
#ifdef INK_MOE_REUSE_DOWN
            if (col != wave * 8 && plan->expert[col] == plan->expert[col - 1]) {
                continue;
            }
#endif
            weights.reserve_back(9 * slots);
            for (uint32_t k = 0; k < slots; ++k) {
                const uint32_t first = (plan->expert[col + k] * 72 + worker) * 9;
                for (uint32_t j = 0; j < 9; ++j) {
                    noc.async_read(down, weights, 2048, {.page_id = first + j}, {.offset_bytes = (k * 9 + j) * 2048});
                }
            }
            noc.async_read_barrier();
            weights.push_back(9 * slots);
        }
        mark(18 + wave * 7);
#endif
        source.wait_front(activation_tiles);
        mark(20 + wave * 7);
        gathered.reserve_back(72 * activation_tiles);
#ifdef INK_MOE_COLUMNS
        // The retired router score CB has room for two complete columns.
        // A one-wave skew between workers is safe until the next barrier.
        const uint32_t column_addr = relay_addr + (wave % 2) * 16384 * activation_tiles;
        const uint32_t x_peer = x0 + column(worker);
        noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
            source,
            MulticastEndpoint{},
            2048 * activation_tiles,
            8,
            {},
            {.noc_x_start = x_peer,
             .noc_y_start = sy,
             .noc_x_end = x_peer,
             .noc_y_end = ey,
             .addr = column_addr + (worker / 9) * 2048 * activation_tiles});
        noc.async_write_barrier();
#endif
        arrivals.up(noc, x0, y0, 1);
        if (worker == 0) {
            arrivals.wait_min(prior_arrivals + 72 * (wave + 2));
            release(3 + wave);
        } else {
            epoch.wait_min(3 + wave);
        }
        mark(21 + wave * 7);
#ifdef INK_MOE_COLUMNS
        for (uint32_t j = 0; j < 9; ++j) {
            const uint32_t peer = (worker + j) % 9;
            noc.async_read(
                UnicastEndpoint{},
                gathered,
                16384 * activation_tiles,
                {.noc_x = x0 + column(peer), .noc_y = y0 + worker / 9, .addr = column_addr},
                {.offset_bytes = peer * 16384 * activation_tiles});
        }
#else
        for (uint32_t j = 0; j < 72; ++j) {
            const uint32_t peer = (j + worker) % 72;
            auto read = [&](uint32_t offset, uint32_t bytes) {
                noc.async_read(
                    UnicastEndpoint{},
                    gathered,
                    bytes,
                    {.noc_x = x0 + column(peer), .noc_y = y0 + peer / 9, .addr = source.get_read_ptr() + offset},
                    {.offset_bytes = peer * 2048 + offset});
            };
#ifdef INK_MOE_COMPACT
            const uint32_t n = plan->length[wave * 8 + peer / 9];
            // Only live token rows are restored or scattered. The
            // matrix multiply treats all other rows independently.
            if (n == 0) {
                continue;
            }
#ifndef INK_MOE_LOW_A
            if (n <= 8) {
                read(0, n * 32);
                read(512, n * 32);
            } else if (n <= 16) {
                read(0, 1024);
            } else
#endif
#endif
            {
                read(0, 2048);
            }
        }
#endif
        noc.async_read_barrier();
        gathered.push_back(72 * activation_tiles);
        mark(22 + wave * 7);
        source.pop_front(activation_tiles);
    }
    const uint32_t out_pages = terms * blocks;
#endif
#endif
    output.wait_front(out_pages);
    mark(5);
#ifdef INK_MOE_TIMES
    DataflowBuffer stats(53);
    reinterpret_cast<Words>(stats.get_write_ptr())[6] = waves;
    noc.async_write(
        stats,
        TensorAccessor(TensorAccessorArgs<b.next_compile_time_args_offset()>{}, get_arg_val<uint32_t>(4)),
        4096,
        {},
        {.page_id = blocks + worker});
#endif
#ifdef INK_MOE_TEAM
    const uint32_t part = worker % 3;
    for (uint32_t i = 0; i < resident::local_pages(blocks, part); ++i) {
        const uint32_t dst = resident::global_block(i / 2, part, blocks) * 72 + worker / 3 * 2 + i % 2;
        noc.async_write(output, out, 4096, {.offset_bytes = i * 4096}, {.page_id = dst});
    }
#else
    for (uint32_t i = 0; i < blocks; ++i) {
        noc.async_write(output, out, 4096, {.offset_bytes = i * 4096}, {.page_id = i * 72 + worker});
    }
#endif
    noc.async_write_barrier();
    output.pop_front(out_pages);
    noc.async_atomic_barrier();
}
