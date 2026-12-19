// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "prompt_rows.hpp"
#include "api/dataflow/dataflow_api.h"
#include "route_slice.hpp"
#include "shared_width.hpp"
#include "events.hpp"
#ifdef NEMO_TAGGED_INPUT
#include "tagged_input.hpp"
#endif
#if defined(NEMO_STREAM_SHARED) && NEMO_SPLIT_SHARED == 2
#include "hidden_io.hpp"
#endif
namespace projection {
inline uint32_t arg(uint32_t i) {
#ifdef NEMO_PROJECTION_OFFSET
    return get_arg_val<uint32_t>(NEMO_PROJECTION_OFFSET + i);
#else
    return get_arg_val<uint32_t>(i);
#endif
}
constexpr uint32_t role = get_compile_time_arg_val(0);
constexpr uint32_t batch = get_compile_time_arg_val(2);
constexpr uint32_t helpers = get_compile_time_arg_val(3);
constexpr uint32_t links = get_compile_time_arg_val(4);
// Use the existing 16 ready counters and the same 512-row tiler ring.
#ifdef NEMO_SHORT_PANEL
constexpr uint32_t input_panel = NEMO_SHORT_PANEL;
static_assert(role != 0 && batch == 128 && (input_panel == 32 || input_panel == 64));
#elif defined(NEMO_FRONT_HALF)
constexpr uint32_t input_panel = 128;
static_assert(role != 0 && batch == 4096 && helpers == 16);
#else
constexpr uint32_t input_panel = role != 0 && batch > 2048 ? 256 : 128;
#endif
constexpr uint32_t blocks = role == 0 ? 2 / shared_pairs : 1;
constexpr auto accessor = TensorAccessorArgs<5>();
// After the 36 expert arguments: x, intermediate, partial, normalized,
// expanded, followed by the row helpers, senders and shared workers.
constexpr uint32_t workers = 41, fabric = workers + helpers, shared = fabric + links;
void signal(uint32_t first, uint32_t n, uint32_t sem, uint32_t amount = 1) {
    for (uint32_t i = 0; i < n; ++i) {
        uint32_t xy = arg(first + i);
        noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(sem)), amount);
    }
    noc_async_atomic_barrier();
}
#if defined(NEMO_STREAM_SHARED) && NEMO_SPLIT_SHARED == 2
template <uint32_t step, typename Input>
inline void stage_input(const Input& x, uint32_t first, uint32_t base, uint32_t p) {
    for (uint32_t row = base; row < base + step; row += 32) {
        cb_reserve_back(25, 8);
        const auto dst = get_write_ptr(25);
        for (uint32_t j = 0; j < 32; ++j) {
            noc_async_read_one_packet(x.get_noc_addr(row + j) + first * 384, dst + j * 384, 384);
        }
        noc_async_read_barrier();
        cb_push_back(25, 8);
    }
    constexpr uint32_t tiles = step / 32 * 6;
    cb_wait_front(24, tiles);
    signal(shared, 16, 8 + p / 4, 1u << (8 * (3 - p % 4)));
    cb_pop_front(24, tiles);
}
#endif
#if defined(NEMO_SHORTCUT_PANELS) || defined(NEMO_SHARED_PANELS)
void await_panel(uint32_t start, uint32_t sem, uint32_t active) {
    static_assert(helpers == 16);
    uint32_t panel = start / input_panel;
    const uint32_t shift = 8 * (3 - panel % 4);
    // Earlier bytes must be complete and later counts cannot
    // carry into this byte. All earlier groups were consumed.
#if defined(NEMO_SIDE_SHORTCUT) || defined(NEMO_TWIN_INPUTS)
#if NEMO_TWIN_INPUTS == 2
    const uint32_t producers = (sem == 8 && role == 24) ? 24 : 16;
#else
    const uint32_t producers = (sem == 8 && role == 24) ? 32 : 16;
#endif
#else
    constexpr uint32_t producers = 16;
#endif
    const uint32_t needed = producers * (0x01010101u & (~0u << shift)) - ((producers - active) << shift);
    auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem + panel / 4));
    noc_semaphore_wait_min(ready, needed);
}
#endif
#ifdef NEMO_L1_PROJECTION
constexpr uint32_t tilers = shared + shared_workers;
#ifdef NEMO_FRONT_CLOCK
// The weight reader writes words 20..31 in the upper half of CB29
// and flushes all 32 after routing. Store one timestamp per 256 rows
// here before releasing the planner. No extra transfers or storage.
inline void stamp_input(uint32_t end) {
    if (end % 256 == 0) {
        auto marks = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(29) + 128);
        marks[end / 256 - 1] = events::Stalls::read();
    }
}
#endif
#ifdef NEMO_FRONT_REPLICA
static_assert(batch == prompt_rows::local && shared_workers == 16 && NEMO_PROJECTION_PIECES == 4);
static_assert(input_panel == 128 || input_panel == 256);
static_assert(NEMO_FRONT_REPLICA == 1 || NEMO_FRONT_REPLICA == 2);
// On every W2 core CB23 holds one half of a 512-row replica. The
// other half uses high CB0 while the router owns only 4224 B of CB22.
// Projection workers finish every read before the planner releases CB0.
constexpr uint32_t stripe_bytes = 6 * 2048;
inline uint32_t replica_offset(uint32_t row) { return (row % 256 / 32) * stripe_bytes; }
inline uint32_t replica_base(uint32_t half) {
    if constexpr (role == 32) {
#ifdef NEMO_TRIPLE_QUEUE
        // Both replicas fit the 3 x 32-tile CB0 before routing.
        // CB22 is independent throughout this first phase.
        static_assert(16 * stripe_bytes == 3 * 32 * 2048);
        return get_write_ptr(0) + half * 8 * stripe_bytes;
#else
        return half ? get_write_ptr(0) + 32768 : get_write_ptr(23);
#endif
    }
    return *reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3 * half));
}
#endif
#ifdef NEMO_FRONT_HALF
// 32 panels fill all eight upper semaphore words with readiness
// counts. On tilers only, borrow the eight expert credits in CB24
// for reader acknowledgements until the last panel has drained.
inline uint32_t reader_word(uint32_t p) { return get_write_ptr(24) + 16 * (p / 4); }
#endif
// On the 16 tilers, one acknowledgement byte per panel prevents a
// later read by a fast peer from retiring a slow peer's earlier panel.
// The 40 consumers use these semaphore numbers for ready flags instead.
void await_readers(uint32_t panel) {
    [[maybe_unused]] const uint32_t shift = 8 * (3 - panel % 4);
#ifdef NEMO_FRONT_HALF
    auto ack = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(reader_word(panel));
    noc_semaphore_wait_min(ack, 40 * (0x01010101u & (~0u << shift)));
#elif defined(NEMO_WIDE_PLAN)
    // Only tilers receive acknowledgements. Their semaphores 0 and 3
    // are free (the column barrier on 3 is specific to W2 workers).
    // Each parity owns 256 rows of the 512-row input ring. No reader
    // can acknowledge a future generation until every tile producer
    // has already received all 40 acknowledgements for this one.
    auto ack = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3 * (panel % 2)));
    noc_semaphore_wait_min(ack, 40 * (1 + panel / 2));
#else
    auto ack = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(12 + panel / 4));
    noc_semaphore_wait_min(ack, 40 * (0x01010101u & (~0u << shift)));
#endif
}
// Give each group of four sources an equal share of the first K
// piece when consumers start on different rows of the same panel.
// The same permutation maps producer to column and column to producer.
inline uint32_t stripe(uint32_t lane, uint32_t row) {
#ifdef NEMO_DIAGONALS
    return lane ^ ((row / 32 % 4) * 4);
#else
    return lane;
#endif
}
inline uint32_t fetch_row(uint32_t row, uint32_t index) {
#ifdef NEMO_DIAGONALS
    static_assert(input_panel % 128 == 0);
    if constexpr ((role == 32 && (NEMO_DIAGONALS & 1)) || (role == 24 && (NEMO_DIAGONALS & 2))) {
        if (row / 128 < batch / 128) {
            return row ^ (index / 4 % 4 * 32);
        }
    }
#endif
    return row;
}

void distribute(uint32_t index) {
#ifdef NEMO_FRONT_HALF
    for (uint32_t p = 0; p < 32; p += 4) {
        noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(reader_word(p)), 0);
    }
#endif
#ifdef NEMO_FRONT_REPLICA
    const auto target = arg(17);
#endif
    auto x = TensorAccessor(accessor, arg(36), 6144);
    for (uint32_t start = 0; start < batch; start += input_panel) {
        uint32_t panel = start / input_panel;
        if (panel >= 512 / input_panel) {
            await_readers(panel - 512 / input_panel);
        }
#ifdef NEMO_ASSIST_INPUT
        // Each tiler still publishes to exactly 40 projection readers.
        // Only its own source count changes from 16 to 24.
        static_assert(batch == 4096 && role == 24);
        auto ready_word = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + panel / 4));
        noc_semaphore_wait_min(ready_word, 0x18181818u & (~0u << (8 * (3 - panel % 4))));
#elif defined(NEMO_SIDE_SHORTCUT) || defined(NEMO_TWIN_INPUTS)
#if NEMO_TWIN_INPUTS == 2
        static_assert(batch == 4096);
        await_panel(start, 8, 24);
#else
        await_panel(start, 8, batch - start < 32 ? batch - start : 32);
#endif
#else
        await_panel(start, 8, batch - start < helpers ? batch - start : helpers);
#endif
        uint32_t end = start + input_panel < batch ? start + input_panel : batch;
        for (uint32_t row = start; row < end; row += 32) {
            cb_reserve_back(25, 8);
            const uint32_t buf = get_write_ptr(25);
            for (uint32_t r = 0; r < 32 && row + r < end; ++r) {
                noc_async_read_one_packet(x.get_noc_addr(row + r) + stripe(index, row) * 384, buf + r * 384, 384);
            }
            noc_async_read_barrier();
            cb_push_back(25, 8);
        }
        uint32_t ready = 6 * ((end - start + 31) / 32);
        cb_wait_front(27, ready);
#ifdef NEMO_FRONT_REPLICA
        // This stripe is contiguous because input_panel divides 256.
        const auto dst = replica_base(start / 256 % 2) + replica_offset(start);
        const auto remote = get_noc_addr(target >> 16, target & 65535, dst);
        noc_async_write(get_read_ptr(27), remote, input_panel / 32 * stripe_bytes);
        noc_async_write_barrier();
#endif
#ifdef NEMO_FRONT_CLOCK
        stamp_input(end);
#endif
#if defined(NEMO_WIDE_PLAN) || defined(NEMO_FRONT_HALF)
        signal(tilers + 16, 40, 8 + panel / 4, 1u << (8 * (3 - panel % 4)));
#else
        signal(tilers + 16, 40, 12 + panel / 4, 1u << (8 * (3 - panel % 4)));
#endif
        // Nothing else pushes into this ring until ack releases space.
        cb_pop_front(27, ready);
    }
    // The expert activation store aliases the tilizer. No consumer
    // may still be fetching the last panel when that alias goes live.
    await_readers((batch - 1) / input_panel);
}
void collect(uint32_t start, uint32_t index) {
    // CB27 is allocated jointly on the up and down workers. In the
    // two-slot path its alias CB16 is untouched throughout projection.
#ifdef NEMO_PROJECTION_PIECES
    // CB16 aliases the panel base of CB27 but its pointer is untouched
    // until the expert phase. Advance just the activation CB per piece.
    constexpr uint32_t lanes = 16 / NEMO_PROJECTION_PIECES;
#ifdef NEMO_PAIR_COLUMNS
    constexpr uint32_t step = 64, operand = 4;
    const uint32_t row = start + (index & 1) * 32;
#else
    constexpr uint32_t step = 32, operand = 27;
    const uint32_t row = fetch_row(start, index);
#endif
    const uint32_t src = get_write_ptr(16) + (row / 32 % 16) * 6 * 2048;
#ifdef NEMO_FRONT_REPLICA
    const auto mirror = replica_base(row / 256 % 2) + replica_offset(row);
    const auto mask = arg(33);
#endif
#ifdef NEMO_TAGGED_INPUT
    static_assert(batch == 4096 && blocks == 1 && lanes == 4 && (role == 24 || role == 32));
    if (!start) {
        // A gate worker has already drained all BF16 projection weights.
        reset_noc_trid_barrier_counter(NOC_CLEAR_OUTSTANDING_REQ_MASK, noc_index);
    }
    tagged_input::collect(index, [&](uint32_t lane) {
        const auto xy = arg(tilers + stripe(lane, row));
        return get_noc_addr(xy >> 16, xy & 65535, src);
    });
#else
    for (uint32_t begin = 0; begin < 16; begin += lanes) {
        cb_reserve_back(operand, lanes * 6);
        const uint32_t buf = get_write_ptr(operand);
        for (uint32_t t = 0; t < lanes; ++t) {
            uint32_t lane = (t + index) % lanes;
#ifdef NEMO_FRONT_REPLICA
            if constexpr (role == 32 || NEMO_FRONT_REPLICA == 2) {
                const auto s = begin + lane;
                const auto peer = arg(17 + s);
                const auto ptr = mask & (1u << s) ? mirror : src;
                const auto addr = get_noc_addr(peer >> 16, peer & 65535, ptr);
                noc_async_read_one_packet(addr, buf + lane * stripe_bytes, stripe_bytes);
                continue;
            }
#endif
            uint32_t xy = arg(tilers + stripe(begin + lane, row));
            noc_async_read_one_packet(get_noc_addr(xy >> 16, xy & 65535, src), buf + lane * 6 * 2048, 6 * 2048);
        }
        noc_async_read_barrier();
        cb_push_back(operand, lanes * 6);
    }
#endif
#else
    constexpr uint32_t step = 32;
    cb_reserve_back(27, 96);
    const uint32_t buf = get_write_ptr(27);
#ifdef NEMO_PROJECTION_AHEAD
    const uint32_t src = get_write_ptr(16) + (start / 32 % 32) * 6 * 2048;
#else
    const uint32_t src = buf + (start / 32 % 16) * 6 * 2048;
#endif
    for (uint32_t t = 0; t < 16; ++t) {
        uint32_t lane = (t + index) % 16;
        uint32_t xy = arg(tilers + lane);
        noc_async_read_one_packet(get_noc_addr(xy >> 16, xy & 65535, src), buf + lane * 6 * 2048, 6 * 2048);
    }
    noc_async_read_barrier();
    cb_push_back(27, 96);
#endif
    if ((start + step) % input_panel == 0 || start + step >= batch) {
        const uint32_t panel = start / input_panel;
#ifdef NEMO_FRONT_HALF
        for (uint32_t i = 0; i < 16; ++i) {
            const auto xy = arg(tilers + i);
            const auto ack = get_noc_addr(xy >> 16, xy & 65535, reader_word(panel));
            noc_semaphore_inc(ack, 1u << (8 * (3 - panel % 4)));
        }
        noc_async_atomic_barrier();
#elif defined(NEMO_WIDE_PLAN)
        signal(tilers, 16, 3 * (panel % 2));
#else
        signal(tilers, 16, 12 + panel / 4, 1u << (8 * (3 - panel % 4)));
#endif
    }
}
#endif
#ifdef NEMO_PAIR_COLUMNS
inline void paired_columns(uint32_t index) {
    static_assert((role == 24 || role == 32) && batch == 4096 && NEMO_PROJECTION_PIECES == 4);
    static_assert(input_panel % 64 == 0);
    constexpr uint32_t bytes = role == 24 ? 256 : 128;
    const auto dst = TensorAccessor(accessor, arg(37), role == 24 ? 2048 : 1536);
    constexpr uint32_t step = 64 * NEMO_PAIR_COLUMNS;
    static_assert((step == 64 || step == 128) && input_panel % step == 0);
    for (uint32_t start = 0; start < batch; start += step) {
        if (start % input_panel == 0) {
#ifdef NEMO_FRONT_HALF
            await_panel(start, 8, 16);
#else
            await_panel(start, 12, 16);
#endif
        }
        // When CB28 holds four output pages the next gather can
        // proceed while the preceding pair still uses the FPU.
        for (uint32_t i = 0; i < step; i += 64) {
            collect(start + i, index);
        }
        for (uint32_t i = 0; i < step; i += 64) {
            cb_wait_front(28, 2);
            const auto tile = get_read_ptr(28);
            const auto row = start + i + (index & 1) * 32;
            for (uint32_t j = 0; j < 32; ++j) {
                noc_async_write_one_packet(tile + j * bytes, dst.get_noc_addr(row + j) + index / 2 * bytes, bytes);
            }
            noc_async_write_barrier();
            cb_pop_front(28, 2);
        }
#ifdef NEMO_FRONT_CLOCK
        stamp_input(start + step);
#endif
        if constexpr (role == 24) {
            // Both parities acknowledge the entire batch. The
            // original 16-producer counter still guards every slice.
            constexpr uint32_t n = route_slice::release;
            const auto ready = start + step == batch ? (batch + n - 1) / n : (start + step) / n;
            for (uint32_t p = start / n; p < ready; ++p) {
                signal(shared + shared_workers, 56, 4 + p / route_slice::slots, 1u << route_slice::shift(p));
#ifdef NEMO_ROUTE_TEAM
                // The helper's low counters still belong to TP reception
                // and expansion. Each helper has four free high words.
                static_assert(helpers == 16 && helpers + 56 == route_slice::selectors);
                signal(workers, helpers, 12 + p / route_slice::slots, 1u << route_slice::shift(p));
#endif
            }
        }
    }
}
#endif
void run() {
    if constexpr (role == 0) {
        events::stamp(0);
#ifdef NEMO_GUARD_PROJECTION
        if (arg(0) == 0) {
            events::seed();
        }
#endif
    }
    uint32_t index = arg(0);
#ifdef NEMO_FRONT_REPLICA
    // W1 has no other users of 0 and 3. The W2 descriptors are uniform,
    // so only one worker publishes the bases to tilers and optional gates.
    if constexpr (role == 32) {
        if (!index) {
            constexpr uint32_t peers = 16 * NEMO_FRONT_REPLICA;
            signal(tilers, peers, 0, replica_base(0));
            signal(tilers, peers, 3, replica_base(1));
        }
    } else {
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(0)), 1);
        noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3)), 1);
    }
#endif
#if defined(NEMO_HIDDEN_L1) && NEMO_SPLIT_SHARED == 1
    // All W1 workers use the same CB28 base. W2 waits for every
    // producer at each panel before reading these packed tiles.
    if (!index) {
        signal(shared + shared_workers, 16, 1, get_read_ptr(28));
    }
#endif
    if constexpr (role == 24) {
        if (index % 4 >= 2) {
#ifdef NEMO_L1_PROJECTION
            distribute(index / 4 * 2 + index % 4 - 2);
#endif
            return;
        }
        index = index / 4 * 2 + index % 4;
    }
#ifdef NEMO_PAIR_COLUMNS
    paired_columns(index);
    return;
#endif
    for (uint32_t pass = 0; pass < (role == 0 ? 3 : 1); ++pass) {
        if (!owns_projection(pass)) {
            continue;
        }
        const uint32_t cols = (role == 0 ? shared_pairs : 1) * (pass == 0 ? 1 : 3);
        const uint32_t offset = pass == 2 ? 39 : 36 + pass;
        const uint32_t page = role == 24 ? 2048 : (role == 32 ? 1536 : (pass == 0 ? 2048 : (pass == 1 ? 8192 : 6144)));
        constexpr uint32_t half = role == 24 ? 64 : 32;
#if defined(NEMO_SHARED_TILES) || !defined(NEMO_L1_PROJECTION)
        const uint32_t stripes = pass == 0 ? 3 : 1;
        auto x = TensorAccessor(accessor, arg(offset), stripes * 2048);
#endif
        auto y = TensorAccessor(accessor, arg(offset + 1), page);
        const uint32_t sem = pass == 0 ? 0 : (pass == 1 ? 4 : 6);
#if !defined(NEMO_SHORTCUT_PANELS) && NEMO_SPLIT_SHARED != 2
#if defined(NEMO_SHARED_PANELS) || defined(NEMO_EARLY_SHARED) || defined(NEMO_SHARED_PREFIX)
        if (pass == 1) {
#else
        if (pass != 2) {
#endif
#if defined(NEMO_ASSIST_INPUT) && NEMO_SPLIT_SHARED == 1
            constexpr uint32_t producers = 24;
#elif defined(NEMO_TWIN_INPUTS)
            constexpr uint32_t producers = 2 * helpers;
#else
        constexpr uint32_t producers = helpers;
#endif
            noc_semaphore_wait(
                reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem)),
                pass == 1 ? shared_workers : producers);
        }
#endif
#if defined(NEMO_PROJECTION_AHEAD) || defined(NEMO_EARLY_PIECES)
        static_assert(blocks == 1 && role != 0);
        auto prefetch = [&](uint32_t next) {
            if (next % input_panel == 0) {
                await_panel(next, 12, 16);
            }
            collect(next, index);
        };
        prefetch(0);
#endif
        for (uint32_t start = 0; start < batch; start += blocks * 32) {
#ifdef NEMO_SPLIT_EXPAND
            if (pass == 2 && !expansion::owns_block(start)) {
                continue;
            }
#endif
#if defined(NEMO_PROJECTION_AHEAD) || defined(NEMO_EARLY_PIECES)
            if (start + 32 < batch) {
                prefetch(start + 32);
            }
#elif defined(NEMO_SHORTCUT_PANELS)
#ifdef NEMO_WIDE_PLAN
            static_assert(role != 0 && batch == 8192 && input_panel == 256);
#elif defined(NEMO_FRONT_HALF)
            static_assert(role != 0 && batch == 4096 && input_panel == 128);
#else
            static_assert(role != 0 && (batch + input_panel - 1) / input_panel <= 16);
#endif
            if (start % input_panel == 0) {
#ifdef NEMO_L1_PROJECTION
#if defined(NEMO_WIDE_PLAN) || defined(NEMO_FRONT_HALF)
                auto p = start / input_panel;
                const auto ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + p / 4));
                noc_semaphore_wait_min(ready, 0x10101010u & (~0u << (8 * (3 - p % 4))));
#else
                await_panel(start, 12, 16);
#endif
#else
                await_panel(start, 8, batch - start < helpers ? batch - start : helpers);
#endif
            }
#endif
#if defined(NEMO_HIDDEN_L1) && NEMO_SPLIT_SHARED == 2
            if (pass == 1 && start % hidden_l1::panel == 0) {
                const auto p = start / hidden_l1::panel;
                wait_for_w1(p);
                // The wait covers all remote reads of input p, so the
                // tiler may overwrite its slot with panel p+2. Publishing
                // p+2 also certifies that W2 has retired every read of
                // hidden panel p-1, the previous owner of its CB28 slot.
                const auto next = p + hidden_l1::inputs;
                if (next * hidden_l1::panel < batch) {
                    const auto original = TensorAccessor(accessor, arg(36), 6144);
                    stage_input<hidden_l1::panel>(original, index, next * hidden_l1::panel, next);
                }
            }
#elif NEMO_SPLIT_SHARED == 2 && !defined(NEMO_STREAM_SHARED)
            constexpr uint32_t panel_rows = batch > 2048 ? 256 : 128;
            if (start % panel_rows == 0) {
                const uint32_t p = start / panel_rows;
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + p / 4)),
                    0x10101010u & (~0u << (8 * (3 - p % 4))));
            }
#endif
#ifdef NEMO_SHARED_PANELS
            if (pass == 0 && start % input_panel == 0) {
                await_panel(start, 8, batch - start < helpers ? batch - start : helpers);
            }
#endif
            constexpr uint32_t norm_rows = NEMO_MOE_WINDOW;
#if defined(NEMO_SPLIT_EXPAND) && NEMO_SPLIT_SHARED == 2
            // W2 reads the second block of each 64-row delivery. Its
            // input fence must cover the end of that block as well.
            static_assert(NEMO_SHARED_AHEAD == 1 && NEMO_NORM_L1 == 24 && expansion_pages == 24);
            const auto norm_start = start / 64 * 64;
#else
            const auto norm_start = start;
#endif
#ifdef NEMO_NORMALIZE_HALF
            // Two notifications per 128 rows. Start the first 32 or
            // 64 as soon as all helpers have published that prefix.
            static_assert(norm_rows == 128 && blocks == 1 && batch % norm_rows == 0);
            static_assert(NEMO_NORMALIZE_HALF == 32 || NEMO_NORMALIZE_HALF == 64);
            const bool second = start % norm_rows == NEMO_NORMALIZE_HALF;
#elif defined(NEMO_NORM_PREFIX)
            // Only the middle projection may prefetch.
#ifdef NEMO_SPLIT_EXPAND
            static_assert(NEMO_SHARED_AHEAD == 1 && NEMO_NORM_PREFIX == 64 && NEMO_NORM_L1 == 24);
#else
            static_assert(NEMO_SHARED_AHEAD == 1 && NEMO_SPLIT_SHARED == 1 && NEMO_NORM_L1 == 24);
#endif
            static_assert(NEMO_NORM_PREFIX == 32 || NEMO_NORM_PREFIX == 64);
            static_assert(norm_rows == 128 && batch == prompt_rows::local && blocks == 1 && helpers == 16);
            const bool second = norm_start % norm_rows == NEMO_NORM_PREFIX;
#else
            constexpr bool second = false;
#endif
            if (pass == 2 && (norm_start % norm_rows == 0 || second)) {
#ifdef NEMO_PAIR_TAIL
                const auto norm = sem + start / norm_rows % 2;
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(norm)), (1 + start / 256) * helpers);
#elif defined(NEMO_NORM_PREFIX)
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(second ? 6 : 5)),
                    (1 + start / norm_rows) * helpers);
#else
                noc_semaphore_wait_min(
                    reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(sem + second)),
                    (1 + start / norm_rows) * helpers);
#endif
            }
            if constexpr (role == 0) {
                if (start == 0) {
                    events::stamp(1 + pass * 2);
                }
            }
#ifdef NEMO_STAGE_SHARED
            if (!pass) {
                static_assert(role == 0 && shared_workers == 16 && blocks == 1);
#ifdef NEMO_HIDDEN_L1
                constexpr uint32_t panel = hidden_l1::panel;
                constexpr uint32_t slots = hidden_l1::inputs * hidden_l1::stripes;
#else
                constexpr uint32_t panel = batch > 2048 ? 256 : 128;
                constexpr uint32_t slots = 16;
#endif
                uint32_t sources = shared + shared_workers, from;
                const uint32_t p = start < shared_prefix ? 0 : (start - shared_prefix) / panel;
#if defined(NEMO_SHARED_PREFIX) && NEMO_SPLIT_SHARED == 1
                if (start < shared_prefix) {
                    // Each W1 worker tilizes its own six columns for four
                    // groups at once. All 16 CB31 bases are identical.
                    const auto window = start / 128;
                    if (start % 128 == 0) {
                        auto flag = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(12 + window / 4));
                        noc_semaphore_wait_min(flag, 0x10101010u & (~0u << (8 * (3 - window % 4))));
                        for (uint32_t row = start; row < start + 128; row += 32) {
                            cb_reserve_back(25, 8);
                            const auto tile = get_write_ptr(25);
                            for (uint32_t j = 0; j < 32; ++j) {
                                noc_async_read_one_packet(x.get_noc_addr(row + j) + index * 384, tile + j * 384, 384);
                            }
                            noc_async_read_barrier();
                            cb_push_back(25, 8);
                        }
                        cb_wait_front(31, 24);
                        signal(shared, 16, 1);
                        noc_semaphore_wait_min(
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), 16 * (window + 1));
                    }
                    sources = shared;
                    from = get_read_ptr(31) + start / 32 % 4 * 12288;
                } else
#endif
                {
                    if (start % panel == 0) {
                        const auto mask = 0x10101010u & (~0u << (8 * (3 - p % 4)));
                        noc_semaphore_wait_min(
                            reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(8 + p / 4)), mask);
                    }
                    auto* address = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(3));
                    noc_semaphore_wait_min(address, 1);
                    from = *address + start / 32 % slots * 12288;
#ifdef NEMO_SHARED_PREFIX
                    if (start == shared_prefix) {
                        events::stamp(24);
                    }
#endif
                }
#ifdef NEMO_W1_PIECES
                constexpr uint32_t stripes_per_chunk = 16 / NEMO_W1_PIECES;
#else
                constexpr uint32_t stripes_per_chunk = 16;
#endif
                for (uint32_t chunk = 0; chunk < 16; chunk += stripes_per_chunk) {
                    cb_reserve_back(27, 6 * stripes_per_chunk);
                    const uint32_t dst = get_write_ptr(27);
                    for (uint32_t i = 0; i < stripes_per_chunk; ++i) {
                        const uint32_t lane = (index + i) % stripes_per_chunk;
                        const uint32_t xy = arg(sources + chunk + lane);
                        noc_async_read_one_packet(get_noc_addr(xy >> 16, xy & 65535, from), dst + lane * 12288, 12288);
                    }
                    noc_async_read_barrier();
                    cb_push_back(27, 6 * stripes_per_chunk);
                }
#if defined(NEMO_SHARED_PREFIX) && NEMO_SPLIT_SHARED == 1
                if (start < shared_prefix && (start + 32) % 128 == 0) {
                    // No new panel can reach either counter until every
                    // peer has finished all reads of this CB31 generation.
                    signal(shared, 16, 4);
                    noc_semaphore_wait_min(
                        reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(4)), 16 * (1 + start / 128));
                    cb_pop_front(31, 24);
                }
#endif
#ifndef NEMO_STREAM_SHARED
                if ((start + 32) % panel == 0 || start + 32 >= batch) {
                    signal(sources, 16, 8 + p / 4, 1u << (8 * (3 - p % 4)));
                }
#endif
            } else
#endif
            {
#ifdef NEMO_SHARED_TILES
                const uint32_t width = 2 * stripes;
                const uint32_t row = start + (index / 16) * 32;
                cb_reserve_back(25, 8);
                for (uint32_t r = 0; r < 32 && row + r < batch; ++r) {
                    noc_async_read_one_packet(
                        x.get_noc_addr(row + r) + (index % 16) * width * 64,
                        get_write_ptr(25) + r * width * 64,
                        width * 64);
                }
                noc_async_read_barrier();
                cb_push_back(25, 8);
                cb_wait_front(30, 6);
                // The previous slot is safe to overwrite because publication
                // of panel p also acknowledges all reads of panel p-1. CB30
                // has two slots. Workers publish after tilization on every pass.
                signal(shared, shared_workers, 1);
                const uint32_t epoch = pass * ((batch + 63) / 64) + start / 64 + 1;
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(1)), epoch * 32);
                cb_reserve_back(27, 32 * width);
#ifdef NEMO_SHARED_CAST
                // This slot belongs to the current window on all workers.
                // Each producer has completed the previous compute step
                // before pushing its tilized slice and signalling semaphore 1.
                // CB27 has identical offsets and page order on the rectangle.
                const auto lo = arg(shared);
                const auto hi = arg(shared + 31);
                const auto a = noc_index == 0 ? lo : hi;
                const auto b = noc_index == 0 ? hi : lo;
                const auto target = get_noc_multicast_addr(
                    a >> 16, a & 65535, b >> 16, b & 65535, get_write_ptr(27) + index * width * 2048);
                noc_async_write_multicast_loopback_src(get_read_ptr(30), target, width * 2048, 32);
                noc_async_write_barrier();
                signal(shared, shared_workers, 2);
                noc_semaphore_wait_min(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), epoch * 32);
#else
                for (uint32_t j = 0; j < 32; ++j) {
                    const uint32_t lane = (j + index) % 32;
                    const uint32_t xy = arg(shared + lane);
                    const uint64_t src = get_noc_addr(xy >> 16, xy & 65535, get_read_ptr(30));
                    noc_async_read_one_packet(src, get_write_ptr(27) + lane * width * 2048, width * 2048);
                }
                noc_async_read_barrier();
#endif
                cb_pop_front(30, 6);
                cb_push_back(27, 32 * width);
#elif defined(NEMO_L1_PROJECTION)
#if !defined(NEMO_PROJECTION_AHEAD) && !defined(NEMO_EARLY_PIECES)
                collect(start, index);
#endif
#else
                auto load_stripe = [&](uint32_t source) {
#if defined(NEMO_HIDDEN_L1) && NEMO_SPLIT_SHARED == 2
                    if (pass == 1) {
#ifndef NEMO_HIDDEN_READER
                        read_hidden(source, index, [](uint32_t lane) { return arg(shared + lane); });
#endif
                        return;
                    }
#endif
#ifdef NEMO_NORM_L1
                    if (pass == 2) {
#if defined(NEMO_SPLIT_EXPAND) && NEMO_SPLIT_SHARED == 2
                        static_assert(expansion_input == 31 && helpers == 16 && norm_rows == 128);
#else
                        static_assert(NEMO_SPLIT_SHARED == 1 && helpers == 16 && norm_rows == 128);
#endif
                        static_assert(NEMO_NORM_L1 == 32 || NEMO_NORM_L1 == 24);
                        constexpr uint32_t bytes = NEMO_NORM_L1 * 64;
                        auto address = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
                        const auto from = *address + source % norm_rows / 16 * 2048;
                        cb_reserve_back(expansion_input, expansion_pages);
                        const auto dst = get_write_ptr(expansion_input);
                        for (uint32_t j = 0; j < 32; ++j) {
                            const auto lane = (j + index) % 32;
                            const auto xy = arg(workers + lane % 16);
                            const auto src = get_noc_addr(xy >> 16, xy & 65535, from + lane / 16 * 2048);
                            noc_async_read_one_packet(src, dst + lane * bytes, bytes);
                        }
                        noc_async_read_barrier();
                        cb_push_back(expansion_input, expansion_pages);
                        return;
                    }
#endif
#ifdef NEMO_TILED_HIDDEN
                    if (pass == 1) {
                        // The W1 completion fence covers all 16 producers.
                        // A physical page now holds 32 rows of 32 channels.
                        cb_reserve_back(31, 32);
                        const auto dst = get_write_ptr(31);
                        for (uint32_t r = 0; r < 32; ++r) {
                            const auto column = (r + index) % 32;
                            noc_async_read_one_packet(x.get_noc_addr(source + column), dst + column * 2048, 2048);
                        }
                        noc_async_read_barrier();
                        cb_push_back(31, 32);
                        return;
                    }
#endif
                    for (uint32_t b = 0; b < blocks; ++b) {
                        for (uint32_t s = 0; s < stripes; ++s) {
                            cb_reserve_back(25, 32);
                            uint32_t tile = get_write_ptr(25);
                            for (uint32_t r = 0; r < 32 && source + b * 32 + r < batch; ++r) {
                                auto src = x.get_noc_addr(source + b * 32 + r) + s * 2048;
                                noc_async_read_one_packet(src, tile + r * 2048, 2048);
                            }
                            noc_async_read_barrier();
                            cb_push_back(25, 32);
                        }
                    }
                };
#ifdef NEMO_SHARED_AHEAD
                static_assert(role == 0 && blocks == 1 && shared_pairs == 2);
                // CB25 is free once tilize has consumed this stripe. CB30
                // can hold all six W2 or expansion outputs while the next
                // read runs. Never prefetch across a normalization fence.
#if defined(NEMO_HIDDEN_L1) && NEMO_SPLIT_SHARED == 2
                constexpr uint32_t panel_rows = hidden_l1::panel;
#else
                const uint32_t panel_rows = pass == 1 ? batch : norm_rows;
#endif
                const bool ahead = (pass & NEMO_SHARED_AHEAD) != 0;
                if (!ahead || start % panel_rows == 0) {
                    load_stripe(start);
                }
                const auto next = start + 32;
                if (ahead && next < batch && next % panel_rows) {
                    load_stripe(next);
                }
#else
                load_stripe(start);
#endif
#endif
            }
#ifdef NEMO_DIAGONALS
            const auto output_row = fetch_row(start, index);
#else
            const auto output_row = start;
#endif
#ifdef NEMO_W1_PIECES
            constexpr uint32_t first_cols = 2;
#else
            constexpr uint32_t first_cols = 1;
#endif
#ifdef NEMO_PACK_SHARED
            const uint32_t packed = pass ? 3 : first_cols;
            const uint32_t output = pass ? 30 : 28;
#else
            const uint32_t packed = pass ? 1 : first_cols;
            constexpr uint32_t output = 28;
#endif
            for (uint32_t c = 0; c < cols; c += packed) {
#ifdef NEMO_HIDDEN_PANEL
                // Gather the next W1 input while the previous block
                // computes. CB28 holds three full panels. The existing
                // W2 fence protects each one until all readers finish.
                static_assert(NEMO_SPLIT_SHARED == 1 && hidden_l1::stripes == 4 && first_cols == 2 && blocks == 1);
                if (!pass) {
                    if ((start + 32) % hidden_l1::panel == 0) {
                        cb_wait_front(output, 8);
                        cb_pop_front(output, 8);
                    }
                    continue;
                }
#endif
                cb_wait_front(output, blocks * packed);
#if defined(NEMO_HIDDEN_L1) && NEMO_SPLIT_SHARED == 1
                if (!pass) {
                    static_assert(first_cols == 2 && blocks == 1);
                    // The W1 input fence for panel p+3 protects this
                    // storage from reuse until every W2 reader is done.
                    cb_pop_front(output, 2);
                    continue;
                }
#endif
                uint32_t tile = get_read_ptr(output);
#ifdef NEMO_TILED_HIDDEN
                if (!pass) {
                    static_assert(shared_workers == 16 && first_cols == 2 && blocks == 1 && batch % 32 == 0);
                    for (uint32_t j = 0; j < 2; ++j) {
                        noc_async_write_one_packet(tile + j * 2048, y.get_noc_addr(start + index * 2 + j), 2048);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(output, 2);
                    continue;
                }
#endif
#ifdef NEMO_EXPANDED_L1
#if defined(NEMO_SPLIT_EXPAND) && NEMO_SPLIT_SHARED == 2
                static_assert(NEMO_NORM_L1 == 24 && NEMO_EXPAND_ROWS == 64 && expansion_input == 31);
#else
                static_assert(NEMO_SPLIT_SHARED == 1 && NEMO_NORM_L1 == 24 && NEMO_EXPAND_ROWS == 64);
#endif
                static_assert(helpers == 16 && norm_rows == 128 && blocks == 1 && shared_pairs == 2);
                if (pass == 2) {
                    // Each worker owns six columns, written in two packed
                    // triplets. Keep the helper's existing BF16 row layout.
                    const auto address = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(7));
                    const auto base = *address + output_row % norm_rows / helpers * 6144 + (index * 6 + c) * 64;
                    for (uint32_t j = 0; j < 32; ++j) {
                        const auto row = (j + index) % 32;
                        const auto xy = arg(workers + row % helpers);
                        const auto dst = get_noc_addr(xy >> 16, xy & 65535, base + row / helpers * 6144);
                        noc_async_write_one_packet(tile + row * 192, dst, 192);
                    }
                    noc_async_write_barrier();
                    cb_pop_front(output, 3);
                    continue;
                }
#endif
                for (uint32_t r = 0; r < blocks * 32 && start + r < batch; ++r) {
#ifdef NEMO_SCORE_L1
                    if constexpr (role == 24) {
                        static_assert(
                            batch == 128 && blocks == 1 && (role != 24 || half == 64) && shared_workers == 16);
                        const auto row = output_row + r;
                        const auto xy = arg(tilers + route_slice::score_peer(row));
                        const auto base = route_slice::score_base(row) + 2048 + index * 128;
                        noc_async_write_one_packet(tile + r * 128, get_noc_addr(xy >> 16, xy & 65535, base), 128);
                        continue;
                    }
#endif
                    auto dst = y.get_noc_addr(output_row + r) + (index * cols + c) * 2 * half;
#ifdef NEMO_FAST_PROMPT_PROJECTION
                    noc_async_write_one_packet(tile + r * 2 * half * packed, dst, 2 * half * packed);
#else
                    uint32_t src = tile + ((r / 16) * 32 + r % 16) * half;
                    noc_async_write_one_packet(src, dst, half);
                    noc_async_write_one_packet(src + 16 * half, dst + half, half);
#endif
                }
                noc_async_write_barrier();
                cb_pop_front(output, blocks * packed);
            }
#if (defined(NEMO_STREAM_SHARED) && NEMO_SPLIT_SHARED == 2) || defined(NEMO_W2_QUARTERS)
            // Four independent bytes. Later panels cannot release a
            // partial earlier one, even when writers run at unequal rates.
            static_assert(shared_workers == 16 && batch % 512 == 0);
            if (pass == 1 && (start + 32) % (batch / 4) == 0) {
                signal(fabric, links, 6, 1u << (8 * (3 - start / (batch / 4))));
            }
#endif
#if NEMO_SPLIT_SHARED == 1
#ifdef NEMO_SHARED_PREFIX
            if (!pass && start + 32 == shared_prefix) {
                events::stamp(7);
            }
#endif
            // W2 can consume a panel once every W1 stripe is visible
            // in its selected storage, independent of later panels.
#ifdef NEMO_HIDDEN_L1
            constexpr uint32_t panel_rows = hidden_l1::panel;
#else
            constexpr uint32_t panel_rows = batch > 2048 ? 256 : 128;
#endif
            if (!pass && start >= shared_prefix && ((start + 32) % panel_rows == 0 || start + 32 >= batch)) {
                const uint32_t p = (start - shared_prefix) / panel_rows;
                signal(shared + shared_workers, shared_workers, 8 + p / 4, 1u << (8 * (3 - p % 4)));
            }
#endif
#ifdef NEMO_FRONT_CLOCK
            stamp_input(start + 32);
#endif
#ifdef NEMO_GATE_PANELS
            if constexpr (role == 24) {
#if NEMO_SCORE_L1 == 2
                // Release the 32 exact recipients of this tile. A second
                // selector still waits for both increments on its core.
                for (uint32_t r = 0; r < 32; ++r) {
                    const auto row = start + r;
                    const auto xy = arg(tilers + route_slice::score_peer(row));
                    const auto amount = row >= 112 ? 1u : 1u << route_slice::shift(row / 56);
                    noc_semaphore_inc(get_noc_addr(xy >> 16, xy & 65535, get_semaphore(4)), amount);
                }
                noc_async_atomic_barrier();
#else
                // Release each newly complete slice. A partial final tile
                // may cross one boundary and finish a second short slice.
                constexpr uint32_t n = route_slice::release;
#if defined(NEMO_DIAGONALS) && (NEMO_DIAGONALS & 2)
                // Rows are emitted out of order inside a 128-row block.
                // Never expose a partially populated routing slice.
                const uint32_t done = (start + 32) / 128 * 128;
                const uint32_t previous = start / 128 * 128;
#else
                const uint32_t done = start + 32, previous = start;
#endif
                const uint32_t ready = start + 32 >= batch ? (batch + n - 1) / n : done / n;
                for (uint32_t p = previous / n; p < ready; ++p) {
#ifdef NEMO_SHORT_ROUTE
                    // The last tile releases rows 56..111 and 112..127.
                    // Only the latter belong to the 16 shortcut helpers.
                    static_assert(batch == 128 && n == 56 && shared_workers == 16);
                    if (p == 2) {
                        signal(tilers + 56, 16, 4);
                        continue;
                    }
#endif
                    signal(shared + shared_workers, 56, 4 + p / route_slice::slots, 1u << route_slice::shift(p));
                }
#endif
            }
#endif
#ifdef NEMO_EXPAND_ROWS
            constexpr uint32_t release = NEMO_EXPAND_ROWS;
            static_assert(release % (blocks * 32) == 0 && NEMO_MOE_WINDOW % release == 0);
#else
            constexpr uint32_t release = NEMO_MOE_WINDOW;
#endif
            const bool finished = (start + blocks * 32) % release == 0 || start + blocks * 32 >= batch;
#ifdef NEMO_SPLIT_EXPAND
            // Once W2 joins, every participant produces just one block
            // per half. Both teams signal the same half's counter.
            const bool publish = start >= expansion::split || finished;
#else
            const bool publish = finished;
#endif
            if (pass == 2 && publish) {
#ifndef NEMO_GUARD_PROJECTION
                if constexpr (role == 0) {
                    constexpr uint32_t stride = batch > 2048 ? 256 : NEMO_MOE_WINDOW;
                    if (start < 16 * stride) {
                        events::stamp(8 + start / stride);
                    }
                }
#endif
#ifdef NEMO_EXPAND_ROWS
                // A helper cannot release the next panel's input before
                // consuming all of this panel's residuals. Each counter
                // therefore has exactly one outstanding generation.
                signal(workers, helpers, 4 + start % NEMO_MOE_WINDOW / release);
#elif defined(NEMO_PAIR_TAIL)
                signal(workers, helpers, 7 - start / NEMO_MOE_WINDOW % 2);
#else
                signal(workers, helpers, 7);
#endif
            }
        }
        if constexpr (role == 0) {
            events::stamp(2 + pass * 2);
#ifdef NEMO_GUARD_PROJECTION
            if (index == 0) {
                events::check(pass);
            }
#endif
        }
#ifdef NEMO_PARALLEL_ROUTE
        if constexpr (role == 24) {
#ifndef NEMO_GATE_PANELS
            signal(shared + shared_workers, 56, 4);
#endif
        } else if constexpr (role == 32) {
            // Consumers reorder their own latent column after this returns.
#else
        if constexpr (role != 0) {
            signal(workers, helpers, 4);
#endif
        } else if (pass == 0) {
#if NEMO_SPLIT_SHARED != 1
            signal(shared, shared_workers, 4);
#endif
        } else if (pass == 1) {
#if !defined(NEMO_STREAM_SHARED) && !defined(NEMO_W2_QUARTERS)
            signal(fabric, links, 6);
#endif
        }
    }
    if constexpr (role == 0) {
        if (index == 0) {
#if NEMO_SPLIT_SHARED == 2
            events::flush(57);
#else
            events::flush(4);
#endif
        }
    }
}
}  // namespace projection
