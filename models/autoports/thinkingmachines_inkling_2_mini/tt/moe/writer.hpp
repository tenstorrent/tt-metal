// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once

#include "../kernels/stream.hpp"
#ifdef INK_MOE_FOLD_PAIR
#include "fold_pair.hpp"
#endif
#include "api/dataflow/dataflow_api.h"
#include "api/dataflow/dataflow_buffer.h"
#include "api/dataflow/endpoints.h"
#include "api/semaphore.h"
#ifdef INK_MOE_B1_CAST
#include "b1_cast.hpp"
#endif
#if defined(INK_MOE_PUSH) || defined(INK_MOE_TANDEM) || defined(INK_MOE_TWIN)
#include "overlap.hpp"
#endif

namespace ink::moe {
using Words = volatile tt_l1_ptr uint32_t*;

#ifdef INK_MOE_FOLD_ONE
#if !defined(INK_MOE_SINGLE) || !defined(INK_MOE_EARLY) || !defined(INK_MOE_FOLD_ACT) ||                          \
    !defined(INK_MOE_FOLD_PAIR) || !defined(INK_MOE_TRIM) || defined(INK_MOE_ROWSEND) || defined(INK_MOE_PUSH) || \
    defined(INK_MOE_RELAY) || defined(INK_MOE_ROWCAST) || defined(INK_MOE_FORWARD)
#error "Nine-row exchange needs early folded B1 without forwarding"
#endif
#endif

#if defined(INK_MOE_FOLD_LINE) || defined(INK_MOE_CACHE_LINE)
#ifdef INK_MOE_CACHE_LINE
#if INK_MOE_LINE_ROWS != 1 || !defined(INK_MOE_EARLY) || !defined(INK_MOE_SINGLE) || defined(INK_MOE_FOLD) ||     \
    defined(INK_MOE_ROWSEND) || defined(INK_MOE_RELAY) || defined(INK_MOE_ROWCAST) || defined(INK_MOE_FORWARD) || \
    defined(INK_MOE_PACKET)
#error "Ordered compact transfer requires a direct single-token exchange"
#endif
#else
#if !defined(INK_MOE_LINE_ROWS) || INK_MOE_LINE_ROWS < 1 || INK_MOE_LINE_ROWS > 3 || !defined(INK_MOE_FOLD) || \
    defined(INK_MOE_FOLD_ACT) || defined(INK_MOE_PACKET) || defined(INK_MOE_FORWARD)
#error "Compact face reads require one to three unexpanded folded rows"
#endif
#endif
constexpr unsigned line_bytes = 128 * INK_MOE_LINE_ROWS;
inline void compact_faces(uint32_t destination, uint32_t source) {
    auto* out = reinterpret_cast<Words>(destination);
    auto* input = reinterpret_cast<const volatile tt_l1_ptr uint32_t*>(source);
    for (unsigned f = 0; f < 4; ++f) {
        for (unsigned row = 0; row < INK_MOE_LINE_ROWS; ++row) {
            uint32_t v[8];
#pragma GCC unroll 8
            for (unsigned i = 0; i < 8; ++i) {
                v[i] = input[128 * f + 8 * row + i];
            }
#pragma GCC unroll 8
            for (unsigned i = 0; i < 8; ++i) {
                out[8 * (f * INK_MOE_LINE_ROWS + row) + i] = v[i];
            }
        }
    }
}
#endif

// Each row owner gets 128 unbiased scores followed by 128 biased scores.
// Use a monotone integer key on the latter. Strict comparisons break ties
// by smaller expert index. The selected raw scores are still full FP32.
inline void route(Words scores, Words record) {
    uint32_t keys[8] = {};
    uint32_t ids[8] = {};
    for (uint32_t i = 0; i < 128; ++i) {
        const uint32_t bits = scores[128 + i];
        const uint32_t key = bits >> 31 ? ~bits : (bits ^ 0x80000000u);
        if (key > keys[7]) {
#ifdef INK_MOE_ROUTE
            // Keep the candidate list in registers and use strict comparisons
            // in score order. The first ID wins ties, as in the scalar loop.
#pragma GCC unroll 8
            for (int pos = 7; pos >= 0; --pos) {
                if (pos == 0 || key <= keys[pos - 1]) {
                    keys[pos] = key;
                    ids[pos] = i;
                    break;
                }
                keys[pos] = keys[pos - 1];
                ids[pos] = ids[pos - 1];
            }
#else
            uint32_t pos = 7;
            while (pos != 0 && key > keys[pos - 1]) {
                keys[pos] = keys[pos - 1];
                ids[pos] = ids[pos - 1];
                --pos;
            }
            keys[pos] = key;
            ids[pos] = i;
#endif
        }
    }
    // BRISC has no scalar FPU. Align the significands to the largest
    // exponent and keep four extra bits in the sum (9 terms fit uint32).
    constexpr uint32_t eps = 0x1e3ce508u;  // 1e-20f
    uint32_t largest = eps;
    for (uint32_t i = 0; i < 8; ++i) {
        keys[i] = scores[ids[i]];
        largest = keys[i] > largest ? keys[i] : largest;
        record[i] = ids[i];
    }
    const uint32_t exponent = largest >> 23;
    uint32_t sum = 0;
    for (uint32_t i = 0; i <= 8; ++i) {
        const uint32_t v = i == 8 ? eps : keys[i];
        const uint32_t shift = exponent - (v >> 23);
        const uint32_t mant = (v & 0x7fffff) | 0x800000;
        sum += shift >= 28 ? 0 : (mant << 4) >> shift;
    }
#ifdef INK_MOE_NORM
    // S is the positive sum in units of 2^(exponent-127-27).
    // Normalize d into [2^31,2^32), then approximate 2^62/d from
    // a 16-bit integer divide and one Newton correction. This lets all
    // eight selected experts use the full denominator and a shared reciprocal.
    auto high = [](uint32_t a, uint32_t b) { return uint32_t((uint64_t(a) * b) >> 32); };
    const uint32_t left = __builtin_clz(sum);
    const uint32_t d = sum << left;
    const uint32_t seed = (0xffffffffu / (d >> 16)) << 14;
    const uint32_t factor = (1u << 31) - high(d, seed);
    const uint32_t inv = high(seed << 1, factor << 1);
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t shift = exponent - (keys[i] >> 23);
        const uint32_t mant = (keys[i] & 0x7fffff) | 0x800000;
        // Weight = 128*mant/sum * 2^-shift = q * 2^(left-31-shift).
        const uint32_t q = high(mant << 8, inv);
        const uint32_t log = 31 - __builtin_clz(q);
        const uint32_t rounded = (q + (1u << (log - 24))) >> (log - 23);
        const uint32_t e = 96 + left + log;
        record[8 + i] = shift >= e || !keys[i] ? 0 : ((e - 1 - shift) << 23) + rounded;
    }
#else
    // Form the quotient with 19 fractional bits before applying the
    // exponent difference. The route scale of 8 changes -19 to -16.
    const uint32_t denominator = (sum + 16384) >> 15;
    for (uint32_t i = 0; i < 8; ++i) {
        const uint32_t shift = exponent - (keys[i] >> 23);
        const uint32_t mant = (keys[i] & 0x7fffff) | 0x800000;
        const uint32_t q = (mant << 8) / denominator;
        const uint32_t log = 31 - __builtin_clz(q);
        record[8 + i] = shift >= 111 + log || !keys[i] ? 0 : ((110 + log - shift) << 23) + (q << (23 - log));
    }
#endif
}

template <bool Profile = false, typename Pair = uint32_t>
inline void writer(uint32_t worker, uint32_t rows, [[maybe_unused]] const Pair& pair = {}) {
    // QB2 worker columns 7 and 8 are translated past the two non-worker
    // columns. Keep both the send and receive sides within the two
    // rectangles checked on each mesh rank by validate_grid.
    auto column = [](uint32_t i) { return i % 9 + (i % 9 >= 7 ? 2 : 0); };
    const uint32_t x0 = my_x[0] - column(worker);
    const uint32_t y0 = my_y[0] - worker / 9;
    const Noc noc;
    Semaphore<> stripe_count(5), epoch(6), arrivals(7);
    DataflowBuffer scratch(42), scores(44), scales(45), source(46), gathered(47);
    const uint32_t base = scratch.get_write_ptr();
    const auto storage = reinterpret_cast<Words>(base);
    const auto schedule = storage + 1024;
    const auto matrix = schedule + 256;
    auto mark = [&](uint32_t index) {
        if constexpr (Profile) {
            storage[768 + index] = get_timestamp_32b();
        }
    };
    mark(0);

    constexpr bool reverse = noc_index != 0;
    const uint32_t sy = reverse ? y0 + 7 : y0;
    const uint32_t ey = reverse ? y0 : y0 + 7;
    auto release = [&](uint32_t value) {
        epoch.set(value);
        epoch.set_multicast<NocOptions::MCAST_INCL_SRC>(noc, reverse ? x0 + 6 : x0, sy, reverse ? x0 : x0 + 6, ey, 56);
        epoch.set_multicast(noc, reverse ? x0 + 10 : x0 + 9, sy, reverse ? x0 + 9 : x0 + 10, ey, 16);
        noc.async_write_barrier();
    };
    auto barrier = [&](uint32_t count, uint32_t value) {
        arrivals.up(noc, x0, y0, 1);
        if (worker == 0) {
            arrivals.wait_min(count);
            release(value);
        } else {
            epoch.wait_min(value);
        }
    };

    // All workers have retired earlier uses of the shared routing scratch.
    barrier(72, 1);
    mark(1);
#ifdef INK_MOE_GROUP
    // CB42 pages 1..4 hold the four FP32 contributions, with the
    // timing records and incoming score vectors left in page zero.
    // Credit 16 distinguishes these messages from at most four
    // concurrent score deliveries on semaphore 5.
    if (worker < 16) {
        scores.wait_front(2);
        noc.async_write(
            scores,
            UnicastEndpoint{},
            4096,
            {},
            {.noc_x = x0 + column(worker % 4), .noc_y = y0, .addr = base + 4096 * (1 + worker / 4)});
        noc.async_write_barrier();
        scores.pop_front(2);
        stripe_count.up(noc, x0 + column(worker % 4), y0, 16);
        if (worker < 4) {
            scratch.reserve_back(6);
            stripe_count.wait_min(64);
            scratch.push_back(6);
            if (worker >= rows) {
                stripe_count.set(0);
            }
        }
    }
#endif
#ifdef INK_MOE_EARLY
    // This scratch is available after all writers retire normalization.
    // Start clearing the unused faces while the router projection runs.
    if (rows <= 16) {
        gathered.reserve_back(72);
#if !defined(INK_MOE_FOLD_FAN) && !defined(INK_MOE_FOLD_ONE)
        noc.async_write_zeros(gathered, 72 * 2048);
#endif
#ifdef INK_MOE_FOLD_SHORT
        // The same scale tile rotates once per wave. Initialize the
        // inactive rows once, while routing is still in flight.
        noc.async_write_zeros(scales, 4096);
#endif
        noc.write_zeros_l1_barrier();
    }
#endif
#if defined(INK_MOE_PUSH) || defined(INK_MOE_B1_CAST)
#ifndef INK_MOE_EARLY
#error "INK_MOE_PUSH requires INK_MOE_EARLY for the shared receive buffer"
#endif
    // On B1, all receivers must have finished clearing CB47 before
    // worker 0 releases the schedule. Count these arrivals under routing.
    if (rows == 1) {
        arrivals.up(noc, x0, y0, 1);
    }
    const uint32_t scheduled = 72 + rows + (rows == 1 ? 72 : 0);
#else
    const uint32_t scheduled = 72 + rows;
#endif
#ifdef INK_MOE_GROUP
    // The score pair retires every scratch read before the schedule
    // matrix can be cleared on worker zero.
    if (worker < 4) {
        scores.wait_front(2);
    }
#endif
    if (worker == 0) {
        noc.async_write_zeros(scratch, 128 * 32 * 4, {.offset_bytes = 5120});
        noc.write_zeros_l1_barrier();
    }
    if (worker < 4) {
        scores.wait_front(2);
        mark(2);
        for (uint32_t row = 0; row < rows; ++row) {
            for (uint32_t tile = 0; tile < 2; ++tile) {
                for (uint32_t face = 0; face < 2; ++face) {
                    const uint32_t src = tile * 4096 + (row / 16) * 2048 + face * 1024 + (row % 16) * 64;
                    const uint32_t dst = base + tile * 512 + worker * 128 + face * 64;
                    noc.async_write(
                        scores,
                        UnicastEndpoint{},
                        64,
                        {.offset_bytes = src},
                        {.noc_x = x0 + column(row), .noc_y = y0 + row / 9, .addr = dst});
                }
            }
        }
        noc.async_write_barrier();
        scores.pop_front(2);
        for (uint32_t row = 0; row < rows; ++row) {
            stripe_count.up(noc, x0 + column(row), y0 + row / 9, 1);
        }
    }
    if (worker < rows) {
#ifdef INK_MOE_GROUP
        if (worker < 4) {
            stripe_count.wait(68);
            // All partials and scores retired. Restore the expected
            // count before admitting any subsequent expert messages.
            stripe_count.set(4);
        } else
#endif
        {
            stripe_count.wait(4);
        }
        mark(3);
        const uint32_t record = 1024 + worker * 64;
        route(storage, storage + record / 4);
        mark(4);
        if (worker != 0) {
            noc.async_write(
                scratch,
                UnicastEndpoint{},
                64,
                {.offset_bytes = record},
                {.noc_x = x0, .noc_y = y0, .addr = base + record});
            noc.async_write_barrier();
        }
        arrivals.up(noc, x0, y0, 1);
    }
    if (worker == 0) {
        arrivals.wait_min(scheduled);
#ifdef INK_MOE_ROUTE
        if (rows == 1) {
            // The eight top IDs are distinct. Count the smaller IDs to
            // recover the same ascending order without scanning 128 bits.
            const auto record = storage + 256;
            schedule[0] = 1;
            schedule[129] = 8;
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t expert = record[k];
                uint32_t slot = 0;
#pragma GCC unroll 8
                for (uint32_t j = 0; j < 8; ++j) {
                    slot += record[j] < expert;
                }
                schedule[1 + slot] = expert;
                matrix[32 * slot] = record[8 + k];
#ifdef INK_MOE_FOLD
                matrix[32 * slot + 31] = 1;
#endif
            }
        } else {
#endif
#ifdef INK_MOE_FOLD
            // One sorted slot per three selected tokens. Keep a
            // packed vector of 1-based row IDs at the end of its scale row.
            uint32_t cursors[128] = {};
            for (uint32_t row = 0; row < rows; ++row) {
                const auto record = storage + 256 + row * 16;
                for (uint32_t k = 0; k < 8; ++k) {
                    ++cursors[record[k]];
                }
            }
            uint32_t count = 0;
            for (uint32_t expert = 0; expert < 128; ++expert) {
                const unsigned groups = (cursors[expert] + 2) / 3;
                cursors[expert] = count * 3;
                for (unsigned g = 0; g < groups; ++g) {
                    schedule[1 + count++] = expert;
                }
            }
            schedule[129] = (count - 1) % 8 + 1;
            while (count % 8) {
                schedule[1 + count++] = 0;
            }
            schedule[0] = count / 8;
            for (uint32_t row = 0; row < rows; ++row) {
                const auto record = storage + 256 + row * 16;
                for (uint32_t k = 0; k < 8; ++k) {
                    const unsigned pos = cursors[record[k]]++;
                    const unsigned slot = pos / 3;
                    const unsigned lane = pos % 3;
                    matrix[32 * slot + lane] = record[8 + k];
                    matrix[32 * slot + 31] = matrix[32 * slot + 31] | ((row + 1) << (5 * lane));
                }
            }
#else
        uint32_t seen[4] = {};
        for (uint32_t row = 0; row < rows; ++row) {
            const auto record = storage + 256 + row * 16;
            for (uint32_t k = 0; k < 8; ++k) {
                const uint32_t e = record[k];
                seen[e >> 5] |= 1u << (e & 31);
            }
        }
        // Sort once for all rows. The last wave may have unused slots.
        uint32_t count = 0;
        uint32_t slots[128];
        for (uint32_t i = 0; i < 128; ++i) {
            if (seen[i >> 5] & (1u << (i & 31))) {
                slots[i] = count;
                schedule[1 + count++] = i;
            }
        }
#ifdef INK_MOE_TRIM
        schedule[129] = (count - 1) % 8 + 1;
#endif
        while (count % 8) {
            schedule[1 + count++] = 0;
        }
        schedule[0] = count / 8;
        for (uint32_t row = 0; row < rows; ++row) {
            const auto record = storage + 256 + row * 16;
            for (uint32_t k = 0; k < 8; ++k) {
                matrix[slots[record[k]] * 32 + row] = record[8 + k];
            }
        }
#endif
#ifdef INK_MOE_ROUTE
        }
        const uint32_t bytes = 1024 + schedule[0] * 1024;
#else
        const uint32_t bytes = 1024 + count * 128;
#endif
#if defined(INK_MOE_PUSH) || defined(INK_MOE_SINGLE)
        schedule[130] = rows;
#endif
#if defined(INK_MOE_FOLD_KEEP) || defined(INK_MOE_FOLD_MATES)
        const unsigned selected = (schedule[0] - 1) * 8 + schedule[129];
        for (unsigned offset = 0; offset < selected; offset += 8) {
            schedule[131 + offset / 8] = reuse_plan(schedule + 1 + offset, selected - offset);
        }
#endif
        auto broadcast = [&](uint32_t left, uint32_t right, uint32_t peers) {
            noc.async_write_multicast(
                scratch,
                MulticastEndpoint{},
                bytes,
                peers,
                {.offset_bytes = 4096},
                {.noc_x_start = reverse ? right : left,
                 .noc_y_start = sy,
                 .noc_x_end = reverse ? left : right,
                 .noc_y_end = ey,
                 .addr = base + 4096});
        };
        broadcast(x0, x0 + 6, 55);
        broadcast(x0 + 9, x0 + 10, 16);
        noc.async_write_barrier();
        release(2);
    } else {
        epoch.wait_min(2);
    }

    mark(5);
    const uint32_t waves = schedule[0];
#ifdef INK_MOE_PUSH
    const uint32_t stripe = rows == 1 ? exchange_rows(worker) : worker;
#else
    const uint32_t stripe = worker;
#endif
#ifdef INK_MOE_FOLD_MATES
    unsigned expected = worker < rows ? 4 : 0;
#endif
    for (uint32_t wave = 0; wave < waves; ++wave) {
#ifdef INK_MOE_EARLY
        if (wave > 0 || rows > 16) {
            gathered.reserve_back(72);
        }
#else
        gathered.reserve_back(72);
        if (wave == 0 && rows <= 16) {
            // The buffer always cycles by its entire capacity. Zero the
            // unused faces once while the reader streams gate/up.
            noc.async_write_zeros(gathered, 72 * 2048);
            noc.write_zeros_l1_barrier();
        }
#endif
#ifdef INK_MOE_FORWARD
        // Every peer must reserve its entire receive buffer before
        // the first sender writes into any row of the new wave.
#ifdef INK_MOE_PUSH
        if (rows != 1)
#endif
        {
            barrier(scheduled + 72 * (2 * wave + 1), 3 + 2 * wave);
        }
#endif
#ifdef INK_MOE_TRIM
        const uint32_t live = wave + 1 == waves ? schedule[129] : 8;
        const bool active = worker < 9 * live;
        if (active) {
#endif
#ifdef INK_MOE_EARLY
#ifdef INK_MOE_WRITER_ROWS
#ifdef INK_MOE_FOLD_MATES
            const unsigned role = pair_role(schedule[131 + wave], worker / 9);
            if (role) {
                stripe_count.up(noc, my_x[0], peer_y(role), 16);
            }
#endif
#ifdef INK_MOE_FOLD_BOTH
            {
#else
            if (worker < 9 * INK_MOE_WRITER_ROWS) {
#endif
                const uint32_t expert = schedule[1 + wave * 8 + stripe / 9];
#ifndef INK_MOE_FOLD_BOTH
                mark(64 + 3 * wave);
#endif
#ifdef INK_MOE_FOLD_PAIR
#ifdef INK_MOE_FOLD_MATES
                if (role) {
                    share_pair<51>(pair, (expert * 9 + worker % 9) * 144, role, expected);
                } else
#endif
                {
                    stream_pair<51>(pair, (expert * 9 + worker % 9) * 144, worker);
                }
#else
                ink::stream<51, 144, 8>(pair, (expert * 9 + worker % 9) * 144);
#endif
#ifdef INK_MOE_FOLD_BOTH
                mark(paired_fetch(worker) ? 128 + wave : 65 + 3 * wave);
#else
                mark(65 + 3 * wave);
#endif
            }
#if defined(INK_MOE_TANDEM) || defined(INK_MOE_TWIN)
            if (split_w13(worker)) {
                const uint32_t expert = schedule[1 + wave * 8 + stripe / 9];
                // Gate only. The up weights occupy CB48 on the reader.
                ink::stream<51, 72, 8>(pair, (expert * 9 + worker % 9) * 144);
                mark(128 + wave);
            }
#endif
#endif
#endif
            scales.reserve_back(1);
            const auto tile = reinterpret_cast<Words>(scales.get_write_ptr());
            const auto scale = matrix + 32 * (wave * 8 + stripe / 9);
#ifdef INK_MOE_FOLD_SHORT
#if !defined(INK_MOE_FOLD) || !defined(INK_MOE_EARLY)
#error "The reduced scale copy requires early folded decode"
#endif
            for (uint32_t row = 0; row < 3; ++row) {
#else
            for (uint32_t row = 0; row < 32; ++row) {
#endif
#ifdef INK_MOE_FOLD
                const uint32_t value = row < 3 ? scale[row] : 0;
#else
                const uint32_t value = scale[row];
#endif
                const uint32_t offset = (row / 16) * 512 + (row % 16) * 16;
#pragma GCC unroll 16
                for (uint32_t j = 0; j < 16; ++j) {
                    tile[offset + j] = value;
                    tile[offset + j + 256] = value;
                }
            }
            scales.push_back(1);
#ifndef INK_MOE_EARLY
#ifdef INK_MOE_WRITER_ROWS
            if (worker < 9 * INK_MOE_WRITER_ROWS) {
                const uint32_t expert = schedule[1 + wave * 8 + stripe / 9];
#ifndef INK_MOE_FOLD_BOTH
                mark(64 + 3 * wave);
#endif
#ifdef INK_MOE_FOLD_PAIR
                stream_pair<51>(pair, (expert * 9 + worker % 9) * 144, worker);
#else
                ink::stream<51, 144, 8>(pair, (expert * 9 + worker % 9) * 144);
#endif
                mark(65 + 3 * wave);
            }
#endif
#endif
            // Ping-pong the source so a fast producer can advance one wave
            // while its peers are reading the previous one. The next barrier
            // covers all 72 peers' reads before a slot is reused.
            source.wait_front(1);
#ifdef INK_MOE_TRIM
        }
#endif
#if defined(INK_MOE_FOLD_LINE) || defined(INK_MOE_CACHE_LINE)
        // Two compact stripes at the end of the six-page routing
        // scratch remain outside even the longest 128-slot schedule.
        const uint32_t line = base + 6 * 4096 - (2 - wave % 2) * line_bytes;
        if (active) {
            compact_faces(line, source.get_read_ptr());
        }
#endif
        mark(6 + wave * 3);
#ifdef INK_MOE_PUSH
        if (rows == 1) {
            // Early producers publish only the first row of each active
            // face into disjoint tiles of the reserved receive buffers.
#ifdef INK_MOE_LOW_A
            [[maybe_unused]] constexpr uint32_t faces = 4;
#else
            constexpr uint32_t faces = 2;
#endif
            if (stripe < pushed) {
                const uint32_t dst = gathered.get_write_ptr() + stripe * 2048;
                for (uint32_t j = 0; j < 72; ++j) {
                    const uint32_t peer = (j + worker) % 72;
#if defined(INK_MOE_FOLD_LINE) || defined(INK_MOE_CACHE_LINE)
                    noc.async_write(
                        UnicastEndpoint{},
                        UnicastEndpoint{},
                        line_bytes,
                        {.addr = line},
                        {.noc_x = x0 + column(peer), .noc_y = y0 + peer / 9, .addr = dst});
#elif defined(INK_MOE_PACKET)
                    const uint32_t src = source.get_read_ptr();
                    noc_async_write_one_packet_set_state(get_noc_addr(x0 + column(peer), y0 + peer / 9, dst), 32);
#pragma GCC unroll 4
                    for (uint32_t face = 0; face < faces; ++face) {
                        noc_async_write_one_packet_with_state(src + face * 512, dst + face * 512);
                    }
#else
#pragma GCC unroll 4
                    for (uint32_t face = 0; face < faces; ++face) {
                        noc.async_write<NocOptions::DEFAULT, 32>(
                            source,
                            UnicastEndpoint{},
                            32,
                            {.offset_bytes = face * 512},
                            {.noc_x = x0 + column(peer), .noc_y = y0 + peer / 9, .addr = dst + face * 512});
                    }
#endif
                }
                noc.async_write_barrier();
                mark(56);
            }
            if (stripe < prefix) {
                arrivals.up(noc, x0, y0, 1);
            } else {
                // All score stripes have arrived on worker 0 by epoch 2.
                stripe_count.up(noc, x0, y0, 1);
            }
            if (worker == 0) {
                arrivals.wait_min(scheduled + prefix);
                release(3);
            } else {
                epoch.wait_min(3);
            }
            gathered.push_back(pushed);
            mark(7);
            auto pull = [&](uint32_t first, uint32_t n) {
                // Push advanced the local write pointer past the ready tiles.
                // Pull the tail while math consumes that ordered prefix.
                for (uint32_t j = 0; j < n; ++j) {
                    const uint32_t tail_index = (j + worker) % n;
                    const uint32_t peer = exchange_rows(first + tail_index);
#if defined(INK_MOE_FOLD_LINE) || defined(INK_MOE_CACHE_LINE)
                    noc.async_read(
                        UnicastEndpoint{},
                        gathered,
                        line_bytes,
                        {.noc_x = x0 + column(peer), .noc_y = y0 + peer / 9, .addr = line},
                        {.offset_bytes = tail_index * 2048});
#elif defined(INK_MOE_PACKET)
                    const uint32_t src = source.get_read_ptr();
                    const uint32_t dst = gathered.get_write_ptr() + tail_index * 2048;
                    noc_async_read_one_packet_set_state(get_noc_addr(x0 + column(peer), y0 + peer / 9, src), 32);
#pragma GCC unroll 4
                    for (uint32_t face = 0; face < faces; ++face) {
                        noc_async_read_one_packet_with_state(src + face * 512, dst + face * 512);
                    }
#else
#pragma GCC unroll 4
                    for (uint32_t face = 0; face < faces; ++face) {
                        noc.async_read<NocOptions::DEFAULT, 32>(
                            UnicastEndpoint{},
                            gathered,
                            32,
                            {.noc_x = x0 + column(peer),
                             .noc_y = y0 + peer / 9,
                             .addr = source.get_read_ptr() + face * 512},
                            {.offset_bytes = tail_index * 2048 + face * 512});
                    }
#endif
                }
                noc.async_read_barrier();
                gathered.push_back(n);
            };
            if constexpr (prefix > pushed) {
                pull(pushed, prefix - pushed);
            }
            constexpr uint32_t remaining = 72 - prefix;
            if (worker == 0) {
                stripe_count.wait(4 + remaining);
                release(4);
            } else {
                epoch.wait_min(4);
            }
            mark(57);
            pull(prefix, remaining);
            mark(8);
            source.pop_front(1);
            continue;
        }
#endif
#ifdef INK_MOE_RELAY
        // Each row first gathers its own nine live stripes in exact
        // channel order. Then each column receives all participating
        // rows at the destination offsets expected by W2.
        barrier(scheduled + 72 * (2 * wave + 1), 3 + 2 * wave);
        mark(7 + wave * 3);
#ifdef INK_MOE_TRIM
        if (active)
#endif
        {
            const uint32_t base_slot = (worker / 9) * 9 * 2048;
            for (uint32_t k = 0; k < 9; ++k) {
                const uint32_t peer = (worker + k) % 9;
                noc.async_read(
                    UnicastEndpoint{},
                    gathered,
                    2048,
                    {.noc_x = x0 + column(peer), .noc_y = y0 + worker / 9, .addr = source.get_read_ptr()},
                    {.offset_bytes = base_slot + peer * 2048});
            }
            noc.async_read_barrier();
            const uint32_t xc = x0 + column(worker);
            const uint32_t addr = gathered.get_write_ptr() + base_slot;
            noc.async_write_multicast(
                UnicastEndpoint{},
                MulticastEndpoint{},
                9 * 2048,
                7,
                {.addr = addr},
                {.noc_x_start = xc, .noc_y_start = sy, .noc_x_end = xc, .noc_y_end = ey, .addr = addr});
            noc.async_write_barrier();
        }
        barrier(scheduled + 72 * (2 * wave + 2), 4 + 2 * wave);
#elif defined(INK_MOE_ROWCAST) || defined(INK_MOE_ROWSEND)
#ifdef INK_MOE_FOLD_LINE
        constexpr uint32_t row_bytes = 9 * line_bytes;
#else
        constexpr uint32_t row_bytes = 9 * 2048;
#endif
#ifdef INK_MOE_FORWARD
        const uint32_t slot = gathered.get_write_ptr() + (worker / 9) * row_bytes;
#else
        // Attention retired all 24 CB3 tiles before MoE. Two nine-tile
        // rows allow senders to advance a wave while peers pull the
        // preceding row. The next barrier retires every such pull.
#ifdef INK_MOE_PLANES
        // CB3 is the live expert mask ring. The independent CB55
        // scratch retains the two consecutive rows during handoff.
        const uint32_t slot = DataflowBuffer(55).get_write_ptr() + (wave % 2) * row_bytes;
#else
        const uint32_t slot = DataflowBuffer(3).get_write_ptr() + (wave % 2) * row_bytes;
#endif
#endif
        const uint32_t xc = x0 + column(worker);
        const uint32_t yc = y0 + worker / 9;
        if (active) {
#ifdef INK_MOE_FOLD_LINE
            const uint32_t dst = slot + (worker % 9) * line_bytes;
            for (uint32_t j = 0; j < 9; ++j) {
                noc.async_write(
                    UnicastEndpoint{},
                    UnicastEndpoint{},
                    line_bytes,
                    {.addr = line},
                    {.noc_x = x0 + column(worker + j), .noc_y = yc, .addr = dst});
            }
#else
            const uint32_t dst = slot + (worker % 9) * 2048;
#ifdef INK_MOE_ROWSEND
            for (uint32_t j = 0; j < 9; ++j) {
                noc.async_write(
                    source, UnicastEndpoint{}, 2048, {}, {.noc_x = x0 + column(worker + j), .noc_y = yc, .addr = dst});
            }
#else
            auto send = [&](uint32_t left, uint32_t right) {
                const uint32_t size = right - left + 1;
                const uint32_t start = reverse ? right : left;
                const uint32_t end = reverse ? left : right;
                if (left <= xc && xc <= right) {
                    noc.async_write_multicast<NocOptions::MCAST_INCL_SRC>(
                        source,
                        MulticastEndpoint{},
                        2048,
                        size,
                        {},
                        {.noc_x_start = start, .noc_y_start = yc, .noc_x_end = end, .noc_y_end = yc, .addr = dst});
                } else {
                    noc.async_write_multicast(
                        source,
                        MulticastEndpoint{},
                        2048,
                        size,
                        {},
                        {.noc_x_start = start, .noc_y_start = yc, .noc_x_end = end, .noc_y_end = yc, .addr = dst});
                }
            };
            send(x0, x0 + 6);
            send(x0 + 9, x0 + 10);
#endif
#endif
            noc.async_write_barrier();
#ifdef INK_MOE_FORWARD
            // No score messages remain after the schedule. All rows are
            // live until the last wave. A row can therefore count nine
            // additional stripes per completed wave, including its own.
            for (uint32_t j = 0; j < 9; ++j) {
                stripe_count.up(noc, x0 + column(worker + j), yc, 1);
            }
            stripe_count.wait_min((worker < rows ? 4 : 0) + 9 * (wave + 1));
#endif
        }
#ifdef INK_MOE_FORWARD
        mark(7 + wave * 3);
        if (active) {
#ifdef INK_MOE_COLUMNSEND
            for (uint32_t j = 1; j < 8; ++j) {
                const uint32_t y = y0 + (worker / 9 + j) % 8;
                noc.async_write(
                    UnicastEndpoint{},
                    UnicastEndpoint{},
                    row_bytes,
                    {.addr = slot},
                    {.noc_x = xc, .noc_y = y, .addr = slot});
            }
#else
            noc.async_write_multicast(
                UnicastEndpoint{},
                MulticastEndpoint{},
                row_bytes,
                7,
                {.addr = slot},
                {.noc_x_start = xc, .noc_y_start = sy, .noc_x_end = xc, .noc_y_end = ey, .addr = slot});
#endif
            noc.async_write_barrier();
        }
        barrier(scheduled + 72 * (2 * wave + 2), 4 + 2 * wave);
#else
        barrier(scheduled + 72 * (wave + 1), 3 + wave);
        mark(7 + wave * 3);
        for (uint32_t j = 0; j < live; ++j) {
            const uint32_t peer = (worker / 9 + j) % live;
            noc.async_read(
                UnicastEndpoint{},
                gathered,
                row_bytes,
                {.noc_x = xc, .noc_y = y0 + peer, .addr = slot},
                {.offset_bytes = peer * row_bytes});
        }
        noc.async_read_barrier();
#endif
#else
#ifdef INK_MOE_B1_CAST
        // Epoch 2 follows all reservations and zero fills. B1 has
        // exactly one complete wave. Release the activation ring
        // only when all remote writes have been acknowledged.
#ifdef INK_MOE_CACHE_LINE
        const uint32_t src_addr = line;
#else
        const uint32_t src_addr = source.get_read_ptr();
#endif
        publish_one(noc, worker, x0, y0, src_addr, gathered.get_write_ptr());
        barrier(scheduled + 72, 3);
        mark(7);
#elif defined(INK_MOE_FOLD_ONE) && defined(INK_MOE_ONE_SEND)
        // B1 has exactly one wave. All peers retired earlier uses of
        // CB47 before the initial epoch. Publish only active face rows
        // into disjoint stripe slots and fence before consuming them.
        if (active) {
            const unsigned dst = gathered.get_write_ptr() + worker * 2048;
            for (unsigned j = 0; j < 72; ++j) {
                const unsigned peer = (worker + j) % 72;
                noc.async_write(
                    UnicastEndpoint{},
                    UnicastEndpoint{},
                    512 + 9 * 32,
                    {.addr = source.get_read_ptr()},
                    {.noc_x = x0 + column(peer), .noc_y = y0 + peer / 9, .addr = dst});
            }
            noc.async_write_barrier();
        }
        barrier(scheduled + 72 * (wave + 1), 3 + wave);
        mark(7 + wave * 3);
#elif defined(INK_MOE_FOLD_FAN)
#if !defined(INK_MOE_EARLY) || !defined(INK_MOE_FOLD_LINE) || defined(INK_MOE_PUSH) || defined(INK_MOE_ROWSEND)
#error "Direct publication requires private compact face lines"
#endif
        // Alternate halves of CB47 without changing its full rotation.
        // Before wave w can write, every worker has passed the w-1
        // publication fence, proving all reads from w-2 have retired.
        if (active) {
            const unsigned dst = gathered.get_write_ptr() + (wave % 2) * 36 * 2048 + worker * line_bytes;
            for (unsigned j = 0; j < 72; ++j) {
                const unsigned peer = (worker + j) % 72;
                noc.async_write(
                    UnicastEndpoint{},
                    UnicastEndpoint{},
                    line_bytes,
                    {.addr = line},
                    {.noc_x = x0 + column(peer), .noc_y = y0 + peer / 9, .addr = dst});
            }
            noc.async_write_barrier();
        }
        barrier(scheduled + 72 * (wave + 1), 3 + wave);
        mark(7 + wave * 3);
#else
        barrier(scheduled + 72 * (wave + 1), 3 + wave);
        mark(7 + wave * 3);
#if defined(INK_MOE_FOLD_LINE) || defined(INK_MOE_CACHE_LINE)
        for (unsigned j = 0; j < live * 9; ++j) {
            const unsigned peer = (j + worker) % (live * 9);
            noc.async_read(
                UnicastEndpoint{},
                gathered,
                line_bytes,
                {.noc_x = x0 + column(peer), .noc_y = y0 + peer / 9, .addr = line},
                {.offset_bytes = peer * 2048});
        }
#else
#ifdef INK_MOE_FOLD_ONE
#ifdef INK_MOE_ONE_SPLIT
        constexpr uint32_t bytes = 9 * 32;
#else
        constexpr uint32_t bytes = 512 + 9 * 32;
#endif
#elif defined(INK_MOE_FOLD_ACT)
        constexpr uint32_t bytes = 2048;
#elif defined(INK_MOE_LOW_A)
        const uint32_t bytes = rows == 1 ? 32 : 2048;
#else
        const uint32_t bytes = rows == 1 ? 32 : rows <= 16 ? 1024 : 2048;
#endif
        for (uint32_t j = 0; j < 72; ++j) {
            const uint32_t peer = (j + worker) % 72;
#ifdef INK_MOE_TRIM
            if (peer >= 9 * live) {
                continue;
            }
#endif
            auto read = [&](uint32_t offset) {
                noc.async_read(
                    UnicastEndpoint{},
                    gathered,
                    bytes,
                    {.noc_x = x0 + column(peer), .noc_y = y0 + peer / 9, .addr = source.get_read_ptr() + offset},
                    {.offset_bytes = peer * 2048 + offset});
            };
            read(0);
#ifdef INK_MOE_ONE_SPLIT
            read(512);
#elif !defined(INK_MOE_FOLD_ACT)
            if (rows == 1) {
                read(512);
#ifdef INK_MOE_LOW_A
                read(1024);
                read(1536);
#endif
            }
#endif
        }
#endif
        noc.async_read_barrier();
#endif
#endif
        gathered.push_back(72);
        mark(8 + wave * 3);
#ifdef INK_MOE_TRIM
        if (active)
#endif
        {
            source.pop_front(1);
        }
    }
#ifdef INK_MOE_PUSH
    if (rows == 1) {
        barrier(scheduled + prefix + 72, 5);
    } else
#endif
    {
#if defined(INK_MOE_RELAY) || defined(INK_MOE_FORWARD)
        barrier(scheduled + 72 * (2 * waves + 1), 3 + 2 * waves);
#else
        barrier(scheduled + 72 * (waves + 1), 3 + waves);
#endif
    }
    noc.async_atomic_barrier();
    mark(54);
}
}  // namespace ink::moe
