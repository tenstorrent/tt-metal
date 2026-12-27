// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_rows.hpp"
#if defined(PARTIAL_PAGE) && (!defined(PARALLEL_BUCKET) || !defined(BATCH_ROUTER) || RETAIN_DOWN != 2)
#error "Dynamic expert pages require the counted histogram and batched gate path"
#endif

namespace prompt_moe {
#ifdef PARALLEL_BUCKET
// Each histogram worker receives 64 rows in token order. Exchange
// histograms before assigning disjoint per-expert output ranges. This
// preserves the original order of every (token, gate) record while
// distributing the routed writes. The two unit-weight shared
// slices consume the same dense token list.
inline void parallel_bucket(uint32_t core, uint32_t addr) {
    auto plan = words(addr);
    const auto decisions = words(get_write_ptr(16));
    const auto scratch = get_write_ptr(2);
    auto histograms = words(scratch);
    constexpr uint32_t workers = blocks / 2;
#ifdef PARTIAL_PAGE
    uint32_t valid = 0, live = 0;
#else
    constexpr uint32_t valid = blocks * 32, live = 64;
#endif
    if (core < workers) {
#ifdef PARTIAL_PAGE
        // The final page can end inside either histogram worker. Both
        // participate in every rendezvous, including an empty second worker.
        const InterleavedAddrGen<true> meta = {.bank_base_address = get_arg_val<uint32_t>(8), .page_size = 128};
        noc_async_read_page(0, meta, get_write_ptr(22));
        noc_async_read_barrier();
        valid = words(get_write_ptr(22))[2];
        const auto available = valid > core * 64 ? valid - core * 64 : 0;
        live = available < 64 ? available : 64;
#endif
        const auto local = scratch + core * 512;
        clear(local, 512);
        auto bins = words(local);
        for (uint32_t t = 0; t < live; ++t) {
            auto row = decisions + 16 * t;
            for (uint32_t j = 0; j < 6; ++j) {
                bins[row[j]]++;
            }
        }
        for (uint32_t i = 1; i < workers; ++i) {
            noc_async_write(local, peer_addr((core + i) % workers, local), 512);
        }
    }
    barrier(core);
    if (core < workers) {
        auto cursor = histograms + 16 * 128;
        uint32_t base = 512, count = 0;
#ifdef STAGE_TIMES
        uint32_t touched = 0;
#endif
        for (uint32_t e = 0; e < 128; e++) {
            uint32_t n = 0;
            for (uint32_t i = 0; i < core; i++) {
                n += histograms[128 * i + e];
            }
            cursor[e] = base + n;
            for (uint32_t i = core; i < workers; i++) {
                n += histograms[128 * i + e];
            }
            if (core == 0) {
#ifdef STAGE_TIMES
                touched += n != 0;
#endif
                for (uint32_t i = 0; i < n; i += 32) {
                    uint32_t rows = n - i > 32 ? 32 : n - i;
                    plan[++count] = (e << 24) | (rows << 16) | (base + i);
                }
            }
            base += n;
        }
        if (core == 0) {
#ifdef STAGE_TIMES
            words(get_write_ptr(36))[22] = touched;
#endif
            for (uint32_t e = 128; e < 130; e++) {
                for (uint32_t i = 0; i < valid; i += 32) {
                    const uint32_t n = valid - i < 32 ? valid - i : 32;
                    plan[++count] = (e << 24) | (n << 16) | (base + i);
                }
            }
            plan[0] = count;
        }
        const auto root = peer_addr(0, addr);
        for (uint32_t t = 0; t < live; t++) {
            auto row = decisions + 16 * t;
            const uint32_t token = core * 64 + t;
            plan[base + token] = (token_field(token) << 16) | 0x3f80;
            for (uint32_t j = 0; j < 6; j++) {
                const uint32_t e = row[j], pos = cursor[e]++;
                plan[pos] = (token_field(token) << 16) | row[8 + j];
                if (core) {
                    noc_async_write(addr + pos * 4, root + pos * 4, 4);
                }
            }
        }
        if (core && live) {
            const uint32_t offset = (base + core * 64) * 4;
            noc_async_write(addr + offset, root + offset, live * 4);
        }
    }
    barrier(core);
    if (core == 0) {
        exchange(0, addr, addr, (512 + 7 * blocks * 32) * 4);
        noc_async_write_barrier();
    }
}
#endif

// Each record describes 1..32 tokens of one expert. The low 16 bits
// index packed (token, gate) pairs. The remaining bytes give length and
// expert ID. There are at most floor((8192+130*31)/32) = 381 records.
inline void bucket(uint32_t addr) {
    auto plan = words(addr);
    auto decisions = words(get_write_ptr(16));
    auto ends = words(get_write_ptr(2));
    clear(get_write_ptr(2), 144 * 4);
    for (uint32_t t = 0; t < blocks * 32; t++) {
        auto row = decisions + 16 * t;
        for (uint32_t j = 0; j < 8; j++) {
            ends[row[j]]++;
        }
    }
#ifdef STAGE_TIMES
    uint32_t touched = 0;
    for (uint32_t e = 0; e < 128; e++) {
        touched += ends[e] != 0;
    }
    words(get_write_ptr(36))[22] = touched;
#endif
    uint32_t base = 512;
    uint32_t count = 0;
    for (uint32_t e = 0; e < 130; e++) {
        uint32_t n = ends[e];
        ends[e] = base;
        for (uint32_t i = 0; i < n; i += 32) {
            uint32_t rows = n - i > 32 ? 32 : n - i;
            plan[++count] = (e << 24) | (rows << 16) | (base + i);
        }
        base += n;
    }
    for (uint32_t t = 0; t < blocks * 32; t++) {
        auto row = decisions + 16 * t;
        for (uint32_t j = 0; j < 8; j++) {
            const uint32_t e = row[j], end = ends[e];
            plan[end] = (token_field(t) << 16) | row[8 + j];
            ends[e] = end + 1;
        }
    }
    plan[0] = count;
    // Every worker needs exactly the same gather and scatter order.
    exchange(0, addr, addr, (512 + 8 * blocks * 32) * 4);
    noc_async_write_barrier();
}

#if defined(ROW_MULTICAST) || defined(LAUNCH_TILES)
// Each 15-core up projection spans a full row and a half row. Build
// both rectangles from the translated worker coordinates, including
// loopback only when the producer belongs to this destination set.
inline void row_send(uint32_t core, uint32_t src, uint32_t dst, uint32_t first, uint32_t n) {
    constexpr uint32_t xy[] = {
        get_compile_time_arg_val(0),
        get_compile_time_arg_val(1),
        get_compile_time_arg_val(2),
        get_compile_time_arg_val(3),
        get_compile_time_arg_val(4),
        get_compile_time_arg_val(5),
        get_compile_time_arg_val(6),
        get_compile_time_arg_val(7),
        get_compile_time_arg_val(8),
        get_compile_time_arg_val(9)};
    const uint32_t y = xy[first / 10] >> 8;
    const uint32_t x0 = xy[first % 10] & 255;
    const uint32_t x1 = xy[(first + n - 1) % 10] & 255;
    const auto target =
        noc_index ? get_noc_multicast_addr(x1, y, x0, y, dst) : get_noc_multicast_addr(x0, y, x1, y, dst);
    if (core >= first && core < first + n) {
        noc_async_write_multicast_loopback_src(src, target, 2048, n);
    } else {
        noc_async_write_multicast(src, target, 2048, n);
    }
}
#endif

#ifdef LOCAL_RELAY
// A 15-column shard is three consecutive half-rows. Each original
// worker transmits once per group. Receivers redistribute contiguous
// K ranges, without changing the per-tile offsets used by matmul.
constexpr uint32_t group_width = LOCAL_RELAY == 3 ? 15 : 5;
#ifdef LAUNCH_TILES
constexpr uint32_t leading = LAUNCH_TILES;
#else
constexpr uint32_t leading = 0;
#endif
constexpr uint32_t group_span = (84 - leading + group_width - 1) / group_width;
#ifdef EARLY_SCATTER
inline uint32_t staging_base(uint32_t begin) {
#if EARLY_SCATTER == 1 && (RING_FINISH & 1)
    // Completion of one horizontal ring does not retire CB7 on the
    // other rows. Split successive scatters across two retired windows.
    // Every owner crosses a full-grid barrier after the up product,
    // before the same window can be written two waves later.
    if ((begin / 6) & 1) {
        return get_write_ptr(11);
    }
#endif
    return get_write_ptr(7);
}
#endif
#ifdef PEER_RETIRE
// CB7 holds 12 retired FP32 norm tiles. The alternating scatter uses
// at most the first 17 BF16 tiles. This final word is private to the
// neighbor permission sent after down, never shared with either ring.
inline uint32_t release_word() { return get_write_ptr(7) + 23 * 2048; }
#endif
inline void relay_input(uint32_t core, uint32_t begin) {
    const auto base = get_write_ptr(2);
    const auto lane = core % group_width;
    const auto start = core - lane;
#ifdef EARLY_SCATTER
    // All norm partials and biases have retired. Send the owner's
    // segment directly while placing its own local copy into CB2.
    static_assert(group_span <= 17 && group_width == 5);
    const auto initial = staging_base(begin);
#ifdef EXPERT_RELAY
    // One 17-tile scatter of each precision fits in the retired
    // CB7 and CB11. The selected barrier separates successive sends.
    static_assert(EARLY_SCATTER == 2 || !(RING_FINISH & 1));
    const auto initial_low = get_write_ptr(11);
#endif
    const auto offset = leading + lane * group_span;
    const auto size = 84 - offset > group_span ? group_span : 84 - offset;
    noc_async_read(get_noc_addr(initial), base + offset * 2048, size * 2048);
#ifdef EXPERT_RELAY
    noc_async_read(get_noc_addr(initial_low), get_write_ptr(60) + offset * 2048, size * 2048);
#endif
#endif
    auto send = [&](uint32_t index, uint32_t peer) {
        const auto first = leading + index * group_span;
        if (first < 84) {
            const auto n = 84 - first > group_span ? group_span : 84 - first;
            const auto tile = base + 2048 * first;
#ifdef EARLY_SCATTER
            const auto from = index == lane ? initial : tile;
#else
            const auto from = tile;
#endif
            noc_async_write(from, peer_addr(start + peer, tile), n * 2048);
#ifdef EXPERT_RELAY
            const auto low = get_write_ptr(60) + 2048 * first;
#ifdef EARLY_SCATTER
            const auto source_low = index == lane ? initial_low : low;
#else
            const auto source_low = low;
#endif
            noc_async_write(source_low, peer_addr(start + peer, low), n * 2048);
#endif
        }
    };
#if LOCAL_RELAY == 2
    // Every worker of the half-row has the same write NoC. Keep the
    // local ring counter disjoint in time from the down projection.
    const uint32_t direction = noc_index == 1 ? group_width - 1 : 1;
    const auto neighbor = (lane + direction) % group_width;
    auto* pending = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2));
    const auto remote = peer_addr(start + neighbor, get_semaphore(2));
#ifdef PEER_RETIRE
    if (begin) {
        // The full-grid barrier after up separates successive signals.
        // Signal only after retiring the aliased CB5 and resetting the
        // ring counter from the previous down exchange.
        const auto prev = start + (lane + group_width - direction) % group_width;
        auto* ready = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release_word());
        noc_semaphore_inc(peer_addr(prev, release_word()), 1);
        noc_semaphore_wait(ready, 1);
        noc_semaphore_set(ready, 0);
    }
#endif
    uint32_t index = lane;
    for (uint32_t hop = 1; hop < group_width; hop++) {
        send(index, neighbor);
        noc_async_write_barrier();
        noc_semaphore_inc(remote, 1);
        noc_semaphore_wait_min(pending, hop);
        index = (index + group_width - direction) % group_width;
    }
    noc_semaphore_set(pending, 0);
#ifdef EARLY_SCATTER
    noc_async_read_barrier();
#endif
#else
    for (uint32_t i = 1; i < group_width; i++) {
        send(lane, (lane + i) % group_width);
    }
#endif
}
#endif

template <uint32_t target = 2>
inline void assign_tile(uint32_t core, uint32_t index, uint32_t src, uint32_t begin) {
#ifdef ABLATE_EXPERT
    if (get_arg_val<uint32_t>(19) & 2) {
        return;
    }
#endif
#ifdef EARLY_SCATTER
#ifdef LAUNCH_TILES
    if (core < leading) {
        const auto first = 15 * index;
        const auto dst = get_write_ptr(59) + 2048 * core;
#ifdef DIRECT_PREFIX
        for (uint32_t i = 0; i < 15; ++i) {
            noc_async_write(src, peer_addr(first + (i + core) % 15, dst), 2048);
        }
#else
        const auto cut = (index & 1) ? 5u : 10u;
        row_send(core, src, dst, first, cut);
        row_send(core, src, dst, first + cut, 15 - cut);
#endif
        return;
    }
#endif
    const uint32_t dst =
        (target == 60 ? get_write_ptr(11) : staging_base(begin)) + 2048 * ((core - leading) % group_span);
#else
    const uint32_t dst = get_write_ptr(target) + 2048 * core;
#endif
#ifdef LOCAL_RELAY
    for (uint32_t j = 0; j < 15; j += group_width) {
        const auto owner = index * 15 + j + (core - leading) / group_span;
        noc_async_write(src, peer_addr(owner, dst), 2048);
    }
#elif defined(ROW_MULTICAST)
    const auto first = 15 * index;
    const auto cut = (index & 1) ? 5u : 10u;
#if ROW_MULTICAST == 2
    if ((core ^ index) & 1) {
        row_send(core, src, dst, first + cut, 15 - cut);
        row_send(core, src, dst, first, cut);
    } else
#endif
    {
        row_send(core, src, dst, first, cut);
        row_send(core, src, dst, first + cut, 15 - cut);
    }
#else
    uint32_t peer = core % 15;
    for (uint32_t i = 0; i < 15; i++) {
        noc_async_write(src, peer_addr(index * 15 + peer, dst), 2048);
        if (++peer == 15) {
            peer = 0;
        }
    }
#endif
#if !(LOCAL_MOVES & 2)
    noc_async_writes_flushed();
#endif
}
#ifdef PIPE_GATHER
// CB22 contains six independent staging tiles. The preceding input
// barrier drains every remote read of these slots before they are reused.
inline void pack_next(Words plan, Words list, uint32_t n) {
    for (uint32_t j = 0; j < n; ++j) {
#if DENSE_TILES & 1
        if (contiguous_tile(plan + (list[j] & 65535), (list[j] >> 16) & 255)) {
            continue;
        }
#endif
        move_rows<2, false, (PIPE_GATHER >= 2)>(plan, list[j], get_read_ptr(50), get_write_ptr(22) + 2048 * j);
    }
#if PIPE_GATHER >= 2
    noc_async_read_barrier();
#endif
}
#endif

#if OVERLAP_PREFIX & 2
// All token addresses in a slice are strictly increasing. Consecutive
// slices within one expert never overlap. Across experts, merge the
// sorted address lists, stopping on the first write/read dependency.
inline bool independent_prefix(Words plan, uint32_t left, uint32_t right) {
    if ((left >> 24) == (right >> 24)) {
        return true;
    }
    auto a = plan + (left & 65535);
    auto b = plan + (right & 65535);
    const auto end_a = a + ((left >> 16) & 255);
    const auto end_b = b + ((right >> 16) & 255);
    while (a < end_a && b < end_b) {
        const auto i = *a >> 16;
        const auto j = *b >> 16;
        if (i == j) {
            return false;
        }
        a += i < j;
        b += j < i;
    }
    return true;
}

// The histogram uses at most 381 records in plan[1..381] and starts
// the row lists at plan[512]. One worker publishes each wave's flags
// into its own word of the unused header. Writes are retired by the
// input scatter barrier before any down projections can consume them.
constexpr uint32_t prefix_flags = 384;
inline void prepare_prefix_flags(uint32_t core, uint32_t addr, Words plan, uint32_t count) {
    const auto begin = 6 * core;
    if (begin < count) {
        const auto n = count - begin > 6 ? 6 : count - begin;
        uint32_t flags = 0;
        for (uint32_t j = 1; j < n; ++j) {
            flags |= static_cast<uint32_t>(independent_prefix(plan, plan[begin + j], plan[begin + j + 1])) << j;
        }
        const auto at = addr + (prefix_flags + core) * 4;
        plan[prefix_flags + core] = flags;
        exchange(core, at, at, 4);
    }
}
#endif

}  // namespace prompt_moe

inline void long_writer(uint32_t core) {
    using namespace prompt_moe;
    stamp(0);
    norm_router(core);
    stamp(1);
    cb_reserve_back(14, 18);
    auto addr = get_write_ptr(14);
#ifdef PARALLEL_BUCKET
    parallel_bucket(core, addr);
#else
    if (core == 0) {
        bucket(addr);
    }
#endif
    if (core < 84) {
        cb_reserve_back(16, blocks);
        clear(get_write_ptr(16), blocks * 4096);
    }
    barrier(core);
    stamp(2);
    const auto plan = words(addr);
    const auto count = plan[0];
    cb_push_back(14, 18);
#if OVERLAP_PREFIX & 2
    prepare_prefix_flags(core, addr, plan, count);
#endif
    cb_reserve_back(18, 1);
    words(get_write_ptr(18))[0] = count;
#ifdef RETAIN_DOWN
    // One bit per slice retires the resident down column. Adjacent
    // slices of the same expert may straddle a six-slice boundary.
    if (core < 84) {
        for (uint32_t begin = 0; begin < count; begin += 6) {
            uint32_t retire = 0;
            for (uint32_t j = 0; j < 6 && begin + j < count; ++j) {
                const uint32_t index = begin + j + 1;
                const bool last = index == count || (plan[index] >> 24) != (plan[index + 1] >> 24);
                retire |= static_cast<uint32_t>(last) << j;
            }
            words(get_write_ptr(18))[1 + begin / 6] = retire;
        }
    }
#endif
#if DENSE_TILES & 2
    // A worker retains its complete 84-tile up column for the next wave
    // exactly when the next record in the same lane uses the same expert.
    // No more than ceil(381/6) entries, disjoint from the down flags.
    if (core < 90) {
        for (uint32_t i = core / 15; i < count; i += 6) {
            const bool same = i + 6 < count && (plan[1 + i] >> 24) == (plan[7 + i] >> 24);
            words(get_write_ptr(18))[96 + i / 6] = same;
        }
    }
#endif
    cb_push_back(18, 1);
#ifdef STAGE_TIMES
    words(get_write_ptr(36))[20] = count;
#if LONG_PROMPT == 4
    // T128 instrumentation uses word 21 for the raw slice count.
    words(get_write_ptr(36))[21] = count;
#endif
    if (!core) {
        uint32_t issued = count;
#if DENSE_TILES & 2
        for (uint32_t i = 0; i + 6 < count; i++) {
            issued -= (plan[1 + i] >> 24) == (plan[7 + i] >> 24);
        }
#endif
#ifdef SHARE_UP
        for (uint32_t begin = 0; begin < count; begin += 6) {
            const auto n = count - begin > 6 ? 6 : count - begin;
            for (uint32_t j = 0; j < n; ++j) {
                if (!begin || (plan[1 + begin + j] >> 24) != (plan[1 + begin + j - 6] >> 24)) {
                    issued -= partner(plan, begin, n, j) < j;
                }
            }
        }
#endif
        words(get_write_ptr(36))[24] = issued;
    }
#ifdef RETAIN_DOWN
    if (!core) {
        // One down column per touched expert and two shared slices.
        words(get_write_ptr(36))[23] = words(get_write_ptr(36))[22] + 2;
    }
#else
    words(get_write_ptr(36))[23] = count;
#endif
#endif
#ifdef STAGE_TIMES
    auto span = words(get_write_ptr(36));
    for (uint32_t i = 25; i < 30; i++) {
        span[i] = 0;
    }
    auto previous = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
    auto segment = [&](uint32_t i) {
        auto now = reg_read(RISCV_DEBUG_REG_WALL_CLOCK_L);
        span[i] += now - previous;
        previous = now;
    };
#else
    auto segment = [](uint32_t) {};
#endif
    auto scatter = [&](uint32_t begin, uint32_t n, Words list) {
        if (core < 84) {
#ifdef READER_GATHER
            cb_wait_front(22, 6);
#endif
#ifdef PIPE_GATHER
            if (!begin) {
                pack_next(plan, list, n);
            }
#endif
            for (uint32_t j = 0; j < n; j++) {
#if LOCAL_MOVES & 2
                // Every peer gets its own packed tile. The phase barrier
                // completes the six groups of writes before buffer reuse.
                const uint32_t slice = (j + core) % n;
#ifdef READER_GATHER
                const uint32_t staging = get_read_ptr(22) + slice * 2048;
#else
                const uint32_t staging = get_write_ptr(22) + slice * 2048;
#endif
#else
                const uint32_t slice = j;
                const uint32_t staging = get_write_ptr(22);
#endif
#if DENSE_TILES & 1
                const uint32_t record = list[slice];
                auto entries = plan + (record & 65535);
                if (contiguous_tile(entries, (record >> 16) & 255)) {
                    assign_tile(core, slice, get_read_ptr(50) + row_bytes<2>(entries[0]), begin);
#ifdef WIDE_EXPERT
                    assign_tile<60>(core, slice, get_read_ptr(61) + row_bytes<2>(entries[0]), begin);
#endif
                    continue;
                }
#endif
#if !defined(PIPE_GATHER) && !defined(READER_GATHER)
                move_rows<2, false>(plan, list[slice], get_read_ptr(50), staging);
#endif
                assign_tile(core, slice, staging, begin);
#ifdef WIDE_EXPERT
                const auto low = get_write_ptr(58) + (staging - get_write_ptr(22));
#ifndef READER_LOW
                move_rows<2, false>(plan, list[slice], get_read_ptr(61), low);
#endif
                assign_tile<60>(core, slice, low, begin);
#endif
            }
        }
    };
    auto release_inputs = [&]() {
#ifdef READER_GATHER
        if (core < 84) {
            cb_pop_front(22, 6);
        }
#endif
    };
#ifdef EARLY_SCATTER
    // Only the first scatter needs its own barrier. The others
    // share the up or down retirement barrier in the preceding wave.
#ifdef PEER_RETIRE
    noc_semaphore_set(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(release_word()), 0);
#endif
    scatter(0, count < 6 ? count : 6, plan + 1);
    barrier(core);
    release_inputs();
#endif
    for (uint32_t begin = 0; begin < count; begin += 6) {
        uint32_t n = count - begin > 6 ? 6 : count - begin;
        auto list = plan + 1 + begin;
#ifdef EARLY_SCATTER
        const auto remaining = count - begin - n;
        const auto next = remaining > 6 ? 6 : remaining;
#else
        scatter(begin, n, list);
        barrier(core);
        release_inputs();
#endif
#ifdef LOCAL_RELAY
        if (core < n * 15) {
#ifdef LAUNCH_TILES
            // The scatter was acknowledged before the previous barrier.
            // CB59 is disjoint from down, and remains live through up.
            cb_reserve_back(59, leading);
            cb_push_back(59, leading);
#endif
            relay_input(core, begin);
        }
        // The last incoming hop completes this local column. All writers
        // rendezvous after up consumes CB2 and before CB5 reuses it.
#if !(RING_FINISH & 1)
        barrier(core);
#endif
#endif
        if (!begin) {
            stamp(7);
        }
        if (core < 15 * n) {
            cb_reserve_back(2, 90);
            cb_push_back(2, 90);
            cb_reserve_back(13, 1);
            auto gate = halves(get_write_ptr(13));
            auto record = list[core / 15];
            auto rows = (record >> 16) & 255;
            auto entries = plan + (record & 65535);
            for (uint32_t r = 0; r < rows; r++) {
                gate[offset(r)] = static_cast<uint16_t>(entries[r]);
            }
            cb_push_back(13, 1);
        }
        segment(25);
#ifdef PIPE_GATHER
        if (core < 84) {
#if PIPE_GATHER >= 3
            cb_reserve_back(19, 1);
            move_rows<4, false>(plan, list[0], get_write_ptr(16), get_write_ptr(19));
            cb_push_back(19, 1);
#endif
            if (begin + 6 < count) {
                const uint32_t remaining = count - begin - 6;
                pack_next(plan, list + 6, remaining < 6 ? remaining : 6);
            }
        }
#endif
#if EARLY_SCATTER == 1
        if (next) {
            scatter(begin + 6, next, list + 6);
        }
#endif
#if OVERLAP_PREFIX & 1
        if (core < 84) {
            cb_reserve_back(19, 1);
            move_rows<4, false>(plan, list[0], get_write_ptr(16), get_write_ptr(19));
            cb_push_back(19, 1);
        }
#endif
        if (core < n * 15) {
            cb_wait_front(21, 1);
        }
        barrier(core);
#if EARLY_SCATTER == 1
        if (next) {
            release_inputs();
        }
#endif
        if (!begin) {
            stamp(8);
        }
        segment(26);
#ifdef LINE_EXCHANGE
        share_tiles(core, n * 15, get_read_ptr(21), get_write_ptr(5));
#if defined(WIDE_EXPERT) && !defined(EXPERT_RELAY)
        share_tiles(core, n * 15, get_read_ptr(56), get_write_ptr(60));
#endif
#else
        if (core < n * 15) {
            push_column(core, get_read_ptr(21), 84, get_write_ptr(5));
        }
#endif
        // All inbound tiles have arrived. Keep the end-of-wave barrier
        // after down consumes CB5, before the next write into CB2.
#if !(RING_FINISH & 2)
        barrier(core);
#endif
        if (!begin) {
            stamp(9);
        }
        segment(27);
        if (core < n * 15) {
            cb_pop_front(21, 1);
#ifdef WIDE_EXPERT
            cb_wait_front(56, 1);
            cb_pop_front(56, 1);
#endif
        }
        if (core < 84) {
            cb_reserve_back(5, 90);
            cb_push_back(5, 90);
#if OVERLAP_PREFIX & 2
            const auto flags = plan[prefix_flags + begin / 6] | (OVERLAP_PREFIX & 1);
#endif
            for (uint32_t j = 0; j < n; j++) {
#if RETAIN_DOWN == 2
                // Two slices of a single expert have disjoint token lists.
                // Prefetch the second prefix while computing the first.
#if OVERLAP_PREFIX & 2
                if (!((flags >> j) & 1)) {
#elif PIPE_GATHER >= 3 || (OVERLAP_PREFIX & 1)
                if (j && (list[j] >> 24) != (list[j - 1] >> 24)) {
#else
                if (!j || (list[j] >> 24) != (list[j - 1] >> 24)) {
#endif
#endif
                    cb_reserve_back(19, 1);
                    move_rows<4, false>(plan, list[j], get_write_ptr(16), get_write_ptr(19));
                    cb_push_back(19, 1);
#if RETAIN_DOWN == 2
                }
#if OVERLAP_PREFIX & 2
                if ((flags >> (j + 1)) & 1) {
#else
                if (j + 1 < n && (list[j] >> 24) == (list[j + 1] >> 24)) {
#endif
                    cb_reserve_back(19, 1);
                    move_rows<4, false>(plan, list[j + 1], get_write_ptr(16), get_write_ptr(19));
                    cb_push_back(19, 1);
                }
#endif
#if EARLY_SCATTER == 2
                if (!j && next) {
                    scatter(begin + 6, next, list + 6);
                }
#endif
                cb_wait_front(20, 1);
                move_rows<4, true>(plan, list[j], get_read_ptr(20), get_write_ptr(16));
                cb_pop_front(20, 1);
                if (!begin && !j) {
                    stamp(10);
                }
            }
        }
        segment(28);
#ifdef PEER_RETIRE
        if (!next) {
            barrier(core);
        }
#else
        barrier(core);
#endif
#if EARLY_SCATTER == 2
        if (next) {
            release_inputs();
        }
#endif
        segment(29);
        if (!begin) {
            stamp(3);
        }
    }
    stamp(4);
    if (core < 84) {
        cb_push_back(16, blocks);
#ifdef EXPERT_TP
        reduce_experts(core);
#else
        const InterleavedAddrGen<true> dst = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = 2048};
        for (uint32_t i = 0; i < blocks; i++) {
            cb_wait_front(6, 1);
            noc_async_write_page(i * 84 + core, dst, get_read_ptr(6));
            noc_async_write_barrier();
            cb_pop_front(6, 1);
        }
#endif
    }
    stamp(5);
    flush_stamps(core);
}
