// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "moe_prompt_plan.hpp"
#ifdef EXPERT_FACES
#include "norm_column.hpp"
#endif
#ifdef SPARSE_EXCHANGE
#include "moe_sparse.hpp"
#endif
#ifdef LINE_EXCHANGE
#include "redistribute.hpp"
inline void share_tiles(
    uint32_t core, uint32_t width, uint32_t input, uint32_t output, uint32_t logical = 100, bool up = false) {
#ifdef ABLATE_EXPERT
    if (get_arg_val<uint32_t>(19) & 2) {
        barrier(core);
        return;
    }
#endif
#if LINE_EXCHANGE >= 6
#ifdef EXPERT_RELAY
    const uint32_t low = up ? get_write_ptr(58) : get_read_ptr(56);
    relay_tiles<false, true>(core, width, input, output, logical, low);
#else
    relay_tiles<LINE_EXCHANGE == 7, LINE_EXCHANGE == 8>(core, width, input, output, logical);
#endif
#else
    redistribute<LINE_EXCHANGE != 4, LINE_EXCHANGE != 5>(core, width, input, output);
#endif
}
#endif

#ifdef EXPERT_TP
#include "prompt_tp.hpp"
#if TP_OWNER
#include "prompt_owner.hpp"
#endif

inline void reduce_experts(uint32_t core) {
#if TP_OWNER
    for (uint32_t group = 0; group < prompt_moe::blocks / 4; ++group) {
        owner_exchange(core, group);
    }
#else
    const InterleavedAddrGen<true> out = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = 4096};
    for (uint32_t group = 0; group < prompt_moe::blocks / 4; ++group) {
#ifdef POST_GRANULE
        cb_wait_front(6, POST_GRANULE);
#else
        cb_wait_front(6, 4);
#endif
        for (uint32_t pair = 0; pair < 2; ++pair) {
            exchange_pair(core, pair, group);
        }
#ifdef TP_DEFER_STORE
        if (group + 1 < prompt_moe::blocks / 4) {
            continue;
        }
#endif
        cb_wait_front(52, 4);
        for (uint32_t r = 0; r < 4; ++r) {
            noc_async_write_page((group * 4 + r) * 84 + core, out, get_read_ptr(52) + r * 4096);
        }
        noc_async_write_barrier();
        cb_pop_front(52, 4);
    }
#endif
}
#endif

namespace prompt_moe {
// The packed BF16 input and both FP32 accumulator moves use
// identical tile offsets, differing only in the element size.
inline uint32_t page_token(uint32_t t) {
#if PAGE_PACK & 2
    return offset(t);
#else
    return t;
#endif
}
inline uint32_t page_offset(uint32_t t) {
#if PAGE_PACK & 2
    return t;
#else
    return offset(t);
#endif
}
#ifdef WHOLE_EXPERTS
// An expert is loaded once per complete 32 rows plus its final tail.
// A token can revisit its current wave, but never an earlier one. Thus
// every token sees exactly the same sequence of FP32 multiply-adds.
inline uint32_t assign_whole(Words plan, Words counts, Words seen, Words entries) {
    uint32_t total = 0;
    for (uint32_t e = 0; e < 128; e++) {
        for (uint32_t i = 0; i < counts[e]; i += 32) {
            auto list = entries + 128 * e + i;
            const uint32_t n = counts[e] - i < 32 ? counts[e] - i : 32;
            uint32_t earliest = 0;
            for (uint32_t j = 0; j < n; j++) {
                auto mark = seen[list[j] >> 16] >> 8;
                earliest = mark > earliest ? mark : earliest;
            }
            uint32_t g = earliest ? earliest - 1 : 0;
            auto w = plan + header + stride * g;
            if (w[0] < 6 && w[1] + n > 32 && earliest) {
                uint32_t added = 0;
                for (uint32_t j = 0; j < n; j++) {
                    added += (seen[list[j] >> 16] >> 8) != earliest;
                }
                if (w[1] + added > 32) {
                    g++;
                    w += stride;
                }
            }
            while (g < total && (w[0] == 6 || w[1] + n > 32 && g + 1 != earliest)) {
                ++g;
                w += stride;
            }
            if (g >= 63) {
                // The fixed buffer holds 67 waves including four shared.
                // Roll back this plan and use the bounded greedy scheduler.
                clear(reinterpret_cast<uint32_t>(plan), 18 * 2048);
                clear(reinterpret_cast<uint32_t>(seen), 128 * 4);
                return 0;
            }
            total = total > g ? total : g + 1;
            const uint32_t used = w[0];
            w[2 + used] = e;
            w[0] = used + 1;
            auto weights = reinterpret_cast<Halves>(w + 40) + 32 * used;
            for (uint32_t j = 0; j < n; j++) {
                const uint32_t pair = list[j];
                const uint32_t token = pair >> 16;
                uint32_t mark = seen[token];
                uint32_t row = mark & 255;
                if ((mark >> 8) != g + 1) {
                    row = w[1];
                    w[1] = row + 1;
                    w[8 + row] = page_token(token);
                    seen[token] = ((g + 1) << 8) | row;
                }
                weights[row] = static_cast<uint16_t>(pair);
            }
        }
    }
    return total;
}
#endif
// Turn 128 top-six decisions into ascending expert lists. Within one
// wave a token occupies exactly one row, even if it uses multiple experts.
template <uint32_t workers = 1>
inline void schedule(uint32_t addr, uint32_t index = 0) {
    constexpr uint32_t per_worker = 128 / workers;
#ifdef PARTIAL_PAGE
    const InterleavedAddrGen<true> meta = {.bank_base_address = get_arg_val<uint32_t>(8), .page_size = 128};
    noc_async_read_page(0, meta, get_write_ptr(22));
    noc_async_read_barrier();
    const auto valid = words(get_write_ptr(22))[2];
#else
    constexpr uint32_t valid = 128;
#endif
    auto plan = words(addr);
    auto decisions = words(get_write_ptr(17));
    // All four router matmuls completed before schedule(). The packed
    // activation window stays free until the plan has been published.
    auto counts = words(get_write_ptr(2));
    auto seen = counts + 144;
    auto entries = seen + 128;
    clear(addr, 18 * 2048);
    clear(get_write_ptr(2), 272 * 4);
#ifdef PAIR_SHARED
    constexpr uint32_t choices = 6, experts = 128;
#else
    constexpr uint32_t choices = 8, experts = 130;
#endif
    for (uint32_t t = 0; t < valid; ++t) {
        auto row = decisions + t * 16;
        for (uint32_t j = 0; j < choices; ++j) {
            uint32_t expert = row[j];
            if constexpr (workers > 1) {
                if (expert / per_worker != index) {
                    continue;
                }
            }
            uint32_t n = counts[expert];
            entries[expert * 128 + n] = (t << 16) | row[8 + j];
            counts[expert] = n + 1;
        }
    }
#ifdef STAGE_TIMES
    uint32_t touched = 0;
    for (uint32_t e = 0; e < 128; e++) {
        touched += counts[e] != 0;
    }
    words(get_write_ptr(36))[22] = touched;
#endif
    uint32_t group = 0, used = 0, n = 0;
    auto w = plan + header;
#ifdef WHOLE_EXPERTS
    group = assign_whole(plan, counts, seen, entries);
    w += stride * group;
    if (!group)
#endif
        for (uint32_t e = 0; e < experts; ++e) {
            uint32_t l = 0;
            while (l < counts[e]) {
                uint32_t first = l;
                while (l < counts[e]) {
                    auto pair = entries[128 * e + l];
                    uint32_t token = pair >> 16;
                    uint32_t mark = seen[token];
                    uint32_t row = mark & 255;
                    if ((mark >> 8) != group + 1) {
                        if (n == 32) {
                            break;
                        }
                        row = n++;
                        w[8 + row] = page_token(token);
                        seen[token] = ((group + 1) << 8) | row;
                    }
                    reinterpret_cast<Halves>(w + 40)[32 * used + row] = static_cast<uint16_t>(pair);
                    ++l;
                }
                if (l != first) {
                    w[2 + used] = e;
                    used++;
                }
                if (l < counts[e] || used == 6 || e == 129) {
                    w[0] = used;
                    w[1] = n;
                    ++group;
                    w += stride;
                    used = n = 0;
                }
            }
        }
#ifdef PAIR_SHARED
    if (used) {
        w[0] = used;
        w[1] = n;
        ++group;
        w += stride;
    }
    // Four pairs of shared contributions. Every row consumes both, in
    // order, after all routed experts. No change in the accumulation.
    for (uint32_t b = 0; b * 32 < valid && index + 1 == workers; b++) {
        w[0] = 2;
        w[1] = valid - b * 32 < 32 ? valid - b * 32 : 32;
        w[2] = 128;
        w[3] = 129;
        for (uint32_t t = 0; t < 32; ++t) {
            w[8 + t] = page_token(b * 32 + t);
            w[40 + t] = 0x3f803f80;
        }
        ++group;
        w += stride;
    }
#endif
    // In the greedy fallback every full wave finishes six slices or covers 32
    // distinct assignments. At most 32 spills plus ceil(162/6) waves.
    plan[0] = group;
    if constexpr (workers == 1) {
        exchange(0, addr, addr, (header + stride * group) * 4);
        noc_async_write_barrier();
    }
#ifdef STAGE_TIMES
    else {
        plan[1] = touched;
    }
#endif
}

#ifdef SCHEDULE_WORKERS
// Assign disjoint expert ranges in parallel. Append the parts in expert
// order. Only the last part owns the two shared columns. The input
// decision array remains live for the bounded serial overflow path.
inline void partition_schedule(uint32_t core, uint32_t addr) {
    constexpr uint32_t n = SCHEDULE_WORKERS;
    if (core < n) {
        if (core) {
            auto decisions = get_write_ptr(17);
            noc_async_read(peer_addr(0, decisions), decisions, 128 * 64);
            noc_async_read_barrier();
        }
        schedule<n>(addr, core);
    }
    barrier(core);
    if (core) {
        return;
    }
    // CB18 is scratch until the final plan is replicated.
    auto tmp = get_write_ptr(18);
    for (uint32_t i = 1; i < n; i++) {
        noc_async_read(peer_addr(i, addr), tmp + i * 32, 32);
    }
    noc_async_read_barrier();
    const auto plan = words(addr);
    uint32_t g = plan[0];
#ifdef STAGE_TIMES
    uint32_t touched = plan[1];
#endif
    for (uint32_t i = 1; i < n; i++) {
        auto part = words(tmp + i * 32);
        if (g + part[0] > 67) {
            noc_async_read_barrier();
            schedule(addr);
            return;
        }
        if (part[0]) {
            noc_async_read(peer_addr(i, addr + header * 4), addr + (header + g * stride) * 4, part[0] * stride * 4);
            g += part[0];
        }
#ifdef STAGE_TIMES
        touched += part[1];
#endif
    }
    noc_async_read_barrier();
    plan[0] = g;
#ifdef STAGE_TIMES
    words(get_write_ptr(36))[22] = touched;
#endif
    exchange(0, addr, addr, (header + stride * g) * 4);
    noc_async_write_barrier();
}
#endif

inline void pull_columns(uint32_t core, uint32_t base, uint32_t width, uint32_t dest) {
    for (uint32_t i = 0; i < width; ++i) {
        const uint32_t peer = (i + core) % width;
        noc_async_read(peer_addr(peer, base), dest + 2048 * peer, 2048);
    }
    noc_async_read_barrier();
}
inline void push_column(uint32_t core, uint32_t src, uint32_t peers, uint32_t dst) {
#ifdef ABLATE_EXPERT
    if (get_arg_val<uint32_t>(19) & 2) {
        return;
    }
#endif
    uint32_t peer = core % peers;
    for (uint32_t i = 0; i < peers; ++i) {
        noc_async_write(src, peer_addr(peer, dst + core * 2048), 2048);
        if (++peer == peers) {
            peer = 0;
        }
    }
}
#ifdef PIPELINE_ROUTER
// Keep the 84 normalized columns local until the packed expert waves.
// The remaining 16 workers compute the partial norms (12) and gate (4).
// Gate projection and top-k for b-1 overlap normalization of b.
inline void select_block(uint32_t core, uint32_t b) {
    const uint32_t row = (core / 16) * 2048 + (core % 16) * 64;
    for (uint32_t i = 0; i < 4; i++) {
        const uint32_t base = get_write_ptr(12) + 4096 * i + row;
        for (uint32_t face = 0; face < 2; face++) {
            noc_async_read(peer_addr(96 + i, get_read_ptr(10) + row + 1024 * face), base + 1024 * face, 64);
        }
    }
    noc_async_read_barrier();
    select_experts(core, get_write_ptr(12), get_write_ptr(11), get_write_ptr(9), b * 32);
#ifdef LONG_PROMPT
    constexpr uint32_t choices_cb = 16;
#else
    constexpr uint32_t choices_cb = 17;
#endif
#ifdef PARALLEL_BUCKET
    noc_async_write(get_write_ptr(9), peer_addr(b / 2, get_write_ptr(choices_cb) + (b % 2 * 32 + core) * 64), 64);
#else
    noc_async_write(get_write_ptr(9), peer_addr(0, get_write_ptr(choices_cb) + (b * 32 + core) * 64), 64);
#endif
}

inline void route_pipeline(uint32_t core) {
    if (core < 32) {
        const InterleavedAddrGen<true> bias = {.bank_base_address = get_arg_val<uint32_t>(18), .page_size = 4096};
        for (uint32_t i = 0; i < 4; i++) {
            noc_async_read_page(i, bias, get_write_ptr(11) + i * 4096);
        }
        noc_async_read_barrier();
    }
    const bool partial = core >= 84 && core < 96;
    for (uint32_t b = 0; b <= blocks; b++) {
        const bool more = b < blocks;
        if (more && partial) {
            cb_wait_front(33, 1);
#if PACK_NORM == 1
            // The two left faces include column zero of every row.
            for (uint32_t half = 0; half < 2; half++) {
                exchange(
                    core, get_read_ptr(33) + half * 2048, get_write_ptr(7) + (core - 84) * 4096 + half * 2048, 1024);
            }
#elif PACK_NORM == 2
            // CB9 on the partial producers and CB4 on the receiving
            // workers are disjoint from all live router data.
            const auto src = words(get_read_ptr(33));
            auto packet = words(get_write_ptr(9));
            for (uint32_t r = 0; r < 32; r++) {
                packet[r] = src[offset(r)];
            }
            exchange(core, get_write_ptr(9), get_write_ptr(4) + (core - 84) * 128, 128);
#else
            exchange(core, get_read_ptr(33), get_write_ptr(7) + (core - 84) * 4096, 4096);
#endif
        }
        if (b && core >= 96) {
            cb_wait_front(10, 1);
        }
        barrier(core);
        if (more && partial) {
            cb_pop_front(33, 1);
        }
        if (core < 84) {
            if (more) {
                cb_reserve_back(7, 12);
#if PACK_NORM == 2
                const auto packets = words(get_write_ptr(4));
                const auto target = words(get_write_ptr(7));
                for (uint32_t j = 0; j < 24; j++) {
                    for (uint32_t r = 0; r < 16; r++) {
                        target[j * 512 + r * 16] = packets[j * 16 + r];
                    }
                }
#endif
                cb_push_back(7, 12);
            }
            if (b && core < 32) {
                select_block(core, b - 1);
            }
            if (more) {
                cb_wait_front(50, b + 1);
                for (uint32_t i = 0; i < 4; i++) {
                    noc_async_write(
                        get_read_ptr(50) + b * 2048,
                        peer_addr(96 + (core + i) % 4, get_write_ptr(2) + 2048 * core),
                        2048);
                }
            }
        }
        barrier(core);
        if (core >= 96) {
            if (b) {
                cb_pop_front(10, 1);
            }
            if (more) {
                cb_reserve_back(2, 90);
                cb_push_back(2, 90);
            }
        }
    }
}
#endif
#ifdef BATCH_ROUTER
inline void decide(uint32_t lane, uint32_t first, uint32_t begin, uint32_t end) {
    if (lane < 64) {
        for (uint32_t h = begin; h < end; h++) {
            const auto r = lane % 32;
            const auto block = h * 2 + lane / 32;
            const auto b = first + block;
            const auto offset = (r / 16) * 2048 + (r % 16) * 64;
            for (uint32_t i = 0; i < 4; i++) {
                for (uint32_t face = 0; face < 2; face++) {
                    const auto pos = offset + 1024 * face;
                    noc_async_read(
                        peer_addr(84 + block * 4 + i, get_read_ptr(10) + pos), get_write_ptr(12) + 4096 * i + pos, 64);
                }
            }
            noc_async_read_barrier();
            const auto dest = get_write_ptr(9) + 64 * h;
            select_experts(r, get_write_ptr(12), get_write_ptr(11), dest, b * 32);
#ifdef LONG_PROMPT
            constexpr uint32_t choices_cb = 16;
#else
            constexpr uint32_t choices_cb = 17;
#endif
#ifdef PARALLEL_BUCKET
            noc_async_write(dest, peer_addr(b / 2, get_write_ptr(choices_cb) + (b % 2 * 32 + r) * 64), 64);
#else
            noc_async_write(dest, peer_addr(0, get_write_ptr(choices_cb) + (b * 32 + r) * 64), 64);
#endif
        }
    }
}

inline void batch_router(uint32_t core) {
#ifdef OVERLAP_GATE
    // Inverse producers 48..51 must publish their scale before the
    // rendezvous. Give their four selection lanes to workers 64..67.
    const auto lane = core < 48 ? core : (core < 52 ? 64 : core - 4);
#else
    const auto lane = core;
#endif
    if (lane < 64) {
        const InterleavedAddrGen<true> bias = {.bank_base_address = get_arg_val<uint32_t>(18), .page_size = 4096};
        for (uint32_t i = 0; i < 4; i++) {
            noc_async_read_page(i, bias, get_write_ptr(11) + i * 4096);
        }
        noc_async_read_barrier();
    }
    for (uint32_t first = 0; first < blocks; first += 4) {
        if (core < 48) {
            cb_wait_front(33, 1);
#ifdef EXPERT_FACES
            // Column zero never touches the fourth face. Reuse it
            // until all writes complete at the following grid barrier.
            const auto stripe = get_read_ptr(33) + 3072;
            norm_column(get_read_ptr(33), stripe, true);
            noc_async_write(stripe, peer_addr(48 + core / 12, get_write_ptr(7) + 256 * (core % 12)), 128);
#else
            noc_async_write(get_read_ptr(33), peer_addr(48 + core / 12, get_write_ptr(7) + 4096 * (core % 12)), 4096);
#endif
        }
#ifdef OVERLAP_GATE
        // The previous gate scores and the next partial norms occupy
        // disjoint CBs. Only the next gate input can reuse CB2.
        if (first && core >= 84) {
            cb_wait_front(10, 1);
        }
#endif
        barrier(core);
        if (core < 48) {
            cb_pop_front(33, 1);
        }
        if (core >= 48 && core < 52) {
            cb_reserve_back(7, 12);
            cb_push_back(7, 12);
            cb_wait_front(8, 1);
#ifdef EXPERT_FACES
            exchange(core, get_read_ptr(8), get_write_ptr(57) + 4096 * (core - 48) + 3072, 128);
#else
            exchange(core, get_read_ptr(8), get_write_ptr(57) + 4096 * (core - 48), 4096);
#endif
        }
#if OVERLAP_GATE == 1
        if (first) {
            decide(lane, first - 4, 0, 1);
        }
#endif
        barrier(core);
        if (core >= 48 && core < 52) {
            cb_pop_front(8, 1);
        }
        if (core < 84) {
            cb_reserve_back(57, 4);
#ifdef EXPERT_FACES
            for (uint32_t i = 0; i < 4; ++i) {
                const auto tile = get_write_ptr(57) + 4096 * i;
                norm_column(tile, tile + 3072, false);
            }
#endif
            cb_push_back(57, 4);
#ifdef OVERLAP_GATE
            if (first) {
                decide(lane, first - 4, OVERLAP_GATE == 1 ? 1 : 0, 2);
            }
#endif
            cb_wait_front(50, first + 4);
#ifdef ROUTER_LO
#ifdef WIDE_EXPERT
            cb_wait_front(61, first + 4);
#else
            cb_wait_front(61, 4);
#endif
#endif
            for (uint32_t i = 0; i < 16; i++) {
                const uint32_t slot = (core + i) % 16;
                noc_async_write(
                    get_read_ptr(50) + (first + slot / 4) * 2048,
                    peer_addr(84 + slot, get_write_ptr(2) + 2048 * core),
                    2048);
#ifdef ROUTER_LO
                noc_async_write(
                    get_read_ptr(61)
#ifdef WIDE_EXPERT
                        + first * 2048
#endif
                        + (slot / 4) * 2048,
                    peer_addr(84 + slot, get_write_ptr(60) + 2048 * core),
                    2048);
#endif
            }
        }
        barrier(core);
#ifdef WIDE_EXPERT
        if (core >= 84) {
            // Every block starts at the same address, also used for
            // activation exchange after the final selection barrier.
            cb_reserve_back(60, 90);
            cb_push_back(60, 90);
        }
#elif defined(ROUTER_LO)
        if (core < 84) {
            cb_pop_front(61, 4);
        } else {
            cb_reserve_back(60, 84);
            cb_push_back(60, 84);
        }
#endif
        if (core >= 84) {
#ifdef OVERLAP_GATE
            // All remote reads completed before the preceding barrier.
            if (first) {
                cb_pop_front(10, 1);
            }
#endif
            cb_reserve_back(2, 90);
            cb_push_back(2, 90);
#ifdef OVERLAP_GATE
        }
    }
    // Drain the last four blocks without preparing another set of norms.
    {
        constexpr auto first = blocks - 4;
        if (core >= 84) {
#endif
            cb_wait_front(10, 1);
        }
        barrier(core);
        decide(lane, first, 0, 2);
        barrier(core);
        if (core >= 84) {
            cb_pop_front(10, 1);
        }
    }
}
#endif
inline void norm_router(uint32_t core) {
#ifdef BATCH_ROUTER
    batch_router(core);
    return;
#elif defined(PIPELINE_ROUTER)
    route_pipeline(core);
    return;
#endif
    if (core < 32) {
        const InterleavedAddrGen<true> bias = {.bank_base_address = get_arg_val<uint32_t>(18), .page_size = 4096};
        for (uint32_t i = 0; i < 4; i++) {
            noc_async_read_page(i, bias, get_write_ptr(11) + i * 4096);
        }
        noc_async_read_barrier();
    }
    for (uint32_t b = 0; b < blocks; ++b) {
        if (core < 12) {
            cb_wait_front(33, 1);
        }
        barrier(core);
        if (core < 84) {
            cb_reserve_back(7, 12);
            for (uint32_t j = 0; j < 12; j++) {
                noc_async_read(peer_addr(j, get_read_ptr(33)), get_write_ptr(7) + j * 4096, 4096);
            }
            noc_async_read_barrier();
            cb_push_back(7, 12);
            cb_wait_front(50, b + 1);
        }
        barrier(core);
        if (core < 12) {
            cb_pop_front(33, 1);
        }
        if (core < 4) {
            cb_reserve_back(2, 90);
            pull_columns(core, get_read_ptr(50) + 2048 * b, 84, get_write_ptr(2));
            cb_push_back(2, 90);
            cb_wait_front(10, 1);
        }
        barrier(core);
        if (core < 32) {
            for (uint32_t i = 0; i < 4; i++) {
                noc_async_read(peer_addr(i, get_read_ptr(10)), get_write_ptr(12) + 4096 * i, 4096);
            }
            noc_async_read_barrier();
            select_experts(core, get_write_ptr(12), get_write_ptr(11), get_write_ptr(9), b * 32);
#ifdef LONG_PROMPT
            // The FP32 sums aren't initialized until after bucketing.
            constexpr uint32_t choices_cb = 16;
#else
            constexpr uint32_t choices_cb = 17;
#endif
            noc_async_write(get_write_ptr(9), peer_addr(0, get_write_ptr(choices_cb) + (b * 32 + core) * 64), 64);
            noc_async_write_barrier();
        }
        barrier(core);
        if (core < 4) {
            cb_pop_front(10, 1);
        }
    }
}

inline void rearrange(Words wave, uint32_t from, uint32_t to, uint32_t bytes, bool scatter) {
#ifdef ABLATE_EXPERT
    if (get_arg_val<uint32_t>(19) & 8) {
        return;
    }
#endif
#if SHARED_TAIL & 2
    if (wave[2] == 128 && wave[1] == 32) {
        const auto delta = page_offset(wave[8]) * bytes;
        noc_async_read(get_noc_addr(from + (scatter ? 0 : delta)), to + (scatter ? delta : 0), 1024 * bytes);
        noc_async_read_barrier();
        return;
    }
#endif
#if LOCAL_MOVES & 1
    noc_async_read_one_packet_set_state(get_noc_addr(0), 16 * bytes);
#endif
#if PAGE_PACK & 2
#pragma GCC unroll 4
#endif
    for (uint32_t r = 0; r < wave[1]; ++r) {
        uint32_t t = page_offset(wave[8 + r]);
        uint32_t src = from + (scatter ? offset(r) : t) * bytes;
        uint32_t dst = to + (scatter ? t : offset(r)) * bytes;
#if LOCAL_MOVES & 1
        noc_async_read_one_packet_with_state(src, dst);
        noc_async_read_one_packet_with_state(src + 256 * bytes, dst + 256 * bytes);
#else
        noc_async_read(get_noc_addr(src), dst, 16 * bytes);
        noc_async_read(get_noc_addr(src + 256 * bytes), dst + 256 * bytes, 16 * bytes);
#endif
    }
    noc_async_read_barrier();
}
#ifdef STAGE_PAGE
// The end-of-down barrier makes the next two activation planes
// visible in retired RMS scratch. Each of ten columns owns at
// most nine tile pairs, in the first 36 KiB of the 48 KiB scratch.
inline void stage_input(uint32_t core) {
    if (core < 84) {
        const uint32_t base = get_write_ptr(7) + (core / 10) * 4096;
        for (uint32_t i = 0; i < 10; ++i) {
            const uint32_t dest = (core + i * 10) % 100;
            noc_async_write(get_write_ptr(22), peer_addr(dest, base), 2048);
            noc_async_write(get_write_ptr(58), peer_addr(dest, base + 2048), 2048);
        }
    }
}
#endif
inline void distribute_input(uint32_t core, Words wave, bool prepared = false) {
    const uint32_t width = wave[0] * 15;
    if (core < 84) {
        if (!prepared) {
            rearrange(wave, get_read_ptr(50), get_write_ptr(22), 2, false);
#ifdef WIDE_EXPERT
            rearrange(wave, get_read_ptr(61), get_write_ptr(58), 2, false);
#endif
        }
#if SPARSE_EXCHANGE & 1
        send_input(core, wave);
#elif defined(PUSH_WAVE) && !defined(LINE_EXCHANGE)
        push_column(core, get_write_ptr(22), width, get_write_ptr(2));
#endif
    }
#ifdef LINE_EXCHANGE
#ifdef STAGE_PAGE
    if (!prepared) {
        stage_input(core);
        barrier(core);
    }
    relay_tiles<false, true>(core, 84, get_write_ptr(22), get_write_ptr(2), 100, get_write_ptr(58), true);
#else
    share_tiles(core, 84, get_write_ptr(22), get_write_ptr(2), 100, true);
#endif
#if defined(WIDE_EXPERT) && !defined(EXPERT_RELAY)
    share_tiles(core, 84, get_write_ptr(58), get_write_ptr(60));
#endif
#endif
}
#ifdef GROUPED_SHARED
inline void shared_exchange(uint32_t core, Words first, uint32_t count) {
    constexpr uint32_t step = GROUPED_SHARED == 1 ? 1 : 2;
    // The four normalized blocks occupy CB50 on workers 0..83. Their
    // contiguous row order is exactly the order of the shared waves.
    for (uint32_t b = 0; b < count; b++) {
        const auto input = get_read_ptr(50) + 2048 * b;
        if (core < 30) {
            cb_reserve_back(2, 90);
        }
#if GROUPED_SHARED == 3
        // Retire the previous product before writing into remote CB2.
        barrier(core);
        if (core < 84) {
            push_column(core, input, 30, get_write_ptr(2));
        }
        barrier(core);
#else
        if (core < 30) {
            pull_columns(core, input, 84, get_write_ptr(2));
        }
#endif
        if (core < 30) {
            cb_push_back(2, 90);
        }
    }
    if (core < 30) {
        cb_wait_front(58, 4);
    }
    // This also retires the alias of CB2 on every producer.
    barrier(core);
    if (core < 84) {
        for (uint32_t b = 0; b < count; b++) {
            auto wave = first + b * stride;
            if (b % step == 0) {
                cb_reserve_back(5, 90);
                const auto from = get_read_ptr(58) + 2048 * b;
                const auto to = get_write_ptr(5);
                for (uint32_t i = 0; i < 30; ++i) {
                    const uint32_t owner = (core + i) % 30;
                    constexpr auto bytes = 2048 * step;
                    noc_async_read(peer_addr(owner, from), to + bytes * owner, bytes);
                }
                noc_async_read_barrier();
                cb_push_back(5, 90);
            }
            cb_reserve_back(19, 1);
            rearrange(wave, get_write_ptr(16), get_write_ptr(19), 4, false);
            cb_push_back(19, 1);
            cb_wait_front(20, 1);
            rearrange(wave, get_read_ptr(20), get_write_ptr(16), 4, true);
            cb_pop_front(20, 1);
        }
    }
    barrier(core);
    if (core < 30) {
        cb_pop_front(58, 4);
    }
}
#endif
}  // namespace prompt_moe

inline void prompt_writer(uint32_t core) {
    using namespace prompt_moe;
    stamp(0);
    norm_router(core);
    stamp(1);
    cb_reserve_back(14, 18);
    const auto addr = get_write_ptr(14);
#ifdef SCHEDULE_WORKERS
    partition_schedule(core, addr);
#else
    if (core == 0) {
        schedule(addr);
    }
#endif
#if SPARSE_EXCHANGE & 1
    // All inactive lanes start at zero. Subsequent waves can only
    // inherit finite activations, which are discarded by zero gates.
    if (core < 90) {
        clear(get_write_ptr(2), 90 * 2048);
    }
#endif
    if (core < 84) {
        cb_reserve_back(16, 4);
        clear(get_write_ptr(16), 4 * 4096);
    }
    barrier(core);
    stamp(2);
    auto plan = words(addr);
    cb_push_back(14, 18);
    cb_reserve_back(18, 1);
    auto list = words(get_write_ptr(18));
    list[0] = plan[0];
#ifdef STAGE_TIMES
    words(get_write_ptr(36))[20] = plan[0];
#endif
    uint32_t slices = 0, issued = 0;
#if SHARED_TAIL & 1
    list[96] = plan[0];
    list[97] = 0;
#endif
#ifdef CARRY_EXPERT
    WaveOwners owners;
    uint32_t repeats = 0;
#endif
    for (uint32_t g = 0; g < plan[0]; ++g) {
        list[g + 1] = plan[header + g * stride];
#if SHARED_TAIL & 1
        if (plan[header + g * stride + 2] == 128 && list[96] == plan[0]) {
            list[96] = g;
#if CARRY_EXPERT & 1
            list[97] = (slices - repeats) % 6 == 5;
#else
            list[97] = slices % 6 == 5;
#endif
        }
        if (g <= list[96])
#endif
            issued += list[g + 1];
        slices += list[g + 1];
#ifdef CARRY_EXPERT
        const uint32_t col = owners.column(core);
        const bool next = owners.advance(plan + header + g * stride, g + 1 < plan[0]);
        repeats += next;
        // Low bits hold the original slice count. Compute and writer
        // share this row's physical-to-logical mapping.
        list[g + 1] |= (next << 3) | (col << 8);
#endif
    }
#ifdef STAGE_TIMES
    words(get_write_ptr(36))[21] = slices;
    words(get_write_ptr(36))[23] = issued;
    words(get_write_ptr(36))[24] = issued;
#if CARRY_EXPERT & 1
    words(get_write_ptr(36))[23] = issued - repeats;
#endif
#if CARRY_EXPERT & 2
    words(get_write_ptr(36))[24] = issued - repeats;
#endif
#endif
    cb_push_back(18, 1);
    for (uint32_t g = 0; g < plan[0]; ++g) {
        auto wave = plan + header + stride * g;
#ifdef GROUPED_SHARED
        if (g == list[96]) {
            shared_exchange(core, wave, plan[0] - g);
            break;
        }
#endif
        const uint32_t width = wave[0] * 15;
#ifdef CARRY_EXPERT
        const auto column = list[g + 1] >> 8;
#else
        const auto column = core;
#endif
        if (!g) {
            stamp(6);
        }
#ifndef LOOKAHEAD
#if PAGE_PACK & 1
        distribute_input(core, wave, g != 0);
#else
        distribute_input(core, wave);
#endif
#else
        if (!g) {
            distribute_input(core, wave);
        }
#endif
        // The last incoming hop completes this local column. All writers
        // rendezvous after up consumes CB2 and before CB5 reuses it.
#if !(RING_FINISH & 1)
        barrier(core);
#endif
        if (!g) {
            stamp(7);
        }
        if (column < width) {
            cb_reserve_back(2, 90);
#ifndef PUSH_WAVE
            pull_columns(core, get_write_ptr(22), 84, get_write_ptr(2));
#endif
            cb_push_back(2, 90);
            cb_reserve_back(13, 1);
            auto gate = halves(get_write_ptr(13));
            auto values = reinterpret_cast<Halves>(wave + 40) + 32 * (column / 15);
            for (uint32_t r = 0; r < 32; ++r) {
                gate[offset(r)] = values[r];
            }
            cb_push_back(13, 1);
            if (!g) {
                stamp(8);
            }
        }
        if (core < 84) {
            cb_reserve_back(19, 1);
            rearrange(wave, get_write_ptr(16), get_write_ptr(19), 4, false);
            cb_push_back(19, 1);
#if PAGE_PACK & 1
            // The initial scatter is complete on all workers. The
            // current up and down products use CB2 and CB5, never CB22.
            if (g + 1 < plan[0]) {
                rearrange(wave + stride, get_read_ptr(50), get_write_ptr(22), 2, false);
#ifdef EXPERT_RELAY
                rearrange(wave + stride, get_read_ptr(61), get_write_ptr(58), 2, false);
#endif
            }
#endif
        }
        if (column < width) {
            cb_wait_front(21, 1);
        }
#if SPARSE_EXCHANGE & 2
        // This worker's up projection has consumed the aliased storage.
        // Before any sender publishes its nonzero rows, clear all slots
        // the down projection will read.
        if (core < 84) {
            clear(get_write_ptr(5), width * 2048);
        }
#endif
#ifndef LOOKAHEAD
        barrier(core);
#endif
        if (core < 84) {
            if (!g) {
                stamp(9);
            }
            cb_reserve_back(5, 90);
        }
#ifdef PUSH_WAVE
        // The barrier above protects the alias of up and down inputs.
#if SPARSE_EXCHANGE & 2
        if (column < width) {
            send_activation(core, wave);
        }
#elif defined(LINE_EXCHANGE)
        share_tiles(core, width, get_read_ptr(21), get_write_ptr(5), column);
#if defined(WIDE_EXPERT) && !defined(EXPERT_RELAY)
        share_tiles(core, width, get_read_ptr(56), get_write_ptr(60), column);
#endif
#else
        if (column < width) {
            push_column(core, get_read_ptr(21), 84, get_write_ptr(5));
        }
#endif
        // All inbound tiles have arrived. Keep the end-of-wave barrier
        // after down consumes CB5, before the next write into CB2.
#if !(RING_FINISH & 2)
        barrier(core);
#endif
#endif
        if (core < 84) {
#ifndef PUSH_WAVE
            pull_columns(core, get_read_ptr(21), width, get_write_ptr(5));
#endif
            cb_push_back(5, 90);
            if (!g) {
                stamp(10);
            }
        }
#ifdef STAGE_PAGE
        if (g + 1 < plan[0]) {
            stage_input(core);
        }
#endif
#ifdef LOOKAHEAD
        // Every up operation has retired before the down barrier. Start
        // gathering and sending the next wave during the down matmul.
        if (g + 1 < plan[0]) {
            distribute_input(core, wave + stride);
        }
        if (column < width) {
            cb_pop_front(21, 1);
#ifdef WIDE_EXPERT
            cb_wait_front(56, 1);
            cb_pop_front(56, 1);
#endif
        }
#endif
        if (core < 84) {
            cb_wait_front(20, 1);
            if (!g) {
                stamp(11);
            }
            rearrange(wave, get_read_ptr(20), get_write_ptr(16), 4, true);
            cb_pop_front(20, 1);
        }
#ifndef LOOKAHEAD
        barrier(core);
        if (column < width) {
            cb_pop_front(21, 1);
#ifdef WIDE_EXPERT
            cb_wait_front(56, 1);
            cb_pop_front(56, 1);
#endif
        }
#endif
        if (g == 0) {
            stamp(3);
        }
    }
    stamp(4);
    if (core < 84) {
        cb_push_back(16, 4);
#ifdef EXPERT_TP
        reduce_experts(core);
#else
        const InterleavedAddrGen<true> dst = {.bank_base_address = get_arg_val<uint32_t>(5), .page_size = 2048};
        for (uint32_t i = 0; i < 4; ++i) {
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
