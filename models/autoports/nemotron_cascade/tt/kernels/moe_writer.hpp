// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include "models/demos/gpt_oss/tt/fused_decode/kernels/router_topk.hpp"
#include "moe_format.hpp"

// Positive sigmoid and signed bias in Q24. Bias affects selection only.
inline int32_t q24(uint32_t bits) {
    int32_t shift = 126 - ((bits >> 23) & 255);
    uint32_t m = (bits & 0x7fffff) | 0x800000;
    int32_t v = shift >= 24 ? 0 : (shift >= 0 ? m >> shift : m << (-shift));
    return (bits >> 31) ? -v : v;
}

#ifdef PACKED_RANK
#include "moe_rank.hpp"
#endif
#ifdef SPLIT_GATE
#include "moe_split_gate.hpp"
#endif

inline uint32_t encode_route_weight(uint32_t q16) {
#ifdef WIDE_EXPERT
#ifdef ROUTE_FINE
    // BF16 copy into the destination can lose low bits on tiny
    // normal numbers. Remap codes below 8800 to unused positive
    // normals. Preserve the Q15 grid below 63/64, the Q13 tail
    // through 2.5 and the shared multiplier 3f80.
    if (q16 < 64512u) {
        const uint32_t q15 = (q16 + 1u) >> 1;
        return (q15 < 1920u ? 0x0800u : 0x8080u) + q15;
    }
    q16 = q16 > 163840u ? 163840u : q16;
#endif
    // Encode a positive Q13 multiplier in 16 bits. The bias keeps the
    // whole range [0, 2.5] normal in BF16 storage and maps unity to
    // 0x3f80 as in the shared slices.
    return 8064u + ((q16 + 4u) >> 3);
#else
    return router_topk::q16_to_bf16(q16);
#endif
}

#if ROUTE_FINE == 2
// The packed middle band stores Q16. Outside it keep Q15, Q14
// or Q13 precision. All codes are BF16 normals, including unity
// (0x3f80). Route selection itself uses the original Q24 values.
inline uint32_t routed_multiplier(uint32_t value, uint32_t sum) {
    if (!sum) {
        return 0;
    }
    const uint32_t scale = (sum + 512) >> 10;
    const uint32_t q = scale ? value * 160u / scale : 0;
    // Recover the exact remainder modulo 2^32. Its magnitude is
    // bounded by sum + 512*q, with sum <= 6*2^24 and q <= 327519.
    const int32_t r = static_cast<int32_t>(value * 163840u - q * sum);
    const int32_t d = static_cast<int32_t>(sum);
    const uint32_t z = 2 * q + (2 * r - (r < 0 ? d - 1 : 0)) / d;
    if (z < 32768u) {
        // Q15 low band spans codes 1792..9984.
        return 1792u + ((z + 2u) >> 2);
    }
    if (z < 97280u) {
        // Q16 uses 9985..11904 and 34816..65152. This avoids
        // the low exponent values in the negative BF16 range.
        const uint32_t q16 = (z + 1u) >> 1;
        return q16 < 18304u ? q16 - 6399u : q16 + 16512u;
    }
    if (z < 192512u) {
        return ((z + 4u) >> 3) - 128u;
    }
    return 11904u + ((z + 8u) >> 4);
}
#else
inline uint32_t routed_multiplier(uint32_t value, uint32_t denominator) {
#ifdef ROUTE_FINE
    // Use the floor of the quotient. The Q15/Q13 encoder performs
    // the only rounding, avoiding double-rounding on half steps.
    constexpr uint32_t bias = 0;
#else
    const uint32_t bias = denominator / 2;
#endif
    return encode_route_weight(denominator ? (value * 160u + bias) / denominator : 0);
}
#endif

#if GATE_PUBLISH & 2
// The reader needs only the first eight words. Instead of waiting for
// the merge worker to do all six divisions, each column scales its
// gate while the reader is fetching the routed projection.
inline uint32_t scale_gate(const volatile tt_l1_ptr uint32_t* route, uint32_t e) {
    const auto denominator = route[14];
    return routed_multiplier(route[8 + e], denominator);
}
#endif

inline void select_experts(uint32_t row, uint32_t scores, uint32_t bias, uint32_t dest, uint32_t first = 0) {
    const auto* raw = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scores);
    const auto* corr = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(bias);
    auto* routes = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(dest);
    int32_t best[6] = {-2147483647, -2147483647, -2147483647, -2147483647, -2147483647, -2147483647};
    uint32_t ids[6] = {};
    uint32_t vals[6] = {};
#ifdef SPLIT_GATE
    merge_gate(scores, ids, vals);
#elif defined(PACKED_RANK)
    rank_gate<4>(
        raw + (row % 16) * 16 + (row / 16) * 512, corr, [&](uint32_t j, uint32_t, uint32_t id, uint32_t value) {
            ids[j] = id;
            vals[j] = value;
        });
#else
    for (uint32_t i = 0; i < 128; i++) {
        uint32_t index = (i / 32) * 1024 + ((i / 16) % 2) * 256 + i % 16;
        uint32_t val = q24(raw[index + (row % 16) * 16 + (row / 16) * 512]);
        int32_t key = static_cast<int32_t>(val) + q24(corr[index]);
        if (key > best[5]) {
            uint32_t j = 5;
            while (j > 0 && key > best[j - 1]) {
                best[j] = best[j - 1];
                ids[j] = ids[j - 1];
                vals[j] = vals[j - 1];
                --j;
            }
            best[j] = key;
            ids[j] = i;
            vals[j] = val;
        }
    }
#endif
    uint32_t sum = 0;
    for (uint32_t i = 0; i < 6; i++) {
        sum += vals[i];
    }
#if ROUTE_FINE == 2
    const uint32_t denominator = sum;
#else
    uint32_t denominator = (sum + 512) >> 10;
#endif
    for (uint32_t i = 0; i < 6; i++) {
        routes[i] = ids[i];
#if GATE_PUBLISH & 2
        routes[8 + i] = vals[i];
#else
        routes[8 + i] = routed_multiplier(vals[i], denominator);
#endif
    }
#ifndef ROUTE_UNION
    // Match ascending expert order in the union schedule. Keep each gate
    // paired with its original choice, including top-k score ties.
    for (uint32_t i = 1; i < 6; i++) {
        auto idx = routes[i];
        auto value = routes[8 + i];
        uint32_t j = i;
        while (j && routes[j - 1] > idx) {
            routes[j] = routes[j - 1];
            routes[j + 8] = routes[j + 7];
            j--;
        }
        routes[j] = idx;
        routes[j + 8] = value;
    }
#endif
    routes[6] = 128;
    routes[7] = 129;
#if GATE_PUBLISH & 2
    routes[14] = denominator;
    routes[15] = 0x3f80;
#ifdef LOG_ROUTES
    // Preserve the public trace format in the retired merge scratch.
    auto* normalized = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(scores);
    for (uint32_t j = 0; j < 8; ++j) {
        normalized[j] = routes[j];
        normalized[8 + j] = j < 6 ? scale_gate(routes, j) : 0x3f80;
    }
    dest = scores;
#endif
#else
    routes[14] = routes[15] = 0x3f80;
#endif
#ifdef LOG_GATE_SCORES
    const InterleavedAddrGen<true> trace = {.bank_base_address = get_arg_val<uint32_t>(19), .page_size = 512};
    const auto to = trace.get_noc_addr(first + row);
    const auto from = scores + (row % 16) * 64 + (row / 16) * 2048;
    for (uint32_t i = 0; i < 8; i++) {
        noc_async_write(from + (i / 2) * 4096 + (i % 2) * 1024, to + i * 64, 64);
    }
    noc_async_write_barrier();
#elif defined(LOG_ROUTES)
    const InterleavedAddrGen<true> trace = {.bank_base_address = get_arg_val<uint32_t>(19), .page_size = 64};
    noc_async_write_page(first + row, trace, dest);
    noc_async_write_barrier();
#endif
}

#ifdef ROUTE_UNION
#include "moe_union.hpp"
#else
#ifdef DUAL_DOWN
// Match the NCRISC's column-major source order in the trailing part of K.
inline void trailing_weights(uint32_t core, const volatile tt_l1_ptr uint32_t* ids) {
    const InterleavedAddrGen<true> up = {.bank_base_address = get_arg_val<uint32_t>(16), .page_size = expert_up_bytes};
    const auto first = ids[core / 15] * 1260 + core % 15;
    for (uint32_t k = 48; k < 84; k += 6) {
        cb_reserve_back(53, 6);
#ifdef DECODE_CUT
        if (get_arg_val<uint32_t>(19) & 4) {
            cb_push_back(53, 6);
            continue;
        }
#endif
        for (uint32_t j = 0; j < 6; j++) {
            noc_async_read_page(first + (k + j) * 15, up, get_write_ptr(53) + expert_up_bytes * j);
        }
        noc_async_read_barrier();
        cb_push_back(53, 6);
    }
#if DUAL_DOWN > 0
    if (core < 84) {
        const InterleavedAddrGen<true> down = {
            .bank_base_address = get_arg_val<uint32_t>(17), .page_size = expert_down_bytes};
        for (uint32_t e = 6 - DUAL_DOWN / 15; e < 6; ++e) {
            cb_reserve_back(54, 15);
            for (uint32_t j = 0; j < 15; j++) {
                noc_async_read_page(ids[e] * 1260 + core + j * 84, down, get_write_ptr(54) + expert_down_bytes * j);
            }
            noc_async_read_barrier();
            cb_push_back(54, 15);
        }
    }
#endif
}
#endif

inline void expert_exchange(uint32_t core, uint32_t base) {
#ifdef SPLIT_GATE
    if (core >= 96) {
        const InterleavedAddrGen<true> bias = {.bank_base_address = get_arg_val<uint32_t>(18), .page_size = 4096};
        noc_async_read_page(core - 96, bias, get_write_ptr(11));
        noc_async_read_barrier();
    }
#else
    if (core == 0) {
        const InterleavedAddrGen<true> bias = {.bank_base_address = get_arg_val<uint32_t>(18), .page_size = 4096};
        cb_reserve_back(11, 4);
        for (uint32_t i = 0; i < 4; i++) {
            noc_async_read_page(i, bias, get_write_ptr(11) + 4096 * i);
        }
        noc_async_read_barrier();
    }
#endif
#ifdef EARLY_SHARED
    constexpr uint32_t up_width = 90;
    const auto gate_worker = core - 96;
#else
    constexpr uint32_t up_width = 120;
    const auto gate_worker = core;
#endif
    if (gate_worker < 4) {
        cb_wait_front(10, 1);
#ifdef SPLIT_GATE
#ifdef DECODE_CUT
        if (!(get_arg_val<uint32_t>(19) & 48))
#endif
            gate_candidates(gate_worker);
#else
        noc_async_write(get_read_ptr(10), peer_addr(0, get_write_ptr(12) + 4096 * gate_worker), 4096);
#endif
        noc_async_write_barrier();
        cb_pop_front(10, 1);
#if GATE_PUBLISH & 1
        noc_semaphore_inc(peer_addr(0, get_semaphore(2)), 1);
#endif
    }
#if GATE_PUBLISH & 1
    // This is the only merge of the program. The four disjoint writes
    // have been acknowledged before each signal. All cores still meet
    // at the release barrier after route publication.
    if (core == 0) {
        noc_semaphore_wait(reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_semaphore(2)), 4);
    }
#else
    barrier(core);
#endif
    stamp(3);
    if (core < 84) {
        cb_reserve_back(16, 1);
    }
    for (uint32_t row = 0; row < BATCH_SIZE; row++) {
        cb_reserve_back(14, 1);
        // All readers must have retired the previous list before it is overwritten.
        if (row) {
            barrier(core);
        }
        if (core == 0) {
#ifdef DECODE_CUT
            // A skipped gather must never affect a DRAM address.
            if (get_arg_val<uint32_t>(19) & 48) {
                auto* out = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(9));
                for (uint32_t j = 0; j < 8; j++) {
                    out[j] = j < 6 ? j * 21 : j + 122;
                    out[8 + j] = 0x3f80;
                }
            } else
#endif
                select_experts(row, get_write_ptr(12), get_write_ptr(11), get_write_ptr(9));
            exchange(core, get_write_ptr(9), get_write_ptr(14), 64);
        }
        barrier(core);
        stamp(4);
        const auto* route = reinterpret_cast<volatile tt_l1_ptr uint32_t*>(get_write_ptr(14));
        cb_push_back(14, 1);
        cb_reserve_back(5, 120);
#ifdef EARLY_SHARED
        if (core < 30) {
            cb_wait_front(6, 1);
            cb_pop_front(6, 1);
        }
#endif
        for (uint32_t col = core; col < up_width; col += 100) {
            cb_reserve_back(13, 1);
            auto* gate = reinterpret_cast<volatile tt_l1_ptr uint16_t*>(get_write_ptr(13));
#if GATE_PUBLISH & 2
            gate[row * 16] = scale_gate(route, col / 15);
#else
            gate[row * 16] = route[8 + col / 15];
#endif
            cb_push_back(13, 1);
#ifdef DUAL_DOWN
            trailing_weights(core, route);
#endif
            cb_wait_front(6, 1);
            cb_pop_front(6, 1);
        }
        pull_experts(core, base, row, true);
        stamp(5);
        if (core < 84) {
            cb_push_back(5, 120);
            cb_wait_front(partial_cb, 1);
            stamp(6);
#ifndef EARLY_SHARED
            const uint32_t src = get_read_ptr(6) + row * 32;
            const uint32_t dst = get_write_ptr(16) + row * 32;
            noc_async_read(get_noc_addr(src), dst, 32);
            noc_async_read(get_noc_addr(src + 512), dst + 512, 32);
            noc_async_read_barrier();
            cb_pop_front(6, 1);
#endif
        }
    }
#ifndef EARLY_SHARED
    if (core < 84) {
        cb_push_back(16, 1);
    }
#endif
}

#endif
