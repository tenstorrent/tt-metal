// SPDX-FileCopyrightText: © 2026 Tenstorrent Inc.
// SPDX-License-Identifier: Apache-2.0

// Micro-bench of the bfp8 conditioning loop (lower every bf16 datum whose 7 mantissa bits are all ones
// by one ulp toward zero) on a 32-row x 64-B stage, as the row reader of g6_to_layout runs it.
#pragma once

#include <cstdint>
#include "api/dataflow/dataflow_api.h"

namespace micro {

// ---- baseline: the op's current loop (unroll 8, per-word mask test, one call per 64-B row) ----
FORCE_INLINE uint32_t all_ones_mantissas(uint32_t pair) { return ((pair & 0x007F007Fu) + 0x00010001u) & 0x00800080u; }

constexpr uint32_t CONDITION_UNROLL = 8;
FORCE_INLINE void lower_base(tt_l1_ptr uint32_t* words, uint32_t count) {
    uint32_t k = 0;
    for (; k + CONDITION_UNROLL <= count; k += CONDITION_UNROLL) {
        uint32_t pairs[CONDITION_UNROLL];
        uint32_t any = 0;
#pragma GCC unroll 8
        for (uint32_t u = 0; u < CONDITION_UNROLL; ++u) {
            pairs[u] = words[k + u];
            any |= all_ones_mantissas(pairs[u]);
        }
        if (any == 0) {
            continue;
        }
#pragma GCC unroll 8
        for (uint32_t u = 0; u < CONDITION_UNROLL; ++u) {
            words[k + u] = pairs[u] ^ (all_ones_mantissas(pairs[u]) >> 7);
        }
    }
    for (; k < count; ++k) {
        words[k] ^= all_ones_mantissas(words[k]) >> 7;
    }
}

// 32 rows of 16 words (64 B), stride 16 words: the op's call pattern for q3.
FORCE_INLINE void base_rows(tt_l1_ptr uint32_t* words, uint32_t count) {
    for (uint32_t r = 0; r < count / 16; ++r) {
        lower_base(words + r * 16, 16);
    }
}

// ---- candidate test: OR the masked +1 sums, test bit 7 / 23 once per batch (4 ops per word) ----
// (p & 0x007F007F) + 0x00010001 keeps each lane within 0x01..0x80, so OR-ing them never carries across
// lanes and bit 7 / 23 of the OR is set iff some word of the batch has an all-ones mantissa in that lane.
template <uint32_t U>
FORCE_INLINE void lower_or(tt_l1_ptr uint32_t* words, uint32_t count) {
    for (uint32_t k = 0; k < count; k += U) {
        uint32_t s[U];
        uint32_t any = 0;
#pragma GCC unroll 64
        for (uint32_t u = 0; u < U; ++u) {
            s[u] = (words[k + u] & 0x007F007Fu) + 0x00010001u;
            any |= s[u];
        }
        if ((any & 0x00800080u) == 0) {
            continue;
        }
#pragma GCC unroll 64
        for (uint32_t u = 0; u < U; ++u) {
            const uint32_t p = words[k + u];
            words[k + u] = p ^ ((s[u] & 0x00800080u) >> 7);
        }
    }
}

// Loads only: the floor of the L1 load path.
template <uint32_t U>
FORCE_INLINE uint32_t loads_only(tt_l1_ptr uint32_t* words, uint32_t count) {
    uint32_t acc = 0;
    for (uint32_t k = 0; k < count; k += U) {
#pragma GCC unroll 64
        for (uint32_t u = 0; u < U; ++u) {
            acc += words[k + u];
        }
    }
    return acc;
}

// ---- explicit load batches: GCC's tt-bh schedule puts each lw 1-2 instructions before its use, so an
// in-order core waits the full L1 latency per word; issuing a batch of loads first overlaps them. ----
FORCE_INLINE void load8(const tt_l1_ptr uint32_t* p, uint32_t (&a)[8]) {
    asm volatile(
        "lw %0, 0(%8)\n\t"
        "lw %1, 4(%8)\n\t"
        "lw %2, 8(%8)\n\t"
        "lw %3, 12(%8)\n\t"
        "lw %4, 16(%8)\n\t"
        "lw %5, 20(%8)\n\t"
        "lw %6, 24(%8)\n\t"
        "lw %7, 28(%8)\n\t"
        : "=&r"(a[0]), "=&r"(a[1]), "=&r"(a[2]), "=&r"(a[3]), "=&r"(a[4]), "=&r"(a[5]), "=&r"(a[6]), "=&r"(a[7])
        : "r"(p));
}
FORCE_INLINE void load4(const tt_l1_ptr uint32_t* p, uint32_t (&a)[4]) {
    asm volatile(
        "lw %0, 0(%4)\n\t"
        "lw %1, 4(%4)\n\t"
        "lw %2, 8(%4)\n\t"
        "lw %3, 12(%4)\n\t"
        : "=&r"(a[0]), "=&r"(a[1]), "=&r"(a[2]), "=&r"(a[3])
        : "r"(p));
}

template <uint32_t N>
FORCE_INLINE uint32_t or_sums(const uint32_t (&a)[N]) {
    uint32_t any = 0;
#pragma GCC unroll 16
    for (uint32_t u = 0; u < N; ++u) {
        any |= (a[u] & 0x007F007Fu) + 0x00010001u;
    }
    return any;
}

// The rare fix of one batch, reloading from L1 (the compiler keeps nothing live across the test).
FORCE_INLINE void fix_words(tt_l1_ptr uint32_t* w, uint32_t n) {
    asm volatile("" ::: "memory");
    for (uint32_t u = 0; u < n; ++u) {
        const uint32_t p = w[u];
        w[u] = p ^ ((((p & 0x007F007Fu) + 0x00010001u) & 0x00800080u) >> 7);
    }
}

// 8 loads issued, then tested.
FORCE_INLINE void lower_asm8(tt_l1_ptr uint32_t* words, uint32_t count) {
    for (uint32_t k = 0; k < count; k += 8) {
        uint32_t a[8];
        load8(words + k, a);
        if (or_sums(a) & 0x00800080u) {
            fix_words(words + k, 8);
        }
    }
}

// 16 loads issued (two batches of 8), then tested together.
FORCE_INLINE void lower_asm16(tt_l1_ptr uint32_t* words, uint32_t count) {
    for (uint32_t k = 0; k < count; k += 16) {
        uint32_t a[8], b[8];
        load8(words + k, a);
        load8(words + k + 8, b);
        if ((or_sums(a) | or_sums(b)) & 0x00800080u) {
            fix_words(words + k, 16);
        }
    }
}

// Software pipelined: the next batch of 8 is issued before the current one is tested.
FORCE_INLINE void lower_pipe8(tt_l1_ptr uint32_t* words, uint32_t count) {
    uint32_t a[8], b[8];
    load8(words, a);
    uint32_t k = 0;
    for (; k + 16 <= count; k += 16) {
        load8(words + k + 8, b);
        if (or_sums(a) & 0x00800080u) {
            fix_words(words + k, 8);
        }
        if (k + 16 < count) {
            load8(words + k + 16, a);
        }
        if (or_sums(b) & 0x00800080u) {
            fix_words(words + k + 8, 8);
        }
    }
}

// Loads only, 8 issued then summed.
FORCE_INLINE uint32_t loads_asm8(tt_l1_ptr uint32_t* words, uint32_t count) {
    uint32_t acc = 0;
    for (uint32_t k = 0; k < count; k += 8) {
        uint32_t a[8];
        load8(words + k, a);
        acc += a[0] + a[1] + a[2] + a[3] + a[4] + a[5] + a[6] + a[7];
    }
    return acc;
}

// 4 loads issued then tested (one cache line).
FORCE_INLINE void lower_asm4(tt_l1_ptr uint32_t* words, uint32_t count) {
    for (uint32_t k = 0; k < count; k += 8) {
        uint32_t a[4], b[4];
        load4(words + k, a);
        load4(words + k + 4, b);
        if ((or_sums(a) | or_sums(b)) & 0x00800080u) {
            fix_words(words + k, 8);
        }
    }
}

// OR-test without keeping the loaded words live (no stack spills); the rare fix reloads.
template <uint32_t U>
FORCE_INLINE void lower_orb(tt_l1_ptr uint32_t* words, uint32_t count) {
    tt_l1_ptr uint32_t* const end = words + count;
    for (tt_l1_ptr uint32_t* w = words; w < end; w += U) {
        uint32_t any = 0;
#pragma GCC unroll 64
        for (uint32_t u = 0; u < U; ++u) {
            any |= (w[u] & 0x007F007Fu) + 0x00010001u;
        }
        if (any & 0x00800080u) {
            fix_words(w, U);
        }
    }
}

}  // namespace micro
#include "chunks_gen.hpp"
namespace micro {
template <uint32_t N, uint32_t DIST>
FORCE_INLINE void lower_sched(tt_l1_ptr uint32_t* words, uint32_t count) {
    const uint32_t M = 0x007F007Fu, C = 0x00010001u;
    tt_l1_ptr uint32_t* const end = words + count;
    for (tt_l1_ptr uint32_t* w = words; w < end; w += N) {
        if (chunk_any<N, DIST>(w, M, C) & 0x00800080u) {
            fix_words(w, N);
        }
    }
}

template <uint32_t U>
FORCE_INLINE void lower_base_u(tt_l1_ptr uint32_t* words, uint32_t count) {
    uint32_t k = 0;
    for (; k + U <= count; k += U) {
        uint32_t pairs[U];
        uint32_t any = 0;
#pragma GCC unroll 32
        for (uint32_t u = 0; u < U; ++u) {
            pairs[u] = words[k + u];
            any |= all_ones_mantissas(pairs[u]);
        }
        if (any == 0) {
            continue;
        }
#pragma GCC unroll 32
        for (uint32_t u = 0; u < U; ++u) {
            words[k + u] = pairs[u] ^ (all_ones_mantissas(pairs[u]) >> 7);
        }
    }
}
// Both RISC halves interleaved by 16-word chunk (even chunks / odd chunks), to test bank effects.

// Variant ids (solo on one RISC unless noted).
enum : uint32_t {
    V_BASE_ROWS = 0,
    V_BASE_FLAT,
    V_OR16,
    V_OR32,
    V_LOADS16,
    V_BASE_ROWS_C,
    V_OR16_C,
    V_LOADS16_C,
    V_OR32_C,
    V_OR8,
    V_OR8_C,
    V_ASM8,
    V_ASM16,
    V_PIPE8,
    V_LOADS_ASM8,
    V_ASM8_C,
    V_ASM16_C,
    V_PIPE8_C,
    V_LOADS_ASM8_C,
    V_ASM4,
    V_ORB8,
    V_ORB16,
    V_ORB8_C,
    V_ORB16_C,
    V_BASE_FLAT_C,
    V_S8D1,
    V_S8D2,
    V_S16D1,
    V_S16D2,
    V_S8D1_C,
    V_S16D1_C,
    V_S16D2_C,
    V_B4_C,
    V_B12_C,
    V_B16_C,
    V_B16,
    NUM_SOLO
};

FORCE_INLINE void fence() { asm volatile("fence" ::: "memory"); }

// Runs variant v on [words, words + count); returns cycles.
FORCE_INLINE uint32_t run_variant(uint32_t v, tt_l1_ptr uint32_t* words, uint32_t count, volatile uint32_t* sink) {
    const bool cached = v == V_BASE_ROWS_C || v == V_OR16_C || v == V_LOADS16_C || v == V_OR32_C || v == V_OR8_C ||
                        v == V_ASM8_C || v == V_ASM16_C || v == V_PIPE8_C || v == V_LOADS_ASM8_C || v == V_ORB8_C ||
                        v == V_ORB16_C || v == V_BASE_FLAT_C || v == V_S8D1_C || v == V_S16D1_C || v == V_S16D2_C ||
                        v == V_B4_C || v == V_B12_C || v == V_B16_C;
    if (cached) {
        set_l1_data_cache<true>();
        fence();
    }
    fence();
    const uint32_t t0 = get_timestamp_32b();
    switch (v) {
        case V_BASE_ROWS:
        case V_BASE_ROWS_C: base_rows(words, count); break;
        case V_BASE_FLAT:
        case V_BASE_FLAT_C: lower_base(words, count); break;
        case V_ORB8:
        case V_ORB8_C: lower_orb<8>(words, count); break;
        case V_ORB16:
        case V_ORB16_C: lower_orb<16>(words, count); break;
        case V_OR16:
        case V_OR16_C: lower_or<16>(words, count); break;
        case V_OR32:
        case V_OR32_C: lower_or<32>(words, count); break;
        case V_OR8:
        case V_OR8_C: lower_or<8>(words, count); break;
        case V_LOADS16:
        case V_LOADS16_C: *sink = loads_only<16>(words, count); break;
        case V_ASM8:
        case V_ASM8_C: lower_asm8(words, count); break;
        case V_ASM16:
        case V_ASM16_C: lower_asm16(words, count); break;
        case V_PIPE8:
        case V_PIPE8_C: lower_pipe8(words, count); break;
        case V_LOADS_ASM8:
        case V_LOADS_ASM8_C: *sink = loads_asm8(words, count); break;
        case V_ASM4: lower_asm4(words, count); break;
        case V_B4_C: lower_base_u<4>(words, count); break;
        case V_B12_C: lower_base_u<12>(words, count); break;
        case V_B16:
        case V_B16_C: lower_base_u<16>(words, count); break;
        case V_S8D1:
        case V_S8D1_C: lower_sched<8, 1>(words, count); break;
        case V_S8D2: lower_sched<8, 2>(words, count); break;
        case V_S16D1:
        case V_S16D1_C: lower_sched<16, 1>(words, count); break;
        case V_S16D2:
        case V_S16D2_C: lower_sched<16, 2>(words, count); break;
        default: break;
    }
    fence();
    const uint32_t t1 = get_timestamp_32b();
    if (cached) {
        set_l1_data_cache<false>();
    }
    return t1 - t0;
}

}  // namespace micro
