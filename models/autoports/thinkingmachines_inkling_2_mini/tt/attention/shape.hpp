// SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
// SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>

#ifdef INK_FLOAT_ATTN
#if !defined(INK_PAIRED_ATTN) || !defined(INKLING_FP16_KV) || !defined(INK_FLOAT_RING) ||   \
    !defined(INK_PRECISE_HISTORY) || !defined(INK_LOW_REL) || !defined(INKLING_LOW_GATE) || \
    !defined(INKLING_LOW_WO) || !defined(INKLING_FIXED_SPLITS) || !defined(INKLING_POLY_EXP)
#error \
    "The precision control needs paired operands, full history, the gate and projection remainders and fixed polynomial softmax"
#endif
#endif

#if defined(INK_OFFSET_KV) && !defined(INK_BYTE_KV) && !defined(INK_BYTE_REFERENCE)
#error "Predictable correction exponents require the compact cache or its control"
#endif
#if defined(INK_NINTH_BIT) && !defined(INK_BYTE_KV) && !defined(INK_BYTE_REFERENCE)
#error "The ninth correction bit needs the signed byte cache or the expanded control"
#endif
#if defined(INK_BYTE_KV) || defined(INK_BYTE_REFERENCE)
#ifndef INK_FLOAT_ATTN
#error "Byte corrections require paired scaled half control"
#endif
#if defined(INK_BYTE_KV) && (defined(INK_BURST_PAIR) || defined(INK_TAGGED_KV) || defined(INK_BYTE_REFERENCE))
#error "Byte corrections use the ordinary packet order"
#endif
#endif
namespace ink::attn {
constexpr uint32_t workers = 72;
constexpr uint32_t max_users = 16;
constexpr uint32_t hidden = 128;
constexpr uint32_t page_tokens = 128;
constexpr uint32_t input_cb = 19;
constexpr uint32_t result_cb = 26;
#ifdef INK_PAIRED_ATTN
constexpr unsigned kv_terms = 2;
#else
constexpr unsigned kv_terms = 1;
#endif
constexpr unsigned vector_tiles = 4 * kv_terms;
constexpr unsigned query_tiles = vector_tiles + 1;
#ifdef INK_FLOAT_RING
using HistoryElement = float;
#else
using HistoryElement = uint16_t;
#endif
constexpr unsigned history_bytes = hidden * sizeof(HistoryElement);
constexpr unsigned input_tiles = 3 + 3 * (history_bytes / 256);
constexpr unsigned result_tiles = 1 + 2 * kv_terms + 2 * (history_bytes / 256);

// Q and relative heads retain a single owner. In decode only, groups of
// four users can share the K/V and gate work across four owner sets.
struct ProloguePlan {
#ifdef INKLING_PROLOGUE_GROUPS
#ifndef INKLING_FIXED_SPLITS
#error "User grouping requires fixed split reductions"
#endif
    static constexpr unsigned count = 52;
#else
    static constexpr unsigned count = 22;
#endif
    unsigned role, first, last;
    ProloguePlan(unsigned worker, unsigned batch, bool contiguous) : role(worker), first(0), last(batch) {
#ifdef INKLING_PROLOGUE_GROUPS
        if (worker >= 12) {
            unsigned group = (worker - 12) / 10;
            role = 12 + (worker - 12) % 10;
            if (contiguous) {
                first = group ? batch : 0;
            } else {
                first = 4 * group;
                if (first + 4 < last) {
                    last = first + 4;
                }
            }
        }
#endif
    }
    static unsigned gate(unsigned head, unsigned user, bool contiguous) {
#ifdef INKLING_PROLOGUE_GROUPS
        if (!contiguous) {
            return 16 + head + (user / 4) * 10;
        }
#endif
        return 16 + head;
    }
};

struct alignas(32) Inputs {
    float x[max_users][hidden];
    HistoryElement history[max_users][3][hidden];
    uint16_t scale[4][hidden];
    float dynamic[max_users][16];
    uint32_t positions[max_users];
    uint32_t pages[max_users][16];  // aligned group of eight page IDs plus previous group
    uint32_t tau[max_users];
};
static_assert(sizeof(Inputs) <= input_tiles * 4096);

struct alignas(32) Output {
    uint16_t y[max_users][hidden];
    // The BF16 gate remainder always has its original 256-byte stride.
    // K/V owners use the same bytes for projected convolution history.
    union {
        HistoryElement raw[max_users][hidden];
        uint16_t gate_low[max_users][hidden];
    };
    uint32_t positions[max_users];
    uint32_t pages[max_users];
#ifdef INK_PAIRED_ATTN
    uint16_t low[max_users][hidden];
#endif
};
static_assert(sizeof(Output) <= result_tiles * 2048);

inline uint32_t state_row(uint32_t page, uint32_t head, uint32_t offset) {
    return (page * 4 + head) * 3 + (offset % 128) % 3;
}
// A paired physical page holds four high matrices followed by the same
// four low matrices. The page table and the raw ring keep their original IDs.
inline uint32_t kv_tile(uint32_t page, uint32_t head, uint32_t offset, uint32_t term = 0) {
#ifdef INK_BYTE_KV
    // The high tile indices remain ordinary. Pairs of low tiles share
    // a physical tile after the four high matrices.
    return page * 96 + (term ? 64 + head * 8 : head * 16) + (offset % 128 / 32) * (term ? 2 : 4);
#else
    return ((page * kv_terms + term) * 4 + head) * 16 + (offset % 128 / 32) * 4;
#endif
}
inline uint32_t tile_offset(uint32_t row, uint32_t half) {
    return ((row % 32) / 16 * 2 + half) * 256 + (row % 16) * 16;
}
// SDPA consumes three live query rows per KV group. Keep the prologue,
// cache, reducer and output at their normal geometry even on this path.
#ifdef INK_TINY_HEADS
#if !defined(INK_FLOAT_ATTN) || !defined(INK_HEAD_PLANES)
#error "Tiny decode requires three-row high planes and the precision control"
#endif
constexpr unsigned head_elements = 8 * 32;
constexpr unsigned head_face = 8 * 16;
#else
constexpr unsigned head_elements = 32 * 32;
constexpr unsigned head_face = 16 * 16;
#endif
inline uint32_t head_offset(uint32_t row, uint32_t half) { return half * head_face + row * 16; }
}  // namespace ink::attn
