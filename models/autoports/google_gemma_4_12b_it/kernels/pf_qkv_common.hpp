// SPDX-License-Identifier: Apache-2.0
// Prefill q/k/v epilogue (tt/pf_qkv.py): shared constants of pf_qkv_reader / pf_qkv_compute / pf_qkv_writer.
//
// One op takes the q, k, v projection outputs ([1, 1, M, heads * hd], token rows) and writes the attention inputs in
// head layout ([1, heads, M, hd]): q = rope(norm(q) * q_norm), k = rope(norm(k) * k_norm), v = norm(v), with the
// RMSNorm over each head's hd values and HF RoPE (rotate_half), all in fp32 (SFPU), rounded once to the output dtype.
// It replaces nlp_create_qkv_heads (and the k/v concat), three rms_norms, two rotary_embedding_hf and the casts.
// Work unit: one (tile row r, head slot s); slots per row S = NQ + 2 * NKV (q heads, k heads, v heads); unit index
// u = r * S + s, each core a contiguous unit range. A unit's arithmetic depends only on its own row: a resumed
// prefill stays bit-exact. Full layers have v = k (the v slots read the k projection).
#pragma once
#include <cstdint>

namespace pfq {
constexpr uint32_t CB_X = 0;     // source head tiles (HDT, double buffered)
constexpr uint32_t CB_SQ = 1;    // squares, fp32 (HDT)
constexpr uint32_t CB_ONES = 2;  // one bf16 tile of ones
constexpr uint32_t CB_PART = 3;  // row sum of squares, fp32 (every column)
constexpr uint32_t CB_S = 4;     // row scale rsqrt(mean + eps), fp32
constexpr uint32_t CB_N = 5;     // normed (and scaled) head, fp32 (HDT): rope input
constexpr uint32_t CB_GQ = 6;    // q_norm weight, rows replicated (HDT, kept)
constexpr uint32_t CB_GK = 7;    // k_norm weight (HDT, kept)
constexpr uint32_t CB_COS = 8;   // cos of the current row (HDT, kept while the row lasts)
constexpr uint32_t CB_SIN = 9;   // sin of the current row
constexpr uint32_t CB_OUT = 10;  // output head tiles (HDT, double buffered)

constexpr uint32_t FTB = 4096;  // fp32 tile bytes
constexpr uint32_t BTB = 2048;  // bf16 tile bytes

// slot kind of unit slot s: 0 q, 1 k, 2 v; head index within the kind
struct Slot {
    uint32_t kind;
    uint32_t head;
};
template <uint32_t NQ, uint32_t NKV>
inline Slot slot_of(uint32_t s) {
    if (s < NQ) {
        return {0, s};
    }
    if (s < NQ + NKV) {
        return {1, s - NQ};
    }
    return {2, s - NQ - NKV};
}
}  // namespace pfq
