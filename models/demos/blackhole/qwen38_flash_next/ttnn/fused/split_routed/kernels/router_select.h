// SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
//
// SPDX-License-Identifier: Apache-2.0

// Router tail: the scalar top-k of one token's router logits.
//
// Order: descending value, equal values by ascending expert index (torch's stable descending sort). -0.0 equals +0.0;
// NaN of either sign ranks above +inf, as in torch.topk. Plain C++ without device headers.

#pragma once

#include <cstdint>

namespace router_select {

// An unsigned key whose order is the float order of `bits` (fp32 bit pattern) under the rules above.
constexpr uint32_t order_key(uint32_t bits) {
    if ((bits & 0x7F800000u) == 0x7F800000u && (bits & 0x007FFFFFu) != 0) {
        return 0xFFFFFFFFu;  // NaN
    }
    if (bits == 0x80000000u) {
        bits = 0;  // -0.0
    }
    return (bits & 0x80000000u) ? ~bits : (bits | 0x80000000u);
}

// The element offset of (row, col) in a 32 x 32 tile of four 16 x 16 faces.
constexpr uint32_t face_offset(uint32_t row, uint32_t col) {
    return ((row >> 4) * 2 + (col >> 4)) * 256 + (row & 15) * 16 + (col & 15);
}

// The number of set bits of `mask`.
constexpr uint32_t token_count(uint32_t mask) {
    uint32_t count = 0;
    for (; mask != 0; mask &= mask - 1) {
        ++count;
    }
    return count;
}

// The `k` largest of `n` (>= k) candidates, in order, into bits / index. load(i) returns candidate i's fp32 bits and
// expert(i) its expert. Equal values keep the earlier candidate ahead, so candidates must come in ascending expert
// order among equal values: experts in order, or per-range top-k lists (each in this order) by ascending range.
template <uint32_t k, typename Load, typename Expert>
inline void top_k(Load load, Expert expert, uint32_t n, uint32_t* bits, uint16_t* index) {
    uint32_t keys[k];
    uint32_t filled = 0;
    for (uint32_t e = 0; e < n; ++e) {
        const uint32_t value = load(e);
        const uint32_t key = order_key(value);
        if (filled == k && key <= keys[k - 1]) {
            continue;  // an equal key keeps the lower expert ahead
        }
        uint32_t slot = filled < k ? filled++ : k - 1;
        while (slot > 0 && keys[slot - 1] < key) {
            keys[slot] = keys[slot - 1];
            bits[slot] = bits[slot - 1];
            index[slot] = index[slot - 1];
            --slot;
        }
        keys[slot] = key;
        bits[slot] = value;
        index[slot] = static_cast<uint16_t>(expert(e));
    }
}

// top_k's result with the k best keys and their positions in registers: unrolled insertion over constant slots (every
// key is > 0, so zeros mark free slots), the k winners' values re-read at the end
template <uint32_t k, typename Load, typename Expert>
inline void top_k_unrolled(Load load, Expert expert, uint32_t n, uint32_t* bits, uint16_t* index) {
    uint32_t keys[k], at[k];
#pragma GCC unroll 16
    for (uint32_t j = 0; j < k; ++j) {
        keys[j] = 0;
        at[j] = 0;
    }
    for (uint32_t e = 0; e < n; ++e) {
        const uint32_t key = order_key(load(e));
        if (key <= keys[k - 1]) {
            continue;  // an equal key keeps the lower expert ahead
        }
#pragma GCC unroll 16
        for (int32_t j = k - 1; j >= 0; --j) {
            if (j > 0 && keys[j - 1] < key) {
                keys[j] = keys[j - 1];
                at[j] = at[j - 1];
            } else {
                keys[j] = key;
                at[j] = e;
                break;
            }
        }
    }
#pragma GCC unroll 16
    for (uint32_t j = 0; j < k; ++j) {
        bits[j] = load(at[j]);
        index[j] = static_cast<uint16_t>(expert(at[j]));
    }
}

// top_k_unrolled's result (no NaN with the sign set among the candidates) with most candidates past the first 2 k
// rejected by one compare of the raw bits: signed integers order positive floats, and put every negative one below them
template <uint32_t k, typename Load, typename Expert>
inline void top_k_screened(Load load, Expert expert, uint32_t n, uint32_t* bits, uint16_t* index) {
    uint32_t keys[k], at[k];
#pragma GCC unroll 16
    for (uint32_t j = 0; j < k; ++j) {
        keys[j] = 0;
        at[j] = 0;
    }
    int32_t least = INT32_MIN;  // of a candidate's raw bits, more once the k-th best is positive (-0.0 has INT32_MIN's)
    const auto offer = [&](uint32_t e, uint32_t value) {
        const uint32_t key = order_key(value);
        if (key <= keys[k - 1]) {
            return;  // an equal key keeps the lower expert ahead
        }
#pragma GCC unroll 16
        for (int32_t j = k - 1; j >= 0; --j) {
            if (j > 0 && keys[j - 1] < key) {
                keys[j] = keys[j - 1];
                at[j] = at[j - 1];
            } else {
                keys[j] = key;
                at[j] = e;
                break;
            }
        }
        if (keys[k - 1] > 0x80000000u) {
            least = static_cast<int32_t>(keys[k - 1] & 0x7FFFFFFFu);
        }
    };
    uint32_t e = 0;
    for (; e + 4 <= n; e += 4) {
        const uint32_t a = load(e), b = load(e + 1), c = load(e + 2), d = load(e + 3);
        if (static_cast<int32_t>(a) >= least) {
            offer(e, a);
        }
        if (static_cast<int32_t>(b) >= least) {
            offer(e + 1, b);
        }
        if (static_cast<int32_t>(c) >= least) {
            offer(e + 2, c);
        }
        if (static_cast<int32_t>(d) >= least) {
            offer(e + 3, d);
        }
    }
    for (; e < n; ++e) {
        offer(e, load(e));
    }
#pragma GCC unroll 16
    for (uint32_t j = 0; j < k; ++j) {
        bits[j] = load(at[j]);
        index[j] = static_cast<uint16_t>(expert(at[j]));
    }
}

// The top k of `lists` rank-ordered lists of k entries with disjoint experts, in rank order (value, then the lower
// expert): a merge of the list heads. bits_of(s, j) / expert_of(s, j): entry j of list s. The same result as adding
// every entry to Running<k>.
template <uint32_t k, uint32_t lists, typename Bits, typename Expert>
inline void merge_ranked(Bits bits_of, Expert expert_of, uint32_t* bits, uint16_t* index) {
    uint32_t head[lists], key[lists], expert[lists];
    for (uint32_t s = 0; s < lists; ++s) {
        head[s] = 0;
        key[s] = order_key(bits_of(s, 0));
        expert[s] = expert_of(s, 0);
    }
    for (uint32_t out = 0; out < k; ++out) {
        uint32_t best = 0;
        for (uint32_t s = 1; s < lists; ++s) {
            if (key[s] > key[best] || (key[s] == key[best] && expert[s] < expert[best])) {
                best = s;
            }
        }
        bits[out] = bits_of(best, head[best]);
        index[out] = static_cast<uint16_t>(expert[best]);
        if (++head[best] < k) {
            key[best] = order_key(bits_of(best, head[best]));
            expert[best] = expert_of(best, head[best]);
        } else {
            key[best] = 0;  // exhausted: every real key is > 0
            expert[best] = 0xFFFFFFFFu;
        }
    }
}

// merge_ranked for eight lists with every head in a named scalar (no array the core would keep in L1): per list the
// head's key and (expert << 4 | position), so comparing those words orders by expert first (experts are disjoint)
#define QWEN38_HEAD(s) uint32_t key##s = order_key(bits_of(s, 0)), at##s = expert_of(s, 0) << 4;
#define QWEN38_PICK(s)                                                  \
    if (key##s > best_key || (key##s == best_key && at##s < best_at)) { \
        best_key = key##s;                                              \
        best_at = at##s;                                                \
        best = s;                                                       \
    }
#define QWEN38_ADVANCE(s)                                                         \
    case s:                                                                       \
        if ((at##s & 15u) + 1 < k) {                                              \
            at##s = (expert_of(s, (at##s & 15u) + 1) << 4) | ((at##s & 15u) + 1); \
            key##s = order_key(bits_of(s, at##s & 15u));                          \
        } else {                                                                  \
            key##s = 0;                                                           \
            at##s = 0xFFFFFFFFu;                                                  \
        }                                                                         \
        break;
template <uint32_t k, typename Bits, typename Expert>
inline void merge_ranked8(Bits bits_of, Expert expert_of, uint32_t* bits, uint16_t* index) {
    static_assert(k <= 16, "the head position takes 4 bits");
    QWEN38_HEAD(0)
    QWEN38_HEAD(1)
    QWEN38_HEAD(2)
    QWEN38_HEAD(3) QWEN38_HEAD(4) QWEN38_HEAD(5) QWEN38_HEAD(6) QWEN38_HEAD(7) for (uint32_t out = 0; out < k; ++out) {
        uint32_t best_key = key0, best_at = at0, best = 0;
        QWEN38_PICK(1)
        QWEN38_PICK(2)
        QWEN38_PICK(3)
        QWEN38_PICK(4) QWEN38_PICK(5) QWEN38_PICK(6) QWEN38_PICK(7) bits[out] = bits_of(best, best_at & 15u);
        index[out] = static_cast<uint16_t>(best_at >> 4);
        switch (best) {
            QWEN38_ADVANCE(0)
            QWEN38_ADVANCE(1)
            QWEN38_ADVANCE(2)
            QWEN38_ADVANCE(3) QWEN38_ADVANCE(4) QWEN38_ADVANCE(5) QWEN38_ADVANCE(6) QWEN38_ADVANCE(7) default : break;
        }
    }
}
#undef QWEN38_HEAD
#undef QWEN38_PICK
#undef QWEN38_ADVANCE

// A running top-k in the same order with an explicit tie-break (equal values: the lower expert first), so candidates
// may come in any order: the leader merges each scan core's list as it lands.
template <uint32_t k>
struct Running {
    uint32_t keys[k];
    uint32_t bits[k];
    uint16_t index[k];
    uint32_t filled = 0;

    // true when entry s ranks ahead of (key, expert)
    bool ahead(uint32_t s, uint32_t key, uint32_t expert) const {
        return keys[s] > key || (keys[s] == key && index[s] < expert);
    }

    // false when the candidate does not enter the top-k
    bool add(uint32_t value, uint32_t expert) {
        const uint32_t key = order_key(value);
        if (filled == k && ahead(k - 1, key, expert)) {
            return false;
        }
        uint32_t slot = filled < k ? filled++ : k - 1;
        while (slot > 0 && !ahead(slot - 1, key, expert)) {
            keys[slot] = keys[slot - 1];
            bits[slot] = bits[slot - 1];
            index[slot] = index[slot - 1];
            --slot;
        }
        keys[slot] = key;
        bits[slot] = value;
        index[slot] = static_cast<uint16_t>(expert);
        return true;
    }
};

}  // namespace router_select
